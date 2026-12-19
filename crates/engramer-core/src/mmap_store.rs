//! `.engram` v1 zero-copy 64-byte aligned `mmap` binary format.
//!
//! File layout (all section offsets are 64-byte aligned, little-endian):
//! - `[0..64)`       : Fixed 64-byte header (magic `ENGRMV01`, metadata, CRC32)
//! - `[ctrl_off..)`  : `num_groups * 16` control bytes
//! - `[slots_off..)` : `num_groups * 16 * 24` bytes (`Slot` array)
//! - `[bit_off..)`   : `65_536` bytes (`u64` unigram presence bitset)
//! - `[off_off..)`   : `(num_contexts + 1) * 4` bytes (`csr_offsets`)
//! - `[tok_off..)`   : `nnz * 4` bytes (`csr_tokens`)
//! - `[log_off..)`   : `nnz * 4` bytes (`csr_logits`)

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use crate::crc32::crc32;
use crate::hash_table::{
    Slot, SwissTable, SwissTableView, GROUP_WIDTH, MAX_FIXED_ORDER, UNIGRAM_BITSET_BYTES,
    UNIGRAM_BITSET_WORDS,
};

pub const MAGIC: &[u8; 8] = b"ENGRMV01";
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const ALIGN: usize = 64;

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[derive(Debug)]
pub enum StoreError {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    TruncatedFile,
    CorruptHeaderChecksum { expected: u32, actual: u32 },
    CorruptPayloadChecksum { expected: u32, actual: u32 },
    InvalidLayout(&'static str),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::Io(e) => write!(f, "I/O error: {e}"),
            StoreError::InvalidMagic => write!(f, "invalid .engram magic header"),
            StoreError::UnsupportedVersion(v) => write!(f, "unsupported .engram version: {v}"),
            StoreError::TruncatedFile => write!(f, "truncated .engram file"),
            StoreError::CorruptHeaderChecksum { expected, actual } => {
                write!(f, "header CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
            StoreError::CorruptPayloadChecksum { expected, actual } => {
                write!(f, "payload CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
            StoreError::InvalidLayout(msg) => write!(f, "invalid .engram layout: {msg}"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<io::Error> for StoreError {
    fn from(err: io::Error) -> Self {
        StoreError::Io(err)
    }
}

/// Platform-isolated read-only memory mapping (POSIX `mmap` on Unix, owned buffer fallback elsewhere).
enum Backing {
    #[cfg(unix)]
    Mmap { ptr: *mut u8, len: usize },
    Owned(Vec<u8>),
}

// SAFETY: The mapped region is strictly read-only (`PROT_READ`, `MAP_PRIVATE`)
// and its lifetime is tied exclusively to `Backing`.
unsafe impl Send for Backing {}
unsafe impl Sync for Backing {}

impl Backing {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Backing::Mmap { ptr, len } => {
                // SAFETY: `ptr` is valid for `len` bytes for the lifetime of `self`.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
            Backing::Owned(buf) => buf.as_slice(),
        }
    }

    #[cfg(unix)]
    fn map_file(file: &File, len: usize) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;

        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;

        extern "C" {
            fn mmap(
                addr: *mut u8,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut u8;
        }

        if len == 0 {
            return Ok(Backing::Owned(Vec::new()));
        }
        // SAFETY: `fd` is an open file descriptor with length `len`.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Backing::Mmap { ptr, len })
    }

    #[cfg(not(unix))]
    fn map_file(file: &File, _len: usize) -> io::Result<Self> {
        use std::io::Read;
        let mut f = file.try_clone()?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        Ok(Backing::Owned(buf))
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Backing::Mmap { ptr, len } = self {
            extern "C" {
                fn munmap(addr: *mut u8, length: usize) -> i32;
            }
            if *len > 0 {
                // SAFETY: `ptr` and `len` came directly from a successful `mmap` call.
                unsafe {
                    munmap(*ptr, *len);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SectionLayout {
    vocab_size: u32,
    max_order: u8,
    num_contexts: u32,
    nnz: u32,
    num_groups: u32,
    ctrl_off: usize,
    ctrl_len: usize,
    slots_off: usize,
    slots_len: usize,
    bitset_off: usize,
    offsets_off: usize,
    offsets_len: usize,
    tokens_off: usize,
    tokens_len: usize,
    logits_off: usize,
    logits_len: usize,
    total_len: usize,
}

impl SectionLayout {
    fn compute(
        vocab_size: u32,
        max_order: u8,
        num_contexts: u32,
        nnz: u32,
        num_groups: u32,
    ) -> Result<Self, StoreError> {
        if max_order == 0 || (max_order as usize) > MAX_FIXED_ORDER {
            return Err(StoreError::InvalidLayout("invalid max_order"));
        }
        if num_groups == 0 || !num_groups.is_power_of_two() {
            return Err(StoreError::InvalidLayout("num_groups must be a power of two"));
        }

        let capacity = (num_groups as usize)
            .checked_mul(GROUP_WIDTH)
            .ok_or(StoreError::InvalidLayout("capacity overflow"))?;
        let ctrl_off = HEADER_SIZE;
        let ctrl_len = capacity;
        let slots_off = align_up(ctrl_off + ctrl_len, ALIGN);
        let slots_len = capacity
            .checked_mul(std::mem::size_of::<Slot>())
            .ok_or(StoreError::InvalidLayout("slots size overflow"))?;
        let bitset_off = align_up(slots_off + slots_len, ALIGN);
        let offsets_off = align_up(bitset_off + UNIGRAM_BITSET_BYTES, ALIGN);
        let offsets_len = (num_contexts as usize + 1)
            .checked_mul(4)
            .ok_or(StoreError::InvalidLayout("offsets size overflow"))?;
        let tokens_off = align_up(offsets_off + offsets_len, ALIGN);
        let tokens_len = (nnz as usize)
            .checked_mul(4)
            .ok_or(StoreError::InvalidLayout("tokens size overflow"))?;
        let logits_off = align_up(tokens_off + tokens_len, ALIGN);
        let logits_len = tokens_len;
        let total_len = align_up(logits_off + logits_len, ALIGN);

        Ok(Self {
            vocab_size,
            max_order,
            num_contexts,
            nnz,
            num_groups,
            ctrl_off,
            ctrl_len,
            slots_off,
            slots_len,
            bitset_off,
            offsets_off,
            offsets_len,
            tokens_off,
            tokens_len,
            logits_off,
            logits_len,
            total_len,
        })
    }
}

/// Zero-copy `mmap`-backed `.engram` v1 store.
pub struct MmapStore {
    backing: Backing,
    layout: SectionLayout,
}

impl MmapStore {
    /// Atomically serialize `table` into a `.engram` v1 binary file at `path`.
    pub fn save<P: AsRef<Path>>(path: P, table: &SwissTable) -> Result<(), StoreError> {
        let path = path.as_ref();
        let nnz = table.csr_tokens.len() as u32;
        let layout = SectionLayout::compute(
            table.vocab_size,
            table.max_order,
            table.num_contexts,
            nnz,
            table.num_groups,
        )?;

        let mut buf = vec![0u8; layout.total_len];

        // Copy sections into 64B-aligned slots (native little-endian)
        buf[layout.ctrl_off..layout.ctrl_off + layout.ctrl_len].copy_from_slice(&table.ctrl);

        // SAFETY: `Slot` is `#[repr(C)]` with no padding traps and exact size 24 bytes.
        let slot_bytes = unsafe {
            std::slice::from_raw_parts(table.slots.as_ptr() as *const u8, layout.slots_len)
        };
        buf[layout.slots_off..layout.slots_off + layout.slots_len].copy_from_slice(slot_bytes);

        let bit_bytes = unsafe {
            std::slice::from_raw_parts(
                table.unigram_bitset.as_ptr() as *const u8,
                UNIGRAM_BITSET_BYTES,
            )
        };
        buf[layout.bitset_off..layout.bitset_off + UNIGRAM_BITSET_BYTES].copy_from_slice(bit_bytes);

        let off_bytes = unsafe {
            std::slice::from_raw_parts(table.csr_offsets.as_ptr() as *const u8, layout.offsets_len)
        };
        buf[layout.offsets_off..layout.offsets_off + layout.offsets_len].copy_from_slice(off_bytes);

        let tok_bytes = unsafe {
            std::slice::from_raw_parts(table.csr_tokens.as_ptr() as *const u8, layout.tokens_len)
        };
        buf[layout.tokens_off..layout.tokens_off + layout.tokens_len].copy_from_slice(tok_bytes);

        let log_bytes = unsafe {
            std::slice::from_raw_parts(table.csr_logits.as_ptr() as *const u8, layout.logits_len)
        };
        buf[layout.logits_off..layout.logits_off + layout.logits_len].copy_from_slice(log_bytes);

        let payload_crc = crc32(&buf[HEADER_SIZE..]);

        // Encode 64-byte header
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&table.vocab_size.to_le_bytes());
        buf[16..20].copy_from_slice(&table.num_contexts.to_le_bytes());
        buf[20..24].copy_from_slice(&nnz.to_le_bytes());
        buf[24..28].copy_from_slice(&table.num_groups.to_le_bytes());
        buf[28] = table.max_order;
        buf[32..40].copy_from_slice(&(layout.total_len as u64).to_le_bytes());
        buf[40..44].copy_from_slice(&payload_crc.to_le_bytes());
        let header_crc = crc32(&buf[0..60]);
        buf[60..64].copy_from_slice(&header_crc.to_le_bytes());

        // Atomic write via sibling temporary file + rename
        let tmp_path = path.with_extension("engram.tmp");
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&buf)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Open a `.engram` v1 file via zero-copy `mmap`.
    ///
    /// When `verify_payload_crc` is `false`, only the 64-byte header CRC and
    /// bounds are checked so open latency stays sub-100 microseconds even for
    /// multi-gigabyte tables.
    pub fn open<P: AsRef<Path>>(path: P, verify_payload_crc: bool) -> Result<Self, StoreError> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < HEADER_SIZE {
            return Err(StoreError::TruncatedFile);
        }
        let backing = Backing::map_file(&file, len)?;
        Self::from_backing(backing, verify_payload_crc)
    }

    /// Open from an in-memory byte vector (useful for tests or embedded assets).
    pub fn from_bytes(bytes: Vec<u8>, verify_payload_crc: bool) -> Result<Self, StoreError> {
        if bytes.len() < HEADER_SIZE {
            return Err(StoreError::TruncatedFile);
        }
        Self::from_backing(Backing::Owned(bytes), verify_payload_crc)
    }

    fn from_backing(backing: Backing, verify_payload_crc: bool) -> Result<Self, StoreError> {
        let raw = backing.as_slice();
        if &raw[0..8] != MAGIC {
            return Err(StoreError::InvalidMagic);
        }
        let expected_hcrc = u32::from_le_bytes(raw[60..64].try_into().unwrap());
        let actual_hcrc = crc32(&raw[0..60]);
        if expected_hcrc != actual_hcrc {
            return Err(StoreError::CorruptHeaderChecksum {
                expected: expected_hcrc,
                actual: actual_hcrc,
            });
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(StoreError::UnsupportedVersion(version));
        }

        let vocab_size = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        let num_contexts = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        let nnz = u32::from_le_bytes(raw[20..24].try_into().unwrap());
        let num_groups = u32::from_le_bytes(raw[24..28].try_into().unwrap());
        let max_order = raw[28];
        let total_len = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;
        let expected_pcrc = u32::from_le_bytes(raw[40..44].try_into().unwrap());

        let layout = SectionLayout::compute(vocab_size, max_order, num_contexts, nnz, num_groups)?;
        if total_len != layout.total_len || raw.len() < layout.total_len {
            return Err(StoreError::TruncatedFile);
        }

        // Verify pointer alignment for zero-copy typed slice casts
        let base_addr = raw.as_ptr() as usize;
        if base_addr % std::mem::align_of::<u64>() != 0 {
            return Err(StoreError::InvalidLayout("backing buffer is not 8-byte aligned"));
        }

        if verify_payload_crc {
            let actual_pcrc = crc32(&raw[HEADER_SIZE..layout.total_len]);
            if expected_pcrc != actual_pcrc {
                return Err(StoreError::CorruptPayloadChecksum {
                    expected: expected_pcrc,
                    actual: actual_pcrc,
                });
            }
        }

        Ok(Self { backing, layout })
    }

    /// Borrow a zero-copy `SwissTableView` directly over the `mmap` pages.
    #[inline]
    pub fn as_view(&self) -> SwissTableView<'_> {
        let raw = self.backing.as_slice();
        let l = &self.layout;
        let capacity = (l.num_groups as usize) * GROUP_WIDTH;
        let ctrl = &raw[l.ctrl_off..l.ctrl_off + l.ctrl_len];

        // SAFETY: All section offsets are 64-byte aligned, bounds were checked in
        // `from_backing`, and the backing slice is immutable for `&self`.
        let slots = unsafe {
            std::slice::from_raw_parts(raw.as_ptr().add(l.slots_off) as *const Slot, capacity)
        };
        let unigram_bitset = unsafe {
            std::slice::from_raw_parts(
                raw.as_ptr().add(l.bitset_off) as *const u64,
                UNIGRAM_BITSET_WORDS,
            )
        };
        let csr_offsets = unsafe {
            std::slice::from_raw_parts(
                raw.as_ptr().add(l.offsets_off) as *const u32,
                l.num_contexts as usize + 1,
            )
        };
        let csr_tokens = unsafe {
            std::slice::from_raw_parts(
                raw.as_ptr().add(l.tokens_off) as *const u32,
                l.nnz as usize,
            )
        };
        let csr_logits = unsafe {
            std::slice::from_raw_parts(
                raw.as_ptr().add(l.logits_off) as *const f32,
                l.nnz as usize,
            )
        };

        SwissTableView {
            vocab_size: l.vocab_size,
            max_order: l.max_order,
            num_contexts: l.num_contexts,
            num_groups: l.num_groups,
            ctrl,
            slots,
            unigram_bitset,
            csr_offsets,
            csr_tokens,
            csr_logits,
        }
    }

    #[inline]
    pub fn lookup(&self, context: &[u32]) -> Option<(&[u32], &[f32])> {
        self.as_view().lookup(context)
    }

    #[inline]
    pub fn num_contexts(&self) -> u32 {
        self.layout.num_contexts
    }

    #[inline]
    pub fn nnz(&self) -> u32 {
        self.layout.nnz
    }

    #[inline]
    pub fn file_bytes(&self) -> usize {
        self.layout.total_len
    }
}
