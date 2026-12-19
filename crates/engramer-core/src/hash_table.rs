//! 64-byte aligned 16-way SIMD SwissTable for N-gram context backoff lookup.
//!
//! Layout is designed so that both owned in-memory tables (`SwissIndex`) and
//! zero-copy `mmap` slices (`SwissIndexView`) share the exact same binary
//! representation and probe kernel.

use std::fmt;

/// Maximum supported N-gram context order in the fixed-size key slot.
pub const MAX_FIXED_ORDER: usize = 4;

/// Number of slots per SwissTable control group.
pub const GROUP_WIDTH: usize = 16;

/// Control byte marker for an empty slot (bit 7 set).
pub const CTRL_EMPTY: u8 = 0x80;

/// Size in bytes of the L1-resident unigram presence bitset (64 KiB = 524,288 bits).
pub const UNIGRAM_BITSET_BYTES: usize = 65_536;
pub const UNIGRAM_BITSET_WORDS: usize = UNIGRAM_BITSET_BYTES / 8;
const UNIGRAM_BITSET_MASK: u32 = (UNIGRAM_BITSET_BYTES as u32 * 8) - 1;

/// Fixed 24-byte `#[repr(C)]` slot storing an exact N-gram key + CSR row index.
///
/// Storing the exact up-to-4 tokens inline avoids pointer chasing on probe hits
/// and eliminates hash-collision false positives completely.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    /// Context tokens right-aligned or left-aligned in `tokens[..order]`.
    pub tokens: [u32; MAX_FIXED_ORDER],
    /// CSR row index (`0..num_contexts`).
    pub row_id: u32,
    /// Exact context length (`1..=4`).
    pub order: u8,
    /// Reserved padding for 4-byte alignment (must be 0).
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<Slot>() == 24);
const _: () = assert!(std::mem::align_of::<Slot>() == 4);

/// Fast 64-bit SplitMix64/FxHash-style mixer for `(order, tokens[..order])`.
#[inline(always)]
pub fn hash_context(tokens: &[u32]) -> u64 {
    let mut h = (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &t in tokens {
        h ^= (t as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
    }
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Extract 7-bit H2 control tag (bit 7 is always 0, distinguishing occupied from `CTRL_EMPTY`).
#[inline(always)]
pub fn h2_tag(hash: u64) -> u8 {
    ((hash >> 57) as u8) & 0x7F
}

/// Match 16 control bytes in parallel against `needle`, returning a 16-bit mask.
#[inline(always)]
pub fn match_group_byte(ctrl_group: &[u8; GROUP_WIDTH], needle: u8) -> u16 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is guaranteed on all x86_64 targets.
        unsafe {
            use std::arch::x86_64::{
                _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8, __m128i,
            };
            let v = _mm_loadu_si128(ctrl_group.as_ptr() as *const __m128i);
            let n = _mm_set1_epi8(needle as i8);
            let cmp = _mm_cmpeq_epi8(v, n);
            return _mm_movemask_epi8(cmp) as u16;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut mask = 0u16;
        let mut i = 0;
        while i < GROUP_WIDTH {
            if ctrl_group[i] == needle {
                mask |= 1u16 << i;
            }
            i += 1;
        }
        mask
    }
}

/// Check if a token's last-token bit is present in the L1 unigram bitset.
#[inline(always)]
pub fn unigram_bitset_contains(bitset: &[u64], last_token: u32) -> bool {
    let bit = (last_token & UNIGRAM_BITSET_MASK) as usize;
    let word = bit >> 6;
    let shift = bit & 63;
    ((bitset[word] >> shift) & 1) != 0
}

/// Set a token's bit in the L1 unigram bitset.
#[inline(always)]
pub fn unigram_bitset_set(bitset: &mut [u64], last_token: u32) {
    let bit = (last_token & UNIGRAM_BITSET_MASK) as usize;
    let word = bit >> 6;
    let shift = bit & 63;
    bitset[word] |= 1u64 << shift;
}

/// Probe a SwissTable view (`ctrl` and `slots` slices) for an exact context key.
#[inline]
pub fn probe_exact(
    ctrl: &[u8],
    slots: &[Slot],
    group_mask: usize,
    tokens: &[u32],
) -> Option<u32> {
    let order = tokens.len();
    if order == 0 || order > MAX_FIXED_ORDER {
        return None;
    }
    let h = hash_context(tokens);
    let tag = h2_tag(h);
    let mut group_idx = (h as usize) & group_mask;
    let mut step = 0usize;

    loop {
        let base = group_idx * GROUP_WIDTH;
        let group_ctrl: &[u8; GROUP_WIDTH] = ctrl[base..base + GROUP_WIDTH]
            .try_into()
            .expect("group aligned to 16");

        let mut hits = match_group_byte(group_ctrl, tag);
        while hits != 0 {
            let lane = hits.trailing_zeros() as usize;
            let slot = &slots[base + lane];
            if slot.order as usize == order && &slot.tokens[..order] == tokens {
                return Some(slot.row_id);
            }
            hits &= hits - 1;
        }

        if match_group_byte(group_ctrl, CTRL_EMPTY) != 0 {
            return None;
        }

        // Triangular probing guarantees visiting every power-of-two group.
        step += 1;
        group_idx = (group_idx + step) & group_mask;
    }
}

/// Borrowed zero-copy view over an owned or `mmap`-backed Engram table.
#[derive(Clone, Copy)]
pub struct SwissTableView<'a> {
    pub vocab_size: u32,
    pub max_order: u8,
    pub num_contexts: u32,
    pub num_groups: u32,
    pub ctrl: &'a [u8],
    pub slots: &'a [Slot],
    pub unigram_bitset: &'a [u64],
    pub csr_offsets: &'a [u32],
    pub csr_tokens: &'a [u32],
    pub csr_logits: &'a [f32],
}

impl<'a> SwissTableView<'a> {
    /// Longest-suffix backoff lookup (`min(len, max_order) ..= 1`) with zero heap allocation.
    #[inline]
    pub fn lookup_row(&self, context: &[u32]) -> Option<u32> {
        if context.is_empty() || self.num_contexts == 0 {
            return None;
        }
        // L1 unigram presence filter: if the final token never appeared as the
        // tail of any stored context, none of 1..=max_order suffixes can match.
        let last_tok = context[context.len() - 1];
        if !unigram_bitset_contains(self.unigram_bitset, last_tok) {
            return None;
        }

        let group_mask = (self.num_groups as usize) - 1;
        let max_len = context.len().min(self.max_order as usize).min(MAX_FIXED_ORDER);
        for order in (1..=max_len).rev() {
            let suffix = &context[context.len() - order..];
            if let Some(row_id) = probe_exact(self.ctrl, self.slots, group_mask, suffix) {
                return Some(row_id);
            }
        }
        None
    }

    /// Lookup and return `(target_tokens, target_logits)` CSR slices with zero allocation.
    #[inline]
    pub fn lookup(&self, context: &[u32]) -> Option<(&'a [u32], &'a [f32])> {
        let row = self.lookup_row(context)? as usize;
        let start = self.csr_offsets[row] as usize;
        let end = self.csr_offsets[row + 1] as usize;
        Some((&self.csr_tokens[start..end], &self.csr_logits[start..end]))
    }

    /// Number of non-zero `(context, next_token)` entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.csr_tokens.len()
    }
}

/// Error returned when building a `SwissTable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    InvalidOrder(u8),
    LengthMismatch(&'static str),
    DuplicateContext,
    ContextTooLong(usize),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::InvalidOrder(o) => write!(f, "max_order must be in 1..={MAX_FIXED_ORDER}, got {o}"),
            BuildError::LengthMismatch(msg) => write!(f, "length mismatch: {msg}"),
            BuildError::DuplicateContext => write!(f, "duplicate context key in table"),
            BuildError::ContextTooLong(n) => write!(f, "context length {n} exceeds max_order"),
        }
    }
}

impl std::error::Error for BuildError {}

/// Owned in-memory 64B-friendly SwissTable + CSR payload.
#[derive(Clone, Debug)]
pub struct SwissTable {
    pub vocab_size: u32,
    pub max_order: u8,
    pub num_contexts: u32,
    pub num_groups: u32,
    pub ctrl: Vec<u8>,
    pub slots: Vec<Slot>,
    pub unigram_bitset: Vec<u64>,
    pub csr_offsets: Vec<u32>,
    pub csr_tokens: Vec<u32>,
    pub csr_logits: Vec<f32>,
}

impl SwissTable {
    /// Build a `SwissTable` from flat CSR context rows and target distributions.
    ///
    /// - `contexts`: right-padded or left-aligned `[num_contexts * max_order]` token IDs
    ///   where row `i` occupies `contexts[i * stride .. i * stride + lengths[i]]`.
    /// - `lengths`: exact length (`1..=max_order`) of each context row.
    /// - `csr_offsets`: length `num_contexts + 1`.
    /// - `csr_tokens` & `csr_logits`: length `nnz == csr_offsets[num_contexts]`.
    pub fn from_csr(
        vocab_size: u32,
        max_order: u8,
        contexts: &[u32],
        lengths: &[u8],
        csr_offsets: Vec<u32>,
        csr_tokens: Vec<u32>,
        csr_logits: Vec<f32>,
    ) -> Result<Self, BuildError> {
        if max_order == 0 || (max_order as usize) > MAX_FIXED_ORDER {
            return Err(BuildError::InvalidOrder(max_order));
        }
        let n_ctx = lengths.len();
        let stride = max_order as usize;
        if contexts.len() != n_ctx * stride {
            return Err(BuildError::LengthMismatch("contexts.len() != lengths.len() * max_order"));
        }
        if csr_offsets.len() != n_ctx + 1 {
            return Err(BuildError::LengthMismatch("csr_offsets.len() != num_contexts + 1"));
        }
        if csr_tokens.len() != csr_logits.len() {
            return Err(BuildError::LengthMismatch("csr_tokens.len() != csr_logits.len()"));
        }
        if csr_offsets[n_ctx] as usize != csr_tokens.len() {
            return Err(BuildError::LengthMismatch("csr_offsets[last] != csr_tokens.len()"));
        }

        // Target load factor <= 0.75 (power-of-two groups of 16 slots).
        let min_slots = ((n_ctx as u64 * 4) / 3 + GROUP_WIDTH as u64).max(GROUP_WIDTH as u64);
        let min_groups = (min_slots as usize).div_ceil(GROUP_WIDTH);
        let num_groups = min_groups.next_power_of_two();
        let capacity = num_groups * GROUP_WIDTH;
        let group_mask = num_groups - 1;

        let mut ctrl = vec![CTRL_EMPTY; capacity];
        let mut slots = vec![Slot::default(); capacity];
        let mut unigram_bitset = vec![0u64; UNIGRAM_BITSET_WORDS];

        for row_id in 0..n_ctx {
            let len = lengths[row_id] as usize;
            if len == 0 || len > stride {
                return Err(BuildError::ContextTooLong(len));
            }
            let key_slice = &contexts[row_id * stride..row_id * stride + len];
            let last_tok = key_slice[len - 1];
            unigram_bitset_set(&mut unigram_bitset, last_tok);

            let h = hash_context(key_slice);
            let tag = h2_tag(h);
            let mut group_idx = (h as usize) & group_mask;
            let mut step = 0usize;

            loop {
                let base = group_idx * GROUP_WIDTH;
                let group_ctrl: &[u8; GROUP_WIDTH] = ctrl[base..base + GROUP_WIDTH]
                    .try_into()
                    .expect("group aligned");

                // Check for duplicate context
                let mut hits = match_group_byte(group_ctrl, tag);
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    let slot = &slots[base + lane];
                    if slot.order as usize == len && &slot.tokens[..len] == key_slice {
                        return Err(BuildError::DuplicateContext);
                    }
                    hits &= hits - 1;
                }

                let empties = match_group_byte(group_ctrl, CTRL_EMPTY);
                if empties != 0 {
                    let lane = empties.trailing_zeros() as usize;
                    ctrl[base + lane] = tag;
                    let mut packed = [0u32; MAX_FIXED_ORDER];
                    packed[..len].copy_from_slice(key_slice);
                    slots[base + lane] = Slot {
                        tokens: packed,
                        row_id: row_id as u32,
                        order: len as u8,
                        _pad: [0; 3],
                    };
                    break;
                }

                step += 1;
                group_idx = (group_idx + step) & group_mask;
            }
        }

        Ok(Self {
            vocab_size,
            max_order,
            num_contexts: n_ctx as u32,
            num_groups: num_groups as u32,
            ctrl,
            slots,
            unigram_bitset,
            csr_offsets,
            csr_tokens,
            csr_logits,
        })
    }

    /// Borrow a zero-copy `SwissTableView` over this owned table.
    #[inline]
    pub fn as_view(&self) -> SwissTableView<'_> {
        SwissTableView {
            vocab_size: self.vocab_size,
            max_order: self.max_order,
            num_contexts: self.num_contexts,
            num_groups: self.num_groups,
            ctrl: &self.ctrl,
            slots: &self.slots,
            unigram_bitset: &self.unigram_bitset,
            csr_offsets: &self.csr_offsets,
            csr_tokens: &self.csr_tokens,
            csr_logits: &self.csr_logits,
        }
    }

    /// Convenience wrapper for `self.as_view().lookup(context)`.
    #[inline]
    pub fn lookup(&self, context: &[u32]) -> Option<(&[u32], &[f32])> {
        self.as_view().lookup(context)
    }
}
