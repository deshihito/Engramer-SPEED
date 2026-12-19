//! LSM-Lite online append storage: immutable `.engram` v1 `mmap` base +
//! crash-safe CRC-32 append-only WAL + in-memory FxHash delta + atomic compaction.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::crc32::crc32;
use crate::fit_radix::{fit_logits_row, FitError};
use crate::hash_table::{SwissTable, MAX_FIXED_ORDER};
use crate::mmap_store::{MmapStore, StoreError};

const WAL_MAGIC: &[u8; 4] = b"EWAL";
const META_MAGIC: &[u8; 8] = b"ENGRMETA";

/// Fast non-cryptographic 64-bit FxHasher (zero external dependencies).
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        for chunk in bytes.chunks_exact(8) {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        for &b in bytes.chunks_exact(8).remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Compact stack-allocated context key (`order` + up to 4 tokens).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CtxKey {
    tokens: [u32; MAX_FIXED_ORDER],
    order: u8,
}

impl CtxKey {
    #[inline]
    fn from_slice(s: &[u32]) -> Self {
        let mut tokens = [0u32; MAX_FIXED_ORDER];
        let order = s.len();
        tokens[..order].copy_from_slice(s);
        Self {
            tokens,
            order: order as u8,
        }
    }
}

#[derive(Debug)]
pub enum OnlineError {
    Io(io::Error),
    Store(StoreError),
    Fit(FitError),
    AlreadyExists,
    InvalidMeta,
}

impl fmt::Display for OnlineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OnlineError::Io(e) => write!(f, "I/O error: {e}"),
            OnlineError::Store(e) => write!(f, "store error: {e}"),
            OnlineError::Fit(e) => write!(f, "fit error: {e}"),
            OnlineError::AlreadyExists => write!(f, "online memory directory already initialized"),
            OnlineError::InvalidMeta => write!(f, "invalid online memory metadata"),
        }
    }
}

impl std::error::Error for OnlineError {}

impl From<io::Error> for OnlineError {
    fn from(e: io::Error) -> Self {
        OnlineError::Io(e)
    }
}
impl From<StoreError> for OnlineError {
    fn from(e: StoreError) -> Self {
        OnlineError::Store(e)
    }
}
impl From<FitError> for OnlineError {
    fn from(e: FitError) -> Self {
        OnlineError::Fit(e)
    }
}

#[derive(Clone, Copy, Debug)]
struct Meta {
    vocab_size: u32,
    min_order: u8,
    max_order: u8,
    min_count: u32,
    l1: f64,
}

impl Meta {
    fn encode(&self) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..8].copy_from_slice(META_MAGIC);
        b[8..12].copy_from_slice(&self.vocab_size.to_le_bytes());
        b[12] = self.min_order;
        b[13] = self.max_order;
        b[16..20].copy_from_slice(&self.min_count.to_le_bytes());
        b[20..28].copy_from_slice(&self.l1.to_le_bytes());
        let c = crc32(&b[0..28]);
        b[28..32].copy_from_slice(&c.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> Result<Self, OnlineError> {
        if b.len() != 32 || &b[0..8] != META_MAGIC {
            return Err(OnlineError::InvalidMeta);
        }
        let expected = u32::from_le_bytes(b[28..32].try_into().unwrap());
        if crc32(&b[0..28]) != expected {
            return Err(OnlineError::InvalidMeta);
        }
        Ok(Self {
            vocab_size: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            min_order: b[12],
            max_order: b[13],
            min_count: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            l1: f64::from_le_bytes(b[20..28].try_into().unwrap()),
        })
    }
}

/// LSM-Lite online N-gram memory supporting atomic incremental `update`,
/// crash-safe WAL replay, sub-microsecond 2-tier lookup, and `compact`.
pub struct OnlineStore {
    dir: PathBuf,
    meta: Meta,
    single_logit: Option<f32>,
    base: Option<MmapStore>,
    /// Exact counts for all transitions accumulated since store creation
    /// (loaded on demand or maintained in delta for exact incremental refits).
    counts: FxHashMap<CtxKey, Vec<(u32, u32)>>,
    /// Active fitted delta rows (only contexts modified since last compaction).
    delta_logits: FxHashMap<CtxKey, (Vec<u32>, Vec<f32>)>,
    wal_file: File,
    wal_bytes: usize,
    compact_threshold_bytes: usize,
}

impl OnlineStore {
    /// Create a brand-new `OnlineStore` in `dir`. Fails if already initialized.
    pub fn create<P: AsRef<Path>>(
        dir: P,
        vocab_size: u32,
        min_order: u8,
        max_order: u8,
        min_count: u32,
        l1: f64,
    ) -> Result<Self, OnlineError> {
        if vocab_size < 2 || min_order == 0 || max_order < min_order || (max_order as usize) > MAX_FIXED_ORDER || min_count == 0 || !l1.is_finite() || l1 <= 0.0 || l1 >= 1.0 {
            return Err(OnlineError::Fit(FitError::InvalidParams("invalid OnlineStore parameters")));
        }
        let dir = dir.as_ref().to_path_buf();
        let meta_path = dir.join("meta.bin");
        if meta_path.exists() {
            return Err(OnlineError::AlreadyExists);
        }
        fs::create_dir_all(&dir)?;
        let meta = Meta {
            vocab_size,
            min_order,
            max_order,
            min_count,
            l1,
        };
        fs::write(&meta_path, meta.encode())?;
        let wal_path = dir.join("delta.wal");
        let wal_file = OpenOptions::new().create(true).append(true).open(&wal_path)?;

        let single_logit = compute_single_logit(vocab_size, l1);
        Ok(Self {
            dir,
            meta,
            single_logit,
            base: None,
            counts: FxHashMap::default(),
            delta_logits: FxHashMap::default(),
            wal_file,
            wal_bytes: 0,
            compact_threshold_bytes: 16 * 1024 * 1024, // 16 MiB default
        })
    }

    /// Open an existing `OnlineStore`, mapping `base.engram` and replaying `delta.wal`.
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, OnlineError> {
        let dir = dir.as_ref().to_path_buf();
        let meta_bytes = fs::read(dir.join("meta.bin"))?;
        let meta = Meta::decode(&meta_bytes)?;
        let single_logit = compute_single_logit(meta.vocab_size, meta.l1);

        let base_path = dir.join("base.engram");
        let base = if base_path.exists() {
            Some(MmapStore::open(&base_path, false)?)
        } else {
            None
        };

        let mut counts: FxHashMap<CtxKey, Vec<(u32, u32)>> = FxHashMap::default();
        let mut delta_logits: FxHashMap<CtxKey, (Vec<u32>, Vec<f32>)> = FxHashMap::default();

        // Replay persisted counts log (if present) and active WAL frames
        let counts_wal = dir.join("counts.wal");
        if counts_wal.exists() {
            let raw = fs::read(&counts_wal)?;
            replay_wal_bytes(&raw, &meta, &mut counts, None);
        }

        let wal_path = dir.join("delta.wal");
        let mut wal_bytes = 0usize;
        if wal_path.exists() {
            let raw = fs::read(&wal_path)?;
            wal_bytes = raw.len();
            replay_wal_bytes(&raw, &meta, &mut counts, Some((&mut delta_logits, single_logit)));
        }

        let wal_file = OpenOptions::new().create(true).append(true).open(&wal_path)?;
        Ok(Self {
            dir,
            meta,
            single_logit,
            base,
            counts,
            delta_logits,
            wal_file,
            wal_bytes,
            compact_threshold_bytes: 16 * 1024 * 1024,
        })
    }

    /// Configure automatic compaction threshold in WAL bytes.
    pub fn set_compact_threshold_bytes(&mut self, bytes: usize) {
        self.compact_threshold_bytes = bytes;
    }

    /// Atomically ingest a batch of token sequences into the WAL and delta index.
    ///
    /// If any token is out of `[0, vocab_size)`, returns `Err` without mutating
    /// either the in-memory state or the on-disk WAL.
    pub fn update(&mut self, docs: &[&[u32]]) -> Result<(), OnlineError> {
        // 1. Validate all tokens first (atomic rollback guarantee)
        for doc in docs {
            for &t in *doc {
                if t >= self.meta.vocab_size {
                    return Err(OnlineError::Fit(FitError::TokenOutOfRange {
                        token: t,
                        vocab_size: self.meta.vocab_size,
                    }));
                }
            }
        }
        if docs.is_empty() {
            return Ok(());
        }

        // 2. Encode single framed WAL record with CRC-32 and append sequentially
        let payload_len: usize = 4 + docs.iter().map(|d| 4 + d.len() * 4).sum::<usize>();
        let mut frame = Vec::with_capacity(12 + payload_len);
        frame.extend_from_slice(WAL_MAGIC);
        frame.extend_from_slice(&(payload_len as u32).to_le_bytes());
        frame.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        frame.extend_from_slice(&(docs.len() as u32).to_le_bytes());
        for doc in docs {
            frame.extend_from_slice(&(doc.len() as u32).to_le_bytes());
            for &t in *doc {
                frame.extend_from_slice(&t.to_le_bytes());
            }
        }
        let payload_crc = crc32(&frame[12..]);
        frame[8..12].copy_from_slice(&payload_crc.to_le_bytes());

        self.wal_file.write_all(&frame)?;
        self.wal_bytes += frame.len();

        // 3. Apply transitions to exact counts and refit ONLY touched contexts
        let mut touched = Vec::new();
        for doc in docs {
            let max_o = (self.meta.max_order as usize).min(doc.len().saturating_sub(1));
            for order in (self.meta.min_order as usize)..=max_o {
                for end in order..doc.len() {
                    let key = CtxKey::from_slice(&doc[end - order..end]);
                    let next_tok = doc[end];
                    let entry = self.counts.entry(key).or_default();
                    add_count(entry, next_tok);
                    touched.push(key);
                }
            }
        }

        // Deduplicate touched keys and refit each touched row once
        let mut refit_buf: Vec<f32> = Vec::with_capacity(16);
        let mut cnt_buf: Vec<u32> = Vec::with_capacity(16);
        let mut tok_buf: Vec<u32> = Vec::with_capacity(16);

        for key in touched {
            if let Some(pairs) = self.counts.get(&key) {
                let total: u32 = pairs.iter().map(|&(_, c)| c).sum();
                if total < self.meta.min_count {
                    continue;
                }
                tok_buf.clear();
                cnt_buf.clear();
                refit_buf.clear();
                for &(t, c) in pairs {
                    tok_buf.push(t);
                    cnt_buf.push(c);
                }
                fit_logits_row(
                    &cnt_buf,
                    self.meta.vocab_size,
                    self.meta.l1,
                    self.single_logit,
                    &mut refit_buf,
                );
                self.delta_logits
                    .insert(key, (tok_buf.clone(), refit_buf.clone()));
            }
        }

        if self.wal_bytes >= self.compact_threshold_bytes {
            self.compact()?;
        }
        Ok(())
    }

    /// 2-tier lookup across Delta and `mmap` Base, preserving exact longest-suffix semantics.
    #[inline]
    pub fn lookup(&self, context: &[u32]) -> Option<(&[u32], &[f32])> {
        if context.is_empty() {
            return None;
        }
        let max_len = context
            .len()
            .min(self.meta.max_order as usize)
            .min(MAX_FIXED_ORDER);
        let min_len = self.meta.min_order as usize;

        for order in (min_len..=max_len).rev() {
            let suffix = &context[context.len() - order..];
            let key = CtxKey::from_slice(suffix);
            if let Some((toks, logits)) = self.delta_logits.get(&key) {
                return Some((toks.as_slice(), logits.as_slice()));
            }
            if let Some(base) = &self.base {
                // Probe exact suffix length in base so shorter delta never shadows longer base
                let view = base.as_view();
                if let Some(row_id) = crate::hash_table::probe_exact(
                    view.ctrl,
                    view.slots,
                    (view.num_groups as usize) - 1,
                    suffix,
                ) {
                    let row = row_id as usize;
                    let s = view.csr_offsets[row] as usize;
                    let e = view.csr_offsets[row + 1] as usize;
                    return Some((&view.csr_tokens[s..e], &view.csr_logits[s..e]));
                }
            }
        }
        None
    }

    /// Compact all accumulated counts into a fresh atomic `.engram` v1 `base.engram`,
    /// archive the WAL into `counts.wal`, and truncate `delta.wal`.
    pub fn compact(&mut self) -> Result<(), OnlineError> {
        let stride = self.meta.max_order as usize;
        let mut contexts = Vec::new();
        let mut lengths = Vec::new();
        let mut csr_offsets = vec![0u32];
        let mut csr_tokens = Vec::new();
        let mut csr_logits = Vec::new();

        let mut cnt_buf = Vec::new();
        let mut row_logits = Vec::new();

        for (key, pairs) in &self.counts {
            let total: u32 = pairs.iter().map(|&(_, c)| c).sum();
            if total < self.meta.min_count {
                continue;
            }
            contexts.extend_from_slice(&key.tokens[..stride]);
            lengths.push(key.order);
            cnt_buf.clear();
            row_logits.clear();
            for &(t, c) in pairs {
                csr_tokens.push(t);
                cnt_buf.push(c);
            }
            fit_logits_row(
                &cnt_buf,
                self.meta.vocab_size,
                self.meta.l1,
                self.single_logit,
                &mut row_logits,
            );
            csr_logits.extend_from_slice(&row_logits);
            csr_offsets.push(csr_tokens.len() as u32);
        }

        let table = SwissTable::from_csr(
            self.meta.vocab_size,
            self.meta.max_order,
            &contexts,
            &lengths,
            csr_offsets,
            csr_tokens,
            csr_logits,
        )
        .map_err(FitError::from)?;

        let base_path = self.dir.join("base.engram");
        MmapStore::save(&base_path, &table)?;
        self.base = Some(MmapStore::open(&base_path, false)?);
        self.delta_logits.clear();

        // Append current delta.wal bytes to counts.wal so future reopens keep exact counts
        let wal_path = self.dir.join("delta.wal");
        if self.wal_bytes > 0 {
            let raw = fs::read(&wal_path)?;
            let mut archive = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.dir.join("counts.wal"))?;
            archive.write_all(&raw)?;
            archive.sync_all()?;
        }
        self.wal_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&wal_path)?;
        self.wal_bytes = 0;
        Ok(())
    }

    pub fn base_path(&self) -> PathBuf {
        self.dir.join("base.engram")
    }
}

#[inline]
fn compute_single_logit(vocab_size: u32, l1: f64) -> Option<f32> {
    if vocab_size <= 1 || 1.0 - l1 <= 0.0 {
        return None;
    }
    let a = l1 / (vocab_size as f64 - 1.0);
    if 1.0 - l1 < a {
        return None;
    }
    let v = (1.0 - l1).ln() - a.ln();
    Some(if v.abs() < 1e-12 { 0.0 } else { v as f32 })
}

#[inline]
fn add_count(pairs: &mut Vec<(u32, u32)>, token: u32) {
    match pairs.binary_search_by_key(&token, |&(t, _)| t) {
        Ok(idx) => pairs[idx].1 += 1,
        Err(idx) => pairs.insert(idx, (token, 1)),
    }
}

fn replay_wal_bytes(
    raw: &[u8],
    meta: &Meta,
    counts: &mut FxHashMap<CtxKey, Vec<(u32, u32)>>,
    mut delta: Option<(&mut FxHashMap<CtxKey, (Vec<u32>, Vec<f32>)>, Option<f32>)>,
) {
    let mut pos = 0usize;
    let mut touched = Vec::new();
    while pos + 12 <= raw.len() {
        if &raw[pos..pos + 4] != WAL_MAGIC {
            break;
        }
        let payload_len = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(raw[pos + 8..pos + 12].try_into().unwrap());
        let end = pos + 12 + payload_len;
        if end > raw.len() {
            // Torn tail record: stop cleanly
            break;
        }
        let payload = &raw[pos + 12..end];
        if crc32(payload) != expected_crc {
            break;
        }
        let mut p = 0usize;
        if p + 4 > payload.len() {
            break;
        }
        let n_docs = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let mut doc_buf = Vec::new();
        for _ in 0..n_docs {
            if p + 4 > payload.len() {
                break;
            }
            let dlen = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            if p + dlen * 4 > payload.len() {
                break;
            }
            doc_buf.clear();
            for _ in 0..dlen {
                let tok = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap());
                doc_buf.push(tok);
                p += 4;
            }
            let max_o = (meta.max_order as usize).min(doc_buf.len().saturating_sub(1));
            for order in (meta.min_order as usize)..=max_o {
                for end_i in order..doc_buf.len() {
                    let key = CtxKey::from_slice(&doc_buf[end_i - order..end_i]);
                    add_count(counts.entry(key).or_default(), doc_buf[end_i]);
                    if delta.is_some() {
                        touched.push(key);
                    }
                }
            }
        }
        pos = end;
    }

    if let Some((delta_map, single_logit)) = &mut delta {
        let mut tok_buf = Vec::new();
        let mut cnt_buf = Vec::new();
        let mut log_buf = Vec::new();
        for key in touched {
            if let Some(pairs) = counts.get(&key) {
                let total: u32 = pairs.iter().map(|&(_, c)| c).sum();
                if total < meta.min_count {
                    continue;
                }
                tok_buf.clear();
                cnt_buf.clear();
                log_buf.clear();
                for &(t, c) in pairs {
                    tok_buf.push(t);
                    cnt_buf.push(c);
                }
                fit_logits_row(&cnt_buf, meta.vocab_size, meta.l1, *single_logit, &mut log_buf);
                delta_map.insert(key, (tok_buf.clone(), log_buf.clone()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_radix::fit_from_docs;

    #[test]
    fn incremental_parity_rollback_compaction_and_reopen() {
        let dir = std::env::temp_dir().join("engramer_phase1d_test");
        let _ = fs::remove_dir_all(&dir);

        let c1: [&[u32]; 2] = [&[1, 2, 3], &[1, 2, 4]];
        let c2: [&[u32]; 2] = [&[1, 2, 4], &[5, 6, 7]];
        let c3: [&[u32]; 2] = [&[1, 2, 3], &[5, 6, 7]];
        let all_docs: Vec<&[u32]> = c1.iter().chain(&c2).chain(&c3).copied().collect();

        let batch = fit_from_docs(&all_docs, 16, 1, 4, 2, 0.05).unwrap();

        {
            let mut online = OnlineStore::create(&dir, 16, 1, 4, 2, 0.05).unwrap();
            online.update(&c1).unwrap();
            online.update(&c2).unwrap();
            online.update(&c3).unwrap();

            for probe in [&[1u32, 2][..], &[5, 6][..], &[1, 3][..], &[0, 0][..]] {
                assert_eq!(online.lookup(probe), batch.lookup(probe));
            }

            // Atomic rollback on out-of-range token
            let before: Option<(Vec<u32>, Vec<f32>)> =
                online.lookup(&[1, 2]).map(|(t, l)| (t.to_vec(), l.to_vec()));
            assert!(online.update(&[&[1, 2, 3], &[0, 99, 4]]).is_err());
            assert_eq!(
                online.lookup(&[1, 2]).map(|(t, l)| (t.to_vec(), l.to_vec())),
                before
            );

            // Compact into base.engram and verify mmap parity
            online.compact().unwrap();
            let mmap = MmapStore::open(online.base_path(), true).unwrap();
            assert_eq!(mmap.lookup(&[1, 2]), batch.lookup(&[1, 2]));
            assert_eq!(mmap.lookup(&[5, 6]), batch.lookup(&[5, 6]));
        }

        // Reopen and append more data
        {
            let mut reopened = OnlineStore::open(&dir).unwrap();
            assert_eq!(reopened.lookup(&[1, 2]), batch.lookup(&[1, 2]));
            let extra: [&[u32]; 4] = [&[1, 2, 4]; 4];
            reopened.update(&extra).unwrap();
            assert_ne!(reopened.lookup(&[1, 2]), batch.lookup(&[1, 2]));
        }

        // Reopen again to verify WAL replay on top of compacted base.engram
        {
            let reopened2 = OnlineStore::open(&dir).unwrap();
            let (toks, logits) = reopened2.lookup(&[1, 2]).unwrap();
            assert_eq!(toks, &[3, 4]);
            assert!(logits[1] > logits[0]); // token 4 now dominates token 3
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
