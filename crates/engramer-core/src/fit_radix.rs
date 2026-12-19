//! Parallel LSD Radix Sort N-gram counting & direct CSR + L1-softmax fitting.
//!
//! Zero external dependencies: uses `std::thread::scope` to process orders
//! `min_order..=max_order` concurrently and runs byte-minimal LSD Radix Sort
//! directly over packed `u128` transition keys.

use std::fmt;

use crate::hash_table::{BuildError, SwissTable, MAX_FIXED_ORDER};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitError {
    InvalidParams(&'static str),
    TokenOutOfRange { token: u32, vocab_size: u32 },
    Build(BuildError),
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitError::InvalidParams(msg) => write!(f, "invalid fit parameters: {msg}"),
            FitError::TokenOutOfRange { token, vocab_size } => {
                write!(f, "token ID {token} out of range [0, {vocab_size})")
            }
            FitError::Build(e) => write!(f, "table build error: {e}"),
        }
    }
}

impl std::error::Error for FitError {}

impl From<BuildError> for FitError {
    fn from(e: BuildError) -> Self {
        FitError::Build(e)
    }
}

/// Byte-minimal 8-bit LSD Radix Sort over `u128` keys using only `num_bytes` low bytes.
fn radix_sort_u128(keys: &mut Vec<u128>, num_bytes: usize) {
    let n = keys.len();
    if n <= 64 {
        keys.sort_unstable();
        return;
    }
    let mut scratch = vec![0u128; n];
    let mut in_scratch = false;

    for byte_idx in 0..num_bytes {
        let shift = byte_idx * 8;
        let (src, dst): (&[u128], &mut [u128]) = if in_scratch {
            (scratch.as_slice(), keys.as_mut_slice())
        } else {
            (keys.as_slice(), scratch.as_mut_slice())
        };
        let mut counts = [0usize; 256];
        for &k in src {
            counts[((k >> shift) & 0xFF) as usize] += 1;
        }
        let mut non_zero = 0usize;
        for &c in &counts {
            if c == n {
                non_zero = 1;
                break;
            }
            if c > 0 {
                non_zero += 2;
                break;
            }
        }
        if non_zero == 1 {
            continue;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &k in src {
            let b = ((k >> shift) & 0xFF) as usize;
            let pos = counts[b];
            counts[b] = pos + 1;
            dst[pos] = k;
        }
        in_scratch = !in_scratch;
    }

    if in_scratch {
        *keys = scratch;
    }
}

/// Precomputed scalar logit for single-continuation rows (`size == 1`), matching `_fit.py::fit_logits`.
#[inline]
fn single_continuation_logit(vocab_size: u32, l1: f64) -> Option<f32> {
    if vocab_size <= 1 {
        return None;
    }
    let lower = 1.0 - l1;
    if lower <= 0.0 {
        return None;
    }
    let a = l1 / (vocab_size as f64 - 1.0);
    if lower < a {
        return None;
    }
    let logit = lower.ln() - a.ln();
    Some(if logit.abs() < 1e-12 { 0.0 } else { logit as f32 })
}

/// Solve L1-penalized softmax regression for one CSR row (`counts` slice),
/// matching `engramer/_fit.py::fit_logits` exactly.
#[inline]
pub fn fit_logits_row(
    counts: &[u32],
    vocab_size: u32,
    l1: f64,
    single_logit: Option<f32>,
    out: &mut Vec<f32>,
) {
    let k = counts.len();
    if k == 1 {
        if let Some(val) = single_logit {
            out.push(val);
            return;
        }
    }

    let total: f64 = counts.iter().map(|&c| c as f64).sum();
    let inv_total = 1.0 / total;
    let unseen = (vocab_size as usize).saturating_sub(k) as f64;

    // Fast active-set pass
    let mut active_cnt = 0usize;
    let mut min_sum = 0.0f64;
    for &c in counts {
        let f = (c as f64) * inv_total;
        if f - l1 > 0.0 {
            active_cnt += 1;
        }
        min_sum += f.min(l1);
    }
    let free = (vocab_size as usize).saturating_sub(active_cnt);
    let mut a = if free > 0 { min_sum / (free as f64) } else { 0.0 };

    let mut need_retry = free == 0;
    if !need_retry {
        for &c in counts {
            let f = (c as f64) * inv_total;
            let lo = f - l1;
            let hi = f + l1;
            if (lo > 0.0 && lo < a) || hi < a {
                need_retry = true;
                break;
            }
        }
    }

    if need_retry {
        let mut lo = l1 / (vocab_size as f64);
        let mut hi = 1.0f64;
        for _ in 0..52 {
            let mid = lo.sqrt() * hi.sqrt();
            let mut mass = unseen * mid;
            for &c in counts {
                let f = (c as f64) * inv_total;
                let p = mid.clamp(f - l1, f + l1);
                mass += p;
            }
            if mass < 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        a = hi;
    }

    let log_a = a.ln();
    for &c in counts {
        let f = (c as f64) * inv_total;
        let p = a.clamp(f - l1, f + l1);
        let mut val = p.ln() - log_a;
        if val.abs() < 1e-12 {
            val = 0.0;
        }
        out.push(val as f32);
    }
}

struct OrderChunk {
    contexts: Vec<u32>,
    lengths: Vec<u8>,
    row_sizes: Vec<u32>,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

fn process_order(
    flat_tokens: &[u32],
    doc_offsets: &[u32],
    order: usize,
    max_order: usize,
    bits_per_tok: u32,
    vocab_size: u32,
    min_count: u32,
    l1: f64,
    single_logit: Option<f32>,
) -> OrderChunk {
    // Count exact number of transitions for this order to preallocate once.
    let mut total_trans = 0usize;
    for w in doc_offsets.windows(2) {
        let len = (w[1] - w[0]) as usize;
        if len > order {
            total_trans += len - order;
        }
    }
    if total_trans == 0 {
        return OrderChunk {
            contexts: Vec::new(),
            lengths: Vec::new(),
            row_sizes: Vec::new(),
            tokens: Vec::new(),
            logits: Vec::new(),
        };
    }

    let mut keys = Vec::with_capacity(total_trans);
    let mask = (1u128 << bits_per_tok) - 1;
    let tok_shift = bits_per_tok;

    for w in doc_offsets.windows(2) {
        let doc = &flat_tokens[w[0] as usize..w[1] as usize];
        if doc.len() <= order {
            continue;
        }
        // Maintain rolling packed window of (order + 1) tokens
        for end in order..doc.len() {
            let mut key = 0u128;
            for j in (end - order)..=end {
                key = (key << tok_shift) | (doc[j] as u128);
            }
            keys.push(key);
        }
    }

    let total_bits = (order + 1) * (bits_per_tok as usize);
    let num_bytes = total_bits.div_ceil(8);
    radix_sort_u128(&mut keys, num_bytes);

    let mut contexts = Vec::new();
    let mut lengths = Vec::new();
    let mut row_sizes = Vec::new();
    let mut csr_tokens = Vec::new();
    let mut csr_logits = Vec::new();

    let mut row_toks: Vec<u32> = Vec::with_capacity(16);
    let mut row_cnts: Vec<u32> = Vec::with_capacity(16);

    let n = keys.len();
    let mut i = 0usize;
    while i < n {
        let ctx_key = keys[i] >> tok_shift;
        row_toks.clear();
        row_cnts.clear();
        let mut ctx_total = 0u32;

        while i < n && (keys[i] >> tok_shift) == ctx_key {
            let full = keys[i];
            let next_tok = (full & mask) as u32;
            let start_i = i;
            i += 1;
            while i < n && keys[i] == full {
                i += 1;
            }
            let cnt = (i - start_i) as u32;
            row_toks.push(next_tok);
            row_cnts.push(cnt);
            ctx_total += cnt;
        }

        if ctx_total < min_count {
            continue;
        }

        // Unpack context tokens in left-to-right order into `max_order`-strided row
        let mut row = [0u32; MAX_FIXED_ORDER];
        let mut tmp = ctx_key;
        for pos in (0..order).rev() {
            row[pos] = (tmp & mask) as u32;
            tmp >>= tok_shift;
        }
        contexts.extend_from_slice(&row[..max_order]);
        lengths.push(order as u8);
        row_sizes.push(row_toks.len() as u32);
        csr_tokens.extend_from_slice(&row_toks);
        fit_logits_row(&row_cnts, vocab_size, l1, single_logit, &mut csr_logits);
    }

    OrderChunk {
        contexts,
        lengths,
        row_sizes,
        tokens: csr_tokens,
        logits: csr_logits,
    }
}

/// Fit an N-gram `SwissTable` directly from a flattened token buffer + document offsets.
///
/// Parallelizes across `min_order..=max_order` using `std::thread::scope`.
pub fn fit_from_flat_docs(
    flat_tokens: &[u32],
    doc_offsets: &[u32],
    vocab_size: u32,
    min_order: u8,
    max_order: u8,
    min_count: u32,
    l1: f64,
) -> Result<SwissTable, FitError> {
    if vocab_size < 2 {
        return Err(FitError::InvalidParams("vocab_size must be >= 2"));
    }
    if min_order == 0 || max_order < min_order || (max_order as usize) > MAX_FIXED_ORDER {
        return Err(FitError::InvalidParams("orders must satisfy 1 <= min_order <= max_order <= 4"));
    }
    if min_count == 0 {
        return Err(FitError::InvalidParams("min_count must be >= 1"));
    }
    if !l1.is_finite() || l1 <= 0.0 || l1 >= 1.0 {
        return Err(FitError::InvalidParams("l1 must be in (0, 1)"));
    }
    if doc_offsets.is_empty() || doc_offsets[0] != 0 || *doc_offsets.last().unwrap() as usize != flat_tokens.len() {
        return Err(FitError::InvalidParams("invalid doc_offsets"));
    }
    for &t in flat_tokens {
        if t >= vocab_size {
            return Err(FitError::TokenOutOfRange { token: t, vocab_size });
        }
    }

    let bits_per_tok = (32 - (vocab_size - 1).leading_zeros()).max(1);
    if ((max_order as u32) + 1) * bits_per_tok > 128 {
        return Err(FitError::InvalidParams("vocab_size * (max_order + 1) exceeds 128-bit packed key"));
    }

    let single_logit = single_continuation_logit(vocab_size, l1);
    let orders: Vec<usize> = (min_order as usize..=max_order as usize).collect();

    let chunks: Vec<OrderChunk> = std::thread::scope(|s| {
        let handles: Vec<_> = orders
            .iter()
            .map(|&order| {
                s.spawn(move || {
                    process_order(
                        flat_tokens,
                        doc_offsets,
                        order,
                        max_order as usize,
                        bits_per_tok,
                        vocab_size,
                        min_count,
                        l1,
                        single_logit,
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("order worker panicked")).collect()
    });

    let total_ctx: usize = chunks.iter().map(|c| c.lengths.len()).sum();
    let total_nnz: usize = chunks.iter().map(|c| c.tokens.len()).sum();

    let mut contexts = Vec::with_capacity(total_ctx * (max_order as usize));
    let mut lengths = Vec::with_capacity(total_ctx);
    let mut csr_offsets = Vec::with_capacity(total_ctx + 1);
    let mut csr_tokens = Vec::with_capacity(total_nnz);
    let mut csr_logits = Vec::with_capacity(total_nnz);

    let mut cur = 0u32;
    csr_offsets.push(0);
    for ch in chunks {
        contexts.extend_from_slice(&ch.contexts);
        lengths.extend_from_slice(&ch.lengths);
        for sz in ch.row_sizes {
            cur += sz;
            csr_offsets.push(cur);
        }
        csr_tokens.extend_from_slice(&ch.tokens);
        csr_logits.extend_from_slice(&ch.logits);
    }

    Ok(SwissTable::from_csr(
        vocab_size,
        max_order,
        &contexts,
        &lengths,
        csr_offsets,
        csr_tokens,
        csr_logits,
    )?)
}

/// Convenience wrapper accepting a slice of token slices (`&[&[u32]]`).
pub fn fit_from_docs(
    docs: &[&[u32]],
    vocab_size: u32,
    min_order: u8,
    max_order: u8,
    min_count: u32,
    l1: f64,
) -> Result<SwissTable, FitError> {
    let total_len: usize = docs.iter().map(|d| d.len()).sum();
    let mut flat = Vec::with_capacity(total_len);
    let mut offsets = Vec::with_capacity(docs.len() + 1);
    offsets.push(0u32);
    for d in docs {
        flat.extend_from_slice(d);
        offsets.push(flat.len() as u32);
    }
    fit_from_flat_docs(&flat, &offsets, vocab_size, min_order, max_order, min_count, l1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_matches_reference_formula_and_respects_boundaries() {
        let d1 = [1u32, 2, 3];
        let d2 = [1u32, 2, 4];
        let d3 = [1u32, 2, 3];
        let tbl = fit_from_docs(&[&d1, &d2, &d3], 16, 1, 2, 1, 0.05).unwrap();

        // Context [1, 2] saw 3 twice and 4 once -> freq = [2/3, 1/3]
        let (toks, logits) = tbl.lookup(&[1, 2]).unwrap();
        assert_eq!(toks, &[3, 4]);
        // Verify L1 KKT optimality on [1, 2]:
        let mut z = vec![0.0f64; 16];
        for (&t, &w) in toks.iter().zip(logits.iter()) {
            z[t as usize] = w as f64;
        }
        let max_z = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = z.iter().map(|&v| (v - max_z).exp()).sum();
        let p3 = (z[3] - max_z).exp() / sum_e;
        let p4 = (z[4] - max_z).exp() / sum_e;
        assert!(((p3 - 2.0 / 3.0) + 0.05).abs() < 1e-5);
        assert!(((p4 - 1.0 / 3.0) + 0.05).abs() < 1e-5);

        // Document boundary: [3, 1] must NOT exist
        assert_eq!(tbl.lookup(&[3, 1]).map(|(t, _)| t), tbl.lookup(&[1]).map(|(t, _)| t));
    }

    #[test]
    fn min_count_and_full_vocab_bisection_fallback() {
        // Full vocab (vocab_size=3, all 3 tokens observed -> free == 0 -> bisection fallback)
        let d1 = [0u32, 0];
        let d2 = [0u32, 1];
        let d3 = [0u32, 2];
        let d4 = [0u32, 0];
        let tbl = fit_from_docs(&[&d1, &d2, &d3, &d4], 3, 1, 1, 2, 0.05).unwrap();
        let (toks, logits) = tbl.lookup(&[0]).unwrap();
        assert_eq!(toks, &[0, 1, 2]);
        assert!(logits.iter().all(|w| w.is_finite()));
        assert!(logits[0] > logits[1]);
    }

    #[test]
    fn rejects_out_of_range_token() {
        let d = [1u32, 99];
        let err = fit_from_docs(&[&d], 16, 1, 2, 1, 0.05).unwrap_err();
        assert_eq!(err, FitError::TokenOutOfRange { token: 99, vocab_size: 16 });
    }
}
