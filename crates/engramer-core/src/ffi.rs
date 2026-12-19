//! C-ABI exports for zero-copy `.engram` v1 lookup, KKT residual solving,
//! and batch lookup from C/C++ (e.g. llama.cpp) and Python ctypes.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::hash_table::SwissTable;
use crate::kkt_solver::{solve_residual, solve_residual_prenormalized};
use crate::mmap_store::MmapStore;

/// Opaque handle to an open `.engram` v1 `MmapStore`.
pub struct EngramerHandle {
    store: MmapStore,
}

/// Open a `.engram` v1 file via `mmap`. Returns null on error.
///
/// # Safety
/// `path_utf8` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn engramer_open(
    path_utf8: *const c_char,
    verify_payload_crc: bool,
) -> *mut EngramerHandle {
    if path_utf8.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_str) = CStr::from_ptr(path_utf8).to_str() else {
        return std::ptr::null_mut();
    };
    match MmapStore::open(path_str, verify_payload_crc) {
        Ok(store) => Box::into_raw(Box::new(EngramerHandle { store })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Close and unmap a handle previously returned by `engramer_open`.
///
/// # Safety
/// `handle` must be null or a pointer returned by `engramer_open` that has not been freed.
#[no_mangle]
pub unsafe extern "C" fn engramer_close(handle: *mut EngramerHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Return the number of stored N-gram contexts (0 if `handle` is null).
///
/// # Safety
/// `handle` must be null or a valid pointer from `engramer_open`.
#[no_mangle]
pub unsafe extern "C" fn engramer_num_contexts(handle: *const EngramerHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).store.num_contexts()
}

/// Return the number of non-zero `(context, next_token)` entries (0 if `handle` is null).
///
/// # Safety
/// `handle` must be null or a valid pointer from `engramer_open`.
#[no_mangle]
pub unsafe extern "C" fn engramer_nnz(handle: *const EngramerHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).store.nnz()
}

/// Zero-allocation longest-suffix lookup.
///
/// On hit, writes pointers to the read-only `mmap` token and logit slices into
/// `out_tokens` and `out_logits`, and returns the slice length (`>= 1`).
/// On miss or invalid arguments, returns `0`.
///
/// # Safety
/// - `handle` must be valid.
/// - `context_ptr` must be valid for `context_len` `u32` elements.
/// - `out_tokens` and `out_logits` must be non-null writable pointers.
#[no_mangle]
pub unsafe extern "C" fn engramer_lookup(
    handle: *const EngramerHandle,
    context_ptr: *const u32,
    context_len: usize,
    out_tokens: *mut *const u32,
    out_logits: *mut *const f32,
) -> usize {
    if handle.is_null()
        || context_ptr.is_null()
        || context_len == 0
        || out_tokens.is_null()
        || out_logits.is_null()
    {
        return 0;
    }
    let ctx = std::slice::from_raw_parts(context_ptr, context_len);
    match (*handle).store.lookup(ctx) {
        Some((toks, logits)) => {
            *out_tokens = toks.as_ptr();
            *out_logits = logits.as_ptr();
            toks.len()
        }
        None => {
            *out_tokens = std::ptr::null();
            *out_logits = std::ptr::null();
            0
        }
    }
}

/// Build and save a `.engram` v1 file directly from flat CSR arrays.
/// Returns `0` on success, negative error code on failure.
///
/// # Safety
/// All slice pointers must be valid for their declared lengths and `path_utf8` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn engramer_save_csr(
    path_utf8: *const c_char,
    vocab_size: u32,
    max_order: u8,
    contexts_ptr: *const u32,
    lengths_ptr: *const u8,
    num_contexts: usize,
    csr_offsets_ptr: *const u32,
    csr_tokens_ptr: *const u32,
    csr_logits_ptr: *const f32,
    nnz: usize,
) -> i32 {
    if path_utf8.is_null() || csr_offsets_ptr.is_null() {
        return -1;
    }
    let Ok(path_str) = CStr::from_ptr(path_utf8).to_str() else {
        return -2;
    };
    let contexts = if num_contexts == 0 {
        &[][..]
    } else if contexts_ptr.is_null() {
        return -3;
    } else {
        std::slice::from_raw_parts(contexts_ptr, num_contexts * (max_order as usize))
    };
    let lengths = if num_contexts == 0 {
        &[][..]
    } else if lengths_ptr.is_null() {
        return -4;
    } else {
        std::slice::from_raw_parts(lengths_ptr, num_contexts)
    };
    let csr_offsets = std::slice::from_raw_parts(csr_offsets_ptr, num_contexts + 1).to_vec();
    let csr_tokens = if nnz == 0 {
        Vec::new()
    } else if csr_tokens_ptr.is_null() {
        return -5;
    } else {
        std::slice::from_raw_parts(csr_tokens_ptr, nnz).to_vec()
    };
    let csr_logits = if nnz == 0 {
        Vec::new()
    } else if csr_logits_ptr.is_null() {
        return -6;
    } else {
        std::slice::from_raw_parts(csr_logits_ptr, nnz).to_vec()
    };

    let Ok(table) = SwissTable::from_csr(
        vocab_size,
        max_order,
        contexts,
        lengths,
        csr_offsets,
        csr_tokens,
        csr_logits,
    ) else {
        return -7;
    };
    match MmapStore::save(path_str, &table) {
        Ok(()) => 0,
        Err(_) => -8,
    }
}

/// Exact KKT residual solver C-ABI over raw `f32` reference logits `[0..vocab_size)`.
/// Writes `k` `f32` weights into `out_weights`. Returns `0` on success, `< 0` on error.
///
/// # Safety
/// Pointer arguments must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn engramer_solve_residual(
    logits_ptr: *const f32,
    vocab_size: usize,
    tokens_ptr: *const u32,
    counts_ptr: *const f64,
    k: usize,
    l1: f64,
    out_weights: *mut f32,
) -> i32 {
    if logits_ptr.is_null() || tokens_ptr.is_null() || counts_ptr.is_null() || out_weights.is_null() {
        return -1;
    }
    let logits = std::slice::from_raw_parts(logits_ptr, vocab_size);
    let tokens = std::slice::from_raw_parts(tokens_ptr, k);
    let counts = std::slice::from_raw_parts(counts_ptr, k);
    match solve_residual(logits, tokens, counts, l1) {
        Ok(w) => {
            std::ptr::copy_nonoverlapping(w.as_ptr(), out_weights, k);
            0
        }
        Err(_) => -2,
    }
}

/// Exact KKT residual solver C-ABI for pre-normalized log-probabilities `zt[0..k)`.
///
/// # Safety
/// Pointer arguments must be valid for length `k`.
#[no_mangle]
pub unsafe extern "C" fn engramer_solve_residual_prenorm(
    zt_ptr: *const f64,
    k: usize,
    outside: f64,
    z_min_norm: f64,
    z_max_norm: f64,
    counts_ptr: *const f64,
    l1: f64,
    out_weights: *mut f32,
) -> i32 {
    if zt_ptr.is_null() || counts_ptr.is_null() || out_weights.is_null() || k == 0 {
        return -1;
    }
    let zt = std::slice::from_raw_parts(zt_ptr, k);
    let counts = std::slice::from_raw_parts(counts_ptr, k);
    let w = solve_residual_prenormalized(zt, outside, z_min_norm, z_max_norm, counts, l1);
    std::ptr::copy_nonoverlapping(w.as_ptr(), out_weights, k);
    0
}


/// Batch lookup over a contiguous `[batch_size, seq_len]` token matrix.
///
/// Writes sparse triplets `(out_rows[i], out_tokens[i], out_deltas[i] * strength)`
/// up to `max_entries`. Returns the number of triplets written.
///
/// # Safety
/// All non-null pointers must be valid for their declared capacities.
#[no_mangle]
pub unsafe extern "C" fn engramer_lookup_batch(
    handle: *const EngramerHandle,
    batch_ids: *const u32,
    batch_size: usize,
    seq_len: usize,
    strength: f32,
    out_rows: *mut u32,
    out_tokens: *mut u32,
    out_deltas: *mut f32,
    max_entries: usize,
) -> usize {
    if handle.is_null()
        || batch_ids.is_null()
        || batch_size == 0
        || seq_len == 0
        || out_rows.is_null()
        || out_tokens.is_null()
        || out_deltas.is_null()
        || max_entries == 0
    {
        return 0;
    }
    let view = (*handle).store.as_view();
    let ids = std::slice::from_raw_parts(batch_ids, batch_size * seq_len);
    let rows_buf = std::slice::from_raw_parts_mut(out_rows, max_entries);
    let toks_buf = std::slice::from_raw_parts_mut(out_tokens, max_entries);
    let dels_buf = std::slice::from_raw_parts_mut(out_deltas, max_entries);

    let mut written = 0usize;
    for r in 0..batch_size {
        let row = &ids[r * seq_len..(r + 1) * seq_len];
        if let Some((toks, logits)) = view.lookup(row) {
            for (&t, &w) in toks.iter().zip(logits.iter()) {
                if written >= max_entries {
                    return written;
                }
                rows_buf[written] = r as u32;
                toks_buf[written] = t;
                dels_buf[written] = w * strength;
                written += 1;
            }
        }
    }
    written
}
