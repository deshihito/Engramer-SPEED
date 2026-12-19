//! C-ABI exports for zero-copy `.engram` v1 lookup from C/C++ (e.g. llama.cpp) and ctypes.

use std::ffi::CStr;
use std::os::raw::c_char;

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
