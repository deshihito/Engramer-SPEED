"""Optional zero-dependency native Rust bridge (`libengramer_core`) with automatic Pure Python fallback."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_LIB = None
_TRIED = False


def _candidate_paths() -> list[Path]:
    names = {
        "darwin": ["libengramer_core.dylib"],
        "win32": ["engramer_core.dll", "libengramer_core.dll"],
    }.get(sys.platform, ["libengramer_core.so"])

    out: list[Path] = []
    env_path = os.environ.get("ENGRAMER_NATIVE_LIB")
    if env_path:
        out.append(Path(env_path))

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    search_dirs = [
        here,
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
    ]
    for d in search_dirs:
        for name in names:
            out.append(d / name)
    return out


def load_native():
    """Load `libengramer_core` once if present; otherwise return None (graceful fallback)."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    for p in _candidate_paths():
        if p.is_file():
            try:
                lib = ctypes.CDLL(str(p))
                lib.engramer_open.argtypes = [ctypes.c_char_p, ctypes.c_bool]
                lib.engramer_open.restype = ctypes.c_void_p

                lib.engramer_close.argtypes = [ctypes.c_void_p]
                lib.engramer_close.restype = None

                lib.engramer_num_contexts.argtypes = [ctypes.c_void_p]
                lib.engramer_num_contexts.restype = ctypes.c_uint32

                lib.engramer_nnz.argtypes = [ctypes.c_void_p]
                lib.engramer_nnz.restype = ctypes.c_uint32

                lib.engramer_lookup.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                ]
                lib.engramer_lookup.restype = ctypes.c_size_t

                lib.engramer_lookup_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_float,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                ]
                lib.engramer_lookup_batch.restype = ctypes.c_size_t

                lib.engramer_save_csr.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_uint32,
                    ctypes.c_uint8,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                ]
                lib.engramer_save_csr.restype = ctypes.c_int32

                lib.engramer_solve_residual.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.engramer_solve_residual.restype = ctypes.c_int32

                lib.engramer_solve_residual_prenorm.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.engramer_solve_residual_prenorm.restype = ctypes.c_int32

                _LIB = lib
                return _LIB
            except OSError:
                continue
    return None


def native_available() -> bool:
    return load_native() is not None


def solve_residual_native(
    logits: np.ndarray, tokens: np.ndarray, counts: np.ndarray, l1: float
) -> np.ndarray | None:
    lib = load_native()
    if lib is None:
        return None
    z = np.ascontiguousarray(logits, dtype=np.float32)
    t = np.ascontiguousarray(tokens, dtype=np.uint32)
    c = np.ascontiguousarray(counts, dtype=np.float64)
    if z.ndim != 1 or t.ndim != 1 or c.ndim != 1 or len(t) != len(c) or len(t) == 0:
        return None
    out = np.empty(len(t), dtype=np.float32)
    rc = lib.engramer_solve_residual(
        z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        z.size,
        t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        t.size,
        float(l1),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out if rc == 0 else None


def save_engram_csr(
    path: str | Path,
    vocab_size: int,
    max_order: int,
    contexts: np.ndarray,
    lengths: np.ndarray,
    offsets: np.ndarray,
    tokens: np.ndarray,
    logits: np.ndarray,
) -> None:
    lib = load_native()
    if lib is None:
        raise RuntimeError("engramer-core native library is not built or not found")
    ctx = np.ascontiguousarray(contexts, dtype=np.uint32)
    lens = np.ascontiguousarray(lengths, dtype=np.uint8)
    offs = np.ascontiguousarray(offsets, dtype=np.uint32)
    toks = np.ascontiguousarray(tokens, dtype=np.uint32)
    logs = np.ascontiguousarray(logits, dtype=np.float32)
    rc = lib.engramer_save_csr(
        str(Path(path)).encode("utf-8"),
        int(vocab_size),
        int(max_order),
        ctx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(lens),
        offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        logs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(toks),
    )
    if rc != 0:
        raise RuntimeError(f"engramer_save_csr failed with code {rc}")


class MmapEngramNative:
    """Zero-copy `.engram` v1 reader backed by Rust `engramer-core`."""

    def __init__(self, path: str | Path, verify_payload_crc: bool = False):
        lib = load_native()
        if lib is None:
            raise RuntimeError("engramer-core native library is not built or not found")
        self._lib = lib
        h = lib.engramer_open(str(Path(path)).encode("utf-8"), bool(verify_payload_crc))
        if not h:
            raise OSError(f"failed to open .engram v1 file: {path}")
        self._handle = h

    @property
    def num_contexts(self) -> int:
        return int(self._lib.engramer_num_contexts(self._handle))

    @property
    def nnz(self) -> int:
        return int(self._lib.engramer_nnz(self._handle))

    def lookup(self, context) -> dict[int, float]:
        if not context:
            return {}
        arr = np.ascontiguousarray(context, dtype=np.uint32)
        tok_ptr = ctypes.POINTER(ctypes.c_uint32)()
        log_ptr = ctypes.POINTER(ctypes.c_float)()
        n = self._lib.engramer_lookup(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            arr.size,
            ctypes.byref(tok_ptr),
            ctypes.byref(log_ptr),
        )
        if n == 0:
            return {}
        return {int(tok_ptr[i]): float(log_ptr[i]) for i in range(n)}

    def lookup_batch(
        self, batch_ids: np.ndarray, strength: float = 1.0, max_entries: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(batch_ids, dtype=np.uint32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return (
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
            )
        bsz, seq_len = arr.shape
        cap = max_entries if max_entries is not None else max(bsz * 16, 64)
        out_rows = np.empty(cap, dtype=np.uint32)
        out_toks = np.empty(cap, dtype=np.uint32)
        out_dels = np.empty(cap, dtype=np.float32)
        n = int(
            self._lib.engramer_lookup_batch(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                bsz,
                seq_len,
                float(strength),
                out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_dels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cap,
            )
        )
        return out_rows[:n], out_toks[:n], out_dels[:n]

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.engramer_close(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


def save_engram_adapter(path: str | Path, adapter) -> None:
    """Export an `EngramAdapter` directly to a `.engram` v1 zero-copy `mmap` file."""
    ctx_raw = np.asarray(adapter._contexts, dtype=np.int32)
    n_ctx, max_order = ctx_raw.shape
    lengths = (ctx_raw >= 0).sum(axis=1).astype(np.uint8)
    left_ctx = np.zeros((n_ctx, max_order), dtype=np.uint32)
    for row_i in range(n_ctx):
        ln = int(lengths[row_i])
        if ln > 0:
            left_ctx[row_i, :ln] = ctx_raw[row_i, max_order - ln :].astype(np.uint32)
    save_engram_csr(
        path,
        int(adapter.config.vocab_size),
        int(max_order),
        left_ctx,
        lengths,
        adapter._offsets,
        adapter._tokens,
        adapter._weights,
    )
