"""Tests for the Python <-> Rust engramer-core native bridge and .engram v1 mmap store."""

import numpy as np
import pytest

from engramer import EngramAdapter
from engramer._native import (
    MmapEngramNative,
    native_available,
    save_engram_adapter,
    solve_residual_native,
)
from engramer.residual import solve_residual


def test_native_bridge_and_engram_roundtrip(tmp_path):
    if not native_available():
        pytest.skip("libengramer_core not built in this environment")

    docs = [[1, 2, 3, 4], [1, 2, 3, 5], [7, 8, 9]]
    ad = EngramAdapter.fit(docs, vocab_size=32, max_order=4, l1=0.05)

    out_file = tmp_path / "test.engram"
    save_engram_adapter(out_file, ad)

    with MmapEngramNative(out_file, verify_payload_crc=True) as mm:
        assert mm.num_contexts == ad.num_contexts
        assert mm.nnz == ad.nnz
        for q in [[1, 2, 3], [1, 2], [7, 8], [99, 1, 2, 3], [29, 30]]:
            got = mm.lookup(q)
            exp = ad.lookup(q)
            assert set(got.keys()) == set(exp.keys())
            for k in exp:
                assert got[k] == pytest.approx(exp[k], abs=1e-6)


def test_native_solve_residual_matches_python():
    if not native_available():
        pytest.skip("libengramer_core not built in this environment")

    rng = np.random.default_rng(7)
    for _ in range(10):
        z = rng.normal(0.0, 3.0, 64).astype(np.float32)
        t = np.array([2, 11, 40], dtype=np.uint32)
        c = np.array([5.0, 2.0, 1.0], dtype=np.float64)
        w_nat = solve_residual_native(z, t, c, 0.05)
        w_py = solve_residual(z, t, c, 0.05)
        assert w_nat is not None
        np.testing.assert_allclose(w_nat, w_py, atol=1e-5)
