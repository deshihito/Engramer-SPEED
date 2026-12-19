"""Fit independent, L1-regularized multinomial logit models in a single batch."""

from __future__ import annotations

from collections.abc import Iterable
from operator import index

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def count_transitions(
    sequences: Iterable[Iterable[int]], vocab_size: int, min_order: int, max_order: int
) -> dict[tuple[int, ...], dict[int, int]]:
    counts: dict[tuple[int, ...], dict[int, int]] = {}
    setdefault = counts.setdefault
    max_ord1 = max_order + 1
    for sequence in sequences:
        # Reset the prefix for each document. Never learn transitions across boundaries.
        ids = tuple(map(index, sequence))
        n = len(ids)
        if n and (min(ids) < 0 or max(ids) >= vocab_size):
            raise ValueError("token IDs must be in [0, vocab_size)")
        upper = max_ord1 if max_ord1 < n else n
        for order in range(min_order, upper):
            for end in range(order, n):
                targets = setdefault(ids[end - order : end], {})
                token = ids[end]
                targets[token] = targets.get(token, 0) + 1
    return counts


def _aggregate_order_windows(
    win: np.ndarray, order: int, max_order: int, bits: int, min_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Sort and count (context, next_token) windows using SIMD uint64 keys when possible."""
    w = order + 1
    total_bits = w * bits
    mask_tok = np.uint64((1 << bits) - 1) if bits < 64 else np.uint64(0xFFFF_FFFF_FFFF_FFFF)

    if total_bits <= 64:
        shifts = np.arange(w - 1, -1, -1, dtype=np.uint64) * np.uint64(bits)
        packed = np.bitwise_or.reduce(win.astype(np.uint64) << shifts, axis=1)
        packed.sort()
        diff = np.empty(len(packed), dtype=bool)
        diff[0] = True
        diff[1:] = packed[1:] != packed[:-1]
        idx = np.flatnonzero(diff)
        uniq = packed[idx]
        counts = np.diff(np.r_[idx, len(packed)]).astype(np.int64)
        tokens = (uniq & mask_tok).astype(np.int32)

        ctx_packed = uniq >> np.uint64(bits)
        ctx_diff = np.empty(len(ctx_packed), dtype=bool)
        ctx_diff[0] = True
        ctx_diff[1:] = ctx_packed[1:] != ctx_packed[:-1]
        ctx_starts = np.flatnonzero(ctx_diff)
        offsets = np.r_[ctx_starts, len(uniq)].astype(np.int64)

        if min_count > 1:
            row_totals = np.add.reduceat(counts, offsets[:-1])
            keep_rows = row_totals >= min_count
            if not keep_rows.any():
                return None
            if not keep_rows.all():
                sizes = np.diff(offsets)
                pick = np.repeat(keep_rows, sizes)
                tokens = tokens[pick]
                counts = counts[pick]
                ctx_starts = ctx_starts[keep_rows]
                kept_sizes = sizes[keep_rows]
                offsets = np.empty(len(kept_sizes) + 1, dtype=np.int64)
                offsets[0] = 0
                np.cumsum(kept_sizes, out=offsets[1:])

        u_ctx = ctx_packed[ctx_starts]
        contexts = np.full((len(u_ctx), max_order), -1, dtype=np.int32)
        c_shifts = np.arange(order - 1, -1, -1, dtype=np.uint64) * np.uint64(bits)
        contexts[:, max_order - order :] = ((u_ctx[:, None] >> c_shifts) & mask_tok).astype(
            np.int32
        )
        return contexts, offsets, tokens, counts

    if total_bits <= 128 and bits <= 32:
        split_col = 64 // bits
        k_lo = w - split_col
        hi_shifts = np.arange(split_col - 1, -1, -1, dtype=np.uint64) * np.uint64(bits)
        lo_shifts = np.arange(k_lo - 1, -1, -1, dtype=np.uint64) * np.uint64(bits)
        hi = np.bitwise_or.reduce(win[:, :split_col].astype(np.uint64) << hi_shifts, axis=1)
        lo = np.bitwise_or.reduce(win[:, split_col:].astype(np.uint64) << lo_shifts, axis=1)

        p1 = np.argsort(lo)
        hi1 = hi[p1]
        lo1 = lo[p1]
        p2 = np.argsort(hi1, kind="stable")
        hi_s = hi1[p2]
        lo_s = lo1[p2]

        diff = np.empty(len(hi_s), dtype=bool)
        diff[0] = True
        diff[1:] = (hi_s[1:] != hi_s[:-1]) | (lo_s[1:] != lo_s[:-1])
        idx = np.flatnonzero(diff)
        u_hi = hi_s[idx]
        u_lo = lo_s[idx]
        counts = np.diff(np.r_[idx, len(hi_s)]).astype(np.int64)
        tokens = (u_lo & mask_tok).astype(np.int32)

        ctx_lo = u_lo >> np.uint64(bits)
        ctx_diff = np.empty(len(u_hi), dtype=bool)
        ctx_diff[0] = True
        ctx_diff[1:] = (u_hi[1:] != u_hi[:-1]) | (ctx_lo[1:] != ctx_lo[:-1])
        ctx_starts = np.flatnonzero(ctx_diff)
        offsets = np.r_[ctx_starts, len(u_hi)].astype(np.int64)

        if min_count > 1:
            row_totals = np.add.reduceat(counts, offsets[:-1])
            keep_rows = row_totals >= min_count
            if not keep_rows.any():
                return None
            if not keep_rows.all():
                sizes = np.diff(offsets)
                pick = np.repeat(keep_rows, sizes)
                tokens = tokens[pick]
                counts = counts[pick]
                ctx_starts = ctx_starts[keep_rows]
                kept_sizes = sizes[keep_rows]
                offsets = np.empty(len(kept_sizes) + 1, dtype=np.int64)
                offsets[0] = 0
                np.cumsum(kept_sizes, out=offsets[1:])

        c_hi = u_hi[ctx_starts]
        c_lo = ctx_lo[ctx_starts]
        contexts = np.full((len(c_hi), max_order), -1, dtype=np.int32)
        start_col = max_order - order
        contexts[:, start_col : start_col + split_col] = (
            (c_hi[:, None] >> hi_shifts) & mask_tok
        ).astype(np.int32)
        rem_cols = order - split_col
        if rem_cols > 0:
            rem_shifts = np.arange(rem_cols - 1, -1, -1, dtype=np.uint64) * np.uint64(bits)
            contexts[:, start_col + split_col :] = (
                (c_lo[:, None] >> rem_shifts) & mask_tok
            ).astype(np.int32)
        return contexts, offsets, tokens, counts

    # General fallback for arbitrarily large max_order and vocab_size
    win_be = np.ascontiguousarray(win, dtype=">u4")
    v = win_be.view(np.dtype((np.void, 4 * w))).ravel()
    perm = np.argsort(v)
    v_s = v[perm]
    diff = np.empty(len(v_s), dtype=bool)
    diff[0] = True
    diff[1:] = v_s[1:] != v_s[:-1]
    idx = np.flatnonzero(diff)
    counts = np.diff(np.r_[idx, len(v_s)]).astype(np.int64)
    uniq_rows = win[perm[idx]].astype(np.int32, copy=False)
    tokens = np.ascontiguousarray(uniq_rows[:, -1])

    ctx_be = np.ascontiguousarray(win_be[perm[idx], :order])
    ctx_v = ctx_be.view(np.dtype((np.void, 4 * order))).ravel()
    ctx_diff = np.empty(len(ctx_v), dtype=bool)
    ctx_diff[0] = True
    ctx_diff[1:] = ctx_v[1:] != ctx_v[:-1]
    ctx_starts = np.flatnonzero(ctx_diff)
    offsets = np.r_[ctx_starts, len(uniq_rows)].astype(np.int64)

    if min_count > 1:
        row_totals = np.add.reduceat(counts, offsets[:-1])
        keep_rows = row_totals >= min_count
        if not keep_rows.any():
            return None
        if not keep_rows.all():
            sizes = np.diff(offsets)
            pick = np.repeat(keep_rows, sizes)
            tokens = tokens[pick]
            counts = counts[pick]
            ctx_starts = ctx_starts[keep_rows]
            kept_sizes = sizes[keep_rows]
            offsets = np.empty(len(kept_sizes) + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(kept_sizes, out=offsets[1:])

    contexts = np.full((len(ctx_starts), max_order), -1, dtype=np.int32)
    contexts[:, max_order - order :] = uniq_rows[ctx_starts, :order]
    return contexts, offsets, tokens, counts


def count_transitions_csr(
    sequences: Iterable[Iterable[int]],
    vocab_size: int,
    min_order: int,
    max_order: int,
    min_count: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized N-gram transition counter emitting padded contexts and CSR arrays directly."""
    docs32: list[np.ndarray] = []
    for sequence in sequences:
        if (
            isinstance(sequence, np.ndarray)
            and sequence.ndim == 1
            and np.issubdtype(sequence.dtype, np.integer)
            and sequence.dtype != np.bool_
        ):
            arr64 = sequence.astype(np.int64, copy=False)
        else:
            arr64 = np.fromiter(map(index, sequence), dtype=np.int64)
        if arr64.size:
            if int(arr64.min()) < 0 or int(arr64.max()) >= vocab_size:
                raise ValueError("token IDs must be in [0, vocab_size)")
            if arr64.size > min_order:
                docs32.append(arr64.astype(np.int32, copy=False))

    if not docs32:
        return (
            np.empty((0, max_order), dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )

    lengths = np.array([d.size for d in docs32], dtype=np.int32)
    flat = np.concatenate(docs32)
    doc_ids = np.repeat(np.arange(len(docs32), dtype=np.int32), lengths)
    bits = max(1, int(vocab_size - 1).bit_length())

    ctx_blocks: list[np.ndarray] = []
    size_blocks: list[np.ndarray] = []
    tok_blocks: list[np.ndarray] = []
    cnt_blocks: list[np.ndarray] = []

    for order in range(min_order, max_order + 1):
        if flat.size <= order:
            break
        valid = doc_ids[order:] == doc_ids[:-order]
        if not valid.any():
            continue
        win = sliding_window_view(flat, order + 1)[valid]
        res = _aggregate_order_windows(win, order, max_order, bits, min_count)
        if res is not None:
            c_blk, off_blk, t_blk, n_blk = res
            ctx_blocks.append(c_blk)
            size_blocks.append(np.diff(off_blk))
            tok_blocks.append(t_blk)
            cnt_blocks.append(n_blk)

    if not ctx_blocks:
        return (
            np.empty((0, max_order), dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )

    contexts = ctx_blocks[0] if len(ctx_blocks) == 1 else np.concatenate(ctx_blocks, axis=0)
    all_sizes = size_blocks[0] if len(size_blocks) == 1 else np.concatenate(size_blocks)
    offsets = np.empty(len(all_sizes) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(all_sizes, out=offsets[1:])
    tokens = tok_blocks[0] if len(tok_blocks) == 1 else np.concatenate(tok_blocks)
    counts = cnt_blocks[0] if len(cnt_blocks) == 1 else np.concatenate(cnt_blocks)
    return contexts, offsets, tokens, counts


def _fit_logits_core(
    counts: np.ndarray, offsets: np.ndarray, vocab_size: int, l1: float
) -> np.ndarray:
    starts = offsets[:-1]
    sizes = np.diff(offsets)
    row = np.repeat(np.arange(len(sizes)), sizes)
    freq = counts / np.add.reduceat(counts, starts)[row]
    lower, upper = freq - l1, freq + l1
    unseen = vocab_size - sizes

    active = lower > 0
    free = vocab_size - np.add.reduceat(active.astype(np.int64), starts)
    a = np.add.reduceat(np.minimum(freq, l1), starts) / np.maximum(1, free)
    invalid = (active & (lower < a[row])) | (upper < a[row])
    retry = (free == 0) | np.logical_or.reduceat(invalid, starts)
    if retry.any():
        pick = retry[row]
        lo = np.full(retry.sum(), l1 / vocab_size)
        hi = np.ones_like(lo)
        left, right = lower[pick], upper[pick]
        group = np.repeat(np.arange(len(lo)), sizes[retry])
        first = np.cumsum(sizes[retry]) - sizes[retry]
        for _ in range(52):
            mid = np.sqrt(lo) * np.sqrt(hi)
            probabilities = np.clip(mid[group], left, right)
            mass = unseen[retry] * mid + np.add.reduceat(probabilities, first)
            lo = np.where(mass < 1, mid, lo)
            hi = np.where(mass < 1, hi, mid)
        a[retry] = hi

    baseline = a[row]
    probabilities = np.clip(baseline, lower, upper)
    logits = np.log(probabilities) - np.log(baseline)
    logits[np.abs(logits) < 1e-12] = 0.0
    return logits.astype(np.float32)


def fit_logits(
    counts: np.ndarray, offsets: np.ndarray, vocab_size: int, l1: float
) -> np.ndarray:
    """Solve L1-penalized softmax regression for one-hot contexts in CSR order.

    f is the within-context empirical distribution. Unobserved tokens have
    fixed zero logits and share a probability a = 1/Z. The L1 subgradient
    conditions give p_i = clip(a, f_i - l1, f_i + l1). The only unknown in
    each row is a, since the probabilities must sum to one.
    """
    counts = np.asarray(counts, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    if counts.size == 0:
        return np.empty(0, dtype=np.float32)

    sizes = np.diff(offsets)
    n_rows = len(sizes)
    if n_rows >= 8:
        single_w = _fit_logits_core(
            np.array([1], dtype=np.int64), np.array([0, 1], dtype=np.int64), vocab_size, l1
        )[0]
        is_multi = sizes > 1
        n_multi = int(is_multi.sum())
        if n_multi == 0:
            return np.full(counts.size, single_w, dtype=np.float32)
        if n_multi < (n_rows * 3) // 4:
            out = np.full(counts.size, single_w, dtype=np.float32)
            m_sizes = sizes[is_multi]
            m_offsets = np.empty(n_multi + 1, dtype=np.int64)
            m_offsets[0] = 0
            np.cumsum(m_sizes, out=m_offsets[1:])
            pick = np.repeat(is_multi, sizes)
            out[pick] = _fit_logits_core(counts[pick], m_offsets, vocab_size, l1)
            return out

    return _fit_logits_core(counts, offsets, vocab_size, l1)
