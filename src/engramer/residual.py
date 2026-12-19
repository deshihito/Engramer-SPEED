"""L1 multinomial memory with frozen, suffix-conditioned reference logits."""

from __future__ import annotations

import math
from inspect import signature
from itertools import groupby

import numpy as np


def _solve_prenormalized(
    zt: np.ndarray, outside: float, z_min_norm: float, z_max_norm: float, counts, l1: float
) -> np.ndarray:
    k = len(zt)
    if k == 1 and outside > -math.inf and 0.0 < l1 < 1.0:
        z0 = float(zt[0])
        ll0 = math.log(1.0 - l1)
        if z0 >= ll0:
            return np.zeros(1, dtype=np.float32)
        w0 = ll0 - (z0 + math.log(l1) - outside)
        return np.array([0.0 if abs(w0) < 1e-10 else w0], dtype=np.float32)

    f = np.asarray(counts, dtype=np.float64)
    f = f / f.sum()
    lower = np.maximum(f - l1, 0.0)
    upper = f + l1

    # Fast exact piecewise-linear breakpoint solver in probability space when free of underflow
    if float(zt.min()) > -650.0 and (outside == -math.inf or outside > -650.0):
        p0 = np.exp(zt)
        p_out = 0.0 if outside == -math.inf else math.exp(outside)
        if np.all(p0 > 0.0):
            # Evaluate at a = 1 (mid = 0) first: common case when base model already agrees
            clipped1 = np.clip(p0, lower, upper)
            mass1 = float(clipped1.sum()) + p_out
            if abs(mass1 - 1.0) <= 1e-13:
                with np.errstate(divide="ignore"):
                    w = np.log(clipped1) - zt
                w[np.abs(w) < 1e-10] = 0.0
                return w.astype(np.float32)

            # Collect all 2*k kink breakpoints {lower_i / p0_i, upper_i / p0_i}
            bps = np.unique(np.concatenate(([0.0], lower / p0, upper / p0)))
            # Binary search over the <= 2*k+1 breakpoints, then exact linear interpolation!
            lo_idx, hi_idx = 0, len(bps) - 1
            while lo_idx + 1 < hi_idx:
                mid_idx = (lo_idx + hi_idx) >> 1
                a_test = float(bps[mid_idx])
                m_test = float(np.clip(a_test * p0, lower, upper).sum()) + p_out * a_test
                if m_test < 1.0:
                    lo_idx = mid_idx
                else:
                    hi_idx = mid_idx

            a_hi = float(bps[hi_idx])
            m_hi = float(np.clip(a_hi * p0, lower, upper).sum()) + p_out * a_hi
            if m_hi < 1.0 and p_out > 0.0:
                # Above all upper/lower kinks: active tokens saturated at upper, slope is p_out
                a_star = a_hi + (1.0 - m_hi) / p_out
            else:
                a_lo = float(bps[lo_idx])
                a_mid = 0.5 * (a_lo + a_hi)
                # Inside (a_lo, a_hi), active mask is constant so M(a) = const_mass + slope * a!
                below = (a_mid * p0) < lower
                above = (a_mid * p0) > upper
                free = ~(below | above)
                const_mass = float(lower[below].sum() + upper[above].sum())
                slope = p_out + float(p0[free].sum())
                a_star = (1.0 - const_mass) / slope if slope > 0.0 else a_hi

            if a_star > 0.0 and math.isfinite(a_star):
                log_a = math.log(a_star)
                with np.errstate(divide="ignore"):
                    ll, lu = np.log(lower), np.log(upper)
                ref = zt + log_a
                w = np.clip(ref, ll, lu) - ref
                w[np.abs(w) < 1e-10] = 0.0
                return w.astype(np.float32)

    # Log-space bisection fallback for extreme underflow regimes (e.g. z = -1000)
    with np.errstate(divide="ignore"):
        ll, lu = np.log(lower), np.log(upper)
    lo = min(-40.0, -40.0 - z_max_norm)
    hi = 40.0 - z_min_norm
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        p = np.clip(zt + mid, ll, lu)
        mass = float(np.logaddexp(np.logaddexp.reduce(p), outside + mid))
        if mass < 0.0:
            lo = mid
        else:
            hi = mid
    reference = zt + 0.5 * (lo + hi)
    w = np.clip(reference, ll, lu) - reference
    w[np.abs(w) < 1e-10] = 0.0
    return w.astype(np.float32)


def solve_residual(logits, tokens, counts, l1):
    """Exact KKT solution for one shared reference distribution per context.

    Only observed target columns may change. Work in log space to avoid
    underflow for low-probability targets. No gradient through the base LM.
    """
    z_raw = np.asarray(logits)
    if z_raw.ndim != 1 or z_raw.size == 0:
        raise ValueError("expected finite reference logits")
    z_max = float(z_raw.max())
    z_min = float(z_raw.min())
    if not (math.isfinite(z_max) and math.isfinite(z_min)):
        raise ValueError("expected finite reference logits")

    z = z_raw.astype(np.float64, copy=False)
    ez = np.exp(z - z_max)
    sum_ez = float(ez.sum())
    lse = z_max + math.log(sum_ez)

    t = np.asarray(tokens, dtype=np.int64)
    zt = z[t] - lse
    if len(t) == len(z):
        outside = -math.inf
    else:
        rem = sum_ez - float(ez[t].sum())
        if rem > 1e-11 * sum_ez:
            outside = math.log(rem / sum_ez)
        else:
            other = np.ones(len(z), dtype=bool)
            other[t] = False
            outside = float(np.logaddexp.reduce(z[other] - lse, initial=-np.inf))

    return _solve_prenormalized(zt, outside, z_min - lse, z_max - lse, counts, float(l1))


def fit_reference(table, model, vocab_size, l1, batch_size):
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("expected a decoder-only causal LM")
    if model.get_input_embeddings().num_embeddings < vocab_size:
        raise ValueError("model vocabulary is smaller than memory vocabulary")
    device = model.get_input_embeddings().weight.device
    weights = {}
    kwargs = {"use_cache": False}
    if "logits_to_keep" in signature(model.forward).parameters:
        kwargs["logits_to_keep"] = 1
    training = [(m, m.training) for m in model.modules()]
    l1_f = float(l1)
    try:
        model.eval()
        with torch.inference_mode():
            for _, group in groupby(sorted(table, key=len), key=len):
                keys = list(group)
                for start in range(0, len(keys), batch_size):
                    rows = keys[start : start + batch_size]
                    logits = model(
                        input_ids=torch.tensor(rows, device=device), **kwargs
                    ).logits[:, -1]
                    if logits.shape[-1] != vocab_size:
                        raise ValueError(
                            "residual fit requires model output size == vocab_size"
                        )
                    if not torch.isfinite(logits).all():
                        raise ValueError("expected finite reference logits")
                    log_p = torch.log_softmax(logits.double(), dim=-1).cpu().numpy()
                    z_mins = log_p.min(axis=1)
                    z_maxs = log_p.max(axis=1)
                    for row_idx, key in enumerate(rows):
                        counts_dict = table[key]
                        t = np.fromiter(counts_dict.keys(), dtype=np.int64, count=len(counts_dict))
                        c = np.fromiter(
                            counts_dict.values(), dtype=np.float64, count=len(counts_dict)
                        )
                        lp_row = log_p[row_idx]
                        zt = lp_row[t]
                        if len(t) == vocab_size:
                            outside = -math.inf
                        else:
                            obs_mass = float(np.exp(zt).sum())
                            if 1.0 - obs_mass > 1e-11:
                                outside = math.log(1.0 - obs_mass)
                            else:
                                other = np.ones(vocab_size, dtype=bool)
                                other[t] = False
                                outside = float(np.logaddexp.reduce(lp_row[other], initial=-np.inf))
                        weights[key] = _solve_prenormalized(
                            zt,
                            outside,
                            float(z_mins[row_idx]),
                            float(z_maxs[row_idx]),
                            c,
                            l1_f,
                        )
    finally:
        for module, flag in training:
            module.training = flag
    return np.concatenate([weights[k] for k in table])
