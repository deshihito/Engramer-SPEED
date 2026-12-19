//! Exact L1-regularized residual KKT solver (`O(1)` closed-form for `|t| == 1`,
//! exact piecewise-linear breakpoint solver for `|t| >= 2`, and log-space fallback
//! for extreme underflow regimes).

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KktError {
    EmptyLogits,
    NonFiniteLogits,
    EmptyTargets,
    LengthMismatch,
    TokenOutOfRange { token: u32, vocab_size: usize },
    InvalidParams(&'static str),
}

impl fmt::Display for KktError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KktError::EmptyLogits => write!(f, "expected non-empty reference logits"),
            KktError::NonFiniteLogits => write!(f, "expected finite reference logits"),
            KktError::EmptyTargets => write!(f, "expected at least one target token"),
            KktError::LengthMismatch => write!(f, "tokens.len() != counts.len()"),
            KktError::TokenOutOfRange { token, vocab_size } => {
                write!(f, "target token {token} out of range [0, {vocab_size})")
            }
            KktError::InvalidParams(msg) => write!(f, "invalid KKT parameters: {msg}"),
        }
    }
}

impl std::error::Error for KktError {}

#[inline]
fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Exact KKT solver operating on already-normalized log-probabilities `zt` (`log p0[t]`)
/// and the log-mass `outside = log(1 - sum_{i in t} p0[i])`.
///
/// This is the zero-overhead entry point when `fit_reference` computes `logsumexp`
/// and extracts only the target columns on GPU before transferring to CPU.
pub fn solve_residual_prenormalized(
    zt: &[f64],
    outside: f64,
    z_min_norm: f64,
    z_max_norm: f64,
    counts: &[f64],
    l1: f64,
) -> Vec<f32> {
    let k = zt.len();
    if k == 1 && outside > f64::NEG_INFINITY && l1 > 0.0 && l1 < 1.0 {
        let z0 = zt[0];
        let ll0 = (1.0 - l1).ln();
        if z0 >= ll0 {
            return vec![0.0f32];
        }
        let w0 = ll0 - (z0 + l1.ln() - outside);
        return vec![if w0.abs() < 1e-10 { 0.0 } else { w0 as f32 }];
    }

    let total: f64 = counts.iter().sum();
    let inv_total = 1.0 / total;
    let mut lower = Vec::with_capacity(k);
    let mut upper = Vec::with_capacity(k);
    for &c in counts {
        let f = c * inv_total;
        lower.push((f - l1).max(0.0));
        upper.push(f + l1);
    }

    // Fast exact piecewise-linear breakpoint solver in probability space when free of underflow.
    let zt_min = zt.iter().cloned().fold(f64::INFINITY, f64::min);
    if zt_min > -650.0 && (outside == f64::NEG_INFINITY || outside > -650.0) {
        let mut p0 = Vec::with_capacity(k);
        let mut all_pos = true;
        for &z in zt {
            let p = z.exp();
            if p <= 0.0 {
                all_pos = false;
                break;
            }
            p0.push(p);
        }
        let p_out = if outside == f64::NEG_INFINITY {
            0.0
        } else {
            outside.exp()
        };

        if all_pos {
            // Check a = 1 first (base model already satisfies KKT)
            let mut mass1 = p_out;
            for i in 0..k {
                mass1 += p0[i].clamp(lower[i], upper[i]);
            }
            if (mass1 - 1.0).abs() <= 1e-13 {
                let mut out = Vec::with_capacity(k);
                for i in 0..k {
                    let c = p0[i].clamp(lower[i], upper[i]);
                    let w = c.ln() - zt[i];
                    out.push(if w.abs() < 1e-10 { 0.0 } else { w as f32 });
                }
                return out;
            }

            // Collect <= 2*k + 1 kink breakpoints {0.0, lower_i / p0_i, upper_i / p0_i}
            let mut bps = Vec::with_capacity(2 * k + 1);
            bps.push(0.0f64);
            for i in 0..k {
                bps.push(lower[i] / p0[i]);
                bps.push(upper[i] / p0[i]);
            }
            bps.sort_by(|a, b| a.total_cmp(b));
            bps.dedup();

            let eval_mass = |a: f64| -> f64 {
                let mut m = p_out * a;
                for i in 0..k {
                    m += (a * p0[i]).clamp(lower[i], upper[i]);
                }
                m
            };

            let mut lo_idx = 0usize;
            let mut hi_idx = bps.len() - 1;
            while lo_idx + 1 < hi_idx {
                let mid_idx = (lo_idx + hi_idx) >> 1;
                if eval_mass(bps[mid_idx]) < 1.0 {
                    lo_idx = mid_idx;
                } else {
                    hi_idx = mid_idx;
                }
            }

            let a_hi = bps[hi_idx];
            let m_hi = eval_mass(a_hi);
            let a_star = if m_hi < 1.0 && p_out > 0.0 {
                a_hi + (1.0 - m_hi) / p_out
            } else {
                let a_lo = bps[lo_idx];
                let a_mid = 0.5 * (a_lo + a_hi);
                let mut const_mass = 0.0f64;
                let mut slope = p_out;
                for i in 0..k {
                    let v = a_mid * p0[i];
                    if v < lower[i] {
                        const_mass += lower[i];
                    } else if v > upper[i] {
                        const_mass += upper[i];
                    } else {
                        slope += p0[i];
                    }
                }
                if slope > 0.0 {
                    (1.0 - const_mass) / slope
                } else {
                    a_hi
                }
            };

            if a_star > 0.0 && a_star.is_finite() {
                let log_a = a_star.ln();
                let mut out = Vec::with_capacity(k);
                for i in 0..k {
                    let ll = if lower[i] > 0.0 {
                        lower[i].ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let lu = upper[i].ln();
                    let r = zt[i] + log_a;
                    let w = r.clamp(ll, lu) - r;
                    out.push(if w.abs() < 1e-10 { 0.0 } else { w as f32 });
                }
                return out;
            }
        }
    }

    // Log-space bisection fallback for extreme underflow regimes (e.g. z = -1000)
    let ll: Vec<f64> = lower
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();
    let lu: Vec<f64> = upper.iter().map(|&v| v.ln()).collect();

    let mut lo = (-40.0f64).min(-40.0 - z_max_norm);
    let mut hi = 40.0 - z_min_norm;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let mut mass = outside + mid;
        for i in 0..k {
            let p = (zt[i] + mid).clamp(ll[i], lu[i]);
            mass = logaddexp(mass, p);
        }
        if mass < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let shift = 0.5 * (lo + hi);
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let r = zt[i] + shift;
        let w = r.clamp(ll[i], lu[i]) - r;
        out.push(if w.abs() < 1e-10 { 0.0 } else { w as f32 });
    }
    out
}

/// Exact KKT solver from raw unnormalized reference logits `logits[0..V]`.
pub fn solve_residual(
    logits: &[f32],
    tokens: &[u32],
    counts: &[f64],
    l1: f64,
) -> Result<Vec<f32>, KktError> {
    if logits.is_empty() {
        return Err(KktError::EmptyLogits);
    }
    if tokens.is_empty() {
        return Err(KktError::EmptyTargets);
    }
    if tokens.len() != counts.len() {
        return Err(KktError::LengthMismatch);
    }
    if !l1.is_finite() || l1 < 0.0 {
        return Err(KktError::InvalidParams("l1 must be finite and non-negative"));
    }

    let v = logits.len();
    let mut z_max = f64::NEG_INFINITY;
    let mut z_min = f64::INFINITY;
    for &x in logits {
        let xf = x as f64;
        if !xf.is_finite() {
            return Err(KktError::NonFiniteLogits);
        }
        if xf > z_max {
            z_max = xf;
        }
        if xf < z_min {
            z_min = xf;
        }
    }

    let mut sum_ez = 0.0f64;
    for &x in logits {
        sum_ez += ((x as f64) - z_max).exp();
    }
    let lse = z_max + sum_ez.ln();

    let mut zt = Vec::with_capacity(tokens.len());
    let mut obs_ez = 0.0f64;
    for &t in tokens {
        let idx = t as usize;
        if idx >= v {
            return Err(KktError::TokenOutOfRange {
                token: t,
                vocab_size: v,
            });
        }
        let z_val = logits[idx] as f64;
        zt.push(z_val - lse);
        obs_ez += (z_val - z_max).exp();
    }

    let outside = if tokens.len() == v {
        f64::NEG_INFINITY
    } else {
        let rem = sum_ez - obs_ez;
        if rem > 1e-11 * sum_ez {
            (rem / sum_ez).ln()
        } else {
            // Rare near-1.0 observed mass fallback: exact log-sum-exp over excluded indices
            let mut mask = vec![true; v];
            for &t in tokens {
                mask[t as usize] = false;
            }
            let mut acc = f64::NEG_INFINITY;
            for (i, &keep) in mask.iter().enumerate() {
                if keep {
                    acc = logaddexp(acc, (logits[i] as f64) - lse);
                }
            }
            acc
        }
    };

    Ok(solve_residual_prenormalized(
        &zt,
        outside,
        z_min - lse,
        z_max - lse,
        counts,
        l1,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kkt_optimality_partial_and_full() {
        let mut state: u64 = 23;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            (u - 0.5) * 10.0
        };

        for full in [false, true] {
            for _ in 0..30 {
                let z: Vec<f32> = (0..13).map(|_| next_f64() as f32).collect();
                let k = if full { 13 } else { 6 };
                let t: Vec<u32> = (0..k as u32).collect();
                let c: Vec<f64> = (0..k).map(|i| ((i * 7 + 3) % 49 + 1) as f64).collect();
                let w = solve_residual(&z, &t, &c, 0.05).unwrap();

                let mut zz: Vec<f64> = z.iter().map(|&v| v as f64).collect();
                for (i, &ti) in t.iter().enumerate() {
                    zz[ti as usize] += w[i] as f64;
                }
                let max_z = zz.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let sum_e: f64 = zz.iter().map(|&v| (v - max_z).exp()).sum();
                let c_sum: f64 = c.iter().sum();

                for (i, &ti) in t.iter().enumerate() {
                    let p_i = (zz[ti as usize] - max_z).exp() / sum_e;
                    let grad = p_i - c[i] / c_sum;
                    if w[i].abs() > 1e-6 {
                        let expected = -0.05 * w[i].signum() as f64;
                        assert!(
                            (grad - expected).abs() <= 1e-5,
                            "full={full} i={i} grad={grad} expected={expected}"
                        );
                    } else {
                        assert!(grad.abs() <= 0.050001, "full={full} i={i} grad={grad}");
                    }
                }
            }
        }
    }

    #[test]
    fn already_known_and_extreme_underflow() {
        let w0 = solve_residual(&[0.0, 10.0, 0.0], &[1], &[1.0], 0.05).unwrap();
        assert_eq!(w0[0], 0.0);

        let w_ext = solve_residual(&[0.0, -1000.0, 0.0], &[1], &[1.0], 0.05).unwrap();
        assert!(w_ext[0].is_finite() && w_ext[0] > 1000.0);
    }

    #[test]
    fn rejects_non_finite_logits() {
        assert_eq!(
            solve_residual(&[0.0, f32::NAN], &[0], &[1.0], 0.05),
            Err(KktError::NonFiniteLogits)
        );
    }
}
