//! Phase 1C release benchmark: 256 residual KKT solves at vocab_size = 49,152.

use std::hint::black_box;
use std::time::Instant;

use engramer_core::{solve_residual, solve_residual_prenormalized};

fn main() {
    let vocab_size = 49_152usize;
    let mut state: u64 = 777;
    let mut next_f32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        ((u - 0.5) * 8.0) as f32
    };

    let pool: Vec<Vec<f32>> = (0..16)
        .map(|_| (0..vocab_size).map(|_| next_f32()).collect())
        .collect();

    let mut cases: Vec<(usize, Vec<u32>, Vec<f64>)> = Vec::with_capacity(256);
    for i in 0..256u32 {
        let (t, c) = if i % 5 == 0 {
            (vec![100 + i, 500 + i], vec![3.0, 1.0])
        } else if i % 11 == 0 {
            (vec![10 + i, 200 + i, 600 + i, 900 + i], vec![5.0, 2.0, 1.0, 1.0])
        } else {
            (vec![50 + i], vec![(1 + (i % 4)) as f64])
        };
        cases.push(((i as usize) % 16, t, c));
    }

    // 1. Full unnormalized `solve_residual` (256 contexts x 49,152 vocab)
    let mut raw_samples = Vec::new();
    for _ in 0..7 {
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for (p_idx, t, c) in &cases {
            let w = solve_residual(&pool[*p_idx], t, c, 0.05).unwrap();
            acc += w[0];
        }
        black_box(acc);
        raw_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    raw_samples.sort_by(|a, b| a.total_cmp(b));
    let raw_med_ms = raw_samples[raw_samples.len() / 2];

    // 2. GPU-prenormalized `solve_residual_prenormalized` (when logsumexp is computed on GPU)
    let mut prenorm_cases = Vec::with_capacity(256);
    for (p_idx, t, c) in &cases {
        let z = &pool[*p_idx];
        let z_max = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z_min = z.iter().cloned().fold(f32::INFINITY, f32::min) as f64;
        let sum_ez: f64 = z.iter().map(|&v| (v as f64 - z_max).exp()).sum();
        let lse = z_max + sum_ez.ln();
        let zt: Vec<f64> = t.iter().map(|&ti| z[ti as usize] as f64 - lse).collect();
        let obs_ez: f64 = t.iter().map(|&ti| (z[ti as usize] as f64 - z_max).exp()).sum();
        let outside = ((sum_ez - obs_ez) / sum_ez).ln();
        prenorm_cases.push((zt, outside, z_min - lse, z_max - lse, c.clone()));
    }

    let mut pre_samples = Vec::new();
    for _ in 0..25 {
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for (zt, out, zmin, zmax, c) in &prenorm_cases {
            let w = solve_residual_prenormalized(zt, *out, *zmin, *zmax, c, 0.05);
            acc += w[0];
        }
        black_box(acc);
        pre_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    pre_samples.sort_by(|a, b| a.total_cmp(b));
    let pre_med_ms = pre_samples[pre_samples.len() / 2];

    println!("=== Phase 1C Benchmark (256 contexts, vocab_size=49,152) ===");
    println!("  solve_residual (full CPU scan):       {:.3} ms", raw_med_ms);
    println!("  solve_residual_prenormalized (GPU):   {:.4} ms ({:.2} us/256)", pre_med_ms, pre_med_ms * 1000.0);
}
