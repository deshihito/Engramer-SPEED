//! Phase 1D release benchmark: OnlineStore 5 chunks x 100 docs x 25 tokens -> WAL + delta + lookup.

use std::fs;
use std::hint::black_box;
use std::time::Instant;

use engramer_core::OnlineStore;

fn main() {
    let vocab_size = 49_152u32;
    let mut state: u64 = 42;
    let mut next_tok = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        10 + (((state >> 32) as u32) % 4086)
    };

    let mut docs: Vec<Vec<u32>> = Vec::with_capacity(500);
    for i in 0..500 {
        let mut row = Vec::with_capacity(25);
        row.push(100 + (i as u32 % 250));
        row.push(200 + (i as u32 % 50));
        row.push(300 + (i as u32 % 25));
        row.push(400 + (i as u32 % 500));
        for _ in 4..25 {
            row.push(next_tok());
        }
        docs.push(row);
    }

    let chunks: Vec<Vec<&[u32]>> = (0..5)
        .map(|c| docs[c * 100..(c + 1) * 100].iter().map(|v| v.as_slice()).collect())
        .collect();

    let dir = std::env::temp_dir().join("engramer_phase1d_bench");
    let mut samples = Vec::new();
    for _ in 0..5 {
        let _ = fs::remove_dir_all(&dir);
        let t0 = Instant::now();
        let mut store = OnlineStore::create(&dir, vocab_size, 1, 4, 1, 0.05).unwrap();
        for ch in &chunks {
            store.update(ch).unwrap();
        }
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        black_box(store.lookup(&docs[0][..4]).is_some());
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let med_ms = samples[samples.len() / 2];

    // Measure Delta+Base lookup speed on 2,000 queries
    let store = OnlineStore::open(&dir).unwrap();
    let t1 = Instant::now();
    let mut hits = 0usize;
    for _ in 0..50 {
        for d in &docs {
            if store.lookup(&d[..4]).is_some() {
                hits += 1;
            }
        }
    }
    let lookup_ns = (t1.elapsed().as_secs_f64() * 1e9) / (50 * docs.len()) as f64;
    black_box(hits);

    let _ = fs::remove_dir_all(&dir);
    println!("=== Phase 1D Benchmark (5 chunks x 100 docs = 500 docs, LSM-Lite WAL) ===");
    println!("  Online update (5 chunks): {:.3} ms", med_ms);
    println!("  2-tier lookup:            {:.2} ns/query ({:.4} us/query)", lookup_ns, lookup_ns / 1000.0);
}
