//! Phase 1A release benchmark: 116,735 contexts, .engram v1 mmap open & 4->1-gram lookup.

use std::hint::black_box;
use std::time::Instant;

use engramer_core::{MmapStore, SwissTable};

fn main() {
    let n_ctx: usize = 116_735;
    let max_order: u8 = 4;
    let mut contexts = Vec::with_capacity(n_ctx * 4);
    let mut lengths = Vec::with_capacity(n_ctx);
    let mut offsets = Vec::with_capacity(n_ctx + 1);
    let mut tokens = Vec::with_capacity(n_ctx);
    let mut logits = Vec::with_capacity(n_ctx);

    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 32) as u32) % 45_000 + 10
    };

    offsets.push(0u32);
    for i in 0..n_ctx {
        // Ensure unique keys by embedding `i` into the last two tokens
        let t0 = next_u32();
        let t1 = next_u32();
        let t2 = (i as u32) & 0x3FFF;
        let t3 = ((i as u32) >> 14) + 100;
        contexts.extend_from_slice(&[t0, t1, t2, t3]);
        lengths.push(4u8);
        tokens.push((i as u32) % 49_152);
        logits.push(2.5f32);
        offsets.push((i + 1) as u32);
    }

    // 1. Build SwissTable
    let t0 = Instant::now();
    let table = SwissTable::from_csr(
        49_152,
        max_order,
        &contexts,
        &lengths,
        offsets,
        tokens,
        logits,
    )
    .expect("build table");
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Save .engram v1
    let path = std::env::temp_dir().join("engramer_phase1a_bench.engram");
    let t1 = Instant::now();
    MmapStore::save(&path, &table).expect("save .engram");
    let save_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // 3. Open .engram v1 via zero-copy mmap (fast header-only check)
    let mut open_us_samples = Vec::new();
    for _ in 0..11 {
        let ts = Instant::now();
        let s = MmapStore::open(&path, false).expect("open .engram");
        open_us_samples.push(ts.elapsed().as_secs_f64() * 1e6);
        black_box(s.num_contexts());
    }
    open_us_samples.sort_by(|a, b| a.total_cmp(b));
    let open_us = open_us_samples[open_us_samples.len() / 2];

    let store = MmapStore::open(&path, true).expect("open .engram with full CRC");

    // 4. 2,000 queries (50% hits, 50% misses) repeated 100x = 200,000 lookups
    let mut queries = Vec::with_capacity(2000);
    for i in 0..1000 {
        let base = i * 4;
        queries.push([contexts[base], contexts[base + 1], contexts[base + 2], contexts[base + 3]]);
        queries.push([48_000, 48_001, 48_002 + (i as u32), 49_000]);
    }

    // Warmup
    let mut hit_count = 0usize;
    for q in &queries {
        if store.lookup(q).is_some() {
            hit_count += 1;
        }
    }
    assert_eq!(hit_count, 1000);

    let rounds = 100usize;
    let t2 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..rounds {
        for q in &queries {
            if let Some((toks, _)) = store.lookup(q) {
                acc = acc.wrapping_add(toks[0] as u64);
            }
        }
    }
    let total_ns = t2.elapsed().as_secs_f64() * 1e9;
    let lookup_ns = total_ns / (rounds * queries.len()) as f64;
    black_box(acc);

    println!("=== Phase 1A Benchmark (116,735 contexts, .engram v1) ===");
    println!("  File size:         {:.2} MiB", store.file_bytes() as f64 / (1024.0 * 1024.0));
    println!("  SwissTable build:  {:.3} ms", build_ms);
    println!("  .engram save:      {:.3} ms", save_ms);
    println!("  mmap open (med):   {:.2} us ({:.4} ms)", open_us, open_us / 1000.0);
    println!("  4->1-gram lookup:  {:.2} ns/query ({:.4} us/query)", lookup_ns, lookup_ns / 1000.0);

    let _ = std::fs::remove_file(&path);
}
