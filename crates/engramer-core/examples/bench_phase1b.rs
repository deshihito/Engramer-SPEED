//! Phase 1B release benchmark: 5,000 docs x 25 tokens = 125,000 tokens (max_order=4, vocab=49,152).

use std::time::Instant;

use engramer_core::fit_from_flat_docs;

fn main() {
    let n_docs = 5_000usize;
    let doc_len = 25usize;
    let vocab_size = 49_152u32;

    let mut state: u64 = 42;
    let mut next_tok = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        10 + (((state >> 32) as u32) % 4086)
    };

    let mut flat = Vec::with_capacity(n_docs * doc_len);
    let mut offsets = Vec::with_capacity(n_docs + 1);
    offsets.push(0u32);
    for i in 0..n_docs {
        flat.push(100 + (i as u32 % 250));
        flat.push(200 + (i as u32 % 50));
        flat.push(300 + (i as u32 % 25));
        flat.push(400 + (i as u32 % 500));
        for _ in 4..doc_len {
            flat.push(next_tok());
        }
        offsets.push(flat.len() as u32);
    }

    // Warmup
    let tbl = fit_from_flat_docs(&flat, &offsets, vocab_size, 1, 4, 1, 0.05).unwrap();

    let mut samples = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let t = fit_from_flat_docs(&flat, &offsets, vocab_size, 1, 4, 1, 0.05).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(t.num_contexts);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let med_ms = samples[samples.len() / 2];

    println!("=== Phase 1B Benchmark (5,000 docs x 25 tokens = 125,000 tokens) ===");
    println!("  num_contexts: {}", tbl.num_contexts);
    println!("  nnz:          {}", tbl.csr_tokens.len());
    println!("  fit median:   {:.3} ms", med_ms);
}
