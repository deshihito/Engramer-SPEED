/*
 * Minimal C99 example demonstrating zero-allocation `.engram` v1 logit injection
 * suitable for llama.cpp custom samplers or C/C++ inference engines.
 *
 * Build & run (after `cargo build --release`):
 *   gcc -O3 -I crates/engramer-core/include examples/llama_cpp_sampler.c \
 *       -L target/release -lengramer_core -Wl,-rpath,target/release -o /tmp/llama_sampler
 *   /tmp/llama_sampler
 */

#include <stdio.h>
#include <stdint.h>
#include "engramer.h"

static void apply_engram_logits(
    const EngramerHandle *mem,
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    float *vocab_logits,
    size_t vocab_size,
    float strength
) {
    const uint32_t *toks = NULL;
    const float *deltas = NULL;
    size_t n = engramer_lookup(mem, prompt_tokens, prompt_len, &toks, &deltas);
    for (size_t i = 0; i < n; i++) {
        uint32_t tid = toks[i];
        if ((size_t)tid < vocab_size) {
            vocab_logits[tid] += deltas[i] * strength;
        }
    }
}

int main(void) {
    const char *path = "/tmp/engramer_c_demo.engram";
    const uint32_t contexts[8] = { 1, 2, 0, 0,  1, 2, 3, 0 };
    const uint8_t  lengths[2]  = { 2, 3 };
    const uint32_t offsets[3]  = { 0, 1, 2 };
    const uint32_t tokens[2]   = { 10, 20 };
    const float    weights[2]  = { 3.5f, 5.25f };

    if (engramer_save_csr(path, 32, 4, contexts, lengths, 2, offsets, tokens, weights, 2) != 0) {
        fprintf(stderr, "Failed to save .engram\n");
        return 1;
    }

    EngramerHandle *h = engramer_open(path, true);
    if (!h) {
        fprintf(stderr, "Failed to open .engram\n");
        return 1;
    }

    float logits[32] = {0};
    const uint32_t prompt[4] = { 99, 1, 2, 3 };
    apply_engram_logits(h, prompt, 4, logits, 32, 1.0f);

    printf("contexts=%u nnz=%u logits[20]=%.2f\n",
           engramer_num_contexts(h), engramer_nnz(h), logits[20]);

    engramer_close(h);
    return (logits[20] > 5.0f) ? 0 : 1;
}
