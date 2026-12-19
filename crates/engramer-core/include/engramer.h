#ifndef ENGRAMER_CORE_H
#define ENGRAMER_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a zero-copy mmap-backed `.engram` v1 table. */
typedef struct EngramerHandle EngramerHandle;

/** Open a `.engram` v1 file via `mmap`. Returns NULL on error. */
EngramerHandle *engramer_open(const char *path_utf8, bool verify_payload_crc);

/** Close and unmap a handle returned by `engramer_open`. */
void engramer_close(EngramerHandle *handle);

/** Number of stored N-gram contexts. */
uint32_t engramer_num_contexts(const EngramerHandle *handle);

/** Number of non-zero `(context, next_token)` entries. */
uint32_t engramer_nnz(const EngramerHandle *handle);

/**
 * Zero-allocation longest-suffix backoff lookup.
 * On hit, writes read-only pointers into `out_tokens` / `out_logits` and returns count >= 1.
 * On miss, returns 0.
 */
size_t engramer_lookup(
    const EngramerHandle *handle,
    const uint32_t *context_ptr,
    size_t context_len,
    const uint32_t **out_tokens,
    const float **out_logits
);

/**
 * Batch lookup over a contiguous `[batch_size, seq_len]` token matrix.
 * Writes sparse triplets `(out_rows[i], out_tokens[i], out_deltas[i] * strength)`
 * up to `max_entries`. Returns the number of triplets written.
 */
size_t engramer_lookup_batch(
    const EngramerHandle *handle,
    const uint32_t *batch_ids,
    size_t batch_size,
    size_t seq_len,
    float strength,
    uint32_t *out_rows,
    uint32_t *out_tokens,
    float *out_deltas,
    size_t max_entries
);

/** Build and atomically save a `.engram` v1 file from flat CSR arrays. Returns 0 on success. */
int32_t engramer_save_csr(
    const char *path_utf8,
    uint32_t vocab_size,
    uint8_t max_order,
    const uint32_t *contexts_ptr,
    const uint8_t *lengths_ptr,
    size_t num_contexts,
    const uint32_t *csr_offsets_ptr,
    const uint32_t *csr_tokens_ptr,
    const float *csr_logits_ptr,
    size_t nnz
);

/** Exact KKT residual solver over raw `f32` reference logits `[0..vocab_size)`. */
int32_t engramer_solve_residual(
    const float *logits_ptr,
    size_t vocab_size,
    const uint32_t *tokens_ptr,
    const double *counts_ptr,
    size_t k,
    double l1,
    float *out_weights
);

/** Exact KKT residual solver over GPU-prenormalized log-probabilities `zt[0..k)`. */
int32_t engramer_solve_residual_prenorm(
    const double *zt_ptr,
    size_t k,
    double outside,
    double z_min_norm,
    double z_max_norm,
    const double *counts_ptr,
    double l1,
    float *out_weights
);

#ifdef __cplusplus
}
#endif

#endif /* ENGRAMER_CORE_H */
