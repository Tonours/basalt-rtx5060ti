// include/basalt/kernels/cpu/mxfp4_avx2.hpp - AVX2 / AVX-VNNI multi-token dot products for MXFP4 expert rows against
// Q8_0 activations, bitwise equal per token to ggml's single-token AVX2 MXFP4 dot.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Precomputed non-zero 32-column groups for mxfp4_256_sparse_down_rows so parallel row slices avoid rescanning `ff`.
struct Mxfp4SparsePlan {
    static constexpr int kMaxGroups = 16384 / 32;
    static constexpr int kMaxChunks = 2;   // up to 8 tokens in 4-token chunks
    int nt = 0;
    int n_ff = 0;
    int n_active[kMaxChunks] = {};
    uint32_t masks[kMaxChunks][kMaxGroups];
    uint16_t active_cg[kMaxChunks][kMaxGroups];
};

/// Pre-unpacked Q8_0 activations for a batch of `nt` tokens (`1 <= nt <= 8`) in contiguous interleaved block order
/// (`blk[ib * nt + t]`, `d[ib * nt + t]`). Prepared once per unique token tuple per layer in ExpertPool so parallel
/// row slices skip repeated token prep while reading a single contiguous L1D stream.
struct alignas(64) Mxfp4TokBatch {
    static constexpr int kMaxN = 16384;
    static constexpr int kMaxT = 8;
    struct alignas(64) Blk {
        int8_t y[32];
        int32_t seed[8];
    };
    std::vector<Blk> blk;
    std::vector<float> d;
    int nt = 0;
    int nb = 0;
};

#if defined(__x86_64__) || defined(_M_X64)

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool mxfp4_256_fits(int n_embd, int n_ff) noexcept;

/// Precomputes quantized bytes, -12 * four-wise byte sums, and FP32 block scales for `nt` Q8_0 tokens (`nt <= 8`).
void mxfp4_256_prep_batch(const void* const* act, int nt, int n, Mxfp4TokBatch& dst);
void mxfp4_256_prep_batch_base(const void* const* act, int nt, int n, Mxfp4TokBatch& dst);
void mxfp4_256_prep_batch_vnni(const void* const* act, int nt, int n, Mxfp4TokBatch& dst);

/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]) for rows [r0, r1); gate rows at blob, up at blob + up_off.
void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_gu_rows_prepped(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                               const Mxfp4TokBatch& batch, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);
void mxfp4_256_down_rows_prepped(const uint8_t* w, size_t row_bytes, int n, const Mxfp4TokBatch& batch,
                                 float* const* out, int r0, int r1);

/// Explicit ISA rungs (`_base`: AVX2 vpmaddubsw+vpmaddwd; `_vnni`: AVX-VNNI vpdpbusd behind cpu_avxvnni_ok).
void mxfp4_256_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_gu_rows_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_gu_rows_prepped_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                    const Mxfp4TokBatch& batch, float* const* ff, int r0, int r1);
void mxfp4_256_gu_rows_prepped_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                    const Mxfp4TokBatch& batch, float* const* ff, int r0, int r1);
void mxfp4_256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1);
void mxfp4_256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1);
void mxfp4_256_down_rows_prepped_base(const uint8_t* w, size_t row_bytes, int n, const Mxfp4TokBatch& batch,
                                      float* const* out, int r0, int r1);
void mxfp4_256_down_rows_prepped_vnni(const uint8_t* w, size_t row_bytes, int n, const Mxfp4TokBatch& batch,
                                      float* const* out, int r0, int r1);

/// Precomputes active 32-column groups for up to 8 tokens (`nt <= 8`, `n_ff <= 16384`) once before down slices fan out.
void mxfp4_256_sparse_down_plan(const float* const* ff, int nt, int n_ff, Mxfp4SparsePlan& plan);

/// mxfp4_512_sparse_down_rows (mxfp4_avx512.hpp) in AVX2 + FMA, bit for bit the same outputs: out[t][r] = sum_c
/// w[r][c] * ff[t][c] in FP32 for rows [r0, r1) (multiples of 64) of a column-major W_down, reading only the columns
/// where some token's ff[t][c] != 0. Requires mxfp4_sparse_down_fits and cpu_avx2_ok().
void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1);
/// Same as mxfp4_256_sparse_down_rows, reusing a precomputed Mxfp4SparsePlan when it matches `(nt, n_ff)`.
void mxfp4_256_sparse_down_rows_planned(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                        float* const* out, int r0, int r1, const Mxfp4SparsePlan& plan);

/// AVX2 column-major permutation of a row-major MXFP4 W_down [n_embd][n_ff], bit-exact with
/// mxfp4_permute_down_colmajor. When `stream` is true, writes finished groups with non-temporal stores to avoid
/// read-for-ownership DRAM traffic during bulk startup transforms. Requires mxfp4_sparse_down_fits and cpu_avx2_ok().
void mxfp4_256_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff, bool stream = false);

#else

inline bool mxfp4_256_fits(int, int) noexcept { return false; }
inline void mxfp4_256_prep_batch(const void* const*, int, int, Mxfp4TokBatch&) {}
inline void mxfp4_256_prep_batch_base(const void* const*, int, int, Mxfp4TokBatch&) {}
inline void mxfp4_256_prep_batch_vnni(const void* const*, int, int, Mxfp4TokBatch&) {}
inline void mxfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*,
                              int, int) {}
inline void mxfp4_256_gu_rows_prepped(const uint8_t*, size_t, size_t, int, const SwiGlu&, const Mxfp4TokBatch&,
                                      float* const*, int, int) {}
inline void mxfp4_256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_down_rows_prepped(const uint8_t*, size_t, int, const Mxfp4TokBatch&, float* const*, int, int) {}
inline void mxfp4_256_gu_rows_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int) {}
inline void mxfp4_256_gu_rows_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int) {}
inline void mxfp4_256_gu_rows_prepped_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const Mxfp4TokBatch&,
                                           float* const*, int, int) {}
inline void mxfp4_256_gu_rows_prepped_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const Mxfp4TokBatch&,
                                           float* const*, int, int) {}
inline void mxfp4_256_down_rows_base(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_down_rows_vnni(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_down_rows_prepped_base(const uint8_t*, size_t, int, const Mxfp4TokBatch&, float* const*, int,
                                             int) {}
inline void mxfp4_256_down_rows_prepped_vnni(const uint8_t*, size_t, int, const Mxfp4TokBatch&, float* const*, int,
                                             int) {}
inline void mxfp4_256_sparse_down_plan(const float* const*, int, int, Mxfp4SparsePlan&) {}
inline void mxfp4_256_sparse_down_rows(const uint8_t*, int, int, const float* const*, int, float* const*, int, int) {}
inline void mxfp4_256_sparse_down_rows_planned(const uint8_t*, int, int, const float* const*, int, float* const*, int,
                                               int, const Mxfp4SparsePlan&) {}
inline void mxfp4_256_permute_down_colmajor(uint8_t*, int, int, bool = false) {}

#endif

}  // namespace basalt::kernels::cpu
