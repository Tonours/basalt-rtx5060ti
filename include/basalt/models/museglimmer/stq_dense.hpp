// include/basalt/models/museglimmer/stq_dense.hpp - dense STQ-Trellis (PAIR1) CUDA kernels for Muse Glimmer:
// decode (T = 1..64, per-128-block scaled FP16 activations, bit-identical across T and position, CUDA-graph-capturable)
// and prompt (M = 1..kChunk, row-invariant tensor-core GEMMs with zero persistent weight dequant buffer).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// A dense STQ-Trellis (PAIR1) matrix in device memory: pair-major trellis [rows/32][K/16][2][rate_n] u16,
/// followed by suh[K] fp16 and svh[rows] fp16. Both rows and K are multiples of 128; rate_n is even in 24..64.
struct StqDenseMat {
    const uint8_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;
};

/// Carved device scratch for dense STQ decode calls of up to R rows.
struct StqDecodeScratch {
    uint16_t* act_hi = nullptr;   ///< tile-major [2][K/16][R][16] fp16 (mma B-fragment order per 16-input tile)
    float* act_inv = nullptr;     ///< coalesced [2][K/128][R] fp32 per-128-block inverse scales
    float* inner_u = nullptr;     ///< fp32 pre-Hadamard inner products of two matrices, or their partial sums (stq_dense_parts)
    int max_rows = 0;
    int64_t max_k = 0;
    int64_t max_out = 0;
};

/// Carved device scratch for dense STQ prompt calls of up to C rows (kChunk).
struct StqPromptScratch {
    static constexpr int kStripRows = 2048;   ///< FFN gate/up strip width (multiple of 128, L2-friendly)
    uint16_t* hi_in = nullptr;     ///< [2][C][max(E, qd)] fp16 (also base of the NVFP4 or MXFP8 pool)
    float* inv_in = nullptr;       ///< [2][C][max(E, qd) / 128] fp32
    uint16_t* hi_down = nullptr;   ///< [C][F] fp16 (SwiGLU transformed down activations)
    float* inv_down = nullptr;     ///< [C][F / 128] fp32
    float* u_gu = nullptr;         ///< [2][C][kStripRows] fp32 (gate+up strip outputs)
    int max_rows = 0;
    int64_t max_e = 0;
    int64_t max_f = 0;
    size_t attn_pool_bytes = 0;    ///< contiguous bytes available at hi_in during single-matrix attention calls
    size_t mlp_pool_bytes = 0;     ///< contiguous bytes available at hi_in during MLP (gate+up+down) calls
    uint8_t* spare = nullptr;      ///< memory dead during single-matrix attention calls, for wider weight strips, and from a fused
                                   ///< layer's attention output product to its end, for that product's rows
    size_t spare_bytes = 0;
    const uint8_t* ahead = nullptr;   ///< the matrix (its trellis) whose first strip a fused NVFP4 call left decoded for the next one
};

/// Prompt precision mode for dense STQ-Trellis projections (decode T = 1..64 is always FP16).
enum class StqPromptMode {
    Hybrid = 0,     ///< Attention in FP16 (f16 block accum + f32 outer), MLP in MXFP8 (mxf8f6f4, f32 accum)
    Fp16 = 1,       ///< Exact FP16->FP32 path for both Attention and MLP (reference baseline)
    Mxfp8All = 2,   ///< MXFP8 (mxf8f6f4, f32 accum) for both Attention and MLP
    Nvfp4All = 3,   ///< NVFP4 (mxf4nvf4 W4A4 via fp4_dense TMA, f32 accum) for both Attention and MLP
};

/// Active prompt mode (defaults to Nvfp4All).
StqPromptMode stq_prompt_mode();
/// Overrides the active prompt mode (for parity tests).
void stq_set_prompt_mode(StqPromptMode mode);

/// Bytes of StqDecodeScratch for up to `rows` rows, `max_k` and `max_out` the widest input and output of the products
/// that use it.
size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out);
/// Carves `s` out of a 256-byte-aligned device buffer `base` of at least stq_decode_scratch_bytes().
void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out);

/// Bytes of StqPromptScratch for up to `rows` rows, `max_e` = max(E, qd), and `max_f` = F.
size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f);
/// Carves `s` out of a 256-byte-aligned device buffer `base` of at least stq_prompt_scratch_bytes().
void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f);

/// Configures kernel attributes on the current CUDA device ahead of any CUDA graph capture. Safe to call repeatedly.
void stq_dense_prepare_device();

// ---- Decode kernels (T = 1..64, per-128-block scaled FP16 activations, bit-identical across T and position) ----------

/// y[t * ld_y + r] = (W * x[t])_r for T in 1..64. `x` is [T][m.K] in BF16 (`x_bf16` true) or FP32 (`x_bf16` false).
/// A null `y` leaves the inner product to a fused consumer.
void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream);

/// Fused gate + up + SwiGLU for T in 1..64: h = silu(gate * x) * (up * x). Writes BF16 [T][rows] into `act_h` (when
/// non-null) and/or FP32 [T][rows] into `y_f32` (when non-null).
void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream);

/// Fused dense STQ MLP for T in 1..64: y = down * (silu(gate * x) * (up * x)), fusing SwiGLU output Hadamard directly
/// with down's input Hadamard + hi/lo split in FP32 without a BF16 round-trip.
void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream);

/// The partial sums a product of T rows leaves in sc.inner_u, [parts][T][m.rows]: its consumer adds them in order.
int stq_dense_parts(const StqDenseMat& m, int T);

/// Same as stq_dense_gemm, skipping input Hadamard+scale when sc.act_hi/sc.act_inv were populated by a fused producer.
/// A null `y` leaves the inner product to a fused consumer (add_norm_stq, ffn_end, attn_prep, attn_decode, draft_glue.hpp's).
void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream);

/// What a product of T rows left: [parts][T][rows] partial sums, and the scale of its outputs.
struct StqInner {
    const float* u = nullptr;
    const uint16_t* svh = nullptr;
    int64_t rows = 0;
    int T = 0, parts = 1;
};
/// The sums stq_dense_gemm(m, .., nullptr, .., T, sc) and stq_dense_gemm_prepped leave.
StqInner stq_inner(const StqDenseMat& m, int T, const StqDecodeScratch& sc);

/// Same as stq_dense_swiglu, skipping dual input Hadamard+scale when sc.act_hi/sc.act_inv were populated by add_norm_stq.
void stq_dense_swiglu_prepped(const StqDenseMat& gate, const StqDenseMat& up, uint16_t* act_h, float* y_f32, int T,
                              const StqDecodeScratch& sc, void* stream);

/// Same as stq_dense_mlp, skipping dual input Hadamard+scale when sc.act_hi/sc.act_inv were populated by add_norm_stq.
void stq_dense_mlp_prepped(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, float* y,
                           int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream);

// ---- Prompt kernels (M = 1..kChunk, PAIR1 decoded on the fly, row-invariant products in StqPromptMode's format) ------

/// Row-wise RMS norm in FP32 (same 1024-thread reduction order as ffn_end): out[r][i] = rms(x[r]) * w[i].
void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream);

/// y[t * ld_y + r] = (W * x[t])_r for M in 1..kChunk. Row-invariant across M, chunk splits, and GPU splits.
/// `x` is [M][m.K] in FP32 (`x_bf16` false) or BF16 (`x_bf16` true). Here and below, `y` stands on 16 bytes and `ld_y` is a
/// multiple of 4.
void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream, StqPromptMode mode = stq_prompt_mode());

/// Fused gate + up + SwiGLU for M in 1..kChunk, writing FP32 [M][rows] into `y_f32` and/or BF16 [M][rows] into `act_h`.
void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream);

/// Fused dense STQ prompt MLP for M in 1..kChunk: strips gate+up in L2-friendly chunks of kStripRows, fuses SwiGLU
/// with down's input Hadamard + scaling, then runs down into y[M][ld_y].
void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream);

/// Fused RMS norm + dense STQ prompt MLP for M in 1..kChunk: avoids materializing the [M][E] normed FP32 buffer
/// between add_norm and gate/up input Hadamard/quantization.
void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream);

/// The step of the residual behind a product of a fused layer, x += RMSNorm(product) * post_w, and the inputs of the products after it.
/// x is written once a layer: stq_prompt_gemm_residual holds its product back in the scratch's spare memory, stq_prompt_mlp_residual adds both.
struct StqPromptResidual {
    float* x = nullptr;                ///< residual stream [M][E] FP32 (updated in-place by stq_prompt_mlp_residual)
    const float* post_w = nullptr;     ///< post-projection RMSNorm weight [E]
    float post_eps = 0.0f;
    const float* held_w = nullptr;     ///< stq_prompt_mlp_residual: the same of the product held back
    float held_eps = 0.0f;
    const float* next_w = nullptr;     ///< the next input's RMSNorm weight [E]
    float next_eps = 0.0f;
    const StqDenseMat *next_gate = nullptr, *next_up = nullptr, *next_down = nullptr;   ///< stq_prompt_gemm_residual: the MLP after it
    const StqDenseMat* next_qgkv = nullptr;   ///< stq_prompt_mlp_residual: the next layer's matrix, if that one fuses
};

bool stq_prompt_fuses(const StqDenseMat& qgkv, const StqDenseMat& o, const StqDenseMat& gate,
                      const StqDenseMat& up, const StqDenseMat& down, int M, const StqPromptScratch& sc);

void stq_prompt_prep_in(const StqDenseMat& m, const float* x, const float* norm_w, float eps, int M,
                        StqPromptScratch& sc, void* stream);

/// The product of the input a call before prepared: y [M][ld_y] in BF16.
void stq_prompt_gemm_prepped(const StqDenseMat& m, uint16_t* y, int64_t ld_y, int M, StqPromptScratch& sc, void* stream);

/// The places stq_prompt_prep_in writes a product's input to, for a kernel that has the rows at hand: times `suh`, turned by blocks of
/// 128, as E2M1 codes [M][K / 2] in steps [M][K / 16], one for sixteen (code_step in stq_prompt_turn.cuh).
struct StqPromptInput {
    const uint16_t* suh = nullptr;
    uint8_t* codes = nullptr;
    uint16_t* steps = nullptr;
};
StqPromptInput stq_prompt_input(const StqDenseMat& m, int M, const StqPromptScratch& sc);

/// The product of the input in stq_prompt_input's places.
void stq_prompt_gemm_residual(const StqDenseMat& m, const StqPromptResidual& res, int M,
                              StqPromptScratch& sc, void* stream);

void stq_prompt_mlp_residual(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                             const StqPromptResidual& res, int M, StqPromptScratch& sc, void* stream);

}  // namespace basalt::models::museglimmer
