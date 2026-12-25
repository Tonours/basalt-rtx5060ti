// src/models/museglimmer/kernels/stq_prompt_internal.cuh - internal declarations of the STQ prompt path: stq_prompt.cu
// (FP16->FP32 / FP16->FP16 GEMMs and mode dispatch), stq_prompt_mxfp8.cu (MXFP8), stq_prompt_nvfp4.cu (NVFP4: the calls and
// the rows between two products) and stq_prompt_tile.cu (its products); and the launch check of the STQ files.
#pragma once

#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_pair_common.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::stq_detail {

/// Throws the CUDA error a launch left.
inline void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}
inline size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

/// Configures dynamic shared memory attributes for MXFP8 prompt kernels on the current device (before graph capture).
void stq_prompt_mxfp8_prepare_device();

/// Single-matrix MXFP8 prompt GEMM: y[M][ld_y] = (W * x)^T with fused output Hadamard-128 * svh epilogue.
void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st);

/// Fused gate + up + SwiGLU using MXFP8 (mxf8f6f4) in L2-friendly kStripRows strips.
void stq_prompt_mxfp8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st);

/// Fused dense STQ prompt MLP using MXFP8 (mxf8f6f4). When `norm_w` is non-null, fuses FP32 RMS norm directly into
/// gate+up input Hadamard + MXFP8 quantization without materializing [M][E] normed FP32 activations.
void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st);

/// Single-matrix NVFP4 (W4A4) prompt GEMM.
void stq_prompt_nvfp4_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st);
/// Fused dense STQ prompt MLP using NVFP4 (W4A4).
void stq_prompt_nvfp4_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st);

bool stq_prompt_nvfp4_fuses(const StqDenseMat& qgkv, const StqDenseMat& o, const StqDenseMat& gate,
                            const StqDenseMat& up, const StqDenseMat& down, int M, const StqPromptScratch& sc);

void stq_prompt_nvfp4_prep_in(const StqDenseMat& m, const float* x, const float* norm_w, float eps, int M,
                              StqPromptScratch& sc, cudaStream_t st);

void stq_prompt_nvfp4_gemm_prepped(const StqDenseMat& m, uint16_t* y, int64_t ld_y, int M, StqPromptScratch& sc, cudaStream_t st);

StqPromptInput stq_prompt_nvfp4_input(const StqDenseMat& m, int M, const StqPromptScratch& sc);
void stq_prompt_nvfp4_gemm_residual(const StqDenseMat& m, const StqPromptResidual& res, int M,
                                    StqPromptScratch& sc, cudaStream_t st);

void stq_prompt_nvfp4_mlp_residual(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                                   const StqPromptResidual& res, int M, StqPromptScratch& sc, cudaStream_t st);

// ---- The W4A4 product of a strip of weight rows, stq_prompt_tile.cu --------------------------------------------------

/// Rows row0 .. row0 + rows - 1 of `m` as NVFP4 planes at `at` (row0 a multiple of 32, rows of 128).
struct StqStrip {
    const StqDenseMat* m = nullptr;
    int row0 = 0, rows = 0;
    uint8_t* at = nullptr;
};
struct DequantNv4Args;
DequantNv4Args strip_args(const StqStrip& s);

/// How a tile's sums leave it.
enum class StqTileOut {
    Turned,   ///< the matrix's outputs, FP32
    Rows,     ///< the matrix's outputs, BF16, and the sums of their squares
    Gate,     ///< SiLU of the matrix's outputs, BF16
    Down,     ///< the matrix's outputs times Gate's, turned for the next product and rounded: its codes and their steps
};
struct StqTileProduct {
    const void* act = nullptr;       ///< the chunk's rows, fp4_dense's activation planes
    const float* gs = nullptr;       ///< and their scales (16-byte aligned)
    StqTileOut out = StqTileOut::Turned;
    void* dst = nullptr;             ///< token t's outputs from the strip's first row at t * ld (16-byte aligned, ld a multiple of 8)
    int64_t ld = 0;
    float* sums = nullptr;           ///< Rows: the sums of squares by 128 rows of the matrix [M][cols / 128] (optional)
    const uint16_t* gate = nullptr;  ///< Down: Gate's outputs for the same strip, `ld` apart
    const uint16_t* suh = nullptr;   ///< Down: the next product's input signs [cols]
    uint8_t* codes = nullptr;        ///< Down: its codes [M][cols / 2]
    uint16_t* steps = nullptr;       ///< Down: and their steps [M][cols / 16], for stq_prompt_steps
    int cols = 0;                    ///< Rows: the matrix's rows; Down: the next product's columns
};
/// Blocks of a tile product that run at once on the current device, and the tokens of a tile where M rows are multiplied (half a tile
/// in a short call, whose products take less time than the decoding beside them).
int stq_prompt_tile_blocks();
int stq_prompt_tile_tokens(int M);
/// The strip `w` times M rows; `next` (optional): a strip decoded meanwhile, elsewhere than anything the product reads.
void stq_prompt_tile(const StqTileProduct& p, const StqStrip& w, const StqStrip* next, int M, cudaStream_t st);

/// One or two activations of M rows x `cols` values whose codes are written: their steps (code_step) [M][cols / 16], the planes to
/// complete with the scales, and the token scales to write.  `sums` (optional): the sums of squares [M][cols / 128] of the rows
/// the RMSNorm (`eps`) of both is of.
struct StqSteps {
    const uint16_t* steps[2] = {nullptr, nullptr};
    uint8_t* act[2] = {nullptr, nullptr};
    float* gs[2] = {nullptr, nullptr};
    int cols = 0;
    const float* sums = nullptr;
    float eps = 0.0f;
};
void stq_prompt_steps(const StqSteps& s, int M, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
