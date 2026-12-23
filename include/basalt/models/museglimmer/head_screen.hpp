// include/basalt/models/museglimmer/head_screen.hpp - 2-bit per-128 Blackwell INT8-MMA draft head screener
// for Muse Glimmer NVFP4 lm_head: screens all V vocabulary rows in ~0.8 ms across Rh draft rows, then rescores
// the top-128 candidates per row with the exact NVFP4 lm_head weights and outputs row_logprobs-compatible d.lp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

struct Nvfp4HeadScreen {
    uint8_t* codes = nullptr;   ///< [V_pad/16][K/128][32] uint4 (2-bit bit-plane-interleaved codes)
    uint16_t* scales = nullptr; ///< [V_pad/16][K/128][16] fp16 (row 0..7, 8..15 interleaved as 8 half2)
    int64_t V_pad = 0;          ///< padded rows (multiple of 128)
    int64_t K = 0;              ///< hidden width (multiple of 128)
};

bool nvfp4_head_screen_supported(int64_t K, int64_t V_pad) noexcept;
size_t nvfp4_head_screen_bytes(int64_t V_pad, int64_t K) noexcept;
size_t nvfp4_head_screen_scratch_bytes(int max_rows, int64_t V_pad, int64_t K) noexcept;

/// Builds the 2-bit per-128 unshrunk screen directly on GPU from exact NVFP4 planes `head_planes` + `*head_scale`.
void nvfp4_head_screen_pack(const void* head_planes, const float* head_scale, int64_t V_pad, int64_t K,
                            void* screen_buf, Nvfp4HeadScreen& out, void* stream);

/// Screens all `n_vocab` rows for `n_rows` BF16 activations `x_bf16[n_rows][K]`, rescores top-128 candidates
/// (+ `picks[r]`) with exact `head_planes`/`head_scale`, and writes row_logprobs-compatible output to `out_lp`.
/// 100% CUDA-graph capturable.
void nvfp4_head_screen_logprobs(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                                const void* x_bf16, int n_rows, int n_vocab, const int32_t* picks, int top_k,
                                float* out_lp, void* scratch, void* stream);

/// Two-stage verify head: screens all `n_vocab` rows for `n_rows` BF16 activations `x_bf16[n_rows][K]`, rescores
/// top-128 candidates per row with exact `head_planes`/`head_scale`, applies `out_mult` + `softcap`, and writes
/// `[n_rows][n_vocab]` logits (`-INFINITY` outside rescored candidates, exact softcapped logits inside).
/// When `out_greedy != nullptr`, skips the full `-INFINITY` clear/scatter and writes each row's exact greedy argmax
/// token id (lowest id on ties) directly into `out_greedy[0..n_rows-1]`.
/// Safe for greedy and `top_k <= 64` sampling without modifiers/masks/penalties. 100% CUDA-graph capturable.
void nvfp4_head_screen_verify(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                              const void* x_bf16, int n_rows, int n_vocab, float out_mult, float softcap,
                              float* out_logits, void* scratch, void* stream, int32_t* out_greedy = nullptr);

}  // namespace basalt::models::museglimmer
