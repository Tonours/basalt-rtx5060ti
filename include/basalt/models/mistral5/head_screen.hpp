// include/basalt/models/mistral5/head_screen.hpp - Mistral 5's screened verify head: a 1-bit Hadamard copy of the
// MXFP8 lm_head scores every token of the vocabulary on Blackwell tensor cores, keeps each row's top candidates by a
// histogram cut, and rescores them with the exact MXFP8 x Q8_1 product (bitwise equal to native_mxfp8_mmvq).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

/// The 1-bit Hadamard copy of an MXFP8 head [V][K] (K in {2048, 3072, 4096}, V % 128 == 0).
/// Each token's row, less the mean row, is turned by an orthonormal 128-point Sylvester-Hadamard transform and stores
/// its exact signs (1 bit/weight, laid out for m16n8k32 u8*s8 tensor cores) plus one normalized scale.
struct MxHeadScreen {
    uint8_t* codes = nullptr;   ///< [V / 16][K / 256][32] uint4
    float* scales = nullptr;    ///< [V], in units of their mean
    int64_t V = 0;
    int K = 0;
};

/// Each screened row keeps every token within kHeadReach units of its best score and at least kHeadLeast tokens,
/// capped at kHeadCandidates.
constexpr int kHeadCandidates = 1024;
constexpr int kHeadLeast = 512;
constexpr float kHeadReach = 7.f;

/// Exact logits of a screened pass: row r has n[r] <= kHeadCandidates tokens in arbitrary order.
struct HeadCandidates {
    int32_t* ids = nullptr;     ///< [rows][kHeadCandidates]
    float* logits = nullptr;    ///< [rows][kHeadCandidates]
    int32_t* n = nullptr;       ///< [rows]
};

size_t mx_head_candidates_bytes(int rows) noexcept;
HeadCandidates mx_head_candidates(void* buf, int rows) noexcept;

bool mx_head_screen_supported(int K, int64_t V) noexcept;
size_t mx_head_screen_bytes(int K, int64_t V) noexcept;
size_t mx_head_screen_scratch_bytes(int K) noexcept;
size_t mx_head_screen_hits_bytes(int64_t V) noexcept;

/// Builds the 1-bit Hadamard copy directly on GPU from exact MXFP8 head weights [V][K].
void mx_head_screen_pack(const void* mxfp8_head, int K, int64_t V, void* screen_buf, MxHeadScreen& out, void* stream);

/// Screens `n_rows` rows (in 16-row passes) and rescores the surviving candidates with exact MXFP8 x Q8_1 products
/// matching native_mxfp8_mmvq bit-for-bit. `hits` must hold mx_head_screen_hits_bytes(V) bytes (any idle buffer such as
/// the session's logits buffer). When `out_greedy` is non-null, writes each row's exact argmax token id directly.
void mx_head_screen_verify(const MxHeadScreen& screen, const void* mxfp8_head, const float* x_f32, const void* x_q8_1,
                           int n_rows, int n_vocab, const HeadCandidates& out, void* scratch, void* hits, void* stream,
                           int32_t* out_greedy = nullptr);

}  // namespace basalt::models::mistral5
