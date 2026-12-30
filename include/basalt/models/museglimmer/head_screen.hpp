// include/basalt/models/museglimmer/head_screen.hpp - Muse Glimmer's screened head: a one-bit copy of the NVFP4 lm_head
// scores every token of the vocabulary, then the tokens near each row's best are scored again with the exact weights.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// The one-bit copy. A token's row, less the mean of the head's rows, is turned by an orthonormal Hadamard of each 128
/// inputs and keeps the signs of its values (1: positive) and one scale. The signs are a codeword of a parity code over
/// the 26 slices of 256 inputs, the nearest one to the values: 20 slices are stored, 6 are exclusive-ors of stored ones.
constexpr int64_t kHeadScreenExactRows = 202048;

struct Nvfp4HeadScreen {
    uint8_t* codes = nullptr;   ///< [V_pad / 16][20][32] uint4: 16 tokens' signs of 256 inputs, as a tensor core reads them
    float* scales = nullptr;    ///< [V_pad], in units of their mean
    uint8_t* exact = nullptr;   ///< the exact scales of the first tokens, a token's side by side [min(V_pad, 202048)][416]
    int64_t V_pad = 0;          ///< the head's rows
};

/// What a row keeps: the tokens whose screened score is within kHeadReach of its best one's, and its kHeadLeast best ones
/// in any case, as a row whose best token stands high has the next ones far under it; at most kHeadCandidates, and none
/// under the score that more than kHeadCandidates tokens would reach by chance. A score is in units of the spread that signs
/// without any relation to the row would give it.
constexpr int kHeadCandidates = 1024;
constexpr int kHeadLeast = 512;
constexpr float kHeadReach = 7.f;

/// The exact logits of a screened row: n[r] <= kHeadCandidates tokens, each once, in no order.
struct HeadCandidates {
    int32_t* ids = nullptr;    ///< [rows][kHeadCandidates]
    float* logits = nullptr;   ///< [rows][kHeadCandidates]
    int32_t* n = nullptr;      ///< [rows]
};
size_t nvfp4_head_candidates_bytes(int rows) noexcept;
HeadCandidates nvfp4_head_candidates(void* buf, int rows) noexcept;

bool nvfp4_head_screen_supported(int64_t K, int64_t V_pad) noexcept;
size_t nvfp4_head_screen_bytes(int64_t V_pad) noexcept;
/// A call's memory: its own scratch, and `hits`, room for every token in each of 16 rows, which any buffer idle during the
/// call can lend.
size_t nvfp4_head_screen_scratch_bytes() noexcept;
size_t nvfp4_head_screen_hits_bytes(int64_t V_pad) noexcept;

/// Builds the one-bit copy of the exact planes `head_planes` in `screen_buf`; returns once it is there.
void nvfp4_head_screen_pack(const void* head_planes, int64_t V_pad, void* screen_buf, Nvfp4HeadScreen& out, void* stream);

/// The `top_k` best tokens of each BF16 row x_bf16[r] by their exact products, for a drafter: out_lp has row_logprobs'
/// layout (logprobs.hpp), its pairs (id, value) best first, the values up to a shift the row shares; -1 and -inf past the
/// row's candidates. The two floats before the pairs are not written. A captured graph can hold it.
void nvfp4_head_screen_logprobs(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                                const void* x_bf16, int n_rows, int n_vocab, int top_k, float* out_lp, void* scratch,
                                void* hits, void* stream);

/// The verify step's head: `out` gets each row's candidates with the full head's logits (scaled by `out_mult`, softcapped).
/// What it leaves out carries next to none of the row's probability, so greedy picks and a top_k of 64 or less without
/// penalties, bias or mask can draw from the lists. `out_greedy`, when given, gets each row's best token (the lowest id of
/// a tie). A captured graph can hold it.
void nvfp4_head_screen_verify(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                              const void* x_bf16, int n_rows, int n_vocab, float out_mult, float softcap,
                              const HeadCandidates& out, void* scratch, void* hits, void* stream,
                              int32_t* out_greedy = nullptr);

}  // namespace basalt::models::museglimmer
