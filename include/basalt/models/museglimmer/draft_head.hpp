// include/basalt/models/museglimmer/draft_head.hpp - the drafter's head: the likeliest tokens of a block's rows by the
// target's NVFP4 head, found through a small factor of it.
//
// The drafter's states fill few of the head's directions. A pack may hold the head's factor over them (DraftHead): the
// basis turns a state into kDraftHeadRank coordinates z, and a token's approximate product is
//   a z[0] + b + s4 (c4 . z[1 .. 64]) + s2 (c2 . z[65 ..]),
// its codes in four and two bits around their middle (7.5 and 1.5), a, b, s4 and s2 its fp16 numbers. A row's candidates
// are, of each chunk's four best tokens, those whose approximate product comes within kDraftHeadMargin of the row's best,
// kDraftHeadKeep at most; their exact products give the row's best tokens. A row's result depends on that row alone.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kDraftHeadDims4 = 64, kDraftHeadDims2 = 384;
constexpr int kDraftHeadRank = 1 + kDraftHeadDims4 + kDraftHeadDims2;
constexpr int kDraftHeadBasisRows = (kDraftHeadRank + 127) / 128 * 128;   // the basis's rows, zeros past the rank: whole NVFP4 tiles
constexpr int kDraftHeadChunk = 128;                                      // tokens of a chunk of the factor
constexpr int kDraftHeadKeep = 384;
constexpr float kDraftHeadMargin = 10.0f;

/// A token's bytes: its codes, then its four numbers.
constexpr int kDraftHeadTokenBytes = kDraftHeadDims4 / 2 + kDraftHeadDims2 / 4 + 8;

/// The factor in chunks of kDraftHeadChunk tokens: token t is the t / n-th of chunk t % n, n = rows / kDraftHeadChunk, so
/// that neighbours of the vocabulary, often drafted together, lie in different chunks. A chunk, in tiles of 16 tokens:
/// the codes [8 tiles][4-bit words, then 2-bit words][32 lanes] of 16 bytes as an int8 product's fragments hold them
/// (lane 4 g + t: tokens g and g + 8, dimensions 4 t .. + 3 and 16 + 4 t .. + 3 of every 32, a step's bits above the last's),
/// then the numbers [8 tiles][8]: a, b, s4, s2 of token g, then of token g + 8.
struct DraftHead {
    const uint8_t* basis = nullptr;        ///< NVFP4 planes [kDraftHeadBasisRows][K]
    const float* basis_scale = nullptr;    ///< the planes' multiplier
    const uint8_t* factor = nullptr;       ///< [rows][kDraftHeadTokenBytes]
    int64_t rows = 0;                      ///< the head's rows, a multiple of kDraftHeadChunk
};

/// The scratch of draft_head_logprobs for any number of rows.
std::size_t draft_head_scratch_bytes(int64_t rows) noexcept;

/// For rows 0 .. n_rows - 1 of the states x (bf16 [n_rows][K]) and their coordinates z ([n_rows][ld_z], the basis's product):
/// the top_k tokens under n_vocab with the largest products of the target's head (its NVFP4 planes and their multiplier)
/// among the candidates, in row_logprobs's layout. A row's log probabilities are up to one shift, its largest product (in the
/// place of the logsumexp); its pick's is -inf. Capturable.
void draft_head_logprobs(const DraftHead& h, const float* z, int64_t ld_z, const void* head_planes, const float* head_scale,
                         const void* x_bf16, int64_t K, int n_rows, int n_vocab, int top_k, float* out_lp, void* scratch,
                         void* stream, const uint8_t* exact_scales = nullptr, int64_t exact_rows = 0);

}  // namespace basalt::models::museglimmer
