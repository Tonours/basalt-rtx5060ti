// src/models/museglimmer/kernels/attn_split.cuh - how the decode attention splits a row's keys (attn.cu, attn_mma.cu,
// attn_fp4.cu, attn_win.cu): in chunks by the row's own key count, so a row's bits do not depend on the other rows of its call; each
// chunk's unnormalized output per query head goes to the scratch [row][head][chunk][hd], its (max, sum) after those of every
// row of the call ([row][head][chunk][2] at part_ml), merged by attn.cu. A warp's stores fill whole 32-byte sectors.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kMaxChunks = 36;     // chunks a row's keys split into at most, and the scratch's stride

// Where a call of `rows` rows keeps its chunks' (max, sum) pairs in the scratch, in floats.
__host__ __device__ __forceinline__ size_t part_ml(int rows, int n_head) { return (size_t) rows * n_head * kMaxChunks * kHeadDim; }

// A decode query over a window layer's fp16 ring: its fp16 rounding, then what the rounding leaves, as the A fragments of the
// products (m16n8k16: 16 channels a step) whose rows are a key/value head's 16 query heads. In the place of those heads' fp32
// rows, lane 4 g + t of (row, key/value head) has the four words of step s at query_words(s, lane), a warp's side by side:
//   [x]  channels 16 s + 8 (x >> 1) + 2 t + 0..1 of query head g + 8 (x & 1); the rest of step s at step kQuerySteps + s
constexpr int kQuerySteps = kHeadDim / 16;
__host__ __device__ __forceinline__ constexpr int query_words(int step, int lane) { return 128 * step + 4 * lane; }

// How a layer's keys are cut: into at most `chunks` chunks whose length is a multiple of `unit` keys, or `least` keys. A grid
// of these chunks over a window's groups of rows and key/value heads fills whole waves of blocks.
struct Cut {
    int chunks, unit, least;
};
__host__ __device__ __forceinline__ constexpr Cut cut_of(KvType kv, int window) {
    return kv == KvType::N4 ? Cut{18, 64, 64} : kv == KvType::F16 && window > 0 ? Cut{9, 16, 16} : Cut{kMaxChunks, 32, 16};
}

// A row's split: its first key and key count, its chunk length and count, from its own position only.
struct Split {
    int lo, n;
    int len;
    int chunks;
};
__host__ __device__ __forceinline__ int chunk_len(int n, Cut c) {
    const int len = (n + c.chunks - 1) / c.chunks;
    return len < c.least ? c.least : (len + c.unit - 1) / c.unit * c.unit;
}
// The most chunks any row of at most n keys splits into (a launch's grid; chunk_len is not monotonic in n).
inline int chunk_bound(int64_t n, Cut c) { return (int) std::min<int64_t>((n + c.least - 1) / c.least, c.chunks); }
__device__ __forceinline__ Split split_of(int pos, int window, Cut c) {
    Split s;
    s.lo = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
    s.n = pos - s.lo + 1;
    s.len = chunk_len(s.n, c);
    s.chunks = (int) ((unsigned) (s.n + s.len - 1) / (unsigned) s.len);
    return s;
}

// The keys of chunk ch: those any of the rows pos[0 .. rows - 1] has in it, and row `row`'s own (none: hi is -1).
struct ChunkKeys {
    int min = INT_MAX, max = -1, lo = 0, hi = -1;
};
__device__ __forceinline__ ChunkKeys chunk_keys(const int32_t* pos, int rows, int row, int window, Cut c, int ch) {
    ChunkKeys k;
#pragma unroll 1
    for (int j = 0; j < rows; ++j) {
        const Split sp = split_of(pos[j], window, c);
        const int at = ch * sp.len;
        if (at >= sp.n) continue;
        const int lo = sp.lo + at, hi = sp.lo + min(at + sp.len, sp.n) - 1;
        k.min = min(k.min, lo), k.max = max(k.max, hi);
        if (j == row) k.lo = lo, k.hi = hi;
    }
    return k;
}

// The rows of a call in groups of at most `most` rows of one segment, so that a block reads one cache: group i is rows
// r0[i] .. r0[i] + rn[i] - 1, of segment seg[i].
struct RowGroups {
    uint8_t r0[kBatchRows] = {}, rn[kBatchRows] = {}, seg[kBatchRows] = {};
};
static_assert(kBatchRows <= 255, "a group's rows fit in uint8_t");
inline int row_groups(const KvSegs& kv, int rows, int most, RowGroups& g) {
    int n = 0;
    for (int s = 0; s < std::max(1, (int) kv.at.n); ++s) {
        const int b = kv.at.n > 0 ? kv.at.row0[s] : 0, e = kv.at.n > 0 ? kv.at.row0[s + 1] : rows;
        for (int r = b; r < e; r += most, ++n) g.r0[n] = (uint8_t) r, g.rn[n] = (uint8_t) std::min(most, e - r), g.seg[n] = (uint8_t) s;
    }
    return n;
}

// The chunks of every row (`a.max_keys` bounds the grid) into a.scratch, on the tensor cores: over a window layer's fp16 ring
// (attn_win.cu), over a global layer's NVFP4 cache (attn_fp4.cu), over any other cache (attn_mma.cu).
void attn_chunks_win(const Attn& a, int rows, cudaStream_t st);
void attn_chunks_fp4(const Attn& a, int rows, cudaStream_t st);
void attn_chunks(const Attn& a, int rows, cudaStream_t st);

}  // namespace basalt::models::museglimmer
