// src/kernels/cuda/sampler_lists.cuh - the draw from a row's listed tokens (sample_lists) of sampler.cu.
#pragma once

#include "sampler_sort.cuh"

#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

constexpr int kListWarps = 8;

/// One block a row: a warp sorts 32 entries at a time, warp 0 merges the sorted runs into the row's first k and draws.  A
/// round over the whole row would find the same k: a token that is not listed is at -inf there, which no round picks.
__global__ void __launch_bounds__(kListWarps * 32)
sampler_lists_kernel(const int* __restrict__ ids, const float* __restrict__ logits, const int* __restrict__ n, int stride,
                     int n_vocab, const SamplerParams p, int k, int* __restrict__ out) {
    const int t = blockIdx.x, warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int entries = min(n[t], stride), runs = (entries + kSortSpan - 1) / kSortSpan;
    __shared__ int2 lists[kSamplerListMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    for (int r = warp; r < runs; r += kListWarps) {
        const int i = r * kSortSpan + lane;
        const size_t at = (size_t) t * stride + i;
        Cand c = {__int_as_float(0xff800000), n_vocab};
        if (i < entries && logits[at] > c.v) c = {logits[at], ids[at]};
        c = warp_sort32(c);
        lists[i] = make_int2(c.id, __float_as_int(c.v));
    }
    __syncthreads();
    if (warp != 0) return;
    warp_merge_lists(lists, runs, kSortSpan, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < n_vocab ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

}  // namespace
}  // namespace basalt::kernels
