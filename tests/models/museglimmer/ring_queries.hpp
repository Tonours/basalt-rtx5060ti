// tests/models/museglimmer/ring_queries.hpp - the queries attn_decode reads over a window layer's fp16 ring, made on the CPU.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>

#include <cstddef>
#include <vector>

// Queries [rows][heads][hd] as attn_prep leaves them (src/models/museglimmer/kernels/attn_split.cuh): two fp16 terms in the
// fragments of a key/value head's 16 query heads.
inline std::vector<float> ring_queries(const std::vector<float>& q) {
    constexpr int HD = basalt::models::museglimmer::kHeadDim, G = 16, kRest = 2 * 128 * (HD / 16);
    std::vector<float> out(q.size());
    for (size_t at = 0; at < q.size(); at += G * HD) {
        auto* to = reinterpret_cast<__half*>(out.data() + at);
        for (int i = 0; i < G; ++i)
            for (int c = 0; c < HD; ++c) {
                const float v = q[at + i * HD + c];
                const int lane = 4 * (i & 7) + ((c & 7) >> 1), word = 128 * (c >> 4) + 4 * lane + (i >> 3) + 2 * ((c >> 3) & 1);
                __half* h = to + 2 * word + (c & 1);
                h[0] = __float2half_rn(v), h[kRest] = __float2half_rn(v - __half2float(h[0]));
            }
    }
    return out;
}
