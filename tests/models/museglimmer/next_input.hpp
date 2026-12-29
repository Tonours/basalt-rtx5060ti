// tests/models/museglimmer/next_input.hpp - the prompt attention's rows left as the input of the product after it (AttnPrompt::next),
// against a double turn of the fp32 rows the same call writes.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

/// `a`'s call with its `next` set: whether every head of `out`, its fp32 rows, times a matrix' signs and turned, is there in E2M1
/// codes next to its values, each sixteen in a sixth of their largest to three fraction bits.
inline bool next_input_holds(basalt::models::museglimmer::AttnPrompt a, int rows, const std::vector<float>& out) {
    constexpr int HD = basalt::models::museglimmer::kHeadDim;
    constexpr double kValue[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const size_t K = (size_t) a.sh.n_head * HD;
    std::mt19937 rng(7);
    std::vector<__half> suh(K);
    for (__half& s : suh) s = __float2half_rn((rng() & 1 ? 1.f : -1.f) * (0.5f + (float) (rng() % 1000) / 1000.f));
    std::vector<uint8_t> codes(rows * K / 2);
    std::vector<uint16_t> steps(rows * K / 16);
    void *s, *c, *t;
    bool ok = cudaMalloc(&s, K * 2) == cudaSuccess && cudaMalloc(&c, codes.size()) == cudaSuccess &&
              cudaMalloc(&t, steps.size() * 2) == cudaSuccess;
    if (!ok) return false;
    ok = cudaMemcpy(s, suh.data(), K * 2, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset(c, 0x7F, codes.size()) == cudaSuccess &&
         cudaMemset(t, 0x7F, steps.size() * 2) == cudaSuccess;
    a.next = {static_cast<const uint16_t*>(s), static_cast<uint8_t*>(c), static_cast<uint16_t*>(t)};
    basalt::models::museglimmer::attn_prompt(a, rows, nullptr);
    ok = ok && cudaMemcpy(codes.data(), c, codes.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(steps.data(), t, steps.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (void* p : {s, c, t}) cudaFree(p);
    for (size_t b = 0; ok && b < rows * K / HD; ++b) {
        double h[HD];
        for (int i = 0; i < HD; ++i) h[i] = (double) out[b * HD + i] * __half2float(suh[b * HD % K + i]) / std::sqrt((double) HD);
        for (int d = 1; d < HD; d <<= 1)
            for (int i = 0; i < HD; ++i)
                if (!(i & d)) {
                    const double x = h[i], y = h[i | d];
                    h[i] = x + y, h[i | d] = x - y;
                }
        for (int g = 0; g < HD / 16; ++g) {
            double top = 0;
            for (int i = 0; i < 16; ++i) top = std::max(top, std::fabs(h[16 * g + i]));
            const uint32_t bits = (uint32_t) steps[b * HD / 16 + g] << 20;
            float step;
            std::memcpy(&step, &bits, 4);
            ok = ok && std::fabs(step / (top / 6) - 1) < 1.001 / 16;
            for (int i = 0; i < 16; ++i) {
                const int n = 16 * g + i, code = codes[b * HD / 2 + n / 2] >> (4 * (n & 1)) & 15;
                const double x = h[n] / step;
                double least = 1e9;
                for (const double v : kValue) least = std::min(least, std::fabs(std::fabs(x) - v));
                ok = ok && std::fabs(x - (code & 8 ? -1 : 1) * kValue[code & 7]) < least + 1e-3;
            }
        }
    }
    return ok;
}
