// src/models/museglimmer/kernels/attn_prompt.cuh - what the prompt attentions (attn_prompt.cu, attn_prompt_fp4.cu) share: the
// blocks a chunk's positions are cut into, the queries a block prepares, the outputs it leaves, and the tiles of keys and values as
// tensor copies (cp.async.bulk.tensor) counted on mbarriers, their tensor maps kernel arguments. Inlines, no kernel.
#pragma once

#include "attn_frag.cuh"
#include "stq_prompt_turn.cuh"
#include "basalt/throw.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace basalt::models::museglimmer {

/// attn_prompt of AttnPrompt::coded (attn_prompt_fp4.cu, attn_prompt_fp8_swa.cu).
void attn_prompt_fp4(const AttnPrompt& p, int rows, cudaStream_t st);
void attn_prompt_fp8_swa(const AttnPrompt& p, int rows, cudaStream_t st);

__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(smem_u32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(unsigned dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(dst),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(unsigned dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                 "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(b))
                 : "memory");
}

// A tensor map as a kernel argument (as fp4_dense_tile.cuh: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// Elements past the map's last cell come in as zeros.
inline MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
                     const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) basalt::throw_runtime("museglimmer attn_prompt: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        basalt::throw_runtime("museglimmer attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

// The blocks of a chunk, grouped by key/value head: the first `big` take `per` positions each from the chunk's end down, the rest
// `small` positions each from row `split` down.
struct Blocks {
    int big = 0, small = 0, split = 0;
};
struct Run {
    int h, first, last;   // a block's key/value head and rows
};
__device__ __forceinline__ Run run_of(const Blocks& k, int b, int n_kv, int rows, int per) {
    const bool big = b < k.big;
    int h, j;
    if (big) {
        const int big_per_h = k.big / n_kv;
        h = b / big_per_h;
        j = b - h * big_per_h;
    } else {
        const int small_per_h = (k.split + k.small - 1) / k.small;
        const int rem = b - k.big;
        h = rem / small_per_h;
        j = rem - h * small_per_h;
    }
    const int top = big ? rows : k.split, n = big ? per : k.small;
    return {h, max(0, top - (j + 1) * n), top - 1 - j * n};
}
// The pairs of values at(0) .. at(N - 1), even, of a projection's rows, every one asked for before the first is used.
template <int N, class At>
__device__ __forceinline__ void load_pairs(float2 (&y)[N], const float* x, bool bf16, const At& at) {
    if (bf16) {
        uint32_t w[N];
#pragma unroll
        for (int i = 0; i < N; ++i) w[i] = reinterpret_cast<const uint32_t*>(x)[at(i) / 2];
#pragma unroll
        for (int i = 0; i < N; ++i) y[i] = make_float2(__uint_as_float(w[i] << 16), __uint_as_float(w[i] & 0xffff0000u));
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) y[i] = *reinterpret_cast<const float2*>(x + at(i));
    }
}
// The projection's queries, row r's heads at q + r * ld, and what attn_prep's arithmetic takes besides.
struct Queries {
    const float* q;
    bool bf16;
    int64_t ld;
    RopeTab rope;
    float scale, eps;
    int rot;
};
inline Queries queries_of(const AttnPrompt& p) { return {p.q, p.bf16, p.ld_q, p.rope, p.q_scale, p.eps, p.sh.rot}; }
// A head's query of row `row` at position pos, normed, scaled and rotated. Lane t of a quad holds N channels in a row of every 4 N:
// x[i] is channel i / N * 4 N + t N + i % N, and x[i + 16] the one hd / 2 further, its partner in the rotation.
template <int N>
__device__ __forceinline__ void prepare_query(float (&x)[32], const Queries& a, int row, int head, int pos, int t) {
    const auto channel = [&](int i) { return i / N * 4 * N + t * N + i % N; };
    const size_t first = (size_t) row * a.ld + head * kHeadDim;
    float2 v[16];
    load_pairs(v, a.q, a.bf16, [&](int i) { return first + channel(2 * i); });
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        x[2 * i] = v[i].x, x[2 * i + 1] = v[i].y;
        ss = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, ss));
    }
    const float f = 1.0f / sqrtf(quad_sum(ss) / (float) kHeadDim + a.eps) * a.scale;
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] *= f;
    const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) (pos & 255) * (kHeadDim / 2);
    const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) (pos >> 8) * (kHeadDim / 2);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d = channel(i);
        if (d >= a.rot) continue;
        const float2 u = hi[d], v = lo[d];
        const float c = u.x * v.x - u.y * v.y, s = u.y * v.x + u.x * v.y, y = x[i], z = x[i + 16];
        x[i] = y * c - z * s, x[i + 16] = z * c + y * s;
    }
}
// Where a chunk's outputs go: AttnPrompt's `out`, or its `next`.
struct Outputs {
    float* rows;
    StqPromptInput next;
    int n_head;
};
// Head `head` of row `row` on its way out, pair(d) its channels 8 d + 2 t + 0..1 in lane t of a quad. A warp's lanes call it together;
// one that is not `on` stores nothing. For the next product the lanes exchange halves as they turn the head, bits 1 and 2 of
// the channel for bits 4 and 5: lane t then holds the turned channels 16 (t + 4 j) + i at w[16 j + i], with the signs had_lanes leaves.
template <class Pair>
__device__ __forceinline__ void put(const Outputs& a, int row, int head, int t, bool on, const Pair& pair) {
    using namespace stq_detail;
    const size_t at = (size_t) row * a.n_head + head;
    if (!a.next.codes) {
        if (!on) return;
#pragma unroll
        for (int d = 0; d < kHeadDim / 8; ++d) *reinterpret_cast<float2*>(a.rows + at * kHeadDim + 8 * d + 2 * t) = pair(d);
        return;
    }
    float w[32];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        constexpr float kUnit = 0.08838834764831845f;   // 128^-1/2
        const float2 v = pair(d), s = __half22float2(*reinterpret_cast<const __half2*>(a.next.suh + head * kHeadDim + 8 * d + 2 * t));
        const int i = (d >> 1 & 3) << 1 | (d & 1) << 3 | (d >> 3) << 4;
        w[i] = v.x * (s.x * kUnit), w[i + 1] = v.y * (s.y * kUnit);
    }
    had32(w);
    had_lanes(w, t, 1, 2);
    had_lanes(w, t, 2, 4);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float m = 0.f, inv;
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(w[16 * j + i]));
        const uint32_t step = code_step(m, inv);
        const float by[4] = {inv, t & 1 ? -inv : inv, t & 2 ? -inv : inv, t == 1 || t == 2 ? -inv : inv};
#pragma unroll
        for (int i = 0; i < 16; ++i) w[16 * j + i] *= by[i >> 1 & 3];
        if (!on) continue;
        reinterpret_cast<uint2*>(a.next.codes + at * (kHeadDim / 2))[t + 4 * j] = make_uint2(e2m1x8(w + 16 * j), e2m1x8(w + 16 * j + 8));
        a.next.steps[at * (kHeadDim / 16) + t + 4 * j] = (uint16_t) step;
    }
}
// Thread i of n: the gates of a block's rows into L2. The block reads them last, and the blocks of a wave end together.
__device__ __forceinline__ void warm_gates(const float* gate, bool bf16, int64_t ld, const Run& run, int heads, int i, int n) {
    const int size = bf16 ? 2 : 4, lines = heads * kHeadDim * size / 128;   // of 128 bytes
    for (; i < (run.last - run.first + 1) * lines; i += n) {
        const size_t row = (size_t) (run.first + i / lines) * ld + run.h * heads * kHeadDim;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char*>(gate) + row * size + i % lines * 128));
    }
}
// Full blocks while they fill whole waves of the card's SMs (one block an SM), then the remaining positions in at most one wave
// of smaller blocks, so the last wave's positions spread over every SM (a warp alone on its scheduler runs faster than two
// sharing one). Every row's arithmetic is the same in any block. Returns their count.
inline int cut_blocks(Blocks& k, int rows, int n_kv, int per) {
    int dev = 0, sms = 1;   // the card it runs on (a split's cards differ)
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int full = n_kv * ((rows + per - 1) / per);
    k.big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    const int covered = std::min(rows, k.big / n_kv * per);
    k.split = rows - covered;
    if (k.split == 0) return k.big;
    k.small = std::min(per, (k.split * n_kv + sms - 1) / sms);
    return k.big + n_kv * ((k.split + k.small - 1) / k.small);
}

}  // namespace basalt::models::museglimmer
