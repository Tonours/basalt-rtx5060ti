// src/models/museglimmer/kernels/stq_pair_common.cuh - header-only device helpers shared by Muse Glimmer's dense
// STQ-Trellis (PAIR1) decode and prompt kernels (no __global__ definitions).
// Codebook constants (PAIR1_ROWS, pair1-w16-v1, digest c089b4eb) match tools/convert/stq.py and exl3_common.cuh.
#pragma once

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

constexpr int kHad = 128;

struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};

__host__ __device__ constexpr PairRow pair_row(int n) {
    constexpr PairRow kRows[21] = {
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n24
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n26
        {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n28
        {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n30
        {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n32
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n34
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n36
        {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n38
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n40
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n42
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n44
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n46
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n48
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n50
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n52
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n54
        {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},   // n56
        {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},   // n58
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n60
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n62
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n64
    };
    return kRows[(n - 24) / 2];
}
__host__ __device__ constexpr uint32_t pair_mask1_rot3(const PairRow& p) {
    return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
}
__host__ __device__ constexpr int pair_step_end(int n, int t) { return ((t + 1) * n) >> 4; }

// Returns raw PAIR1 weights scaled by 2^-12: some are FP16 subnormals, which the .f16 MMA preserves (the parity tests
// compare against an FP64 reference). Callers absorb the exact power-of-2 factor 2^12 (4096) into activation packing or
// dequant scales, which saves every decode and prompt kernel a multiply per weight pair.
__device__ __forceinline__ uint32_t pair_bits_rot3(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    return *(const uint32_t*) &sum;
}

// Bit-identical decode variant with one fewer byte permute for WS decode kernels (verified over all 21 x 65536 states).
__device__ __forceinline__ uint32_t pair_bits_rot3_light(uint32_t cw, uint32_t mult, uint32_t mask0,
                                                         uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const __half2 a = *(const __half2*) &h0;
    const __half2 b = *(const __half2*) &h1;
    const __half2 w = __halves2half2(__hadd(a.x, a.y), __hadd(b.x, b.y));
    return *(const uint32_t*) &w;
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// FP16-accumulate MMA, at twice the rate of the FP32 one: for per-128-K-block partial sums folded into FP32 outer accum.
__device__ __forceinline__ void mma16816_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Fold one FP16 pair-accumulated 16x8 block into FP32 outer accumulators with identical rounding order in every
// decode kernel, so all T = 1..64 produce bit-identical rows.
__device__ __forceinline__ void fold_f16_block(float (&rh0)[4], float (&rh1)[4],
                                               const uint32_t (&dh0)[2], const uint32_t (&dh1)[2],
                                               float s0, float s1) {
    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[0]));
    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[1]));
    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[0]));
    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[1]));
    rh0[0] = fmaf(p0a.x, s0, rh0[0]);
    rh0[1] = fmaf(p0a.y, s1, rh0[1]);
    rh0[2] = fmaf(p0b.x, s0, rh0[2]);
    rh0[3] = fmaf(p0b.y, s1, rh0[3]);
    rh1[0] = fmaf(p1a.x, s0, rh1[0]);
    rh1[1] = fmaf(p1a.y, s1, rh1[1]);
    rh1[2] = fmaf(p1b.x, s0, rh1[2]);
    rh1[3] = fmaf(p1b.y, s1, rh1[3]);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_evict_16(void* smem_ptr, const void* glob_ptr, unsigned long long policy) {
    asm volatile("cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 ::"r"((unsigned) __cvta_generic_to_shared(smem_ptr)), "l"(glob_ptr), "l"(policy));
}

__device__ __forceinline__ unsigned long long evict_first() {   // a window reads the weights once: they leave the cache first
    unsigned long long once;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(once));
    return once;
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// Compile-time PAIR1 bit-window extractor for hot rates (n = 40, 48, 56, 64). kDot: the unit that takes the fields (ext16).
template<int N, bool kDot = true>
struct StaticPairWin {
    static constexpr int W = N >> 1;
    static constexpr int kind = (pair_step_end(N, 7) - pair_step_end(N, 1) + 16 <= 32) ? 1 : 2;
    static constexpr int NW = kind == 1 ? 2 : 4;
    int idx[NW];
    int sh[2];
    __device__ __forceinline__ explicit StaticPairWin(int lane) {
        const int e0 = pair_step_end(N, 8 * lane - 1);
#pragma unroll
        for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
            const int e = e0 + (kind == 1 ? pair_step_end(N, 7) : pair_step_end(N, 4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            idx[2 * g] = hi;
            idx[2 * g + 1] = m1;
        }
    }
    // Bits o .. o + 15 of v (o a constant).  With kDot a half is taken by a dot product with 1: the table lookups fill the unit
    // of the logic instructions, and leave the multiplier's idle.
    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if constexpr (!kDot) return (v >> o) & 0xffffu;
        if (o == 0) return __dp2a_lo(v, 1u, 0u);
        if (o == 16) return __dp2a_lo(v, 0x100u, 0u);
        if (o < 16) return __dp2a_lo(v * (1u << (16 - o)), 0x100u, 0u);
        return __dp2a_lo(v >> o, 1u, 0u);
    }
    template<bool kLight = false>
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t (&a)[4]) const {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        uint32_t st1, st3, st5, st7;
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            st1 = ext16(v, pair_step_end(N, 7) - pair_step_end(N, 1));
            st3 = ext16(v, pair_step_end(N, 7) - pair_step_end(N, 3));
            st5 = ext16(v, pair_step_end(N, 7) - pair_step_end(N, 5));
            st7 = ext16(v, 0);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            st1 = ext16(v0, pair_step_end(N, 3) - pair_step_end(N, 1));
            st3 = ext16(v0, 0);
            st5 = ext16(v1, pair_step_end(N, 7) - pair_step_end(N, 5));
            st7 = ext16(v1, 0);
        }
        if constexpr (kLight) {
            a[0] = pair_bits_rot3_light(st1, p.mult, p.mask0, m1);
            a[1] = pair_bits_rot3_light(st5, p.mult, p.mask0, m1);
            a[2] = pair_bits_rot3_light(st3, p.mult, p.mask0, m1);
            a[3] = pair_bits_rot3_light(st7, p.mult, p.mask0, m1);
        } else {
            a[0] = pair_bits_rot3(st1, p.mult, p.mask0, m1);
            a[1] = pair_bits_rot3(st5, p.mult, p.mask0, m1);
            a[2] = pair_bits_rot3(st3, p.mult, p.mask0, m1);
            a[3] = pair_bits_rot3(st7, p.mult, p.mask0, m1);
        }
    }
};

// Runtime PAIR1 bit-window extractor covering all 21 even rates: KIND = 1 for n <= 42, KIND = 2 for n >= 44.
template<int KIND>
struct DynPairWin {
    static constexpr int NW = KIND == 1 ? 2 : 4;
    int idx[NW];
    int sh[KIND];
    uint32_t d[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ DynPairWin(int lane, int n) {
        const int W = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        if constexpr (KIND == 1) {
            const int e = e0 + e7;
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            d[0] = (uint32_t) (e7 - e1);
            d[1] = (uint32_t) (e7 - e3);
            d[2] = (uint32_t) (e7 - e5);
        } else {
            const int ea = e0 + e3, eb = e0 + e7;
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            idx[3] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            d[0] = (uint32_t) (e3 - e1);
            d[1] = (uint32_t) (e7 - e5);
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3((v >> d[0]) & 0xffffu, mult, mask0, mask1);
            a[1] = pair_bits_rot3((v >> d[2]) & 0xffffu, mult, mask0, mask1);
            a[2] = pair_bits_rot3((v >> d[1]) & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v & 0xffffu, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3((v0 >> d[0]) & 0xffffu, mult, mask0, mask1);
            a[1] = pair_bits_rot3((v1 >> d[1]) & 0xffffu, mult, mask0, mask1);
            a[2] = pair_bits_rot3(v0 & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v1 & 0xffffu, mult, mask0, mask1);
        }
    }
};

// Normalized 128-point Sylvester-Hadamard transform over a 128-thread block (matches exl3_common.cuh bit-for-bit).
__device__ __forceinline__ float fwht128(float v, float* sm, int i) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? o - v : v + o;
    }
    // Read the three partners once. Rebuild the other half's distance-32 butterfly
    // locally so both final stages use one shared exchange, in the same arithmetic order.
    sm[i] = v;
    __syncthreads();
    const float a = sm[i ^ 32], b = sm[i ^ 64], c = sm[i ^ 96];
    __syncthreads();  // the next transform may reuse sm
    const float here = (i & 32) ? a - v : v + a;
    const float there = (i & 32) ? c - b : b + c;
    v = (i & 64) ? there - here : here + there;
    return v * 0.08838834764831845f;
}

// Position of input i (0..127) inside a 128-value block stored in mma B-fragment order per 16-input tile.
__device__ __forceinline__ int frag_pos(int i) {
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Power-of-two per-128-block scaling into single FP16 (11-bit mantissa; decode path), stored in coalesced tile-major
// layout hi[((m * (n/16) + kt) * T + t) * 16 + frag_pos16] and inv[(m * (n/128) + blk) * T + t] so every warp's
// 8-token LDG.E.64 reads 2 contiguous 128-byte cache lines instead of 8 scattered rows.
__device__ __forceinline__ void split128_hi(float v, float* smax, __half* hi, float* inv,
                                            int m, int t, int T, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[warp] = mx;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    __syncthreads();
    const bool live = amax >= 0x1p-100f;
    // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) is bounded by
    // 32768 < 65504 (overflow-proof for FP16-accumulate MMA) while retaining 20 binary orders of normal FP16 range.
    const float s = live ? __uint_as_float((uint32_t) (127 + 15 - ((int) ((__float_as_uint(amax) >> 23) & 0xff) - 126)) << 23) : 0.f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const size_t kt = (size_t) blk * 8u + (size_t) (tx >> 4);
    const size_t p = (((size_t) m * (size_t) (n >> 4) + kt) * (size_t) T + (size_t) t) * 16u +
                     (size_t) frag_pos((int) (tx & 15u));
    hi[p] = __float2half_rn(v * s);
    if (tx == 0) {
        inv[((size_t) m * (size_t) (n / kHad) + (size_t) blk) * (size_t) T + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 3) << 23) : 0.f;
    }
}

// Power-of-two per-128-block scaling into single FP16 (11-bit mantissa; prompt path), stored in mma B-fragment order.
// Writes `inv` in coalesced K-block-major layout inv[(mat * nb + blk) * M + t] so every CTA's 128-token block reads
// 4 contiguous cache lines per K-block instead of 128 strided lines.
__device__ __forceinline__ void split128_hi_t(float v, float* smax, __half* hi, float* inv,
                                              int mat, int t, int M, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) is bounded by
    // 32768 < 65504 (overflow-proof for FP16-accumulate MMA) while retaining 20 binary orders of normal FP16 range.
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 15 - ex) << 23) : 0.f;
    const __half h = __float2half_rn(v * s);
    const size_t row = (size_t) mat * (size_t) M + (size_t) t;
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos((int) tx);
    hi[p] = h;
    if (tx == 0) {
        const size_t nb = (size_t) (n / kHad);
        inv[((size_t) mat * nb + (size_t) blk) * (size_t) M + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 3) << 23) : 0.f;
    }
}

// The sum of v over the warp.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Warp-level 128-point Sylvester-Hadamard transform (bit-identical to fwht128):
// each lane holds 4 contiguous elements [4*lane .. 4*lane+3], zero SMEM, zero __syncthreads().
__device__ __forceinline__ float4 fwht128warp(float4 v, int lane) {
    const float a = v.x + v.y, c = v.x - v.y;
    const float d = v.z + v.w, e = v.z - v.w;
    float f[4] = {a + d, c + e, a - d, c - e};
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float z = __shfl_xor_sync(0xffffffffu, f[q], h);
            f[q] = (lane & h) ? (z - f[q]) : (f[q] + z);
        }
    }
    return make_float4(f[0] * 0.08838834764831845f, f[1] * 0.08838834764831845f,
                       f[2] * 0.08838834764831845f, f[3] * 0.08838834764831845f);
}

// A lane's four values of a row.
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void store4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

// A lane's four fp16 scales (suh, svh) as they are stored.
__device__ __forceinline__ uint2 load_half4(const uint16_t* p) { return *reinterpret_cast<const uint2*>(p); }

// v times four fp16 scales read as `raw`; explicit __fmul_rn keeps the products out of a contraction with what follows.
__device__ __forceinline__ float4 scaled4(float4 v, uint2 raw) {
    const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(__fmul_rn(v.x, s0.x), __fmul_rn(v.y, s0.y), __fmul_rn(v.z, s1.x), __fmul_rn(v.w, s1.y));
}

// Warp-level output turn of a product: the 128-point Hadamard of its inner sums times svh (`raw`, the lane's four).
__device__ __forceinline__ float4 turn128warp(float4 u, uint2 raw, int lane) { return scaled4(fwht128warp(u, lane), raw); }

// Warp-level suh multiply (`raw_s`, the lane's four) + 128-point Hadamard + power-of-two FP16 block scaling (bit-identical to
// fwht128 + split128_hi). A warp that is not `on` stores nothing.
__device__ __forceinline__ void pack128held(float4 v, uint2 raw_s, __half* __restrict__ hi, float* __restrict__ inv,
                                            int m, int row, int T, int width, int b, int lane, bool on = true) {
    const float4 hv = fwht128warp(scaled4(v, raw_s), lane);
    const float mx = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float sc = live ? __uint_as_float((uint32_t) (127 + 15 - ex) << 23) : 0.f;
    const __half2 h01 = __halves2half2(__float2half_rn(hv.x * sc), __float2half_rn(hv.y * sc));
    const __half2 h23 = __halves2half2(__float2half_rn(hv.z * sc), __float2half_rn(hv.w * sc));
    const unsigned p0 = *reinterpret_cast<const unsigned*>(&h01);
    const unsigned q0 = *reinterpret_cast<const unsigned*>(&h23);
    const unsigned z0 = __shfl_xor_sync(0xffffffffu, (lane & 2) ? p0 : q0, 2);
    const int slot = ((lane & 1) << 1) | ((lane >> 1) & 1);
    const size_t kt = (size_t) m * (size_t) (width >> 4) + (size_t) b * 8u + (size_t) (lane >> 2);
    if (!on) return;
    reinterpret_cast<uint2*>(hi)[(kt * (size_t) T + (size_t) row) * 4u + (size_t) slot] =
        (lane & 2) ? make_uint2(z0, q0) : make_uint2(p0, z0);
    if (lane == 0) {
        inv[((size_t) m * (size_t) (width / kHad) + (size_t) b) * (size_t) T + (size_t) row] =
            live ? __uint_as_float((uint32_t) (127 + ex - 3) << 23) : 0.f;
    }
}

// A decode product sums K in quarters and adds them in pairs, in whichever kernel they meet.
constexpr int kRowsParts = 4;
__device__ __forceinline__ float add_quarters(float q0, float q1, float q2, float q3) { return (q0 + q1) + (q2 + q3); }

// Four outputs of a product that left its sum (one part), its halves' (two) or its quarters' (kRowsParts), `part` floats apart: the
// loads first, so that several are in flight together, then the sum.
template<int kParts>
struct Inner4 {
    static_assert(kParts == 1 || kParts == 2 || kParts == kRowsParts);
    float4 q[kParts];
    __device__ __forceinline__ void load(const float* u, size_t part) {
#pragma unroll
        for (int p = 0; p < kParts; ++p) q[p] = *reinterpret_cast<const float4*>(u + (size_t) p * part);
    }
    __device__ __forceinline__ float4 sum() const {
        if constexpr (kParts == 1) return q[0];
        else if constexpr (kParts == 2) return make_float4(q[0].x + q[1].x, q[0].y + q[1].y, q[0].z + q[1].z, q[0].w + q[1].w);
        else
            return make_float4(add_quarters(q[0].x, q[1].x, q[2].x, q[3].x), add_quarters(q[0].y, q[1].y, q[2].y, q[3].y),
                               add_quarters(q[0].z, q[1].z, q[2].z, q[3].z), add_quarters(q[0].w, q[1].w, q[2].w, q[3].w));
    }
};
template<int kParts>
__device__ __forceinline__ float4 inner4(const float* u, size_t part) {
    Inner4<kParts> q;
    q.load(u, part);
    return q.sum();
}
__device__ __forceinline__ float4 inner4(const float* u, size_t part, int parts) {
    return parts == 1 ? inner4<1>(u, part) : inner4<kRowsParts>(u, part);
}

__device__ __forceinline__ float load_act(const void* x, bool x_bf16, size_t idx) {
    if (x_bf16) return __bfloat162float(__ushort_as_bfloat16(static_cast<const uint16_t*>(x)[idx]));
    return static_cast<const float*>(x)[idx];
}

}  // namespace basalt::models::museglimmer::stq_detail
