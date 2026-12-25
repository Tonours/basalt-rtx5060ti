// src/models/museglimmer/kernels/kv_fp4.cuh - the NVFP4 KV cache's rows (KvType::N4), as Meta publishes it for the global
// layers: groups of 16 channels, each an E4M3 scale (the group's largest |value| / 6, rounded to nearest E4M3) and E2M1
// codes rounded to nearest (ties to even) against the decoded scale, no tensor scale. A code's value times its scale is
// exact in fp16, so decoding to fp16 rounds nothing. The format's layout is kernels.hpp's kv_cell_bytes. Then the queries
// an attention multiplies such a cache by, and the product that does. Device inlines.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// The E4M3 scale byte of a group of 16 whose largest magnitude is `amax`: amax / 6 to nearest, at least the smallest
/// positive E4M3 (2^-9, so an all-zero group's scale is a valid divisor).
__device__ __forceinline__ uint32_t kv4_scale_code(float amax) {
    return (uint32_t) __nv_cvt_float_to_fp8(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float kv4_scale_value(uint32_t code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
}

/// The E2M1 code (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as 0..7, bit 3 the sign) nearest `v`, ties to the even code; |v| is
/// at most 6.
__device__ __forceinline__ uint32_t kv4_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

/// An E2M1 code's value: its sign, exponent and mantissa bits land on an fp16's bits 15 and 11..9, which is the value times
/// 2^-14.
__device__ __forceinline__ float kv4_value(uint32_t code) {
    return __half2float(__ushort_as_half((unsigned short) (((code & 8u) << 12) | ((code & 7u) << 9)))) * 16384.0f;
}

/// The value of kv4_code(v).
__device__ __forceinline__ float kv4_round(float v) {
    const float a = fminf(fabsf(v), 6.0f), up = a < 2.0f ? 2.0f : a < 4.0f ? 1.0f : 0.5f, down = a < 2.0f ? 0.5f : a < 4.0f ? 1.0f : 2.0f;
    return copysignf(rintf(a * up) * down, v);
}

/// The next NVFP4 term of a group of 16 channels, of which the caller holds N and reaches the others' holders through `Over`
/// (max and sum of a number each holds): of the E4M3 scales First, First + Step .. Last codes from a sixth of the group's largest
/// the one that leaves the least energy, whose code is returned, the held channels' codes against it in `c`, and in `x` what the
/// term leaves of them.
template <class Over, int First, int Last, int Step, int N>
__device__ __forceinline__ uint32_t kv4_term(float (&x)[N], uint32_t (&c)[N]) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) m = fmaxf(m, fabsf(x[i]));
    const int near = (int) kv4_scale_code(Over::max(m));
    uint32_t best = 0;
    float least = INFINITY;
#pragma unroll
    for (int d = First; d <= Last; d += Step) {
        const uint32_t code = (uint32_t) min(max(near + d, 1), 0x7e);
        const float s = kv4_scale_value(code), inv = 1.0f / s;
        float left = 0.f;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float e = x[i] - kv4_round(x[i] * inv) * s;
            left += e * e;
        }
        left = Over::sum(left);
        if (left < least) least = left, best = code;
    }
    const float s = kv4_scale_value(best), inv = 1.0f / s;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        c[i] = kv4_code(x[i] * inv);
        x[i] -= kv4_value(c[i]) * s;
    }
    return best;
}
struct OverQuad {   // four lanes in a row hold four each
    __device__ __forceinline__ static float max(float v) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    }
    __device__ __forceinline__ static float sum(float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v + __shfl_xor_sync(0xffffffffu, v, 2);
    }
};

/// Eight channels from four code bytes (channel 2i in byte i's low nibble) and their group's scale byte, as four fp16 pairs.
__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_code) {
    const unsigned short sh = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scale_code, __NV_E4M3).x;
    const unsigned sc2 = (unsigned) sh | ((unsigned) sh << 16);
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
    return out;
}

/// Queries over an NVFP4 cache: a head's 128 values times a power of two (their largest into [128, 256)) as a sum of T NVFP4
/// rows, each the rounding of what the rows before it leave: kTerms of them for attn_decode, kPromptTerms for attn_prompt. A
/// term multiplies the cache's codes as they are stored on the NVFP4 products (m16n8k64: 64 channels a step), so the rows are
/// kept as those products' A fragments, a key/value head's 16 query heads their rows. Lane 4 g + t of (row, key/value head)
/// reads kTermWords words:
///   [8 m + 4 s + x]   term m, step s: the codes of channels 64 s + 32 (x >> 1) + 8 t + 0..7 of query head g + 8 (x & 1)
///   [8 T + 2 m + s]   term m, step s: the four scale bytes of query head g + 8 (t & 1)
///   [10 T + e]        query head g + 8 e: one over its power of two, fp32
constexpr int kTerms = 3, kPromptTerms = 2;
template <int T> constexpr int kTermWords = (10 * T + 2 + 3) / 4 * 4;
/// Key/value head h's fragments of row r in attn_prep's q_out, whose rows keep the stride of fp32 ones.
__host__ __device__ __forceinline__ size_t term_offset(int r, int h, int n_head) {
    return ((size_t) r * n_head + (size_t) h * kMaxGroup) * kHeadDim;
}
static_assert(32 * kTermWords<kTerms> <= kMaxGroup * kHeadDim, "a group's fragments fit in its fp32 rows");

/// A lane's part of its row's queries: the codes and scales of a term's two steps, and what turns a score of query head
/// g + 8 e into log2 units.
template <int T>
struct Query {
    uint32_t code[T][2][4], scale[T][2];
    float unit[2];
};
template <int T>
__device__ __forceinline__ void load_query(Query<T>& q, const uint32_t* w) {
    constexpr float log2_e = 1.4426950408889634f;
    uint32_t v[kTermWords<T>];
#pragma unroll
    for (int i = 0; i < kTermWords<T>; i += 4) {
        const uint4 x = *reinterpret_cast<const uint4*>(w + i);
        v[i] = x.x, v[i + 1] = x.y, v[i + 2] = x.z, v[i + 3] = x.w;
    }
#pragma unroll
    for (int m = 0; m < T; ++m)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int x = 0; x < 4; ++x) q.code[m][s][x] = v[8 * m + 4 * s + x];
            q.scale[m][s] = v[8 * T + 2 * m + s];
        }
#pragma unroll
    for (int e = 0; e < 2; ++e) q.unit[e] = __uint_as_float(v[10 * T + e]) * log2_e;
}

/// c += a x b over 64 channels of 16 queries and 8 keys, both E2M1 codes with an E4M3 scale per 16 channels; the keys' scales
/// are lane Bt's of the quad.
template <int Bt = 0>
__device__ __forceinline__ void mma_nvfp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,%12};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(Bt));
}

}  // namespace basalt::models::museglimmer
