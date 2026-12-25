// src/models/museglimmer/kernels/stq_prompt_strip.cuh - what the NVFP4 prompt kernels share: a strip of a dense PAIR1 matrix's rows
// decoded to NVFP4 planes (basalt/kernels/nvfp4_planes.hpp), a warp's 32 rows x 32 columns at a time, and the rounding of
// activations to E2M1. Device code only, no kernel here.
#pragma once

#include "stq_pair_common.cuh"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "prefill/fp4_dense_tile.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace basalt::models::museglimmer::stq_detail {

namespace fp4d = basalt::prefill::fp4_dense;

// PAIR1 weights have |w| <= 4.0, so group amax / 6 <= 0.667. With fixed tensor scale 1/64,
// scaled group scale sits in [0, 42.67] right in the UE4M3 sweet spot with full 3-bit mantissa precision.
constexpr float kNv4WScale = 1.0f / 64.0f;

struct DequantNv4Args {
    const uint32_t* w0;
    uint8_t* w_codes;
    uint8_t* w_scales;
    int K, row0, strip_rows, n;
    uint32_t mult, mask0, mask1;
};

// Values rounded to E2M1 (one past 6 as 6), the first in the lowest nibble: eight and four FP32 ones.  Moved out as one vector of bytes,
// the conversions shift one another's into place.
__device__ __forceinline__ uint32_t e2m1x8(const float* v) {
    uint32_t w;
    asm("{ .reg .b8 a, b, c, d; cvt.rn.satfinite.e2m1x2.f32 a, %2, %1; cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;"
        " cvt.rn.satfinite.e2m1x2.f32 c, %6, %5; cvt.rn.satfinite.e2m1x2.f32 d, %8, %7; mov.b32 %0, {a, b, c, d}; }"
        : "=r"(w) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return w;
}
__device__ __forceinline__ uint16_t e2m1x4(float4 v) {
    unsigned short w;
    asm("{ .reg .b8 a, b; cvt.rn.satfinite.e2m1x2.f32 a, %2, %1; cvt.rn.satfinite.e2m1x2.f32 b, %4, %3; mov.b16 %0, {a, b}; }"
        : "=h"(w) : "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    return w;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float rcp_ftz(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// The step sixteen activations are rounded in, of largest magnitude m: a sixth of it with three fraction bits, as that FP32's
// exponent and those bits.  `inv`: its inverse.
__device__ __forceinline__ uint32_t code_step(float m, float& inv) {
    const uint32_t step = (__float_as_uint(m * (1.0f / 6.0f)) + 0x80000u) >> 20;
    inv = step >= 8u ? rcp_ftz(__uint_as_float(step << 20)) : 0.0f;
    return step;
}

__device__ __forceinline__ uint32_t bits_of(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ __half2 halves_of(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }

// Two FP16 values as E4M3 bytes; eight as e2m1x8.
__device__ __forceinline__ uint32_t cvt_e4m3x2(__half2 v) {
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c) : "r"(bits_of(v)));
    return c;
}
__device__ __forceinline__ uint32_t e2m1x8(__half2 p, __half2 q, __half2 r, __half2 s) {
    uint32_t w;
    asm("{ .reg .b8 a, b, c, d; cvt.rn.satfinite.e2m1x2.f16x2 a, %1; cvt.rn.satfinite.e2m1x2.f16x2 b, %2;"
        " cvt.rn.satfinite.e2m1x2.f16x2 c, %3; cvt.rn.satfinite.e2m1x2.f16x2 d, %4; mov.b32 %0, {a, b, c, d}; }"
        : "=r"(w) : "r"(bits_of(p)), "r"(bits_of(q)), "r"(bits_of(r)), "r"(bits_of(s)));
    return w;
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(fp4d::smem_addr(dst)), "l"(src), "r"(bytes), "r"(fp4d::smem_addr(bar))
                 : "memory");
}

/// The trellis words of the units a warp decodes next, in shared memory. `full`: arrivals of one, initialized by strip_ring_init.
template <int SLOTS>
struct alignas(16) StripRing {
    uint32_t words[SLOTS][4 * 64];
    uint64_t full[SLOTS];
};
template <int SLOTS>
__device__ __forceinline__ void strip_ring_init(StripRing<SLOTS>& r) {
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) fp4d::mbar_init(&r.full[s], 1);
}

// Where a lane finds the states of its sixteen columns: rows g and g + 8 (g = lane / 4) of the tile lane % 4 of four take the windows
// of the lanes 4 g .. 4 g + 3 of DynPairWin.  Bytes from the tiles' first word, and the windows' shifts; `before`: the words before
// the windows' own, for those that may be a tile's first; `up`: the factors that bring a state to its window's upper half.
template <int KIND>
struct StripWindows {
    static constexpr int kFirst = KIND == 1 ? 2 : 1;
    uint32_t at[4][KIND], before[kFirst][KIND], sh[4][KIND], up[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ StripWindows(int lane, int n) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const DynPairWin<KIND> w((lane & ~3) + k, n);
#pragma unroll
            for (int j = 0; j < KIND; ++j) {
                at[k][j] = 4u * (uint32_t) ((lane & 3) * n + w.idx[2 * j]);
                if (k < kFirst) before[k][j] = 4u * (uint32_t) ((lane & 3) * n + w.idx[2 * j + 1]);
                sh[k][j] = (uint32_t) w.sh[j];
            }
#pragma unroll
            for (int j = 0; j < (KIND == 1 ? 3 : 2); ++j) {
                up[j] = 1u << (16 - w.d[j]);
                asm("" : "+r"(up[j]));   // a factor, not a shift to the compiler
            }
        }
    }
};

/// 32 rows x 64 columns from their words: a lane decodes and rounds sixteen columns of two rows at a time, from its place in the first
/// rows' codes (`row8` bytes to the eighth row after) and scales on.  FP16 throughout: a scale stands no lower than kLeast, where the
/// inverse of a smaller one would leave the format.
template <int KIND>
__device__ __forceinline__ void strip_unit(const DequantNv4Args& a, const StripWindows<KIND>& win, const uint32_t* words, uint8_t* codes, size_t row8,
                                           uint8_t* scales) {
    constexpr float kPerScale = 262144.0f;   // a weight's 2^-12 in the scales' 1 / 64
    constexpr float kLeast = 4.5f;
#pragma unroll
    for (int bd = 0; bd < 2; ++bd) {
        const uint8_t* half = reinterpret_cast<const uint8_t*>(words + bd * (a.n >> 1));
        const auto window = [&](int k, int j) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(half + win.at[k][j]);
            const uint32_t b = k < StripWindows<KIND>::kFirst ? *reinterpret_cast<const uint32_t*>(half + win.before[k][j]) : w[-1];
            return __funnelshift_r(w[0], b, win.sh[k][j]);
        };
        uint32_t f[4][4];   // columns 2 k, + 1 of row g and of g + 8, columns 2 k + 8, + 9 of both
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            // products cut the states out: the logic instructions have the rest of the decoding
            const auto upper = [&](uint32_t v, int j) { return __dp2a_lo(v * win.up[j], 0x100u, 0u); };
            const auto lower = [](uint32_t v) { return __dp2a_lo(v, 1u, 0u); };
            const uint32_t v = window(k, 0);
            uint32_t s[4];
            if constexpr (KIND == 1) {
                s[0] = upper(v, 0), s[1] = upper(v, 2), s[2] = upper(v, 1), s[3] = lower(v);
            } else {
                const uint32_t u = window(k, 1);
                s[0] = upper(v, 0), s[1] = upper(u, 1), s[2] = lower(v), s[3] = lower(u);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) f[k][i] = pair_bits_rot3(s[i], a.mult, a.mask0, a.mask1);
        }
        uint32_t m[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            __half2 x[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) x[k] = __hmax2(__habs2(halves_of(f[k][r])), __habs2(halves_of(f[k][2 + r])));
            m[r] = bits_of(__hmax2(__hmax2(x[0], x[1]), __hmax2(x[2], x[3])));
        }
        const __half2 top = __hmax2(halves_of(__byte_perm(m[0], m[1], 0x5410)), halves_of(__byte_perm(m[0], m[1], 0x7632)));
        const uint32_t sb = cvt_e4m3x2(__hmax2(__hmul2(top, __float2half2_rn(kPerScale / 6.0f)), __float2half2_rn(kLeast)));
        const float2 sc = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) sb, __NV_E4M3)));
        const __half2 inv = __floats2half2_rn(__fmul_rn(rcp_ftz(sc.x), kPerScale), __fmul_rn(rcp_ftz(sc.y), kPerScale));
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const __half2 by = r ? __halves2half2(inv.y, inv.y) : __halves2half2(inv.x, inv.x);
            const auto word8 = [&](int j) {
                return e2m1x8(__hmul2(halves_of(f[0][j]), by), __hmul2(halves_of(f[1][j]), by), __hmul2(halves_of(f[2][j]), by), __hmul2(halves_of(f[3][j]), by));
            };
            *reinterpret_cast<uint2*>(codes) = make_uint2(word8(r), word8(2 + r));
            codes += row8;
            scales[(16 * bd + 8 * r) * 16] = (uint8_t) (r ? sb >> 8 : sb);
        }
    }
}

template <int KIND, int SLOTS>
__device__ __forceinline__ void strip_units(const DequantNv4Args& a, int64_t i, int64_t of, StripRing<SLOTS>& ring, int lane) {
    const int kbs = a.K >> 6;
    const int64_t units = (int64_t) (a.strip_rows >> 5) * kbs;
    const int from = (int) (units * i / of), end = (int) (units * (i + 1) / of);
    if (from >= end) return;
    const uint32_t bytes = 16u * (uint32_t) a.n;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(a.w0) + (size_t) (a.row0 >> 5) * (size_t) kbs * bytes;
    const auto fetch = [&](int u) {
        const int s = (u - from) % SLOTS;
        fp4d::mbar_expect_tx(&ring.full[s], bytes);
        bulk_load(ring.words[s], src + (size_t) u * bytes, bytes, &ring.full[s]);
    };
    if (lane == 0)
#pragma unroll 1
        for (int u = from; u < min(end, from + SLOTS); ++u) fetch(u);
    const StripWindows<KIND> win(lane, a.n);
    int pb = from / kbs, kb = from - pb * kbs;
    // the lane's first row and tile; nvfp4p::scale_index, by its terms; offsets in 32 bits: a strip is under 4 GiB
    const uint32_t row8 = 4u * (uint32_t) a.K, code0 = (uint32_t) (lane >> 2) * (uint32_t) (a.K >> 1) + 8u * (uint32_t) (lane & 3);
    const uint32_t scale0 = 16u * (uint32_t) (lane >> 2) + (uint32_t) (lane & 3);
#pragma unroll 1
    for (int u = from; u < end; ++u) {
        const int at = u - from, s = at % SLOTS;
        fp4d::mbar_wait(&ring.full[s], (uint32_t) (at / SLOTS) & 1u);
        strip_unit(a, win, ring.words[s], a.w_codes + (code0 + 4u * row8 * (uint32_t) pb + 32u * (uint32_t) kb), row8,
                   a.w_scales + (scale0 + 512u * (uint32_t) ((pb >> 2) * kbs + kb) + 4u * (uint32_t) (pb & 3)));
        fp4d::fence_reads_before_refill();
        __syncwarp();
        if (lane == 0 && u + SLOTS < end) fetch(u + SLOTS);
        if (++kb == kbs) kb = 0, ++pb;
    }
}
/// Part `i` of `of` of the strip by one warp, in units of 32 rows x 64 columns, columns first.
template <int SLOTS>
__device__ __forceinline__ void strip_part(const DequantNv4Args& a, int64_t i, int64_t of, StripRing<SLOTS>& ring, int lane) {
    if (a.n <= 42) strip_units<1>(a, i, of, ring, lane);
    else strip_units<2>(a, i, of, ring, lane);
}

}  // namespace basalt::models::museglimmer::stq_detail
