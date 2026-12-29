// src/models/museglimmer/kernels/stq_prompt_turn.cuh - an activation's turn and its rounding to E2M1, for the kernels that write the
// NVFP4 input of a prompt's product (stq_prompt_nvfp4.cu, stq_prompt_tile.cu, attn_prompt.cuh). Device code only, no kernel here.
#pragma once

#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

// Butterflies over the index of v.
__device__ __forceinline__ void had32(float (&v)[32]) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (!(i & s)) {
                const float a = v[i], b = v[i | s];
                v[i] = a + b;
                v[i | s] = a - b;
            }
}

// Butterflies between the lanes that differ in `bit`, by halves: a lane keeps the values whose index bit `cut` is its own bit
// and gets its partner's.  After it that index bit counts the former lane bit, the lane bit the former index bit, and in a
// lane with the bit set the differences (index bit 1) are of the other sign: the caller's next factor holds it.
__device__ __forceinline__ void had_lanes(float (&v)[32], int lane, int bit, int cut) {
    const bool hi = (lane & bit) != 0;
#pragma unroll
    for (int i = 0; i < 32; ++i)
        if (!(i & cut)) {
            const float x = v[i], y = v[i | cut];
            const float keep = hi ? y : x, got = __shfl_xor_sync(0xffffffffu, hi ? x : y, bit);
            v[i] = keep + got;
            v[i | cut] = keep - got;
        }
}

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

}  // namespace basalt::models::museglimmer::stq_detail
