// src/models/museglimmer/kernels/stq_prompt_nvfp4.cu - Blackwell sm_120 NVFP4 (W4A4 mxf4nvf4.m16n8k64) prompt path
// for Muse Glimmer dense STQ-Trellis (PAIR1) projections:
//   - Single-stream PDL on-the-fly PAIR1 -> NVFP4_PLANES strip dequantization (REG:35-36)
//   - Warp-level register-resident (optional RMSNorm) + fwht128warp + fp4_dense activation quantization (K <= 8192)
//   - BF16 intermediate GEMM outputs (fp4_dense::product_bf16) + warp-level fwht128warp SwiGLU / output post-processing
//   - Row-invariant across M, chunk splits, and multi-GPU splits without a persistent copy of the converted weights
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/silu.cuh"
#include "basalt/prefill/fp4_dense.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;
namespace nvfp4p = basalt::kernels::nvfp4p;
namespace fp4d = basalt::prefill::fp4_dense;

// PAIR1 weights have |w| <= 4.0, so group amax / 6 <= 0.667. With fixed tensor scale 1/64,
// scaled group scale sits in [0, 42.67] right in the UE4M3 sweet spot with full 3-bit mantissa precision.
constexpr float kNv4WScale = 1.0f / 64.0f;
constexpr float kNv4InvWScale = 64.0f;
constexpr int kFp4BT = 256;
constexpr int kFp4ScaleTileBytes = 4096;

void check_cuda_nv4(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

size_t align256_nv4(size_t n) { return (n + 255u) & ~(size_t) 255u; }

std::atomic<uint64_t> g_nv4_scale_mask{0};
float* g_nv4_w_scale[64] = {};

const float* device_w_scale() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (!(g_nv4_scale_mask.load(std::memory_order_acquire) & (1ULL << dev))) {
        float* p = nullptr;
        if (cudaMalloc(&p, sizeof(float)) != cudaSuccess)
            throw std::runtime_error("museglimmer stq_prompt_nvfp4: malloc w_scale failed");
        const float v = kNv4WScale;
        if (cudaMemcpy(p, &v, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("museglimmer stq_prompt_nvfp4: copy w_scale failed");
        g_nv4_w_scale[dev] = p;
        g_nv4_scale_mask.fetch_or(1ULL << dev, std::memory_order_release);
    }
    return g_nv4_w_scale[dev];
}

__device__ __forceinline__ uint8_t cvt_e2m1x2(float lo, float hi) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo), "f"(hi));
    return (uint8_t) c;
}

__device__ __forceinline__ void atomic_max_f32_nonneg(float* dst, float val) {
    atomicMax(reinterpret_cast<int*>(dst), __float_as_int(val));
}

__device__ __forceinline__ float4 load_act4(const void* x, bool x_bf16, size_t idx4) {
    if (x_bf16) {
        const uint2 raw = reinterpret_cast<const uint2*>(x)[idx4];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return reinterpret_cast<const float4*>(x)[idx4];
}

__device__ __forceinline__ float4 load_f16_4(const uint16_t* p, size_t idx4) {
    const uint2 raw = reinterpret_cast<const uint2*>(p)[idx4];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 load_bf16_4(const uint16_t* p, size_t idx4) {
    const uint2 raw = reinterpret_cast<const uint2*>(p)[idx4];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// 100%-coalesced 8-thread 128-point FWHT for BF16 layout: thread lane8 owns [64*h + 8*lane8 + r] (h=0..1, r=0..7),
// so lanes 0..7 access 128 contiguous bytes per uint4 load/store (zero cache-line stride waste!).
__device__ __forceinline__ void fwht128_t8_bf16(float v[16], int lane8) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int base = h * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[base + j], b = v[base + j + 4];
            v[base + j] = a + b; v[base + j + 4] = a - b;
        }
    }
    const unsigned m8 = 0xffu << (threadIdx.x & 24);
#pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
        const bool hi = (lane8 & step) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float o = __shfl_xor_sync(m8, v[i], step);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = v[j], b = v[j + 8];
        v[j] = (a + b) * 0.08838834764831844f;
        v[j + 8] = (a - b) * 0.08838834764831844f;
    }
}

// 100%-coalesced 8-thread 128-point FWHT for FP32 layout: thread lane8 owns [32*q + 4*lane8 + r] (q=0..3, r=0..3),
// so lanes 0..7 write 4x 128-byte coalesced float4 cache lines (matching V8 out_reg_kernel)!
__device__ __forceinline__ void fwht128_t8_f32(float v[16], int lane8) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    const unsigned m8 = 0xffu << (threadIdx.x & 24);
#pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
        const bool hi = (lane8 & step) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float o = __shfl_xor_sync(m8, v[i], step);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = v[j], b = v[j + 8];
        v[j] = (a + b) * 0.08838834764831844f;
        v[j + 8] = (a - b) * 0.08838834764831844f;
    }
}

__device__ __forceinline__ void load_bf16_coal8(const uint16_t* p, size_t blk_base8, int lane8, float out[16]) {
    const uint4 r0 = reinterpret_cast<const uint4*>(p)[blk_base8 + (size_t) lane8];
    const uint4 r1 = reinterpret_cast<const uint4*>(p)[blk_base8 + 8u + (size_t) lane8];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.w));
    const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
    const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
    const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.z));
    const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.w));
    out[0]=f0.x; out[1]=f0.y; out[2]=f1.x; out[3]=f1.y; out[4]=f2.x; out[5]=f2.y; out[6]=f3.x; out[7]=f3.y;
    out[8]=f4.x; out[9]=f4.y; out[10]=f5.x; out[11]=f5.y; out[12]=f6.x; out[13]=f6.y; out[14]=f7.x; out[15]=f7.y;
}

__device__ __forceinline__ void load_f16_coal8(const uint16_t* p, size_t blk_base8, int lane8, float out[16]) {
    const uint4 r0 = reinterpret_cast<const uint4*>(p)[blk_base8 + (size_t) lane8];
    const uint4 r1 = reinterpret_cast<const uint4*>(p)[blk_base8 + 8u + (size_t) lane8];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r0.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r0.w));
    const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
    const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
    const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&r1.z));
    const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&r1.w));
    out[0]=f0.x; out[1]=f0.y; out[2]=f1.x; out[3]=f1.y; out[4]=f2.x; out[5]=f2.y; out[6]=f3.x; out[7]=f3.y;
    out[8]=f4.x; out[9]=f4.y; out[10]=f5.x; out[11]=f5.y; out[12]=f6.x; out[13]=f6.y; out[14]=f7.x; out[15]=f7.y;
}

__device__ __forceinline__ void load_bf16_coal4(const uint16_t* p, size_t blk_base4, int lane8, float out[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 f = load_bf16_4(p, blk_base4 + (size_t) q * 8u + (size_t) lane8);
        out[4*q]=f.x; out[4*q+1]=f.y; out[4*q+2]=f.z; out[4*q+3]=f.w;
    }
}

__device__ __forceinline__ void load_f16_coal4(const uint16_t* p, size_t blk_base4, int lane8, float out[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 f = load_f16_4(p, blk_base4 + (size_t) q * 8u + (size_t) lane8);
        out[4*q]=f.x; out[4*q+1]=f.y; out[4*q+2]=f.z; out[4*q+3]=f.w;
    }
}

// ---- Stage 1a: Warp-level register-resident (optional RMSNorm) + fwht128warp + fp4_dense quantize (K <= 8192) -------

constexpr int kInWarps = 16;
constexpr int kInThreads = kInWarps * 32;  // 512 threads = 16 warps (2 CTAs/SM on Blackwell), 1 warp = 1 Hadamard-128 block
constexpr int kInHeld = 4;                 // 4 blocks/warp * 16 warps * 128 = 8192 max K

__device__ __forceinline__ float block_sum_nv4(float v, float* part) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();  // ensure prior consumers of part[] finished reading before warp 0 overwrites
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < kInWarps) ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = kInWarps / 2; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
        if (threadIdx.x == 0) part[0] = w;
    }
    __syncthreads();
    return part[0];
}

__device__ __forceinline__ float block_max_nv4(float v, float* part) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();  // ensure prior consumers of part[] finished reading before warp 0 overwrites
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < kInWarps) ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = kInWarps / 2; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (threadIdx.x == 0) part[0] = w;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(kInThreads, 2) stq_prompt_nvfp4_in_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    uint8_t* codes0, uint8_t* scales0, float* gs0, uint8_t* codes1, uint8_t* scales1, float* gs1, int K, int M) {
    __shared__ float part[kInWarps];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = K / kHad;
    const int ktiles = K / 256;
    const size_t tile_base = (size_t) (t / kFp4BT) * (size_t) ktiles;
    const size_t row_off = (size_t) (t % kFp4BT) * 16u;
    const int n_mat = suh1 ? 2 : 1;

    if (t >= M) {
        for (int m = 0; m < n_mat; ++m) {
            uint8_t* sc = m == 0 ? scales0 : scales1;
            for (int kt = tid; kt < ktiles; kt += kInThreads) {
                *reinterpret_cast<uint4*>(sc + (tile_base + (size_t) kt) * kFp4ScaleTileBytes + row_off) =
                    make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }

    float inv_rms = 1.0f;
    if (norm_w) {
        __shared__ float part32[32];
        const size_t row_base = (size_t) t * (size_t) K;
        float ss0 = 0.0f, ss1 = 0.0f;
        const int t0 = tid, t1 = tid + 512;
        const int n0 = (K - t0 + 1023) / 1024;
        const int n1 = (K - t1 + 1023) / 1024;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < n0) { const float v = load_act(x, x_bf16, row_base + (size_t) (t0 + j * 1024)); ss0 += v * v; }
            if (j < n1) { const float v = load_act(x, x_bf16, row_base + (size_t) (t1 + j * 1024)); ss1 += v * v; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
        }
        if (lane == 0) { part32[warp] = ss0; part32[warp + 16] = ss1; }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 32; ++i) tot += part32[i];
            part[0] = 1.0f / sqrtf(tot / (float) K + eps);
        }
        __syncthreads();
        inv_rms = part[0];
    }

    float4 xv[kInHeld];
    const size_t row_idx4 = (size_t) t * (size_t) (K >> 2);
#pragma unroll
    for (int j = 0; j < kInHeld; ++j) {
        const int blk = j * kInWarps + warp;
        if (blk < nb) {
            float4 v = load_act4(x, x_bf16, row_idx4 + (size_t) blk * 32u + (size_t) lane);
            if (norm_w) {
                const float4 nw = reinterpret_cast<const float4*>(norm_w)[(size_t) blk * 32u + (size_t) lane];
                v = make_float4(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y,
                                v.z * inv_rms * nw.z, v.w * inv_rms * nw.w);
            }
            xv[j] = v;
        } else {
            xv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    auto emit_mat = [&](const uint16_t* suh, uint8_t* codes, uint8_t* scales, float* gs, bool keep_xv) {
        float4 vh_buf[kInHeld];
        float4* vh = keep_xv ? vh_buf : xv;
        float local_max = 0.0f;
#pragma unroll
        for (int j = 0; j < kInHeld; ++j) {
            const int blk = j * kInWarps + warp;
            if (blk < nb) {
                const float4 sv = load_f16_4(suh, (size_t) blk * 32u + (size_t) lane);
                const float4 sc = make_float4(__fmul_rn(xv[j].x, sv.x), __fmul_rn(xv[j].y, sv.y),
                                              __fmul_rn(xv[j].z, sv.z), __fmul_rn(xv[j].w, sv.w));
                const float4 h = fwht128warp(sc, lane);
                vh[j] = h;
                const float mx = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                local_max = fmaxf(local_max, mx);
            }
        }
        const float row_amax = block_max_nv4(local_max, part);
        const float g = row_amax * (1.0f / (6.0f * 448.0f));
        const float raw_inv_g = g > 0.0f ? __fdividef(1.0f, g) : 0.0f;
        const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
        if (tid == 0) gs[t] = g;
#pragma unroll
        for (int j = 0; j < kInHeld; ++j) {
            const int blk = j * kInWarps + warp;
            if (blk < nb) {
                const float4 v = vh[j];
                float amax16 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
                amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
                const __nv_fp8_storage_t sb =
                    __nv_cvt_float_to_fp8(amax16 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                const float sd_g = sd * g;
                const float raw_inv = sd_g > 0.0f ? __fdividef(1.0f, sd_g) : 0.0f;
                const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                const uint8_t b0 = cvt_e2m1x2(v.x * inv, v.y * inv);
                const uint8_t b1 = cvt_e2m1x2(v.z * inv, v.w * inv);
                *reinterpret_cast<uint16_t*>(codes + (size_t) t * (size_t) (K >> 1) + (size_t) blk * 64u +
                                             (size_t) (lane * 2)) =
                    (uint16_t) b0 | ((uint16_t) b1 << 8);
                const uint32_t s_lane = (uint32_t) (uint8_t) sb;
                const uint32_t s01 = s_lane | (__shfl_down_sync(0xffffffffu, s_lane, 4) << 8);
                const uint32_t s0123 = s01 | (__shfl_down_sync(0xffffffffu, s01, 8) << 16);
                const uint32_t s4567 = __shfl_down_sync(0xffffffffu, s0123, 16);
                if (lane == 0) {
                    const int kt = blk >> 1;
                    const int g16 = (blk & 1) << 3;
                    *reinterpret_cast<uint64_t*>(scales + (tile_base + (size_t) kt) * kFp4ScaleTileBytes + row_off + (size_t) g16) =
                        (uint64_t) s0123 | ((uint64_t) s4567 << 32);
                }
            }
        }
    };
    if (suh1) {
        emit_mat(suh0, codes0, scales0, gs0, true);
        emit_mat(suh1, codes1, scales1, gs1, false);
    } else {
        emit_mat(suh0, codes0, scales0, gs0, false);
    }
}

// ---- Stage 1b: Warp-level Hadamard-128 -> BF16 + rowmax (standalone K > 8192) ---------------------------------------

__global__ void __launch_bounds__(128) stq_prompt_had_bf16_kernel(
    const void* x, bool x_bf16, const uint16_t* suh, uint16_t* h_bf16, float* rowmax, int K) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int blk = (int) blockIdx.x * 4 + warp;
    const int nb = K / kHad;
    if (blk >= nb) return;
    const int t = (int) blockIdx.y;
    const size_t col4 = (size_t) blk * 32u + (size_t) lane;
    const size_t idx4 = (size_t) t * (size_t) (K >> 2) + col4;
    const float4 v = load_act4(x, x_bf16, idx4);
    const float4 sv = load_f16_4(suh, col4);
    const float4 h = fwht128warp(make_float4(__fmul_rn(v.x, sv.x), __fmul_rn(v.y, sv.y),
                                             __fmul_rn(v.z, sv.z), __fmul_rn(v.w, sv.w)), lane);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(h.x, h.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(h.z, h.w);
    reinterpret_cast<uint2*>(h_bf16)[idx4] =
        make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
    const float2 r0 = __bfloat1622float2(b0);
    const float2 r1 = __bfloat1622float2(b1);
    const float mx = fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r1.x), fabsf(r1.y)));
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
    if (lane == 0) atomic_max_f32_nonneg(rowmax + t, amax);
}

// ---- Stage 2: On-the-fly PAIR1 -> NVFP4_PLANES weight strip dequantization ------------------------------------------

struct DequantNv4Args {
    const uint32_t* w0;
    uint8_t* w_codes;
    uint8_t* w_scales;
    int K, row0, strip_rows, n;
    uint32_t mult, mask0, mask1;
};

template<int N>
struct StaticNv4DqPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ int rate_n(const DequantNv4Args&) { return N; }
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantNv4Args&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int MAX_NW>
struct DynNv4DqPolicy {
    using LW = DynPairWin<MAX_NW>;
    static __device__ __forceinline__ int rate_n(const DequantNv4Args& a) { return a.n; }
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantNv4Args& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

__device__ __forceinline__ void store_row32(const DequantNv4Args& a, int row, int tile, int tig,
                                            uint32_t f0, uint32_t f1, uint32_t f2, uint32_t f3) {
    const float2 u = __half22float2(*reinterpret_cast<const __half2*>(&f0));
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&f1));
    const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&f2));
    const float2 w = __half22float2(*reinterpret_cast<const __half2*>(&f3));
    float m0 = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y)));
    float m1 = fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(w.x), fabsf(w.y)));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    constexpr float kRawInvWScale = kNv4InvWScale * 4096.0f;  // 64 * 2^12 = 262144 (absorbs pair_bits_rot3 2^-12)
    const uint16_t sb = __nv_cvt_float2_to_fp8x2(make_float2(m0 * (kRawInvWScale / 6.0f), m1 * (kRawInvWScale / 6.0f)),
                                                 __NV_SATFINITE, __NV_E4M3);
    const float2 sc = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(sb, __NV_E4M3)));
    const float lo = sc.x > 0.0f ? __fdividef(kRawInvWScale, sc.x) : 0.0f;
    const float hi = sc.y > 0.0f ? __fdividef(kRawInvWScale, sc.y) : 0.0f;
    const uint32_t bytes = (uint32_t) cvt_e2m1x2(u.x * lo, u.y * lo) |
                           ((uint32_t) cvt_e2m1x2(v.x * lo, v.y * lo) << 8) |
                           ((uint32_t) cvt_e2m1x2(p.x * hi, p.y * hi) << 16) |
                           ((uint32_t) cvt_e2m1x2(w.x * hi, w.y * hi) << 24);
    const uint32_t pairs = __byte_perm(bytes, __shfl_xor_sync(0xffffffffu, bytes, 1), (tig & 1) ? 0x3715 : 0x6240);
    const uint32_t word = __byte_perm(pairs, __shfl_xor_sync(0xffffffffu, pairs, 2), (tig & 2) ? 0x3276 : 0x5410);
    reinterpret_cast<uint32_t*>(a.w_codes)[(size_t) row * (a.K >> 3) + tile * 4 + tig] = word;
    if (tig == 0)
        *reinterpret_cast<uint16_t*>(a.w_scales + nvfp4p::scale_index(row, 2 * tile, a.K)) = sb;
}

template<class Policy>
__global__ void __launch_bounds__(128, 6) stq_dequant_pair1_nvfp4_kernel(DequantNv4Args a) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_local = (int) blockIdx.x;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = a.w0 + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    // Load constant STQ weights and decode both 16-row halves before waiting on the previous strip's GEMM.
    // All 32 lanes execute every __shfl_sync uniformly to avoid warp divergence.
    const uint2 p0 = lane < W ? __ldg(reinterpret_cast<const uint2*>(t0_base) + lane) : make_uint2(0u, 0u);
    const uint2 p1 = lane < W ? __ldg(reinterpret_cast<const uint2*>(t1_base) + lane) : make_uint2(0u, 0u);
    const int l0 = lane >> 1;
    const int i1 = W + lane;
    const int l1 = min(i1 >> 1, 31);
    const uint32_t u0x = __shfl_sync(0xffffffffu, p0.x, l0);
    const uint32_t u0y = __shfl_sync(0xffffffffu, p0.y, l0);
    const uint32_t u0 = (lane & 1) ? u0y : u0x;
    const uint32_t u1x = __shfl_sync(0xffffffffu, p0.x, l1);
    const uint32_t u1y = __shfl_sync(0xffffffffu, p0.y, l1);
    const uint32_t u1 = lane < W ? ((i1 & 1) ? u1y : u1x) : 0u;
    const uint32_t v0x = __shfl_sync(0xffffffffu, p1.x, l0);
    const uint32_t v0y = __shfl_sync(0xffffffffu, p1.y, l0);
    const uint32_t v0 = (lane & 1) ? v0y : v0x;
    const uint32_t v1x = __shfl_sync(0xffffffffu, p1.x, l1);
    const uint32_t v1y = __shfl_sync(0xffffffffu, p1.y, l1);
    const uint32_t v1 = lane < W ? ((i1 & 1) ? v1y : v1x) : 0u;

    uint32_t af0[2][4], af1[2][4];
#pragma unroll
    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t u = bd == 0 ? u0 : u1;
        const uint32_t v = bd == 0 ? v0 : v1;
        uint32_t w0[LW::NW], w1[LW::NW];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) {
            w0[j] = __shfl_sync(0xffffffffu, u, lw.idx[j]);
            w1[j] = __shfl_sync(0xffffffffu, v, lw.idx[j]);
        }
        Policy::frag(lw, w0, a, af0[bd]);
        Policy::frag(lw, w1, a, af1[bd]);
    }
    bk::pdl_wait();
#pragma unroll
    for (int bd = 0; bd < 2; ++bd) {
        const int row = 32 * pb_local + 16 * bd + gid;
        store_row32(a, row, bk, tig, af0[bd][0], af0[bd][2], af1[bd][0], af1[bd][2]);
        store_row32(a, row + 8, bk, tig, af0[bd][1], af0[bd][3], af1[bd][1], af1[bd][3]);
    }
    bk::pdl_launch_dependents();
}

// ---- Stage 3: Warp-level output Hadamard-128 * svh and BF16 stripped SwiGLU + down Hadamard-128 ---------------------

__global__ void __launch_bounds__(128) stq_prompt_nvfp4_out_bf16_kernel(
    const uint16_t* u_bf16, float* y, const uint16_t* svh, int row0, int strip_rows, int64_t ld_y, int M) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 3, lane8 = tid & 7;
    const int nb = strip_rows >> 7;
    const int ctas_per_row = (nb + 15) >> 4;
    const int t = (int) blockIdx.x / ctas_per_row;
    if (t >= M) return;
    const int blk = ((int) blockIdx.x - t * ctas_per_row) * 16 + grp;
    if (blk >= nb) return;
    const size_t u_blk4 = (size_t) t * (size_t) (strip_rows >> 2) + (size_t) blk * 32u;
    const size_t sv_blk4 = (size_t) (row0 >> 2) + (size_t) blk * 32u;
    float v[16], sv[16];
    load_bf16_coal4(u_bf16, u_blk4, lane8, v);
    fwht128_t8_f32(v, lane8);
    load_f16_coal4(svh, sv_blk4, lane8, sv);
    float* dst_blk = y + (size_t) t * (size_t) ld_y + (size_t) blk * kHad;
    if ((ld_y & 3) == 0) {
        float4* d4 = reinterpret_cast<float4*>(dst_blk);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            d4[q * 8 + lane8] = make_float4(v[4*q]*sv[4*q], v[4*q+1]*sv[4*q+1], v[4*q+2]*sv[4*q+2], v[4*q+3]*sv[4*q+3]);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float* d = dst_blk + q * 32 + lane8 * 4;
            d[0]=v[4*q]*sv[4*q]; d[1]=v[4*q+1]*sv[4*q+1]; d[2]=v[4*q+2]*sv[4*q+2]; d[3]=v[4*q+3]*sv[4*q+3];
        }
    }
}

__global__ void __launch_bounds__(128) stq_prompt_nvfp4_out_inplace_kernel(
    float* y, const uint16_t* svh, int row0, int strip_rows, int64_t ld_y) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int blk = (int) blockIdx.x * 4 + warp;
    if (blk >= (strip_rows >> 7)) return;
    const int t = (int) blockIdx.y;
    float* dst = y + (size_t) t * (size_t) ld_y + (size_t) blk * kHad + (size_t) (lane * 4);
    float4 v;
    if ((ld_y & 3) == 0) {
        v = *reinterpret_cast<const float4*>(dst);
    } else {
        v = make_float4(dst[0], dst[1], dst[2], dst[3]);
    }
    const float4 h = fwht128warp(v, lane);
    const float4 sv = load_f16_4(svh, (size_t) (row0 >> 2) + (size_t) blk * 32u + (size_t) lane);
    const float4 out = make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w);
    if ((ld_y & 3) == 0) {
        *reinterpret_cast<float4*>(dst) = out;
    } else {
        dst[0] = out.x; dst[1] = out.y; dst[2] = out.z; dst[3] = out.w;
    }
}

__global__ void __launch_bounds__(128) stq_prompt_nvfp4_swiglu_bf16_kernel(
    const uint16_t* ug, const uint16_t* uu, const uint16_t* svh_g, const uint16_t* svh_u,
    int row0, int strip_rows, int total_rows, const uint16_t* down_suh, uint16_t* down_bf16, float* down_rowmax, int M) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 3, lane8 = tid & 7, lane = tid & 31;
    const int nb = strip_rows >> 7;
    const int ctas_per_row = (nb + 15) >> 4;
    const int t = (int) blockIdx.x / ctas_per_row;
    if (t >= M) return;
    const int blk = ((int) blockIdx.x - t * ctas_per_row) * 16 + grp;

    float mx = 0.0f;
    if (blk < nb) {
        const size_t s_blk8 = (size_t) t * (size_t) (strip_rows >> 3) + (size_t) blk * 16u;
        const size_t r_blk8 = (size_t) (row0 >> 3) + (size_t) blk * 16u;
        const size_t d_blk8 = (size_t) t * (size_t) (total_rows >> 3) + r_blk8;

        float g[16], u[16];
        load_bf16_coal8(ug, s_blk8, lane8, g);
        fwht128_t8_bf16(g, lane8);
        load_f16_coal8(svh_g, r_blk8, lane8, u);
#pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = bk::silu_quotient(g[i] * u[i]);
        load_bf16_coal8(uu, s_blk8, lane8, u);
        fwht128_t8_bf16(u, lane8);
        {
            const uint4 s0 = reinterpret_cast<const uint4*>(svh_u)[r_blk8 + (size_t) lane8];
            const uint4 s1 = reinterpret_cast<const uint4*>(svh_u)[r_blk8 + 8u + (size_t) lane8];
            const uint4 d0 = reinterpret_cast<const uint4*>(down_suh)[r_blk8 + (size_t) lane8];
            const uint4 d1 = reinterpret_cast<const uint4*>(down_suh)[r_blk8 + 8u + (size_t) lane8];
            const uint32_t sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
            const uint32_t dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sv[i]));
                const float2 df = __half22float2(*reinterpret_cast<const __half2*>(&dv[i]));
                g[2 * i]     = __fmul_rn(g[2 * i]     * (u[2 * i]     * sf.x), df.x);
                g[2 * i + 1] = __fmul_rn(g[2 * i + 1] * (u[2 * i + 1] * sf.y), df.y);
            }
        }
        fwht128_t8_bf16(g, lane8);

        uint32_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat162 b = __floats2bfloat162_rn(g[2 * i], g[2 * i + 1]);
            pk[i] = *reinterpret_cast<const uint32_t*>(&b);
            const float2 f = __bfloat1622float2(b);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        uint4* dst = reinterpret_cast<uint4*>(down_bf16) + d_blk8;
        dst[lane8]      = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        dst[8 + lane8]  = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    }
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
    if (lane == 0) atomic_max_f32_nonneg(down_rowmax + t, amax);
}

void launch_dequant_nv4(const StqDenseMat& m, uint8_t* w_buf, int row0, int strip_rows, cudaStream_t st) {
    const PairRow pr = pair_row(m.rate_n);
    DequantNv4Args a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m.trellis);
    a.w_codes = w_buf;
    a.w_scales = w_buf + nvfp4p::scale_offset(strip_rows, m.K);
    a.K = (int) m.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m.rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    const dim3 grd((unsigned) (strip_rows / 32), (unsigned) (a.K / kHad));
    const dim3 blk(128);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<40>>, grd, blk, 0, st, a); break;
        case 42: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<42>>, grd, blk, 0, st, a); break;
        case 44: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<44>>, grd, blk, 0, st, a); break;
        case 46: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<46>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<48>>, grd, blk, 0, st, a); break;
        case 50: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<50>>, grd, blk, 0, st, a); break;
        case 52: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<52>>, grd, blk, 0, st, a); break;
        case 54: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<54>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<56>>, grd, blk, 0, st, a); break;
        case 58: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<58>>, grd, blk, 0, st, a); break;
        case 60: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<60>>, grd, blk, 0, st, a); break;
        case 62: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<62>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<StaticNv4DqPolicy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<DynNv4DqPolicy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_dequant_pair1_nvfp4_kernel<DynNv4DqPolicy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda_nv4("stq_dequant_pair1_nvfp4");
}

int max_nv4_strip_rows(size_t free_bytes, int K, int cap_rows) {
    int rows = std::min(cap_rows, (int) (free_bytes / (size_t) (K / 2 + K / 16))) & ~127;
    while (rows >= 128 && nvfp4p::bytes(rows, K) > free_bytes) rows -= 128;
    return rows;
}

struct Strips {
    cudaStream_t main;
    uint8_t* pool;
    int rows;

    Strips(cudaStream_t st, uint8_t* buf, size_t bytes, int K, int cap)
        : main(st), pool(buf), rows(max_nv4_strip_rows(bytes, K, cap)) {}

    void product_f32(const StqDenseMat& m, int r0, int strip, const float* scale,
                     const void* act, const float* gs, int M, float* out, int64_t ld) {
        launch_dequant_nv4(m, pool, r0, strip, main);
        fp4d::product(pool, scale, strip, m.K, act, gs, M, out, ld, false, main);
    }

    void product_bf16(const StqDenseMat& m, int r0, int strip, const float* scale,
                      const void* act, const float* gs, int M, uint16_t* out, int64_t ld) {
        launch_dequant_nv4(m, pool, r0, strip, main);
        fp4d::product_bf16(pool, scale, strip, m.K, act, gs, M, out, ld, main);
    }
};

void run_single_nv4_strips(const StqPromptScratch& sc, const StqDenseMat& m, const void* a_nv4, const float* gs,
                           uint8_t* w_pool, size_t w_pool_bytes, float* y, int64_t ld_y, int M, cudaStream_t st) {
    const int total_rows = (int) m.rows;
    const size_t full_w = align256_nv4(nvfp4p::bytes(total_rows, (int) m.K));
    const size_t full_u = align256_nv4((size_t) M * (size_t) total_rows * sizeof(uint16_t));
    if (full_w + full_u <= w_pool_bytes) {
        const float* w_scale = device_w_scale();
        uint16_t* u_bf16 = reinterpret_cast<uint16_t*>(w_pool + full_w);
        launch_dequant_nv4(m, w_pool, 0, total_rows, st);
        fp4d::product_bf16(w_pool, w_scale, total_rows, m.K, a_nv4, gs, M, u_bf16, total_rows, st);
        const unsigned cpr = (unsigned) (((total_rows >> 7) + 15) >> 4);
        bk::launch_pdl(stq_prompt_nvfp4_out_bf16_kernel, dim3(cpr * (unsigned) M), dim3(128), 0, st,
                       u_bf16, y, m.svh, 0, total_rows, ld_y, M);
        check_cuda_nv4("stq_prompt_nvfp4_out_bf16");
        return;
    }
    const int bf16_cap = sc.u_gu ? (4 * StqPromptScratch::kStripRows) : total_rows;
    const int cap = sc.u_gu ? std::min(total_rows, bf16_cap) : total_rows;
    Strips pipeline(st, w_pool, w_pool_bytes, (int) m.K, cap);
    const int strip_max = pipeline.rows;
    if (strip_max < 128) throw std::runtime_error("stq_prompt_nvfp4: weight strip pool too small");
    const float* w_scale = device_w_scale();
    const int total = (int) m.rows;
    uint16_t* u_bf16 = reinterpret_cast<uint16_t*>(sc.u_gu);
    for (int r0 = 0; r0 < total; r0 += strip_max) {
        const int strip = std::min(strip_max, total - r0);
        if (u_bf16 && (size_t) M * (size_t) strip <= (size_t) sc.max_rows * (size_t) (4 * StqPromptScratch::kStripRows)) {
            const unsigned cpr = (unsigned) (((strip >> 7) + 15) >> 4);
            pipeline.product_bf16(m, r0, strip, w_scale, a_nv4, gs, M, u_bf16, strip);
            bk::launch_pdl(stq_prompt_nvfp4_out_bf16_kernel, dim3(cpr * (unsigned) M), dim3(128), 0, st,
                           u_bf16, y + r0, m.svh, r0, strip, ld_y, M);
            check_cuda_nv4("stq_prompt_nvfp4_out_bf16");
        } else {
            const dim3 grd((unsigned) ((strip / kHad + 3) / 4), (unsigned) M);
            pipeline.product_f32(m, r0, strip, w_scale, a_nv4, gs, M, y + r0, ld_y);
            bk::launch_pdl(stq_prompt_nvfp4_out_inplace_kernel, grd, dim3(128), 0, st,
                           y + r0, m.svh, r0, strip, ld_y);
            check_cuda_nv4("stq_prompt_nvfp4_out_inplace");
        }
    }
}

struct ResidualArgs {
    const uint16_t* raw_bf16;
    const uint16_t* svh;
    float* x;
    const float* post_w;
    float post_eps;
    const float* next_w;
    float next_eps;
    const uint16_t* suh0;
    const uint16_t* suh1;
    uint8_t* codes0;
    uint8_t* scales0;
    float* gs0;
    uint8_t* codes1;
    uint8_t* scales1;
    float* gs1;
    float* next_xn;
    int E, M;
};

__global__ void __launch_bounds__(kInThreads, 2) stq_prompt_nvfp4_residual_kernel(ResidualArgs a) {
    __shared__ float part[kInWarps];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = a.E / kHad;
    const int ktiles = a.E / 256;
    const size_t tile_base = (size_t) (t / kFp4BT) * (size_t) ktiles;
    const size_t row_off = (size_t) (t % kFp4BT) * 16u;
    const int n_mat = a.suh0 ? (a.suh1 ? 2 : 1) : 0;

    if (t >= a.M) {
        for (int m = 0; m < n_mat; ++m) {
            uint8_t* sc = m == 0 ? a.scales0 : a.scales1;
            for (int kt = tid; kt < ktiles; kt += kInThreads) {
                *reinterpret_cast<uint4*>(sc + (tile_base + (size_t) kt) * kFp4ScaleTileBytes + row_off) =
                    make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }

    const size_t row_idx4 = (size_t) t * (size_t) (a.E >> 2);
    float4 xv[kInHeld];
    float ss_post = 0.0f;
#pragma unroll
    for (int j = 0; j < kInHeld; ++j) {
        const int blk = j * kInWarps + warp;
        if (blk < nb) {
            const size_t col4 = (size_t) blk * 32u + (size_t) lane;
            const float4 h = fwht128warp(load_bf16_4(a.raw_bf16, row_idx4 + col4), lane);
            const float4 sv = load_f16_4(a.svh, col4);
            const float4 o = make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w);
            xv[j] = o;
            ss_post += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
        } else {
            xv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const float inv_post = 1.0f / sqrtf(block_sum_nv4(ss_post, part) / (float) a.E + a.post_eps);

    float ss_next = 0.0f;
#pragma unroll
    for (int j = 0; j < kInHeld; ++j) {
        const int blk = j * kInWarps + warp;
        if (blk < nb) {
            const size_t col4 = (size_t) blk * 32u + (size_t) lane;
            const float4 pw = reinterpret_cast<const float4*>(a.post_w)[col4];
            const float4 xr = reinterpret_cast<const float4*>(a.x)[row_idx4 + col4];
            const float4 xnew = make_float4(xr.x + xv[j].x * inv_post * pw.x,
                                            xr.y + xv[j].y * inv_post * pw.y,
                                            xr.z + xv[j].z * inv_post * pw.z,
                                            xr.w + xv[j].w * inv_post * pw.w);
            reinterpret_cast<float4*>(a.x)[row_idx4 + col4] = xnew;
            xv[j] = xnew;
            ss_next += xnew.x * xnew.x + xnew.y * xnew.y + xnew.z * xnew.z + xnew.w * xnew.w;
        }
    }

    if (!a.next_w) return;
    const float inv_next = 1.0f / sqrtf(block_sum_nv4(ss_next, part) / (float) a.E + a.next_eps);
#pragma unroll
    for (int j = 0; j < kInHeld; ++j) {
        const int blk = j * kInWarps + warp;
        if (blk < nb) {
            const size_t col4 = (size_t) blk * 32u + (size_t) lane;
            const float4 nw = reinterpret_cast<const float4*>(a.next_w)[col4];
            xv[j] = make_float4(xv[j].x * inv_next * nw.x, xv[j].y * inv_next * nw.y,
                                xv[j].z * inv_next * nw.z, xv[j].w * inv_next * nw.w);
            if (a.next_xn && !a.suh0) {
                reinterpret_cast<float4*>(a.next_xn)[row_idx4 + col4] = xv[j];
            }
        }
    }
    if (!a.suh0) return;

    auto emit_mat = [&](const uint16_t* suh, uint8_t* codes, uint8_t* scales, float* gs, bool keep_xv) {
        float4 vh_buf[kInHeld];
        float4* vh = keep_xv ? vh_buf : xv;
        float local_max = 0.0f;
#pragma unroll
        for (int j = 0; j < kInHeld; ++j) {
            const int blk = j * kInWarps + warp;
            if (blk < nb) {
                const float4 sv = load_f16_4(suh, (size_t) blk * 32u + (size_t) lane);
                const float4 sc = make_float4(__fmul_rn(xv[j].x, sv.x), __fmul_rn(xv[j].y, sv.y),
                                              __fmul_rn(xv[j].z, sv.z), __fmul_rn(xv[j].w, sv.w));
                const float4 h = fwht128warp(sc, lane);
                vh[j] = h;
                const float mx = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
                local_max = fmaxf(local_max, mx);
            }
        }
        const float row_amax = block_max_nv4(local_max, part);
        const float g = row_amax * (1.0f / (6.0f * 448.0f));
        const float raw_inv_g = g > 0.0f ? __fdividef(1.0f, g) : 0.0f;
        const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
        if (tid == 0) gs[t] = g;
#pragma unroll
        for (int j = 0; j < kInHeld; ++j) {
            const int blk = j * kInWarps + warp;
            if (blk < nb) {
                const float4 v = vh[j];
                float amax16 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
                amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
                const __nv_fp8_storage_t sb =
                    __nv_cvt_float_to_fp8(amax16 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                const float sd_g = sd * g;
                const float raw_inv = sd_g > 0.0f ? __fdividef(1.0f, sd_g) : 0.0f;
                const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                const uint8_t b0 = cvt_e2m1x2(v.x * inv, v.y * inv);
                const uint8_t b1 = cvt_e2m1x2(v.z * inv, v.w * inv);
                *reinterpret_cast<uint16_t*>(codes + (size_t) t * (size_t) (a.E >> 1) + (size_t) blk * 64u +
                                             (size_t) (lane * 2)) =
                    (uint16_t) b0 | ((uint16_t) b1 << 8);
                const uint32_t s_lane = (uint32_t) (uint8_t) sb;
                const uint32_t s01 = s_lane | (__shfl_down_sync(0xffffffffu, s_lane, 4) << 8);
                const uint32_t s0123 = s01 | (__shfl_down_sync(0xffffffffu, s01, 8) << 16);
                const uint32_t s4567 = __shfl_down_sync(0xffffffffu, s0123, 16);
                if (lane == 0) {
                    const int kt = blk >> 1;
                    const int g16 = (blk & 1) << 3;
                    *reinterpret_cast<uint64_t*>(scales + (tile_base + (size_t) kt) * kFp4ScaleTileBytes + row_off + (size_t) g16) =
                        (uint64_t) s0123 | ((uint64_t) s4567 << 32);
                }
            }
        }
    };
    if (a.suh1) {
        emit_mat(a.suh0, a.codes0, a.scales0, a.gs0, true);
        emit_mat(a.suh1, a.codes1, a.scales1, a.gs1, false);
    } else {
        emit_mat(a.suh0, a.codes0, a.scales0, a.gs0, false);
    }
}

void run_raw_nv4_strips(const StqDenseMat& m, const void* a_nv4, const float* gs,
                        uint8_t* w_pool, size_t w_pool_bytes, uint16_t* u_bf16, int M, cudaStream_t st) {
    Strips pipeline(st, w_pool, w_pool_bytes, (int) m.K, (int) m.rows);
    const int strip_max = pipeline.rows;
    if (strip_max < 128) throw std::runtime_error("stq_prompt_nvfp4: raw weight strip pool too small");
    const float* w_scale = device_w_scale();
    const int total = (int) m.rows;
    for (int r0 = 0; r0 < total; r0 += strip_max) {
        const int strip = std::min(strip_max, total - r0);
        pipeline.product_bf16(m, r0, strip, w_scale, a_nv4, gs, M, u_bf16 + r0, total);
    }
}

void launch_residual_nv4(const uint16_t* raw_bf16, const uint16_t* svh, const StqPromptResidual& res,
                         uint8_t* pool, float* inv_in, int E, int M, cudaStream_t st) {
    const int pad_m = res.next_suh0 ? ((M + kFp4BT - 1) / kFp4BT * kFp4BT) : M;
    const size_t a_in_one = align256_nv4(fp4d::act_bytes(M, E));
    const int gs_stride = (M + 15) & ~15;
    ResidualArgs a{};
    a.raw_bf16 = raw_bf16;
    a.svh = svh;
    a.x = res.x;
    a.post_w = res.post_w;
    a.post_eps = res.post_eps;
    a.next_w = res.next_w;
    a.next_eps = res.next_eps;
    a.suh0 = res.next_suh0;
    a.suh1 = res.next_suh1;
    if (res.next_suh0) {
        a.codes0 = pool;
        a.scales0 = pool + (size_t) M * (size_t) (E >> 1);
        a.gs0 = inv_in;
    }
    if (res.next_suh1) {
        uint8_t* a1 = pool + a_in_one;
        a.codes1 = a1;
        a.scales1 = a1 + (size_t) M * (size_t) (E >> 1);
        a.gs1 = inv_in + gs_stride;
    }
    a.next_xn = res.next_xn;
    a.E = E;
    a.M = M;
    bk::launch_pdl(stq_prompt_nvfp4_residual_kernel, dim3((unsigned) pad_m), dim3(kInThreads), 0, st, a);
    check_cuda_nv4("stq_prompt_nvfp4_residual");
}

void launch_in_nv4(const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0,
                   const uint16_t* suh1, uint8_t* a0, float* gs0, uint8_t* a1, float* gs1, int K, int M,
                   cudaStream_t st) {
    const int pad_m = (M + kFp4BT - 1) / kFp4BT * kFp4BT;
    uint8_t* sc0 = a0 + (size_t) M * (size_t) (K >> 1);
    uint8_t* sc1 = a1 ? (a1 + (size_t) M * (size_t) (K >> 1)) : nullptr;
    bk::launch_pdl(stq_prompt_nvfp4_in_kernel, dim3((unsigned) pad_m), dim3(kInThreads), 0, st, x, x_bf16, norm_w, eps,
                   suh0, suh1, a0, sc0, gs0, a1, sc1, gs1, K, M);
    check_cuda_nv4("stq_prompt_nvfp4_in");
}

}  // namespace

void stq_prompt_nvfp4_prepare_device() {
    (void) device_w_scale();
}

void stq_prompt_nvfp4_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    if ((m.K % 256) != 0 || (m.rows % 128) != 0) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const size_t a_bytes = align256_nv4(fp4d::act_bytes(M, m.K));
    float* gs = sc.inv_in;
    if (m.K <= kInHeld * kInWarps * kHad) {
        if (a_bytes >= pool_bytes) throw std::runtime_error("stq_prompt_nvfp4_gemm: scratch pool too small");
        launch_in_nv4(x, x_bf16, nullptr, 0.0f, m.suh, nullptr, pool, gs, nullptr, nullptr, (int) m.K, M, st);
        run_single_nv4_strips(sc, m, pool, gs, pool + a_bytes, pool_bytes - a_bytes, y, ld_y, M, st);
    } else {
        const size_t bf16_bytes = align256_nv4((size_t) M * (size_t) m.K * sizeof(uint16_t));
        if (a_bytes + bf16_bytes > pool_bytes) {
            stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
            return;
        }
        uint8_t* a_nv4 = pool;
        uint16_t* h_bf16 = reinterpret_cast<uint16_t*>(pool + a_bytes);
        float* rowmax = sc.inv_down;
        cudaMemsetAsync(rowmax, 0, (size_t) M * sizeof(float), st);
        bk::launch_pdl(stq_prompt_had_bf16_kernel, dim3((unsigned) ((m.K / kHad + 3) / 4), (unsigned) M),
                       dim3(128), 0, st, x, x_bf16, m.suh, h_bf16, rowmax, (int) m.K);
        check_cuda_nv4("stq_prompt_had_bf16");
        fp4d::quantize_amax(h_bf16, rowmax, M, m.K, m.K, a_nv4, gs, st);
        run_single_nv4_strips(sc, m, a_nv4, gs, pool + a_bytes, pool_bytes - a_bytes, y, ld_y, M, st);
    }
}

void stq_prompt_nvfp4_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st) {
    if ((gate.K % 256) != 0 || (down.K % 256) != 0 || gate.K > kInHeld * kInWarps * kHad) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_in_one = align256_nv4(fp4d::act_bytes(M, gate.K));
    const size_t a_dn_bytes = align256_nv4(fp4d::act_bytes(M, down.K));
    const size_t front_bytes = std::max(2u * a_in_one, a_dn_bytes);
    const size_t h_dn_bytes = align256_nv4((size_t) M * (size_t) down.K * sizeof(uint16_t));
    if (front_bytes + h_dn_bytes + 512u >= pool_bytes) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    uint8_t* a_in0 = pool;
    uint8_t* a_in1 = pool + a_in_one;
    uint16_t* h_dn_bf16 = reinterpret_cast<uint16_t*>(pool + front_bytes);
    uint8_t* w_gu_pool = pool + front_bytes + h_dn_bytes;
    const size_t w_gu_bytes = pool_bytes - (front_bytes + h_dn_bytes);
    const int gs_stride = (M + 15) & ~15;
    float* gs0 = sc.inv_in;
    float* gs1 = sc.inv_in + gs_stride;
    float* rowmax_dn = sc.inv_down;
    float* gs_dn = sc.inv_down + gs_stride;

    const int bf16_strip_cap = 2 * StqPromptScratch::kStripRows;
    Strips gu_pipe(st, w_gu_pool, w_gu_bytes, (int) gate.K, bf16_strip_cap);
    const int strip_max = gu_pipe.rows;
    if (strip_max < 128) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }

    launch_in_nv4(x, x_bf16, norm_w, eps, gate.suh, up.suh, a_in0, gs0, a_in1, gs1, (int) gate.K, M, st);
    cudaMemsetAsync(rowmax_dn, 0, (size_t) M * sizeof(float), st);
    const float* w_scale = device_w_scale();
    const int F = (int) gate.rows;
    uint16_t* u_gu_bf16 = reinterpret_cast<uint16_t*>(sc.u_gu);
    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        uint16_t* ug = u_gu_bf16;
        uint16_t* uu = u_gu_bf16 + (size_t) M * (size_t) strip;
        gu_pipe.product_bf16(gate, f0, strip, w_scale, a_in0, gs0, M, ug, strip);
        gu_pipe.product_bf16(up, f0, strip, w_scale, a_in1, gs1, M, uu, strip);
        const unsigned cpr = (unsigned) (((strip >> 7) + 15) >> 4);
        bk::launch_pdl(stq_prompt_nvfp4_swiglu_bf16_kernel,
                       dim3(cpr * (unsigned) M), dim3(128), 0, st,
                       ug, uu, gate.svh, up.svh, f0, strip, F, down.suh, h_dn_bf16, rowmax_dn, M);
        check_cuda_nv4("stq_prompt_nvfp4_swiglu_bf16");
    }

    // a_in0/a_in1 are now dead; quantize h_dn_bf16 into pool[0..a_dn_bytes), then reuse [a_dn_bytes..pool_bytes) for down!
    uint8_t* a_dn = pool;
    fp4d::quantize_amax(h_dn_bf16, rowmax_dn, M, down.K, down.K, a_dn, gs_dn, st);
    run_single_nv4_strips(sc, down, a_dn, gs_dn, pool + a_dn_bytes, pool_bytes - a_dn_bytes, y, ld_y, M, st);
}

bool stq_prompt_nvfp4_fuses(const StqDenseMat& qgkv, const StqDenseMat& o, const StqDenseMat& gate,
                            const StqDenseMat& up, const StqDenseMat& down, int M, const StqPromptScratch& sc) {
    if (M <= 0 || M > sc.max_rows || !sc.u_gu) return false;
    const int64_t E = qgkv.K;
    if (E > kInHeld * kInWarps * kHad || (E % 256) != 0 || (o.K % 256) != 0 || (down.K % 256) != 0) return false;
    if (o.rows != E || gate.K != E || up.K != E || down.rows != E || gate.rows != up.rows || down.K != gate.rows) return false;
    if ((qgkv.rows % 128) != 0 || (gate.rows % 128) != 0) return false;
    // u_gu holds [2][max_rows][kStripRows] floats = 4 * max_rows * kStripRows BF16 elements.
    if ((size_t) M * (size_t) E > (size_t) sc.max_rows * (size_t) (4 * StqPromptScratch::kStripRows)) return false;
    const size_t a_e = align256_nv4(fp4d::act_bytes(M, E));
    const size_t a_o = align256_nv4(fp4d::act_bytes(M, o.K));
    const size_t a_dn = align256_nv4(fp4d::act_bytes(M, down.K));
    if (a_e >= sc.attn_pool_bytes || max_nv4_strip_rows(sc.attn_pool_bytes - a_e, (int) E, (int) qgkv.rows) < 128) return false;
    if (a_o >= sc.attn_pool_bytes || max_nv4_strip_rows(sc.attn_pool_bytes - a_o, (int) o.K, (int) o.rows) < 128) return false;
    const size_t front_bytes = std::max(2u * a_e, a_dn);
    const size_t h_dn_bytes = align256_nv4((size_t) M * (size_t) down.K * sizeof(uint16_t));
    if (front_bytes + h_dn_bytes + 512u >= sc.mlp_pool_bytes) return false;
    if (max_nv4_strip_rows(sc.mlp_pool_bytes - (front_bytes + h_dn_bytes), (int) E, 2 * StqPromptScratch::kStripRows) < 128) return false;
    if (a_dn >= sc.mlp_pool_bytes || max_nv4_strip_rows(sc.mlp_pool_bytes - a_dn, (int) down.K, (int) E) < 128) return false;
    return true;
}

void stq_prompt_nvfp4_prep_in(const StqDenseMat& m, const float* x, const float* norm_w, float eps, int M,
                              const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    launch_in_nv4(x, false, norm_w, eps, m.suh, nullptr, pool, sc.inv_in, nullptr, nullptr, (int) m.K, M, st);
}

void stq_prompt_nvfp4_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int M,
                                   const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t a_bytes = align256_nv4(fp4d::act_bytes(M, m.K));
    run_single_nv4_strips(sc, m, pool, sc.inv_in, pool + a_bytes, sc.attn_pool_bytes - a_bytes, y, ld_y, M, st);
}

void stq_prompt_nvfp4_gemm_residual(const StqDenseMat& m, const float* x, const StqPromptResidual& res, int M,
                                    const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t a_bytes = align256_nv4(fp4d::act_bytes(M, m.K));
    launch_in_nv4(x, false, nullptr, 0.0f, m.suh, nullptr, pool, sc.inv_in, nullptr, nullptr, (int) m.K, M, st);
    uint16_t* u_bf16 = reinterpret_cast<uint16_t*>(sc.u_gu);
    run_raw_nv4_strips(m, pool, sc.inv_in, pool + a_bytes, sc.attn_pool_bytes - a_bytes, u_bf16, M, st);
    launch_residual_nv4(u_bf16, m.svh, res, pool, sc.inv_in, (int) m.rows, M, st);
}

void stq_prompt_nvfp4_mlp_residual(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                                   const StqPromptResidual& res, int M, const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_in_one = align256_nv4(fp4d::act_bytes(M, gate.K));
    const size_t a_dn_bytes = align256_nv4(fp4d::act_bytes(M, down.K));
    const size_t front_bytes = std::max(2u * a_in_one, a_dn_bytes);
    const size_t h_dn_bytes = align256_nv4((size_t) M * (size_t) down.K * sizeof(uint16_t));
    uint8_t* a_in0 = pool;
    uint8_t* a_in1 = pool + a_in_one;
    uint16_t* h_dn_bf16 = reinterpret_cast<uint16_t*>(pool + front_bytes);
    uint8_t* w_gu_pool = pool + front_bytes + h_dn_bytes;
    const size_t w_gu_bytes = pool_bytes - (front_bytes + h_dn_bytes);
    const int gs_stride = (M + 15) & ~15;
    float* gs0 = sc.inv_in;
    float* gs1 = sc.inv_in + gs_stride;
    float* rowmax_dn = sc.inv_down;
    float* gs_dn = sc.inv_down + gs_stride;

    const int bf16_strip_cap = 2 * StqPromptScratch::kStripRows;
    Strips gu_pipe(st, w_gu_pool, w_gu_bytes, (int) gate.K, bf16_strip_cap);
    const int strip_max = gu_pipe.rows;
    cudaMemsetAsync(rowmax_dn, 0, (size_t) M * sizeof(float), st);
    const float* w_scale = device_w_scale();
    const int F = (int) gate.rows;
    uint16_t* u_gu_bf16 = reinterpret_cast<uint16_t*>(sc.u_gu);
    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        uint16_t* ug = u_gu_bf16;
        uint16_t* uu = u_gu_bf16 + (size_t) M * (size_t) strip;
        gu_pipe.product_bf16(gate, f0, strip, w_scale, a_in0, gs0, M, ug, strip);
        gu_pipe.product_bf16(up, f0, strip, w_scale, a_in1, gs1, M, uu, strip);
        const unsigned cpr = (unsigned) (((strip >> 7) + 15) >> 4);
        bk::launch_pdl(stq_prompt_nvfp4_swiglu_bf16_kernel,
                       dim3(cpr * (unsigned) M), dim3(128), 0, st,
                       ug, uu, gate.svh, up.svh, f0, strip, F, down.suh, h_dn_bf16, rowmax_dn, M);
        check_cuda_nv4("stq_prompt_nvfp4_swiglu_bf16");
    }

    uint8_t* a_dn = pool;
    fp4d::quantize_amax(h_dn_bf16, rowmax_dn, M, down.K, down.K, a_dn, gs_dn, st);
    run_raw_nv4_strips(down, a_dn, gs_dn, pool + a_dn_bytes, pool_bytes - a_dn_bytes, u_gu_bf16, M, st);
    launch_residual_nv4(u_gu_bf16, down.svh, res, pool, sc.inv_in, (int) down.rows, M, st);
}

}  // namespace basalt::models::museglimmer::stq_detail
