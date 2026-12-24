// src/models/museglimmer/kernels/glue.cu - the glue between the products (basalt/models/museglimmer/kernels.hpp): a block
// per row, its sums in a fixed order, so a row's bits do not depend on the rows beside it.
#include "basalt/models/museglimmer/kernels.hpp"
#include "stq_pair_common.cuh"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kEndThreads = 1024;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// The block's sum of v (every thread gets it), in a fixed order.
template <int T = kThreads>
__device__ float block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    // The next call cannot write total until its first barrier, by which
    // time every thread has read this result. The warp sums are separate.
    return total;
}

// 1 / rms of a row of `width` values.
template <int T = kThreads>
__device__ float inv_rms(const float* __restrict__ x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(block_sum<T>(ss) / (float) width + eps);
}

__device__ __forceinline__ float e2m1(int c) {
    constexpr float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

// The row of a token the caller holds; false: the table has to be read.
__device__ __forceinline__ bool held_row(const HeldRow& held, int32_t tok, int width, float* __restrict__ out) {
    if (tok != held.token) return false;
    for (int i = threadIdx.x; i < width / 4; i += kThreads)
        reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(held.row)[i];
    return true;
}

// A table row's bytes into `raw`: its codes [width / 2], then its group scales [width / 16] in the groups' order. A thread
// makes one load of each, as wide as the planes keep a row together: every load of a table in the host's memory is a request.
__device__ __forceinline__ void embed_load(const uint8_t* __restrict__ table, int64_t n_rows, int64_t tok, int width,
                                           uint8_t* raw) {
    const int t = threadIdx.x;
    if (t < width / 32) reinterpret_cast<uint4*>(raw)[t] = reinterpret_cast<const uint4*>(table + tok * (width / 2))[t];
    if (t < width / 64) {
        const uint8_t* scales = table + bk::nvfp4p::scale_offset(n_rows, width);
        reinterpret_cast<uint32_t*>(raw + width / 2)[t] =
            *reinterpret_cast<const uint32_t*>(scales + bk::nvfp4p::scale_index(tok, 4 * t, width));
    }
}

// One row: its NVFP4 values (code x group scale x tensor scale) into shared memory, then the weightless norm.
constexpr int kEmbHeld = 16;   // code bytes a thread decodes: rows up to 2 * 16 * kThreads values
__device__ __forceinline__ void embed_row(const uint8_t* __restrict__ table, float scale, int64_t n_rows, int64_t tok, int width,
                                          float eps, bool norm, float* row, float* __restrict__ out) {
    uint8_t* raw = reinterpret_cast<uint8_t*>(row + width);
    embed_load(table, n_rows, tok, width, raw);
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEmbHeld; ++j) {
        const int b = threadIdx.x + j * kThreads;
        if (b >= width / 2) break;
        const uint8_t c = raw[b];
        const float gs = float(*reinterpret_cast<const __nv_fp8_e4m3*>(raw + width / 2 + b / 8)) * scale;
        const float lo = e2m1(c & 15) * gs, hi = e2m1(c >> 4) * gs;
        row[2 * b] = lo;
        row[2 * b + 1] = hi;
        ss += lo * lo + hi * hi;
    }
    const float total = block_sum(ss);
    const float inv = norm ? 1.0f / sqrtf(total / (float) width + eps) : 1.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) out[i] = row[i] * inv;
}
__global__ void __launch_bounds__(kThreads) embed_kernel(const uint8_t* __restrict__ table, const float* __restrict__ scale,
                                                          int64_t n_rows, const int32_t* __restrict__ tokens, int width, float eps,
                                                          bool norm, HeldRow held, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float row[];
    const int32_t tok = tokens[blockIdx.x];
    out += (size_t) blockIdx.x * width;
    if (held_row(held, tok, width, out)) return;
    embed_row(table, *scale, n_rows, tok, width, eps, norm, row, out);
}

// embed_kernel over an MXFP8 table: a row's values (E4M3 code x the UE8M0 scale of its 32) into shared memory, then the
// weightless norm. Thread t holds values t, t + kThreads, ...
constexpr int kEmbHeld8 = 32;   // values a thread holds: rows up to 32 * kThreads values
__global__ void __launch_bounds__(kThreads) embed_mx8_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                              int width, float eps, bool norm, HeldRow held, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float row[];
    const int r = blockIdx.x;
    if (held_row(held, tokens[r], width, out + (size_t) r * width)) return;
    const uint8_t* src = table + (int64_t) tokens[r] * (width / 128 * 132);
    uint8_t cv[kEmbHeld8], sv[kEmbHeld8];
#pragma unroll
    for (int j = 0; j < kEmbHeld8; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= width) break;
        const uint8_t* blk = src + (i >> 7) * 132;
        cv[j] = blk[4 + (i & 127)], sv[j] = blk[(i & 127) >> 5];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEmbHeld8; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= width) break;
        const float v = ldexpf(float(*reinterpret_cast<const __nv_fp8_e4m3*>(&cv[j])), (int) sv[j] - 127);
        row[i] = v;
        ss += v * v;
    }
    const float total = block_sum(ss);
    const float inv = norm ? 1.0f / sqrtf(total / (float) width + eps) : 1.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) out[(size_t) r * width + i] = row[i] * inv;
}

// The rows' kernels below hold a thread's values in registers (thread t: values t, t + T, ...), read their weights before
// the wait and every row value in one pass after it; the sums and products are the plain loops' (inv_rms, block_sum) in
// their order, so the bits are those of a thread per value walking the row.
constexpr int kHeld = 32;        // values a thread holds at kThreads: rows up to 8192
constexpr int kEndHeld = 8;      // at kEndThreads
constexpr int kPackThreads = 512;   // add_norm_pack: window_gemm's norm_pack order
constexpr int kPackHeld = 16;

__global__ void __launch_bounds__(kThreads) add_norm_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                             const float* __restrict__ w, float eps, int width) {
    const int tid = threadIdx.x, n = (width - tid + kThreads - 1) / kThreads;
    float wv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) wv[j] = j < n ? w[tid + j * kThreads] : 0.f;
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    float yv[kHeld], xv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) ss = __fmaf_rn(yv[j], yv[j], ss);   // the ops spelled out: add_norm_pack repeats them bit for bit
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) xr[tid + j * kThreads] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
}

// add_norm, then the next product's input rms(x) * w_next as bf16 rows, in norm_pack's order (window_gemm.cu: 512 threads,
// thread t's values t, t + 512, ..., the warps' sums added in order by every thread, rsqrtf): the bits of add_norm then
// norm_pack, one kernel.  The add's norm runs on the first kThreads threads in add_norm's order.
__global__ void __launch_bounds__(kPackThreads) add_norm_pack_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                                      const float* __restrict__ w, float eps,
                                                                      const float* __restrict__ w_next, float eps_next,
                                                                      uint16_t* __restrict__ act, int width) {
    __shared__ float part[kPackThreads / 32];
    __shared__ float total;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = (width - tid + kPackThreads - 1) / kPackThreads;
    float wv[kPackHeld], nv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kPackThreads] : 0.f;
        nv[j] = j < n ? w_next[tid + j * kPackThreads] : 0.f;
    }
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    // add_norm's sum of squares: kThreads threads, thread t's values t, t + kThreads, ...
    const int n1 = tid < kThreads ? (width - tid + kThreads - 1) / kThreads : 0;
    float y1[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) y1[j] = j < n1 ? yr[tid + j * kThreads] : 0.f;
    float yv[kPackHeld], xv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kPackThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kPackThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n1) ss = __fmaf_rn(y1[j], y1[j], ss);   // add_norm's ops, not left to contraction
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0 && warp < kThreads / 32) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(total / (float) width + eps);
    __syncthreads();   // part is reused
    // the new residual, its sum of squares in norm_pack's order
    float s2 = 0.f;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) {
            xv[j] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
            xr[tid + j * kPackThreads] = xv[j];
            s2 = fmaf(xv[j], xv[j], s2);
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) part[warp] = s2;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < kPackThreads / 32; ++i) t += part[i];
    const float in = rsqrtf(t / (float) width + eps_next);
    uint16_t* o = act + (size_t) r * width;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) o[tid + j * kPackThreads] = __bfloat16_as_ushort(__float2bfloat16_rn(xv[j] * in * nv[j]));
}


// add_norm_pack fused with warp-level STQ input Hadamard-128 + FP16 block scaling (zero stack spills, zero per-block barriers).
template <int kMaxW>
__global__ void __launch_bounds__(kPackThreads) add_norm_stq_warp_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                                          const float* __restrict__ w, float eps,
                                                                          const float* __restrict__ w_next, float eps_next,
                                                                          const uint16_t* __restrict__ suh0,
                                                                          const uint16_t* __restrict__ suh1,
                                                                          __half* __restrict__ hi, float* __restrict__ inv,
                                                                          int width, int rows,
                                                                          const uint16_t* __restrict__ y_svh, int y_parts) {
    alignas(16) __shared__ float xx[kMaxW];
    __shared__ float part[kPackThreads / 32];
    __shared__ float total;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = (width - tid + kPackThreads - 1) / kPackThreads;
    float wv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) wv[j] = j < n ? w[tid + j * kPackThreads] : 0.f;
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    if (y_svh) {
        const int nb = width / stq_detail::kHad;
        for (int b = warp; b < nb; b += kPackThreads >> 5) {
            const int off = b * stq_detail::kHad + 4 * lane;
            const float4 u4 = stq_detail::inner4(yr + off, (size_t) rows * width, y_parts);
            const float4 hv = stq_detail::fwht128warp(u4, lane);
            const uint2 raw_s = *reinterpret_cast<const uint2*>(y_svh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_s.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_s.y));
            *reinterpret_cast<float4*>(xx + off) = make_float4(hv.x * s0.x, hv.y * s0.y, hv.z * s1.x, hv.w * s1.y);
        }
        __syncthreads();
    }
    const float* ysrc = y_svh ? xx : yr;
    float* xr = x + (size_t) r * width;
    const int n1 = tid < kThreads ? (width - tid + kThreads - 1) / kThreads : 0;
    float y1[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) y1[j] = j < n1 ? ysrc[tid + j * kThreads] : 0.f;
    float yv[kPackHeld], xv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        yv[j] = j < n ? ysrc[tid + j * kPackThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kPackThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n1) ss = __fmaf_rn(y1[j], y1[j], ss);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0 && warp < kThreads / 32) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv_r = 1.0f / sqrtf(total / (float) width + eps);
    __syncthreads();
    float s2 = 0.f;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) {
            const int idx = tid + j * kPackThreads;
            const float val = __fmaf_rn(__fmul_rn(yv[j], inv_r), wv[j], xv[j]);
            xr[idx] = val;
            xx[idx] = val;
            s2 = fmaf(val, val, s2);
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) part[warp] = s2;
    __syncthreads();   // synchronizes both part[] and xx[]
    float t = 0.0f;
    for (int i = 0; i < kPackThreads / 32; ++i) t += part[i];
    const float in = rsqrtf(t / (float) width + eps_next);
    const int nb = width / stq_detail::kHad;
    for (int b = warp; b < nb; b += kPackThreads >> 5) {
        const int off = b * stq_detail::kHad + 4 * lane;
        const float4 x4 = *reinterpret_cast<const float4*>(xx + off);
        const float4 nw4 = *reinterpret_cast<const float4*>(w_next + off);
        const float4 v = make_float4(x4.x * in * nw4.x, x4.y * in * nw4.y, x4.z * in * nw4.z, x4.w * in * nw4.w);
        stq_detail::pack128warp(v, suh0, hi, inv, 0, r, rows, width, b, lane);
        if (suh1) stq_detail::pack128warp(v, suh1, hi, inv, 1, r, rows, width, b, lane);
    }
}

template <int kMaxW>
__global__ void __launch_bounds__(kEndThreads) ffn_end_stq_warp_kernel(FfnEnd f, int width, int rows) {
    alignas(16) __shared__ float xx[kMaxW];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (width - tid + kEndThreads - 1) / kEndThreads;
    float pv[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) pv[j] = j < n ? f.n_post[tid + j * kEndThreads] : 0.f;
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* mlp_in = f.mlp + (size_t) r * width;
    if (f.mlp_svh) {
        const int nb = width / stq_detail::kHad;
        for (int b = warp; b < nb; b += kEndThreads >> 5) {
            const int off = b * stq_detail::kHad + 4 * lane;
            const float4 u4 = stq_detail::inner4(mlp_in + off, (size_t) rows * width, f.mlp_parts);
            const float4 hv = stq_detail::fwht128warp(u4, lane);
            const uint2 raw_s = *reinterpret_cast<const uint2*>(f.mlp_svh + off);
            const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_s.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_s.y));
            *reinterpret_cast<float4*>(xx + off) = make_float4(hv.x * s0.x, hv.y * s0.y, hv.z * s1.x, hv.w * s1.y);
        }
        __syncthreads();
    }
    const float* mlp = f.mlp_svh ? xx : mlp_in;
    float* x = f.x + (size_t) r * width;
    float mv[kEndHeld], xv[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        mv[j] = j < n ? mlp[tid + j * kEndThreads] : 0.f;
        xv[j] = j < n ? x[tid + j * kEndThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) ss += mv[j] * mv[j];
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps_post);
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const int idx = tid + j * kEndThreads;
            const float v = xv[j] + mv[j] * ip * pv[j];
            x[idx] = v;
            xx[idx] = v;
            ss += v * v;
        }
    if (!f.next_w) return;
    // block_sum's two __syncthreads() synchronize xx[] as well.
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
    const int nb = width / stq_detail::kHad;
    __half* hi = reinterpret_cast<__half*>(f.stq_hi);
    for (int b = warp; b < nb; b += kEndThreads >> 5) {
        const int off = b * stq_detail::kHad + 4 * lane;
        const float4 x4 = *reinterpret_cast<const float4*>(xx + off);
        const float4 nw4 = *reinterpret_cast<const float4*>(f.next_w + off);
        const float4 v = make_float4(x4.x * in * nw4.x, x4.y * in * nw4.y, x4.z * in * nw4.z, x4.w * in * nw4.w);
        if (f.xn) *reinterpret_cast<float4*>(f.xn + (size_t) r * width + off) = v;
        stq_detail::pack128warp(v, f.stq_suh, hi, f.stq_inv, 0, r, rows, width, b, lane);
    }
}

__global__ void __launch_bounds__(kEndThreads) ffn_end_kernel(FfnEnd f, int width) {
    const int tid = threadIdx.x, n = (width - tid + kEndThreads - 1) / kEndThreads;
    float pv[kEndHeld], nw[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        pv[j] = j < n ? f.n_post[tid + j * kEndThreads] : 0.f;
        nw[j] = j < n && f.next_w ? f.next_w[tid + j * kEndThreads] : 0.f;
    }
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    float* x = f.x + (size_t) r * width;
    float mv[kEndHeld], xv[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        mv[j] = j < n ? mlp[tid + j * kEndThreads] : 0.f;
        xv[j] = j < n ? x[tid + j * kEndThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) ss += mv[j] * mv[j];
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps_post);
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] + mv[j] * ip * pv[j];
            xv[j] = v;
            x[tid + j * kEndThreads] = v;
            ss += v * v;
        }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] * in * nw[j];
            if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + tid + j * kEndThreads] = bk::bf16_from_f32(v);
            if (f.xn) f.xn[(size_t) r * width + tid + j * kEndThreads] = v;
        }
}


__global__ void softcap_kernel(const float* __restrict__ in, int64_t ld_in, int64_t n, float mult, float cap, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const float inv = 1.0f / cap;
    const int64_t row = r * ld_in, dst = r * n;
    if (((row | dst | n) & 3) == 0 && (((uintptr_t) in | (uintptr_t) out) & 15) == 0) {
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (int64_t) gridDim.x * blockDim.x) {
            float4 v = reinterpret_cast<const float4*>(in + row)[i];
            v.x = cap * tanhf(v.x * mult * inv);
            v.y = cap * tanhf(v.y * mult * inv);
            v.z = cap * tanhf(v.z * mult * inv);
            v.w = cap * tanhf(v.w * mult * inv);
            reinterpret_cast<float4*>(out + dst)[i] = v;
        }
        return;
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[r * n + i] = cap * tanhf(in[r * ld_in + i] * mult * inv);
}

}  // namespace

void embed_rows(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps,
                float* out, void* stream, bool norm, const HeldRow& held) {
    if (rows <= 0) return;
    if (width % 64) throw std::invalid_argument("museglimmer embed_rows: a width not a multiple of 64");
    if (width > 2 * kEmbHeld * kThreads) throw std::invalid_argument("museglimmer embed_rows: a row wider than 8192");
    const size_t smem = (size_t) width * sizeof(float) + (size_t) width / 2 + (size_t) width / 16;
    cudaFuncSetAttribute(embed_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(embed_kernel, dim3((unsigned) rows), dim3(kThreads), smem, (cudaStream_t) stream, table, scale, n_rows, tokens,
                   width, eps, norm, held, out);
    check("embed_rows");
}

void embed_rows_mx8(const uint8_t* table, const int32_t* tokens, int rows, int width, float eps, float* out, void* stream,
                    bool norm, const HeldRow& held) {
    if (rows <= 0) return;
    if (width % 128) throw std::invalid_argument("museglimmer embed_rows_mx8: a width not a multiple of 128");
    if (width > kEmbHeld8 * kThreads) throw std::invalid_argument("museglimmer embed_rows_mx8: a row wider than 8192");
    const size_t smem = (size_t) width * sizeof(float);
    cudaFuncSetAttribute(embed_mx8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(embed_mx8_kernel, dim3((unsigned) rows), dim3(kThreads), smem, (cudaStream_t) stream, table, tokens, width, eps,
                   norm, held, out);
    check("embed_rows_mx8");
}

void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kHeld * kThreads) throw std::invalid_argument("museglimmer add_norm: a row wider than 8192");
    bk::launch_pdl(add_norm_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, y, w, eps, width);
    check("add_norm");
}

void add_norm_pack(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next, void* act, int rows,
                   int width, void* stream) {
    if (rows <= 0) return;
    if (width > kPackHeld * kPackThreads) throw std::invalid_argument("museglimmer add_norm_pack: a row wider than 8192");
    bk::launch_pdl(add_norm_pack_kernel, dim3((unsigned) rows), dim3(kPackThreads), 0, (cudaStream_t) stream, x, y, w, eps, w_next,
                   eps_next, static_cast<uint16_t*>(act), width);
    check("add_norm_pack");
}

void add_norm_stq(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next,
                  const uint16_t* suh0, const uint16_t* suh1, uint16_t* stq_hi, float* stq_inv, int rows,
                  int width, void* stream, const uint16_t* y_svh, int y_parts) {
    if (rows <= 0) return;
    if (width > kPackHeld * kPackThreads || width % stq_detail::kHad != 0)
        throw std::invalid_argument("museglimmer add_norm_stq: invalid width");
    if (width <= 6656)
        bk::launch_pdl(add_norm_stq_warp_kernel<6656>, dim3((unsigned) rows), dim3(kPackThreads), 0, (cudaStream_t) stream, x, y, w, eps, w_next,
                       eps_next, suh0, suh1, reinterpret_cast<__half*>(stq_hi), stq_inv, width, rows, y_svh, y_parts);
    else
        bk::launch_pdl(add_norm_stq_warp_kernel<kPackHeld * kPackThreads>, dim3((unsigned) rows), dim3(kPackThreads), 0, (cudaStream_t) stream, x, y, w, eps, w_next,
                       eps_next, suh0, suh1, reinterpret_cast<__half*>(stq_hi), stq_inv, width, rows, y_svh, y_parts);
    check("add_norm_stq");
}

void ffn_end(const FfnEnd& f, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kEndHeld * kEndThreads) throw std::invalid_argument("museglimmer ffn_end: a row wider than 8192");
    if (f.stq_suh) {
        if (width % stq_detail::kHad != 0) throw std::invalid_argument("museglimmer ffn_end: stq width not divisible by 128");
        if (width <= 6656)
            bk::launch_pdl(ffn_end_stq_warp_kernel<6656>, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, width, rows);
        else
            bk::launch_pdl(ffn_end_stq_warp_kernel<kEndHeld * kEndThreads>, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, width, rows);
    } else {
        bk::launch_pdl(ffn_end_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, width);
    }
    check("ffn_end");
}


void softcap_rows(const float* in, int64_t ld_in, int rows, int64_t n, float mult, float cap, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(softcap_kernel, dim3(64, (unsigned) rows), dim3(256), 0, (cudaStream_t) stream, in, ld_in, n, mult, cap, out);
    check("softcap_rows");
}

}  // namespace basalt::models::museglimmer
