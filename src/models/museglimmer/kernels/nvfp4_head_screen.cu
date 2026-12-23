// src/models/museglimmer/kernels/nvfp4_head_screen.cu - 2-bit per-128 Blackwell INT8-MMA draft head screener
// + hardware-accelerated exact NVFP4 top-128 rescore + row_logprobs output.
#include "basalt/models/museglimmer/head_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
namespace nv4 = basalt::kernels::nvfp4p;

constexpr int kChunkRows = 128;   // 8 warps x 16 rows per CTA in Stage 1 screen
constexpr int kChunkTop = 8;      // top candidates emitted per 128-row chunk per draft row
constexpr int kHotChunks = 8;     // first 1,024 BPE tokens get 16 candidates/chunk (8 extra) to prevent hot-token collisions
constexpr int kRescoreK = 128;    // exact NVFP4 candidates rescored per draft row
constexpr int kTileT = 16;        // draft rows per MMA tile (2 N-groups of 8)

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer head_screen ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float ue4m3_f32(uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3)));
}

__device__ __forceinline__ float2 e2m1x2_f32(uint8_t byte) {
    uint32_t h2;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.u8.u16 b, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n"
        "}\n"
        : "=r"(h2)
        : "h"((uint16_t) byte));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int q2_level(float w, float step) {
    return min(3, max(0, (int) floorf(w / step + 2.0f)));
}

__global__ void __launch_bounds__(128) pack_2bit_per128_kernel(const uint8_t* __restrict__ head_codes,
                                                               const uint8_t* __restrict__ head_scales,
                                                               const float* __restrict__ head_gscale,
                                                               int64_t V_pad, int K,
                                                               uint4* __restrict__ out_codes,
                                                               uint32_t* __restrict__ out_scales) {
    (void) V_pad;
    const int tile16 = (int) blockIdx.x;
    const int blk = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int nb = K >> 7;
    const float gs = *head_gscale;

    __shared__ uint8_t qbuf[16][128];
    __shared__ uint16_t sbuf[16];
    __shared__ float red[4];

    const int warp = tid >> 5, lane = tid & 31;
    const int k = blk * 128 + tid;
    const int k_half = k >> 1;
    const int k_odd = k & 1;
    const int grp = k >> 4;

    for (int r = 0; r < 16; ++r) {
        const int64_t row = (int64_t) tile16 * 16 + r;
        const uint8_t byte = head_codes[row * (K >> 1) + k_half];
        const float2 pair = e2m1x2_f32(byte);
        const float sc = ue4m3_f32(head_scales[nv4::scale_index(row, grp, K)]);
        const float w = (k_odd ? pair.y : pair.x) * sc * gs;

        float mx = fabsf(w);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[warp] = mx;
        __syncthreads();
        const float amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        __syncthreads();

        float best_step = fmaxf(amax, 1e-9f) / 1.5f;
        float best_err = 1e30f;
        for (int s_i = 0; s_i < 6; ++s_i) {
            const float st = fmaxf(amax, 1e-9f) / 1.5f * (1.0f - 0.1f * (float) s_i);
            const float d = ((float) q2_level(w, st) - 1.5f) * st - w;
            float e = d * d;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
            if (lane == 0) red[warp] = e;
            __syncthreads();
            const float tot_e = red[0] + red[1] + red[2] + red[3];
            __syncthreads();
            if (tot_e < best_err) { best_err = tot_e; best_step = st; }
        }
        const int lv = q2_level(w, best_step);
        qbuf[r][tid] = (uint8_t) lv;

        // Half-unshrink correction (ww / wq)^0.25 avoids tail LSE inflation while preserving sharp ranking.
        const float qv = ((float) lv - 1.5f) * best_step;
        float ww = w * w, wq = w * qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ww += __shfl_xor_sync(0xffffffffu, ww, o);
            wq += __shfl_xor_sync(0xffffffffu, wq, o);
        }
        if (lane == 0) red[warp] = ww;
        __syncthreads();
        const float tot_ww = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        if (lane == 0) red[warp] = wq;
        __syncthreads();
        const float tot_wq = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        if (tid == 0) {
            float final_step = best_step;
            if (tot_wq > 0.0f && tot_ww > 0.0f) final_step *= sqrtf(sqrtf(tot_ww / tot_wq));
            sbuf[r] = __half_as_ushort(__float2half(final_step));
        }
        __syncthreads();
    }

    const size_t tile_idx = (size_t) tile16 * (size_t) nb + (size_t) blk;
    if (tid < 32) {
        const int gid = tid >> 2, tig = tid & 3;
        uint32_t wx = 0u, wy = 0u, wz = 0u, ww = 0u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c0 = ks * 32 + 4 * tig;
            const int c1 = c0 + 16;
            const int sh = 2 * ks;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                wx |= (uint32_t) qbuf[gid][c0 + b] << (8 * b + sh);
                wy |= (uint32_t) qbuf[gid + 8][c0 + b] << (8 * b + sh);
                wz |= (uint32_t) qbuf[gid][c1 + b] << (8 * b + sh);
                ww |= (uint32_t) qbuf[gid + 8][c1 + b] << (8 * b + sh);
            }
        }
        out_codes[tile_idx * 32u + (size_t) tid] = make_uint4(wx, wy, wz, ww);
    }
    if (tid < 8) {
        out_scales[tile_idx * 8u + (size_t) tid] = (uint32_t) sbuf[tid] | ((uint32_t) sbuf[tid + 8] << 16);
    }
}

__global__ void __launch_bounds__(128) quant_act_i8_kernel(const __nv_bfloat16* __restrict__ x, int n_rows, int K,
                                                           uint2* __restrict__ x_b, float* __restrict__ x_sc,
                                                           float* __restrict__ x_bias) {
    bk::pdl_wait();
    const int blk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ int8_t qsm[16][128];
    __shared__ float red[4];

    for (int r = 0; r < n_rows; ++r) {
        const float v = __bfloat162float(x[(size_t) r * (size_t) K + (size_t) blk * 128u + (size_t) tid]);
        float mx = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[warp] = mx;
        __syncthreads();
        const float amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        __syncthreads();
        const float sc = amax > 0.f ? amax / 127.0f : 0.f;
        const float inv = sc > 0.f ? 127.0f / amax : 0.f;
        const int q = min(127, max(-127, __float2int_rn(v * inv)));
        qsm[r][tid] = (int8_t) q;
        float sq = (float) q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            const float sum_q = red[0] + red[1] + red[2] + red[3];
            x_sc[(size_t) blk * 16u + (size_t) r] = sc;
            x_bias[(size_t) blk * 16u + (size_t) r] = 1.5f * sum_q * sc;
        }
        __syncthreads();
    }
    for (int r = n_rows; r < 16; ++r) {
        qsm[r][tid] = 0;
        if (tid == 0) {
            x_sc[(size_t) blk * 16u + (size_t) r] = 0.f;
            x_bias[(size_t) blk * 16u + (size_t) r] = 0.f;
        }
    }
    __syncthreads();

    const int ks = warp;
    const int gid = lane >> 2, tig = lane & 3;
    const int c0 = ks * 32 + 4 * tig;
    const int c1 = c0 + 16;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int r = 8 * g + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&qsm[r][c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&qsm[r][c1]);
        x_b[(((size_t) blk * 4u + (size_t) ks) * 2u + (size_t) g) * 32u + (size_t) lane] = make_uint2(b0, b1);
    }
    bk::pdl_launch_dependents();
}

struct ChunkRowOut {
    float max_v;
    float sum_e;
    float score[kChunkTop];
    int32_t id[kChunkTop];
};

struct HotChunkExtra {
    float score[kChunkTop];
    int32_t id[kChunkTop];
};

__global__ void __launch_bounds__(256, 2) screen_score_mma_kernel(const uint4* __restrict__ w_codes,
                                                                  const uint32_t* __restrict__ w_scales,
                                                                  const uint2* __restrict__ x_b,
                                                                  const float* __restrict__ x_sc,
                                                                  const float* __restrict__ x_bias,
                                                                  int n_rows, int n_vocab, int K,
                                                                  ChunkRowOut* __restrict__ chunk_out,
                                                                  HotChunkExtra* __restrict__ hot_out) {
    const int chunk = (int) blockIdx.x;
    const int n_chunks = (int) gridDim.x;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int gid = lane >> 2, tig = lane & 3;
    const int nb = K >> 7;
    const int tile16 = chunk * 8 + warp;

    float acc[2][4] = {};
    const size_t base_tile = (size_t) tile16 * (size_t) nb;
    const uint4 w_first = __ldg(w_codes + base_tile * 32u + (size_t) lane);
    const uint32_t ws_first = __ldg(w_scales + base_tile * 8u + (size_t) gid);
    bk::pdl_wait();

    for (int blk = 0; blk < nb; ++blk) {
        const uint4 w = blk == 0 ? w_first : __ldg(w_codes + (base_tile + (size_t) blk) * 32u + (size_t) lane);
        const uint32_t ws_raw = blk == 0 ? ws_first : __ldg(w_scales + (base_tile + (size_t) blk) * 8u + (size_t) gid);
        const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&ws_raw));
        int32_t id0[4] = {0, 0, 0, 0};
        int32_t id1[4] = {0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int sh = 2 * ks;
            const uint32_t af[4] = {
                (w.x >> sh) & 0x03030303u,
                (w.y >> sh) & 0x03030303u,
                (w.z >> sh) & 0x03030303u,
                (w.w >> sh) & 0x03030303u,
            };
            const size_t x_off = ((size_t) blk * 4u + (size_t) ks) * 64u + (size_t) lane;
            const uint2 xb0 = __ldg(x_b + x_off);
            mma_m16n8k32_s8(id0, af, xb0.x, xb0.y);
            if (n_rows > 8) {
                const uint2 xb1 = __ldg(x_b + x_off + 32u);
                mma_m16n8k32_s8(id1, af, xb1.x, xb1.y);
            }
        }
        const float xs00 = __ldg(x_sc + (size_t) blk * 16u + (size_t) (2 * tig));
        const float xs01 = __ldg(x_sc + (size_t) blk * 16u + (size_t) (2 * tig + 1));
        const float xb00 = __ldg(x_bias + (size_t) blk * 16u + (size_t) (2 * tig));
        const float xb01 = __ldg(x_bias + (size_t) blk * 16u + (size_t) (2 * tig + 1));
        acc[0][0] = fmaf(fmaf((float) id0[0], xs00, -xb00), ws.x, acc[0][0]);
        acc[0][1] = fmaf(fmaf((float) id0[1], xs01, -xb01), ws.x, acc[0][1]);
        acc[0][2] = fmaf(fmaf((float) id0[2], xs00, -xb00), ws.y, acc[0][2]);
        acc[0][3] = fmaf(fmaf((float) id0[3], xs01, -xb01), ws.y, acc[0][3]);
        if (n_rows > 8) {
            const float xs10 = __ldg(x_sc + (size_t) blk * 16u + (size_t) (8 + 2 * tig));
            const float xs11 = __ldg(x_sc + (size_t) blk * 16u + (size_t) (8 + 2 * tig + 1));
            const float xb10 = __ldg(x_bias + (size_t) blk * 16u + (size_t) (8 + 2 * tig));
            const float xb11 = __ldg(x_bias + (size_t) blk * 16u + (size_t) (8 + 2 * tig + 1));
            acc[1][0] = fmaf(fmaf((float) id1[0], xs10, -xb10), ws.x, acc[1][0]);
            acc[1][1] = fmaf(fmaf((float) id1[1], xs11, -xb11), ws.x, acc[1][1]);
            acc[1][2] = fmaf(fmaf((float) id1[2], xs10, -xb10), ws.y, acc[1][2]);
            acc[1][3] = fmaf(fmaf((float) id1[3], xs11, -xb11), ws.y, acc[1][3]);
        }
    }

    __shared__ float sm_scores[16][128];
    const int v0 = tile16 * 16 + gid;
    const int v1 = v0 + 8;
    const int lv0 = warp * 16 + gid;
    const int lv1 = lv0 + 8;
    sm_scores[2 * tig][lv0] = v0 < n_vocab ? acc[0][0] : -INFINITY;
    sm_scores[2 * tig + 1][lv0] = v0 < n_vocab ? acc[0][1] : -INFINITY;
    sm_scores[2 * tig][lv1] = v1 < n_vocab ? acc[0][2] : -INFINITY;
    sm_scores[2 * tig + 1][lv1] = v1 < n_vocab ? acc[0][3] : -INFINITY;
    if (n_rows > 8) {
        sm_scores[8 + 2 * tig][lv0] = v0 < n_vocab ? acc[1][0] : -INFINITY;
        sm_scores[8 + 2 * tig + 1][lv0] = v0 < n_vocab ? acc[1][1] : -INFINITY;
        sm_scores[8 + 2 * tig][lv1] = v1 < n_vocab ? acc[1][2] : -INFINITY;
        sm_scores[8 + 2 * tig + 1][lv1] = v1 < n_vocab ? acc[1][3] : -INFINITY;
    }
    __syncthreads();

    const int base_v = chunk * 128;
    for (int pass = 0; pass < 2; ++pass) {
        const int r = warp + 8 * pass;
        if (r >= n_rows) continue;
        float v[4];
        int id[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            v[j] = sm_scores[r][idx];
            id[j] = base_v + idx;
        }
        float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float se = 0.f;
        if (mx > -INFINITY) {
#pragma unroll
            for (int j = 0; j < 4; ++j) if (v[j] > -INFINITY) se += expf(v[j] - mx);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);

        ChunkRowOut* out = chunk_out + (size_t) r * (size_t) n_chunks + (size_t) chunk;
        if (lane == 0) { out->max_v = mx; out->sum_e = se; }

        const int n_emit = (chunk < kHotChunks) ? (2 * kChunkTop) : kChunkTop;
        HotChunkExtra* hout = (chunk < kHotChunks) ? (hot_out + (size_t) r * (size_t) kHotChunks + (size_t) chunk) : nullptr;
        for (int k = 0; k < n_emit; ++k) {
            float bm = v[0];
            int bi = id[0];
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (v[j] > bm || (v[j] == bm && id[j] < bi)) { bm = v[j]; bi = id[j]; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, bm, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
            }
            if (lane == 0) {
                const int32_t oid = bm > -INFINITY ? bi : -1;
                if (k < kChunkTop) {
                    out->score[k] = bm;
                    out->id[k] = oid;
                } else {
                    hout->score[k - kChunkTop] = bm;
                    hout->id[k - kChunkTop] = oid;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) if (id[j] == bi) v[j] = -INFINITY;
        }
    }
    bk::pdl_launch_dependents();
}

struct RowCandState {
    double max_v;
    double sum_e;
    int32_t id[kRescoreK + 1];
    float approx[kRescoreK + 1];
    float exact[kRescoreK + 1];
};

__device__ __forceinline__ void insert_top6(float sv, int32_t si, float& v0, int32_t& i0, float& v1, int32_t& i1,
                                            float& v2, int32_t& i2, float& v3, int32_t& i3, float& v4, int32_t& i4,
                                            float& v5, int32_t& i5) {
    auto better = [](float a, int32_t ia, float b, int32_t ib) { return a > b || (a == b && ia < ib); };
    if (!better(sv, si, v5, i5)) return;
    v5 = sv; i5 = si;
    if (better(v5, i5, v4, i4)) { float tv = v4; int32_t ti = i4; v4 = v5; i4 = i5; v5 = tv; i5 = ti; }
    if (better(v4, i4, v3, i3)) { float tv = v3; int32_t ti = i3; v3 = v4; i3 = i4; v4 = tv; i4 = ti; }
    if (better(v3, i3, v2, i2)) { float tv = v2; int32_t ti = i2; v2 = v3; i2 = i3; v3 = tv; i3 = ti; }
    if (better(v2, i2, v1, i1)) { float tv = v1; int32_t ti = i1; v1 = v2; i1 = i2; v2 = tv; i2 = ti; }
    if (better(v1, i1, v0, i0)) { float tv = v0; int32_t ti = i0; v0 = v1; i0 = i1; v1 = tv; i1 = ti; }
}

__global__ void __launch_bounds__(256) collect_topk_kernel(const ChunkRowOut* __restrict__ chunk_out,
                                                           const HotChunkExtra* __restrict__ hot_out,
                                                           const int32_t* __restrict__ picks,
                                                           int n_chunks, int n_vocab,
                                                           RowCandState* __restrict__ state) {
    bk::pdl_wait();
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const ChunkRowOut* row_chunks = chunk_out + (size_t) r * (size_t) n_chunks;

    float lmx = -INFINITY;
    for (int c = tid; c < n_chunks; c += 256) lmx = fmaxf(lmx, row_chunks[c].max_v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmx = fmaxf(lmx, __shfl_xor_sync(0xffffffffu, lmx, o));
    __shared__ float sm_f[8];
    if (lane == 0) sm_f[warp] = lmx;
    __syncthreads();
    if (warp == 0) {
        float w = lane < 8 ? sm_f[lane] : -INFINITY;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (lane == 0) sm_f[0] = w;
    }
    __syncthreads();
    const double M = (double) sm_f[0];

    double lse = 0.0;
    if (M > -1e20) {
        for (int c = tid; c < n_chunks; c += 256) {
            const float cm = row_chunks[c].max_v;
            const float cs = row_chunks[c].sum_e;
            if (cm > -INFINITY && cs > 0.f) lse += (double) cs * exp((double) cm - M);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lse += __shfl_xor_sync(0xffffffffu, lse, o);
    __shared__ double sm_d[8];
    if (lane == 0) sm_d[warp] = lse;
    __syncthreads();
    if (warp == 0) {
        double w = lane < 8 ? sm_d[lane] : 0.0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
        if (lane == 0) { state[r].max_v = M; state[r].sum_e = w; }
    }

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY, v4 = -INFINITY, v5 = -INFINITY;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1, i4 = -1, i5 = -1;
    const int total_cand = n_chunks * kChunkTop;
    for (int idx = tid; idx < total_cand; idx += 256) {
        const int c = idx / kChunkTop;
        // Rotate per-chunk rank across stride iterations so k=0 entries spread evenly across all 256 threads.
        const int k = ((idx - c * kChunkTop) + (c >> 5)) & (kChunkTop - 1);
        const ChunkRowOut& ch = row_chunks[c];
        const int32_t si = ch.id[k];
        if (si >= 0) insert_top6(ch.score[k], si, v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5);
    }
    const int n_hot = min(n_chunks, kHotChunks);
    const int hot_cand = n_hot * kChunkTop;
    const HotChunkExtra* row_hot = hot_out + (size_t) r * (size_t) kHotChunks;
    for (int idx = tid; idx < hot_cand; idx += 256) {
        const int c = idx / kChunkTop;
        const int k = idx - c * kChunkTop;
        const int32_t si = row_hot[c].id[k];
        if (si >= 0) insert_top6(row_hot[c].score[k], si, v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5);
    }

    __shared__ float sm_bm[8];
    __shared__ int32_t sm_bi[8];
    for (int out_k = 0; out_k < kRescoreK; ++out_k) {
        float bm = v0;
        int32_t bi = i0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
        }
        if (lane == 0) { sm_bm[warp] = bm; sm_bi[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wm = lane < 8 ? sm_bm[lane] : -INFINITY;
            int32_t wi = lane < 8 ? sm_bi[lane] : -1;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, wm, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (om > wm || (om == wm && oi < wi)) { wm = om; wi = oi; }
            }
            if (lane == 0) {
                sm_bm[0] = wm;
                sm_bi[0] = wi;
                state[r].id[out_k] = wi;
                state[r].approx[out_k] = wm;
            }
        }
        __syncthreads();
        const int32_t winner = sm_bi[0];
        if (i0 == winner && winner >= 0) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = v4; i3 = i4;
            v4 = v5; i4 = i5;
            v5 = -INFINITY; i5 = -1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int32_t pk = picks ? picks[r] : -1;
        state[r].id[kRescoreK] = (pk >= 0 && pk < n_vocab) ? pk : -1;
        state[r].approx[kRescoreK] = -INFINITY;
    }
    bk::pdl_launch_dependents();
}

// Hardware Blackwell cvt.rn.f16x2.e2m1x2 exact NVFP4 rescore: ZERO stack spill!
__global__ void __launch_bounds__(128) rescore_nvfp4_kernel(const uint8_t* __restrict__ head_codes,
                                                            const uint8_t* __restrict__ head_scales,
                                                            const float* __restrict__ head_gscale,
                                                            const __nv_bfloat16* __restrict__ x_bf16,
                                                            int K, RowCandState* __restrict__ state) {
    bk::pdl_wait();
    const int c = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t tok = state[r].id[c];
    if (tok < 0) {
        if (tid == 0) state[r].exact[c] = -INFINITY;
        bk::pdl_launch_dependents();
        return;
    }
    const int ng = K >> 4;
    const uint8_t* row_codes = head_codes + (size_t) tok * (size_t) (K >> 1);
    const uint32_t* xr2 = reinterpret_cast<const uint32_t*>(x_bf16 + (size_t) r * (size_t) K);

    float acc = 0.f;
    for (int g = tid; g < ng; g += 128) {
        const float sc = ue4m3_f32(__ldg(head_scales + nv4::scale_index(tok, g, K)));
        const uint2 c8 = __ldg(reinterpret_cast<const uint2*>(row_codes + g * 8));
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xr2 + g * 8));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xr2 + g * 8 + 4));

        auto dot_pair = [](uint8_t byte, uint32_t xbf2, float s) -> float {
            const float2 w = e2m1x2_f32(byte);
            const __nv_bfloat162 xb = *reinterpret_cast<const __nv_bfloat162*>(&xbf2);
            const float2 xf = __bfloat1622float2(xb);
            return fmaf(w.y, xf.y, fmaf(w.x, xf.x, s));
        };
        float s = 0.f;
        s = dot_pair((uint8_t) (c8.x),       x0.x, s);
        s = dot_pair((uint8_t) (c8.x >> 8),  x0.y, s);
        s = dot_pair((uint8_t) (c8.x >> 16), x0.z, s);
        s = dot_pair((uint8_t) (c8.x >> 24), x0.w, s);
        s = dot_pair((uint8_t) (c8.y),       x1.x, s);
        s = dot_pair((uint8_t) (c8.y >> 8),  x1.y, s);
        s = dot_pair((uint8_t) (c8.y >> 16), x1.z, s);
        s = dot_pair((uint8_t) (c8.y >> 24), x1.w, s);
        acc = fmaf(s, sc, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[4];
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (red[0] + red[1] + red[2] + red[3]) * (*head_gscale);
        state[r].exact[c] = tot;
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) fill_neg_inf_kernel(float* __restrict__ out, int n_vocab) {
    bk::pdl_wait();
    const int r = (int) blockIdx.y;
    float* row = out + (size_t) r * (size_t) n_vocab;
    const float neg_inf = -INFINITY;
    if ((n_vocab & 3) == 0 && (((uintptr_t) row) & 15) == 0) {
        const float4 v4 = make_float4(neg_inf, neg_inf, neg_inf, neg_inf);
        const int n4 = n_vocab >> 2;
        for (int i = (int) blockIdx.x * 256 + (int) threadIdx.x; i < n4; i += (int) gridDim.x * 256)
            reinterpret_cast<float4*>(row)[i] = v4;
    } else {
        for (int i = (int) blockIdx.x * 256 + (int) threadIdx.x; i < n_vocab; i += (int) gridDim.x * 256)
            row[i] = neg_inf;
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) rescore_nvfp4_verify_kernel(const uint8_t* __restrict__ head_codes,
                                                                   const uint8_t* __restrict__ head_scales,
                                                                   const float* __restrict__ head_gscale,
                                                                   const __nv_bfloat16* __restrict__ x_bf16,
                                                                   int K, int n_vocab, float out_mult, float softcap,
                                                                   RowCandState* __restrict__ state,
                                                                   float* __restrict__ out_logits) {
    bk::pdl_wait();
    const int c = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t tok = state[r].id[c];
    if (tok < 0 || tok >= n_vocab) {
        if (tid == 0) state[r].exact[c] = -INFINITY;
        bk::pdl_launch_dependents();
        return;
    }
    const int ng = K >> 4;
    const uint8_t* row_codes = head_codes + (size_t) tok * (size_t) (K >> 1);
    const uint32_t* xr2 = reinterpret_cast<const uint32_t*>(x_bf16 + (size_t) r * (size_t) K);

    float acc = 0.f;
    for (int g = tid; g < ng; g += 128) {
        const float sc = ue4m3_f32(__ldg(head_scales + nv4::scale_index(tok, g, K)));
        const uint2 c8 = __ldg(reinterpret_cast<const uint2*>(row_codes + g * 8));
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xr2 + g * 8));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xr2 + g * 8 + 4));

        auto dot_pair = [](uint8_t byte, uint32_t xbf2, float s) -> float {
            const float2 w = e2m1x2_f32(byte);
            const __nv_bfloat162 xb = *reinterpret_cast<const __nv_bfloat162*>(&xbf2);
            const float2 xf = __bfloat1622float2(xb);
            return fmaf(w.y, xf.y, fmaf(w.x, xf.x, s));
        };
        float s = 0.f;
        s = dot_pair((uint8_t) (c8.x),       x0.x, s);
        s = dot_pair((uint8_t) (c8.x >> 8),  x0.y, s);
        s = dot_pair((uint8_t) (c8.x >> 16), x0.z, s);
        s = dot_pair((uint8_t) (c8.x >> 24), x0.w, s);
        s = dot_pair((uint8_t) (c8.y),       x1.x, s);
        s = dot_pair((uint8_t) (c8.y >> 8),  x1.y, s);
        s = dot_pair((uint8_t) (c8.y >> 16), x1.z, s);
        s = dot_pair((uint8_t) (c8.y >> 24), x1.w, s);
        acc = fmaf(s, sc, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[4];
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (red[0] + red[1] + red[2] + red[3]) * (*head_gscale);
        const float val = softcap > 0.f ? softcap * tanhf(tot * out_mult * (1.0f / softcap)) : tot * out_mult;
        state[r].exact[c] = val;
        if (out_logits) out_logits[(size_t) r * (size_t) n_vocab + (size_t) tok] = val;
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) verify_argmax_kernel(const RowCandState* __restrict__ state,
                                                            int32_t* __restrict__ out_greedy) {
    bk::pdl_wait();
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const RowCandState& st = state[r];
    int32_t bi = st.id[tid];
    float bm = bi >= 0 ? st.exact[tid] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (om > bm || (om == bm && oi >= 0 && (bi < 0 || oi < bi))) { bm = om; bi = oi; }
    }
    __shared__ float sm_f[4];
    __shared__ int32_t sm_i[4];
    if (lane == 0) { sm_f[warp] = bm; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float wm = sm_f[0];
        int32_t wi = sm_i[0];
        for (int w = 1; w < 4; ++w) {
            if (sm_f[w] > wm || (sm_f[w] == wm && sm_i[w] >= 0 && (wi < 0 || sm_i[w] < wi))) {
                wm = sm_f[w];
                wi = sm_i[w];
            }
        }
        out_greedy[r] = wi >= 0 ? wi : 0;
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) finalize_logprobs_kernel(const RowCandState* __restrict__ state,
                                                                int top_k, float* __restrict__ out_lp) {
    bk::pdl_wait();
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const RowCandState& st = state[r];

    const int32_t my_id = st.id[tid];
    float my_ex = my_id >= 0 ? st.exact[tid] : -INFINITY;
    const float my_ap = my_id >= 0 ? st.approx[tid] : -INFINITY;

    float emx = my_ex;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) emx = fmaxf(emx, __shfl_xor_sync(0xffffffffu, emx, o));
    __shared__ float sm_f[4];
    __shared__ int32_t sm_i[4];
    if (lane == 0) sm_f[warp] = emx;
    __syncthreads();
    const int32_t pk_id = st.id[kRescoreK];
    const float pk_ex = pk_id >= 0 ? st.exact[kRescoreK] : -INFINITY;
    const double M = fmax(fmax(st.max_v, (double) pk_ex),
                          (double) fmaxf(fmaxf(sm_f[0], sm_f[1]), fmaxf(sm_f[2], sm_f[3])));
    const int in_top = (pk_id >= 0 && my_id == pk_id) ? 1 : 0;
    const unsigned in_top_w = __ballot_sync(0xffffffffu, in_top != 0);
    __syncthreads();
    if (lane == 0) sm_i[warp] = in_top_w != 0u ? 1 : 0;
    __syncthreads();
    const bool pk_missing = pk_id >= 0 && (sm_i[0] | sm_i[1] | sm_i[2] | sm_i[3]) == 0;
    __syncthreads();

    double delta = 0.0;
    if (my_id >= 0 && M > -1e20) {
        const double de = my_ex > -INFINITY ? exp((double) my_ex - M) : 0.0;
        const double da = my_ap > -INFINITY ? exp((double) my_ap - M) : 0.0;
        delta = de - da;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) delta += __shfl_xor_sync(0xffffffffu, delta, o);
    __shared__ double sm_d[4];
    if (lane == 0) sm_d[warp] = delta;
    __syncthreads();
    if (tid == 0) {
        const double z_base = st.sum_e * exp(st.max_v - M);
        double z_corr = z_base + (sm_d[0] + sm_d[1] + sm_d[2] + sm_d[3]);
        if (pk_missing && pk_ex > -INFINITY && M > -1e20) z_corr += exp((double) pk_ex - M);
        const double z_use = z_corr > 1e-30 ? z_corr : fmax(z_base, 1e-30);
        sm_d[0] = M + log(z_use);
    }
    __syncthreads();
    const double lse = sm_d[0];

    float* row_out = out_lp + (size_t) r * (size_t) bk::kLogprobStride;
    if (tid == 0) {
        row_out[0] = (pk_id >= 0 && pk_ex > -INFINITY) ? (float) ((double) pk_ex - lse) : -INFINITY;
        row_out[1] = (float) lse;
    }

    for (int k = 0; k < top_k; ++k) {
        float bm = my_ex;
        int32_t bi = my_id;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
        }
        if (lane == 0) { sm_f[warp] = bm; sm_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float wm = sm_f[0];
            int32_t wi = sm_i[0];
            for (int w = 1; w < 4; ++w) {
                if (sm_f[w] > wm || (sm_f[w] == wm && sm_i[w] < wi)) { wm = sm_f[w]; wi = sm_i[w]; }
            }
            sm_i[0] = wi;
            const int32_t id_out = wm > -INFINITY ? wi : -1;
            row_out[2 + 2 * k] = __int_as_float(id_out);
            row_out[3 + 2 * k] = wm > -INFINITY ? (float) ((double) wm - lse) : -INFINITY;
        }
        __syncthreads();
        if (my_id == sm_i[0] && sm_i[0] >= 0) my_ex = -INFINITY;
        __syncthreads();
    }
    bk::pdl_launch_dependents();
}

}  // namespace

bool nvfp4_head_screen_supported(int64_t K, int64_t V_pad) noexcept {
    return K > 0 && (K % 128 == 0) && V_pad > 0 && (V_pad % 128 == 0);
}

size_t nvfp4_head_screen_bytes(int64_t V_pad, int64_t K) noexcept {
    const size_t code_bytes = (size_t) V_pad * (size_t) K / 4u;
    const size_t scale_bytes = (size_t) V_pad * (size_t) (K / 128) * 2u;
    return code_bytes + scale_bytes;
}

size_t nvfp4_head_screen_scratch_bytes(int max_rows, int64_t V_pad, int64_t K) noexcept {
    const size_t nb = (size_t) (K / 128);
    const size_t n_chunks = (size_t) (V_pad / kChunkRows);
    const size_t xb_bytes = ((nb * 4u * 2u * 32u * sizeof(uint2) + 255u) & ~255u);
    const size_t xsc_bytes = ((nb * 16u * sizeof(float) + 255u) & ~255u);
    const size_t chunk_bytes = (((size_t) kTileT * n_chunks * sizeof(ChunkRowOut) + 255u) & ~255u);
    const size_t hot_bytes = (((size_t) kTileT * (size_t) kHotChunks * sizeof(HotChunkExtra) + 255u) & ~255u);
    const size_t state_bytes = (((size_t) kTileT * sizeof(RowCandState) + 255u) & ~255u);
    (void) max_rows;
    return xb_bytes + 2u * xsc_bytes + chunk_bytes + hot_bytes + state_bytes;
}

void nvfp4_head_screen_pack(const void* head_planes, const float* head_scale, int64_t V_pad, int64_t K,
                            void* screen_buf, Nvfp4HeadScreen& out, void* stream) {
    if (!nvfp4_head_screen_supported(K, V_pad))
        throw std::invalid_argument("nvfp4_head_screen_pack: unsupported shape");
    const size_t code_bytes = (size_t) V_pad * (size_t) K / 4u;
    out.codes = static_cast<uint8_t*>(screen_buf);
    out.scales = reinterpret_cast<uint16_t*>(out.codes + code_bytes);
    out.V_pad = V_pad;
    out.K = K;
    const uint8_t* h_codes = static_cast<const uint8_t*>(head_planes);
    const uint8_t* h_scales = h_codes + nv4::scale_offset(V_pad, K);
    const dim3 grd((unsigned) (V_pad / 16), (unsigned) (K / 128));
    pack_2bit_per128_kernel<<<grd, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        h_codes, h_scales, head_scale, V_pad, (int) K,
        reinterpret_cast<uint4*>(out.codes), reinterpret_cast<uint32_t*>(out.scales));
    check("pack");
}

void nvfp4_head_screen_logprobs(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                                const void* x_bf16, int n_rows, int n_vocab, const int32_t* picks, int top_k,
                                float* out_lp, void* scratch, void* stream) {
    if (n_rows <= 0) return;
    if (top_k < 1 || top_k > bk::kLogprobMaxTop)
        throw std::invalid_argument("nvfp4_head_screen_logprobs: bad top_k");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int K = (int) screen.K;
    const size_t nb = (size_t) (K / 128);
    const int n_chunks = (int) (screen.V_pad / kChunkRows);

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t xb_bytes = ((nb * 4u * 2u * 32u * sizeof(uint2) + 255u) & ~255u);
    const size_t xsc_bytes = ((nb * 16u * sizeof(float) + 255u) & ~255u);
    const size_t chunk_bytes = (((size_t) kTileT * (size_t) n_chunks * sizeof(ChunkRowOut) + 255u) & ~255u);
    const size_t hot_bytes = (((size_t) kTileT * (size_t) kHotChunks * sizeof(HotChunkExtra) + 255u) & ~255u);

    uint2* x_b = reinterpret_cast<uint2*>(base);
    float* x_sc = reinterpret_cast<float*>(base + xb_bytes);
    float* x_bias = reinterpret_cast<float*>(base + xb_bytes + xsc_bytes);
    ChunkRowOut* chunk_out = reinterpret_cast<ChunkRowOut*>(base + xb_bytes + 2u * xsc_bytes);
    HotChunkExtra* hot_out = reinterpret_cast<HotChunkExtra*>(base + xb_bytes + 2u * xsc_bytes + chunk_bytes);
    RowCandState* state = reinterpret_cast<RowCandState*>(base + xb_bytes + 2u * xsc_bytes + chunk_bytes + hot_bytes);

    const uint8_t* h_codes = static_cast<const uint8_t*>(head_planes);
    const uint8_t* h_scales = h_codes + nv4::scale_offset(screen.V_pad, screen.K);

    for (int r0 = 0; r0 < n_rows; r0 += kTileT) {
        const int nr = std::min(kTileT, n_rows - r0);
        const __nv_bfloat16* xr = static_cast<const __nv_bfloat16*>(x_bf16) + (size_t) r0 * (size_t) K;
        const int32_t* pr = picks ? picks + r0 : nullptr;
        float* lpr = out_lp + (size_t) r0 * (size_t) bk::kLogprobStride;

        bk::launch_pdl(quant_act_i8_kernel, dim3((unsigned) nb), dim3(128), 0, st, xr, nr, K, x_b, x_sc, x_bias);
        bk::launch_pdl(screen_score_mma_kernel, dim3((unsigned) n_chunks), dim3(256), 0, st,
                       reinterpret_cast<const uint4*>(screen.codes), reinterpret_cast<const uint32_t*>(screen.scales),
                       x_b, x_sc, x_bias, nr, n_vocab, K, chunk_out, hot_out);
        bk::launch_pdl(collect_topk_kernel, dim3((unsigned) nr), dim3(256), 0, st, chunk_out, hot_out, pr, n_chunks, n_vocab, state);
        bk::launch_pdl(rescore_nvfp4_kernel, dim3((unsigned) (kRescoreK + 1), (unsigned) nr), dim3(128), 0, st,
                       h_codes, h_scales, head_scale, xr, K, state);
        bk::launch_pdl(finalize_logprobs_kernel, dim3((unsigned) nr), dim3(128), 0, st, state, top_k, lpr);
    }
    check("logprobs");
}

void nvfp4_head_screen_verify(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                              const void* x_bf16, int n_rows, int n_vocab, float out_mult, float softcap,
                              float* out_logits, void* scratch, void* stream, int32_t* out_greedy) {
    if (n_rows <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int K = (int) screen.K;
    const size_t nb = (size_t) (K / 128);
    const int n_chunks = (int) (screen.V_pad / kChunkRows);

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t xb_bytes = ((nb * 4u * 2u * 32u * sizeof(uint2) + 255u) & ~255u);
    const size_t xsc_bytes = ((nb * 16u * sizeof(float) + 255u) & ~255u);
    const size_t chunk_bytes = (((size_t) kTileT * (size_t) n_chunks * sizeof(ChunkRowOut) + 255u) & ~255u);
    const size_t hot_bytes = (((size_t) kTileT * (size_t) kHotChunks * sizeof(HotChunkExtra) + 255u) & ~255u);

    uint2* x_b = reinterpret_cast<uint2*>(base);
    float* x_sc = reinterpret_cast<float*>(base + xb_bytes);
    float* x_bias = reinterpret_cast<float*>(base + xb_bytes + xsc_bytes);
    ChunkRowOut* chunk_out = reinterpret_cast<ChunkRowOut*>(base + xb_bytes + 2u * xsc_bytes);
    HotChunkExtra* hot_out = reinterpret_cast<HotChunkExtra*>(base + xb_bytes + 2u * xsc_bytes + chunk_bytes);
    RowCandState* state = reinterpret_cast<RowCandState*>(base + xb_bytes + 2u * xsc_bytes + chunk_bytes + hot_bytes);

    const uint8_t* h_codes = static_cast<const uint8_t*>(head_planes);
    const uint8_t* h_scales = h_codes + nv4::scale_offset(screen.V_pad, screen.K);

    // Clear full [n_rows][n_vocab] output to -INFINITY only when materializing logits for non-greedy sampling.
    if (!out_greedy)
        bk::launch_pdl(fill_neg_inf_kernel, dim3(64, (unsigned) n_rows), dim3(256), 0, st, out_logits, n_vocab);

    for (int r0 = 0; r0 < n_rows; r0 += kTileT) {
        const int nr = std::min(kTileT, n_rows - r0);
        const __nv_bfloat16* xr = static_cast<const __nv_bfloat16*>(x_bf16) + (size_t) r0 * (size_t) K;
        float* lr = out_greedy ? nullptr : out_logits + (size_t) r0 * (size_t) n_vocab;

        bk::launch_pdl(quant_act_i8_kernel, dim3((unsigned) nb), dim3(128), 0, st, xr, nr, K, x_b, x_sc, x_bias);
        bk::launch_pdl(screen_score_mma_kernel, dim3((unsigned) n_chunks), dim3(256), 0, st,
                       reinterpret_cast<const uint4*>(screen.codes), reinterpret_cast<const uint32_t*>(screen.scales),
                       x_b, x_sc, x_bias, nr, n_vocab, K, chunk_out, hot_out);
        bk::launch_pdl(collect_topk_kernel, dim3((unsigned) nr), dim3(256), 0, st, chunk_out, hot_out,
                       (const int32_t*) nullptr, n_chunks, n_vocab, state);
        bk::launch_pdl(rescore_nvfp4_verify_kernel, dim3((unsigned) kRescoreK, (unsigned) nr), dim3(128), 0, st,
                       h_codes, h_scales, head_scale, xr, K, n_vocab, out_mult, softcap, state, lr);
        if (out_greedy)
            bk::launch_pdl(verify_argmax_kernel, dim3((unsigned) nr), dim3(128), 0, st, state, out_greedy + r0);
    }
    check("verify");
}

}  // namespace basalt::models::museglimmer
