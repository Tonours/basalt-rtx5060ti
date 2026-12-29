// src/models/mistral5/kernels/mx_head_screen.cu - 1-bit Hadamard verify head for MXFP8 lm_head (head_screen.hpp).
//
// Adapted from Muse Glimmer's one-bit screened head (617c1f95d, f34c079d4, 7d42816e3) for MXFP8 weights: exact 1-bit
// signs across K/256 slices (no parity loss), histogram cut keeping at least 512 and at most 1,024 candidates per row,
// and exact MXFP8 x Q8_1 candidate rescoring matching native_mxfp8_mmvq bit-for-bit.
#include "basalt/models/mistral5/head_screen.hpp"

#include "basalt/kernels/pdl.hpp"
#include "kernels/cuda/mx_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace mxmma = basalt::kernels::mxmma;

constexpr unsigned kAll = 0xffffffffu;
constexpr int kHad = 128;
constexpr int kSlice = 256;
constexpr int kTile = 16;
constexpr int kRows = 16;
constexpr int kThreads = 256;
constexpr int kMxBlock = 132;

constexpr int kBins = 256;
constexpr int kBinsPerUnit = 16;
constexpr int kTokenBits = 20;
constexpr int kApart = 64;
constexpr int kMeanRows = 512;

struct RowUnits {
    float inv;     // 1 / ||q||_2; NaN for inactive rows
    int32_t sum;   // sum(q)
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 head_screen ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float4 fwht128warp(float4 v, int lane) {
    const float a = v.x + v.y, c = v.x - v.y;
    const float d = v.z + v.w, e = v.z - v.w;
    float f[4] = {a + d, c + e, a - d, c - e};
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float z = __shfl_xor_sync(kAll, f[q], h);
            f[q] = (lane & h) ? (z - f[q]) : (f[q] + z);
        }
    }
    return make_float4(f[0] * 0.08838834764831845f, f[1] * 0.08838834764831845f,
                       f[2] * 0.08838834764831845f, f[3] * 0.08838834764831845f);
}

// ---- pack ----

template <int N_IN>
__global__ void __launch_bounds__(128) sum_rows_kernel(const uint8_t* __restrict__ head, int64_t rows,
                                                       double* __restrict__ sum) {
    constexpr int kGroups = N_IN / 32;
    constexpr int64_t kRowBytes = (int64_t) (N_IN / 128) * kMxBlock;
    const int g = (int) (blockIdx.y * 128 + threadIdx.x);
    if (g >= kGroups) return;
    const int64_t r0 = (int64_t) blockIdx.x * kMeanRows;
    const int64_t r1 = r0 + kMeanRows < rows ? r0 + kMeanRows : rows;
    double s[32] = {};
    const int blk_idx = g >> 2, sub = g & 3;
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* blk = head + r * kRowBytes + (size_t) blk_idx * kMxBlock;
        const float d = mxmma::ue8m0_f32(blk[sub]);
        const uint8_t* q = blk + 4 + 32 * sub;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[i] | ((uint32_t) q[i + 1] << 8));
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            s[i] += (double) (f.x * d);
            s[i + 1] += (double) (f.y * d);
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) atomicAdd(sum + g * 32 + i, s[i]);
}

template <int N_IN>
__global__ void __launch_bounds__(kThreads) pack_kernel(const uint8_t* __restrict__ head, const double* __restrict__ sum,
                                                        double per_row, uint32_t* __restrict__ out,
                                                        float* __restrict__ out_scale) {
    constexpr int kWarps = kThreads / 32;
    constexpr int kSlices = N_IN / kSlice;
    constexpr int64_t kRowBytes = (int64_t) (N_IN / 128) * kMxBlock;
    __shared__ uint8_t sgn[N_IN];
    __shared__ float part[kWarps];
    const int64_t tok = (int64_t) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint8_t* row = head + tok * kRowBytes;
    float gain = 0.f;
    for (int b = warp; b < N_IN / kHad; b += kWarps) {
        const int k = b * kHad + 4 * lane;
        const int sub = (k >> 5) & 3;
        const uint8_t* blk = row + (size_t) b * kMxBlock;
        const float d = mxmma::ue8m0_f32(blk[sub]);
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(blk + 4 + 32 * sub + (k & 31));
        const uint32_t h0 = mxmma::e4m3x2_half2(w4);
        const uint32_t h1 = mxmma::e4m3x2_half2(w4 >> 16);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const auto centred = [&](float w, int i) { return w * d - (float) (sum[k + i] * per_row); };
        const float4 h = fwht128warp(make_float4(centred(f0.x, 0), centred(f0.y, 1), centred(f1.x, 2), centred(f1.y, 3)), lane);
        sgn[k + 0] = h.x >= 0.f ? 1u : 0u;
        sgn[k + 1] = h.y >= 0.f ? 1u : 0u;
        sgn[k + 2] = h.z >= 0.f ? 1u : 0u;
        sgn[k + 3] = h.w >= 0.f ? 1u : 0u;
        gain += fabsf(h.x) + fabsf(h.y) + fabsf(h.z) + fabsf(h.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gain += __shfl_xor_sync(kAll, gain, o);
    if (lane == 0) part[warp] = gain;
    __syncthreads();
    for (int i = tid; i < kSlices * 8; i += kThreads) {
        const int slice = i >> 3, sub = i & 7;
        const uint8_t* base = sgn + slice * kSlice + 4 * sub;
        uint32_t bits = 0;
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const int s = j >> 2, b = j & 3;
            bits |= (uint32_t) base[32 * s + b] << (8 * b + s);
        }
        const size_t frag = ((size_t) (tok / kTile) * kSlices + slice) * 32 + (tok & 7) * 4 + (sub & 3);
        out[frag * 4 + ((sub >> 2) & 1) * 2 + ((tok >> 3) & 1)] = bits;
    }
    if (tid == 0) {
        float g = 0.f;
        for (int w = 0; w < kWarps; ++w) g += part[w];
        out_scale[tok] = g / (float) N_IN;
    }
}

__global__ void __launch_bounds__(kThreads) unit_scales_kernel(float* __restrict__ scales, int rows) {
    __shared__ double part[kThreads];
    const int tid = (int) threadIdx.x;
    double s = 0.0;
    for (int i = tid; i < rows; i += kThreads) s += (double) scales[i];
    part[tid] = s;
    __syncthreads();
    s = 0.0;
    for (int i = 0; i < kThreads; ++i) s += part[i];
    const float unit = s > 0.0 ? (float) ((double) rows / s) : 1.f;
    for (int i = tid; i < rows; i += kThreads) scales[i] *= unit;
}

// ---- verify pass ----
// Plain loads (no __restrict__, no __ldg) on buffers written by the previous PDL kernel keep loads below pdl_wait.

template <int N_IN>
__device__ void turn_row(const float* x, int n_rows, int r, uint32_t* __restrict__ frags,
                         RowUnits* __restrict__ units, uint32_t* __restrict__ bins, int32_t* __restrict__ kept) {
    constexpr int kWarps = kThreads / 32, kGroups = N_IN / kHad, kHeld = (kGroups + kWarps - 1) / kWarps;
    __shared__ float top[kWarps];
    __shared__ int32_t part[kWarps][2];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < kBins; i += kThreads) bins[r * kBins + i] = 0u;
    if (tid == 0) kept[r * kApart] = 0;
    if (r >= n_rows) {
        if (tid == 0) units[r] = {NAN, 0};
        return;
    }
    const float4* row = reinterpret_cast<const float4*>(x + (size_t) r * N_IN) + lane;
    float4 h[kHeld];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
        const int b = warp + i * kWarps;
        if (b >= kGroups) break;
        h[i] = fwht128warp(row[b * 32], lane);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(h[i].x), fabsf(h[i].y)), fmaxf(fabsf(h[i].z), fabsf(h[i].w))));
    }
    mx = __uint_as_float(__reduce_max_sync(kAll, __float_as_uint(mx)));
    if (lane == 0) top[warp] = mx;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWarps; ++w) mx = fmaxf(mx, top[w]);
    const float up = mx > 0.f ? 127.f / mx : 0.f;
    int32_t sum = 0, sq = 0;
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
        const int b = warp + i * kWarps;
        if (b >= kGroups) break;
        const float f[4] = {h[i].x, h[i].y, h[i].z, h[i].w};
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = max(-127, min(127, __float2int_rn(f[j] * up)));
            word |= (uint32_t) (q & 255) << 8 * j;
            sum += q;
            sq += q * q;
        }
        const int step = (b & 1) * 4 + (lane >> 3), at = (r & 7) * 4 + (lane & 3);
        frags[((((b >> 1) * 8 + step) * 2 + (r >> 3)) * 32 + at) * 2 + ((lane >> 2) & 1)] = word;
    }
    sum = __reduce_add_sync(kAll, sum);
    sq = __reduce_add_sync(kAll, sq);
    if (lane == 0) part[warp][0] = sum, part[warp][1] = sq;
    __syncthreads();
    if (tid == 0) {
        sum = sq = 0;
        for (int w = 0; w < kWarps; ++w) sum += part[w][0], sq += part[w][1];
        units[r] = {sq > 0 ? 1.f / sqrtf((float) sq) : 0.f, sum};
    }
}

__device__ __forceinline__ void mma_bits(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b;
    __trap();
#endif
}

template <int kEights>
__device__ __forceinline__ void add_slice(int32_t (&dot)[kEights][4], const uint4& w, const uint2* frag) {
    constexpr uint32_t kOnes = 0x01010101u;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint32_t a0 = w.x >> s & kOnes, a1 = w.y >> s & kOnes, a2 = w.z >> s & kOnes, a3 = w.w >> s & kOnes;
#pragma unroll
        for (int e = 0; e < kEights; ++e) mma_bits(dot[e], a0, a1, a2, a3, frag[(2 * s + e) * 32]);
    }
}

template <int N_IN, int kEights>
__device__ __forceinline__ void screen_tile(const uint4* __restrict__ codes, const float* __restrict__ scales,
                                            const uint2* frags, const RowUnits* units, int n_vocab, float floor, int tile,
                                            uint32_t* __restrict__ hits, int32_t* __restrict__ listed,
                                            uint32_t* __restrict__ bins) {
    constexpr int kSlices = N_IN / kSlice;
    const int lane = (int) (threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const uint4* w = codes + (size_t) tile * kSlices * 32 + lane;
    uint4 next = __ldg(w);
    int32_t dot[kEights][4] = {};
    frags += lane;
#pragma unroll
    for (int q = 0; q < kSlices; ++q) {
        const uint4 now = next;
        if (q + 1 < kSlices) next = __ldg(w + (q + 1) * 32);
        add_slice(dot, now, frags + q * 512);
    }
    const int tok = tile * kTile + g;
    const float scale[2] = {__ldg(scales + tok), __ldg(scales + tok + 8)};
    uint32_t hit[4 * kEights], who[4 * kEights];
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4 * kEights; ++i) {
        const int r = 8 * (i >> 2) + 2 * t + (i & 1), upper = i >> 1 & 1, v = tok + 8 * upper;
        const RowUnits u = units[r];
        const float z = (float) (2 * dot[i >> 2][i & 3] - u.sum) * (scale[upper] * u.inv) - floor;
        hit[i] = (uint32_t) r << 28 | (uint32_t) min((int) (z * (float) kBinsPerUnit), kBins - 1) << kTokenBits | (uint32_t) v;
        who[i] = __ballot_sync(kAll, z > 0.f && v < n_vocab);
        n += __popc(who[i]);
    }
    if (n == 0) return;
    int at = lane == 0 ? atomicAdd(listed, n) : 0;
    at = __shfl_sync(kAll, at, 0);
#pragma unroll
    for (int i = 0; i < 4 * kEights; ++i) {
        if (who[i] >> lane & 1u) {
            hits[at + __popc(who[i] & ((1u << lane) - 1u))] = hit[i];
            atomicAdd(bins + (hit[i] >> kTokenBits), 1u);
        }
        at += __popc(who[i]);
    }
}

__device__ void find_cuts(const uint32_t* bins, int* cut) {
    constexpr int kEach = kBins / 32, kReach = (int) (kHeadReach * kBinsPerUnit);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int r = warp; r < kRows; r += kThreads / 32) {
        const int last = kBins - 1 - lane * kEach;
        uint32_t n[kEach], sum = 0u;
        int best = -1, low = kBins, deep = kBins;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            n[i] = bins[r * kBins + last - i];
            sum += n[i];
            if (n[i] != 0u && best < 0) best = last - i;
        }
        uint32_t kept = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(kAll, kept, o);
            if (lane >= o) kept += v;
        }
        kept -= sum;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            if (kept < (uint32_t) kHeadLeast) deep = last - i;
            kept += n[i];
            if (kept <= (uint32_t) kHeadCandidates) low = last - i;
        }
        best = __reduce_max_sync(kAll, best);
        low = __reduce_min_sync(kAll, low);
        deep = __reduce_min_sync(kAll, deep);
        if (lane == 0) cut[r] = max(min(low, best), min(best - kReach, deep));
    }
}

__device__ void keep_hits(const uint32_t* hits, int listed, const int* cut, int block, int blocks, int32_t* __restrict__ kept,
                          int32_t* __restrict__ ids) {
    for (int i = block * kThreads + (int) threadIdx.x; i * 4 < listed; i += blocks * kThreads) {
        const uint4 four = reinterpret_cast<const uint4*>(hits)[i];
        const uint32_t h[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = (int) (h[j] >> 28);
            if (i * 4 + j >= listed || (int) (h[j] >> kTokenBits & (kBins - 1)) < cut[r]) continue;
            const int at = atomicAdd(kept + r * kApart, 1);
            if (at < kHeadCandidates) ids[r * kHeadCandidates + at] = (int32_t) (h[j] & ((1u << kTokenBits) - 1u));
        }
    }
}

/// Exact MXFP8 x Q8_1 dot product of row `tok` and column `x_u32` (one warp per candidate), matching native_mxfp8_mmvq's
/// 16-warp 2-accumulator 4-chain reduction order bit-for-bit.
template <int N_IN>
__device__ __forceinline__ float exact_mx8_product(const uint8_t* __restrict__ head, int64_t tok,
                                                   const uint32_t* __restrict__ x_u32) {
    constexpr int NB = N_IN / 32;
    constexpr int64_t RB = (int64_t) (N_IN / 128) * kMxBlock;
    const int lane = (int) (threadIdx.x & 31);
    const int wp = lane & 15, odd = lane >> 4;
    const uint8_t* wr = head + tok * RB;
    float acc = 0.f;
#pragma unroll
    for (int u = wp + 16 * odd; u < NB; u += 32) {
        const uint8_t* ba = wr + (u >> 2) * kMxBlock;
        const float dw = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
        const uint8_t* qa = ba + 4 + 32 * (u & 3);
        const uint32_t* xb = x_u32 + 9 * u;
        const float dx = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(xb))));
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(qa + 4 * k));
            const uint32_t q4 = __ldg(xb + 1 + k);
            const uint32_t h0 = mxmma::e4m3x2_half2(w4);
            const uint32_t h1 = mxmma::e4m3x2_half2(w4 >> 16);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            dot = __fmaf_rn(f0.x, (float) (int8_t) (q4 & 0xffu), dot);
            dot = __fmaf_rn(f0.y, (float) (int8_t) ((q4 >> 8) & 0xffu), dot);
            dot = __fmaf_rn(f1.x, (float) (int8_t) ((q4 >> 16) & 0xffu), dot);
            dot = __fmaf_rn(f1.y, (float) (int8_t) ((q4 >> 24) & 0xffu), dot);
        }
        acc = __fmaf_rn(__fmul_rn(dx, dw), dot, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(kAll, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(kAll, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(kAll, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(kAll, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(kAll, acc, 1));
    return acc;
}

template <int N_IN>
__device__ void score_candidates(const uint8_t* __restrict__ head, const uint32_t* __restrict__ x_u32, int n_rows,
                                 const int32_t* kept, int warp, int warps, const HeadCandidates& to) {
    constexpr int XWORDS = (N_IN / 32) * 9;
    const int lane = (int) (threadIdx.x & 31);
    const int mine = lane < n_rows ? min(kept[lane * kApart], kHeadCandidates) : 0;
    int end = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(kAll, end, o);
        if (lane >= o) end += v;
    }
    if (warp == 0 && lane < n_rows) to.n[lane] = mine;
    const int all = __shfl_sync(kAll, end, 31);
    for (int c = warp; c < all; c += warps) {
        const int r = __ffs(__ballot_sync(kAll, c < end)) - 1;
        const int at = r * kHeadCandidates + c - __shfl_sync(kAll, end - mine, r);
        const float y = exact_mx8_product<N_IN>(head, to.ids[at], x_u32 + (size_t) r * XWORDS);
        if (lane == 0) to.logits[at] = y;
    }
}

__device__ void greedy_pick(const HeadCandidates& in, int r, int32_t* __restrict__ out) {
    constexpr int kWarps = kThreads / 32, kHeld = kHeadCandidates / kThreads;
    __shared__ float top[kWarps];
    __shared__ uint32_t who[kWarps];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, n = in.n[r];
    const auto first = [](float& v, uint32_t& id, float ov, uint32_t oid) {
        if (ov > v || (ov == v && oid < id)) v = ov, id = oid;
    };
    float bv = -INFINITY;
    uint32_t bi = kAll;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int i = tid + j * kThreads;
        if (i < n) first(bv, bi, in.logits[r * kHeadCandidates + i], (uint32_t) in.ids[r * kHeadCandidates + i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) first(bv, bi, __shfl_xor_sync(kAll, bv, o), __shfl_xor_sync(kAll, bi, o));
    if (lane == 0) top[warp] = bv, who[warp] = bi;
    __syncthreads();
    if (tid == 0) {
        bv = -INFINITY;
        bi = kAll;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) first(bv, bi, top[w], who[w]);
        out[r] = bi == kAll ? 0 : (int32_t) bi;
    }
}

template <int N_IN>
__global__ void __launch_bounds__(kThreads) turn_kernel(const float* x, int n_rows, uint32_t* __restrict__ frags,
                                                        RowUnits* __restrict__ units, uint32_t* __restrict__ bins,
                                                        int32_t* __restrict__ listed, int32_t* __restrict__ kept) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    if (blockIdx.x == 0 && threadIdx.x == 0) *listed = 0;
    turn_row<N_IN>(x, n_rows, (int) blockIdx.x, frags, units, bins, kept);
}

template <int N_IN, int kEights>
__global__ void __launch_bounds__(kThreads, 2)
screen_kernel(const uint4* __restrict__ codes, const float* __restrict__ scales, const uint2* frags, const RowUnits* units,
              int n_vocab, float floor, uint32_t* __restrict__ hits, int32_t* __restrict__ listed,
              uint32_t* __restrict__ bins) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    screen_tile<N_IN, kEights>(codes, scales, frags, units, n_vocab, floor,
                               (int) (blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5)), hits, listed, bins);
}

__global__ void __launch_bounds__(kThreads) keep_kernel(const uint32_t* hits, const int32_t* listed, const uint32_t* bins,
                                                        int32_t* __restrict__ kept, int32_t* __restrict__ ids) {
    __shared__ int cut[kRows];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    find_cuts(bins, cut);
    __syncthreads();
    keep_hits(hits, *listed, cut, (int) blockIdx.x, (int) gridDim.x, kept, ids);
}

template <int N_IN>
__global__ void __launch_bounds__(kThreads) score_kernel(const uint8_t* __restrict__ head, const uint32_t* __restrict__ x_u32,
                                                         int n_rows, const int32_t* kept, const HeadCandidates to) {
    constexpr int kWarps = kThreads / 32;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    score_candidates<N_IN>(head, x_u32, n_rows, kept, (int) (blockIdx.x * kWarps + (threadIdx.x >> 5)),
                           (int) gridDim.x * kWarps, to);
}

__global__ void __launch_bounds__(kThreads) greedy_kernel(const HeadCandidates in, int32_t* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    greedy_pick(in, (int) blockIdx.x, out);
}

// ---- host dispatch ----

struct Work {
    uint32_t* frags;
    RowUnits* units;
    uint32_t* bins;
    int32_t* listed;
    int32_t* kept;
};

size_t lay_work(uint8_t* base, int K, Work* w) {
    size_t at = 0;
    const auto take = [&](auto*& p, size_t bytes) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
        at += (bytes + 255) & ~(size_t) 255;
    };
    take(w->frags, (size_t) kRows * (size_t) K);
    take(w->units, kRows * sizeof(RowUnits));
    take(w->bins, (size_t) kRows * kBins * 4);
    take(w->listed, 4);
    take(w->kept, (size_t) kRows * kApart * 4);
    return at;
}

float noise_floor(int n) {
    double lo = 0.0, hi = 8.0;
    for (int i = 0; i < 50; ++i) {
        const double z = 0.5 * (lo + hi);
        (0.5 * n * std::erfc(z / std::sqrt(2.0)) > 1.25 * kHeadCandidates ? lo : hi) = z;
    }
    return (float) lo;
}

template <int N_IN>
void pack_dispatch(const void* mxfp8_head, int64_t V, MxHeadScreen& out, cudaStream_t st) {
    double* sum = nullptr;
    if (cudaMalloc(&sum, N_IN * sizeof(double)) != cudaSuccess) check("pack malloc");
    cudaMemsetAsync(sum, 0, N_IN * sizeof(double), st);
    const dim3 blocks((unsigned) ((V + kMeanRows - 1) / kMeanRows), (N_IN / 32 + 127) / 128);
    sum_rows_kernel<N_IN><<<blocks, 128, 0, st>>>(static_cast<const uint8_t*>(mxfp8_head), V, sum);
    pack_kernel<N_IN><<<(unsigned) V, kThreads, 0, st>>>(static_cast<const uint8_t*>(mxfp8_head), sum, 1.0 / (double) V,
                                                         reinterpret_cast<uint32_t*>(out.codes), out.scales);
    unit_scales_kernel<<<1, kThreads, 0, st>>>(out.scales, (int) V);
    cudaStreamSynchronize(st);
    cudaFree(sum);
}

template <int N_IN>
void verify_pass(const MxHeadScreen& s, const void* mxfp8_head, const float* x_f32, const void* x_q8_1, int rows, int n_vocab,
                 const HeadCandidates& to, const Work& w, void* hits, cudaStream_t st, int32_t* out_greedy) {
    constexpr int kKeepBlocks = 64, kScoreBlocks = 512;
    uint32_t* list = static_cast<uint32_t*>(hits);
    bk::launch_pdl(turn_kernel<N_IN>, dim3(kRows), dim3(kThreads), 0, st, x_f32, rows, w.frags, w.units, w.bins, w.listed,
                   w.kept);
    bk::launch_pdl(rows > 8 ? screen_kernel<N_IN, 2> : screen_kernel<N_IN, 1>,
                   dim3((unsigned) (s.V / kTile / (kThreads / 32))), dim3(kThreads), 0, st,
                   reinterpret_cast<const uint4*>(s.codes), s.scales, reinterpret_cast<const uint2*>(w.frags), w.units,
                   n_vocab, noise_floor(n_vocab), list, w.listed, w.bins);
    bk::launch_pdl(keep_kernel, dim3(kKeepBlocks), dim3(kThreads), 0, st, list, w.listed, w.bins, w.kept, to.ids);
    bk::launch_pdl(score_kernel<N_IN>, dim3(kScoreBlocks), dim3(kThreads), 0, st, static_cast<const uint8_t*>(mxfp8_head),
                   static_cast<const uint32_t*>(x_q8_1), rows, w.kept, to);
    if (out_greedy) bk::launch_pdl(greedy_kernel, dim3((unsigned) rows), dim3(kThreads), 0, st, to, out_greedy);
}

constexpr bool supported_width(int K) noexcept { return K == 2048 || K == 3072 || K == 4096; }

}  // namespace

size_t mx_head_candidates_bytes(int rows) noexcept { return (size_t) rows * (8 * kHeadCandidates + 4); }
HeadCandidates mx_head_candidates(void* buf, int rows) noexcept {
    HeadCandidates c;
    c.ids = static_cast<int32_t*>(buf);
    c.logits = reinterpret_cast<float*>(c.ids + (size_t) rows * kHeadCandidates);
    c.n = c.ids + 2 * (size_t) rows * kHeadCandidates;
    return c;
}

bool mx_head_screen_supported(int K, int64_t V) noexcept {
    return supported_width(K) && V > 0 && V % 128 == 0 && V <= ((int64_t) 1 << kTokenBits);
}

size_t mx_head_screen_bytes(int K, int64_t V) noexcept {
    if (!mx_head_screen_supported(K, V)) return 0;
    return (size_t) V * ((size_t) (K / 8) + sizeof(float));
}

size_t mx_head_screen_scratch_bytes(int K) noexcept {
    Work w;
    return lay_work(nullptr, K, &w);
}

size_t mx_head_screen_hits_bytes(int64_t V) noexcept { return (size_t) V * kRows * sizeof(uint32_t); }

void mx_head_screen_pack(const void* mxfp8_head, int K, int64_t V, void* screen_buf, MxHeadScreen& out, void* stream) {
    if (!mx_head_screen_supported(K, V)) throw std::invalid_argument("mx_head_screen_pack: unsupported shape");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    out.codes = static_cast<uint8_t*>(screen_buf);
    out.scales = reinterpret_cast<float*>(out.codes + (size_t) V * (size_t) (K / 8));
    out.V = V;
    out.K = K;
    if (K == 2048) pack_dispatch<2048>(mxfp8_head, V, out, st);
    else if (K == 3072) pack_dispatch<3072>(mxfp8_head, V, out, st);
    else pack_dispatch<4096>(mxfp8_head, V, out, st);
    check("pack");
}

void mx_head_screen_verify(const MxHeadScreen& screen, const void* mxfp8_head, const float* x_f32, const void* x_q8_1,
                           int n_rows, int n_vocab, const HeadCandidates& out, void* scratch, void* hits, void* stream,
                           int32_t* out_greedy) {
    if (n_rows <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    Work w;
    lay_work(static_cast<uint8_t*>(scratch), screen.K, &w);
    const size_t q8_row_bytes = (size_t) (screen.K / 32) * 36;
    for (int r0 = 0; r0 < n_rows; r0 += kRows) {
        const int rows = std::min(kRows, n_rows - r0);
        const size_t at = (size_t) r0 * kHeadCandidates;
        const HeadCandidates to = {out.ids + at, out.logits + at, out.n + r0};
        const float* xr = x_f32 + (size_t) r0 * (size_t) screen.K;
        const uint8_t* xq = static_cast<const uint8_t*>(x_q8_1) + (size_t) r0 * q8_row_bytes;
        int32_t* gr = out_greedy ? out_greedy + r0 : nullptr;
        if (screen.K == 2048) verify_pass<2048>(screen, mxfp8_head, xr, xq, rows, n_vocab, to, w, hits, st, gr);
        else if (screen.K == 3072) verify_pass<3072>(screen, mxfp8_head, xr, xq, rows, n_vocab, to, w, hits, st, gr);
        else verify_pass<4096>(screen, mxfp8_head, xr, xq, rows, n_vocab, to, w, hits, st, gr);
    }
    check("verify");
}

}  // namespace basalt::models::mistral5
