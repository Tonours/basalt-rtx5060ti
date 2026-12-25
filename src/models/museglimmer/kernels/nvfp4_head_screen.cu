// src/models/museglimmer/kernels/nvfp4_head_screen.cu - the screened head (head_screen.hpp): the one-bit copy's pack, and a
// pass of up to 16 rows: their inputs turned, every token scored on the tensor cores, each row's candidates chosen by a
// cut in its histogram of scores, then scored with the exact weights.
#include "basalt/models/museglimmer/head_screen.hpp"
#include "stq_pair_common.cuh"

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

constexpr unsigned kAll = 0xffffffffu;
constexpr int kSlice = 256;                         // inputs of a slice
constexpr int kStored = 20, kChecks = 6;            // slices in the copy, and those rebuilt from them
constexpr int kInputs = (kStored + kChecks) * kSlice;
constexpr int kTile = 16;                           // tokens of a tile
constexpr int kRows = 16;                           // rows of a pass
constexpr int kThreads = 256;

// The code: check p is the exclusive-or of the stored slices whose column has bit p. Input i of slices 0 .. 25 is one
// codeword, so each of the 256 is found alone.
__host__ __device__ constexpr int column(int slice) {
    constexpr uint8_t h[kStored + kChecks] = {45, 21, 46, 34, 56, 11, 44, 10, 49, 39, 63, 35, 57,
                                              6,  55, 52, 23, 17, 15, 18, 1,  2,  4,  8,  16, 32};
    return h[slice];
}
constexpr uint32_t check_slices(int p) {
    uint32_t m = 0;
    for (int q = 0; q < kStored; ++q) m |= (uint32_t) (column(q) >> p & 1) << q;
    return m;
}
template <int p>
constexpr uint32_t kCheckSlices = check_slices(p);

// The tokens whose exact scales the copy holds side by side. The head's own layout spreads a token's over as many tiles as
// it has groups of four, which costs a candidate more memory traffic than its codes; tokens are numbered from the common
// ones up, so the first ones are most of the candidates.
constexpr int64_t kBeside = 65536;

// A row's histogram: bins of 1 / kBinsPerUnit from the pass's floor up, the last one open.
constexpr int kBins = 256;
constexpr int kBinsPerUnit = 16;
// A token over the floor is one word: row << 28 | bin << 20 | token.
constexpr int kTokenBits = 20;
constexpr int kApart = 64;   // from one row's counter to the next: they are counted up from everywhere at once

struct RowUnits {
    float inv;     // 1 / the length of the row's int8 inputs; NaN: no such row
    int32_t sum;   // their sum
};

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

// ---- the pack ----

/// Rows [r0, r1) of input group g (16 inputs) added to `sum`: products of a few bits each, so the sums are exact in a
/// double whatever their order.
__device__ void add_rows(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int64_t r0, int64_t r1, int g,
                         double* __restrict__ sum) {
    double s[16] = {};
    for (int64_t r = r0; r < r1; ++r) {
        const float m = ue4m3_f32(scales[nv4::scale_index(r, g, kInputs)]);
        const uint2 c = *reinterpret_cast<const uint2*>(codes + r * (kInputs / 2) + g * 8);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float2 v = e2m1x2_f32((uint8_t) ((b < 4 ? c.x : c.y) >> 8 * (b & 3)));
            s[2 * b] += (double) (v.x * m);
            s[2 * b + 1] += (double) (v.y * m);
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) atomicAdd(sum + g * 16 + i, s[i]);
}

/// The nearest codeword to a slice position's values v[q * kSlice], q = 0 .. 25 (bit q: value q is taken as positive), by a
/// walk over the checks' running parities, two of the 64 a lane; `gain` <- the values times its signs, summed.
__device__ __forceinline__ uint32_t nearest_codeword(const float* __restrict__ v, float& gain) {
    const int lane = (int) (threadIdx.x & 31);
    float best[2] = {lane == 0 ? 0.f : -INFINITY, -INFINITY};
    uint32_t path[2] = {0u, 0u};
#pragma unroll
    for (int q = 0; q < kStored + kChecks; ++q) {
        const int far = column(q) >> 1, odd = column(q) & 1;
        const float x = v[q * kSlice];
        float from[2];
        uint32_t with[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            from[j] = __shfl_xor_sync(kAll, best[j ^ odd], far) + x;
            with[j] = __shfl_xor_sync(kAll, path[j ^ odd], far) | 1u << q;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float minus = best[j] - x;
            const bool plus = from[j] > minus;
            best[j] = plus ? from[j] : minus;
            path[j] = plus ? with[j] : path[j];
        }
    }
    gain = __shfl_sync(kAll, best[0], 0);
    return __shfl_sync(kAll, path[0], 0);
}

/// Token `tok` into the copy: its row centred and turned, its 256 codewords, their stored slices and its scale (the turned
/// values' mean along their signs); its exact scales where the copy holds them.
__device__ void pack_token(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                           const double* __restrict__ sum, double per_row, int64_t tok, uint32_t* __restrict__ out,
                           float* __restrict__ out_scale, uint8_t* __restrict__ out_exact) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float v[kInputs];
    __shared__ uint32_t word[kSlice];
    __shared__ float part[kWarps];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int b = warp; b < kInputs / stq_detail::kHad; b += kWarps) {
        const int k = b * stq_detail::kHad + 4 * lane;
        const uint8_t exact = scales[nv4::scale_index(tok, k >> 4, kInputs)];
        if (tok < kBeside && (lane & 3) == 0) out_exact[tok * (kInputs / 16) + (k >> 4)] = exact;
        const float m = ue4m3_f32(exact);
        const uint8_t* c = codes + tok * (kInputs / 2) + (k >> 1);
        const float2 a = e2m1x2_f32(c[0]), d = e2m1x2_f32(c[1]);
        const auto centred = [&](float w, int i) { return w * m - (float) (sum[k + i] * per_row); };
        const float4 h = make_float4(centred(a.x, 0), centred(a.y, 1), centred(d.x, 2), centred(d.y, 3));
        *reinterpret_cast<float4*>(v + k) = stq_detail::fwht128warp(h, lane);
    }
    __syncthreads();
    float gain = 0.f;
    for (int i = warp; i < kSlice; i += kWarps) {
        float g;
        const uint32_t w = nearest_codeword(v + i, g);
        if (lane == 0) word[i] = w;
        gain += g;
    }
    if (lane == 0) part[warp] = gain;
    __syncthreads();
    for (int i = tid; i < kStored * 8; i += kThreads) {   // word i: slice i / 8, inputs 32 s + 4 (i % 8) + b
        uint32_t bits = 0;
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const int s = j >> 2, b = j & 3;
            bits |= (word[32 * s + 4 * (i & 7) + b] >> (i >> 3) & 1u) << (8 * b + s);
        }
        const size_t frag = ((size_t) (tok / kTile) * kStored + (i >> 3)) * 32 + (tok & 7) * 4 + (i & 3);
        out[frag * 4 + ((i >> 2) & 1) * 2 + ((tok >> 3) & 1)] = bits;
    }
    if (tid == 0) {
        float g = 0.f;
        for (int w = 0; w < kWarps; ++w) g += part[w];
        out_scale[tok] = g / (float) kInputs;
    }
}

constexpr int kMeanRows = 512;   // rows a block sums

__global__ void __launch_bounds__(128) sum_rows_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                       int64_t rows, double* __restrict__ sum) {
    const int g = (int) (blockIdx.y * 128 + threadIdx.x);
    const int64_t r0 = (int64_t) blockIdx.x * kMeanRows;
    if (g < kInputs / 16) add_rows(codes, scales, r0, r0 + kMeanRows < rows ? r0 + kMeanRows : rows, g, sum);
}

__global__ void __launch_bounds__(kThreads) pack_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                        const double* __restrict__ sum, double per_row,
                                                        uint32_t* __restrict__ out, float* __restrict__ out_scale,
                                                        uint8_t* __restrict__ out_exact) {
    pack_token(codes, scales, sum, per_row, (int64_t) blockIdx.x, out, out_scale, out_exact);
}

/// One block: the scales in units of their mean.
__global__ void __launch_bounds__(kThreads) unit_scales_kernel(float* __restrict__ scales, int rows) {
    __shared__ double part[kThreads];
    const int tid = (int) threadIdx.x;
    double s = 0.0;
    for (int i = tid; i < rows; i += kThreads) s += (double) scales[i];
    part[tid] = s;
    __syncthreads();
    s = 0.0;
    for (int i = 0; i < kThreads; ++i) s += part[i];
    const float unit = (float) ((double) rows / s);
    for (int i = tid; i < rows; i += kThreads) scales[i] *= unit;
}

// ---- a pass ----
//
// Every kernel lets the next one start only after its own wait: two at most overlap, so no block of the pass before is left
// to bring a buffer's old lines back into a cache that the next kernel to read it found clean.

/// Row r's inputs turned, rounded to int8 with one scale and cut into the fragments the tensor cores read
/// ([slice][8 x 32 inputs][8 rows][32] uint2); its histogram and count at zero.
__device__ void turn_row(const uint16_t* __restrict__ x, int n_rows, int r, uint32_t* __restrict__ frags,
                         RowUnits* __restrict__ units, uint32_t* __restrict__ bins, int32_t* __restrict__ kept) {
    constexpr int kWarps = kThreads / 32, kGroups = kInputs / stq_detail::kHad, kHeld = (kGroups + kWarps - 1) / kWarps;
    __shared__ float top[kWarps];
    __shared__ int32_t part[kWarps][2];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < kBins; i += kThreads) bins[r * kBins + i] = 0u;
    if (tid == 0) kept[r * kApart] = 0;
    if (r >= n_rows) {
        if (tid == 0) units[r] = {NAN, 0};
        return;
    }
    const uint2* row = reinterpret_cast<const uint2*>(x + (size_t) r * kInputs) + lane;
    float4 h[kHeld];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
        const int b = warp + i * kWarps;
        if (b >= kGroups) break;
        const uint2 w = row[b * 32];
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        h[i] = stq_detail::fwht128warp(make_float4(a.x, a.y, d.x, d.y), lane);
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
        // input 128 b + 4 lane + j: its slice, 32 inputs of it, and the place among those 32 (stq's fragment order)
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
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}

/// A tile's slice against the rows' inputs of it: bit s of every byte is a fragment of 32 inputs.
template <int kEights>
__device__ __forceinline__ void add_slice(int32_t (&dot)[kEights][4], const uint4& w, const uint2* __restrict__ frag) {
    constexpr uint32_t kOnes = 0x01010101u;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint32_t a0 = w.x >> s & kOnes, a1 = w.y >> s & kOnes, a2 = w.z >> s & kOnes, a3 = w.w >> s & kOnes;
#pragma unroll
        for (int e = 0; e < kEights; ++e) mma_bits(dot[e], a0, a1, a2, a3, __ldg(frag + (2 * s + e) * 32));
    }
}

template <int p>
__device__ __forceinline__ void fold_checks(uint4 (&check)[kChecks], const uint4& w, int slice) {
    if constexpr (p < kChecks) {
        if (kCheckSlices<p> >> slice & 1u) check[p].x ^= w.x, check[p].y ^= w.y, check[p].z ^= w.z, check[p].w ^= w.w;
        fold_checks<p + 1>(check, w, slice);
    }
}

/// One warp: a tile's tokens against every row (`kEights` times 8). The scores over the floor go to the pass's list and
/// their bins into the rows' histograms.
template <int kEights>
__device__ __forceinline__ void screen_tile(const uint4* __restrict__ codes, const float* __restrict__ scales,
                                            const uint2* __restrict__ frags, const RowUnits* __restrict__ units, int n_vocab,
                                            float floor, int tile, uint32_t* __restrict__ hits, int32_t* __restrict__ listed,
                                            uint32_t* __restrict__ bins) {
    const int lane = (int) (threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const uint4* w = codes + (size_t) tile * kStored * 32 + lane;
    uint4 next = __ldg(w);
    int32_t dot[kEights][4] = {};
    uint4 check[kChecks] = {};
    frags += lane;
#pragma unroll
    for (int q = 0; q < kStored; ++q) {
        const uint4 now = next;
        if (q + 1 < kStored) next = __ldg(w + (q + 1) * 32);
        add_slice(dot, now, frags + q * 512);
        fold_checks<0>(check, now, q);
    }
#pragma unroll
    for (int p = 0; p < kChecks; ++p) add_slice(dot, check[p], frags + (kStored + p) * 512);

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

/// Every row's cut: its lowest bin kept, within kHeadReach of its best one or needed for kHeadLeast tokens, and with no more
/// than kHeadCandidates in the kept bins together (the best bin always stays).
__device__ void find_cuts(const uint32_t* __restrict__ bins, int* cut) {
    constexpr int kEach = kBins / 32, kReach = (int) (kHeadReach * kBinsPerUnit);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int r = warp; r < kRows; r += kThreads / 32) {
        const int last = kBins - 1 - lane * kEach;   // the lanes walk down from the last bin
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

/// The block's share of the list: the tokens over their row's cut into the rows' candidates.
__device__ void keep_hits(const uint32_t* __restrict__ hits, int listed, const int* cut, int block, int blocks,
                          int32_t* __restrict__ kept, int32_t* __restrict__ ids) {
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

/// The product of the head's row `tok` and a row's inputs, less the matrix's scale. One warp adds in the order of the
/// 128-thread block that defines it (a thread's groups in turn, warps by butterfly, then their four sums), a lane standing
/// for four of its threads.
__device__ __forceinline__ float exact_product(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                               const uint8_t* __restrict__ beside, int64_t tok, const uint16_t* __restrict__ x) {
    constexpr int kEach = kInputs / 16 / 32;
    const int lane = (int) (threadIdx.x & 31);
    uint2 w[kEach];
    float m[kEach], acc[4] = {};
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const int g = lane + 32 * i;
        w[i] = __ldg(reinterpret_cast<const uint2*>(codes + tok * (kInputs / 2)) + g);
        m[i] = ue4m3_f32(__ldg(tok < kBeside ? beside + tok * (kInputs / 16) + g : scales + nv4::scale_index(tok, g, kInputs)));
    }
    const auto add_pair = [](float s, uint32_t byte, uint32_t x2) {
        const float2 v = e2m1x2_f32((uint8_t) byte);
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2));
        return fmaf(v.y, f.y, fmaf(v.x, f.x, s));
    };
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const uint4* xg = reinterpret_cast<const uint4*>(x) + 2 * (lane + 32 * i);
        const uint4 a = __ldg(xg), b = __ldg(xg + 1);
        float s = add_pair(0.f, w[i].x, a.x);
        s = add_pair(s, w[i].x >> 8, a.y);
        s = add_pair(s, w[i].x >> 16, a.z);
        s = add_pair(s, w[i].x >> 24, a.w);
        s = add_pair(s, w[i].y, b.x);
        s = add_pair(s, w[i].y >> 8, b.y);
        s = add_pair(s, w[i].y >> 16, b.z);
        s = add_pair(s, w[i].y >> 24, b.w);
        acc[i & 3] = fmaf(s, m[i], acc[i & 3]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += __shfl_xor_sync(kAll, acc[j], o);
    return acc[0] + acc[1] + acc[2] + acc[3];
}

/// Warp `warp` of `warps`: every warps-th candidate of the pass (the rows' lists end to end) scored exactly. The first
/// warp also leaves the rows' counts.
__device__ void score_candidates(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                 const uint8_t* __restrict__ beside, float gscale, const uint16_t* __restrict__ x, int n_rows,
                                 float out_mult, float softcap, float cap_inv, const int32_t* __restrict__ kept, int warp,
                                 int warps, const HeadCandidates& to) {
    const int lane = (int) (threadIdx.x & 31);
    const int mine = lane < n_rows ? min(kept[lane * kApart], kHeadCandidates) : 0;   // row `lane`'s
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
        const float y = exact_product(codes, scales, beside, to.ids[at], x + (size_t) r * kInputs) * gscale;
        if (lane == 0) to.logits[at] = softcap > 0.f ? softcap * tanhf(y * out_mult * cap_inv) : y * out_mult;
    }
}

/// The `k` best of row r's candidates, best first (ties: the lowest token): thread 0 calls take(i, value, token), with
/// (-inf, -1) past the row's last.
template <class Take>
__device__ void best_candidates(const HeadCandidates& in, int r, int k, Take&& take) {
    constexpr int kWarps = kThreads / 32, kHeld = kHeadCandidates / kThreads;
    __shared__ float top[kWarps];
    __shared__ uint32_t who[kWarps];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, n = in.n[r];
    const auto first = [](float& v, uint32_t& id, float ov, uint32_t oid) {
        if (ov > v || (ov == v && oid < id)) v = ov, id = oid;
    };
    float v[kHeld];
    uint32_t id[kHeld];   // no token: the largest
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int i = tid + j * kThreads;
        v[j] = i < n ? in.logits[r * kHeadCandidates + i] : -INFINITY;
        id[j] = i < n ? (uint32_t) in.ids[r * kHeadCandidates + i] : kAll;
    }
    for (int i = 0; i < k; ++i) {
        float bv = v[0];
        uint32_t bi = id[0];
#pragma unroll
        for (int j = 1; j < kHeld; ++j) first(bv, bi, v[j], id[j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) first(bv, bi, __shfl_xor_sync(kAll, bv, o), __shfl_xor_sync(kAll, bi, o));
        if (lane == 0) top[warp] = bv, who[warp] = bi;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kWarps; ++w) first(bv, bi, top[w], who[w]);
        __syncthreads();
        if (tid == 0) take(i, bv, (int32_t) bi);
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (id[j] == bi) v[j] = -INFINITY, id[j] = kAll;
    }
}

__global__ void __launch_bounds__(kThreads) turn_kernel(const uint16_t* __restrict__ x, int n_rows, uint32_t* __restrict__ frags,
                                                        RowUnits* __restrict__ units, uint32_t* __restrict__ bins,
                                                        int32_t* __restrict__ listed, int32_t* __restrict__ kept) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    if (blockIdx.x == 0 && threadIdx.x == 0) *listed = 0;
    turn_row(x, n_rows, (int) blockIdx.x, frags, units, bins, kept);
}

template <int kEights>
__global__ void __launch_bounds__(kThreads, 2)
screen_kernel(const uint4* __restrict__ codes, const float* __restrict__ scales, const uint2* __restrict__ frags,
              const RowUnits* __restrict__ units, int n_vocab, float floor, uint32_t* __restrict__ hits,
              int32_t* __restrict__ listed, uint32_t* __restrict__ bins) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    screen_tile<kEights>(codes, scales, frags, units, n_vocab, floor, (int) (blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5)),
                         hits, listed, bins);
}

__global__ void __launch_bounds__(kThreads) keep_kernel(const uint32_t* __restrict__ hits, const int32_t* __restrict__ listed,
                                                        const uint32_t* __restrict__ bins, int32_t* __restrict__ kept,
                                                        int32_t* __restrict__ ids) {
    __shared__ int cut[kRows];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    find_cuts(bins, cut);
    __syncthreads();
    keep_hits(hits, *listed, cut, (int) blockIdx.x, (int) gridDim.x, kept, ids);
}

__global__ void __launch_bounds__(kThreads) score_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                         const uint8_t* __restrict__ beside, const float* __restrict__ gscale,
                                                         const uint16_t* __restrict__ x, int n_rows, float out_mult, float softcap,
                                                         float cap_inv, const int32_t* __restrict__ kept, const HeadCandidates to) {
    constexpr int kWarps = kThreads / 32;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    score_candidates(codes, scales, beside, *gscale, x, n_rows, out_mult, softcap, cap_inv, kept,
                     (int) (blockIdx.x * kWarps + (threadIdx.x >> 5)), (int) gridDim.x * kWarps, to);
}

__global__ void __launch_bounds__(kThreads) greedy_kernel(const HeadCandidates in, int32_t* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    best_candidates(in, (int) blockIdx.x, 1, [&](int, float, int32_t id) { out[blockIdx.x] = max(id, 0); });
}

__global__ void __launch_bounds__(kThreads) top_kernel(const HeadCandidates in, int k, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    float* pairs = out + (size_t) blockIdx.x * bk::kLogprobStride + 2;
    best_candidates(in, (int) blockIdx.x, k, [&](int i, float v, int32_t id) {
        pairs[2 * i] = __int_as_float(id);
        pairs[2 * i + 1] = v;
    });
}

// ---- the calls ----

// A pass's memory, in the caller's scratch.
struct Work {
    uint32_t* frags;      // the rows' inputs
    RowUnits* units;      // [kRows]
    uint32_t* bins;       // [kRows][kBins]
    int32_t* listed;      // tokens listed
    int32_t* kept;        // the rows' candidates, kApart apart
    HeadCandidates own;   // a drafter pass's
};
size_t lay_work(uint8_t* base, Work* w) {
    size_t at = 0;
    const auto take = [&](auto*& p, size_t bytes) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
        at += (bytes + 255) & ~(size_t) 255;
    };
    take(w->frags, (size_t) kRows * kInputs);
    take(w->units, kRows * sizeof(RowUnits));
    take(w->bins, (size_t) kRows * kBins * 4);
    take(w->listed, 4);
    take(w->kept, (size_t) kRows * kApart * 4);
    uint8_t* lists = nullptr;
    take(lists, nvfp4_head_candidates_bytes(kRows));
    w->own = nvfp4_head_candidates(lists, kRows);
    return at;
}

// The score that a quarter more than kHeadCandidates tokens of a vocabulary of n would reach if none had anything to do with
// the row: its candidates lie over it. Zero or more, so a row of zeros lists nothing.
float noise_floor(int n) {
    double lo = 0.0, hi = 8.0;
    for (int i = 0; i < 50; ++i) {
        const double z = 0.5 * (lo + hi);
        (0.5 * n * std::erfc(z / std::sqrt(2.0)) > 1.25 * kHeadCandidates ? lo : hi) = z;
    }
    return (float) lo;
}

struct Head {
    const uint8_t *codes, *scales;
    const float* gscale;
};
Head head_of(const Nvfp4HeadScreen& s, const void* planes, const float* gscale) {
    const uint8_t* codes = static_cast<const uint8_t*>(planes);
    return {codes, codes + nv4::scale_offset(s.V_pad, kInputs), gscale};
}

/// One pass: the candidates of `rows` <= kRows rows and their exact scores.
void screen_rows(const Nvfp4HeadScreen& s, const Head& head, const uint16_t* x, int rows, int n_vocab, float out_mult,
                 float softcap, const HeadCandidates& to, const Work& w, void* hits, cudaStream_t st) {
    constexpr int kKeepBlocks = 64, kScoreBlocks = 512;
    uint32_t* list = static_cast<uint32_t*>(hits);
    bk::launch_pdl(turn_kernel, dim3(kRows), dim3(kThreads), 0, st, x, rows, w.frags, w.units, w.bins, w.listed, w.kept);
    bk::launch_pdl(rows > 8 ? screen_kernel<2> : screen_kernel<1>, dim3((unsigned) (s.V_pad / kTile / (kThreads / 32))),
                   dim3(kThreads), 0, st, reinterpret_cast<const uint4*>(s.codes), s.scales,
                   reinterpret_cast<const uint2*>(w.frags), w.units, n_vocab, noise_floor(n_vocab), list, w.listed, w.bins);
    bk::launch_pdl(keep_kernel, dim3(kKeepBlocks), dim3(kThreads), 0, st, list, w.listed, w.bins, w.kept, to.ids);
    bk::launch_pdl(score_kernel, dim3(kScoreBlocks), dim3(kThreads), 0, st, head.codes, head.scales, s.exact, head.gscale, x,
                   rows, out_mult, softcap, 1.f / softcap, w.kept, to);
}

}  // namespace

size_t nvfp4_head_candidates_bytes(int rows) noexcept { return (size_t) rows * (8 * kHeadCandidates + 4); }
HeadCandidates nvfp4_head_candidates(void* buf, int rows) noexcept {
    HeadCandidates c;
    c.ids = static_cast<int32_t*>(buf);
    c.logits = reinterpret_cast<float*>(c.ids + (size_t) rows * kHeadCandidates);
    c.n = c.ids + 2 * (size_t) rows * kHeadCandidates;
    return c;
}

bool nvfp4_head_screen_supported(int64_t K, int64_t V_pad) noexcept {
    return K == kInputs && V_pad > 0 && V_pad % 128 == 0 && V_pad <= (int64_t) 1 << kTokenBits;
}
size_t nvfp4_head_screen_bytes(int64_t V_pad) noexcept {
    return (size_t) V_pad * (kStored * kSlice / 8 + sizeof(float)) + (size_t) std::min(V_pad, kBeside) * (kInputs / 16);
}
size_t nvfp4_head_screen_scratch_bytes() noexcept {
    Work w;
    return lay_work(nullptr, &w);
}
size_t nvfp4_head_screen_hits_bytes(int64_t V_pad) noexcept { return (size_t) V_pad * kRows * 4; }

void nvfp4_head_screen_pack(const void* head_planes, int64_t V_pad, void* screen_buf, Nvfp4HeadScreen& out, void* stream) {
    if (!nvfp4_head_screen_supported(kInputs, V_pad)) throw std::invalid_argument("nvfp4_head_screen_pack: unsupported shape");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    out.codes = static_cast<uint8_t*>(screen_buf);
    out.scales = reinterpret_cast<float*>(out.codes + (size_t) V_pad * (kStored * kSlice / 8));
    out.exact = reinterpret_cast<uint8_t*>(out.scales + V_pad);
    out.V_pad = V_pad;
    const Head head = head_of(out, head_planes, nullptr);
    double* sum = nullptr;
    if (cudaMalloc(&sum, kInputs * sizeof(double)) != cudaSuccess) check("pack");
    cudaMemsetAsync(sum, 0, kInputs * sizeof(double), st);
    const dim3 blocks((unsigned) ((V_pad + kMeanRows - 1) / kMeanRows), (kInputs / 16 + 127) / 128);
    sum_rows_kernel<<<blocks, 128, 0, st>>>(head.codes, head.scales, V_pad, sum);
    pack_kernel<<<(unsigned) V_pad, kThreads, 0, st>>>(head.codes, head.scales, sum, 1.0 / (double) V_pad,
                                                       reinterpret_cast<uint32_t*>(out.codes), out.scales, out.exact);
    unit_scales_kernel<<<1, kThreads, 0, st>>>(out.scales, (int) V_pad);
    cudaStreamSynchronize(st);
    cudaFree(sum);
    check("pack");
}

void nvfp4_head_screen_logprobs(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                                const void* x_bf16, int n_rows, int n_vocab, int top_k, float* out_lp, void* scratch,
                                void* hits, void* stream) {
    if (top_k < 1 || top_k > bk::kLogprobMaxTop) throw std::invalid_argument("nvfp4_head_screen_logprobs: bad top_k");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    Work w;
    lay_work(static_cast<uint8_t*>(scratch), &w);
    for (int r0 = 0; r0 < n_rows; r0 += kRows) {
        const int rows = std::min(kRows, n_rows - r0);
        screen_rows(screen, head_of(screen, head_planes, head_scale), static_cast<const uint16_t*>(x_bf16) + (size_t) r0 * kInputs,
                    rows, n_vocab, 1.f, 0.f, w.own, w, hits, st);
        bk::launch_pdl(top_kernel, dim3((unsigned) rows), dim3(kThreads), 0, st, w.own, top_k,
                       out_lp + (size_t) r0 * bk::kLogprobStride);
    }
    check("logprobs");
}

void nvfp4_head_screen_verify(const Nvfp4HeadScreen& screen, const void* head_planes, const float* head_scale,
                              const void* x_bf16, int n_rows, int n_vocab, float out_mult, float softcap,
                              const HeadCandidates& out, void* scratch, void* hits, void* stream, int32_t* out_greedy) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    Work w;
    lay_work(static_cast<uint8_t*>(scratch), &w);
    for (int r0 = 0; r0 < n_rows; r0 += kRows) {
        const int rows = std::min(kRows, n_rows - r0);
        const size_t at = (size_t) r0 * kHeadCandidates;
        const HeadCandidates to = {out.ids + at, out.logits + at, out.n + r0};
        screen_rows(screen, head_of(screen, head_planes, head_scale), static_cast<const uint16_t*>(x_bf16) + (size_t) r0 * kInputs,
                    rows, n_vocab, out_mult, softcap, to, w, hits, st);
        if (out_greedy) bk::launch_pdl(greedy_kernel, dim3((unsigned) rows), dim3(kThreads), 0, st, to, out_greedy + r0);
    }
    check("verify");
}

}  // namespace basalt::models::museglimmer
