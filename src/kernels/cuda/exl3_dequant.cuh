// src/kernels/cuda/exl3_dequant.cuh - the dequantizer of exl3_kernels.cu: the kernel that rebuilds a matrix in its
// original basis as fp16, and its shared-memory layout.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_rows.cuh"

#include "basalt/prefill/mxfp8_scale.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kDqT = 512;   // threads a block: sixteen warps, two per 16-output group of the tile
constexpr int kDqBatch = 4;   // experts one dequantizer launch covers

// One matrix of one expert: its trellis, its two scale vectors and where its rows go.  A launch covers the gate and up
// matrices of up to kDqBatch experts, or their downs, so one launch has enough tiles to fill the SMs (a single
// expert's gate and up are 200 tiles, about one per SM).
struct DqMat {
    const uint32_t* w;
    const __half* suh;
    const __half* svh;
    uint16_t* dst;
    int n_in, n_out, row_mul, row_add;
    int nkb, blocks, base;   // input blocks, tiles, and this matrix's first tile in the launch
};

struct DqArgs {
    DqMat m[2 * kDqBatch];
    int nm;
};

// the butterflies of stages 1 .. n / 2 over v[0], v[step], .. (n values)
template<int N>
__device__ __forceinline__ void dq_bfly(float* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1)
#pragma unroll
        for (int m = 0; m < N; ++m)
            if (!(m & h)) {
                const float a = v[m * step], c = v[(m + h) * step];
                v[m * step] = a + c;
                v[(m + h) * step] = a - c;
            }
}

// The shared half of states8 for the four states a warp needs: B = 0 is the states 0..3 of the row group 16 n8 + g,
// B = 1 the states 4..7 of 16 n8 + 8 + g.  st[i] is states8's st[4 B + i].
template<int K2, int B>
__device__ __forceinline__ void states4(const uint32_t* __restrict__ tile, int lane, uint32_t (&st)[4]) {
    const int e0 = step_end(K2, 8 * lane - 1);
    constexpr int kEnd[8] = {step_end(K2, 0), step_end(K2, 1), step_end(K2, 2), step_end(K2, 3),
                             step_end(K2, 4), step_end(K2, 5), step_end(K2, 6), step_end(K2, 7)};
    if constexpr (kEnd[7] - kEnd[0] + 16 <= 32) {
        const uint32_t v = window32<K2>(tile, e0 + kEnd[7]);
#pragma unroll
        for (int i = 0; i < 4; ++i) st[i] = (v >> (kEnd[7] - kEnd[4 * B + i])) & 0xffffu;
    } else if constexpr (kEnd[3] - kEnd[0] + 16 <= 32 && kEnd[7] - kEnd[4] + 16 <= 32) {
        const uint32_t v = window32<K2>(tile, e0 + kEnd[4 * B + 3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) st[i] = (v >> (kEnd[4 * B + 3] - kEnd[4 * B + i])) & 0xffffu;
    } else {
        const uint64_t v = window<K2>(tile, e0 + kEnd[4 * B + 3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) st[i] = (uint32_t) (v >> (kEnd[4 * B + 3] - kEnd[4 * B + i])) & 0xffffu;
    }
}

// How a codebook's tiles lie in a matrix and what a warp's four weights of a row group are: lane, b as in states4,
// the two 8-wide halves' weight pairs in a[h8], c[h8].
template<int K2>
struct DqMul1 {
    __device__ __forceinline__ size_t band(int ot, int kt_n) const { return band_words<K2, 0>(ot, kt_n); }
    __device__ __forceinline__ int stride() const { return tile_stride<K2, 0>(); }
    __device__ __forceinline__ void weights(const uint32_t* __restrict__ tile, int lane, int b, float (&a)[2], float (&c)[2]) const {
        uint32_t st[4];
        if (b) states4<K2, 1>(tile, lane, st);
        else states4<K2, 0>(tile, lane, st);
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) { a[h8] = mul1(st[2 * h8]); c[h8] = mul1(st[2 * h8 + 1]); }
    }
};
// PAIR1 at any rate and window: only the odd steps carry a codeword, and the two of a row group span at most 32 bits.
struct DqPair {
    int n;             // the rate
    uint32_t window;   // the codeword window's mask
    uint32_t mult, mask0, mask1;
    __device__ __forceinline__ size_t band(int ot, int kt_n) const {
        return (size_t) ((ot / 2) * kt_n * n + (ot % 2) * (n >> 1));
    }
    __device__ __forceinline__ int stride() const { return n; }
    __device__ __forceinline__ void weights(const uint32_t* __restrict__ tile, int lane, int b, float (&a)[2], float (&c)[2]) const {
        const int hi_end = pair_step_end(n, 4 * b + 3), lo_end = pair_step_end(n, 4 * b + 1);
        const int e = pair_step_end(n, 8 * lane - 1) + hi_end;
        const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
        const uint32_t v = __funnelshift_r(__ldg(tile + hi), __ldg(tile + (hi == 0 ? (n >> 1) - 1 : hi - 1)), s);
        const uint32_t cw[2] = {(v >> (hi_end - lo_end)) & window, v & window};
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) {
            const uint32_t bits = pair_bits_rot3(cw[h8], mult, mask0, mask1);
            a[h8] = __half2float(__ushort_as_half((unsigned short) (bits & 0xffffu)));
            c[h8] = __half2float(__ushort_as_half((unsigned short) (bits >> 16)));
        }
    }
};
static_assert(pair_step_end(64, 3) - pair_step_end(64, 1) + 18 <= 32 && pair_step_end(64, 7) - pair_step_end(64, 5) + 18 <= 32,
              "a row group's two PAIR1 codewords fit one 32-bit window at every rate");

// Static shared memory: 64 input columns x 8 groups of 16 output rows, each group padded by one float; 34,816 bytes,
// so two blocks share an SM's 100 KiB.  The same storage stages the fp16 results for the coalesced uint4 stores.
constexpr int kDqColStride = 8 * 17;   // floats a column occupies (8 row groups of 16 + 1 pad each)
constexpr size_t kDqSmemF = (size_t) 64 * kDqColStride;
constexpr size_t kDqSmem = kDqSmemF * sizeof(float);
constexpr int kDqRowGrp = 17;          // floats a column's group of 16 rows occupies
constexpr int kDqHalfRow = 72;         // halfs a staged row occupies (64 + 8 pad: 16-byte aligned rows)
constexpr int kDqHalfK = 16 * kDqHalfRow;
static_assert(8 * kDqHalfK * sizeof(__half) <= kDqSmem, "the fp16 staging layout must fit in the shared memory tile");

// 1. Each warp owns all 8 kt of one (n8, output half): it decodes the tile's 64 trellis blocks with the inputs' stage
//    1 folded into the codeword pair, runs the whole 128-point input transform in registers and warp shuffles (no
//    shared memory, no barrier), then writes 64-input halves to shared memory.
// 2. Each thread reads 16 rows of one input column, runs the outputs' stages 1..4 in registers and 5..7 in three
//    shuffles, scales, and stores fp16 into the shared staging layout.
// 3. Consecutive lanes read 8 halfs each (one uint4) of four rows and write them with 16-byte stores.
template<class Codes>
__device__ void exl3_dequant_stage(const Codes& codes, const DqMat& M, int kb, int nb, float* __restrict__ sm) {
    const uint32_t* __restrict__ w = M.w;
    const __half* __restrict__ suh = M.suh;
    const __half* __restrict__ svh = M.svh;
    uint16_t* __restrict__ dst = M.dst;
    const int n_in = M.n_in, row_mul = M.row_mul, row_add = M.row_add;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kt_n = n_in / 16;
    const int n8 = warp >> 1, b = warp & 1, g = lane >> 2, p = lane & 3;
    float v[8][2][2];   // [kt][8-wide half][pair element]: a row's stages 1..4 of the input transform
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const uint32_t* tp = w + codes.band(8 * nb + n8, kt_n) + (size_t) (8 * kb + kt) * codes.stride();
        float a[2], c[2];
        codes.weights(tp, lane, b, a, c);
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) {
            v[kt][h8][0] = a[h8] + c[h8];
            v[kt][h8][1] = a[h8] - c[h8];
        }
    }
    // input stages 2 (pairs at distance 1) and 4 (distance 2): lanes of the same output row shuffle
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float x = v[kt][h8][e];
                const float o = __shfl_xor_sync(0xffffffffu, x, 1);
                v[kt][h8][e] = (lane & 1) ? o - x : x + o;
            }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float x = v[kt][h8][e];
                const float o = __shfl_xor_sync(0xffffffffu, x, 2);
                v[kt][h8][e] = (lane & 2) ? o - x : x + o;
            }
    // input stage 8: the two 8-wide halves of each 16-input block
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float a = v[kt][0][e], c = v[kt][1][e];
            v[kt][0][e] = a + c;
            v[kt][1][e] = a - c;
        }
    // input stages 16, 32 and 64: the eight 16-input blocks of the row
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (!(m & h)) {
#pragma unroll
                for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float a = v[m][h8][e], c = v[m + h][h8][e];
                        v[m][h8][e] = a + c;
                        v[m + h][h8][e] = a - c;
                    }
            }

    const bool vec = (((uintptr_t) dst & 15u) == 0) && ((n_in & 127) == 0);
    __half* __restrict__ sh = (__half*) sm;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        // the half's 64 input columns as floats: [column][row group][row]
        const int wrow = n8 * kDqRowGrp + 8 * b + g;
#pragma unroll
        for (int kl = 0; kl < 4; ++kl)
#pragma unroll
            for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 16 * kl + 8 * h8 + 2 * p + e;
                    sm[c * kDqColStride + wrow] = v[4 * h + kl][h8][e];
                }
        __syncthreads();
        // outputs' stages 1..4 in registers, stages 5..7 across the eight row groups of the column
        const int cr = warp * 4 + (lane >> 3), kr = lane & 7;
        const float* cp = sm + cr * kDqColStride + kr * kDqRowGrp;
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) x[r] = cp[r];
        dq_bfly<16>(x);
#pragma unroll
        for (int bit = 1; bit < 8; bit <<= 1)
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float o = __shfl_xor_sync(0xffffffffu, x[r], bit);
                x[r] = (kr & bit) ? o - x[r] : x[r] + o;
            }
        const float sc = __half2float(suh[kb * kHad + 64 * h + cr]);
        const int rbase = nb * kHad + 16 * kr;
#pragma unroll
        for (int r = 0; r < 16; ++r)
            x[r] = x[r] * 0.0078125f * sc * __half2float(svh[rbase + r]);
        __syncthreads();
        // fp16 into [row group][row + 2 k][column + 8]: rows 16-byte aligned for the uint4 reads below
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int rp = (r + 2 * kr) & 15;
            sh[kr * kDqHalfK + rp * kDqHalfRow + cr] = __float2half(x[r]);
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int R = 4 * (warp + 16 * it) + (lane >> 3);
            const int k = R >> 4, r = R & 15, q = lane & 7;
            const int rp = (r + 2 * k) & 15;
            const size_t roff = (size_t) (((nb * kHad + R) * row_mul + row_add)) * n_in;
            const int col = kb * kHad + 64 * h + 8 * q;
            const uint4 val = *(const uint4*) (sh + k * kDqHalfK + rp * kDqHalfRow + 8 * q);
            if (vec) {
                *(uint4*) (dst + roff + col) = val;
            } else {
                const __half* hv = (const __half*) &val;
#pragma unroll
                for (int j = 0; j < 8; ++j) dst[roff + col + j] = __half_as_ushort(hv[j]);
            }
        }
        if (h == 0) __syncthreads();
    }
}

template<class Codes>
__device__ __forceinline__ void exl3_dequant_tile(const Codes& codes, const DqArgs& a) {
    __shared__ __align__(16) float sm[kDqSmemF];
    int i = 0;   // the matrix this tile belongs to (the launch's tiles are one flat list)
    while (i + 1 < a.nm && blockIdx.x >= a.m[i].base + a.m[i].blocks) ++i;
    const DqMat& M = a.m[i];
    const int idx = (int) blockIdx.x - M.base;
    exl3_dequant_stage(codes, M, idx % M.nkb, idx / M.nkb, sm);
}
template<int K2>
__global__ void exl3_dequant_kernel(DqArgs a) { exl3_dequant_tile(DqMul1<K2>{}, a); }
__global__ void exl3_dequant_pair_kernel(DqArgs a, DqPair p) { exl3_dequant_tile(p, a); }

// ---- PAIR1 -> MXFP8 dequantizer (single-matrix batched from device blob pointers) ----------------------------------
// Adapted from PR #4468's exl3_dequant_pair1_mxfp8_kernel: runs the 4-pass 128 x 128 FWHT and writes standard
// block_mxfp8 blocks (132 bytes per 128 values: 4 UE8M0 scales + 128 E4M3 codes) directly to dst + ex * dst_stride,
// skipping experts with bounds[ex] == bounds[ex + 1] when bounds is non-null.
struct DqMx8MatArgs {
    const unsigned long long* blobs;
    const int32_t* bounds;
    uint8_t* dst;
    size_t dst_stride;
    uint32_t w_off, suh_off, svh_off;
    int n, n_in, n_out;
    int pair_n, window;
    uint32_t mult, mask0, mask1_rot3;
};

__device__ __forceinline__ size_t band_words_dyn(int band, int kt_n, int n) {
    return ((size_t) (band >> 1) * (size_t) kt_n * 2 + (size_t) (band & 1)) * (size_t) (n >> 1);
}

__device__ __forceinline__ void pair1_states2_dyn(const uint32_t* __restrict__ tp, int lane, int n, int window,
                                                  int b, uint32_t& st0, uint32_t& st1) {
    const int W_words = n >> 1;
    const int e_hi = ((8 * lane + 4 * b + 4) * n) >> 4;
    const int hi = (e_hi - 1) >> 5;
    const int m1 = (hi == 0) ? (W_words - 1) : (hi - 1);
    const int s = ((hi + 1) << 5) - e_hi;
    const uint32_t v = __funnelshift_r(__ldg(tp + hi), __ldg(tp + m1), s);
    const int sh1 = e_hi - (((8 * lane + 4 * b + 2) * n) >> 4);
    const uint32_t mask = (1u << window) - 1u;
    st0 = (v >> sh1) & mask;
    st1 = v & mask;
}

__global__ void __launch_bounds__(kDqT, 2) exl3_dequant_pair1_mat_mxfp8_kernel(DqMx8MatArgs a) {
    const int nkb = a.n_in / kHad, noutb = a.n_out / kHad;
    const int B = nkb * noutb;
    const int ex_idx = (int) blockIdx.x / B;
    if (ex_idx >= a.n) return;
    if (a.bounds && a.bounds[ex_idx] == a.bounds[ex_idx + 1]) return;
    const uint8_t* blob = (const uint8_t*) a.blobs[ex_idx];
    if (!blob) return;
    const int tile = (int) blockIdx.x - ex_idx * B;
    const int kb = tile % nkb, nb = tile / nkb;
    const uint32_t* w = (const uint32_t*) (blob + a.w_off);
    const __half* suh = (const __half*) (blob + a.suh_off);
    const __half* svh = (const __half*) (blob + a.svh_off);
    uint8_t* mat_dst = a.dst + (size_t) ex_idx * a.dst_stride;
    const int n = a.pair_n, window = a.window;
    const uint32_t mult = a.mult, mask0 = a.mask0, mask1 = a.mask1_rot3;

    __shared__ __align__(16) float sm[kDqSmemF];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kt_n = a.n_in / 16;
    const int n8 = warp >> 1, b = warp & 1, g = lane >> 2, p = lane & 3;
    float v[8][2][2];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const uint32_t* tp = w + band_words_dyn(8 * nb + n8, kt_n, n) + (size_t) (8 * kb + kt) * (size_t) n;
        uint32_t st0, st1;
        pair1_states2_dyn(tp, lane, n, window, b, st0, st1);
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) {
            const uint32_t bits = pair_bits_rot3(h8 ? st1 : st0, mult, mask0, mask1);
            const float aa = __half2float(__ushort_as_half((unsigned short) (bits & 0xffffu)));
            const float cc = __half2float(__ushort_as_half((unsigned short) (bits >> 16)));
            v[kt][h8][0] = aa + cc;
            v[kt][h8][1] = aa - cc;
        }
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float x = v[kt][h8][e];
                const float o = __shfl_xor_sync(0xffffffffu, x, 1);
                v[kt][h8][e] = (lane & 1) ? o - x : x + o;
            }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float x = v[kt][h8][e];
                const float o = __shfl_xor_sync(0xffffffffu, x, 2);
                v[kt][h8][e] = (lane & 2) ? o - x : x + o;
            }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float aa = v[kt][0][e], cc = v[kt][1][e];
            v[kt][0][e] = aa + cc;
            v[kt][1][e] = aa - cc;
        }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (!(m & h)) {
#pragma unroll
                for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float aa = v[m][h8][e], cc = v[m + h][h8][e];
                        v[m][h8][e] = aa + cc;
                        v[m + h][h8][e] = aa - cc;
                    }
            }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int wrow = n8 * kDqRowGrp + 8 * b + g;
#pragma unroll
        for (int kl = 0; kl < 4; ++kl)
#pragma unroll
            for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 16 * kl + 8 * h8 + 2 * p + e;
                    sm[c * kDqColStride + wrow] = v[4 * h + kl][h8][e];
                }
        __syncthreads();
        const int cr = warp * 4 + (lane >> 3), kr = lane & 7;
        const float* cp = sm + cr * kDqColStride + kr * kDqRowGrp;
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) x[r] = cp[r];
        dq_bfly<16>(x);
#pragma unroll
        for (int bit = 1; bit < 8; bit <<= 1)
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float o = __shfl_xor_sync(0xffffffffu, x[r], bit);
                x[r] = (kr & bit) ? o - x[r] : x[r] + o;
            }
        const float sc = __half2float(suh[kb * kHad + 64 * h + cr]);
        const int rbase = nb * kHad + 16 * kr;
#pragma unroll
        for (int r = 0; r < 16; ++r)
            x[r] = x[r] * 0.0078125f * sc * __half2float(svh[rbase + r]);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 16; ++r)
            sm[(16 * kr + r) * 64 + (cr ^ (kr << 2))] = x[r];
        __syncthreads();
#pragma unroll 1
        for (int it = 0; it < 16; ++it) {
            const int sb_i = warp + it * (kDqT / 32);
            const int R = sb_i >> 1;
            const int sb = sb_i & 1;
            const int kr_r = R >> 4;
            const int col_local = 32 * sb + lane;
            const float val = sm[R * 64 + (col_local ^ (kr_r << 2))];
            float amax = fabsf(val);
#pragma unroll
            for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
            float inv;
            const uint8_t sc_byte = basalt::prefill::mxfp8::block_scale(amax, inv);
            const uint8_t q_byte = (uint8_t) __nv_cvt_float_to_fp8(val * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t* blk = mat_dst + ((size_t) (nb * kHad + R) * (size_t) nkb + (size_t) kb) * 132u;
            blk[4 + 64 * h + col_local] = q_byte;
            if (lane == 0) blk[2 * h + sb] = sc_byte;
        }
        if (h == 0) __syncthreads();
    }
}

}  // namespace
}  // namespace basalt::kernels
