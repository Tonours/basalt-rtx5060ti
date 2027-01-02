// src/models/museglimmer/kernels/stq_dense_ws_spec_common.cuh - shared weight-stationary STQ PAIR1 spec kernels.
#pragma once
#include "stq_dense_internal.cuh"
#include "stq_pair_common.cuh"

namespace basalt::models::museglimmer::stq_detail {
namespace bk = basalt::kernels;
namespace {

constexpr int kDecodeWarps = 4;

__device__ __forceinline__ int partial_col(int c, int o) { return o ^ ((c & 7) << 2); }

template<int T_MAX>
union Ws4SmemSpec {
    uint32_t wsmem[2][256];   // 2 KiB per warp during K-loop
    float part[T_MAX][32];    // 1 / 2 / 3 / 4 / 6 / 8 KiB per warp after K-loop
};

template<int T_MAX>
union Ws4Smem2bp {
    uint32_t wsmem[2][2][256];                   // 4 KiB per warp during K-loop (2 stages x 2 band-pairs)
    float part[T_MAX <= 16 ? 2 : 1][T_MAX][32];  // 4 KiB per warp (both bands at once for T<=16, sequential for T=24/32)
};

template<int G_MAX, int T_MAX, int N, int M, int kRows, int kK, bool FT, bool kUnrollHalf = true>
__device__ __forceinline__ void ws4_stage_const(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                                Ws4SmemSpec<T_MAX>* sm) {
    using LW = StaticPairWin<N, (G_MAX <= 4)>;   // a wider window's sums fill the registers: the dot products would spill some
    constexpr int pbands = kRows / 32;
    constexpr int W = N >> 1;
    constexpr int kt_n = kK / 16;
    constexpr int nb = kK / kHad;
    const int pb = (int) bx - M * pbands;
    const LW lw(lane);
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (M == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) (kt_n * N);

    const unsigned long long once = evict_first();
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) N);
        uint4* dst4 = (uint4*) sm[warp].wsmem[stage];
        if (lane < N) cp_async_evict_16(dst4 + lane, src4 + lane, once);
        if constexpr (N > 32) {
            if (lane + 32 < N) cp_async_evict_16(dst4 + lane + 32, src4 + lane + 32, once);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int kt_stride = 4 * (FT ? T_MAX : a.T);
    const uint2* __restrict__ hi_m =
        (const uint2*) a.hi + (size_t) M * (size_t) kt_n * (size_t) kt_stride + (FT ? lane : tig);
    const float* __restrict__ inv_m = a.inv + (size_t) M * (size_t) nb * (size_t) (FT ? T_MAX : a.T);
    int t_off[G_MAX];
    if constexpr (!FT) {
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) t_off[g] = 4 * min(8 * g + gid, a.T - 1);
    }

    float rh0[G_MAX][4] = {};
    float rh1[G_MAX][4] = {};

    if (b0 < b1) {
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[G_MAX][2] = {};
            uint32_t dh1[G_MAX][2] = {};
#pragma unroll (kUnrollHalf ? 2 : 1)
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = sm[warp].wsmem[half];
                const uint2* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
#pragma unroll 4
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if constexpr (FT) hv[g] = __ldg(xh_i + i * kt_stride + 32 * g);
                        else hv[g] = __ldg(xh_i + t_off[g]);
                    }
                    if constexpr (!FT) xh_i += kt_stride;
                    const uint32_t* t0 = cur + i * N;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.template frag<true>(w0, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh0[g], af, hv[g].x, hv[g].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.template frag<true>(w0, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh1[g], af, hv[g].x, hv[g].y);
                }
                __syncwarp();
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) (FT ? T_MAX : a.T);
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                const int c0 = FT ? (8 * g + 2 * tig) : min(8 * g + 2 * tig, a.T - 1);
                const int c1 = FT ? (8 * g + 2 * tig + 1) : min(8 * g + 2 * tig + 1, a.T - 1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + c0), __ldg(inv_b + c1));
            }
        }
    }
    bk::pdl_launch_dependents();
    const int n_tok = FT ? T_MAX : min(T_MAX, a.T);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
        if (FT || lc0 < n_tok) {
            sm[warp].part[lc0][partial_col(lc0, gid)] = rh0[g][0];
            sm[warp].part[lc0][partial_col(lc0, gid + 8)] = rh0[g][2];
            sm[warp].part[lc0][partial_col(lc0, gid + 16)] = rh1[g][0];
            sm[warp].part[lc0][partial_col(lc0, gid + 24)] = rh1[g][2];
        }
        if (FT || lc1 < n_tok) {
            sm[warp].part[lc1][partial_col(lc1, gid)] = rh0[g][1];
            sm[warp].part[lc1][partial_col(lc1, gid + 8)] = rh0[g][3];
            sm[warp].part[lc1][partial_col(lc1, gid + 16)] = rh1[g][1];
            sm[warp].part[lc1][partial_col(lc1, gid + 24)] = rh1[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) M * (size_t) (FT ? T_MAX : a.T) * (size_t) kRows;
    for (int idx = (int) threadIdx.x; idx < 32 * n_tok; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, col = partial_col(c, o);
        om[(size_t) c * (size_t) kRows + 32 * pb + o] =
            add_quarters(sm[0].part[c][col], sm[1].part[c][col], sm[2].part[c][col], sm[3].part[c][col]);
    }
}

// 64-row (2 band-pair per CTA) weight-stationary kernel: halves activation & scale LDG traffic,
// halves CTA count (down/o = 104 CTAs = 1 balanced wave at 3-4 blk/SM on 36 SMs), and preserves exact
// per-row arithmetic order and bit-identity across T=1..64.
template<int G_MAX, int T_MAX, int N, int M, int kRows, int kK, bool FT, bool kUnrollHalf = true>
__device__ __forceinline__ void ws4_stage_2bp_const(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                                    Ws4Smem2bp<T_MAX>* sm) {
    using LW = StaticPairWin<N>;
    constexpr int bpairs = kRows / 64;
    constexpr int W = N >> 1;
    constexpr int kt_n = kK / 16;
    constexpr int nb = kK / kHad;
    const int bp = (int) bx - M * bpairs;
    const int pb0 = 2 * bp;
    const LW lw(lane);
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pt0 = (M == 0 ? a.w0 : a.w1) + (size_t) pb0 * (size_t) (kt_n * N);
    const uint32_t* pt1 = pt0 + (size_t) (kt_n * N);

    const unsigned long long once = evict_first();
    auto issue_half = [&](int stage, int hidx) {
        const size_t off = (size_t) (4 * hidx) * (size_t) N;
        const uint4* s0 = (const uint4*) (pt0 + off);
        const uint4* s1 = (const uint4*) (pt1 + off);
        uint4* d0 = (uint4*) sm[warp].wsmem[stage][0];
        uint4* d1 = (uint4*) sm[warp].wsmem[stage][1];
        if (lane < N) {
            cp_async_evict_16(d0 + lane, s0 + lane, once);
            cp_async_evict_16(d1 + lane, s1 + lane, once);
        }
        if constexpr (N > 32) {
            if (lane + 32 < N) {
                cp_async_evict_16(d0 + lane + 32, s0 + lane + 32, once);
                cp_async_evict_16(d1 + lane + 32, s1 + lane + 32, once);
            }
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int kt_stride = 4 * (FT ? T_MAX : a.T);
    const uint2* __restrict__ hi_m =
        (const uint2*) a.hi + (size_t) M * (size_t) kt_n * (size_t) kt_stride + (FT ? lane : tig);
    const float* __restrict__ inv_m = a.inv + (size_t) M * (size_t) nb * (size_t) (FT ? T_MAX : a.T);
    int t_off[G_MAX];
    if constexpr (!FT) {
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) t_off[g] = 4 * min(8 * g + gid, a.T - 1);
    }

    float rh0[G_MAX][4] = {};
    float rh1[G_MAX][4] = {};
    float rh2[G_MAX][4] = {};
    float rh3[G_MAX][4] = {};

    if (b0 < b1) {
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[G_MAX][2] = {};
            uint32_t dh1[G_MAX][2] = {};
            uint32_t dh2[G_MAX][2] = {};
            uint32_t dh3[G_MAX][2] = {};
#pragma unroll (kUnrollHalf ? 2 : 1)
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur0 = sm[warp].wsmem[half][0];
                const uint32_t* cur1 = sm[warp].wsmem[half][1];
                const uint2* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
#pragma unroll 4
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if constexpr (FT) hv[g] = __ldg(xh_i + i * kt_stride + 32 * g);
                        else hv[g] = __ldg(xh_i + t_off[g]);
                    }
                    if constexpr (!FT) xh_i += kt_stride;
                    uint32_t w0[LW::NW], af[4];
                    const uint32_t* t0 = cur0 + i * N;
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.template frag<true>(w0, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh0[g], af, hv[g].x, hv[g].y);

                    const uint32_t* t1 = t0 + W;
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.template frag<true>(w0, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh1[g], af, hv[g].x, hv[g].y);

                    const uint32_t* t2 = cur1 + i * N;
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t2[lw.idx[j]];
                    lw.template frag<true>(w0, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh2[g], af, hv[g].x, hv[g].y);

                    const uint32_t* t3 = t2 + W;
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t3[lw.idx[j]];
                    lw.template frag<true>(w0, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh3[g], af, hv[g].x, hv[g].y);
                }
                __syncwarp();
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) (FT ? T_MAX : a.T);
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                const int c0 = FT ? (8 * g + 2 * tig) : min(8 * g + 2 * tig, a.T - 1);
                const int c1 = FT ? (8 * g + 2 * tig + 1) : min(8 * g + 2 * tig + 1, a.T - 1);
                const float s0 = __ldg(inv_b + c0);
                const float s1 = __ldg(inv_b + c1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], s0, s1);
                fold_f16_block(rh2[g], rh3[g], dh2[g], dh3[g], s0, s1);
            }
        }
    }
    bk::pdl_launch_dependents();
    const int n_tok = FT ? T_MAX : min(T_MAX, a.T);
    float* om = a.out + (size_t) M * (size_t) (FT ? T_MAX : a.T) * (size_t) kRows;

    if constexpr (T_MAX <= 16) {
        // Both band-pairs fit simultaneously in the 4 KiB/warp SMEM union -> single barrier!
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
            if (FT || lc0 < n_tok) {
                sm[warp].part[0][lc0][partial_col(lc0, gid)] = rh0[g][0];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 8)] = rh0[g][2];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 16)] = rh1[g][0];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 24)] = rh1[g][2];
                sm[warp].part[1][lc0][partial_col(lc0, gid)] = rh2[g][0];
                sm[warp].part[1][lc0][partial_col(lc0, gid + 8)] = rh2[g][2];
                sm[warp].part[1][lc0][partial_col(lc0, gid + 16)] = rh3[g][0];
                sm[warp].part[1][lc0][partial_col(lc0, gid + 24)] = rh3[g][2];
            }
            if (FT || lc1 < n_tok) {
                sm[warp].part[0][lc1][partial_col(lc1, gid)] = rh0[g][1];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 8)] = rh0[g][3];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 16)] = rh1[g][1];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 24)] = rh1[g][3];
                sm[warp].part[1][lc1][partial_col(lc1, gid)] = rh2[g][1];
                sm[warp].part[1][lc1][partial_col(lc1, gid + 8)] = rh2[g][3];
                sm[warp].part[1][lc1][partial_col(lc1, gid + 16)] = rh3[g][1];
                sm[warp].part[1][lc1][partial_col(lc1, gid + 24)] = rh3[g][3];
            }
        }
        __syncthreads();
        for (int idx = (int) threadIdx.x; idx < 64 * n_tok; idx += 32 * kDecodeWarps) {
            const int c = idx >> 6, o64 = idx & 63, b = o64 >> 5, o = o64 & 31, col = partial_col(c, o);
            om[(size_t) c * (size_t) kRows + 32 * pb0 + o64] =
                add_quarters(sm[0].part[b][c][col], sm[1].part[b][c][col], sm[2].part[b][c][col], sm[3].part[b][c][col]);
        }
    } else {
        // Sequential 2-pass epilogue reusing the 4 KiB/warp SMEM union -> keeps SMEM at 16 KiB/CTA.
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
            if (FT || lc0 < n_tok) {
                sm[warp].part[0][lc0][partial_col(lc0, gid)] = rh0[g][0];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 8)] = rh0[g][2];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 16)] = rh1[g][0];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 24)] = rh1[g][2];
            }
            if (FT || lc1 < n_tok) {
                sm[warp].part[0][lc1][partial_col(lc1, gid)] = rh0[g][1];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 8)] = rh0[g][3];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 16)] = rh1[g][1];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 24)] = rh1[g][3];
            }
        }
        __syncthreads();
        for (int idx = (int) threadIdx.x; idx < 32 * n_tok; idx += 32 * kDecodeWarps) {
            const int c = idx >> 5, o = idx & 31, col = partial_col(c, o);
            om[(size_t) c * (size_t) kRows + 32 * pb0 + o] =
                add_quarters(sm[0].part[0][c][col], sm[1].part[0][c][col], sm[2].part[0][c][col], sm[3].part[0][c][col]);
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
            if (FT || lc0 < n_tok) {
                sm[warp].part[0][lc0][partial_col(lc0, gid)] = rh2[g][0];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 8)] = rh2[g][2];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 16)] = rh3[g][0];
                sm[warp].part[0][lc0][partial_col(lc0, gid + 24)] = rh3[g][2];
            }
            if (FT || lc1 < n_tok) {
                sm[warp].part[0][lc1][partial_col(lc1, gid)] = rh2[g][1];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 8)] = rh2[g][3];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 16)] = rh3[g][1];
                sm[warp].part[0][lc1][partial_col(lc1, gid + 24)] = rh3[g][3];
            }
        }
        __syncthreads();
        for (int idx = (int) threadIdx.x; idx < 32 * n_tok; idx += 32 * kDecodeWarps) {
            const int c = idx >> 5, o = idx & 31, col = partial_col(c, o);
            om[(size_t) c * (size_t) kRows + 32 * (pb0 + 1) + o] =
                add_quarters(sm[0].part[0][c][col], sm[1].part[0][c][col], sm[2].part[0][c][col], sm[3].part[0][c][col]);
        }
    }
}

template<int G_MAX, int T_MAX, int NG, int NU, int kBlks, bool FT, bool kUnrollHalf = true>
__global__ void __launch_bounds__(32 * kDecodeWarps, kBlks) stq_gu_spec_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4SmemSpec<T_MAX> sm[kDecodeWarps];
    const unsigned bx = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (bx < 624u) ws4_stage_const<G_MAX, T_MAX, NG, 0, 19968, 6656, FT, kUnrollHalf>(a, bx, warp, lane, sm);
    else ws4_stage_const<G_MAX, T_MAX, NU, 1, 19968, 6656, FT, kUnrollHalf>(a, bx, warp, lane, sm);
}

template<int G_MAX, int T_MAX, int N, int kRows, int kK, int kBlks, bool FT, bool kUnrollHalf = true>
__global__ void __launch_bounds__(32 * kDecodeWarps, kBlks) stq_one_spec_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4SmemSpec<T_MAX> sm[kDecodeWarps];
    ws4_stage_const<G_MAX, T_MAX, N, 0, kRows, kK, FT, kUnrollHalf>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, sm);
}

template<int G_MAX, int T_MAX, int NG, int NU, int kBlks, bool FT, bool kUnrollHalf = true>
__global__ void __launch_bounds__(32 * kDecodeWarps, kBlks) stq_gu_spec2_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4Smem2bp<T_MAX> sm[kDecodeWarps];
    const unsigned bx = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (bx < 312u) ws4_stage_2bp_const<G_MAX, T_MAX, NG, 0, 19968, 6656, FT, kUnrollHalf>(a, bx, warp, lane, sm);
    else ws4_stage_2bp_const<G_MAX, T_MAX, NU, 1, 19968, 6656, FT, kUnrollHalf>(a, bx, warp, lane, sm);
}

template<int G_MAX, int T_MAX, int N, int kRows, int kK, int kBlks, bool FT, bool kUnrollHalf = true>
__global__ void __launch_bounds__(32 * kDecodeWarps, kBlks) stq_one_spec2_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4Smem2bp<T_MAX> sm[kDecodeWarps];
    ws4_stage_2bp_const<G_MAX, T_MAX, N, 0, kRows, kK, FT, kUnrollHalf>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, sm);
}

template<class Kernel>
void launch_spec_grid(Kernel kernel, dim3 grd, int blk_per_sm, size_t extra_smem, cudaStream_t st, const DenseRowsArgs& a) {
    const dim3 blk(32 * kDecodeWarps);
    const unsigned wave = (unsigned) current_device_sm_count() * (unsigned) blk_per_sm;
    if (grd.x * grd.y < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, extra_smem, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, extra_smem, st, a);
    }
}


}  // namespace

bool launch_dense_ws_spec_gu_low(const DenseRowsArgs& a, cudaStream_t st);
bool launch_dense_ws_spec_gu_t32(const DenseRowsArgs& a, cudaStream_t st);
bool launch_dense_ws_spec_gu_wide(const DenseRowsArgs& a, cudaStream_t st);
bool launch_dense_ws_spec_down(const DenseRowsArgs& a, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
