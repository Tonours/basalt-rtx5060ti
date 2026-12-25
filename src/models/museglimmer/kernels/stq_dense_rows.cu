// src/models/museglimmer/kernels/stq_dense_rows.cu - the STQ PAIR1 products of a full decode window (T = 16) on Muse
// Glimmer's shapes.
//
// A warp holds 64 output rows (32 of a product of few), and a block's warps walk the same part of K together over one staged
// copy of the activations and their scales. Every decode kernel sums K in quarters (a quarter's fp32 sum over its blocks of 128
// inputs, then the four in pairs), so a row's bits do not depend on the window's width. A walk over a quarter or a pair of them
// leaves its sum, which the next kernel adds to the others' (inner4).
#include "stq_dense_internal.cuh"
#include "stq_pair_common.cuh"

#include <algorithm>

namespace basalt::models::museglimmer::stq_detail {
namespace bk = basalt::kernels;
namespace {

constexpr int kT = 16, kG = kT / 8;            // rows of the window, and a product's 8 columns in them
constexpr int kWarps = 4;
constexpr int kF = 19968, kE = 6656, kQd = 4096, kQgkv = 8704;
constexpr int kDraftConv = 1664, kDraftQkv = 6144, kDraftKv = 2048;   // the block drafter's own
constexpr int kHalf = 4;                       // tiles of 16 inputs a stage holds
constexpr int kActStages = 3;                  // the block's: one more than a warp's, which others may still read

// The bands of 32 rows a warp holds. Two ask for the most weights at a time; a product of few rows, whose blocks would then hold
// fewer warps than the card can issue from, takes one.
template<int Rows>
constexpr int kBandsOf = Rows <= 2048 ? 1 : 2;

// A block's shared memory: each warp's two stages of weights for its bands, and the activations with their scales.
template<int N, int Bands>
struct RowsSmem {
    uint32_t w[kWarps][2][Bands][kHalf * N];
    uint2 x[kActStages][kHalf][4 * kT];
    float inv[kActStages][kT];
};

__device__ __forceinline__ void cp_async_evict_16(void* smem_ptr, const void* glob_ptr, unsigned long long policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 ::"r"((unsigned) __cvta_generic_to_shared(smem_ptr)), "l"(glob_ptr), "l"(policy));
}

__device__ __forceinline__ unsigned long long evict_first() {   // a window reads the weights once: they leave the cache first
    unsigned long long once;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(once));
    return once;
}

// The stages of 64 inputs in `Quarters` quarters of K.
template<int K, int Quarters>
constexpr int kStagesOf = 2 * Quarters * (K / kHad / kRowsParts);

// Stage h of K for a block's warps: the weights of rows 32 kBands (kWarps group + warp) .. of matrix m into each one's `slot`,
// and the activations with their scales into the block's.
template<int N, int Rows, int K, class Smem>
__device__ __forceinline__ void load_weights(const DenseRowsArgs& a, int m, int group, int h, int slot, unsigned long long once,
                                             Smem& sm) {
    constexpr int kt_n = K / 16, kBands = kBandsOf<Rows>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t* w = (m == 0 ? a.w0 : a.w1) + (size_t) (kBands * (group * kWarps + warp)) * (size_t) (kt_n * N);
#pragma unroll
    for (int bd = 0; bd < kBands; ++bd) {
        const uint4* s = reinterpret_cast<const uint4*>(w + (size_t) (bd * kt_n + kHalf * h) * (size_t) N);
        uint4* d = reinterpret_cast<uint4*>(sm.w[warp][slot][bd]);
#pragma unroll
        for (int i = lane; i < N; i += 32) cp_async_evict_16(d + i, s + i, once);
    }
}
template<int K, class Smem>
__device__ __forceinline__ void load_activations(const DenseRowsArgs& a, int m, int h, int slot, Smem& sm) {
    constexpr int kt_n = K / 16, nb = K / kHad;
    const int tid = threadIdx.x;
    const uint2* hi = reinterpret_cast<const uint2*>(a.hi) + (size_t) m * (size_t) (kt_n * 4 * kT);
    const float* inv = a.inv + (size_t) m * (size_t) (nb * kT);
    const uint4* s = reinterpret_cast<const uint4*>(hi + (size_t) (kHalf * h) * (4 * kT));
    uint4* d = reinterpret_cast<uint4*>(sm.x[slot]);
    for (int i = tid; i < kHalf * 4 * kT / 2; i += 32 * kWarps) cp_async_cg_16(d + i, s + i);
    if (tid < kT / 4) cp_async_cg_16(sm.inv[slot] + 4 * tid, inv + (size_t) (h >> 1) * kT + 4 * tid);
}

// Rows 32 kBands kWarps `group` .. of matrix m (Rows x K at rate N) over part `part` of K, of `Quarters` quarters (one or a
// pair). A block's first walk finds its first two stages on their way, a walk behind another its first one. In the walk's last
// stage ahead(slot) loads what the block takes up next, activations into `slot`. xs: the activations' slot of the stage at hand.
template<int Quarters, int N, int Rows, int K, class Smem, class Ahead>
__device__ __forceinline__ void rows_walk(const DenseRowsArgs& a, int m, int group, int part, bool first, int& xs,
                                          unsigned long long once, Smem& sm, const Ahead& ahead) {
    using LW = StaticPairWin<N>;
    constexpr int W = N >> 1, nb = K / kHad, kQ = nb / kRowsParts;   // blocks of 128 inputs a quarter
    constexpr int kBands = kBandsOf<Rows>, kTiles = 2 * kBands;      // the warp's bands, and tiles of 16 rows
    static_assert(nb % kRowsParts == 0 && Rows % (32 * kBands * kWarps) == 0 && (Quarters == 1 || Quarters == 2));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const LW lw(lane);
    const int b0 = part * Quarters * kQ, b1 = b0 + Quarters * kQ;

    float sum[kTiles][kG][4] = {}, before[Quarters == 2 ? kTiles : 1][kG][4];   // a pair's first quarter waits for the second
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        if constexpr (Quarters == 2)
            if (b == b0 + kQ) {
#pragma unroll
                for (int r = 0; r < kTiles; ++r)
#pragma unroll
                    for (int g = 0; g < kG; ++g)
#pragma unroll
                        for (int c = 0; c < 4; ++c) before[r][g][c] = sum[r][g][c], sum[r][g][c] = 0.f;
            }
        uint32_t d[kTiles][kG][2] = {};
        float2 s[kG];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int h = 2 * b + half;   // the stage
            if (h > 2 * b0 || !first) {   // the warp is done with the stage before this one
                const int next = xs == kActStages - 1 ? 0 : xs + 1;
                if (half == 0 || b + 1 < b1) {
                    load_weights<N, Rows, K>(a, m, group, h + 1, half ^ 1, once, sm);
                    load_activations<K>(a, m, h + 1, next, sm);
                } else ahead(next);
                cp_async_commit();
            }
            cp_async_wait<1>();
            __syncthreads();
#pragma unroll
            for (int g = 0; g < kG; ++g)
                if (half) s[g] = *reinterpret_cast<const float2*>(sm.inv[xs] + 8 * g + 2 * tig);
            const uint2* x = sm.x[xs][0] + lane;
#pragma unroll
            for (int i = 0; i < kHalf; ++i) {
                uint2 hv[kG];
#pragma unroll
                for (int g = 0; g < kG; ++g) hv[g] = x[i * 4 * kT + 32 * g];
#pragma unroll
                for (int r = 0; r < kTiles; ++r) {
                    const uint32_t* t = sm.w[warp][half][r >> 1] + i * N + (r & 1) * W;
                    uint32_t w[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w[j] = t[lw.idx[j]];
                    lw.template frag<true>(w, af);
#pragma unroll
                    for (int g = 0; g < kG; ++g) mma16816_f16(d[r][g], af, hv[g].x, hv[g].y);
                }
            }
            __syncwarp();
            xs = xs == kActStages - 1 ? 0 : xs + 1;
        }
#pragma unroll
        for (int g = 0; g < kG; ++g)
#pragma unroll
            for (int r = 0; r < kTiles; r += 2) fold_f16_block(sum[r][g], sum[r + 1][g], d[r][g], d[r + 1][g], s[g].x, s[g].y);
    }
    float* out = a.out + (size_t) (part * a.n_mat + m) * (size_t) (kT * Rows) + 32 * kBands * (group * kWarps + warp) + gid;
    const auto total = [&](int r, int g, int c) {
        if constexpr (Quarters == 2) return before[r][g][c] + sum[r][g][c];
        else return sum[r][g][c];
    };
#pragma unroll
    for (int r = 0; r < kTiles; ++r)
#pragma unroll
        for (int g = 0; g < kG; ++g)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float* p = out + (size_t) (8 * g + 2 * tig + c) * Rows + 16 * r;
                p[0] = total(r, g, c), p[8] = total(r, g, 2 + c);
            }
}

// The first two stages of a block's first walk: the weights, which no kernel writes, before the wait. The feed-forward's
// products let the kernel after them in from their start: it holds its constants, and stands on what this one's last blocks
// leave free, when they end.
template<int N, int Rows, int K, class Smem>
__device__ __forceinline__ void rows_start(const DenseRowsArgs& a, int group, int h, unsigned long long once, Smem& sm) {
    if constexpr (Rows == kF || K == kF) bk::pdl_launch_dependents();
    load_weights<N, Rows, K>(a, 0, group, h, 0, once, sm);
    cp_async_commit();
    load_weights<N, Rows, K>(a, 0, group, h + 1, 1, once, sm);
    cp_async_commit();
    bk::pdl_wait();
    load_activations<K>(a, 0, h, 0, sm);
    cp_async_commit();
    load_activations<K>(a, 0, h + 1, 1, sm);
    cp_async_commit();
}

template<int N, int Rows, int K>
__global__ void __launch_bounds__(32 * kWarps) stq_rows_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ RowsSmem<N, kBandsOf<Rows>> sm;
    const unsigned long long once = evict_first();
    int xs = 0;
    rows_start<N, Rows, K>(a, blockIdx.x, blockIdx.y * kStagesOf<K, 1>, once, sm);
    rows_walk<1, N, Rows, K>(a, 0, blockIdx.x, blockIdx.y, true, xs, once, sm, [](int) {
        if constexpr (K != kF) bk::pdl_launch_dependents();
    });
}

constexpr int kGuGroups = kF / (32 * kBandsOf<kF> * kWarps);
constexpr int kGuWalks = kGuGroups * kRowsParts / 2;   // a matrix's, each over half of K

// Gate and up: a block takes every gridDim.x-th of their walks, one behind the other, gate's before up's.
template<int NG, int NU>
__global__ void __launch_bounds__(32 * kWarps) stq_rows_gu_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ RowsSmem<(NG > NU ? NG : NU), kBandsOf<kF>> sm;
    constexpr int kStages = kStagesOf<kE, 2>;
    const unsigned long long once = evict_first();
    int walk = blockIdx.x, next = 0, xs = 0;
    rows_start<NG, kF, kE>(a, walk % kGuGroups, walk / kGuGroups * kStages, once, sm);
    const auto ahead = [&](int slot) {   // the first stage of the walk after this one
        next = walk + (int) gridDim.x;
        const int up = next - kGuWalks;
        if (up < 0) {
            load_weights<NG, kF, kE>(a, 0, next % kGuGroups, next / kGuGroups * kStages, 0, once, sm);
            load_activations<kE>(a, 0, next / kGuGroups * kStages, slot, sm);
        } else if (up < kGuWalks) {
            load_weights<NU, kF, kE>(a, 1, up % kGuGroups, up / kGuGroups * kStages, 0, once, sm);
            load_activations<kE>(a, 1, up / kGuGroups * kStages, slot, sm);
        }
    };
    for (bool first = true; walk < kGuWalks; walk = next, first = false)
        rows_walk<2, NG, kF, kE>(a, 0, walk % kGuGroups, walk / kGuGroups, first, xs, once, sm, ahead);
    for (; walk < 2 * kGuWalks; walk = next)
        rows_walk<2, NU, kF, kE>(a, 1, (walk - kGuWalks) % kGuGroups, (walk - kGuWalks) / kGuGroups, false, xs, once, sm, ahead);
}

// In a grid of one wave no SM may take more than its share of the blocks, however early it is free: the launch asks for the
// shared memory that leaves room for no more, up to the most a kernel gets by default.
template<class Kernel>
void launch_wave(Kernel kernel, dim3 grid, size_t smem, const DenseRowsArgs& a, cudaStream_t st) {
    const int sms = current_device_sm_count(), blocks = (int) (grid.x * grid.y), share = (blocks + sms - 1) / sms;
    const size_t most = std::min<size_t>((size_t) current_device_smem_per_sm() / (size_t) (share + 1) + 16, 48 * 1024);
    bk::launch_pdl(kernel, grid, dim3(32 * kWarps), most > smem ? (most - smem + 15) / 16 * 16 : 0, st, a);
}

template<int NG, int NU>
void launch_gu(const DenseRowsArgs& a, cudaStream_t st) {
    constexpr int kAtOnce = 3;   // the blocks an SM has registers for
    int walks = 2;               // a block's, which starts on gate: the fewest with which the whole grid runs at once
    while (2 * kGuWalks % walks || 2 * kGuWalks / walks > kAtOnce * current_device_sm_count()) ++walks;
    constexpr size_t smem = sizeof(RowsSmem<(NG > NU ? NG : NU), kBandsOf<kF>>);
    launch_wave(stq_rows_gu_kernel<NG, NU>, dim3(2 * kGuWalks / walks), smem, a, st);
}
template<int N, int Rows, int K>
void launch_one(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grid(Rows / (32 * kBandsOf<Rows> * kWarps), kRowsParts);   // groups of rows by the quarters of K
    launch_wave(stq_rows_kernel<N, Rows, K>, grid, sizeof(RowsSmem<N, kBandsOf<Rows>>), a, st);
}

// The kernel at a product's rates, or null.
using Launch = void (*)(const DenseRowsArgs&, cudaStream_t);
Launch gu_launch(int ng, int nu) {
    switch ((ng << 8) | nu) {
#define GU(NG, NU) case ((NG) << 8) | (NU): return launch_gu<NG, NU>
        GU(40, 40); GU(40, 42); GU(40, 44); GU(42, 42); GU(42, 44); GU(42, 46); GU(44, 44); GU(44, 46); GU(44, 50); GU(46, 50);
        GU(46, 52); GU(46, 54); GU(46, 56); GU(48, 48); GU(48, 50); GU(48, 52); GU(48, 54); GU(48, 56); GU(50, 52); GU(50, 54);
        GU(54, 56);
#undef GU
        default: return nullptr;
    }
}
template<int Rows, int K, int... N>
Launch one_launch(int n) {
    Launch at_n = nullptr;
    ((n == N ? (void) (at_n = launch_one<N, Rows, K>) : (void) 0), ...);
    return at_n;
}
Launch pick(const DenseRowsArgs& a) {
    if (a.T != kT) return nullptr;
    if (a.n_mat == 2) return a.rows == kF && a.K == kE ? gu_launch(a.n, a.n1) : nullptr;
    if (a.rows == kE && a.K == kF) return one_launch<kE, kF, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58>(a.n);
    if (a.rows == kE && a.K == kQd) return one_launch<kE, kQd, 40, 42, 44, 46, 48, 52, 54, 56, 58, 60>(a.n);
    if (a.rows == kQgkv && a.K == kE) return one_launch<kQgkv, kE, 52, 54, 56, 58, 60>(a.n);
    if (a.rows == kDraftQkv && a.K == kE) return one_launch<kDraftQkv, kE, 40, 42, 44, 46, 48>(a.n);
    if (a.rows == kDraftKv && a.K == kE) return one_launch<kDraftKv, kE, 40, 42, 44, 46, 48>(a.n);
    if (a.rows == kDraftConv && a.K == kE) return one_launch<kDraftConv, kE, 40, 42, 44, 46, 48>(a.n);
    if (a.rows == kE && a.K == kE) return one_launch<kE, kE, 40, 42, 44, 46, 48>(a.n);
    return nullptr;
}

}  // namespace

bool launch_dense_rows(const DenseRowsArgs& a, cudaStream_t st) {
    const Launch launch = pick(a);
    if (launch) launch(a, st);
    return launch != nullptr;
}

int dense_rows_parts(const DenseRowsArgs& a) { return !pick(a) ? 1 : a.n_mat == 2 ? 2 : kRowsParts; }

}  // namespace basalt::models::museglimmer::stq_detail
