// src/models/museglimmer/kernels/stq_dense_rows.cu - the STQ PAIR1 products of a full decode window (T = 16) on Muse
// Glimmer's shapes.
//
// A warp holds 64 output rows (32 of a product of few), and a block's warps walk the same quarter of K together over one staged
// copy of the activations and their scales. Every decode kernel sums K so (a quarter's fp32 sum over its blocks of 128 inputs,
// then the four in pairs), so a row's bits do not depend on the window's width. A block leaves its quarter's sum, which the next
// kernel adds to the others' (inner4).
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

// Rows 32 bands kWarps `group` .. of matrix m (Rows x K at rate N) over a quarter of K.
template<int N, int Rows, int K, class Smem>
__device__ __forceinline__ void rows_stage(const DenseRowsArgs& a, int m, int group, int quarter, Smem& sm) {
    using LW = StaticPairWin<N>;
    constexpr int W = N >> 1, kt_n = K / 16, nb = K / kHad, kQ = nb / kRowsParts;   // blocks of 128 inputs a quarter
    constexpr int kBands = kBandsOf<Rows>, kTiles = 2 * kBands;                     // the warp's bands, and tiles of 16 rows
    static_assert(nb % kRowsParts == 0 && Rows % (32 * kBands * kWarps) == 0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int pb = kBands * (group * kWarps + warp);   // the warp's first band
    const LW lw(lane);
    const uint32_t* w0 = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) (kt_n * N);
    const uint2* hi = reinterpret_cast<const uint2*>(a.hi) + (size_t) m * (size_t) (kt_n * 4 * kT);
    const float* inv = a.inv + (size_t) m * (size_t) (nb * kT);
    unsigned long long once;   // a window reads the weights once: they leave the cache first
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(once));

    const int b0 = quarter * kQ, b1 = b0 + kQ, h0 = 2 * b0, h1 = 2 * b1;   // blocks of 128 inputs, and stages of 64
    const auto weights = [&](int h, int slot) {
#pragma unroll
        for (int bd = 0; bd < kBands; ++bd) {
            const uint4* s = reinterpret_cast<const uint4*>(w0 + (size_t) (bd * kt_n + kHalf * h) * (size_t) N);
            uint4* d = reinterpret_cast<uint4*>(sm.w[warp][slot][bd]);
#pragma unroll
            for (int i = lane; i < N; i += 32) cp_async_evict_16(d + i, s + i, once);
        }
    };
    const auto activations = [&](int h, int slot) {
        const uint4* s = reinterpret_cast<const uint4*>(hi + (size_t) (kHalf * h) * (4 * kT));
        uint4* d = reinterpret_cast<uint4*>(sm.x[slot]);
        for (int i = tid; i < kHalf * 4 * kT / 2; i += 32 * kWarps) cp_async_cg_16(d + i, s + i);
        if (tid < kT / 4) cp_async_cg_16(sm.inv[slot] + 4 * tid, inv + (size_t) (h >> 1) * kT + 4 * tid);
    };
    // The feed-forward's products let the kernel after them in from their start: it holds its constants, and stands on what this
    // one's last blocks leave free, when they end.
    constexpr bool kFeedForward = Rows == kF || K == kF;
    if constexpr (kFeedForward) bk::pdl_launch_dependents();
    weights(h0, 0);
    cp_async_commit();
    weights(h0 + 1, 1);
    cp_async_commit();
    bk::pdl_wait();
    activations(h0, 0);
    cp_async_commit();
    activations(h0 + 1, 1);
    cp_async_commit();

    float sum[kTiles][kG][4] = {};
    int xs = 0;   // the activations' stage of this half
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        uint32_t d[kTiles][kG][2] = {};
        float2 s[kG];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int h = 2 * b + half;
            if (h > h0) {   // the warp is done with the stage before this one
                if (h + 1 < h1) weights(h + 1, half ^ 1), activations(h + 1, xs == kActStages - 1 ? 0 : xs + 1);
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
    if constexpr (!kFeedForward) bk::pdl_launch_dependents();
    float* out = a.out + (size_t) (quarter * a.n_mat + m) * (size_t) (kT * Rows) + 32 * pb + gid;
#pragma unroll
    for (int r = 0; r < kTiles; ++r)
#pragma unroll
        for (int g = 0; g < kG; ++g)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float* p = out + (size_t) (8 * g + 2 * tig + c) * Rows + 16 * r;
                p[0] = sum[r][g][c], p[8] = sum[r][g][2 + c];
            }
}

constexpr int kGuGroups = kF / (32 * kBandsOf<kF> * kWarps);

template<int NG, int NU>
__global__ void __launch_bounds__(32 * kWarps) stq_rows_gu_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ RowsSmem<(NG > NU ? NG : NU), kBandsOf<kF>> sm;
    const int bx = blockIdx.x;
    if (bx < kGuGroups) rows_stage<NG, kF, kE>(a, 0, bx, blockIdx.y, sm);
    else rows_stage<NU, kF, kE>(a, 1, bx - kGuGroups, blockIdx.y, sm);
}

template<int N, int Rows, int K>
__global__ void __launch_bounds__(32 * kWarps) stq_rows_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ RowsSmem<N, kBandsOf<Rows>> sm;
    rows_stage<N, Rows, K>(a, 0, blockIdx.x, blockIdx.y, sm);
}

// `groups` of rows by the quarters of K. In a grid of one wave no SM may take more than its share of the blocks, however early it
// is free: the launch asks for the shared memory that leaves room for no more, up to the most a kernel gets by default.
template<class Kernel>
void launch_wave(Kernel kernel, int groups, size_t smem, const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grid(groups, kRowsParts);
    const int sms = current_device_sm_count(), blocks = (int) (grid.x * grid.y), share = (blocks + sms - 1) / sms;
    const size_t most = std::min<size_t>((size_t) current_device_smem_per_sm() / (size_t) (share + 1) + 16, 48 * 1024);
    bk::launch_pdl(kernel, grid, dim3(32 * kWarps), most > smem ? (most - smem + 15) / 16 * 16 : 0, st, a);
}

template<int NG, int NU>
void launch_gu(const DenseRowsArgs& a, cudaStream_t st) {
    launch_wave(stq_rows_gu_kernel<NG, NU>, 2 * kGuGroups, sizeof(RowsSmem<(NG > NU ? NG : NU), kBandsOf<kF>>), a, st);
}
template<int N, int Rows, int K>
void launch_one(const DenseRowsArgs& a, cudaStream_t st) {
    launch_wave(stq_rows_kernel<N, Rows, K>, Rows / (32 * kBandsOf<Rows> * kWarps), sizeof(RowsSmem<N, kBandsOf<Rows>>), a, st);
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

int dense_rows_parts(const DenseRowsArgs& a) { return pick(a) ? kRowsParts : 1; }

}  // namespace basalt::models::museglimmer::stq_detail
