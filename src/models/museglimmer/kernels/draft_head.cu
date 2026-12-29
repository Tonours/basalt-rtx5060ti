// src/models/museglimmer/kernels/draft_head.cu - see include/basalt/models/museglimmer/draft_head.hpp. Up to 16 rows take four
// launches: every token's approximate product, a chunk's best few kept for each row; a row's candidates, by one threshold; their
// exact products; the row's best tokens in order.
#include "basalt/models/museglimmer/draft_head.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
namespace nv4 = basalt::kernels::nvfp4p;

constexpr int kRowsTile = 16;                                                  // rows of a launch: a product's 8 columns, twice
constexpr int kTile = 16, kWarps = kDraftHeadChunk / kTile;                    // tokens of a warp: a product's rows
constexpr int kWords4 = kDraftHeadDims4 / 64, kWords2 = kDraftHeadDims2 / 128; // a lane's 16-byte words of its tile's codes
constexpr int kWords = kWords4 + kWords2;
constexpr int kSteps4 = 2 * kWords4, kSteps = kSteps4 + 4 * kWords2;           // products of 32 dimensions
constexpr int kChunkBytes = kDraftHeadChunk * kDraftHeadTokenBytes;
constexpr int kTop = 4;                                                        // tokens a chunk offers a row
constexpr int kMaxChunks = 2048;
constexpr int kGroup = 8;                                                      // candidates of a block's turn: a warp each
constexpr float kUnit = 32768.f, kScoreMax = 500.f;                            // a score's fixed point, its range
constexpr int kSlotBits = 7;                                                   // a key: the score, then the token's slot in its chunk
constexpr int kNone = INT_MIN;
static_assert(kDraftHeadChunk == 1 << kSlotBits && kDraftHeadKeep % kGroup == 0);

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer draft head ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// ---- every token's approximate product

// The rows' coordinates as the products read them, and the chunk's scores.
struct ScoreShared {
    uint2 b[kSteps][2][32];
    float z0[kRowsTile], unit[2][kRowsTile], mid[2][kRowsTile];   // coordinate 0; a band's int8 unit, its codes' middle times the row's sum
    int key[2][kRowsTile][kDraftHeadChunk];
};

// Row r's coordinates to int8, a unit a band. A lane takes one dimension of every 32.
__device__ __forceinline__ void stage_row(ScoreShared& s, const float* z, int r, bool on, int lane) {
    float v[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) v[i] = on ? z[1 + 32 * i + lane] : 0.f;
    const int g = r & 7, at = (4 * g + ((lane & 15) >> 2)) * 8 + ((lane >> 4) << 2) + (lane & 3);
#pragma unroll
    for (int band = 0; band < 2; ++band) {
        const int i0 = band ? kSteps4 : 0, i1 = band ? kSteps : kSteps4;
        float top = 0.f;
#pragma unroll
        for (int i = i0; i < i1; ++i) top = fmaxf(top, fabsf(v[i]));
        top = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(top)));
        const float inv = top > 0.f ? 127.f / top : 0.f;
        int sum = 0;
#pragma unroll
        for (int i = i0; i < i1; ++i) {
            const int q = __float2int_rn(v[i] * inv);
            sum += q;
            reinterpret_cast<int8_t*>(s.b[i][r >> 3])[at] = (int8_t) q;
        }
        sum = __reduce_add_sync(0xffffffffu, sum);
        if (lane == 0) s.unit[band][r] = top / 127.f, s.mid[band][r] = (band ? 1.5f : 7.5f) * (float) sum;
    }
    if (lane == 0) s.z0[r] = on ? z[0] : 0.f;
}

// A lane's part of its warp's tile of a chunk. Plain reads: the ones issued ahead of a wait stay there.
struct Codes {
    uint4 w[kWords], n;
};
__device__ __forceinline__ Codes load_codes(const uint8_t* factor, int chunk, int warp, int lane) {
    const uint4* c = reinterpret_cast<const uint4*>(factor + (size_t) chunk * kChunkBytes);
    Codes v;
#pragma unroll
    for (int i = 0; i < kWords; ++i) v.w[i] = c[(warp * kWords + i) * 32 + lane];
    v.n = c[kWarps * kWords * 32 + warp * 8 + (lane >> 2)];
    return v;
}

struct ScoreArgs {
    const uint8_t* factor;
    const float* z;
    int64_t ld_z;
    int n_rows, n_vocab, n_chunks;
    int4* top;   // [rows][chunks] a chunk's best keys for a row, best first
};

__device__ __forceinline__ void stage_rows(const ScoreArgs& a, ScoreShared& s, int warp, int lane) {
#pragma unroll
    for (int r = warp; r < kRowsTile; r += kWarps) stage_row(s, a.z + (int64_t) r * a.ld_z, r, r < a.n_rows, lane);
    __syncthreads();
}

// Row r's best kTop keys of the turn's chunk.
__device__ __forceinline__ int4 best_keys(const int (&key)[kDraftHeadChunk], int lane) {
    int k[4], best[kTop];
#pragma unroll
    for (int j = 0; j < 4; ++j) k[j] = key[lane + 32 * j];
#pragma unroll
    for (int n = 0; n < kTop; ++n) {
        best[n] = __reduce_max_sync(0xffffffffu, max(max(k[0], k[1]), max(k[2], k[3])));
#pragma unroll
        for (int j = 0; j < 4; ++j) k[j] = k[j] == best[n] ? kNone : k[j];
    }
    return make_int4(best[0], best[1], best[2], best[3]);
}

// Chunks block, block + blocks, ...: `next` is the first one's codes; a chunk's are read while the one before it is scored.
__device__ __forceinline__ void score_chunks(const ScoreArgs& a, ScoreShared& s, Codes next, int block, int blocks, int warp, int lane) {
    const int g = lane >> 2, t = lane & 3, halves = a.n_rows > 8 ? 2 : 1;
    float z0[4], unit[2][4], mid[2][4];   // of rows 2 t, 2 t + 1, then 8 further
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 2 * t + (i & 1) + 8 * (i >> 1);
        z0[i] = s.z0[r];
#pragma unroll
        for (int band = 0; band < 2; ++band) unit[band][i] = s.unit[band][r], mid[band][i] = s.mid[band][r];
    }
    int turn = 0;
#pragma unroll 1
    for (int c = block; c < a.n_chunks; c += blocks, turn ^= 1) {
        const Codes w = next;
        if (c + blocks < a.n_chunks) next = load_codes(a.factor, c + blocks, warp, lane);
        int acc[2][2][4] = {};
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const int band = i < kSteps4 ? 0 : 1, j = band ? kWords4 + (i - kSteps4) / 4 : i / 2;
            const int sh = band ? 2 * ((i - kSteps4) & 3) : 4 * (i & 1);
            const uint32_t m = band ? 0x03030303u : 0x0f0f0f0fu;
            const uint32_t x[4] = {(w.w[j].x >> sh) & m, (w.w[j].y >> sh) & m, (w.w[j].z >> sh) & m, (w.w[j].w >> sh) & m};
            mma_s8(acc[0][band], x, s.b[i][0][lane]);
            if (halves == 2) mma_s8(acc[1][band], x, s.b[i][1][lane]);
        }
        const uint32_t num[2][2] = {{w.n.x, w.n.y}, {w.n.z, w.n.w}};
#pragma unroll
        for (int e = 0; e < 2; ++e) {   // tokens g and g + 8 of the tile
            const float2 ab = __half22float2(*reinterpret_cast<const __half2*>(&num[e][0])), sc = __half22float2(*reinterpret_cast<const __half2*>(&num[e][1]));
            const int slot = warp * kTile + g + 8 * e;
            const bool in = slot * a.n_chunks + c < a.n_vocab;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= 2 && halves == 1) break;
                const float p4 = ((float) acc[i >> 1][0][2 * e + (i & 1)] - mid[0][i]) * unit[0][i];
                const float p2 = ((float) acc[i >> 1][1][2 * e + (i & 1)] - mid[1][i]) * unit[1][i];
                const float v = fmaf(sc.x, p4, fmaf(sc.y, p2, fmaf(ab.x, z0[i], ab.y)));
                const int q = __float2int_rd(fminf(fmaxf(v, -kScoreMax), kScoreMax) * kUnit);
                s.key[turn][2 * t + (i & 1) + 8 * (i >> 1)][slot] = in ? (int) ((unsigned) q << kSlotBits) | slot : kNone;
            }
        }
        __syncthreads();   // past it no warp reads the other turn's keys
#pragma unroll 1
        for (int r = warp; r < a.n_rows; r += kWarps) {
            const int4 best = best_keys(s.key[turn][r], lane);
            if (lane == 0) a.top[r * a.n_chunks + c] = best;
        }
    }
}

__global__ void __launch_bounds__(32 * kWarps, 2) draft_head_score_kernel(ScoreArgs a) {
    __shared__ ScoreShared s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const Codes first = load_codes(a.factor, blockIdx.x, warp, lane);   // constant: ahead of the wait
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_rows(a, s, warp, lane);
    score_chunks(a, s, first, blockIdx.x, gridDim.x, warp, lane);
}

// ---- a row's candidates

constexpr int kCollectThreads = 512, kCollectWarps = kCollectThreads / 32, kHeld = kTop * kMaxChunks / kCollectThreads;

struct CollectArgs {
    const int4* top;
    int n_chunks;
    int32_t *list, *count;   // [rows][kDraftHeadKeep] a row's candidates, [rows] how many
};

// How many of the block's keys reach `floor`, a score in fixed point; each warp's own number stays in cnt.
__device__ __forceinline__ int count_from(const int (&k)[kHeld], int floor, int (&cnt)[kCollectWarps], int warp, int lane) {
    int n = 0;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) n += (k[j] >> kSlotBits) >= floor;
    n = __reduce_add_sync(0xffffffffu, n);
    if (lane == 0) cnt[warp] = n;
    __syncthreads();
    return __reduce_add_sync(0xffffffffu, lane < kCollectWarps ? cnt[lane] : 0);
}

__device__ __forceinline__ void collect_row(const CollectArgs& a, int (&cnt)[2][kCollectWarps], int r, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    int k[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; j += kTop) {
        const int c = tid + kCollectThreads * (j / kTop);
        const int4 v = c < a.n_chunks ? a.top[r * a.n_chunks + c] : make_int4(kNone, kNone, kNone, kNone);
        k[j] = v.x, k[j + 1] = v.y, k[j + 2] = v.z, k[j + 3] = v.w;
    }
    int best = kNone;
#pragma unroll
    for (int j = 0; j < kHeld; j += kTop) best = max(best, k[j]);
    best = __reduce_max_sync(0xffffffffu, best);
    if (lane == 0) cnt[0][warp] = best;
    __syncthreads();
    best = __reduce_max_sync(0xffffffffu, lane < kCollectWarps ? cnt[0][lane] : kNone) >> kSlotBits;
    __syncthreads();

    // The lowest floor within the margin that keeps no more than the list holds.
    int lo = max(best - (int) (kDraftHeadMargin * kUnit), (kNone >> kSlotBits) + 1), hi = best + 1, turn = 0;
    int n = count_from(k, lo, cnt[turn], warp, lane);
    if (n > kDraftHeadKeep) {
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            turn ^= 1;
            if (count_from(k, mid, cnt[turn], warp, lane) > kDraftHeadKeep) lo = mid;
            else hi = mid;
        }
        lo = hi;
        turn ^= 1;
        n = count_from(k, lo, cnt[turn], warp, lane);
    }
    int at = 0;
    for (int w = 0; w < warp; ++w) at += cnt[turn][w];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const bool in = (k[j] >> kSlotBits) >= lo;
        const unsigned m = __ballot_sync(0xffffffffu, in);
        if (in)
            a.list[r * kDraftHeadKeep + at + __popc(m & ((1u << lane) - 1u))] =
                (k[j] & (kDraftHeadChunk - 1)) * a.n_chunks + tid + kCollectThreads * (j / kTop);
        at += __popc(m);
    }
    if (tid == 0) a.count[r] = n;
}

__global__ void __launch_bounds__(kCollectThreads, 1) draft_head_collect_kernel(CollectArgs a) {
    __shared__ int cnt[2][kCollectWarps];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    collect_row(a, cnt, blockIdx.x, threadIdx.x);
}

// ---- their exact products

// A scale as a bf16 pair (exact).
__device__ __forceinline__ uint32_t ue4m3_bf16(uint8_t b) {
    const uint32_t h = __float_as_uint(__half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3)))) >> 16;
    return h | h << 16;
}

struct ExactArgs {
    const uint8_t *codes, *scales, *exact_scales;   // the head's planes, and optional row-major scales for tok < exact_rows
    const float* head_scale;
    const uint16_t* x;               // bf16 [rows][K]
    int K, n_rows, exact_rows;
    const int32_t *list, *count;
    float* exact;                    // [rows][kDraftHeadKeep] the candidates' products
};

// The rows' candidates in turns of kGroup, a row's turns after the one's before it.
struct Turns {
    int first[kRowsTile + 1], n[kRowsTile];
};
__device__ __forceinline__ void stage_turns(const ExactArgs& a, Turns& s, int tid) {
    if (tid < kRowsTile) s.n[tid] = tid < a.n_rows ? a.count[tid] : 0;
    __syncthreads();
    if (tid == 0) {
        s.first[0] = 0;
        for (int r = 0; r < kRowsTile; ++r) s.first[r + 1] = s.first[r] + (s.n[r] + kGroup - 1) / kGroup;
    }
    __syncthreads();
}

// A lane's part of token tok's product with the state in x.
__device__ __forceinline__ float token_product(const ExactArgs& a, const uint4* x, int tok, int lane) {
    const uint2* w = reinterpret_cast<const uint2*>(a.codes + (size_t) tok * (a.K >> 1));
    const uint8_t* ex = (a.exact_scales && tok < a.exact_rows) ? (a.exact_scales + (size_t) tok * (a.K >> 4)) : nullptr;
    float acc = 0.f;
    for (int g = lane; g < a.K >> 4; g += 32) {   // groups of 16 under one scale
        const uint2 c = __ldg(w + g);
        const uint32_t sc = ue4m3_bf16(__ldg(ex ? ex + g : a.scales + nv4::scale_index(tok, g, a.K)));
        const uint4 x0 = x[2 * g], x1 = x[2 * g + 1];
        const uint32_t b[2][4] = {{x0.x, x0.y, x0.z, x0.w}, {x1.x, x1.y, x1.z, x1.w}};
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            unsigned v[4];   // the weights as bf16 pairs, exact
            bk::e2m1x8_bf16x2_scaled(e ? c.y : c.x, sc, v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc = fmaf(__uint_as_float(v[i] << 16), __uint_as_float(b[e][i] << 16), acc);
                acc = fmaf(__uint_as_float(v[i] & 0xffff0000u), __uint_as_float(b[e][i] & 0xffff0000u), acc);
            }
        }
    }
    return acc;
}

// Turns block, block + blocks, ...: a warp a candidate, the turn's row in shared memory.
__device__ __forceinline__ void exact_turns(const ExactArgs& a, const Turns& s, uint4* row, int block, int blocks, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    int held = -1, r = 0;
#pragma unroll 1
    for (int turn = block; turn < s.first[kRowsTile]; turn += blocks) {
        while (turn >= s.first[r + 1]) ++r;
        if (held != r) {
            __syncthreads();
            const uint4* src = reinterpret_cast<const uint4*>(a.x + (size_t) r * a.K);
            for (int i = tid; i < a.K / 8; i += 32 * kGroup) row[i] = src[i];
            held = r;
            __syncthreads();
        }
        const int c = (turn - s.first[r]) * kGroup + warp;
        if (c >= s.n[r]) continue;
        float acc = token_product(a, row, a.list[r * kDraftHeadKeep + c], lane);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) a.exact[r * kDraftHeadKeep + c] = acc * *a.head_scale;
    }
}

__global__ void __launch_bounds__(32 * kGroup) draft_head_exact_kernel(ExactArgs a) {
    extern __shared__ __align__(16) uint4 row[];   // [K / 8]
    __shared__ Turns turns;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_turns(a, turns, threadIdx.x);
    exact_turns(a, turns, row, blockIdx.x, gridDim.x, threadIdx.x);
}

// ---- a row's best tokens

struct OrderArgs {
    const int32_t *list, *count;
    const float* exact;
    int top_k;
    float* out;   // [rows][kLogprobStride]
};

// A float's order as an int's, both ways; kNone is under every number's.
__device__ __forceinline__ int ordered(int v) { return v >= 0 ? v : v ^ INT_MAX; }

// Row r's candidates on one warp, the best taken one at a time: the largest product, then the lowest id.
__device__ __forceinline__ void order_row(const OrderArgs& a, int r, int lane) {
    constexpr int kEach = kDraftHeadKeep / 32;
    const int n = a.count[r];
    int key[kEach], id[kEach];
#pragma unroll
    for (int j = 0; j < kEach; ++j) {
        const int c = lane + 32 * j;
        key[j] = c < n ? ordered(__float_as_int(a.exact[r * kDraftHeadKeep + c])) : kNone;
        id[j] = c < n ? a.list[r * kDraftHeadKeep + c] : INT_MAX;
    }
    float* out = a.out + (size_t) r * bk::kLogprobStride;
    float best = 0.f;
#pragma unroll 1
    for (int k = 0; k < a.top_k; ++k) {
        int top = kNone, who = INT_MAX;
#pragma unroll
        for (int j = 0; j < kEach; ++j) top = max(top, key[j]);
        top = __reduce_max_sync(0xffffffffu, top);
#pragma unroll
        for (int j = 0; j < kEach; ++j) who = key[j] == top ? min(who, id[j]) : who;
        who = __reduce_min_sync(0xffffffffu, who);
#pragma unroll
        for (int j = 0; j < kEach; ++j) key[j] = id[j] == who ? kNone : key[j];
        const float v = __int_as_float(ordered(top));
        if (k == 0) best = v;
        if (lane == 0) out[2 + 2 * k] = __int_as_float(top == kNone ? -1 : who), out[3 + 2 * k] = top == kNone ? -INFINITY : v - best;
    }
    if (lane == 0) out[0] = -INFINITY, out[1] = best;
}

__global__ void __launch_bounds__(32) draft_head_order_kernel(OrderArgs a) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    order_row(a, blockIdx.x, threadIdx.x);
}

struct Scratch {
    int4* top;
    int32_t *list, *count;
    float* exact;
};
template <class A>
Scratch lay(int64_t rows, A&& take) {
    Scratch s;
    s.top = static_cast<int4*>(take(kRowsTile * (size_t) (rows / kDraftHeadChunk) * sizeof(int4)));
    s.list = static_cast<int32_t*>(take(kRowsTile * kDraftHeadKeep * sizeof(int32_t)));
    s.exact = static_cast<float*>(take(kRowsTile * kDraftHeadKeep * sizeof(float)));
    s.count = static_cast<int32_t*>(take(kRowsTile * sizeof(int32_t)));
    return s;
}

int resident(const void* kernel, int threads, int smem) {
    int dev = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem);
    return std::max(1, sms * per_sm);
}

}  // namespace

std::size_t draft_head_scratch_bytes(int64_t rows) noexcept {
    size_t n = 0;
    lay(rows, [&](size_t bytes) -> void* {
        n += (bytes + 255) / 256 * 256;
        return nullptr;
    });
    return n;
}

void draft_head_logprobs(const DraftHead& h, const float* z, int64_t ld_z, const void* head_planes, const float* head_scale,
                         const void* x_bf16, int64_t K, int n_rows, int n_vocab, int top_k, float* out_lp, void* scratch,
                         void* stream, const uint8_t* exact_scales, int64_t exact_rows) {
    if (n_rows <= 0) return;
    if (top_k < 1 || top_k > std::min(bk::kLogprobMaxTop, kDraftHeadKeep) || h.rows % kDraftHeadChunk || h.rows / kDraftHeadChunk > kMaxChunks ||
        K % 512 || n_vocab > h.rows)
        throw std::invalid_argument("museglimmer draft head: unsupported shape");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    uint8_t* at = static_cast<uint8_t*>(scratch);
    const Scratch s = lay(h.rows, [&](size_t bytes) -> void* {
        uint8_t* p = at;
        at += (bytes + 255) / 256 * 256;
        return p;
    });
    const int n_chunks = (int) (h.rows / kDraftHeadChunk);
    const auto* codes = static_cast<const uint8_t*>(head_planes);
    const size_t row_bytes = (size_t) K * 2;
    const int score_grid = std::min(n_chunks, resident((const void*) draft_head_score_kernel, 32 * kWarps, 0));
    const int exact_grid = std::min(kRowsTile * kDraftHeadKeep / kGroup, resident((const void*) draft_head_exact_kernel, 32 * kGroup, (int) row_bytes));
    for (int r0 = 0; r0 < n_rows; r0 += kRowsTile) {
        const int n = std::min(kRowsTile, n_rows - r0);
        const ScoreArgs sa{h.factor, z + (size_t) r0 * ld_z, ld_z, n, n_vocab, n_chunks, s.top};
        const CollectArgs ca{s.top, n_chunks, s.list, s.count};
        const ExactArgs ea{codes, codes + nv4::scale_offset(h.rows, K), exact_scales, head_scale,
                           static_cast<const uint16_t*>(x_bf16) + (size_t) r0 * K, (int) K, n,
                           (int) std::min<int64_t>(exact_rows, h.rows), s.list, s.count, s.exact};
        const OrderArgs oa{s.list, s.count, s.exact, top_k, out_lp + (size_t) r0 * bk::kLogprobStride};
        bk::launch_pdl(draft_head_score_kernel, dim3((unsigned) score_grid), dim3(32 * kWarps), 0, st, sa);
        bk::launch_pdl(draft_head_collect_kernel, dim3((unsigned) n), dim3(kCollectThreads), 0, st, ca);
        bk::launch_pdl(draft_head_exact_kernel, dim3((unsigned) exact_grid), dim3(32 * kGroup), row_bytes, st, ea);
        bk::launch_pdl(draft_head_order_kernel, dim3((unsigned) n), dim3(32), 0, st, oa);
    }
    check("logprobs");
}

}  // namespace basalt::models::museglimmer
