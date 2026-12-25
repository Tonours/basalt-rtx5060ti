// src/models/museglimmer/kernels/stq_prompt_tile.cu - a strip of a dense STQ matrix's rows times a prompt chunk's NVFP4 rows
// (W4A4) on the FP4 GEMM tile of prefill/fp4_dense, with what stands between two products of a layer in its epilogue and
// the next strip's weights decoded beside it.
//
// A block takes every tile of its share in turn, so the stages of the next tile fill while the outputs of the last one leave
// the accumulators.  A consumer warp holds 128 weight rows, one Hadamard block of the output, of 32 tokens: the output turn,
// the SwiGLU and the next product's input turn need no other warp.  One warp produces; the others of its groups have no part in
// the product and decode rows of the strip after this one, more of them in a tile of half the tokens.
#include "stq_prompt_internal.cuh"
#include "stq_prompt_strip.cuh"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "prefill/fp4_dense_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

using fp4d::kBT, fp4d::kK64, fp4d::kScaleSlots, fp4d::kStages;
constexpr int kTileRows = kHad;            // weight rows of a tile
constexpr int kMmaRows = kTileRows / 8;    // a consumer warp's 8-row fragments
constexpr int kConsumerWarps = 8;          // each with BT / 8 tokens
template <int BT> constexpr int kHelperWarps = BT == kBT ? 3 : 7;
template <int BT> constexpr int kTileThreads = 32 * (1 + kHelperWarps<BT> + kConsumerWarps);
constexpr float kHadScale = 0.08838834764831845f;

struct TileArgs {
    fp4d::TmaDesc a_codes, a_scales, b_codes, b_scales;
    const float* gs;          // the activation's token scales
    int K, tokens, tok_tiles, tiles;
    int row0;                 // the strip's first row in its matrix
    const uint16_t* svh;      // the matrix's output signs, from the strip's first row
    void* dst;                // token t's outputs from the strip's first row at t * ld: BF16, or FP32 (Turned)
    int64_t ld;
    float* sums;              // Rows: the outputs' sums of squares by 128 rows of the matrix, [tokens][cols / 128]
    const uint16_t* gate;     // Down: Gate's outputs, [tokens][ld]
    const uint16_t* suh;      // Down: the next product's input signs, from the strip's first row
    uint8_t* codes;           // Down: the next product's codes, [tokens][cols / 2]
    uint16_t* steps;          // Down: and their steps, [tokens][cols / 16]
    int cols;                 // Rows: the matrix's rows; Down: the next product's columns
    DequantNv4Args next;      // the strip to decode beside the product (strip_rows 0: none)
};

template <int BT>
struct alignas(128) TileShared {
    alignas(128) uint8_t a_codes[kStages][BT * 64];
    alignas(128) uint8_t b_codes[kStages][kTileRows * 64];
    alignas(16) uint32_t a_scale4[kScaleSlots][BT * 4];
    alignas(16) uint8_t b_scales[kStages][kTileRows * kK64 * 4];
    alignas(16) float gs[BT];
    alignas(16) uint16_t svh[kTileRows];
    alignas(16) uint16_t suh[kTileRows];
    alignas(8) uint64_t full[kStages];
    alignas(8) uint64_t empty[kStages];
    alignas(8) uint64_t side_in;    // gs, svh and suh of the tile are in
    alignas(8) uint64_t tile_out;   // every consumer warp has left the tile's epilogue
    StripRing<4> strip[kHelperWarps<BT>];
};

// ---- The turns over a token's 128 rows, 32 in each of four lanes -----------------------------------------------------

// Butterflies over the index of v.
__device__ __forceinline__ void had32(float (&v)[32]) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (!(i & s)) {
                const float a = v[i], b = v[i | s];
                v[i] = a + b;
                v[i | s] = a - b;
            }
}

// Butterflies between the lanes that differ in `bit`, by halves: a lane keeps the values whose index bit `cut` is its own bit
// and gets its partner's.  After it that index bit counts the former lane bit, the lane bit the former index bit, and in a
// lane with the bit set the differences (index bit 1) are of the other sign: the caller's next factor holds it.
__device__ __forceinline__ void had_lanes(float (&v)[32], int lane, int bit, int cut) {
    const bool hi = (lane & bit) != 0;
#pragma unroll
    for (int i = 0; i < 32; ++i)
        if (!(i & cut)) {
            const float x = v[i], y = v[i | cut];
            const float keep = hi ? y : x, got = __shfl_xor_sync(0xffffffffu, hi ? x : y, bit);
            v[i] = keep + got;
            v[i | cut] = keep - got;
        }
}

// A token's sums as the accumulators hold them (v[2 f + e]: row 8 f + 2 l + e, l = lane & 3) to the turned rows 32 l + r, held at
// out_at(r) with the sign out_sign(r).
__device__ __forceinline__ void turn_out(float (&v)[32], int lane) {
    had32(v);
    had_lanes(v, lane, 1, 8);
    had_lanes(v, lane, 2, 16);
}
__host__ __device__ constexpr int out_at(int r) { return (r & 1) | (((r >> 3) & 3) << 1) | (((r >> 1) & 3) << 3); }
__device__ __forceinline__ float out_sign(int r, int lane) {
    return (((r >> 1) & lane & 1) ^ ((r >> 2) & (lane >> 1) & 1)) ? -1.0f : 1.0f;
}

// Rows 32 l + r at w[r] to the turned rows 16 (l + 4 j) + i at w[16 j + i], the 16 rows of each j of one sign.
__device__ __forceinline__ void turn_in(float (&w)[32], int lane) {
    had32(w);
    had_lanes(w, lane, 1, 16);
    had_lanes(w, lane, 2, 16);
}
__device__ __forceinline__ float in_sign(int j, int lane) { return ((lane >> 1) & (lane ^ j) & 1) ? -1.0f : 1.0f; }

// g / (1 + exp(-g)) of a finite g, for a BF16 result: an exponential past the format gives a zero.
__device__ __forceinline__ float silu_ftz(float g) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(g, -1.4426950216293334961f)));
    return __fmul_rn(g, rcp_ftz(__fadd_rn(e, 1.0f)));
}

// Sixteen values rounded to E2M1 in their code_step.
__device__ __forceinline__ uint2 round16(float* x, float sign, uint32_t& step) {
    float m = fabsf(x[0]), inv;
#pragma unroll
    for (int i = 1; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
    step = code_step(m, inv);
    inv *= sign;
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= inv;
    return make_uint2(e2m1x8(x), e2m1x8(x + 8));
}

template <StqTileOut OUT, int BT>
__global__ void __launch_bounds__(kTileThreads<BT>, 1) stq_prompt_tile_kernel(const __grid_constant__ TileArgs p) {
    constexpr int kWarpTokens = BT / kConsumerWarps, kMmaTokens = kWarpTokens / 16, kHelpers = kHelperWarps<BT>;
    constexpr int kFirstConsumer = 32 * (1 + kHelpers), kScaleTiles = kBT / BT;   // token tiles of one packed scale tile
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    TileShared<BT>& sh = *reinterpret_cast<TileShared<BT>*>(shared_bytes);
    const auto map = [](const fp4d::TmaDesc& d) { return reinterpret_cast<const CUtensorMap*>(&d); };
    const int ktiles = p.K / 128;   // even

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            fp4d::mbar_init(&sh.full[s], 1);
            fp4d::mbar_init(&sh.empty[s], kConsumerWarps);
        }
        fp4d::mbar_init(&sh.side_in, 1);
        fp4d::mbar_init(&sh.tile_out, kConsumerWarps);
#pragma unroll
        for (int h = 0; h < kHelpers; ++h) strip_ring_init(sh.strip[h]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    __syncthreads();

    if (threadIdx.x < kFirstConsumer) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
        const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
        if (warp > 0) {
            if (p.next.strip_rows > 0) strip_part(p.next, (int64_t) blockIdx.x * kHelpers + warp - 1, (int64_t) gridDim.x * kHelpers, sh.strip[warp - 1], lane);
            return;
        }
        if (lane != 0) return;
        const int side_at = min(kStages, ktiles - 1);
        int s = 0;   // stages over all tiles
#pragma unroll 1
        for (int i = (int) blockIdx.x, n = 0; i < p.tiles; i += (int) gridDim.x, ++n) {
            // token tiles fastest: the blocks that run together share a weight tile
            const int tok_tile = i % p.tok_tiles, row_tile = i / p.tok_tiles;
#pragma unroll 1
            for (int kt = 0; kt < ktiles; ++kt, ++s) {
                const int stage = s % kStages;
                fp4d::mbar_wait(&sh.empty[stage], 1u ^ ((s / kStages) & 1u));
                constexpr uint32_t kScaleBytes = BT * 16, kTx = BT * 64 + kTileRows * 64 + kTileRows * kK64 * 4;
                // a scale tile covers two stages: fetched on the even one
                const bool load_scales = (kt & 1) == 0;
                fp4d::mbar_expect_tx(&sh.full[stage], load_scales ? kTx + kScaleBytes : kTx);
                fp4d::tma_load_2d(sh.a_codes[stage], map(p.a_codes), kt * 64, tok_tile * BT, &sh.full[stage]);
                fp4d::tma_load_2d(sh.b_codes[stage], map(p.b_codes), kt * 64, row_tile * kTileRows, &sh.full[stage]);
                if (load_scales)
                    fp4d::tma_load_2d(sh.a_scale4[(s / 2) % kScaleSlots], map(p.a_scales), 0,
                                      (tok_tile / kScaleTiles * (p.K / 256) + kt / 2) * 16 + tok_tile % kScaleTiles * (BT / 16), &sh.full[stage]);
                fp4d::tma_load_2d(sh.b_scales[stage], map(p.b_scales), 0, (row_tile * (p.K / 64) + kt * kK64) * 32, &sh.full[stage]);
                if (kt == side_at) {   // the epilogue's row and token factors, once the tile before has left them
                    if (n > 0) fp4d::mbar_wait(&sh.tile_out, (unsigned) (n - 1) & 1u);
                    constexpr bool kSuh = OUT == StqTileOut::Down;
                    constexpr uint32_t kGs = BT * 4, kSigns = kTileRows * 2;
                    fp4d::mbar_expect_tx(&sh.side_in, kGs + (kSuh ? 2 * kSigns : kSigns));
                    bulk_load(sh.gs, p.gs + tok_tile * BT, kGs, &sh.side_in);
                    bulk_load(sh.svh, p.svh + row_tile * kTileRows, kSigns, &sh.side_in);
                    if constexpr (kSuh) bulk_load(sh.suh, p.suh + row_tile * kTileRows, kSigns, &sh.side_in);
                }
            }
        }
        return;
    }

    if constexpr (BT == kBT) asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 184;" ::: "memory");
    const int ct = (int) threadIdx.x - kFirstConsumer;
    const int lane = ct & 31, warp = ct >> 5, l = lane & 3;
    const int a_matrix = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3), a_column_byte = (a_matrix >> 1) * 16;
    // one x4 load supplies two adjacent eight-row weight fragments
    const int b_row_offset = (lane & 7) + (lane >> 4) * 8, b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2), sfb_row = lane >> 2;

    int s = 0;
#pragma unroll 1
    for (int i = (int) blockIdx.x, n = 0; i < p.tiles; i += (int) gridDim.x, ++n) {
        const int tok_tile = i % p.tok_tiles, row_begin = i / p.tok_tiles * kTileRows;
        const int token0 = tok_tile * BT + warp * kWarpTokens;
        float acc[kMmaTokens][kMmaRows][4] = {};
        // the warp's 16-token fragments that hold tokens of the call; every output keeps its own K order
        const auto consume = [&](const auto live) {
#pragma unroll 1
            for (int kt = 0; kt < ktiles; ++kt, ++s) {
                const int stage = s % kStages;
                fp4d::mbar_wait(&sh.full[stage], (s / kStages) & 1u);
#pragma unroll
                for (int k64 = 0; k64 < kK64; ++k64) {
                    unsigned af[kMmaTokens][4], asc[kMmaTokens];
#pragma unroll
                    for (int mm = 0; mm < decltype(live)::value; ++mm) {
                        const int plane_row = warp * kWarpTokens + mm * 16, row = plane_row + a_row_offset;
                        const int lb = k64 * 32 + a_column_byte, pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                        fp4d::ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], fp4d::smem_addr(sh.a_codes[stage] + row * 64 + pb));
                        asc[mm] = sh.a_scale4[(s / 2) % kScaleSlots][(plane_row + sfa_row) * 4 + (kt & 1) * kK64 + k64];
                    }
#pragma unroll
                    for (int m0 = 0; m0 < kMmaRows; m0 += 8) {   // half the rows at a time: the fragments of a half in registers
                        unsigned bf[8][2], bsc[8];
#pragma unroll
                        for (int mn = 0; mn < 8; ++mn) {
                            if ((mn & 1) == 0) {
                                const int row = (m0 + mn) * 8 + b_row_offset;
                                const int lb = k64 * 32 + b_column_byte, pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                                fp4d::ldmatrix_x4(bf[mn][0], bf[mn][1], bf[mn + 1][0], bf[mn + 1][1],
                                                  fp4d::smem_addr(sh.b_codes[stage] + row * 64 + pb));
                            }
                            const int srow = (m0 + mn) * 8 + sfb_row;
                            bsc[mn] = *reinterpret_cast<const unsigned*>(sh.b_scales[stage] + (k64 * 32 + (srow & 31)) * 16 + (srow >> 5) * 4);
                        }
#pragma unroll
                        for (int mm = 0; mm < decltype(live)::value; ++mm)
#pragma unroll
                            for (int mn = 0; mn < 8; ++mn)
                                fp4d::mma_fp4(acc[mm][m0 + mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
                    }
                }
                fp4d::fence_reads_before_refill();
                __syncwarp();
                if (lane == 0) fp4d::mbar_arrive(&sh.empty[stage]);
            }
        };
        const int live = (p.tokens - token0 + 15) / 16;
        if (live > 0) {
            fp4d::with_live<kMmaTokens>(live, consume);
        } else {   // no token of the call: the stages' protocol alone
#pragma unroll 1
            for (int kt = 0; kt < ktiles; ++kt, ++s) {
                fp4d::mbar_wait(&sh.full[s % kStages], (s / kStages) & 1u);
                if (lane == 0) fp4d::mbar_arrive(&sh.empty[s % kStages]);
            }
        }
        fp4d::mbar_wait(&sh.side_in, (unsigned) n & 1u);
        if (live > 0) {
            // the row factors of the lane's 32 turned rows
            float f[32];
#pragma unroll
            for (int r = 0; r < 32; r += 2) {
                const float2 sv = __half22float2(*reinterpret_cast<const __half2*>(sh.svh + 32 * l + r));
                f[r] = sv.x * (out_sign(r, lane) * kHadScale), f[r + 1] = sv.y * (out_sign(r, lane) * kHadScale);
                if constexpr (OUT == StqTileOut::Down) {
                    const float2 su = __half22float2(*reinterpret_cast<const __half2*>(sh.suh + 32 * l + r));
                    f[r] *= su.x * kHadScale, f[r + 1] *= su.y * kHadScale;
                }
            }
#pragma unroll
            for (int q = 0; q < 2 * kMmaTokens; ++q) {   // the thread's tokens: lane / 4 and + 8 of each fragment
                const int tl = warp * kWarpTokens + q * 8 + (lane >> 2), t = tok_tile * BT + tl;
                const bool in = t < p.tokens;
                const float alpha = __fmul_rn(sh.gs[tl], kNv4WScale);
                float v[32];
#pragma unroll
                for (int r = 0; r < 32; ++r) v[r] = __fmul_rn(acc[q >> 1][r >> 1][2 * (q & 1) + (r & 1)], alpha);
                turn_out(v, lane);
                const auto y = [&](int r) { return __fmul_rn(v[out_at(r)], f[r]); };   // row 32 l + r
                const int64_t at = (int64_t) t * p.ld + row_begin + 32 * l;
                if constexpr (OUT == StqTileOut::Turned) {
                    float4* d = reinterpret_cast<float4*>(static_cast<float*>(p.dst) + at);
                    if (in)
#pragma unroll
                        for (int r = 0; r < 32; r += 4) d[r >> 2] = make_float4(y(r), y(r + 1), y(r + 2), y(r + 3));
                } else if constexpr (OUT == StqTileOut::Down) {
                    uint4 g4[4] = {};
                    const uint4* gate = reinterpret_cast<const uint4*>(p.gate + at);
                    if (in)
#pragma unroll
                        for (int g = 0; g < 4; ++g) g4[g] = gate[g];
                    float h[32];
#pragma unroll
                    for (int r = 0; r < 32; r += 2) {
                        const uint4& g = g4[r >> 3];
                        const uint32_t pair = (r & 4) ? ((r & 2) ? g.w : g.z) : ((r & 2) ? g.y : g.x);
                        const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair));
                        h[r] = __fmul_rn(y(r), gv.x), h[r + 1] = __fmul_rn(y(r + 1), gv.y);
                    }
                    turn_in(h, lane);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t step;
                        const uint2 c = round16(h + 16 * j, in_sign(j, lane), step);
                        const int g = (p.row0 + row_begin) / 16 + l + 4 * j;
                        if (in) {
                            *reinterpret_cast<uint2*>(p.codes + (int64_t) t * (p.cols / 2) + 8 * g) = c;
                            p.steps[(int64_t) t * (p.cols / 16) + g] = (uint16_t) step;
                        }
                    }
                } else {
                    uint32_t w[16];
                    float ss = 0.0f;
#pragma unroll
                    for (int r = 0; r < 32; r += 2) {
                        float y0 = y(r), y1 = y(r + 1);
                        if constexpr (OUT == StqTileOut::Gate) y0 = silu_ftz(y0), y1 = silu_ftz(y1);
                        else ss += y0 * y0 + y1 * y1;
                        const __nv_bfloat162 b = __floats2bfloat162_rn(y0, y1);
                        w[r >> 1] = *reinterpret_cast<const uint32_t*>(&b);
                    }
                    uint4* d = reinterpret_cast<uint4*>(static_cast<uint16_t*>(p.dst) + at);
                    if (in)
#pragma unroll
                        for (int g = 0; g < 4; ++g) d[g] = make_uint4(w[4 * g], w[4 * g + 1], w[4 * g + 2], w[4 * g + 3]);
                    if constexpr (OUT == StqTileOut::Rows) {
                        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                        if (p.sums && in && l == 0) p.sums[((int64_t) t * p.cols + p.row0 + row_begin) / kTileRows] = ss;
                    }
                }
            }
        }
        fp4d::fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) fp4d::mbar_arrive(&sh.tile_out);
    }
}

// Codes' steps as one power of two a token and the UE4M3 scales of fp4_dense's activation planes.  A step keeps its three fraction bits
// down to 2^-13 of the token's largest; a smaller one is rounded to the format's subnormals.
__global__ void stq_prompt_steps_kernel(const StqSteps a, int M) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int lane = (int) threadIdx.x & 31, t = (int) blockIdx.x * (int) (blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const bool second = blockIdx.y != 0;
    const int n8 = a.cols / 128, ktiles = a.cols / 256;   // groups of 16 values, eight at a time
    uint8_t* row = (second ? a.act[1] : a.act[0]) + (size_t) M * (size_t) (a.cols / 2) +
                   (size_t) (t / kBT) * (size_t) ktiles * fp4d::kScaleTileBytes + (t % kBT) * 16;
    const uint4* in = reinterpret_cast<const uint4*>(second ? a.steps[1] : a.steps[0]) + (size_t) t * (size_t) n8;
    uint32_t top = 0;
    if (t < M) {
        float ss = 0.0f;
#pragma unroll 1
        for (int i = lane; i < n8; i += 32) {
            const uint4 w = in[i];
            top = max(top, max(max(max(w.x & 0xffffu, w.x >> 16), max(w.y & 0xffffu, w.y >> 16)),
                               max(max(w.z & 0xffffu, w.z >> 16), max(w.w & 0xffffu, w.w >> 16))));
            if (a.sums) ss += a.sums[(size_t) t * (size_t) n8 + (size_t) i];
        }
        top = __reduce_max_sync(0xffffffffu, top);
        const float norm = a.sums ? 1.0f / sqrtf(warp_sum(ss) / (float) a.cols + a.eps) : 1.0f;
        if (lane == 0) (second ? a.gs[1] : a.gs[0])[t] = top >= 64u ? __uint_as_float(((top >> 3) - 7u) << 23) * norm : 0.0f;
    }
    const int base = top >= 64u ? ((int) (top >> 3) - 14) * 8 : 1 << 20;   // a token of zeros has zero scales
    const auto scale = [&](uint32_t step) -> uint32_t {
        const int d = (int) step - base;
        if (d >= 8) return (uint32_t) d;
        const int sh = 1 - (d >> 3);
        return step < 8u || sh > 4 ? 0u : (8u + (step & 7u) + (1u << (sh - 1))) >> sh;
    };
#pragma unroll 1
    for (int i = lane; i < n8; i += 32) {
        const uint4 w = t < M ? in[i] : make_uint4(0, 0, 0, 0);
        const uint32_t lo = scale(w.x & 0xffffu) | (scale(w.x >> 16) << 8) | (scale(w.y & 0xffffu) << 16) | (scale(w.y >> 16) << 24);
        const uint32_t hi = scale(w.z & 0xffffu) | (scale(w.z >> 16) << 8) | (scale(w.w & 0xffffu) << 16) | (scale(w.w >> 16) << 24);
        *reinterpret_cast<uint2*>(row + (size_t) (i >> 1) * fp4d::kScaleTileBytes + (i & 1) * 8) = make_uint2(lo, hi);
    }
}

void ck_tile(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

int this_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) throw std::runtime_error("museglimmer stq_prompt_tile: device");
    return dev;
}

template <StqTileOut OUT, int BT>
void launch_tile(const TileArgs& a, cudaStream_t st) {
    constexpr int kSmem = (int) sizeof(TileShared<BT>);
    static_assert(kSmem <= 99 * 1024, "one block's shared memory");
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    const int dev = this_device();
    if (!configured[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(stq_prompt_tile_kernel<OUT, BT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) != cudaSuccess)
            ck_tile("stq_prompt_tile shared memory");
        configured[dev].store(true, std::memory_order_release);
    }
    bk::launch_pdl(stq_prompt_tile_kernel<OUT, BT>, dim3((unsigned) std::min(a.tiles, stq_prompt_tile_blocks())), dim3(kTileThreads<BT>),
                   (size_t) kSmem, st, a);
    ck_tile("stq_prompt_tile");
}

}  // namespace

int stq_prompt_tile_blocks() {   // one an SM
    static std::atomic<int> known[64];
    const int dev = this_device();
    int n = known[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0)
            throw std::runtime_error("museglimmer stq_prompt_tile: device attribute");
        known[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

int stq_prompt_tile_tokens(int M) { return M <= kBT ? kBT / 2 : kBT; }

DequantNv4Args strip_args(const StqStrip& s) {
    const PairRow pr = pair_row(s.m->rate_n);
    DequantNv4Args a{};
    a.w0 = reinterpret_cast<const uint32_t*>(s.m->trellis);
    a.w_codes = s.at;
    a.w_scales = s.at + nvfp4p::scale_offset(s.rows, s.m->K);
    a.K = (int) s.m->K;
    a.row0 = s.row0;
    a.strip_rows = s.rows;
    a.n = s.m->rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    return a;
}

void stq_prompt_tile(const StqTileProduct& p, const StqStrip& w, const StqStrip* next, int M, cudaStream_t st) {
    const int64_t K = w.m->K;
    const uint8_t* act = static_cast<const uint8_t*>(p.act);
    const int BT = stq_prompt_tile_tokens(M);
    TileArgs a{};
    a.a_codes = fp4d::map_2d(act, K / 2, M, K / 2, 64, BT, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation codes");
    a.a_scales = fp4d::map_2d(act + (size_t) M * (size_t) (K / 2), 256, fp4d::padded(M) / kBT * (K / 256) * 16, 256, 256, BT / 16,
                              CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation scales");
    a.b_codes = fp4d::map_2d(w.at, K / 2, w.rows, K / 2, 64, kTileRows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, "weight codes");
    a.b_scales = fp4d::map_2d(w.at + nvfp4p::scale_offset(w.rows, K), 16, (uint64_t) w.rows * (uint64_t) K / 256, 16, 16, 64,
                              CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "weight scales");
    a.gs = p.gs;
    a.K = (int) K;
    a.tokens = M;
    a.tok_tiles = (M + BT - 1) / BT;
    a.tiles = w.rows / kTileRows * a.tok_tiles;
    a.row0 = w.row0;
    a.svh = w.m->svh + w.row0;
    a.dst = p.dst;
    a.ld = p.ld;
    a.sums = p.sums;
    a.gate = p.gate;
    if (p.out == StqTileOut::Down) a.suh = p.suh + w.row0;
    a.codes = p.codes;
    a.steps = p.steps;
    a.cols = p.cols;
    if (next) a.next = strip_args(*next);
    const auto go = [&]<StqTileOut OUT>() {
        if (BT == kBT) launch_tile<OUT, kBT>(a, st);
        else launch_tile<OUT, kBT / 2>(a, st);
    };
    switch (p.out) {
        case StqTileOut::Rows: go.template operator()<StqTileOut::Rows>(); break;
        case StqTileOut::Turned: go.template operator()<StqTileOut::Turned>(); break;
        case StqTileOut::Gate: go.template operator()<StqTileOut::Gate>(); break;
        case StqTileOut::Down: go.template operator()<StqTileOut::Down>(); break;
    }
}

void stq_prompt_steps(const StqSteps& s, int M, cudaStream_t st) {
    constexpr int kWarps = 8;
    bk::launch_pdl(stq_prompt_steps_kernel, dim3((unsigned) (fp4d::padded(M) / kWarps), s.act[1] ? 2 : 1), dim3(32 * kWarps), 0, st, s, M);
    ck_tile("stq_prompt_steps");
}

}  // namespace basalt::models::museglimmer::stq_detail
