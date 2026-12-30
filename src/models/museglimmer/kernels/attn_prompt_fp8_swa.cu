// src/models/museglimmer/kernels/attn_prompt_fp8_swa.cu - a prompt chunk's sliding-window attention over an FP16 ring
// (AttnPrompt::coded with sh.window > 0 and KvType::F16) on Blackwell sm_120a MXFP8 (m16n8k32.e4m3.e4m3.f32.ue8m0)
// tensor cores.
//
// Once per layer/chunk, `stage_swa_fp8_kernel` reads the chunk's active ring keys [max(0, pos0 - W + 1), pos0 + rows - 1]
// aligned to a fixed 64-key position grid into contiguous per-KV-head planes (handling any ring capacity / wrap):
//   - Keys: per-32-channel MXFP8 (128 E4M3 codes + 4 UE8M0 scales per key, independent of all other keys).
//   - Values: unit-scale E4M3 transposed as [4 sixteens][HD channels][16 keys] (key_at(p) order, matching attn_prompt_fp4).
// Every key's staged bytes depend solely on that key's cell, so splitting a chunk at any position produces bit-identical output.
//
// `attn_prompt_fp8_swa_kernel` assigns 12 warps (384 threads, 1 block/SM, 6 TMA stages in 97.6 KiB SMEM) to 12 consecutive
// positions of one KV head's 16 query heads: one warp per position (warp-uniform SWA window bounds), Q quantized per 32
// channels directly from prepare_query<4> with zero shuffles, Q*K^T and P*V both on m16n8k32.e4m3.e4m3.f32.ue8m0 with
// online FP32 softmax whose per-tile power-of-two weight shift rides in the hardware UE8M0 scale register.
#include "attn_prompt.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int kTile = 64, kGroups = kTile / 8;                   // 64 keys per tile, 8 groups of 8 keys
constexpr int kWarps = 12, kStages = 6;                          // 12 positions per block, 6 TMA pipeline stages
constexpr int kSixteen = 16 * HD;                                // 2048 bytes: 16 keys x 128 channels of E4M3 V
constexpr int kKCodes = kTile * HD;                              // 8192 bytes (8 x 1024B): 64 keys x 128B E4M3 K
constexpr int kVCodes = 4 * kSixteen;                            // 8192 bytes (8 x 1024B): 64 keys transposed E4M3 V
constexpr int kKScales = kTile * (HD / 32);                      // 256 bytes: 64 keys x 4 UE8M0 scale bytes
constexpr int kStageBytes = kKCodes + kVCodes + kKScales;        // 16640 bytes per tile
// Separate stage arrays so every K_codes and V_codes stage is 8192B-aligned (strictly 1024B-aligned for SWIZZLE_128B).
constexpr int kKCodesBase = 0;
constexpr int kVCodesBase = kStages * kKCodes;                   // 49152
constexpr int kKScalesBase = kVCodesBase + kStages * kVCodes;    // 98304
constexpr int kBarsAt = kKScalesBase + kStages * kKScales;       // 99840
constexpr size_t kSmem = kBarsAt + 2 * kStages * sizeof(uint64_t);   // 99936 bytes (97.59 KiB)
static_assert(kKCodes % 1024 == 0 && kVCodes % 1024 == 0 && kKScales % 16 == 0, "TMA alignment");
static_assert(kSmem <= 99 * 1024, "one block an SM");

struct Fp8SwaArgs {
    Queries q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    bool bf16;
    Outputs out;
    int rows, n_kv, window, t_first;
    Blocks blocks;          // of kWarps positions
    MapArg k_codes[2];      // per KV head: [n_tiles * 64][128] uint8, SWIZZLE_128B
    MapArg v_codes[2];      // per KV head: [n_tiles * 8][256] uint32, SWIZZLE_NONE
    MapArg k_scales[2];     // per KV head: [n_tiles][64] uint32, SWIZZLE_NONE
};
static_assert(sizeof(Fp8SwaArgs) <= 4096, "Fp8SwaArgs fits in standard CUDA parameter space");

// c += a x b over 32 elements: 16 rows x 8 cols, E4M3 x E4M3 -> FP32, hardware UE8M0 block scale byte Bid in lane tid=0.
template <unsigned short Bid = 0>
__device__ __forceinline__ void mma_mxfp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                          uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short bid = Bid, tid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(bid), "h"(tid), "r"(sfb), "h"(bid), "h"(tid));
}

template <int Off>
__device__ __forceinline__ uint32_t lds1(unsigned p) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1 + %2];" : "=r"(r) : "r"(p), "n"(Off));
    return r;
}

// UE8M0 scale byte `sb` (2^(sb - 127)) and exact reciprocal `inv` (2^(127 - sb)) mapping `amax` into (224, 448].
__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& sb, float& inv) {
    sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 126) e = 126;   // keep 254 - sb >= 1 so inv is a normal FP32 power of two
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d, float inv) {
    const uint16_t lo = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(c * inv, d * inv), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

// Column p of a sixteen: its key, in the order the scores' fragments hold them (matching attn_prompt_fp4).
__device__ __forceinline__ constexpr int key_at(int p) { return 8 * ((p >> 1) & 1) + 2 * (p >> 2) + (p & 1); }

// ---- Stage active FP16 ring keys and values into contiguous per-KV-head MXFP8/E4M3 planes.
// Grid: (n_tiles, n_kv, 2), Block: 256 threads.
//   blockIdx.z == 0 (K): thread = 32 channels of 1 key -> 4 threads per key, 64 keys per block = 1 tile per block.
//   blockIdx.z == 1 (V): thread = 2 channels of 16 keys -> 64 threads per sixteen, 4 sixteens per block = 1 tile per block.
__global__ void __launch_bounds__(256) stage_swa_fp8_kernel(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                                            const uint8_t* __restrict__ v_in, int64_t v_cs,
                                                            int64_t cap, int64_t k_first, int64_t k_last,
                                                            int64_t t_first, int n_tiles,
                                                            uint8_t* __restrict__ out0, uint8_t* __restrict__ out1) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int h = (int) blockIdx.y;
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    uint8_t* const plane = h ? out1 : out0;
    const size_t k_bytes = (size_t) n_tiles * kKCodes;
    const size_t v_bytes = (size_t) n_tiles * kVCodes;

    if (blockIdx.z == 0) {
        const int local_key = idx >> 2;
        const int blk = idx & 3;
        const int64_t key = t_first * kTile + local_key;
        uint8_t* const k_dst = plane + (size_t) local_key * HD + blk * 32;
        uint32_t* const s_dst = reinterpret_cast<uint32_t*>(plane + k_bytes + v_bytes);
        uint8_t sb = 0u;
        if (key < k_first || key > k_last) {
            reinterpret_cast<uint4*>(k_dst)[0] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(k_dst)[1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const int64_t cell = key % cap;
            const uint4* src = reinterpret_cast<const uint4*>(k_in + cell * k_cs + (size_t) h * HD * 2 + blk * 64);
            float f[32];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 w = src[i];
                const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&u[j]));
                    f[8 * i + 2 * j] = p.x;
                    f[8 * i + 2 * j + 1] = p.y;
                    amax = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
                }
            }
            float inv;
            ue8m0_from_amax(amax, sb, inv);
            uint32_t packed[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) packed[i] = pack_e4m3x4(f[4 * i], f[4 * i + 1], f[4 * i + 2], f[4 * i + 3], inv);
            reinterpret_cast<uint4*>(k_dst)[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            reinterpret_cast<uint4*>(k_dst)[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
        }
        uint32_t sc = sb;
        sc |= __shfl_xor_sync(0xffffffffu, sc, 1) << 8;
        sc |= __shfl_xor_sync(0xffffffffu, sc, 2) << 16;
        if (blk == 0) s_dst[local_key] = sc;
        return;
    }

    // blockIdx.z == 1: stage transposed unit-scale E4M3 V.
    const int sixteen = idx >> 6;
    const int pair = idx & 63;
    uint32_t o0[4] = {}, o1[4] = {};
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int64_t key = t_first * kTile + (int64_t) sixteen * 16 + key_at(p);
        if (key < k_first || key > k_last) continue;
        const int64_t cell = key % cap;
        const __half2 h2 = *reinterpret_cast<const __half2*>(v_in + cell * v_cs + (size_t) h * HD * 2 + pair * 4);
        const uint32_t b = __nv_cvt_halfraw2_to_fp8x2(h2, __NV_SATFINITE, __NV_E4M3);
        o0[p >> 2] |= (b & 0xffu) << (8 * (p & 3));
        o1[p >> 2] |= (b >> 8) << (8 * (p & 3));
    }
    uint4* const dst = reinterpret_cast<uint4*>(plane + k_bytes + (size_t) sixteen * kSixteen) + 2 * pair;
    dst[0] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
    dst[1] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
}

// ---- Attention kernel: 12 warps = 12 consecutive positions, 1 warp per position x 16 query heads.

struct Ring {
    unsigned k_base, v_base, s_base;
    uint64_t *full, *read;

    __device__ __forceinline__ void init(int warps) const {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, 1), bar_init(read + s, warps);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __device__ __forceinline__ void fetch(const Fp8SwaArgs& a, int h, int i, int src_tile) const {
        const int s = i % kStages;
        if (i >= kStages) bar_wait(read + s, (unsigned) ((i / kStages - 1) & 1));
        bar_expect(full + s, kStageBytes);
        tma2(k_base + s * kKCodes, &a.k_codes[h], 0, src_tile * kTile, full + s);
        tma2(v_base + s * kVCodes, &a.v_codes[h], 0, src_tile * 8, full + s);
        tma2(s_base + s * kKScales, &a.k_scales[h], 0, src_tile, full + s);
    }
    __device__ __forceinline__ int wait(int i) const {
        const int s = i % kStages;
        bar_wait(full + s, (unsigned) ((i / kStages) & 1));
        return s;
    }
    __device__ __forceinline__ void done(int i, int lane) const {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) bar_arrive(read + i % kStages);
    }
};

// A warp's MXFP8 query fragments for its 16 query heads (g and g + 8): 4 k32 steps, 4 uint32 code regs per step,
// and 1 uint32 holding the 4 UE8M0 scale bytes (lane 4*g + (t&1) holds head g + 8*(t&1)).
struct QueryMx8 {
    uint32_t code[4][4];
    uint32_t scale;
};

__device__ __forceinline__ void make_query(QueryMx8& q, const Queries& a, int row, int h, int pos, int g, int t) {
    uint32_t scales[2] = {0u, 0u};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        float x[32];
        prepare_query<4>(x, a, row, h * kMaxGroup + g + 8 * e, pos, t);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(x[8 * ks + j]));
            amax = quad_max(amax);
            uint8_t sb;
            float inv;
            ue8m0_from_amax(amax, sb, inv);
            scales[e] |= (uint32_t) sb << (8 * ks);
            q.code[ks][e] = pack_e4m3x4(x[8 * ks + 0], x[8 * ks + 1], x[8 * ks + 2], x[8 * ks + 3], inv);
            q.code[ks][2 + e] = pack_e4m3x4(x[8 * ks + 4], x[8 * ks + 5], x[8 * ks + 6], x[8 * ks + 7], inv);
        }
    }
    q.scale = (t & 1) ? scales[1] : scales[0];
}

// Precomputed lane offsets within a stage for 128B-swizzled K codes, K scales, and transposed V codes.
struct Rows {
    unsigned k[4], s, v;

    __device__ __forceinline__ Rows(int lane) {
        const int row = (lane & 7) + ((lane >> 4) << 3);
        const int piece = ((lane >> 3) & 1) ^ (row & 7);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) k[ks] = row * 128 + ((piece ^ (2 * ks)) * 16);
        s = (lane >> 2) * 4;
        v = ((lane >> 3) & 1) * kSixteen + row * 16;
    }
};

__device__ __forceinline__ void score(float (&s)[kGroups][4], const QueryMx8& q, unsigned at_k, unsigned at_s,
                                      const Rows& rows) {
#pragma unroll
    for (int n = 0; n < kGroups; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
    uint32_t ksc[kGroups];
    for_seq<kGroups>([&]<int n>() { ksc[n] = lds1<32 * n>(at_s + rows.s); });
    for_seq<4>([&]<int ks>() {
        for_seq<4>([&]<int kb>() {
            unsigned b[4];
            ldsm_x4<2048 * kb>(b, at_k + rows.k[ks]);
            mma_mxfp8<ks>(s[2 * kb], q.code[ks], b[0], b[1], q.scale, ksc[2 * kb]);
            mma_mxfp8<ks>(s[2 * kb + 1], q.code[ks], b[2], b[3], q.scale, ksc[2 * kb + 1]);
        });
    });
}

struct Weights {
    uint32_t code[2][4];
    uint32_t scale;
};

// Online FP32 softmax + E4M3 weight quantization. Each tile's weights are shifted by 2^(8 + k) into (128, 256]
// (preserving full E4M3 normal precision even when tile_mx << running m[e]), with the exact reciprocal 2^(-8 - k)
// passed to mma_mxfp8 via UE8M0 scale byte `119 - k`.
__device__ __forceinline__ void weigh(Weights& w, float (&corr)[2], float (&m)[2], float (&l)[2],
                                      float (&s)[kGroups][4], int t) {
    float tile_mx[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float mx = tree_reduce<2 * kGroups>(
            [&](int x) { return s[x >> 1][2 * e + (x & 1)]; }, [](float a, float b) { return fmaxf(a, b); });
        tile_mx[e] = quad_max(mx) * kLog2e;
    }
    uint32_t w_sc[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float mn = fmaxf(m[e], tile_mx[e]);
        corr[e] = m[e] == -INFINITY ? 0.f : ex2_ftz(m[e] - mn);
        const float drop = mn - tile_mx[e];
        const bool skip = tile_mx[e] == -INFINITY || drop >= 119.f;
        const int k = skip ? 119 : (int) floorf(drop);
        const uint32_t sb = skip ? 0u : (uint32_t) (119 - k);   // in [1, 119] when !skip
        w_sc[e] = sb;
        const float bias = (float) (8 + k) - mn;
        const float sc_f = skip ? 0.f : __uint_as_float(sb << 23);
#pragma unroll
        for (int x = 0; x < 2 * kGroups; ++x) {
            float& y = s[x >> 1][2 * e + (x & 1)];
            y = (skip || y == -INFINITY) ? 0.f : ex2_ftz(__fmaf_rn(y, kLog2e, bias));
        }
        const float sum = tree_reduce<2 * kGroups>(
            [&](int x) { return s[x >> 1][2 * e + (x & 1)]; }, [](float a, float b) { return a + b; });
        l[e] = __fmaf_rn(l[e], corr[e], sum * sc_f);
        m[e] = mn;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int n = 4 * k + 2 * (x >> 1), e = 2 * (x & 1);
            const uint16_t lo = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(s[n][e], s[n][e + 1]), __NV_SATFINITE, __NV_E4M3);
            const uint16_t hi = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(s[n + 1][e], s[n + 1][e + 1]), __NV_SATFINITE, __NV_E4M3);
            w.code[k][x] = (uint32_t) lo | ((uint32_t) hi << 16);
        }
    w.scale = (t & 1) ? w_sc[1] : w_sc[0];
}

__device__ __forceinline__ void take(float (&o)[HD / 8][4], const float (&corr)[2], const Weights& w, unsigned at_v,
                                     const Rows& rows) {
    if (corr[0] != 1.f) {
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) o[d][0] *= corr[0], o[d][1] *= corr[0];
    }
    if (corr[1] != 1.f) {
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) o[d][2] *= corr[1], o[d][3] *= corr[1];
    }
    for_seq<2>([&]<int k>() {
        for_seq<HD / 16>([&]<int d>() {
            unsigned b[4];
            ldsm_x4<2 * kSixteen * k + 256 * d>(b, at_v + rows.v);
            mma_mxfp8<0>(o[2 * d], w.code[k], b[0], b[1], w.scale, 0x7f7f7f7fu);
            mma_mxfp8<0>(o[2 * d + 1], w.code[k], b[2], b[3], w.scale, 0x7f7f7f7fu);
        });
    });
}

__global__ void __launch_bounds__(kWarps * 32, 1) attn_prompt_fp8_swa_kernel(const __grid_constant__ Fp8SwaArgs a) {
    extern __shared__ __align__(1024) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const Run run = run_of(a.blocks, blockIdx.x, a.n_kv, a.rows, kWarps);
    const int warps = run.last - run.first + 1;
    const int block_t0 = max(0, (int) a.pos0 + run.first - a.window + 1) / kTile;
    const int block_t1 = ((int) a.pos0 + run.last) / kTile;
    const int n_block_tiles = block_t1 - block_t0 + 1;
    const int tile_off = block_t0 - a.t_first;
    const unsigned base = smem_base(sm);
    uint64_t* bars = reinterpret_cast<uint64_t*>(sm + kBarsAt);
    const Ring ring{base + kKCodesBase, base + kVCodesBase, base + kKScalesBase, bars, bars + kStages};
    if (tid == 0) ring.init(warps);
    __syncthreads();
    if (tid == 0)
        for (int i = 0; i < min(kStages, n_block_tiles); ++i) ring.fetch(a, run.h, i, tile_off + i);
    if (warp >= warps) return;
    warm_gates(a.gate, a.bf16, a.ld_gate, run, kMaxGroup, tid, warps * 32);

    const int row = run.first + warp, pos = (int) a.pos0 + row;
    const int klo = max(0, pos - a.window + 1), khi = pos;
    const int t_lo = klo / kTile, t_hi = khi / kTile;
    QueryMx8 q;
    make_query(q, a.q, row, run.h, pos, g, t);
    const Rows rows(lane);
    float o[HD / 8][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

#pragma unroll 1
    for (int i = 0; i < n_block_tiles; ++i) {
        const int s_slot = ring.wait(i);
        if (tid == 0 && i >= 2 && i - 2 + kStages < n_block_tiles)
            ring.fetch(a, run.h, i - 2 + kStages, tile_off + i - 2 + kStages);
        const int tile = block_t0 + i;
        if (tile >= t_lo && tile <= t_hi) {
            float s[kGroups][4];
            score(s, q, ring.k_base + s_slot * kKCodes, ring.s_base + s_slot * kKScales, rows);
            if (tile == t_lo || tile == t_hi) {
#pragma unroll
                for (int n = 0; n < kGroups; ++n)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = tile * kTile + 8 * n + 2 * t + c;
                        if (key < klo || key > khi) s[n][c] = s[n][2 + c] = -INFINITY;
                    }
            }
            Weights w;
            float corr[2];
            weigh(w, corr, m, l, s, t);
            take(o, corr, w, ring.v_base + s_slot * kVCodes, rows);
        }
        ring.done(i, lane);
    }

    const int head = run.h * kMaxGroup + g;
    float2 y[HD / 4];
    load_pairs(y, a.gate, a.bf16, [&](int i) {
        return (size_t) row * a.ld_gate + (head + 8 * (i / (HD / 8))) * HD + 2 * t + 8 * (i % (HD / 8));
    });
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float inv = 1.f / quad_sum(l[e]);
        put(a.out, row, head + 8 * e, t, true, [&](int d) {
            const float2 v = y[HD / 8 * e + d];
            return make_float2(o[d][2 * e] * inv * (1.f / (1.f + expf(-v.x))),
                               o[d][2 * e + 1] * inv * (1.f / (1.f + expf(-v.y))));
        });
    }
}

}  // namespace

void attn_prompt_fp8_swa(const AttnPrompt& p, int rows, cudaStream_t st) {
    const LayerShape& sh = p.sh;
    if (p.kv_type != KvType::F16 || sh.window <= 0 || sh.hd != HD || sh.n_kv < 1 || sh.n_kv > 2 ||
        sh.n_head != sh.n_kv * kMaxGroup || p.kv.cap <= 0)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported coded SWA cache");
    const int64_t k_first = std::max<int64_t>(0, p.pos0 - sh.window + 1);
    const int64_t k_last = p.pos0 + rows - 1;
    if (k_last - k_first + 1 > p.kv.cap)
        throw std::invalid_argument("museglimmer attn_prompt: SWA ring smaller than active window");
    const int64_t t_first = k_first / kTile, t_last = k_last / kTile;
    const int n_tiles = (int) (t_last - t_first + 1);
    const size_t k_bytes = (size_t) n_tiles * kKCodes;
    const size_t v_bytes = (size_t) n_tiles * kVCodes;
    const size_t need_bytes = (size_t) n_tiles * kStageBytes;
    uint8_t* const plane[2] = {static_cast<uint8_t*>(p.stage_k), static_cast<uint8_t*>(p.stage_v)};
    if (!plane[0] || (sh.n_kv == 2 && !plane[1]) || need_bytes > p.stage_bytes)
        throw std::invalid_argument("museglimmer attn_prompt: no room for coded SWA FP8 staging");

    const int64_t cell = kv_cell_bytes(KvType::F16, sh.n_kv, HD);
    const int64_t ks = p.kv.cs ? p.kv.cs : cell, vs = p.kv.vcs ? p.kv.vcs : cell;
    Fp8SwaArgs a{};
    a.q = queries_of(p), a.pos0 = p.pos0, a.gate = p.gate, a.ld_gate = p.ld_gate, a.bf16 = p.bf16;
    a.out = {p.out, p.next, sh.n_head};
    a.rows = rows, a.n_kv = sh.n_kv, a.window = sh.window, a.t_first = (int) t_first;

    const cuuint64_t kdim[2] = {HD, (cuuint64_t) n_tiles * kTile}, kstep = HD;
    const cuuint32_t kbox[2] = {HD, kTile};
    const cuuint64_t vdim[2] = {256, (cuuint64_t) n_tiles * 8}, vstep = 1024;
    const cuuint32_t vbox[2] = {256, 8};
    const cuuint64_t sdim[2] = {kTile, (cuuint64_t) n_tiles}, sstep = kTile * 4;
    const cuuint32_t sbox[2] = {kTile, 1};
    for (int h = 0; h < sh.n_kv; ++h) {
        a.k_codes[h] = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, plane[h], kdim, &kstep, kbox, CU_TENSOR_MAP_SWIZZLE_128B);
        a.v_codes[h] = encode(CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, plane[h] + k_bytes, vdim, &vstep, vbox, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.k_scales[h] = encode(CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, plane[h] + k_bytes + v_bytes, sdim, &sstep, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
    }

    bk::launch_pdl(stage_swa_fp8_kernel, dim3((unsigned) n_tiles, (unsigned) sh.n_kv, 2u), dim3(256), 0, st,
                   static_cast<const uint8_t*>(p.kv.k), ks, static_cast<const uint8_t*>(p.kv.v), vs, p.kv.cap,
                   k_first, k_last, t_first, n_tiles, plane[0], sh.n_kv == 2 ? plane[1] : plane[0]);
    const dim3 grid((unsigned) cut_blocks(a.blocks, rows, sh.n_kv, kWarps));
    cudaFuncSetAttribute(attn_prompt_fp8_swa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
    bk::launch_pdl(attn_prompt_fp8_swa_kernel, grid, dim3(kWarps * 32), kSmem, st, a);
}

}  // namespace basalt::models::museglimmer
