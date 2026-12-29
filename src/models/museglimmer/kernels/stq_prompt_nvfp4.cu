// src/models/museglimmer/kernels/stq_prompt_nvfp4.cu - NVFP4 (W4A4 mxf4nvf4.m16n8k64) prompt path
// for Muse Glimmer dense STQ-Trellis (PAIR1) projections:
//   - on-the-fly PAIR1 -> NVFP4_PLANES strip dequantization, by itself or beside the product before (stq_prompt_tile.cu)
//   - the rows between two products: the residual's step, the norms, the next input's turn and its E2M1 codes
//   - Row-invariant across M and chunk splits, without a persistent copy of the converted weights
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"
#include "stq_prompt_strip.cuh"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;
namespace nvfp4p = basalt::kernels::nvfp4p;

__device__ __forceinline__ float4 load_act4(const void* x, bool x_bf16, size_t idx4) {
    if (x_bf16) {
        const uint2 raw = reinterpret_cast<const uint2*>(x)[idx4];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return reinterpret_cast<const float4*>(x)[idx4];
}

// ---- Stage 1: The rows between two products --------------------------------------------------------------------------
//
// A warp works on 128 columns of a row by itself, a float4 a lane.  What takes the whole row is not waited for: a product's rows
// come with the sums of their squares by 128 columns, the residual leaves with its own, and stq_prompt_steps, which finds the
// scales of the row's codes, brings its norm into the row's scale.

struct RowsArgs {
    void* x;                    // [M][E]: the residual, or a product's input as it is
    bool x_bf16;
    const uint16_t* add[2];     // products' rows [M][E] (BF16) for the residual,
    const float* add_sums[2];   // their sums of squares [M][E / 128],
    const float* add_w[2];      // and the weights and epsilons of their RMSNorms
    float add_eps[2];
    const float* w;             // optional: the weight of the next input's RMSNorm
    float* sums;                // with w: the sums of x's squares [M][E / 128]
    const uint16_t* suh[2];     // the signs of the matrices the rows go into (null: none)
    uint8_t* codes[2];          // their inputs' codes [M][E / 2]
    uint16_t* steps[2];         // and steps [M][E / 16]
    int E, M, rows;             // rows: a block's
};

// 128 values turned and rounded to E2M1 by sixteen, as round16 in stq_prompt_tile.cu.
__device__ __forceinline__ void codes128(float4 v, uint8_t* codes, uint16_t* steps, int lane) {
    const float4 h = fwht128warp(v, lane);
    float m = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    float inv;
    const uint32_t step = code_step(m, inv);
    reinterpret_cast<uint16_t*>(codes)[lane] = e2m1x4(make_float4(h.x * inv, h.y * inv, h.z * inv, h.w * inv));
    if ((lane & 3) == 0) steps[lane >> 2] = (uint16_t) step;
}

// ADDS: the products' rows added.  The first alone is for the next inputs; the residual is written with both.
template <int ADDS, int MATS>
__global__ void __launch_bounds__(128, 12) stq_prompt_rows_kernel(const RowsArgs a) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int lane = (int) threadIdx.x & 31, nb = a.E / kHad, b = (int) blockIdx.y * 4 + ((int) threadIdx.x >> 5);
    if (b >= nb) return;
    const size_t col = (size_t) b * 32u + (size_t) lane;
    float4 aw[2], f[2];
#pragma unroll
    for (int i = 0; i < ADDS; ++i) aw[i] = reinterpret_cast<const float4*>(a.add_w[i])[col];
    if constexpr (MATS > 0) {
        const float4 w = a.w ? reinterpret_cast<const float4*>(a.w)[col] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
#pragma unroll
        for (int m = 0; m < MATS; ++m) f[m] = scaled4(w, reinterpret_cast<const uint2*>(a.suh[m])[col]);
    }
    const int first = (int) blockIdx.x * a.rows, end = min(a.M, first + a.rows);
#pragma unroll 1
    for (int t = first; t < end; ++t) {
        const size_t at = (size_t) t * (size_t) (a.E >> 2) + col;
        float4 v = load_act4(a.x, a.x_bf16, at);
#pragma unroll
        for (int i = 0; i < ADDS; ++i) {
            float ss = 0.0f;
#pragma unroll 1
            for (int k = lane; k < nb; k += 32) ss += a.add_sums[i][(size_t) t * (size_t) nb + (size_t) k];
            const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) a.E + a.add_eps[i]);
            const float4 o = load_act4(a.add[i], true, at);
            v = make_float4(v.x + o.x * (inv * aw[i].x), v.y + o.y * (inv * aw[i].y), v.z + o.z * (inv * aw[i].z), v.w + o.w * (inv * aw[i].w));
        }
        if constexpr (ADDS == 2) reinterpret_cast<float4*>(a.x)[at] = v;
        if constexpr (MATS > 0) {
            if (a.w) {
                const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
                if (lane == 0) a.sums[(size_t) t * (size_t) nb + (size_t) b] = ss;
            }
#pragma unroll
            for (int m = 0; m < MATS; ++m)
                codes128(make_float4(v.x * f[m].x, v.y * f[m].y, v.z * f[m].z, v.w * f[m].w),
                         a.codes[m] + (size_t) t * (size_t) (a.E >> 1) + (size_t) b * 64u,
                         a.steps[m] + (size_t) t * (size_t) (a.E >> 4) + (size_t) b * 8u, lane);
        }
    }
}

// ---- Stage 2: On-the-fly PAIR1 -> NVFP4_PLANES weight strip dequantization ------------------------------------------

__global__ void __launch_bounds__(128, 8) stq_prompt_strip_kernel(const DequantNv4Args a) {
    __shared__ StripRing<2> ring[4];
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) strip_ring_init(ring[w]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    bk::pdl_wait();
    __syncthreads();
    const int warp = (int) threadIdx.x >> 5;
    strip_part(a, (int64_t) blockIdx.x * 4 + warp, (int64_t) gridDim.x * 4, ring[warp], (int) threadIdx.x & 31);
    bk::pdl_launch_dependents();
}

// ---- Stage 3: The products over their matrices' strips ----------------------------------------------------------------

// A strip decoded before its product: every block of the card at once, a dozen an SM.
void launch_strip(const StqStrip& w, cudaStream_t st) {
    const DequantNv4Args a = strip_args(w);
    const int units = a.strip_rows / 32 * (a.K / 64), blocks = std::max(1, std::min(units / 4, 12 * current_device_sm_count()));
    bk::launch_pdl(stq_prompt_strip_kernel, dim3((unsigned) blocks), dim3(128), 0, st, a);
    check_cuda("stq_prompt_strip");
}

// From this many rows a product lasts long enough for its spare warps to decode the strip after it.
constexpr int kBesideRows = 129;

// Where strips go: in turn in two places, one decoded beside the product of the other; a short call's in one.
struct Places {
    uint8_t* at = nullptr;
    size_t bytes = 0, step = 0;   // of a place, from one to the other
    uint8_t* place(int i) const { return at + (size_t) (i & 1) * step; }
};
Places places(uint8_t* from, const uint8_t* end, int M, size_t most = ~(size_t) 0) {
    const size_t room = from < end ? (size_t) (end - from) : 0;
    if (M < kBesideRows) return {from, room, 0};
    const size_t half = std::min(room / 2 & ~(size_t) 255, most);
    return {from, half, half};
}

// The rows of a matrix's strips, at most `most`: the ones whose tiles leave the fewest of the card's blocks idle, of those the nearest
// to kWeights.
int strip_rows_of(const StqDenseMat& m, int M, size_t place_bytes, int64_t most = INT32_MAX) {
    constexpr int64_t kWeights = 512 * 6656;
    const int all = (int) m.rows / kHad, near = (int) (kWeights / (m.K * kHad)), blocks = current_device_sm_count();
    const int bt = stq_prompt_tile_tokens(M), tok = (M + bt - 1) / bt, fit = (int) std::min({(int64_t) all, most / kHad, (int64_t) (place_bytes / nvfp4p::bytes(kHad, m.K))});
    const auto rounds = [&](int r) { return all / r * ((r * tok + blocks - 1) / blocks) + (all % r * tok + blocks - 1) / blocks; };
    int best = std::min(fit, 1);
    for (int r = 2; r <= fit; ++r)
        if (const int d = rounds(r) - rounds(best); d < 0 || (d == 0 && std::abs(r - near) < std::abs(best - near))) best = r;
    return best * kHad;
}

struct Tile {
    StqTileProduct p;
    StqStrip w;
};

// One product after the other, each decoding the next one's strip but in a short call.  `ready`: the first strip already is; `after`:
// the strip a later call starts with.
void run_tiles(const std::vector<Tile>& tiles, bool ready, const StqStrip* after, int M, cudaStream_t st) {
    const bool beside = M >= kBesideRows;
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (!beside || (i == 0 && !ready)) launch_strip(tiles[i].w, st);
        const StqStrip* next = i + 1 < tiles.size() ? &tiles[i + 1].w : after;
        stq_prompt_tile(tiles[i].p, tiles[i].w, beside ? next : nullptr, M, st);
    }
}

// Where a product's rows go, `ld` apart: FP32 `y` (Turned), or BF16 `rows` and, optional, their `sums` (Rows).
struct Out {
    float* y = nullptr;
    int64_t ld = 0;
    uint16_t* rows = nullptr;
    float* sums = nullptr;
};

// `m` times the activation `act`, strip by strip, their planes from place `first` on.
std::vector<Tile> matrix_tiles(const StqDenseMat& m, const void* act, const float* gs, const Out& out, const Places& at, int first, int M) {
    const int rows = strip_rows_of(m, M, at.bytes), total = (int) m.rows;
    if (rows < kHad) throw std::runtime_error("stq_prompt_nvfp4: weight strip pool too small");
    std::vector<Tile> v;
    for (int r0 = 0; r0 < total; r0 += rows) {
        Tile t;
        t.p.act = act, t.p.gs = gs, t.p.ld = out.ld;
        if (out.rows) t.p.out = StqTileOut::Rows, t.p.dst = out.rows + r0, t.p.sums = out.sums, t.p.cols = total;
        else t.p.out = StqTileOut::Turned, t.p.dst = out.y + r0;
        t.w = {&m, r0, std::min(rows, total - r0), at.place(first + (int) v.size())};
        v.push_back(t);
    }
    return v;
}

// The scratch of a chunk.  Token scales: one or two inputs' at input_scales, down's at inv_down.  Sums of squares by 128 columns: the
// residual's behind the inputs' scales, down's rows' behind its scales.  The rows of the attention's output product wait in the spare
// memory for the residual, their sums behind them.
int gs_stride(int M) { return (M + 15) & ~15; }
float* input_scales(const StqPromptScratch& sc, int M, int i) { return sc.inv_in + i * gs_stride(M); }
float* residual_sums(const StqPromptScratch& sc, int M) { return sc.inv_in + 2 * gs_stride(M); }
Out down_rows(const StqPromptScratch& sc, int M, int64_t E) { return {nullptr, E, reinterpret_cast<uint16_t*>(sc.u_gu), sc.inv_down + gs_stride(M)}; }
Out held_rows(const StqPromptScratch& sc, int M, int64_t E) {
    return {nullptr, E, reinterpret_cast<uint16_t*>(sc.spare), reinterpret_cast<float*>(sc.spare + (size_t) M * (size_t) E * sizeof(uint16_t))};
}
uint8_t* pool_of(const StqPromptScratch& sc) { return reinterpret_cast<uint8_t*>(sc.hi_in); }
size_t planes_bytes(int M, int64_t K) { return align256(fp4d::act_bytes(M, K)); }

// The feed-forward step's pool: gate's and up's inputs, down's, codes' steps, the places.
struct MlpPlan {
    uint8_t *in[2] = {nullptr, nullptr}, *down = nullptr;
    uint16_t* steps = nullptr;
    Places w;
    int rows = 0;    // of a gate and up strip
    int first = 0;   // the place of the first strip, from which down's last one lies in the second
};
size_t steps_bytes(int M, int64_t E, int64_t F) { return align256((size_t) M * (size_t) std::max(F, 2 * E) / 16 * sizeof(uint16_t)); }
MlpPlan mlp_plan(const StqDenseMat& gate, const StqDenseMat& down, int M, const StqPromptScratch& sc) {
    MlpPlan p;
    const size_t a_in = planes_bytes(M, gate.K), a_dn = planes_bytes(M, down.K);
    p.in[0] = pool_of(sc), p.in[1] = p.in[0] + a_in, p.down = p.in[1] + a_in;
    p.steps = reinterpret_cast<uint16_t*>(p.down + a_dn);
    p.w = places(p.down + a_dn + steps_bytes(M, gate.K, down.K), pool_of(sc) + sc.mlp_pool_bytes, M);
    // gate's outputs wait for up's in u_gu
    p.rows = strip_rows_of(gate, M, p.w.bytes, (int64_t) sc.max_rows * (4 * StqPromptScratch::kStripRows) / M);
    if (const int rows = strip_rows_of(down, M, p.w.bytes)) p.first = ((int) down.rows + rows - 1) / rows & 1;
    return p;
}

// The attention products' pool: the activation, then the places of the input projections' strips.  The first one is decoded beside
// the last product of the feed-forward step before: behind that one's activation, its own strip then behind this pool, or for
// a long call where the step's second input was.
Places attn_places(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    const size_t a = planes_bytes(M, m.K);
    uint8_t *pool = pool_of(sc), *end = pool + std::min(sc.attn_pool_bytes, sc.mlp_pool_bytes / 2);
    const Places behind = places(pool + 2 * a + planes_bytes(M, sc.max_f) + steps_bytes(M, m.K, sc.max_f), end, M);
    return behind.bytes > a ? behind : places(pool + a, pool + sc.attn_pool_bytes, M, a);
}

// The attention's output product beside whose last strip the feed-forward's first is decoded: both in that one's other place.
Places o_places(const MlpPlan& p, int M) { return places(p.w.place(p.first + 1), p.w.place(p.first + 1) + p.w.bytes, M); }

// A product's rows for the residual, and the RMSNorm before.
struct Add {
    const uint16_t* rows;
    const float *sums, *w;
    float eps;
};

// What the rows of a call go through: the products `add` normed and added to them (the residual itself only with both), then
// RMSNorm (`w` optional), then the input turn and rounding for one or two matrices, act[i] their planes.
struct RowsStep {
    std::vector<Add> add;
    const float* w = nullptr;
    float eps = 0.0f;
    const uint16_t* suh[2] = {nullptr, nullptr};
    uint8_t* act[2] = {nullptr, nullptr};
    uint16_t* steps = nullptr;   // [matrices][M][K / 16], dead after
};
void run_rows(void* x, bool x_bf16, const RowsStep& r, int64_t K, int M, const StqPromptScratch& sc, cudaStream_t st) {
    RowsArgs a{};
    StqSteps s;
    a.x = x, a.x_bf16 = x_bf16, a.E = (int) K, a.M = M;
    for (size_t i = 0; i < r.add.size(); ++i) a.add[i] = r.add[i].rows, a.add_sums[i] = r.add[i].sums, a.add_w[i] = r.add[i].w, a.add_eps[i] = r.add[i].eps;
    if (r.w) a.w = r.w, s.sums = a.sums = residual_sums(sc, M), s.eps = r.eps;
    int mats = 0;
    for (; mats < 2 && r.suh[mats]; ++mats) {
        a.suh[mats] = r.suh[mats];
        s.act[mats] = a.codes[mats] = r.act[mats];
        s.steps[mats] = a.steps[mats] = r.steps + (int64_t) mats * M * (K / 16);
        s.gs[mats] = input_scales(sc, M, mats);
    }
    s.cols = (int) K;
    a.rows = M > 512 ? 4 : 1;
    const dim3 grd((unsigned) ((M + a.rows - 1) / a.rows), (unsigned) ((K / kHad + 3) / 4));
    if (r.add.size() == 1) bk::launch_pdl(stq_prompt_rows_kernel<1, 2>, grd, dim3(128), 0, st, a);
    else if (r.add.size() == 2 && mats) bk::launch_pdl(stq_prompt_rows_kernel<2, 1>, grd, dim3(128), 0, st, a);
    else if (r.add.size() == 2) bk::launch_pdl(stq_prompt_rows_kernel<2, 0>, grd, dim3(128), 0, st, a);
    else if (mats == 2) bk::launch_pdl(stq_prompt_rows_kernel<0, 2>, grd, dim3(128), 0, st, a);
    else bk::launch_pdl(stq_prompt_rows_kernel<0, 1>, grd, dim3(128), 0, st, a);
    check_cuda("stq_prompt_rows");
    if (mats) stq_prompt_steps(s, M, st);
}

// Gate and up, their SwiGLU as down's input, then down.  `ready` and `after` as in run_tiles.
void run_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const MlpPlan& p, const Out& out, bool ready,
             const StqStrip* after, int M, const StqPromptScratch& sc, cudaStream_t st) {
    const int F = (int) gate.rows;
    uint16_t* h = reinterpret_cast<uint16_t*>(sc.u_gu);
    std::vector<Tile> gu;
    for (int f0 = 0; f0 < F; f0 += p.rows) {
        const int rows = std::min(p.rows, F - f0);
        Tile g, u;
        g.p.act = p.in[0], g.p.gs = input_scales(sc, M, 0), g.p.out = StqTileOut::Gate, g.p.dst = h, g.p.ld = rows;
        g.w = {&gate, f0, rows, p.w.place(p.first)};
        u.p.act = p.in[1], u.p.gs = input_scales(sc, M, 1), u.p.out = StqTileOut::Down, u.p.gate = h, u.p.ld = rows;
        u.p.suh = down.suh, u.p.codes = p.down, u.p.steps = p.steps, u.p.cols = F;
        u.w = {&up, f0, rows, p.w.place(p.first + 1)};
        gu.push_back(g), gu.push_back(u);
    }
    const std::vector<Tile> dn = matrix_tiles(down, p.down, sc.inv_down, out, p.w, p.first, M);
    run_tiles(gu, ready, &dn.front().w, M, st);
    StqSteps s;
    s.steps[0] = p.steps, s.act[0] = p.down, s.gs[0] = sc.inv_down, s.cols = F;
    stq_prompt_steps(s, M, st);
    run_tiles(dn, true, after, M, st);
}

// A tile stores a token's outputs four at a time.
void check_out(const float* y, int64_t ld_y) {
    if (reinterpret_cast<uintptr_t>(y) % 16 != 0 || ld_y % 4 != 0)
        throw std::invalid_argument("stq_prompt: y not on 16 bytes, or ld_y not a multiple of 4");
}

}  // namespace

void stq_prompt_nvfp4_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    if ((m.K % 256) != 0 || (m.rows % 128) != 0) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    check_out(y, ld_y);
    uint8_t *act = pool_of(sc), *rest = act + planes_bytes(M, m.K);
    const Places at = places(rest, act + (m.K > sc.max_e ? sc.mlp_pool_bytes : sc.attn_pool_bytes), M);
    if (at.bytes < (size_t) M * (size_t) (m.K / 16) * sizeof(uint16_t)) throw std::runtime_error("stq_prompt_nvfp4_gemm: scratch pool too small");
    RowsStep r;
    r.suh[0] = m.suh, r.act[0] = act, r.steps = reinterpret_cast<uint16_t*>(rest);   // before the first strip's planes
    run_rows(const_cast<void*>(x), x_bf16, r, m.K, M, sc, st);
    run_tiles(matrix_tiles(m, act, input_scales(sc, M, 0), {y, ld_y}, at, 0, M), false, nullptr, M, st);
}

void stq_prompt_nvfp4_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st) {
    const MlpPlan p = gate.K % 256 == 0 && down.K % 256 == 0 ? mlp_plan(gate, down, M, sc) : MlpPlan{};
    if (p.rows < kHad) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    check_out(y, ld_y);
    RowsStep r;
    r.w = norm_w, r.eps = eps;
    r.suh[0] = gate.suh, r.suh[1] = up.suh, r.act[0] = p.in[0], r.act[1] = p.in[1], r.steps = p.steps;
    run_rows(const_cast<void*>(x), x_bf16, r, gate.K, M, sc, st);
    run_mlp(gate, up, down, p, {y, ld_y}, false, nullptr, M, sc, st);
}

bool stq_prompt_nvfp4_fuses(const StqDenseMat& qgkv, const StqDenseMat& o, const StqDenseMat& gate,
                            const StqDenseMat& up, const StqDenseMat& down, int M, const StqPromptScratch& sc) {
    if (M <= 0 || M > sc.max_rows || !sc.u_gu) return false;
    const int64_t E = qgkv.K;
    if ((E % 256) != 0 || (o.K % 256) != 0 || (down.K % 256) != 0) return false;
    if (o.rows != E || gate.K != E || up.K != E || down.rows != E || gate.rows != up.rows || down.K != gate.rows) return false;
    if ((qgkv.rows % 128) != 0 || (gate.rows % 128) != 0) return false;
    // u_gu holds [2][max_rows][kStripRows] floats, inv_down [max_rows][max_f / 128]; the spare memory a product's rows and sums.
    if ((size_t) M * (size_t) E > (size_t) sc.max_rows * (size_t) (4 * StqPromptScratch::kStripRows)) return false;
    if (gs_stride(M) + (int64_t) M * (E / 128) > (int64_t) sc.max_rows * (sc.max_f / 128)) return false;
    if ((size_t) M * (size_t) (2 * E + E / 32) > sc.spare_bytes) return false;
    const MlpPlan p = mlp_plan(gate, down, M, sc);
    return p.rows >= kHad && strip_rows_of(down, M, p.w.bytes) >= kHad && strip_rows_of(qgkv, M, attn_places(qgkv, M, sc).bytes) >= kHad &&
           strip_rows_of(o, M, o_places(p, M).bytes) >= kHad;
}

// The codes where the product reads them, their steps behind its activation planes.
StqPromptInput stq_prompt_nvfp4_input(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    return {m.suh, pool_of(sc), reinterpret_cast<uint16_t*>(pool_of(sc) + planes_bytes(M, m.K))};
}

void stq_prompt_nvfp4_prep_in(const StqDenseMat& m, const float* x, const float* norm_w, float eps, int M,
                              StqPromptScratch& sc, cudaStream_t st) {
    sc.ahead = nullptr;
    RowsStep r;
    r.w = norm_w, r.eps = eps;
    const StqPromptInput to = stq_prompt_nvfp4_input(m, M, sc);
    r.suh[0] = to.suh, r.act[0] = to.codes, r.steps = to.steps;
    run_rows(const_cast<float*>(x), false, r, m.K, M, sc, st);
}

void stq_prompt_nvfp4_gemm_prepped(const StqDenseMat& m, uint16_t* y, int64_t ld_y, int M, StqPromptScratch& sc, cudaStream_t st) {
    const bool ready = std::exchange(sc.ahead, nullptr) == m.trellis;
    run_tiles(matrix_tiles(m, sc.hi_in, input_scales(sc, M, 0), {nullptr, ld_y, y}, attn_places(m, M, sc), 0, M), ready, nullptr, M, st);
}

void stq_prompt_nvfp4_gemm_residual(const StqDenseMat& m, const StqPromptResidual& res, int M,
                                    StqPromptScratch& sc, cudaStream_t st) {
    const StqDenseMat &gate = *res.next_gate, &up = *res.next_up;
    const MlpPlan p = mlp_plan(gate, *res.next_down, M, sc);
    const StqPromptInput in = stq_prompt_nvfp4_input(m, M, sc);
    StqSteps s;
    s.steps[0] = in.steps, s.act[0] = in.codes, s.gs[0] = input_scales(sc, M, 0), s.cols = (int) m.K;
    stq_prompt_steps(s, M, st);
    const Out out = held_rows(sc, M, m.rows);
    const StqStrip first{&gate, 0, std::min(p.rows, (int) gate.rows), p.w.place(p.first)};
    run_tiles(matrix_tiles(m, in.codes, s.gs[0], out, o_places(p, M), 0, M), false, &first, M, st);
    sc.ahead = M >= kBesideRows ? gate.trellis : nullptr;
    RowsStep r;
    r.add = {{out.rows, out.sums, res.post_w, res.post_eps}}, r.w = res.next_w, r.eps = res.next_eps;
    r.suh[0] = gate.suh, r.suh[1] = up.suh, r.act[0] = p.in[0], r.act[1] = p.in[1], r.steps = p.steps;
    run_rows(res.x, false, r, m.rows, M, sc, st);
}

void stq_prompt_nvfp4_mlp_residual(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                                   const StqPromptResidual& res, int M, StqPromptScratch& sc, cudaStream_t st) {
    const bool ready = std::exchange(sc.ahead, nullptr) == gate.trellis;
    const MlpPlan p = mlp_plan(gate, down, M, sc);
    const Out held = held_rows(sc, M, down.rows), out = down_rows(sc, M, down.rows);
    RowsStep r;
    r.add = {{held.rows, held.sums, res.held_w, res.held_eps}, {out.rows, out.sums, res.post_w, res.post_eps}};
    StqStrip first;   // the next layer's first strip
    if (const StqDenseMat* q = res.next_qgkv) {
        const Places at = attn_places(*q, M, sc);
        first = {q, 0, strip_rows_of(*q, M, at.bytes), at.place(0)};
        r.w = res.next_w, r.eps = res.next_eps, r.suh[0] = q->suh, r.act[0] = p.in[0], r.steps = p.steps;
        if (M >= kBesideRows) sc.ahead = q->trellis;
    }
    run_mlp(gate, up, down, p, out, ready, first.m ? &first : nullptr, M, sc, st);
    run_rows(res.x, false, r, down.rows, M, sc, st);
}

}  // namespace basalt::models::museglimmer::stq_detail
