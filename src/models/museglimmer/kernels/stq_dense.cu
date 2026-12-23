// src/models/museglimmer/kernels/stq_dense.cu - dense STQ-Trellis (PAIR1) decode kernels for Muse Glimmer:
// scratch carving, input/output/SwiGLU stages, unified T = 1..8 band-pair kernel, and public API.
// Weight-stationary T = 9..64 kernels live in stq_dense_ws.cu so every TU stays compact and compiles quickly.
// All T in 1..64 execute the exact same per-warp K-block partition (NWARP = 4), the exact same mma.m16n8k16
// accumulation order, and the exact same warp reduction order, guaranteeing bit-identical rows across T and position.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

struct Carve {
    uintptr_t base = 0;
    size_t at = 0;
    template<class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void carve_decode(Carve& c, StqDecodeScratch& s, int rows, int64_t max_k, int64_t max_out) {
    s.max_rows = rows;
    s.max_k = max_k;
    s.max_out = max_out;
    s.act_hi = c.take<uint16_t>((size_t) rows * (size_t) max_k);
    s.act_inv = c.take<float>((size_t) rows * (size_t) (max_k / kHad));
    s.inner_u = c.take<float>(2u * (size_t) rows * (size_t) max_out);
}

void carve_prompt(Carve& c, StqPromptScratch& s, int rows, int64_t max_e, int64_t max_f) {
    s.max_rows = rows;
    s.max_e = max_e;
    s.max_f = max_f;
    const auto al256 = [](size_t n) { return (n + 255u) & ~(size_t) 255u; };
    const size_t hi_in_bytes = 2u * (size_t) rows * (size_t) max_e * sizeof(uint16_t);
    const size_t hi_down_off = al256(hi_in_bytes);
    const size_t hi_down_bytes = (size_t) rows * (size_t) max_f * sizeof(uint16_t);
    const size_t fp16_pool = hi_down_off + hi_down_bytes;
    // Ensure standalone scratch (unit tests with small rows) also fits MXFP8 activations + >= 128-row weight strip.
    const size_t min_mx_attn = al256((size_t) rows * (size_t) max_e) + al256((size_t) rows * (size_t) (max_e >> 5)) +
                               al256(128u * (size_t) max_e) + al256(128u * (size_t) (max_e >> 5)) + 1024u;
    const size_t min_strip_k = std::max(2u * (size_t) max_e, (size_t) max_f);
    const size_t min_mx_mlp = al256(2u * (size_t) rows * (size_t) max_e) + al256(2u * (size_t) rows * (size_t) (max_e >> 5)) +
                              al256((size_t) rows * (size_t) max_f) + al256((size_t) rows * (size_t) (max_f >> 5)) +
                              al256(128u * min_strip_k) + al256(128u * (min_strip_k >> 5)) + 1024u;
    const size_t pool_bytes = std::max({fp16_pool, min_mx_attn, min_mx_mlp});
    uint8_t* pool = c.take<uint8_t>(pool_bytes);
    s.hi_in = pool ? reinterpret_cast<uint16_t*>(pool) : nullptr;
    s.hi_down = pool ? reinterpret_cast<uint16_t*>(pool + hi_down_off) : nullptr;
    s.attn_pool_bytes = pool_bytes;
    s.mlp_pool_bytes = pool_bytes;
    s.inv_in = c.take<float>(2u * (size_t) rows * (size_t) (max_e / kHad));
    s.inv_down = c.take<float>((size_t) rows * (size_t) (max_f / kHad));
    s.u_gu = c.take<float>(2u * (size_t) rows * (size_t) StqPromptScratch::kStripRows);
}

// Compile-time vs runtime PAIR1 decoder policies so one stage body serves static (hot rates) and dynamic rates; the
// dynamic policy resolves the rate and decode parameters per matrix (m = 0: w0, m = 1: w1) of a dual launch.
template<int N>
struct StaticDecodePolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDecodePolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, af);
    }
};

// ---- Stage 1: input Hadamard-128 + per-128-block FP16 scaling (single matrix or dual gate+up) ------------------------

__device__ __forceinline__ void dense_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1,
                                               __half* hi, float* inv, int K, int T) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int nb = K / kHad;
    const int m = (int) bx / nb, b = (int) bx % nb;
    const int t = (int) by, i = b * kHad + (int) tx;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, (int) tx);
    split128_hi(v, smax, hi, inv, m, t, T, K, b, tx);
}

__global__ void __launch_bounds__(kHad) stq_dense_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                            const uint16_t* suh1, __half* hi, float* inv,
                                                            int K, int T) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, x_bf16, suh0, suh1, hi, inv, K, T);
}

// ---- Stage 2a: unified T = 1..8 band-pair (32 outputs/block, 2-stage cp.async.cg, 1 mma/band/tile, all-reg accum) ----

template<class Policy>
__device__ __forceinline__ void t8_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                         float (*part)[8][32], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const int t_act = min(eb, a.T - 1), c0 = min(ec0, a.T - 1), c1 = min(ec1, a.T - 1);
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ xh =
        (const uint2*) a.hi + ((size_t) m * (size_t) kt_n * (size_t) a.T + (size_t) t_act) * 4u + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[2] = {0u, 0u};
            uint32_t dh1[2] = {0u, 0u};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                const uint2* xh_h = xh + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh_h + i * kt_stride);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
                auto body = [&](int i, uint2 hv) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816_f16(dh0, af, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816_f16(dh1, af, hv.x, hv.y);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) body(i, h[i]);
                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
            fold_f16_block(rh0, rh1, dh0, dh1, __ldg(inv_b + c0), __ldg(inv_b + c1));
        }
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
    if (ec0 < a.T) {
        part[warp][ec0][partial_col(ec0, gid)] = rh0[0];
        part[warp][ec0][partial_col(ec0, gid + 8)] = rh0[2];
        part[warp][ec0][partial_col(ec0, gid + 16)] = rh1[0];
        part[warp][ec0][partial_col(ec0, gid + 24)] = rh1[2];
    }
    if (ec1 < a.T) {
        part[warp][ec1][partial_col(ec1, gid)] = rh0[1];
        part[warp][ec1][partial_col(ec1, gid + 8)] = rh0[3];
        part[warp][ec1][partial_col(ec1, gid + 16)] = rh1[1];
        part[warp][ec1][partial_col(ec1, gid + 24)] = rh1[3];
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, col = partial_col(c, o);
        float v = part[0][c][col];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[w][c][col];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 6) stq_dense_t8_kernel(DenseRowsArgs a) {
    __shared__ float part[kDecodeWarps][8][32];        // 4 KiB
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];   // 8 KiB
    t8_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part, wsmem);
}

// ---- Stage 3: output Hadamard-128 * svh (Store, SwiGLU, or fused SwiGLU + down input Hadamard/scale) -----------------

__global__ void __launch_bounds__(128) stq_dense_out_kernel(const float* __restrict__ u, const uint16_t* __restrict__ svh,
                                                            float* __restrict__ y, int rows, int64_t ld_y) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = (int) blockIdx.x * 4 + warp;
    const int nb = rows / kHad;
    if (b >= nb) return;
    const int t = (int) blockIdx.y;
    const int off = b * kHad + 4 * lane;
    const float4 u4 = *reinterpret_cast<const float4*>(u + (size_t) t * (size_t) rows + off);
    const float4 hv = fwht128warp(u4, lane);
    const uint2 raw_s = *reinterpret_cast<const uint2*>(svh + off);
    const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_s.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_s.y));
    const float4 out = make_float4(hv.x * s0.x, hv.y * s0.y, hv.z * s1.x, hv.w * s1.y);
    float* dst = y + (size_t) t * (size_t) ld_y + off;
    if (((uintptr_t) dst & 15u) == 0u) {
        *reinterpret_cast<float4*>(dst) = out;
    } else {
        dst[0] = out.x; dst[1] = out.y; dst[2] = out.z; dst[3] = out.w;
    }
}


__global__ void __launch_bounds__(128) stq_dense_swiglu_kernel(const float* __restrict__ ug, const float* __restrict__ uu,
                                                               const uint16_t* __restrict__ svh_g,
                                                               const uint16_t* __restrict__ svh_u,
                                                               uint16_t* __restrict__ act_h, float* __restrict__ y_f32,
                                                               const uint16_t* __restrict__ down_suh,
                                                               __half* __restrict__ down_hi, float* __restrict__ down_inv,
                                                               int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = (int) blockIdx.x * 4 + warp;
    const int nb = rows / kHad;
    if (b >= nb) return;
    const int t = (int) blockIdx.y, T = (int) gridDim.y;
    const int off = b * kHad + 4 * lane;
    const size_t row_off = (size_t) t * (size_t) rows + off;
    const float4 ug4 = *reinterpret_cast<const float4*>(ug + row_off);
    const float4 uu4 = *reinterpret_cast<const float4*>(uu + row_off);
    const float4 hg = fwht128warp(ug4, lane);
    const float4 hu = fwht128warp(uu4, lane);
    const uint2 sg_raw = *reinterpret_cast<const uint2*>(svh_g + off);
    const uint2 su_raw = *reinterpret_cast<const uint2*>(svh_u + off);
    const float2 sg0 = __half22float2(*reinterpret_cast<const __half2*>(&sg_raw.x));
    const float2 sg1 = __half22float2(*reinterpret_cast<const __half2*>(&sg_raw.y));
    const float2 su0 = __half22float2(*reinterpret_cast<const __half2*>(&su_raw.x));
    const float2 su1 = __half22float2(*reinterpret_cast<const __half2*>(&su_raw.y));
    const float g0 = hg.x * sg0.x, g1 = hg.y * sg0.y, g2 = hg.z * sg1.x, g3 = hg.w * sg1.y;
    const float u0 = hu.x * su0.x, u1 = hu.y * su0.y, u2 = hu.z * su1.x, u3 = hu.w * su1.y;
    const float4 h = make_float4((g0 / (1.0f + expf(-g0))) * u0,
                                 (g1 / (1.0f + expf(-g1))) * u1,
                                 (g2 / (1.0f + expf(-g2))) * u2,
                                 (g3 / (1.0f + expf(-g3))) * u3);
    if (act_h) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(h.x, h.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(h.z, h.w);
        *reinterpret_cast<uint2*>(act_h + row_off) = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                                *reinterpret_cast<const unsigned*>(&b1));
    }
    if (y_f32) *reinterpret_cast<float4*>(y_f32 + row_off) = h;
    if (down_suh) pack128warp(h, down_suh, down_hi, down_inv, 0, t, T, rows, b, lane);
}

template<class Kernel>
void launch_t8_grid(Kernel kernel, dim3 grd, dim3 blk, cudaStream_t st, const DenseRowsArgs& a) {
    // Sub-wave grids (< 1 full wave = sm_count * 6 blk/SM, e.g. ffn_down/attn_o = 208, attn_qgkv = 272 on 70 SMs)
    // suffer severe CTA load imbalance under PDL when scheduled onto SMs still draining the preceding kernel
    // (+50 us/layer on ffn_down). Plain launches distribute sub-wave CTAs evenly across all SMs while preserving
    // post-K-loop pdl_launch_dependents() for the following stage.
    const unsigned wave = (unsigned) current_device_sm_count() * 6u;
    if (grd.x < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, a);
    }
}

void launch_rows(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.T <= 64 && launch_dense_ws_spec(a, st)) {
        check_cuda("stq_dense_ws_spec");
        return;
    }
    if (a.T >= 9) {
        launch_dense_ws(a, st);
        check_cuda("stq_dense_ws");
        return;
    }
    const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
    const dim3 blk(32 * kDecodeWarps);
    if (a.n_mat == 2 && a.n != a.n1) {
        // Mixed-rate dual: stq_dense_swiglu / stq_dense_mlp keep both rates within one Dyn bucket.
        if (a.n <= 42 && a.n1 <= 42) launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<1>>, grd, blk, st, a);
        else launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<2>>, grd, blk, st, a);
    } else {
        // Static rates: the hot 40..64 (the -v2 packs' 46..62 among them); every other rate runs dynamic.
        switch (a.n) {
            case 40: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<40>>, grd, blk, st, a); break;
            case 42: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<42>>, grd, blk, st, a); break;
            case 44: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<44>>, grd, blk, st, a); break;
            case 46: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<46>>, grd, blk, st, a); break;
            case 48: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<48>>, grd, blk, st, a); break;
            case 50: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<50>>, grd, blk, st, a); break;
            case 52: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<52>>, grd, blk, st, a); break;
            case 54: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<54>>, grd, blk, st, a); break;
            case 56: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<56>>, grd, blk, st, a); break;
            case 58: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<58>>, grd, blk, st, a); break;
            case 60: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<60>>, grd, blk, st, a); break;
            case 62: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<62>>, grd, blk, st, a); break;
            case 64: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<64>>, grd, blk, st, a); break;
            default:
                if (a.n <= 42) launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<1>>, grd, blk, st, a);
                else launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<2>>, grd, blk, st, a);
                break;
        }
    }
    check_cuda("stq_dense_rows");
}

void validate_mat(const StqDenseMat& m, int T, const StqDecodeScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_dense: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_dense: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_dense: invalid PAIR1 rate_n");
    if (T < 1 || T > 64 || T > sc.max_rows) throw std::invalid_argument("stq_dense: T outside 1..max_rows");
    if (m.K > sc.max_k || m.rows > sc.max_out) throw std::invalid_argument("stq_dense: scratch too small");
}

DenseRowsArgs make_rows_args(const StqDenseMat& m0, const StqDenseMat* m1, int T, const StqDecodeScratch&,
                             float* out_u, const __half* hi, const float* inv) {
    const PairRow pr = pair_row(m0.rate_n);
    const PairRow pr1 = pair_row(m1 ? m1->rate_n : m0.rate_n);
    DenseRowsArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out_u;
    a.K = (int) m0.K;
    a.rows = (int) m0.rows;
    a.T = T;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.n1 = m1 ? m1->rate_n : m0.rate_n;
    a.mult1 = pr1.mult;
    a.mask0_1 = pr1.mask0;
    a.mask1_1 = pair_mask1_rot3(pr1);
    return a;
}

}  // namespace

size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out) {
    Carve c;
    StqDecodeScratch s;
    carve_decode(c, s, rows, max_k, max_out);
    return c.at;
}

void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_decode(c, s, rows, max_k, max_out);
}

size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f) {
    Carve c;
    StqPromptScratch s;
    carve_prompt(c, s, rows, max_e, max_f);
    return c.at;
}

void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_prompt(c, s, rows, max_e, max_f);
}

void stq_dense_prepare_device() {
    // Decode kernels use <= 17 KiB static SMEM; cache current device SM count and configure MXFP8/NVFP4 prompt state before capture.
    (void) current_device_sm_count();
    stq_prompt_mxfp8_prepare_device();
    stq_prompt_nvfp4_prepare_device();
}

void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) T), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, sc.act_inv, (int) m.K, T);
    check_cuda("stq_dense_in");
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    {
        bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((m.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st, sc.inner_u,
                       m.svh, y, (int) m.rows, ld_y);
    }
    check_cuda("stq_dense_out");
}

void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T);
    check_cuda("stq_dense_in_gu");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    // Dual gate+up when the rates match or sit in one Dyn bucket (launch_rows dispatches a mixed-rate dual);
    // across buckets, one launch per matrix.
    if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42)) || (T >= 9 && gate.rows == 19968 && gate.K == 6656 && has_spec_gate_up_pair(gate.rate_n, up.rate_n))) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (((gate.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st, ug,
                   uu, gate.svh, up.svh, act_h, y_f32, nullptr, nullptr, nullptr, (int) gate.rows);
    check_cuda("stq_dense_swiglu");
}

void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    validate_mat(down, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T);
    check_cuda("stq_dense_in_mlp");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    // Dual gate+up when the rates match or sit in one Dyn bucket (launch_rows dispatches a mixed-rate dual);
    // across buckets, one launch per matrix.
    if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42)) || (T >= 9 && gate.rows == 19968 && gate.K == 6656 && has_spec_gate_up_pair(gate.rate_n, up.rate_n))) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (((gate.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st, ug,
                   uu, gate.svh, up.svh, nullptr, nullptr, down.suh, hi, sc.act_inv, (int) gate.rows);
    check_cuda("stq_dense_swiglu_down_in");
    launch_rows(make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((down.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st,
                   sc.inner_u, down.svh, y, (int) down.rows, ld_y);
    check_cuda("stq_dense_down_out");
}

void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    if (y) {
        bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((m.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st, sc.inner_u,
                       m.svh, y, (int) m.rows, ld_y);
        check_cuda("stq_dense_out_prepped");
    }
}

void stq_dense_swiglu_prepped(const StqDenseMat& gate, const StqDenseMat& up, uint16_t* act_h, float* y_f32, int T,
                              const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu_prepped: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42)) || (T >= 9 && gate.rows == 19968 && gate.K == 6656 && has_spec_gate_up_pair(gate.rate_n, up.rate_n))) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (((gate.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st, ug,
                   uu, gate.svh, up.svh, act_h, y_f32, nullptr, nullptr, nullptr, (int) gate.rows);
    check_cuda("stq_dense_swiglu_prepped");
}

void stq_dense_mlp_prepped(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, float* y,
                           int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    validate_mat(down, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp_prepped: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    {
        if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42)) || (T >= 9 && gate.rows == 19968 && gate.K == 6656 && has_spec_gate_up_pair(gate.rate_n, up.rate_n))) {
            launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
        } else {
            launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
            launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                       sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                        st);
        }
    }
    {
        bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (((gate.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st, ug,
                       uu, gate.svh, up.svh, nullptr, nullptr, down.suh, hi, sc.act_inv, (int) gate.rows);
    }
    check_cuda("stq_dense_swiglu_down_in_prepped");
    {
        launch_rows(make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    }
    {
        if (y) {
        bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (((down.rows / kHad) + 3) / 4), (unsigned) T), dim3(128), 0, st,
                           sc.inner_u, down.svh, y, (int) down.rows, ld_y);
        }
        check_cuda("stq_dense_down_out_prepped");
    }
}

}  // namespace basalt::models::museglimmer
