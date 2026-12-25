// src/models/museglimmer/kernels/draft_glue.cu - the block drafter's glue between two STQ products
// (basalt/models/museglimmer/draft_glue.hpp). A warp holds 128 values of a row, four a lane: the block of the Hadamard
// transforms on both sides of a product. The constants are read before the wait and the values in one pass after it. The
// operations are those of the kernels these stand for (dyn_conv2, attn_qk_prepare, the window attention's merge, the products'
// own turns), in their order and spelled out.
#include "basalt/models/museglimmer/draft_glue.hpp"
#include "stq_pair_common.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("museglimmer ") + what);
}
unsigned blocks_of(int64_t n, int64_t a_block) { return (unsigned) ((n + a_block - 1) / a_block); }

__device__ __forceinline__ float4 at4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ uint2 at2(const uint16_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void to4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
    return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y), __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}
__device__ __forceinline__ float4 mul4(float4 a, float s) { return mul4(a, make_float4(s, s, s, s)); }
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}
__device__ __forceinline__ float4 fma4(float4 a, float4 b, float4 c) {
    return make_float4(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y), __fmaf_rn(a.z, b.z, c.z), __fmaf_rn(a.w, b.w, c.w));
}
__device__ __forceinline__ float4 add4(float4 a, float s) { return add4(a, make_float4(s, s, s, s)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// dyn_conv2 of four channels of one group: x their row's values, p the row's before it (`two`: there is one)
__device__ __forceinline__ float4 conv2(float4 b0, float d0, float4 x, float4 b1, float d1, float4 p, bool two) {
    const float4 a = mul4(add4(b0, d0), x);
    return two ? fma4(add4(b1, d1), p, a) : a;
}

// A row's sums of squares by blocks of 128, added by two warps: a row of up to 8192 values.
constexpr int kSumThreads = 64;
__device__ __forceinline__ float inv_rms(const float* part, int64_t width, float eps) {
    return rsqrtf(__fadd_rn(__fadd_rn(part[0], part[1]) / (float) width, eps));
}

// ---- the residual

// Block (channels 128 b on, rows 16 g on). Warp 1 + i holds row 16 g + i; warp 0 the sublayer's output of the row before them,
// which the first one's second tap reads. Next: the inputs it can write.
constexpr int kGroupRows = 16;
template<int Next>
__global__ void __launch_bounds__(32 * (kGroupRows + 1)) draft_residual_kernel(DraftResidual a, int rows, bk::WindowSegs segs) {
    alignas(16) __shared__ float ys[kGroupRows + 1][kHad];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x, c = b * kHad + 4 * lane;
    const int t = (int) blockIdx.y * kGroupRows + warp - 1;
    const bool sub = a.y.u != nullptr, held = t >= 0 && t < rows, own = held && warp > 0;
    float4 b0{}, b1{}, w{};
    uint2 sy{}, sn[Next];
    if (sub) b0 = at4(a.conv.base + c), b1 = at4(a.conv.base + a.E + c), sy = at2(a.y.svh + c);
    if (a.w) w = at4(a.w + c);
#pragma unroll
    for (int m = 0; m < Next; ++m) sn[m] = a.w && m < a.next.n ? at2(a.next.suh[m] + c) : make_uint2(0, 0);
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int64_t i = t * a.E + c;
    float4 x{};
    if (own) x = at4(a.x + i);
    if (sub) {
        float d0 = 0.f, d1 = 0.f;
        if (own) {
            const float* d = a.conv.dyn + t * a.conv.ld + c / a.conv.group;
            d0 = d[0], d1 = d[a.E / a.conv.group];
        }
        const float4 y = held ? turn128warp(inner4(a.y.u + i, (size_t) a.y.T * a.E, a.y.parts), sy, lane) : make_float4(0.f, 0.f, 0.f, 0.f);
        to4(ys[warp] + 4 * lane, y);
        __syncthreads();
        if (!own) return;
        x = add4(x, conv2(b0, d0, y, b1, d1, at4(ys[warp - 1] + 4 * lane), t > bk::seg_first(segs, t)));
        to4(a.out + i, x);
    }
    if (!own || !a.w) return;
    const float s = warp_sum(__fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, __fmaf_rn(x.y, x.y, __fmul_rn(x.x, x.x)))));
    if (lane == 0) a.ss[t * (a.E / kHad) + b] = s;
    const float4 v = mul4(x, w);
#pragma unroll
    for (int m = 0; m < Next; ++m)
        if (m < a.next.n) pack128held(v, sn[m], reinterpret_cast<__half*>(a.next.hi), a.next.inv, m, t, a.next.T, (int) a.E, b, lane);
}

// ---- the convolution before a sublayer

// A block holds a row: a warp one block of 128 of the kernel projection's outputs, then every kRowWarps-th block of the row's
// channels.
constexpr int kRowWarps = 13, kHeldBlocks = 4;
__global__ void __launch_bounds__(32 * kRowWarps) draft_pre_conv_kernel(DraftPreConv a, bk::WindowSegs segs) {
    alignas(16) __shared__ float dr[kRowWarps * kHad];
    __shared__ float part[2][2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.x, off = warp * kHad + 4 * lane;
    const int nb = (int) a.E / kHad, groups = (int) a.E / a.conv.group;
    const bool proj = off < a.conv.ld;
    float4 b0[kHeldBlocks], b1[kHeldBlocks], w[kHeldBlocks];
    uint2 s0[kHeldBlocks], s1[kHeldBlocks];
#pragma unroll
    for (int j = 0; j < kHeldBlocks; ++j) {
        if (warp + j * kRowWarps >= nb) continue;
        const int c = off + j * kRowWarps * kHad;
        b0[j] = at4(a.conv.base + c), b1[j] = at4(a.conv.base + a.E + c), w[j] = at4(a.w + c);
        s0[j] = at2(a.next.suh[0] + c);
        if (a.next.n > 1) s1[j] = at2(a.next.suh[1] + c);
    }
    uint2 sd{};
    if (proj) sd = at2(a.d.svh + off);
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const bool two = t > bk::seg_first(segs, t);
    float4 x0[kHeldBlocks], x1[kHeldBlocks];
#pragma unroll
    for (int j = 0; j < kHeldBlocks; ++j) {
        if (warp + j * kRowWarps >= nb) continue;
        const float* x = a.x + t * a.E + off + j * kRowWarps * kHad;
        x0[j] = at4(x);
        if (two) x1[j] = at4(x - a.E);
    }
    float q0 = 0.f, q1 = 0.f;
    if (tid < nb) {
        const float* s = a.ss + (int64_t) t * nb + tid;
        q0 = s[0];
        if (two) q1 = s[-nb];
    }
    float4 y{};
    if (proj) y = turn128warp(inner4(a.d.u + t * a.conv.ld + off, (size_t) a.d.T * a.conv.ld, a.d.parts), sd, lane);
    if (warp < kSumThreads / 32) {
        q0 = warp_sum(q0), q1 = warp_sum(q1);
        if (lane == 0) part[0][warp] = q0, part[1][warp] = q1;
    }
    to4(dr + off, y);
    __syncthreads();
    const float in0 = inv_rms(part[0], a.E, a.eps), in1 = two ? inv_rms(part[1], a.E, a.eps) : 0.f;
    if (proj) to4(a.conv.dyn + t * a.conv.ld + off, mul4(y, in0));
#pragma unroll
    for (int j = 0; j < kHeldBlocks; ++j) {
        const int b = warp + j * kRowWarps;
        if (b >= nb) break;
        const int g = (off + j * kRowWarps * kHad) / a.conv.group;
        const float4 p = two ? mul4(mul4(x1[j], w[j]), in1) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v = conv2(b0[j], __fmul_rn(dr[g], in0), mul4(mul4(x0[j], w[j]), in0), b1[j], __fmul_rn(dr[groups + g], in0), p, two);
        __half* hi = reinterpret_cast<__half*>(a.next.hi);
        pack128held(v, s0[j], hi, a.next.inv, 0, t, a.next.T, (int) a.E, b, lane);
        if (a.next.n > 1) pack128held(v, s1[j], hi, a.next.inv, 1, t, a.next.T, (int) a.E, b, lane);
    }
}

// ---- the heads

// A warp a head: the queries', then the keys', then the values'.
constexpr int kHeadWarps = 8;
__device__ __forceinline__ uint2 halves4(float4 v) {
    const __half2 a = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y)), b = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
    return make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}
// attn_qk_prepare's sum of a head's squares: a thread a value there, so 32 of them are eight lanes here
__device__ __forceinline__ float head_sum(float4 v) {
    float4 s = mul4(v, v);
#pragma unroll
    for (int o = 4; o; o >>= 1)
        s = add4(s, make_float4(__shfl_xor_sync(0xffffffffu, s.x, o), __shfl_xor_sync(0xffffffffu, s.y, o),
                                __shfl_xor_sync(0xffffffffu, s.z, o), __shfl_xor_sync(0xffffffffu, s.w, o)));
    const float r = __fadd_rn(__fadd_rn(s.x, s.z), __fadd_rn(s.y, s.w));
    float t = __shfl_sync(0xffffffffu, r, 0);
#pragma unroll
    for (int q = 8; q < 32; q += 8) t = __fadd_rn(t, __shfl_sync(0xffffffffu, r, q));
    return t;
}
__global__ void __launch_bounds__(32 * kHeadWarps) draft_heads_kernel(DraftHeads a, DraftRings r) {
    __shared__ float part[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.y, j = (int) blockIdx.x * kHeadWarps + warp;
    const bool live = j < a.n_head + 2 * a.n_kv, is_q = j < a.n_head, is_v = j >= a.n_head + a.n_kv;
    const int off = j * kHad + 4 * lane;
    uint2 sy{};
    float4 nw{};
    if (live) sy = at2(a.y.svh + off);
    if (live && !is_v) nw = at4((is_q ? a.q_norm : a.k_norm) + 4 * lane);
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int k = bk::seg_of(r.segs, t);
    const int64_t c0 = r.cell0_dev[k] ? (int64_t) *r.cell0_dev[k] : r.cell0[k];
    const float at = (float) a.pos[(int64_t) t * 3];
    float q = 0.f;
    if (a.ss && tid < a.E / kHad) q = a.ss[t * (a.E / kHad) + tid];
    float4 y{};
    if (live) y = turn128warp(inner4(a.y.u + t * a.y.rows + off, (size_t) a.y.T * a.y.rows, a.y.parts), sy, lane);
    if (a.ss) {
        if (warp < kSumThreads / 32) {
            q = warp_sum(q);
            if (lane == 0) part[warp] = q;
        }
        __syncthreads();
        y = mul4(y, inv_rms(part, a.E, a.eps_in));
    }
    if (!live) return;
    const int64_t cell = (c0 + (t - bk::seg_first(r.segs, t))) % r.cap;
    if (is_v) {
        *reinterpret_cast<uint2*>(r.v[k] + (cell * a.n_kv + (j - a.n_head - a.n_kv)) * kHad + 4 * lane) = halves4(y);
        return;
    }
    const float inv = rsqrtf(__fadd_rn(__fmul_rn(head_sum(y), 1.0f / (float) kHad), a.eps));
    y = mul4(mul4(y, inv), nw);
    // the rotation of values d and d + 64: lanes 16 apart
    const float4 p = make_float4(__shfl_xor_sync(0xffffffffu, y.x, 16), __shfl_xor_sync(0xffffffffu, y.y, 16),
                                 __shfl_xor_sync(0xffffffffu, y.z, 16), __shfl_xor_sync(0xffffffffu, y.w, 16));
    const bool low = lane < 16;
    const auto turned = [&](float v, float o, int e) {
        float sn, cs;
        sincosf(__fmul_rn(at, a.rope.inv_freq[4 * (lane & 15) + e]), &sn, &cs);
        const float m = __fmul_rn(o, sn);
        return __fmaf_rn(v, cs, low ? -m : m);
    };
    y = make_float4(turned(y.x, p.x, 0), turned(y.y, p.y, 1), turned(y.z, p.z, 2), turned(y.w, p.w, 3));
    if (is_q) to4(a.q_out + ((int64_t) t * a.n_head + j) * kHad + 4 * lane, y);
    else *reinterpret_cast<uint2*>(r.k[k] + (cell * a.n_kv + (j - a.n_head)) * kHad + 4 * lane) = halves4(y);
}

// ---- the attention's merge

// The attention's segments, for the splits it wrote: a segment's keys end `ahead` past its first position.
struct MergeSegs {
    struct Seg {
        int64_t pos0, min_pos, window, ahead;
        const int32_t *pos_dev, *min_pos_dev;
    };
    bk::WindowSegs rows;
    Seg s[bk::kWindowSegsMax];
};
__device__ __forceinline__ int live_splits(const MergeSegs::Seg& s, int splits) {
    const int64_t pos0 = s.pos_dev ? (int64_t) *s.pos_dev : s.pos0;
    return bk::gqa_window_live_splits(pos0, s.min_pos_dev ? (int64_t) *s.min_pos_dev : s.min_pos, s.window, pos0 + s.ahead, splits);
}

// A warp a (row, head): its splits' partial rows {max, sum, values}, each weighted by 2^(max - the row's), in their order. All of
// them are read at once and the live ones used.
constexpr int kSplitsHeld = 16;
__global__ void __launch_bounds__(32 * kHeadWarps) draft_merge_kernel(const float* part, int splits, int n_head, MergeSegs segs, StqNext next) {
    __shared__ float wt[kHeadWarps][kSplitsHeld], ls[kHeadWarps][kSplitsHeld];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.y, h = (int) blockIdx.x * kHeadWarps + warp;
    const bool live = h < n_head;
    uint2 sn{};
    if (live) sn = at2(next.suh[0] + h * kHad + 4 * lane);
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    if (!live) return;
    constexpr int kRow = kHad + 2;
    const float* p = part + ((int64_t) t * n_head + h) * splits * kRow;
    float2 v0[kSplitsHeld], v1[kSplitsHeld];   // a split's row starts at an odd pair: eight bytes a load
    float2 ml = make_float2(-INFINITY, 0.f);
    if (lane < splits) ml = *reinterpret_cast<const float2*>(p + lane * kRow);
#pragma unroll
    for (int s = 0; s < kSplitsHeld; ++s) {
        if (s >= splits) break;
        const float2* v = reinterpret_cast<const float2*>(p + s * kRow + 2 + 4 * lane);
        v0[s] = v[0], v1[s] = v[1];
    }
    const int live_to = live_splits(segs.s[bk::seg_of(segs.rows, t)], splits);
    if (lane >= live_to) ml.x = -INFINITY;
    float m = ml.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane < live_to) wt[warp][lane] = exp2f(__fsub_rn(ml.x, m)), ls[warp][lane] = ml.y;
    __syncwarp();
    float l = 0.f;
    float4 o{};
#pragma unroll
    for (int s = 0; s < kSplitsHeld; ++s) {
        if (s >= live_to) break;
        const float w = wt[warp][s];
        l = __fmaf_rn(ls[warp][s], w, l);
        o = fma4(make_float4(v0[s].x, v0[s].y, v1[s].x, v1[s].y), make_float4(w, w, w, w), o);
    }
    pack128held(make_float4(o.x / l, o.y / l, o.z / l, o.w / l), sn, reinterpret_cast<__half*>(next.hi), next.inv, 0, t, next.T,
                n_head * kHad, h, lane);
}

// ---- a product's outputs as they are

__global__ void __launch_bounds__(128) stq_turn_kernel(StqInner a, int64_t off, int64_t n, float* y, int64_t ld, bool add) {
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    const int64_t i = ((int64_t) blockIdx.x * 4 + (threadIdx.x >> 5)) * kHad + 4 * lane;
    uint2 s{};
    if (i < n) s = at2(a.svh + off + i);
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    if (i >= n) return;
    float* out = y + t * ld + i;
    float4 was{};
    if (add) was = at4(out);
    const float4 v = turn128warp(inner4(a.u + t * a.rows + off + i, (size_t) a.T * a.rows, a.parts), s, lane);
    to4(out, add ? add4(was, v) : v);
}

void need_next(const StqNext& n, int rows, const char* what) {
    need(n.n >= 1 && n.n <= kStqNextMax && n.hi && n.inv && n.T >= rows, what);
}

}  // namespace

bool draft_glue_fits(int64_t E, int conv_group, int head_dim, int layers, int64_t cells) {
    const int64_t proj = conv_group > 0 ? 4 * E / conv_group : 0;   // a kernel projection's outputs
    return E > 0 && E % kHad == 0 && E <= (int64_t) kRowWarps * kHeldBlocks * kHad && E <= (int64_t) kSumThreads * kHad && proj > 0 &&
           conv_group % 4 == 0 && proj % kHad == 0 && proj <= kRowWarps * kHad && head_dim == kHad && layers <= kStqNextMax &&
           bk::gqa_window_splits(cells, true) <= kSplitsHeld;
}

StqInner stq_inner(const StqDenseMat& m, int T, const StqDecodeScratch& sc) {
    return {sc.inner_u, m.svh, m.rows, T, stq_dense_parts(m, T)};
}

StqDecodeScratch stq_input_slot(const StqDecodeScratch& sc, int i, int T, int64_t K) {
    StqDecodeScratch s = sc;
    s.act_hi += (int64_t) i * T * K;
    s.act_inv += (int64_t) i * T * (K / kHad);
    s.max_k = std::min(sc.max_k, (sc.max_k * sc.max_rows - (int64_t) i * T * K) / T);
    return s;
}

void draft_residual(const DraftResidual& r, int rows, const bk::WindowSegs& segs, void* stream) {
    if (rows <= 0) return;
    need(r.x && r.E > 0 && r.E % kHad == 0 && (!r.y.u || (r.out && r.y.rows == r.E && r.y.T >= rows && r.conv.group % 4 == 0)), "draft_residual: shape");
    if (r.w) need_next(r.next, rows, "draft_residual: the next input");
    bk::launch_pdl(r.next.n <= 1 ? draft_residual_kernel<1> : draft_residual_kernel<kStqNextMax>,
                   dim3((unsigned) (r.E / kHad), blocks_of(rows, kGroupRows)), dim3(32 * (kGroupRows + 1)), 0,
                   static_cast<cudaStream_t>(stream), r, rows, segs);
    check("draft_residual");
}

void draft_pre_conv(const DraftPreConv& p, int rows, const bk::WindowSegs& segs, void* stream) {
    if (rows <= 0) return;
    need(p.E > 0 && p.E % kHad == 0 && p.E <= (int64_t) kRowWarps * kHeldBlocks * kHad && p.d.rows == p.conv.ld && p.conv.ld % kHad == 0 &&
             p.conv.ld <= kRowWarps * kHad && p.conv.group % 4 == 0 && p.d.T >= rows && p.next.n <= 2,
         "draft_pre_conv: shape");
    need_next(p.next, rows, "draft_pre_conv: the next input");
    bk::launch_pdl(draft_pre_conv_kernel, dim3((unsigned) rows), dim3(32 * kRowWarps), 0, static_cast<cudaStream_t>(stream), p, segs);
    check("draft_pre_conv");
}

void draft_heads(const DraftHeads& h, const DraftRings& rings, int rows, void* stream) {
    if (rows <= 0) return;
    need(h.y.rows == (int64_t) (h.n_head + 2 * h.n_kv) * kHad && h.y.T >= rows && h.rope.rot == kHad && rings.cap > 0 &&
             (!h.ss || h.E / kHad <= kSumThreads),
         "draft_heads: shape");
    DraftHeads a = h;
    for (int i = 0; i < kHad / 2; ++i) a.rope.inv_freq[i] = (float) std::pow((double) h.rope.theta, -2.0 * (double) i / (double) kHad);
    bk::launch_pdl(draft_heads_kernel, dim3(blocks_of(h.n_head + 2 * h.n_kv, kHeadWarps), (unsigned) rows), dim3(32 * kHeadWarps), 0,
                   static_cast<cudaStream_t>(stream), a, rings);
    check("draft_heads");
}

void draft_merge(const float* part, int64_t cells, int n_head, const bk::GqaWindowSeg* segs, int n_seg, const StqNext& next, void* stream) {
    const int splits = bk::gqa_window_splits(cells, true);
    need(splits <= kSplitsHeld && n_seg >= 1 && n_seg <= bk::kWindowSegsMax, "draft_merge: splits");
    MergeSegs m{};
    m.rows.n = n_seg;
    for (int i = 0; i < n_seg; ++i) {
        const bk::GqaWindowSeg& g = segs[i];
        need(!g.causal, "draft_merge: a causal segment");
        m.rows.row0[i + 1] = m.rows.row0[i] + g.T;
        m.s[i] = {g.pos0, g.min_pos, g.window, g.pos_dev ? g.T : g.hi - g.pos0, g.pos_dev, g.min_pos_dev};
    }
    const int rows = m.rows.row0[n_seg];
    need_next(next, rows, "draft_merge: the next input");
    bk::launch_pdl(draft_merge_kernel, dim3(blocks_of(n_head, kHeadWarps), (unsigned) rows), dim3(32 * kHeadWarps), 0,
                   static_cast<cudaStream_t>(stream), part, splits, n_head, m, next);
    check("draft_merge");
}

void stq_turn(const StqInner& in, int64_t off, int64_t n, float* y, int64_t ld, int rows, bool add, void* stream) {
    if (rows <= 0) return;
    need(off % kHad == 0 && n % kHad == 0 && off + n <= in.rows && in.T >= rows && ld % 4 == 0, "stq_turn: shape");
    bk::launch_pdl(stq_turn_kernel, dim3(blocks_of(n, 4 * kHad), (unsigned) rows), dim3(128), 0, static_cast<cudaStream_t>(stream), in, off, n,
                   y, ld, add);
    check("stq_turn");
}

}  // namespace basalt::models::museglimmer
