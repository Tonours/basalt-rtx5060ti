// src/models/museglimmer/kernels/attn.cu - the attention's preparation, the rotary tables and the decode attention's merge
// with the output gate (basalt/models/museglimmer/kernels.hpp; the chunks in attn_mma.cu, attn_fp4.cu and attn_win.cu).
//
// A warp holds one head row of 128: lane L the dims [4L, 4L + 4), so dim i and its rotary partner i + 64 sit in lanes L and
// L + 16. A rotation's cos and sin come from the rotary tables (RopeTab).
#include "basalt/models/museglimmer/kernels.hpp"

#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "stq_pair_common.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int D = kHeadDim / 32;   // dims a lane holds

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ const SegKv& seg_kv(const KvSegs& kv, int row) {
    return kv.c[kv.at.n > 0 ? bk::seg_of(kv.at, row) : 0];
}

// The rotation of a head row held across the warp: lanes 0..15 hold the first half's dims, 16..31 their partners. Dim i
// (i < rot) becomes x_i cos - x_{i+h} sin, its partner x_{i+h} cos + x_i sin, the angle's cos and sin from the tables: `turn`,
// the lane's four of them, loaded ahead of the values.
__device__ __forceinline__ void angles(float2 (&turn)[D], int lane, int rot, int pos, const RopeTab& t) {
    constexpr int H = kHeadDim / 2;
    const float2* lo_row = reinterpret_cast<const float2*>(t.lo) + (size_t) (pos & 255) * H;
    const float2* hi_row = reinterpret_cast<const float2*>(t.hi) + (size_t) (pos >> 8) * H;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const int d = (lane & 15) * D + i;   // the pair's first dim
        turn[i] = make_float2(1.f, 0.f);
        if (d >= rot) continue;
        const float2 a = hi_row[d], b = lo_row[d];
        turn[i] = make_float2(a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y);
    }
}
__device__ __forceinline__ void rotate(float (&x)[D], int lane, int rot, const float2 (&turn)[D]) {
    float other[D];
#pragma unroll
    for (int i = 0; i < D; ++i) other[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
    const bool hi = lane >= 16;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const float c = turn[i].x, s = turn[i].y;
        if ((lane & 15) * D + i < rot) x[i] = hi ? x[i] * c + other[i] * s : x[i] * c - other[i] * s;
    }
}

// ---- preparation: one warp per (row, item); items are the q heads, then the k heads, then the v heads
// The cells of the keys before row blockIdx.y's position that its attention reads (the latest p.warm_keys of them) into L2,
// when the row is the last of its segment: the blocks of the row split the cells' 128-byte lines. The keys are older than
// the window's, written by earlier calls, so this runs before the wait.
__device__ __forceinline__ void warm_keys(const Prep& p, int rows) {
    const int r = blockIdx.y;
    if (r >= rows) return;
    if (r + 1 < rows && (p.kv.at.n == 0 || bk::seg_of(p.kv.at, r + 1) == bk::seg_of(p.kv.at, r))) return;
    const int64_t pos = p.pos[r];
    int64_t lo = p.sh.window > 0 ? pos - p.sh.window + 1 : 0;
    if (lo < pos - p.warm_keys) lo = pos - p.warm_keys;
    if (lo < 0) lo = 0;
    if (lo >= pos) return;
    const SegKv& c = seg_kv(p.kv, r);
    const int64_t len = kv_cell_bytes(p.kv_type, p.sh.n_kv, kHeadDim);
    const int64_t codes = p.kv_type == KvType::N4 ? len : (int64_t) p.sh.n_kv * kHeadDim * (p.kv_type == KvType::F16 ? 2 : 1);
    const int64_t ks = c.cs ? c.cs : codes, vs = c.vcs ? c.vcs : codes;
    // A key and its value share the cell index. Walk the ring once from lo.
    const int64_t first = lo % c.cap;
    const int64_t count = min(pos - lo, c.cap);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        int64_t cell = first + i;
        if (cell >= c.cap) cell -= c.cap;
        const auto* k = static_cast<const uint8_t*>(c.k) + cell * ks;
        const auto* v = static_cast<const uint8_t*>(c.v) + cell * vs;
        for (int64_t off = 0; off < len; off += 128) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(k + off));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(v + off));
        }
        // The final byte can straddle one additional line for an unaligned cell.
        const int tail = (int) ((len - 1) & 127);
        if (((uintptr_t) k & 127) + tail >= 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(k + len - 1));
        if (((uintptr_t) v & 127) + tail >= 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(v + len - 1));
    }
}

// Query head g + 8 e of its key/value head's group, a row across the warp, as the sum of NVFP4 terms the decode attention
// multiplies an NVFP4 cache by (kv_fp4.cuh), into the group's fragments at `w`.
__device__ __forceinline__ void write_terms(float (&x)[D], int lane, int g, int e, uint32_t* w) {
    const auto word = [&](int t, int i) -> uint32_t& { return w[(4 * g + t) * kTermWords + i]; };
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const int up = m > 0x1p-100f ? 134 - (int) (__float_as_uint(m) >> 23) : 0;   // the head's largest into [128, 256)
    const float f = __uint_as_float((uint32_t) (127 + up) << 23);
#pragma unroll
    for (int i = 0; i < D; ++i) x[i] *= f;
    if (lane < 4) word(lane, 10 * kTerms + e) = (uint32_t) (127 - up) << 23;
#pragma unroll
    for (int term = 0; term < kTerms; ++term) {
        uint32_t c[D], codes = 0;
        uint32_t scales = kv4_term<OverQuad, -1, 4, 1>(x, c) << (8 * ((lane >> 2) & 3));
#pragma unroll
        for (int i = 0; i < D; ++i) codes |= c[i] << (4 * i);
        codes |= __shfl_xor_sync(0xffffffffu, codes, 1) << 16;   // eight channels, on the pair's even lane
        scales |= __shfl_xor_sync(0xffffffffu, scales, 4);
        scales |= __shfl_xor_sync(0xffffffffu, scales, 8);       // the step's four
        const int step = lane >> 4, eight = (lane >> 1) & 7;
        if ((lane & 1) == 0) word(eight & 3, 8 * term + 4 * step + 2 * (eight >> 2) + e) = codes;
        if ((lane & 15) < 2) word(e + 2 * (lane & 1), 8 * kTerms + 2 * term + step) = scales;
    }
}

// Query head g + 8 e of its key/value head's group, a row across the warp, as the two fp16 terms the decode attention
// multiplies a window layer's ring by (attn_split.cuh), into the group's fragments at `w`.
__device__ __forceinline__ void write_halves(const float (&x)[D], int lane, int g, int e, uint32_t* w) {
#pragma unroll
    for (int p = 0; p < D / 2; ++p) {
        const float a = x[2 * p], b = x[2 * p + 1];
        const __half2 h = __floats2half2_rn(a, b);
        const float2 f = __half22float2(h);
        const int step = lane >> 2, at = 4 * g + 2 * (lane & 1) + p, i = e + (lane & 2);
        *reinterpret_cast<__half2*>(w + query_words(step, at) + i) = h;
        *reinterpret_cast<__half2*>(w + query_words(kQuerySteps + step, at) + i) = __floats2half2_rn(a - f.x, b - f.y);
    }
}

// Whether q_out takes the products' fragments: attn_decode's over an NVFP4 cache and over a window layer's fp16 ring.
__host__ __device__ __forceinline__ bool in_fragments(const Prep& p) {
    return p.decode && (p.kv_type == KvType::N4 || (p.kv_type == KvType::F16 && p.sh.window > 0));
}

// kParts: the partial sums p.qgkv's product left, or 0: p.q, p.k and p.v. What is older than the window is loaded before the wait.
template <int kParts>
__global__ void __launch_bounds__(128) prep_kernel(Prep p, int rows) {
    if (p.warm_keys > 0) warm_keys(p, rows);
    const int lane = threadIdx.x & 31;
    const LayerShape& sh = p.sh;
    const int item = (p.q_out ? 0 : sh.n_head) + blockIdx.x * 4 + (threadIdx.x >> 5), r = blockIdx.y;
    const bool on = item < sh.n_head + 2 * sh.n_kv && r < rows;
    const int kind = item < sh.n_head ? 0 : item < sh.n_head + sh.n_kv ? 1 : 2;   // 0 q, 1 k, 2 v
    const int head = kind == 0 ? item : kind == 1 ? item - sh.n_head : item - sh.n_head - sh.n_kv;
    const int out = ((kind == 0 ? 0 : sh.n_head) + item) * kHeadDim + lane * D;   // in [q | gate | k | v]
    int pos = 0;
    uint2 svh = {};
    float2 turn[D];
    if (on) {
        pos = p.pos[r];
        if constexpr (kParts > 0) svh = stq_detail::load_half4(p.qgkv.svh + out);
        if (kind < 2) angles(turn, lane, sh.rot, pos, p.rope);
    }
    bk::pdl_launch_dependents();   // the attention after it reads nothing before its own wait
    bk::pdl_wait();
    if (!on) return;
    float4 v4;
    if constexpr (kParts > 0) {
        const StqInner& y = p.qgkv;
        v4 = stq_detail::turn128warp(stq_detail::inner4<kParts>(y.u + (size_t) r * y.rows + out, (size_t) y.T * y.rows), svh, lane);
    } else {
        const float* src = kind == 0 ? p.q : kind == 1 ? p.k : p.v;
        const size_t at = (size_t) r * (kind == 0 ? p.ldq : kind == 1 ? p.ldk : p.ldv) + head * kHeadDim + lane * D;
        if (p.bf16) {
            const uint2 w = reinterpret_cast<const uint2*>(src)[at / D];
            v4 = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
        } else {
            v4 = *reinterpret_cast<const float4*>(src + at);
        }
    }
    float x[D] = {v4.x, v4.y, v4.z, v4.w};
    if (kind < 2) {   // the weightless norm (eps inside the root, as the reference's pow(mean + eps, -0.5))
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / sqrtf(stq_detail::warp_sum(ss) / (float) kHeadDim + p.eps);
        const float f = kind == 0 ? inv * p.q_scale : inv;
#pragma unroll
        for (int i = 0; i < D; ++i) x[i] *= f;
        rotate(x, lane, sh.rot, turn);
    }
    if (kind == 0 && in_fragments(p)) {
        const int i = head % kMaxGroup;
        auto* w = reinterpret_cast<uint32_t*>(p.q_out + term_offset(r, head / kMaxGroup, sh.n_head));
        if (p.kv_type == KvType::N4) write_terms(x, lane, i & 7, i >> 3, w);
        else write_halves(x, lane, i & 7, i >> 3, w);
        return;
    }
    if (kind == 0) {
        float* o = p.q_out + ((size_t) r * sh.n_head + head) * kHeadDim + lane * D;
        *reinterpret_cast<float4*>(o) = make_float4(x[0], x[1], x[2], x[3]);
        return;
    }
    const SegKv& c = seg_kv(p.kv, r);
    const int64_t key = tree_cell(p.tree ? p.tree + (size_t) r * kTreeSlots : nullptr, pos);
    const int64_t cell = key < c.cap ? key : key % c.cap;
    const int64_t cs = kind == 2 ? c.vcs : c.cs;
    uint8_t* base = static_cast<uint8_t*>(kind == 2 ? c.v : c.k);
    if (p.kv_type == KvType::F16) {
        __half2* o = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(base) + kv_elem(cs, cell, sh.n_kv, head, kHeadDim, 2) + lane * D);
        o[0] = __floats2half2_rn(x[0], x[1]);
        o[1] = __floats2half2_rn(x[2], x[3]);
        return;
    }
    if (p.kv_type == KvType::N4) {   // the group of 16 (4 lanes): its E4M3 scale and the codes against it, two bytes a lane
        constexpr int rb = kHeadDim / 2;   // a head's code bytes
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) amax = fmaxf(amax, fabsf(x[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t sb = kv4_group_scale(amax);
        const float sd = kv4_e4m3_value(sb);
        uint32_t q[D];
#pragma unroll
        for (int i = 0; i < D; ++i) q[i] = kv4_e2m1_code(fminf(fmaxf(__fdiv_rn(x[i], sd), -6.0f), 6.0f));
        uint8_t* cell0 = base + (cs ? cell * cs : cell * kv_cell_bytes(KvType::N4, sh.n_kv, kHeadDim));
        *reinterpret_cast<uint16_t*>(cell0 + head * rb + lane * 2) = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        if ((lane & 3) == 0) cell0[sh.n_kv * rb + head * (kHeadDim / kKvGroup4) + (lane >> 2)] = (uint8_t) sb;
        return;
    }
    uint8_t* codes = base + kv_elem(cs, cell, sh.n_kv, head, kHeadDim, 1) + lane * D;
    if (p.kv_type == KvType::F8) {   // unit scale, saturating
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < D; ++i) w |= (uint32_t) __nv_cvt_float_to_fp8(x[i], __NV_SATFINITE, __NV_E4M3) << (8 * i);
        *reinterpret_cast<uint32_t*>(codes) = w;
        return;
    }
    // I8: the 64-channel group's scale (lanes 0..15, 16..31) rounded to fp16, the codes against it
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sh16 = __float2half_rn(amax / 127.0f);
    const float sd = __half2float(sh16), inv = sd > 0.f ? 1.0f / sd : 0.f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const int q = max(-127, min(127, __float2int_rn(x[i] * inv)));
        w |= (uint32_t) (uint8_t) (int8_t) q << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(codes) = w;
    if ((lane & 15) == 0) {
        __half* sc = reinterpret_cast<__half*>(base + kv_elem(cs, cell, sh.n_kv, 0, kHeadDim, 1) + (int64_t) sh.n_kv * kHeadDim);
        sc[head * (kHeadDim / kKvGroup) + (lane >> 4)] = sh16;
    }
}

// ---- decode attention: the chunks on the tensor cores (attn_mma.cu, attn_fp4.cu, attn_win.cu), then their merge

// A warp a (row, head): the row's chunks merged in chunk order, each chunk's weight exp(max - M) computed once; the output times
// sigmoid(gate), as the next product's input. The gate, ready since before the attention, is worked out before the wait (kParts
// as prep_kernel's); the chunks are read after it, kAtOnce in a pass. The max is exact in any order, the sums run in chunk order
// as a loop over the chunks would.
constexpr int kMergeWarps = 4;
template <int kParts, int kAtOnce>
__global__ void __launch_bounds__(32 * kMergeWarps) attn_merge_kernel(Attn a, int rows) {
    using namespace stq_detail;
    bk::pdl_launch_dependents();   // the product after it stages its weights while the attention ends
    __shared__ float wt[kMergeWarps][kMaxChunks], ls[kMergeWarps][kMaxChunks];
    const LayerShape& sh = a.sh;
    constexpr int hd = kHeadDim;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, item = blockIdx.x * kMergeWarps + warp;
    const int heads = a.first_group ? kPeerHeads : sh.n_head;
    const int r = item / heads, head = item % heads, off = head * hd + 4 * lane;
    if (r >= rows) return;
    const size_t full_item = (size_t) r * sh.n_head + head;
    const Split sp = split_of(a.pos[r], sh.window, cut_of(a.kv_type, sh.window));
    float4 g;
    if constexpr (kParts > 0) {
        const StqInner& y = a.qgkv;
        const int out = sh.n_head * hd + off;   // in [q | gate | k | v]
        g = turn128warp(inner4<kParts>(y.u + (size_t) (a.stq_r0 + r) * y.rows + out, (size_t) y.T * y.rows), load_half4(y.svh + out), lane);
    } else {
        g = *reinterpret_cast<const float4*>(a.gate + (size_t) r * a.ld_gate + off);
    }
    const auto sigmoid = [](float v) { return 1.0f / (1.0f + expf(-v)); };
    g = make_float4(sigmoid(g.x), sigmoid(g.y), sigmoid(g.z), sigmoid(g.w));
    uint2 suh = {};
    if (a.stq_suh) suh = load_half4(a.stq_suh + off);
    bk::pdl_wait();
    const size_t at = full_item * kMaxChunks;
    const float4* part = reinterpret_cast<const float4*>(a.scratch + at * hd + 4 * lane);
    const float2* ml = reinterpret_cast<const float2*>(a.scratch + part_ml(rows, sh.n_head) + 2 * at);
    constexpr int kHeld = (kMaxChunks + 31) / 32;   // (max, sum) pairs a lane holds
    float2 v[kHeld];
    float4 p[kAtOnce];
#pragma unroll
    for (int k = 0; k < kHeld; ++k) v[k] = lane + 32 * k < sp.chunks ? ml[lane + 32 * k] : make_float2(-INFINITY, 0.f);
#pragma unroll
    for (int c = 0; c < kAtOnce; ++c) p[c] = part[(size_t) (c < sp.chunks ? c : 0) * (hd / 4)];
    float M = v[0].x;
#pragma unroll
    for (int k = 1; k < kHeld; ++k) M = fmaxf(M, v[k].x);
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
#pragma unroll
    for (int k = 0; k < kHeld; ++k)
        if (lane + 32 * k < sp.chunks) wt[warp][lane + 32 * k] = expf(v[k].x - M), ls[warp][lane + 32 * k] = v[k].y;
    __syncwarp();
    float L = 0.f;
    float4 A = {};
#pragma unroll 1
    for (int c0 = 0; c0 < sp.chunks; c0 += kAtOnce) {
        if (c0) {
#pragma unroll
            for (int c = 0; c < kAtOnce; ++c) p[c] = part[(size_t) (c0 + c < sp.chunks ? c0 + c : 0) * (hd / 4)];
        }
#pragma unroll
        for (int c = 0; c < kAtOnce; ++c)
            if (c0 + c < sp.chunks) {
                const float w = wt[warp][c0 + c];
                L += ls[warp][c0 + c] * w;
                A = make_float4(fmaf(p[c].x, w, A.x), fmaf(p[c].y, w, A.y), fmaf(p[c].z, w, A.z), fmaf(p[c].w, w, A.w));
            }
    }
    const float inv_l = 1.0f / L;
    const float4 o = make_float4(A.x * inv_l * g.x, A.y * inv_l * g.y, A.z * inv_l * g.z, A.w * inv_l * g.w);
    if (a.stq_suh)
        pack128held(o, suh, reinterpret_cast<__half*>(a.stq_hi), a.stq_inv, 0, a.stq_r0 + r, a.stq_T, sh.n_head * hd, head, lane);
    else
        *reinterpret_cast<ushort4*>(static_cast<uint16_t*>(a.act) + full_item * hd + 4 * lane) =
            make_ushort4(bk::bf16_from_f32(o.x), bk::bf16_from_f32(o.y), bk::bf16_from_f32(o.z), bk::bf16_from_f32(o.w));
}

// Words i0 .. i0 + n - 1 of the path's rows into place, in order: row r of `base` is `stride` bytes long, in cell (w0 + r) % cap.
template <class Word>
__device__ __forceinline__ void compact_rows(const int32_t* path, int len, void* base, int64_t stride, int64_t w0, int64_t cap, int i0,
                                             int n) {
    uint8_t* at = static_cast<uint8_t*>(base);
    for (int k = 1; k < len; ++k) {
        if (path[k] == k) continue;
        const Word* src = reinterpret_cast<const Word*>(at + ((w0 + path[k]) % cap) * stride) + i0;
        Word* dst = reinterpret_cast<Word*>(at + ((w0 + k) % cap) * stride) + i0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
    }
}

// blocks 0 .. 2 n - 1: a layer's k or v cells; then kRowSlices blocks, each a slice of every row, the first the positions too
constexpr int kRowSlices = 4;
__global__ void __launch_bounds__(256) tree_compact_kernel(TreeCompact t) {
    __shared__ int32_t picks[kTreeSlots - 1], path[kTreeSlots - 1];
    __shared__ int len;
    const int b = blockIdx.x, l = b / 2, i = threadIdx.x;
    if (i < t.nodes) picks[i] = t.picks[i];
    __syncthreads();
    if (i == 0) len = tree_path(picks, t.tokens, t.parents, t.nodes, path);
    __syncthreads();
    if (l < t.n) {
        const SegKv& c = t.c[l];
        const int64_t cs = b & 1 ? c.vcs : c.cs;
        compact_rows<uint32_t>(path, len, b & 1 ? c.v : c.k, cs ? cs : t.cell_bytes[l], t.w0, c.cap, 0, t.cell_bytes[l] / 4);
        return;
    }
    const int slice = b - 2 * t.n;
    if (slice == 0 && t.pos && i < 3 * t.nodes) t.pos[i] = (int32_t) (t.w0 + i / 3);
    const int words = (int) (t.row_bytes / 16), n = (words + kRowSlices - 1) / kRowSlices;
    if (t.rows) compact_rows<uint4>(path, len, t.rows, t.row_bytes, 0, INT64_MAX, slice * n, min(n, words - slice * n));
}

// Coalesced host NUMA VMM -> VRAM copy of global KV keys and values into device staging so attention reads from VRAM
// instead of issuing uncached/repeated PCIe loads. Prefix copies `[0..first-1]` before attn_prep; Tail copies
// `[first..last]` written by attn_prep; Full copies `[0..last]` (or `[0..max_cells-1]` when pos and tree are null).
__device__ __forceinline__ void stage_host_kv_body(const StageHostKv& s) {
    int64_t c0 = 0, c1 = 0;
    if (!s.pos && !s.tree) {
        c1 = s.max_cells;
    } else {
        int64_t first = 0, last = 0;
        if (s.tree) {
            first = (int64_t) s.tree[0];
            last = first + s.rows - 1;
        } else {
            first = last = (int64_t) s.pos[0];
            for (int r = 1; r < s.rows; ++r) {
                const int64_t p = (int64_t) s.pos[r];
                if (p < first) first = p;
                if (p > last) last = p;
            }
        }
        if (s.mode == StageHostMode::Prefix) {
            c0 = 0;
            c1 = first < s.max_cells ? first : s.max_cells;
        } else if (s.mode == StageHostMode::Tail) {
            c0 = s.from_cell >= 0 ? s.from_cell : (first > 0 ? first : 0);
            c1 = last + 1 < s.max_cells ? last + 1 : s.max_cells;
        } else {
            c0 = 0;
            c1 = last + 1 < s.max_cells ? last + 1 : s.max_cells;
        }
    }
    if (c1 <= c0) return;
    const uint4* src = static_cast<const uint4*>(blockIdx.y ? s.v_src : s.k_src);
    uint4* dst = static_cast<uint4*>(blockIdx.y ? s.v_dst : s.k_dst);
    const size_t epc = (size_t) (s.cell_bytes / 16);
    const size_t n4 = (size_t) c1 * epc;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) c0 * epc + (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n4; i += 4 * stride) {
        const uint4 a0 = __ldg(src + i);
        const uint4 a1 = __ldg(src + i + stride);
        const uint4 a2 = __ldg(src + i + 2 * stride);
        const uint4 a3 = __ldg(src + i + 3 * stride);
        dst[i] = a0;
        dst[i + stride] = a1;
        dst[i + 2 * stride] = a2;
        dst[i + 3 * stride] = a3;
    }
    for (; i < n4; i += stride) dst[i] = __ldg(src + i);
}

__global__ void __launch_bounds__(256) stage_host_kv_kernel(StageHostKv s) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_host_kv_body(s);
}

void check_shape(const LayerShape& sh) {
    if (sh.hd != kHeadDim || sh.n_kv < 1 || sh.n_head % sh.n_kv || sh.n_head > kMaxHeads || sh.n_head / sh.n_kv > kMaxGroup ||
        sh.rot < 0 || sh.rot > sh.hd / 2)
        throw std::invalid_argument("museglimmer attention: unsupported shape");
}
// The projections as their product left them, for `rows` rows.
void check_inner(const StqInner& y, const LayerShape& sh, int rows) {
    if (y.u && (y.rows != 2 * (int64_t) (sh.n_head + sh.n_kv) * sh.hd || y.T < rows))
        throw std::invalid_argument("museglimmer attention: not the projections' product");
}

template <int kAtOnce>
void launch_merge(const Attn& a, int rows, cudaStream_t st) {
    const auto kernel = !a.qgkv.u            ? attn_merge_kernel<0, kAtOnce>
                        : a.qgkv.parts == 1 ? attn_merge_kernel<1, kAtOnce>
                                            : attn_merge_kernel<stq_detail::kRowsParts, kAtOnce>;
    const int heads = a.first_group ? kPeerHeads : a.sh.n_head;
    const unsigned blocks = (unsigned) (rows * heads + kMergeWarps - 1) / kMergeWarps;
    bk::launch_pdl(kernel, dim3(blocks), dim3(32 * kMergeWarps), 0, st, a, rows);
}

}  // namespace

void attn_prep(const Prep& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    if (in_fragments(p) && p.sh.n_head != p.sh.n_kv * kMaxGroup)
        throw std::invalid_argument("museglimmer attn_prep: unsupported shape");
    check_inner(p.qgkv, p.sh, rows);
    const int items = (p.q_out ? p.sh.n_head : 0) + 2 * p.sh.n_kv;
    const auto kernel = !p.qgkv.u ? prep_kernel<0> : p.qgkv.parts == 1 ? prep_kernel<1> : prep_kernel<stq_detail::kRowsParts>;
    bk::launch_pdl(kernel, dim3((unsigned) ((items + 3) / 4), (unsigned) rows), dim3(128), 0, (cudaStream_t) stream, p, rows);
    check("attn_prep");
}

void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi) {
    const int h = hd / 2;
    for (int i = 0; i < h; ++i) {
        const double f = i < rot ? std::pow(base, -2.0 * i / hd) : 0.0;
        for (int b = 0; b < 256; ++b) {
            lo[((size_t) b * h + i) * 2] = (float) std::cos(b * f);
            lo[((size_t) b * h + i) * 2 + 1] = (float) std::sin(b * f);
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            hi[((size_t) a * h + i) * 2] = (float) std::cos((double) (a * 256) * f);
            hi[((size_t) a * h + i) * 2 + 1] = (float) std::sin((double) (a * 256) * f);
        }
    }
}

void tree_compact(const TreeCompact& t, void* stream) {
    if (t.nodes <= 0) return;
    if (t.nodes > kTreeSlots - 1 || !t.picks) throw std::invalid_argument("museglimmer tree_compact: unsupported tree");
    if (t.n < 0 || t.n > kTreeLayers || t.row_bytes % 16) throw std::invalid_argument("museglimmer tree_compact: unsupported caches");
    for (int l = 0; l < t.n; ++l)
        if (t.cell_bytes[l] <= 0 || t.cell_bytes[l] % 4) throw std::invalid_argument("museglimmer tree_compact: unsupported caches");
    tree_compact_kernel<<<2 * (unsigned) t.n + kRowSlices, 256, 0, (cudaStream_t) stream>>>(t);
    check("tree_compact");
}

void stage_host_kv(const StageHostKv& s, void* stream) {
    if (!s.k_src || !s.v_src || !s.k_dst || !s.v_dst || s.cell_bytes <= 0 || s.cell_bytes % 16 != 0 ||
        ((s.pos || s.tree) && s.rows <= 0))
        throw std::invalid_argument("museglimmer stage_host_kv: invalid staging parameters");
    const unsigned gx = s.sm_blocks > 0 ? (unsigned) s.sm_blocks
                                        : (s.mode == StageHostMode::Tail ? 32u : s.mode == StageHostMode::Prefix ? 64u : 256u);
    bk::launch_pdl(stage_host_kv_kernel, dim3(gx, 2), dim3(256), 0, (cudaStream_t) stream, s);
    check("stage_host_kv");
}

size_t attn_scratch_floats(int rows, int n_head, int hd) { return (size_t) rows * n_head * kMaxChunks * (hd + 2); }

void attn_decode(const Attn& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(a.sh);
    check_inner(a.qgkv, a.sh, a.stq_r0 + rows);
    cudaStream_t st = (cudaStream_t) stream;
    if (a.kv_type == KvType::N4) attn_chunks_fp4(a, rows, st);
    else if (a.kv_type == KvType::F16 && a.sh.window > 0) attn_chunks_win(a, rows, st);
    else attn_chunks(a, rows, st);
    if (cut_of(a.kv_type, a.sh.window).chunks <= 9) launch_merge<9>(a, rows, st);
    else launch_merge<18>(a, rows, st);
    check("attn_merge");
}

namespace {
template<bool Send>
__device__ __forceinline__ void head_cell(SegKv pool, int64_t pos, int j, unsigned* codes, unsigned* scales, int lane) {
    auto* cell = reinterpret_cast<unsigned*>(static_cast<char*>(j ? pool.v : pool.k) + pos * (j ? pool.vcs : pool.cs));
    if constexpr (Send) {
        codes[lane] = cell[32 + lane];
        if (lane == 0) *scales = cell[65];
    } else {
        cell[lane] = codes[lane];
        if (lane == 0) cell[32] = *scales;
    }
}

template<bool Send>
__device__ __forceinline__ void seed_heads(SegKv pool, int64_t start, int rows, unsigned* packet, unsigned t) {
    const int w = t >> 5;
    if (w < 2 * rows)
        head_cell<Send>(pool, start + (w >> 1), w & 1, packet + w * 32, packet + rows * 64 + w, t & 31);
}
template<bool Send>
__global__ void seed_heads_kernel(SegKv pool, int64_t start, int rows, unsigned* packet) {
    seed_heads<Send>(pool, start, rows, packet, blockIdx.x * blockDim.x + threadIdx.x);
}

static_assert(kHeadDim == 128 && kPeerWidth == 2048 && kPeerCellWords == 66);
template<bool Send>
__device__ __forceinline__ void exchange_heads(SegKv pool, int64_t gate_stride, const int32_t* pos, float* q, float* gate,
                                               unsigned* packet, int r, int t) {
    unsigned* row = packet + r * kPeerPacketWords;
    constexpr int half = kPeerWidth / 4;
    const int i = t % half;
    auto* data = reinterpret_cast<uint4*>(row);
    if constexpr (Send) {
        const auto* from = t < half ? q + (size_t) r * 2 * kPeerWidth : gate + (size_t) r * gate_stride;
        data[t] = reinterpret_cast<const uint4*>(from + kPeerWidth)[i];
    } else {
        auto* to = (t < half ? q : gate) + (size_t) r * kPeerWidth;
        reinterpret_cast<uint4*>(to)[i] = data[t];
    }
    if (t < 64) {
        unsigned* cells = row + 2 * kPeerWidth;
        const int j = t >> 5;
        head_cell<Send>(pool, pos[r], j, cells + 32 * j, cells + 64 + j, t & 31);
    }
}
template<bool Send>
__global__ void exchange_heads_kernel(SegKv pool, int64_t gate_stride, const int32_t* pos, float* q, float* gate, unsigned* packet) {
    exchange_heads<Send>(pool, gate_stride, pos, q, gate, packet, blockIdx.y, blockIdx.x * blockDim.x + threadIdx.x);
}
}  // namespace

void seed_peer_heads(bool send, SegKv pool, int64_t first, int rows, unsigned* packet, void* stream) {
    const unsigned blocks = (rows * 2 + 7) / 8;
    if (send) seed_heads_kernel<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(pool, first, rows, packet);
    else seed_heads_kernel<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(pool, first, rows, packet);
    check("seed_peer_heads");
}

void hand_off_heads(const Attn& a, int rows, unsigned* packet, void* stream) {
    exchange_heads_kernel<true><<<dim3(kPeerWidth / 256, rows), 128, 0, (cudaStream_t) stream>>>(
        a.kv.c[0], a.ld_gate, a.pos, const_cast<float*>(a.q), const_cast<float*>(a.gate), packet);
    check("hand_off_heads");
}
void take_heads(SegKv pool, int rows, const int32_t* pos, float* q, float* gate, unsigned* packet, void* stream) {
    exchange_heads_kernel<false><<<dim3(kPeerWidth / 256, rows), 128, 0, (cudaStream_t) stream>>>(
        pool, kPeerWidth, pos, q, gate, packet);
    check("take_heads");
}

}  // namespace basalt::models::museglimmer
