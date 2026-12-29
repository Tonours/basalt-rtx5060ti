// src/models/museglimmer/kernels/attn_frag.cuh - what the decode attention's chunk kernels (attn_mma.cu, attn_fp4.cu, attn_win.cu)
// share on the tensor cores: cp.async and ldmatrix over shared-memory addresses, the m16n8k16 fp16 products and packed fp16
// pairs; then, for the kernels whose warp takes a row's 16 query heads, a tile's scores into weights and its values into the
// row's outputs. Device inlines, no kernel.
#pragma once

#include "attn_split.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <utility>

namespace basalt::models::museglimmer {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
// A shared-memory base every address is an offset from: the compiler takes it as given instead of making it anew each time.
__device__ __forceinline__ unsigned smem_base(const void* p) {
    unsigned y;
    asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(smem_u32(p)));
    return y;
}

// 16 bytes at `src` to shared memory, or zeros without reading it.
__device__ __forceinline__ void cp16(unsigned dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int Pending>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending));
}

// Four 8 x 8 fp16 fragments (or the codes that fill them) from the lane's row at p + Off; `_t` transposed.
template <int Off = 0>
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4 + %5];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(Off));
}
template <int Off = 0>
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], unsigned p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + %5];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(Off));
}

template <int Off>
__device__ __forceinline__ void lds2(unsigned (&r)[2], unsigned p) {
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2 + %3];" : "=r"(r[0]), "=r"(r[1]) : "r"(p), "n"(Off));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// fp16 accumulators run at twice the rate of fp32 ones; c[e] packs the two columns of row g + 8 e
__device__ __forceinline__ void mma16816(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float2 unpack_h2(unsigned x) { return __half22float2(*reinterpret_cast<const __half2*>(&x)); }
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
// 2^x on the hardware's own operation, denormal results flushed (exp2f adds steps to keep them).
__device__ __forceinline__ float ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// f.operator()<0>() .. <N - 1>() in order.
template <int N, class F>
__device__ __forceinline__ void for_seq(F f) {
    [&]<int... i>(std::integer_sequence<int, i...>) { (f.template operator()<i>(), ...); }(std::make_integer_sequence<int, N>{});
}
// op over v(0) .. v(N - 1) as a balanced tree (N a power of two): its steps do not wait on each other as a chain's do.
template <int N, class V, class Op>
__device__ __forceinline__ auto tree_reduce(V v, Op op) {
    decltype(v(0)) x[N];
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] = v(i);
#pragma unroll
    for (int n = N / 2; n > 0; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; ++i) x[i] = op(x[2 * i], x[2 * i + 1]);
    return x[0];
}

// ---- a warp a row, its 16 query heads the products' rows: lane 4 g + t holds query heads g + 8 e and, of a tile's groups of 8
// keys n, keys 8 n + 2 t + c (e, c in 0..1), as s[n][2 e + c]

// Where a lane reads its fragments of a tile. Every row's: at even steps from the lane's first row of keys, of the keys'
// scales and of values, rows KeyRow and ValRow bytes apart. K: 16 keys, Step: 32 bytes of a key's row, Col: 16 channels.
template <int KeyRow, int ValRow>
struct TileRows {
    unsigned k, z, v;
    template <int K, int Step>
    __device__ __forceinline__ void keys(unsigned (&b)[4]) const { ldsm_x4<16 * K * KeyRow + 32 * Step>(b, k); }
    template <int N>
    __device__ __forceinline__ void scales(unsigned (&b)[2]) const { lds2<8 * N * KeyRow>(b, z); }
    template <int K, int Col>
    __device__ __forceinline__ void values(unsigned (&b)[4]) const { ldsm_x4_t<16 * K * ValRow + 32 * Col>(b, v); }
};
// One row's own: each fragment's row at its own address, over a tile of Groups groups of 8 keys.
template <int Groups>
struct OwnRows {
    unsigned k[Groups / 2], z[Groups], v[Groups / 2];
    template <int K, int Step>
    __device__ __forceinline__ void keys(unsigned (&b)[4]) const { ldsm_x4<32 * Step>(b, k[K]); }
    template <int N>
    __device__ __forceinline__ void scales(unsigned (&b)[2]) const { lds2<0>(b, z[N]); }
    template <int K, int Col>
    __device__ __forceinline__ void values(unsigned (&b)[4]) const { ldsm_x4_t<32 * Col>(b, v[K]); }
};

// A row's sums over the tiles so far: the largest score (log2), the weights' sum (the lane's keys') and the outputs at
// channels 8 i + 2 t + c, both against that score and in the weights' unit (soften).
constexpr int kOuts = kHeadDim / 8;
struct Running {
    float top[2], sum[2], out[kOuts][4];
};
__device__ __forceinline__ void clear(Running& run) {
    run.top[0] = run.top[1] = -INFINITY, run.sum[0] = run.sum[1] = 0.f;
#pragma unroll
    for (int i = 0; i < kOuts; ++i) run.out[i][0] = run.out[i][1] = run.out[i][2] = run.out[i][3] = 0.f;
}

// The keys of the tile from `first` on that the row does not have weigh nothing.
template <int Groups>
__device__ __forceinline__ void mask(float (&s)[Groups][4], int first, int t, const ChunkKeys& k) {
#pragma unroll
    for (int n = 0; n < Groups; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int key = first + 8 * n + 2 * t + c;
            if (key < k.lo || key > k.hi) s[n][c] = s[n][2 + c] = -INFINITY;
        }
}

// The tile's scores (times unit[e]: log2) into weights against the row's largest score up to this tile, times 2^-shift;
// `old` is what the sums before the tile are worth against it.
template <int Groups>
__device__ __forceinline__ void soften(float (&s)[Groups][4], float (&old)[2], Running& run, const float (&unit)[2], float shift) {
    float top[2];
#pragma unroll
    for (int e = 0; e < 2; ++e)
        top[e] = tree_reduce<2 * Groups>([&](int i) { return s[i >> 1][2 * e + (i & 1)]; }, [](float x, float y) { return fmaxf(x, y); });
#pragma unroll
    for (int x = 1; x < 3; ++x) {
        const float a = __shfl_xor_sync(0xffffffffu, top[0], x), b = __shfl_xor_sync(0xffffffffu, top[1], x);
        top[0] = fmaxf(top[0], a), top[1] = fmaxf(top[1], b);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        top[e] = fmaxf(run.top[e], top[e] * unit[e]);
        old[e] = ex2_ftz(run.top[e] - top[e]);
        run.top[e] = top[e];
    }
#pragma unroll
    for (int n = 0; n < Groups; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) s[n][c] = ex2_ftz(__fmaf_rn(s[n][c], unit[c >> 1], -(top[c >> 1] + shift)));
#pragma unroll
    for (int e = 0; e < 2; ++e)
        run.sum[e] = __fmaf_rn(run.sum[e], old[e],
                               tree_reduce<2 * Groups>([&](int i) { return s[i >> 1][2 * e + (i & 1)]; }, [](float x, float y) { return x + y; }));
}

// The weights times the tile's fp16 values into the row's outputs. Two groups of 8 channels at a time, 16 keys a step, their
// fp16 sums folded into the fp32 ones while the next two are under way; a step's values are loaded two steps ahead.
template <int Groups, class At>
__device__ __forceinline__ void mix(const float (&s)[Groups][4], const float (&old)[2], Running& run, const At& at) {
    constexpr int kSixteens = Groups / 2, kSteps = kOuts / 2 * kSixteens;
    unsigned w[kSixteens][4], v[3][4], d[2][2][2];
#pragma unroll
    for (int k = 0; k < kSixteens; ++k)
#pragma unroll
        for (int x = 0; x < 4; ++x) w[k][x] = pack_h2(s[2 * k + (x >> 1)][2 * (x & 1)], s[2 * k + (x >> 1)][2 * (x & 1) + 1]);
    const auto load = [&]<int i>() {
        if constexpr (i < kSteps) at.template values<i % kSixteens, i / kSixteens>(v[i % 3]);
    };
    const auto fold = [&]<int col>() {
#pragma unroll
        for (int x = 0; x < 2; ++x)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 f = unpack_h2(d[col & 1][x][e]);
                float(&o)[4] = run.out[2 * col + x];
                o[2 * e] = __fmaf_rn(o[2 * e], old[e], f.x);
                o[2 * e + 1] = __fmaf_rn(o[2 * e + 1], old[e], f.y);
            }
    };
    load.template operator()<0>();
    load.template operator()<1>();
    for_seq<kSteps>([&]<int i>() {
        constexpr int col = i / kSixteens, k = i % kSixteens;
        load.template operator()<i + 2>();
        if constexpr (k == 0) d[col & 1][0][0] = d[col & 1][0][1] = d[col & 1][1][0] = d[col & 1][1][1] = 0u;
        mma16816(d[col & 1][0], w[k], v[i % 3][0], v[i % 3][1]);
        mma16816(d[col & 1][1], w[k], v[i % 3][2], v[i % 3][3]);
        if constexpr (col > 0 && k == (kSixteens > 1 ? 1 : 0)) fold.template operator()<col - 1>();
    });
    fold.template operator()<kOuts / 2 - 1>();
}

// The last cell the paths of the block's rows go through in a tree window: a warp a row, a lane a key of its path, whose
// table is `t` and own position `pos`; `of_warp` is shared memory. A barrier of the block.
template <int Warps>
__device__ __forceinline__ int last_cell(const int32_t* t, int pos, int lane, int warp, int* of_warp) {
    static_assert(kRows <= 32, "a path's keys fit a warp's lanes");
    of_warp[warp] = __reduce_max_sync(0xffffffffu, (int) tree_cell(t, min(t[0] + lane, pos)));
    __syncthreads();
    return tree_reduce<Warps>([&](int w) { return of_warp[w]; }, [](int x, int y) { return max(x, y); });
}

// The chunk's results (attn_split.cuh) for query heads `head` and head + 8 of the scratch's rows of heads: the outputs, the
// largest score in natural log units and the sum. Called by the whole warp.
__device__ __forceinline__ void store_chunk(const Running& run, float* out, size_t ml, size_t head, int ch, int t) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float sum = quad_sum(run.sum[e]);
        const size_t at = (head + 8 * e) * kMaxChunks + ch;
        if (t == 0) *reinterpret_cast<float2*>(out + ml + 2 * at) = make_float2(run.top[e] * kLn2, sum);
#pragma unroll
        for (int i = 0; i < kOuts; ++i)
            *reinterpret_cast<float2*>(out + at * kHeadDim + 8 * i + 2 * t) = make_float2(run.out[i][2 * e], run.out[i][2 * e + 1]);
    }
}

}  // namespace basalt::models::museglimmer
