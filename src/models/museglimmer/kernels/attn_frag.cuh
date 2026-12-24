// src/models/museglimmer/kernels/attn_frag.cuh - what the decode attention's chunk kernels (attn_mma.cu, attn_fp4.cu) share on
// the tensor cores: cp.async and ldmatrix over shared-memory addresses, the m16n8k16 fp16 products, packed fp16 pairs, and the
// online softmax's reductions. Device inlines, no kernel.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
__device__ __forceinline__ float tree_reduce(V v, Op op) {
    float x[N];
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] = v(i);
#pragma unroll
    for (int n = N / 2; n > 0; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; ++i) x[i] = op(x[2 * i], x[2 * i + 1]);
    return x[0];
}

}  // namespace basalt::models::museglimmer
