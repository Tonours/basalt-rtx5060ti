// src/models/museglimmer/kernels/attn_mma_rg16.cu - wide 16-row decode attention kernel (8 warps x 2 rows/warp).
#include "attn_mma_internal.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>

namespace basalt::models::museglimmer::attn_mma_detail {
namespace {

namespace bk = basalt::kernels;

template <int Off>
__device__ __forceinline__ void lds4(unsigned (&r)[4], unsigned p) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4 + %5];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(Off));
}
template <int Off>
__device__ __forceinline__ void sts4(unsigned p, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("st.shared.v4.b32 [%0 + %1], {%2,%3,%4,%5};"
                 ::"r"(p), "n"(Off), "r"(r0), "r"(r1), "r"(r2), "r"(r3));
}

template <int KF, int kKeys = kDecKeys>
struct Rg16Layout {
    using C = Cfg<kDecRows8, kKeys>;
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr size_t kBase = 2 * (size_t) C::kTile + (kDirect ? 0 : 2 * (size_t) C::kRaw);
    static constexpr size_t kQloBytes = (size_t) kDecRows16 * (HD / 16) * 32 * 16;   // 65536 B (64 KiB)
    static constexpr size_t kSharedSmem = kBase + kQloBytes;                         // 82944 B (F16), 91392 B (F8/I8)
    static constexpr size_t kTreeSmem = kDirect ? (size_t) kDecRows8 * C::kTile : (size_t) kDecRows8 * C::kRawF;
    static constexpr size_t kMaxSmem = kSharedSmem > kTreeSmem ? kSharedSmem : kTreeSmem;
    static_assert(kBase % 16 == 0 && kMaxSmem <= 99 * 1024, "RG=16 decode block fits within dynamic shared memory");
};

// Wide RG=16 kernel: 8 warps (256 threads) handle up to 16 rows (2 rows per warp), halving KV DRAM reads on long
// global F16/F8/I8 contexts while staying within 255 regs/thread (ql staged in SMEM during shared tiles, streaming PV
// accumulators d0/d1). Tree tail repurposes SMEM for 8 private warp tiles and computes ql on-the-fly for <= 2 tiles.
template <int KF, int kKeys = kDecKeys>
__global__ void __launch_bounds__(256, 1) attn_mma_kernel_rg16(MmaArgs a, int rows) {
    static_assert(kKeys == 16, "RG=16 streaming PV assumes 16-key tiles");
    using L = Rg16Layout<KF, kKeys>;
    using C = typename L::C;
    constexpr int KS = HD / 16, NT = HD / 8;
    constexpr bool kDirect = L::kDirect;
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int W = sh.window;
    const int gi = (int) blockIdx.x, ch = (int) blockIdx.y, h = (int) blockIdx.z;
    const int r0 = a.g.r0[gi], rn = a.g.rn[gi];
    const SegKv cache = a.kv.c[a.g.seg[gi]];

    int kmin = INT_MAX, kmax = -1, w0_min = INT_MAX;
    int wlo[2] = {0, 0}, whi[2] = {-1, -1};
#pragma unroll 1
    for (int j = 0; j < rn; ++j) {
        const Split sp = split_of(a.pos[r0 + j], W, kCut);
        const int start = ch * sp.len;
        if (start >= sp.n) continue;
        const int lo = sp.lo + start, hi = sp.lo + min(start + sp.len, sp.n) - 1;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (a.tree) w0_min = min(w0_min, a.tree[(size_t) (r0 + j) * kTreeSlots]);
        if (j == rg) wlo[0] = lo, whi[0] = hi;
        if (j == rg + kDecRows8) wlo[1] = lo, whi[1] = hi;
    }
    if (kmax < 0) return;

    const int r[2] = {rg < rn ? r0 + rg : r0, rg + kDecRows8 < rn ? r0 + rg + kDecRows8 : r0};
    const bool wact[2] = {rg < rn && whi[0] >= 0, rg + kDecRows8 < rn && whi[1] >= 0};
    const int wt0[2] = {wlo[0] / kKeys, wlo[1] / kKeys};
    const int wt1[2] = {whi[0] / kKeys, whi[1] / kKeys};

    int rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = g + 8 * e;
        rok[e] = rr < G;
        rhead[e] = h * G + (rok[e] ? rr : 0);
    }
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;

    const auto wrap_cell = [&](int64_t cell) -> int64_t {
        return cell < cache.cap ? cell : (int64_t) ((unsigned) cell % (unsigned) cache.cap);
    };
    const auto cell_of = [&](int key) -> int64_t { return wrap_cell((int64_t) key); };
    const auto stage_tiles = [&](int tile, int buf) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm + buf * C::kTile);
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const __half* src = static_cast<const __half*>(isv ? cache.v : cache.k) +
                                kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, h, HD, 2) + 8 * c;
            cp16(smem_u32(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c), src, ok);
        }
    };
    const auto stage_raw = [&](int tile, int buf) {
        constexpr int per_row = HD / 16, n = kKeys * per_row;
        uint8_t* raw = sm + 2 * C::kTile + buf * C::kRaw;
        const int64_t span = (int64_t) sh.n_kv * HD;
        const int64_t k_stride = cache.cs ? cache.cs : span, v_stride = cache.vcs ? cache.vcs : span;
        for (int i = tid; i < n; i += C::kThreads) {
            const int j = i / per_row, c = i - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const int64_t cell = ok ? cell_of(key) : 0;
            const uint8_t* k = static_cast<const uint8_t*>(cache.k) + cell * k_stride + (int64_t) h * HD;
            const uint8_t* v = static_cast<const uint8_t*>(cache.v) + cell * v_stride + (int64_t) h * HD;
            cp16(smem_u32(raw + j * HD + 16 * c), k + 16 * c, ok);
            cp16(smem_u32(raw + (kKeys + j) * HD + 16 * c), v + 16 * c, ok);
        }
        if constexpr (KF == (int) KvType::I8) {
            constexpr int ng = HD / kKvGroup;
            static_assert(ng == 2, "a row's scales in one 4-byte copy");
            for (int i = tid; i < 2 * kKeys; i += C::kThreads) {
                const int isv = i >= kKeys, j = isv ? i - kKeys : i, key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     (ok ? cell_of(key) : 0) * (isv ? v_stride : k_stride) + span + h * ng * 2;
                cp4(raw + C::kRawCodes + i * ng * 2, src, ok);
            }
        }
    };
    const auto convert = [&](int from, int to) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        const uint8_t* raw = sm + 2 * C::kTile + from * C::kRaw;
        __half* kt = reinterpret_cast<__half*>(sm + to * C::kTile);
        for (int i = tid; i < n; i += C::kThreads) {
            const int rr = i / per_row, c = i - rr * per_row;
            const uint2 w2 = *reinterpret_cast<const uint2*>(raw + rr * HD + 8 * c);
            uint4 out;
            if constexpr (KF == (int) KvType::F8) {
                const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                 *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
            } else {
                const __half sc = reinterpret_cast<const __half*>(raw + C::kRawCodes)[rr * (HD / kKvGroup) + (8 * c) / kKvGroup];
                const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                unsigned q[4];
                q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                    q[k] = *reinterpret_cast<const unsigned*>(&v);
                }
                out = make_uint4(q[0], q[1], q[2], q[3]);
            }
            *reinterpret_cast<uint4*>(kt + rr * C::kLd + 8 * c) = out;
        }
    };
    const auto conv2_raw = [&](const uint8_t* raw, int row0, int d0, int row1, int d1) -> unsigned {
        const unsigned u0 = raw[row0 * C::kRowF + d0], u1 = raw[row1 * C::kRowF + d1];
        if constexpr (KF == (int) KvType::F8) {
            const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u0 | (u1 << 8)), __NV_E4M3));
            return *reinterpret_cast<const unsigned*>(&h2);
        } else {
            const __half* sc = reinterpret_cast<const __half*>(raw + C::kRawCodesF);
            const float s0 = __half2float(sc[row0 * (HD / kKvGroup) + d0 / kKvGroup]);
            const float s1 = __half2float(sc[row1 * (HD / kKvGroup) + d1 / kKvGroup]);
            return pack_h2((float) (int8_t) u0 * s0, (float) (int8_t) u1 * s1);
        }
    };

    const int t_shared_end = a.tree ? min(t1, w0_min > 0 ? (w0_min / kKeys) - 1 : -1) : t1;
    const bool has_shared = t0 <= t_shared_end;
    if (has_shared) {
        if constexpr (kDirect) {
            stage_tiles(t0, 0);
        } else {
            stage_raw(t0, 0);
            cp_commit();
            if (t0 < t_shared_end) stage_raw(t0 + 1, 1);
        }
        cp_commit();
    }

    unsigned qf[2][KS][4];
    const unsigned base = smem_base(sm);
    const unsigned qlo_row[2] = {base + (unsigned) L::kBase + (rg * (KS * 32) + lane) * 16,
                                 base + (unsigned) L::kBase + ((rg + kDecRows8) * (KS * 32) + lane) * 16};
    for_seq<2>([&]<int p>() {
        for_seq<KS>([&]<int ks>() {
            unsigned ql_step[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int e = x & 1, d = ks * 16 + 2 * t + (x >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) r[p] * sh.n_head + rhead[e]) * HD + d);
                const __half2 hi = __floats2half2_rn(v.x, v.y);
                qf[p][ks][x] = rok[e] ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
                const float2 hv = __half22float2(hi);
                ql_step[x] = rok[e] ? pack_h2(v.x - hv.x, v.y - hv.y) : 0u;
            }
            if (has_shared) sts4<ks * 512>(qlo_row[p], ql_step[0], ql_step[1], ql_step[2], ql_step[3]);
        });
    });

    float o[2][NT][4];
    float m[2][2], l[2][2];
    for_seq<2>([&]<int p>() {
        m[p][0] = m[p][1] = -INFINITY;
        l[p][0] = l[p][1] = 0.f;
#pragma unroll
        for (int i = 0; i < NT; ++i) o[p][i][0] = o[p][i][1] = o[p][i][2] = o[p][i][3] = 0.f;
    });

    const auto qk = [&]<int p, bool kRawFrag, bool kQloSmem>(const __half* Kt, float (&s)[2][4], unsigned (&sl)[2][2]) {
        for_seq<KS>([&]<int ks>() {
            unsigned b[4], ql_step[4];
            if constexpr (kRawFrag) {
                const uint8_t* Rt = reinterpret_cast<const uint8_t*>(Kt);
                const int k0 = g, d = ks * 16 + 2 * t;
                b[0] = conv2_raw(Rt, k0, d, k0, d + 1);
                b[1] = conv2_raw(Rt, k0, d + 8, k0, d + 9);
                b[2] = conv2_raw(Rt, k0 + 8, d, k0 + 8, d + 1);
                b[3] = conv2_raw(Rt, k0 + 8, d + 8, k0 + 8, d + 9);
            } else {
                ldsm_x4(b, smem_u32(Kt + ((lane & 7) + ((lane >> 4) << 3)) * C::kLd + ks * 16 + ((lane >> 3) & 1) * 8));
            }
            if constexpr (kQloSmem) {
                lds4<ks * 512>(ql_step, qlo_row[p]);
            } else {
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const int e = x & 1, d = ks * 16 + 2 * t + (x >> 1) * 8;
                    const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) r[p] * sh.n_head + rhead[e]) * HD + d);
                    const float2 hv = __half22float2(__floats2half2_rn(v.x, v.y));
                    ql_step[x] = rok[e] ? pack_h2(v.x - hv.x, v.y - hv.y) : 0u;
                }
            }
            mma16816(s[0], qf[p][ks], b[0], b[1]);
            mma16816(s[1], qf[p][ks], b[2], b[3]);
            mma16816(sl[0], ql_step, b[0], b[1]);
            mma16816(sl[1], ql_step, b[2], b[3]);
        });
    };

    const auto soft_pv = [&]<int p, bool kRawFrag>(int tile, const float (&s)[2][4], const unsigned (&sl)[2][2], const __half* Vt) {
        float pv[2][2][2], corr[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float2 x = unpack_h2(sl[nt][e]);
                const float rest[2] = {x.x, x.y};
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= wlo[p] && key <= whi[p];
                    v[nt][c] = ok ? (s[nt][2 * e + c] + rest[c]) * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = quad_max(mx);
            const float mn = fmaxf(m[p][e], mx);
            corr[e] = mn == -INFINITY ? 1.f : exp2f(m[p][e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    pv[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                    sum += pv[e][nt][c];
                }
            l[p][e] = __fmaf_rn(l[p][e], corr[e], sum);
            m[p][e] = mn;
        }
        constexpr bool kScalePv = (KF == (int) KvType::F16 || KF == (int) KvType::I8);
        constexpr float kPvScale = kScalePv ? (1.0f / (float) kKeys) : 1.0f;
        constexpr float kPvUnscale = kScalePv ? (float) kKeys : 1.0f;
        const unsigned pa[4] = {
            pack_h2(pv[0][0][0] * kPvScale, pv[0][0][1] * kPvScale),
            pack_h2(pv[1][0][0] * kPvScale, pv[1][0][1] * kPvScale),
            pack_h2(pv[0][1][0] * kPvScale, pv[0][1][1] * kPvScale),
            pack_h2(pv[1][1][0] * kPvScale, pv[1][1][1] * kPvScale)};
#pragma unroll
        for (int dt = 0; dt < HD / 8; dt += 2) {
            unsigned b[4], d0[2] = {}, d1[2] = {};
            if constexpr (kRawFrag) {
                const uint8_t* Rt = reinterpret_cast<const uint8_t*>(Vt);
                const int v0 = kKeys + 2 * t, d0c = dt * 8 + g;
                b[0] = conv2_raw(Rt, v0, d0c, v0 + 1, d0c);
                b[1] = conv2_raw(Rt, v0 + 8, d0c, v0 + 9, d0c);
                b[2] = conv2_raw(Rt, v0, d0c + 8, v0 + 1, d0c + 8);
                b[3] = conv2_raw(Rt, v0 + 8, d0c + 8, v0 + 9, d0c + 8);
            } else {
                ldsm_x4_t(b, smem_u32(Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * C::kLd + dt * 8 + (lane >> 4) * 8));
            }
            mma16816(d0, pa, b[0], b[1]);
            mma16816(d1, pa, b[2], b[3]);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 x0 = unpack_h2(d0[e]), x1 = unpack_h2(d1[e]);
                o[p][dt][2 * e] = __fmaf_rn(o[p][dt][2 * e], corr[e], x0.x * kPvUnscale);
                o[p][dt][2 * e + 1] = __fmaf_rn(o[p][dt][2 * e + 1], corr[e], x0.y * kPvUnscale);
                o[p][dt + 1][2 * e] = __fmaf_rn(o[p][dt + 1][2 * e], corr[e], x1.x * kPvUnscale);
                o[p][dt + 1][2 * e + 1] = __fmaf_rn(o[p][dt + 1][2 * e + 1], corr[e], x1.y * kPvUnscale);
            }
        }
    };

    if (has_shared) {
        if constexpr (!kDirect) {
            cp_wait<1>();
            __syncthreads();
            convert(0, 0);
        }
        for (int tile = t0; tile <= t_shared_end; ++tile) {
            const int buf = (int) ((tile - t0) & 1);
            cp_wait<0>();
            __syncthreads();
            if constexpr (kDirect) {
                if (tile < t_shared_end) stage_tiles(tile + 1, buf ^ 1);
            } else if (tile < t_shared_end) {
                if (tile + 1 < t_shared_end) stage_raw(tile + 2, buf);
                convert(buf ^ 1, buf ^ 1);
            }
            cp_commit();
            const __half* Kt = reinterpret_cast<const __half*>(sm + buf * C::kTile);
            for_seq<2>([&]<int p>() {
                if (!wact[p] || tile < wt0[p] || tile > wt1[p]) return;
                float s[2][4] = {};
                unsigned sl[2][2] = {};
                qk.template operator()<p, false, true>(Kt, s, sl);
                soft_pv.template operator()<p, false>(tile, s, sl, Kt + kKeys * C::kLd);
            });
        }
    }

    const int t_tree0 = max(t0, t_shared_end + 1);
    if (t_tree0 <= t1) {
        if (has_shared) {
            cp_wait<0>();
            __syncthreads();
        }
        for_seq<2>([&]<int p>() {
            if (!wact[p] || max(wt0[p], t_tree0) > wt1[p]) return;
            const int32_t* tt_w = a.tree + (size_t) r[p] * kTreeSlots;
            for (int tile = max(wt0[p], t_tree0); tile <= wt1[p]; ++tile) {
                float s[2][4] = {};
                unsigned sl[2][2] = {};
                if constexpr (kDirect) {
                    constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
                    __half* kt = reinterpret_cast<__half*>(sm + (size_t) rg * C::kTile);
                    for (int i = lane; i < n; i += 32) {
                        const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
                        const int key = tile * kKeys + j;
                        const bool ok = key >= wlo[p] && key <= whi[p];
                        const int64_t cell = ok ? wrap_cell(tree_cell(tt_w, key)) : 0;
                        const __half* src = static_cast<const __half*>(isv ? cache.v : cache.k) +
                                            kv_elem(isv ? cache.vcs : cache.cs, cell, sh.n_kv, h, HD, 2) + 8 * c;
                        cp16(smem_u32(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c), src, ok);
                    }
                    cp_commit();
                    cp_wait<0>();
                    __syncwarp();
                    qk.template operator()<p, false, false>(kt, s, sl);
                    soft_pv.template operator()<p, false>(tile, s, sl, kt + kKeys * C::kLd);
                } else {
                    uint8_t* raw = sm + (size_t) rg * C::kRawF;
                    constexpr int per_row = HD / 16, n = kKeys * per_row;
                    const int64_t span = (int64_t) sh.n_kv * HD;
                    const int64_t k_stride = cache.cs ? cache.cs : span, v_stride = cache.vcs ? cache.vcs : span;
                    for (int i = lane; i < n; i += 32) {
                        const int j = i / per_row, c = i - j * per_row;
                        const int key = tile * kKeys + j;
                        const bool ok = key >= wlo[p] && key <= whi[p];
                        const int64_t cell = ok ? wrap_cell(tree_cell(tt_w, key)) : 0;
                        const uint8_t* k = static_cast<const uint8_t*>(cache.k) + cell * k_stride + (int64_t) h * HD;
                        const uint8_t* v = static_cast<const uint8_t*>(cache.v) + cell * v_stride + (int64_t) h * HD;
                        cp16(smem_u32(raw + j * C::kRowF + 16 * c), k + 16 * c, ok);
                        cp16(smem_u32(raw + (kKeys + j) * C::kRowF + 16 * c), v + 16 * c, ok);
                    }
                    if constexpr (KF == (int) KvType::I8) {
                        constexpr int ng = HD / kKvGroup;
                        for (int i = lane; i < 2 * kKeys; i += 32) {
                            const int isv = i >= kKeys, j = isv ? i - kKeys : i, key = tile * kKeys + j;
                            const bool ok = key >= wlo[p] && key <= whi[p];
                            const int64_t cell = ok ? wrap_cell(tree_cell(tt_w, key)) : 0;
                            const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                                 cell * (isv ? v_stride : k_stride) + span + h * ng * 2;
                            cp4(raw + C::kRawCodesF + i * ng * 2, src, ok);
                        }
                    }
                    cp_commit();
                    cp_wait<0>();
                    __syncwarp();
                    const __half* Rt = reinterpret_cast<const __half*>(raw);
                    qk.template operator()<p, true, false>(Rt, s, sl);
                    soft_pv.template operator()<p, true>(tile, s, sl, Rt);
                }
                __syncwarp();
            }
        });
    }

    for_seq<2>([&]<int p>() {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float Lsum = quad_sum(l[p][e]);
            if (!rok[e] || !wact[p]) continue;
            const size_t at = ((size_t) r[p] * sh.n_head + rhead[e]) * kMaxChunks + ch;
            float* out = a.out + at * HD + 2 * t;
            if (t == 0)
                *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * at) = make_float2(m[p][e] * kLn2, Lsum);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[p][dt][2 * e], o[p][dt][2 * e + 1]);
        }
    });
}

template <int KF>
void launch_rg16_kf(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    using L = Rg16Layout<KF, kDecKeys>;
    const auto kernel = attn_mma_kernel_rg16<KF>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) L::kMaxSmem);
    bk::launch_pdl(kernel, grid, dim3(256), L::kMaxSmem, st, a, rows);
}

}  // namespace

void launch_rg16(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    if (a.kv_type == KvType::F8) launch_rg16_kf<(int) KvType::F8>(a, rows, grid, st);
    else if (a.kv_type == KvType::I8) launch_rg16_kf<(int) KvType::I8>(a, rows, grid, st);
    else launch_rg16_kf<(int) KvType::F16>(a, rows, grid, st);
}

}  // namespace basalt::models::museglimmer::attn_mma_detail
