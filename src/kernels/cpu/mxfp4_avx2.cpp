// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/platform/compiler.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

// Column-major sparse W_down. Keep the AVX-512 order of FP32 FMAs within a group and across its half-scales.
// Each pass uses at most eight YMM group sums. Accumulators between groups live in L1.
namespace {
constexpr int kMaxGroups = kMaxN / 32;

inline __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

// The 8 int8 weights of rows [8v, 8v + 8) of a pass, as floats: from the pass's decoded bytes `wi8` (lane v of 16 bytes
// per 128-bit register) in the order the AVX-512 rows convert them.
inline __m256 cvt8(__m128i wi8, int half) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(wi8, 8) : wi8));
}

template <int NT>
int active_groups(const float* const* ff, int n_groups, uint32_t* masks, uint16_t* active_cg) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            for (int q = 0; q < 4; ++q)
                mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = (uint16_t) cg;
            ++n_active;
        }
    }
    return n_active;
}

template <int NT, int RP>
void rows(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
          const uint32_t* masks, const uint16_t* active_cg, int n_active) {
    static_assert(RP == 16 || RP == 32 || RP == 64);
    constexpr int V = RP / 8;
    static_assert(NT * V <= 8);
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        // Keep `acc[NT][64]` (256..1024 B) in L1D and walk `ai` as the outer loop so each active group's columns
        // (<= 1 KB) and 64 B scale line are read from L2/DRAM once across all row passes `p`, preserving bit-exact
        // per-group FMA accumulation order.
        alignas(32) float acc[NT][64];
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < 8; ++v) _mm256_store_ps(acc[t] + 8 * v, z);

        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            const uint32_t mask0 = masks[ai];
            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
            const uint8_t* sc_base = g_ptr + (size_t) r_base;

            if constexpr (RP == 64) {
                static_assert(NT == 1);
                __m256 g0 = z, g1 = z, g2 = z, g3 = z, g4 = z, g5 = z, g6 = z, g7 = z;
                uint32_t mask = mask0;
                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const __m256 a0 = _mm256_set1_ps(ff[0][cg * 32 + j]);
                    const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                    const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                    const __m128i wq0 = _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b));
                    const __m128i wq1 = _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b));
                    const __m128i wq2 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b));
                    const __m128i wq3 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b));
                    g0 = _mm256_fmadd_ps(cvt8(wq0, 0), a0, g0);
                    g1 = _mm256_fmadd_ps(cvt8(wq0, 1), a0, g1);
                    g2 = _mm256_fmadd_ps(cvt8(wq1, 0), a0, g2);
                    g3 = _mm256_fmadd_ps(cvt8(wq1, 1), a0, g3);
                    g4 = _mm256_fmadd_ps(cvt8(wq2, 0), a0, g4);
                    g5 = _mm256_fmadd_ps(cvt8(wq2, 1), a0, g5);
                    g6 = _mm256_fmadd_ps(cvt8(wq3, 0), a0, g6);
                    g7 = _mm256_fmadd_ps(cvt8(wq3, 1), a0, g7);
                }
                const __m256 gv[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
                for (int v = 0; v < 8; ++v)
                    _mm256_store_ps(acc[0] + 8 * v,
                                    _mm256_fmadd_ps(gv[v], e8m0_half_8(sc_base + 8 * v), _mm256_load_ps(acc[0] + 8 * v)));
            } else if constexpr (RP == 32) {
                static_assert(NT == 2);
                for (int p = 0; p < 64; p += 32) {
                    const int hi_half = p >= 32;
                    const __m256 zero = _mm256_setzero_ps();
                    __m256 g00 = zero, g01 = zero, g02 = zero, g03 = zero;
                    __m256 g10 = zero, g11 = zero, g12 = zero, g13 = zero;
                    uint32_t mask = mask0;
                    while (mask) {
                        const int j = std::countr_zero(mask);
                        mask &= mask - 1;
                        const uint8_t* cp = cols + (size_t) j * col_stride;
                        const int col = cg * 32 + j;
                        const __m256 a0 = _mm256_broadcast_ss(ff[0] + col);
                        const __m256 a1 = _mm256_broadcast_ss(ff[1] + col);
                        const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                        const __m128i nib0 = hi_half ? _mm_srli_epi16(q0, 4) : q0;
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(nib0, m4b));
                        const __m256 wv0 = cvt8(w0, 0);
                        g00 = _mm256_fmadd_ps(wv0, a0, g00);
                        g10 = _mm256_fmadd_ps(wv0, a1, g10);
                        const __m256 wv1 = cvt8(w0, 1);
                        g01 = _mm256_fmadd_ps(wv1, a0, g01);
                        g11 = _mm256_fmadd_ps(wv1, a1, g11);
                        const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                        const __m128i nib1 = hi_half ? _mm_srli_epi16(q1, 4) : q1;
                        const __m128i w1 = _mm_shuffle_epi8(values, _mm_and_si128(nib1, m4b));
                        const __m256 wv2 = cvt8(w1, 0);
                        g02 = _mm256_fmadd_ps(wv2, a0, g02);
                        g12 = _mm256_fmadd_ps(wv2, a1, g12);
                        const __m256 wv3 = cvt8(w1, 1);
                        g03 = _mm256_fmadd_ps(wv3, a0, g03);
                        g13 = _mm256_fmadd_ps(wv3, a1, g13);
                    }
                    const uint8_t* sc = sc_base + (size_t) p;
                    const __m256 s0 = e8m0_half_8(sc + 0);
                    const __m256 s1 = e8m0_half_8(sc + 8);
                    const __m256 s2 = e8m0_half_8(sc + 16);
                    const __m256 s3 = e8m0_half_8(sc + 24);
                    _mm256_store_ps(acc[0] + p + 0, _mm256_fmadd_ps(g00, s0, _mm256_load_ps(acc[0] + p + 0)));
                    _mm256_store_ps(acc[1] + p + 0, _mm256_fmadd_ps(g10, s0, _mm256_load_ps(acc[1] + p + 0)));
                    _mm256_store_ps(acc[0] + p + 8, _mm256_fmadd_ps(g01, s1, _mm256_load_ps(acc[0] + p + 8)));
                    _mm256_store_ps(acc[1] + p + 8, _mm256_fmadd_ps(g11, s1, _mm256_load_ps(acc[1] + p + 8)));
                    _mm256_store_ps(acc[0] + p + 16, _mm256_fmadd_ps(g02, s2, _mm256_load_ps(acc[0] + p + 16)));
                    _mm256_store_ps(acc[1] + p + 16, _mm256_fmadd_ps(g12, s2, _mm256_load_ps(acc[1] + p + 16)));
                    _mm256_store_ps(acc[0] + p + 24, _mm256_fmadd_ps(g03, s3, _mm256_load_ps(acc[0] + p + 24)));
                    _mm256_store_ps(acc[1] + p + 24, _mm256_fmadd_ps(g13, s3, _mm256_load_ps(acc[1] + p + 24)));
                }
            } else {
                static_assert(RP == 16 && (NT == 3 || NT == 4));
                for (int p = 0; p < 64; p += 16) {
                    const int b0 = p & 31, hi_half = p >= 32;
                    const __m256 zero = _mm256_setzero_ps();
                    __m256 g00 = zero, g01 = zero;
                    __m256 g10 = zero, g11 = zero;
                    __m256 g20 = zero, g21 = zero;
                    __m256 g30 = zero, g31 = zero;
                    uint32_t mask = mask0;
                    while (mask) {
                        const int j = std::countr_zero(mask);
                        mask &= mask - 1;
                        const uint8_t* cp = cols + (size_t) j * col_stride;
                        const int col = cg * 32 + j;
                        const __m128i q = _mm_loadu_si128((const __m128i*) (cp + b0));
                        const __m128i nib = hi_half ? _mm_srli_epi16(q, 4) : q;
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                        const __m256 wv0 = cvt8(w0, 0);
                        const __m256 wv1 = cvt8(w0, 1);
                        const __m256 a0 = _mm256_broadcast_ss(ff[0] + col);
                        g00 = _mm256_fmadd_ps(wv0, a0, g00);
                        g01 = _mm256_fmadd_ps(wv1, a0, g01);
                        const __m256 a1 = _mm256_broadcast_ss(ff[1] + col);
                        g10 = _mm256_fmadd_ps(wv0, a1, g10);
                        g11 = _mm256_fmadd_ps(wv1, a1, g11);
                        const __m256 a2 = _mm256_broadcast_ss(ff[2] + col);
                        g20 = _mm256_fmadd_ps(wv0, a2, g20);
                        g21 = _mm256_fmadd_ps(wv1, a2, g21);
                        if constexpr (NT == 4) {
                            const __m256 a3 = _mm256_broadcast_ss(ff[3] + col);
                            g30 = _mm256_fmadd_ps(wv0, a3, g30);
                            g31 = _mm256_fmadd_ps(wv1, a3, g31);
                        }
                    }
                    const uint8_t* sc = sc_base + (size_t) p;
                    const __m256 s0 = e8m0_half_8(sc + 0);
                    const __m256 s1 = e8m0_half_8(sc + 8);
                    _mm256_store_ps(acc[0] + p + 0, _mm256_fmadd_ps(g00, s0, _mm256_load_ps(acc[0] + p + 0)));
                    _mm256_store_ps(acc[0] + p + 8, _mm256_fmadd_ps(g01, s1, _mm256_load_ps(acc[0] + p + 8)));
                    _mm256_store_ps(acc[1] + p + 0, _mm256_fmadd_ps(g10, s0, _mm256_load_ps(acc[1] + p + 0)));
                    _mm256_store_ps(acc[1] + p + 8, _mm256_fmadd_ps(g11, s1, _mm256_load_ps(acc[1] + p + 8)));
                    _mm256_store_ps(acc[2] + p + 0, _mm256_fmadd_ps(g20, s0, _mm256_load_ps(acc[2] + p + 0)));
                    _mm256_store_ps(acc[2] + p + 8, _mm256_fmadd_ps(g21, s1, _mm256_load_ps(acc[2] + p + 8)));
                    if constexpr (NT == 4) {
                        _mm256_store_ps(acc[3] + p + 0, _mm256_fmadd_ps(g30, s0, _mm256_load_ps(acc[3] + p + 0)));
                        _mm256_store_ps(acc[3] + p + 8, _mm256_fmadd_ps(g31, s1, _mm256_load_ps(acc[3] + p + 8)));
                    }
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int v = 0; v < 8; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
        }
    }
}

template <int NT, int RP>
void rows_dispatch(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1,
                   const Mxfp4SparsePlan* plan, int chunk) {
    if (plan) {
        rows<NT, RP>(w, n_embd, ff, out, r0, r1, plan->masks[chunk], plan->active_cg[chunk], plan->n_active[chunk]);
        return;
    }
    uint32_t masks[kMaxGroups];
    uint16_t active_cg[kMaxGroups];
    const int n_active = active_groups<NT>(ff, n_ff / 32, masks, active_cg);
    rows<NT, RP>(w, n_embd, ff, out, r0, r1, masks, active_cg, n_active);
}
}  // namespace

void mxfp4_256_sparse_down_plan(const float* const* ff, int nt, int n_ff, Mxfp4SparsePlan& plan) {
    plan.nt = 0;
    plan.n_ff = 0;
    if (nt <= 0 || nt > 4 * Mxfp4SparsePlan::kMaxChunks || n_ff <= 0 || n_ff > kMaxN || (n_ff & 31) != 0) return;
    const int n_groups = n_ff / 32;
    int chunk = 0;
    for (int t = 0; t < nt; t += 4, ++chunk) {
        switch (nt - t) {
            case 1: plan.n_active[chunk] = active_groups<1>(ff + t, n_groups, plan.masks[chunk], plan.active_cg[chunk]); break;
            case 2: plan.n_active[chunk] = active_groups<2>(ff + t, n_groups, plan.masks[chunk], plan.active_cg[chunk]); break;
            case 3: plan.n_active[chunk] = active_groups<3>(ff + t, n_groups, plan.masks[chunk], plan.active_cg[chunk]); break;
            default: plan.n_active[chunk] = active_groups<4>(ff + t, n_groups, plan.masks[chunk], plan.active_cg[chunk]); break;
        }
    }
    plan.nt = nt;
    plan.n_ff = n_ff;
}

namespace {
void sparse_down_impl(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                      float* const* out, int r0, int r1, const Mxfp4SparsePlan* plan) {
    if (nt <= 0 || r0 >= r1) return;
    const Mxfp4SparsePlan* use_plan = (plan && plan->nt == nt && plan->n_ff == n_ff) ? plan : nullptr;
    int chunk = 0;
    for (int t = 0; t < nt; t += 4, ++chunk) {
        switch (nt - t) {
            case 1: rows_dispatch<1, 64>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1, use_plan, chunk); break;
            case 2: rows_dispatch<2, 32>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1, use_plan, chunk); break;
            case 3: rows_dispatch<3, 16>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1, use_plan, chunk); break;
            default: rows_dispatch<4, 16>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1, use_plan, chunk); break;
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    sparse_down_impl(w_colmajor, n_embd, n_ff, ff, nt, out, r0, r1, nullptr);
}

void mxfp4_256_sparse_down_rows_planned(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                        float* const* out, int r0, int r1, const Mxfp4SparsePlan& plan) {
    sparse_down_impl(w_colmajor, n_embd, n_ff, ff, nt, out, r0, r1, &plan);
}

namespace {

BASALT_FORCEINLINE void transpose_2x16x16_u8_avx2(__m256i r[16]) {
    __m256i a[16], b[16], c[16];
    for (int i = 0; i < 8; ++i) {
        a[2 * i + 0] = _mm256_unpacklo_epi8(r[2 * i + 0], r[2 * i + 1]);
        a[2 * i + 1] = _mm256_unpackhi_epi8(r[2 * i + 0], r[2 * i + 1]);
    }
    for (int g = 0; g < 4; ++g) {
        b[4 * g + 0] = _mm256_unpacklo_epi16(a[4 * g + 0], a[4 * g + 2]);
        b[4 * g + 1] = _mm256_unpackhi_epi16(a[4 * g + 0], a[4 * g + 2]);
        b[4 * g + 2] = _mm256_unpacklo_epi16(a[4 * g + 1], a[4 * g + 3]);
        b[4 * g + 3] = _mm256_unpackhi_epi16(a[4 * g + 1], a[4 * g + 3]);
    }
    for (int g = 0; g < 2; ++g) {
        for (int j = 0; j < 4; ++j) {
            c[8 * g + 2 * j + 0] = _mm256_unpacklo_epi32(b[8 * g + j], b[8 * g + 4 + j]);
            c[8 * g + 2 * j + 1] = _mm256_unpackhi_epi32(b[8 * g + j], b[8 * g + 4 + j]);
        }
    }
    for (int j = 0; j < 8; ++j) {
        r[2 * j + 0] = _mm256_unpacklo_epi64(c[j], c[8 + j]);
        r[2 * j + 1] = _mm256_unpackhi_epi64(c[j], c[8 + j]);
    }
}

BASALT_FORCEINLINE __m256i load_two_128(const uint8_t* lo, const uint8_t* hi) {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

BASALT_FORCEINLINE void permute_chunk_group_avx2(const uint8_t* src, uint8_t* g_dst, int n_embd, size_t row_bytes,
                                                 size_t col_stride, int ch, int cg) {
    const int r_lo_base = ch * 64;
    const int r_hi_base = r_lo_base + 32;
    const size_t ch_off = (size_t) ch * 32u;
    const size_t cg_off = (size_t) cg * 17u;
    uint8_t* cols = g_dst + (size_t) n_embd;
    const uint8_t* p_lo = src + (size_t) r_lo_base * row_bytes + cg_off;
    const uint8_t* p_hi = src + (size_t) r_hi_base * row_bytes + cg_off;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i mf0 = _mm256_set1_epi8(static_cast<char>(0xF0));
    __m256i lo[16], hi[16];
    for (int i = 0; i < 16; ++i) {
        const size_t r0 = (size_t) i * row_bytes;
        const size_t r1 = (size_t) (i + 16) * row_bytes;
        g_dst[r_lo_base + i] = p_lo[r0];
        g_dst[r_lo_base + i + 16] = p_lo[r1];
        g_dst[r_hi_base + i] = p_hi[r0];
        g_dst[r_hi_base + i + 16] = p_hi[r1];
        const __m256i vlo = load_two_128(p_lo + r0 + 1u, p_lo + r1 + 1u);
        const __m256i vhi = load_two_128(p_hi + r0 + 1u, p_hi + r1 + 1u);
        lo[i] = _mm256_or_si256(_mm256_and_si256(vlo, m0f), _mm256_slli_epi16(_mm256_and_si256(vhi, m0f), 4));
        hi[i] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vlo, 4), m0f), _mm256_and_si256(vhi, mf0));
    }
    // Each 256-bit in-lane transpose packs k=0..15 in lane 0 and k=16..31 in lane 1: 32 contiguous bytes per column.
    transpose_2x16x16_u8_avx2(lo);
    for (int m = 0; m < 16; ++m)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cols + (size_t) m * col_stride + ch_off), lo[m]);
    transpose_2x16x16_u8_avx2(hi);
    for (int m = 0; m < 16; ++m)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cols + (size_t) (m + 16) * col_stride + ch_off), hi[m]);
}

BASALT_FORCEINLINE uint8_t* align64(uint8_t* p) {
    return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 63u) & ~uintptr_t(63));
}

}  // namespace

void mxfp4_256_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff, bool stream) {
    if (!down_blob || !mxfp4_sparse_down_fits(n_embd, n_ff)) return;
    const int n_groups = n_ff / 32;
    const int n_chunks = n_embd / 64;
    const size_t total = (size_t) n_embd * (size_t) n_groups * 17u;
    thread_local std::vector<uint8_t> tmp;
    if (tmp.size() < total + 64u) tmp.resize(total + 64u);
    uint8_t* src = align64(tmp.data());
    std::memcpy(src, down_blob, total);

    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t row_bytes = (size_t) n_groups * 17u;

    if (!stream) {
        // Cached L2-tiled writeback for on-demand misses (keeps the permuted expert hot in L2/L3 for immediate use).
        constexpr int kGroupTile = 4;
        for (int cg0 = 0; cg0 < n_groups; cg0 += kGroupTile) {
            const int cg1 = std::min(n_groups, cg0 + kGroupTile);
            for (int ch = 0; ch < n_chunks; ++ch)
                for (int cg = cg0; cg < cg1; ++cg)
                    permute_chunk_group_avx2(src, down_blob + (size_t) cg * group_bytes, n_embd, row_bytes, col_stride,
                                             ch, cg);
        }
        return;
    }

    // Bulk cold-DRAM path: assemble one group in an L1-resident scratch buffer and stream it straight to down_blob
    // with non-temporal stores, eliminating read-for-ownership DRAM traffic and L3 pollution.
    thread_local std::vector<uint8_t> gbuf;
    if (gbuf.size() < group_bytes + 64u) gbuf.resize(group_bytes + 64u);
    uint8_t* gb = align64(gbuf.data());
    for (int cg = 0; cg < n_groups; ++cg) {
        for (int ch = 0; ch < n_chunks; ++ch)
            permute_chunk_group_avx2(src, gb, n_embd, row_bytes, col_stride, ch, cg);
        uint8_t* out = down_blob + (size_t) cg * group_bytes;
        size_t i = 0;
        const size_t lead = (32u - (reinterpret_cast<uintptr_t>(out) & 31u)) & 31u;
        if (lead && lead <= group_bytes) {
            std::memcpy(out, gb, lead);
            i = lead;
        }
        for (; i + 32u <= group_bytes; i += 32u)
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out + i),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gb + i)));
        if (i < group_bytes) std::memcpy(out + i, gb + i, group_bytes - i);
    }
    _mm_sfence();
}

}  // namespace basalt::kernels::cpu
