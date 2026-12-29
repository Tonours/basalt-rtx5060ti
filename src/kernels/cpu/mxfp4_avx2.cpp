// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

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

inline int active_groups_1tok(const float* fp_base, int n_groups, uint32_t* masks, uint16_t* active_cg) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        const float* fp = fp_base + cg * 32;
        uint32_t mask = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp), z, _CMP_NEQ_UQ));
        mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8), z, _CMP_NEQ_UQ)) << 8;
        mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 16), z, _CMP_NEQ_UQ)) << 16;
        mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 24), z, _CMP_NEQ_UQ)) << 24;
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = (uint16_t) cg;
            ++n_active;
        }
    }
    return n_active;
}

inline void slab64_1tok(const uint8_t* w, int n_embd, size_t group_bytes, size_t col_stride, int r_base,
                        const float* ff_t, float* out_t, const uint32_t* masks, const uint16_t* active_cg,
                        int n_active) {
    const __m256 z = _mm256_setzero_ps();
    float* dst = out_t + r_base;
    if (n_active == 0) {
        for (int v = 0; v < 8; ++v) _mm256_storeu_ps(dst + 8 * v, z);
        return;
    }
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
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
    alignas(32) float acc[64];
    for (int v = 0; v < 8; ++v) _mm256_store_ps(acc + 8 * v, z);
    constexpr int kPfAhead = 2;
    const int prime = n_active < kPfAhead ? n_active : kPfAhead;
    for (int pi = 0; pi < prime; ++pi) pf_group(pi);
    for (int ai = 0; ai < n_active; ++ai) {
        if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
        const int cg = active_cg[ai];
        uint32_t mask = masks[ai];
        const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
        const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
        __m256 g[8] = {z, z, z, z, z, z, z, z};
        while (mask) {
            const int j = std::countr_zero(mask);
            mask &= mask - 1;
            const uint8_t* cp = cols + (size_t) j * col_stride;
            const __m256 a = _mm256_set1_ps(ff_t[cg * 32 + j]);
            const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
            const __m128i wq[4] = {
                _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b)),
                _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b)),
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b)),
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b))};
            for (int v = 0; v < 8; ++v) g[v] = _mm256_fmadd_ps(cvt8(wq[v >> 1], v & 1), a, g[v]);
        }
        const uint8_t* sc = g_ptr + (size_t) r_base;
        for (int v = 0; v < 8; ++v)
            _mm256_store_ps(acc + 8 * v, _mm256_fmadd_ps(g[v], e8m0_half_8(sc + 8 * v), _mm256_load_ps(acc + 8 * v)));
    }
    for (int v = 0; v < 8; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc + 8 * v));
}
inline void slab64_2tok_union(const uint8_t* w, int n_embd, size_t group_bytes, size_t col_stride, int r_base,
                              const float* const* ff, float* const* out, const uint32_t* masks,
                              const uint16_t* active_cg, int n_active) {
    const __m256 z = _mm256_setzero_ps();
    if (n_active == 0) {
        for (int t = 0; t < 2; ++t)
            for (int v = 0; v < 8; ++v) _mm256_storeu_ps(out[t] + r_base + 8 * v, z);
        return;
    }
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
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
    constexpr int kPfAhead = 2;
    for (int p = 0; p < 64; p += 32) {
        const int hi_half = p >= 32;
        alignas(32) float acc[2][32];
        for (int t = 0; t < 2; ++t)
            for (int v = 0; v < 4; ++v) _mm256_store_ps(acc[t] + 8 * v, z);
        if (p == 0) {
            const int prime = n_active < kPfAhead ? n_active : kPfAhead;
            for (int pi = 0; pi < prime; ++pi) pf_group(pi);
        }
        for (int ai = 0; ai < n_active; ++ai) {
            if (p == 0 && ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];
            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
            __m256 g[2][4];
            for (int t = 0; t < 2; ++t)
                for (int v = 0; v < 4; ++v) g[t][v] = z;
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint8_t* cp = cols + (size_t) j * col_stride;
                const int col = cg * 32 + j;
                const __m256 a0 = _mm256_set1_ps(ff[0][col]);
                const __m256 a1 = _mm256_set1_ps(ff[1][col]);
                const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(hi_half ? _mm_srli_epi16(q0, 4) : q0, m4b));
                const __m128i w1 = _mm_shuffle_epi8(values, _mm_and_si128(hi_half ? _mm_srli_epi16(q1, 4) : q1, m4b));
                for (int v = 0; v < 4; ++v) {
                    const __m256 wv = cvt8(v < 2 ? w0 : w1, v & 1);
                    g[0][v] = _mm256_fmadd_ps(wv, a0, g[0][v]);
                    g[1][v] = _mm256_fmadd_ps(wv, a1, g[1][v]);
                }
            }
            const uint8_t* sc = g_ptr + (size_t) r_base + (size_t) p;
            for (int v = 0; v < 4; ++v) {
                const __m256 s = e8m0_half_8(sc + 8 * v);
                _mm256_store_ps(acc[0] + 8 * v, _mm256_fmadd_ps(g[0][v], s, _mm256_load_ps(acc[0] + 8 * v)));
                _mm256_store_ps(acc[1] + 8 * v, _mm256_fmadd_ps(g[1][v], s, _mm256_load_ps(acc[1] + 8 * v)));
            }
        }
        for (int t = 0; t < 2; ++t) {
            float* dst = out[t] + r_base + p;
            for (int v = 0; v < 4; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
        }
    }
}

template <int NT>
inline void slab64_nt_union(const uint8_t* w, int n_embd, size_t group_bytes, size_t col_stride, int r_base,
                            const float* const* ff, float* const* out, const uint32_t* masks, const uint16_t* active_cg,
                            int n_active) {
    static_assert(NT == 3 || NT == 4);
    const __m256 z = _mm256_setzero_ps();
    if (n_active == 0) {
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < 8; ++v) _mm256_storeu_ps(out[t] + r_base + 8 * v, z);
        return;
    }
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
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
    constexpr int kPfAhead = 2;
    for (int p = 0; p < 64; p += 16) {
        const int b0 = p & 31, hi_half = p >= 32;
        alignas(32) float acc[NT][16];
        for (int t = 0; t < NT; ++t) {
            _mm256_store_ps(acc[t], z);
            _mm256_store_ps(acc[t] + 8, z);
        }
        if (p == 0) {
            const int prime = n_active < kPfAhead ? n_active : kPfAhead;
            for (int pi = 0; pi < prime; ++pi) pf_group(pi);
        }
        for (int ai = 0; ai < n_active; ++ai) {
            if (p == 0 && ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];
            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
            __m256 g[NT][2];
            for (int t = 0; t < NT; ++t) g[t][0] = g[t][1] = z;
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
                for (int t = 0; t < NT; ++t) {
                    const __m256 a = _mm256_set1_ps(ff[t][col]);
                    g[t][0] = _mm256_fmadd_ps(wv0, a, g[t][0]);
                    g[t][1] = _mm256_fmadd_ps(wv1, a, g[t][1]);
                }
            }
            const uint8_t* sc = g_ptr + (size_t) r_base + (size_t) p;
            const __m256 s0 = e8m0_half_8(sc);
            const __m256 s1 = e8m0_half_8(sc + 8);
            for (int t = 0; t < NT; ++t) {
                _mm256_store_ps(acc[t], _mm256_fmadd_ps(g[t][0], s0, _mm256_load_ps(acc[t])));
                _mm256_store_ps(acc[t] + 8, _mm256_fmadd_ps(g[t][1], s1, _mm256_load_ps(acc[t] + 8)));
            }
        }
        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base + p;
            _mm256_storeu_ps(dst, _mm256_load_ps(acc[t]));
            _mm256_storeu_ps(dst + 8, _mm256_load_ps(acc[t] + 8));
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_plan(const float* const* ff, int nt, int n_ff, SparseDownPlan& plan) {
    const int n_groups = n_ff / 32;
    plan.nt = nt < SparseDownPlan::kMaxTokens ? nt : SparseDownPlan::kMaxTokens;
    plan.n_ff = n_ff;
    for (int t = 0; t < plan.nt; ++t)
        plan.n_active[t] = (uint16_t) active_groups_1tok(ff[t], n_groups, plan.masks[t], plan.active_cg[t]);
    for (int c = 0; c < 2; ++c) {
        const int t0 = c * 4;
        const int take = plan.nt > t0 ? (plan.nt - t0 < 4 ? plan.nt - t0 : 4) : 0;
        plan.u_active[c] = 0;
        plan.use_union[c] = false;
        if (take < 2) continue;
        int sum_bits = 0, union_bits = 0;
        // Merge per-token sparse group lists in ascending cg order.
        int idx[4] = {};
        uint16_t ua = 0;
        for (;;) {
            int min_cg = n_groups;
            for (int k = 0; k < take; ++k)
                if (idx[k] < plan.n_active[t0 + k] && plan.active_cg[t0 + k][idx[k]] < min_cg)
                    min_cg = plan.active_cg[t0 + k][idx[k]];
            if (min_cg >= n_groups) break;
            uint32_t um = 0;
            for (int k = 0; k < take; ++k) {
                if (idx[k] < plan.n_active[t0 + k] && plan.active_cg[t0 + k][idx[k]] == min_cg) {
                    const uint32_t m = plan.masks[t0 + k][idx[k]++];
                    um |= m;
                    sum_bits += std::popcount(m);
                }
            }
            union_bits += std::popcount(um);
            plan.u_masks[c][ua] = um;
            plan.u_cg[c][ua] = (uint16_t) min_cg;
            ++ua;
        }
        plan.u_active[c] = ua;
        // Use shared-decode union path when tokens share enough active columns to amortize multi-pass overhead.
        // At nt=2 (2-pass lo+hi single-load), overlap >= 1.35x wins; at nt=3,4 (4-pass), overlap >= 1.9x wins.
        plan.use_union[c] = (take == 2) ? (sum_bits * 20 >= union_bits * 27)
                                        : (sum_bits * 10 >= union_bits * 19);
    }
}

void mxfp4_256_sparse_down_rows_planned(const uint8_t* w_colmajor, int n_embd, const float* const* ff,
                                        const SparseDownPlan& plan, float* const* out, int r0, int r1) {
    if (plan.nt <= 0 || r0 >= r1) return;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    for (int r_base = r0; r_base < r1; r_base += 64) {
        for (int c = 0; c < 2; ++c) {
            const int t0 = c * 4;
            if (t0 >= plan.nt) break;
            const int take = (plan.nt - t0) < 4 ? (plan.nt - t0) : 4;
            if (take >= 2 && plan.use_union[c]) {
                if (take == 2)
                    slab64_2tok_union(w_colmajor, n_embd, group_bytes, col_stride, r_base, ff + t0, out + t0,
                                      plan.u_masks[c], plan.u_cg[c], plan.u_active[c]);
                else if (take == 3)
                    slab64_nt_union<3>(w_colmajor, n_embd, group_bytes, col_stride, r_base, ff + t0, out + t0,
                                       plan.u_masks[c], plan.u_cg[c], plan.u_active[c]);
                else
                    slab64_nt_union<4>(w_colmajor, n_embd, group_bytes, col_stride, r_base, ff + t0, out + t0,
                                       plan.u_masks[c], plan.u_cg[c], plan.u_active[c]);
            } else {
                for (int k = 0; k < take; ++k) {
                    const int t = t0 + k;
                    slab64_1tok(w_colmajor, n_embd, group_bytes, col_stride, r_base, ff[t], out[t], plan.masks[t],
                                plan.active_cg[t], plan.n_active[t]);
                }
            }
        }
    }
}

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t = 0; t < nt; t += SparseDownPlan::kMaxTokens) {
        const int take = (nt - t) < SparseDownPlan::kMaxTokens ? (nt - t) : SparseDownPlan::kMaxTokens;
        SparseDownPlan plan;
        mxfp4_256_sparse_down_plan(ff + t, take, n_ff, plan);
        mxfp4_256_sparse_down_rows_planned(w_colmajor, n_embd, ff + t, plan, out + t, r0, r1);
    }
}

}  // namespace basalt::kernels::cpu
