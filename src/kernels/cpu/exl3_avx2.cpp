// src/kernels/cpu/exl3_avx2.cpp - the EXL3 rows on AVX2 + FMA + F16C.  See exl3_cpu.hpp for the format and the
// arithmetic; this file computes the same integers and the same float chain as the scalar kernel.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// The row kernel lives in exl3_avx2_rows.inc, compiled here as rows_avx2_base (AVX2) and in exl3_avx2_vnni.cpp as
// rows_avx2_vnni (AVX-VNNI); rows_avx2 dispatches between them at run time behind cpu_avxvnni_ok().
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <immintrin.h>

#define BASALT_EXL3_VNNI 0
#define BASALT_EXL3_EXPORT(name) name##_base
#include "exl3_avx2_rows.inc"

namespace basalt::kernels::cpu::exl3_detail {
namespace {

// hadamard128's butterflies on one block of 128 floats in sixteen registers: the same additions and
// subtractions in the same order, then the same scale
inline void fwht128(__m256 r[16]) {
    for (int i = 0; i < 16; ++i) {
        __m256 v = r[i], b;
        b = _mm256_permute_ps(v, 0xB1);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xAA);
        b = _mm256_permute_ps(v, 0x4E);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xCC);
        b = _mm256_permute2f128_ps(v, v, 1);
        r[i] = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xF0);
    }
    for (int len = 1; len < 16; len <<= 1)
        for (int i = 0; i < 16; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float) kExl3Had));
    for (int i = 0; i < 16; ++i) r[i] = _mm256_mul_ps(r[i], scale);
}

inline __m256 f16x8(const uint8_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) p)); }

inline float max8(__m256 m) {
    __m128 v = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 1)));
}

inline int32_t sum4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1)));
}

}  // namespace

void prep_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    // A tile's 16 int16 after the pack below are the input pairs (2 p, 2 p + 1) in the order 0 1 4 5 2 3 6 7; a
    // slot pair of qp holds one input pair, so each half of qp is a permutation of those eight 32-bit lanes.
    constexpr int kPackedAt[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    alignas(32) int32_t idx[2][8];
    for (int j = 0; j < 16; ++j) idx[j / 8][j % 8] = kPackedAt[kExl3Slot[2 * j] / 2];
    const __m256i ix0 = _mm256_load_si256((const __m256i*) idx[0]), ix1 = _mm256_load_si256((const __m256i*) idx[1]);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    float sum = 0.0f;
    for (int b = 0; b < n / kExl3Had; ++b) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i)
            r[i] = _mm256_mul_ps(_mm256_loadu_ps(x + b * kExl3Had + 8 * i), f16x8(suh_f16 + 2 * (b * kExl3Had + 8 * i)));
        fwht128(r);
        __m256 m = _mm256_andnot_ps(sign, r[0]);
        for (int i = 1; i < 16; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, r[i]));
        const float amax = max8(m);
        const bool live = amax >= kExl3MinAmax;   // the scalar rule
        const __m256 inv = _mm256_set1_ps(live ? 32767.0f / amax : 0.0f);
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        __m256i qs = _mm256_setzero_si256();
        for (int kt = 0; kt < 8; ++kt) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt], inv));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt + 1], inv));
            qs = _mm256_add_epi32(qs, _mm256_add_epi32(q0, q1));
            const __m256i q16 = _mm256_packs_epi32(q0, q1);
            int16_t* qp = a.qp[8 * b + kt];
            _mm256_store_si256((__m256i*) qp, _mm256_permutevar8x32_epi32(q16, ix0));
            _mm256_store_si256((__m256i*) (qp + 16), _mm256_permutevar8x32_epi32(q16, ix1));
            // the PAIR1 kernels read the tile's inputs in order: packs_epi32 leaves qwords [0..3, 8..11, 4..7, 12..15]
            _mm256_storeu_si256((__m256i*) (a.qi + 16 * (8 * b + kt)), _mm256_permute4x64_epi64(q16, 0xD8));
        }
        const int32_t qsum = sum4(_mm_add_epi32(_mm256_castsi256_si128(qs), _mm256_extracti128_si256(qs, 1)));
        a.qs[b] = qsum;
        sum = std::fma((float) qsum, a.d[b], sum);
    }
    a.off = sum * kExl3Offset;
}

void prep_stq_avx2(const float* x, const uint8_t* suh_f16, int b0, int b1, Exl3Act& a) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = b0; b < b1; ++b) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i)
            r[i] = _mm256_mul_ps(_mm256_loadu_ps(x + b * kExl3Had + 8 * i), f16x8(suh_f16 + 2 * (b * kExl3Had + 8 * i)));
        fwht128(r);
        __m256 m = _mm256_andnot_ps(sign, r[0]);
        for (int i = 1; i < 16; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, r[i]));
        const float amax = max8(m);
        const bool live = amax >= kExl3MinAmax;
        const __m256 inv = _mm256_set1_ps(live ? 16384.0f / amax : 0.0f);
        a.d[b] = live ? amax / 16384.0f : 0.0f;
        for (int kt = 0; kt < 8; ++kt) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt], inv));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt + 1], inv));
            const __m256i q16 = _mm256_packs_epi32(q0, q1);
            _mm256_storeu_si256((__m256i*) (a.qi + 16 * (8 * b + kt)), _mm256_permute4x64_epi64(q16, 0xD8));
        }
    }
}

namespace {
// Accurate (<= 2 ULP across all float32 >= 0) AVX2 capped squared ReLU:
//   x <= 0 -> +0.0f; x > 0 -> (cap * tanh(x / cap))^2; NaN -> NaN.
// Uses Cephes minimax polynomial on [0, 0.625) and Cody-Waite range-reduced exp(-2u) on [0.625, +inf).
inline __m256 capped_relu2_vec(__m256 x, __m256 vc, __m256 vinv_c, bool use_mul) {
    const __m256 z = _mm256_setzero_ps();
    const __m256 le_zero = _mm256_cmp_ps(x, z, _CMP_LE_OQ);
    if (_mm256_movemask_ps(le_zero) == 0xff) return z;
    const __m256 gt_zero = _mm256_cmp_ps(x, z, _CMP_GT_OQ);
    const __m256 u = use_mul ? _mm256_mul_ps(x, vinv_c) : _mm256_div_ps(x, vc);
    const __m256 one = _mm256_set1_ps(1.0f);

    // Small branch: 0 <= u < 0.625f
    const __m256 u2 = _mm256_mul_ps(u, u);
    __m256 ps = _mm256_set1_ps(-5.70498872745e-3f);
    ps = _mm256_fmadd_ps(ps, u2, _mm256_set1_ps(2.06390887954e-2f));
    ps = _mm256_fmadd_ps(ps, u2, _mm256_set1_ps(-5.37397155531e-2f));
    ps = _mm256_fmadd_ps(ps, u2, _mm256_set1_ps(1.33314422036e-1f));
    ps = _mm256_fmadd_ps(ps, u2, _mm256_set1_ps(-3.33332819422e-1f));
    const __m256 small_t = _mm256_fmadd_ps(_mm256_mul_ps(u, u2), ps, u);

    // Large branch: u >= 0.625f (clamped to [0, 10] so exp(-2u) stays normal and tanh(>=10) == 1.0f)
    const __m256 uc = _mm256_min_ps(_mm256_max_ps(u, z), _mm256_set1_ps(10.0f));
    const __m256 w = _mm256_mul_ps(uc, _mm256_set1_ps(-2.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(w, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125f), w);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.4286067653301870e-6f), r);
    __m256 pe = _mm256_set1_ps(1.388888922519982e-3f);
    pe = _mm256_fmadd_ps(pe, r, _mm256_set1_ps(8.333333767950535e-3f));
    pe = _mm256_fmadd_ps(pe, r, _mm256_set1_ps(4.16666679084301e-2f));
    pe = _mm256_fmadd_ps(pe, r, _mm256_set1_ps(1.666666716337204e-1f));
    pe = _mm256_fmadd_ps(pe, r, _mm256_set1_ps(0.5f));
    pe = _mm256_fmadd_ps(pe, _mm256_mul_ps(r, r), _mm256_add_ps(one, r));
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    const __m256 e = _mm256_mul_ps(pe, pow2n);
    const __m256 large_t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));

    const __m256 t = _mm256_blendv_ps(large_t, small_t, _mm256_cmp_ps(u, _mm256_set1_ps(0.625f), _CMP_LT_OQ));
    const __m256 v = _mm256_mul_ps(vc, t);
    const __m256 v2 = _mm256_mul_ps(v, v);
    return _mm256_blendv_ps(_mm256_blendv_ps(x, z, le_zero), v2, gt_zero);
}
}  // namespace

void finish_avx2(float* v, const uint8_t* svh_f16, int r0, int r1) {
    for (int b = r0; b < r1; b += kExl3Had) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + b + 8 * i);
        fwht128(r);
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + b + 8 * i, _mm256_mul_ps(r[i], f16x8(svh_f16 + 2 * (b + 8 * i))));
    }
}

void finish_relu2_avx2(float* v, const uint8_t* svh_f16, int r0, int r1, float cap) {
    const float inv_c = 1.0f / cap;
    const bool use_mul = (cap * inv_c == 1.0f) && ((std::bit_cast<uint32_t>(cap) & 0x7fffffu) == 0);
    const __m256 vc = _mm256_set1_ps(cap);
    const __m256 vinv_c = _mm256_set1_ps(inv_c);
    for (int b = r0; b < r1; b += kExl3Had) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + b + 8 * i);
        fwht128(r);
        for (int i = 0; i < 16; ++i) {
            const __m256 x = _mm256_mul_ps(r[i], f16x8(svh_f16 + 2 * (b + 8 * i)));
            _mm256_storeu_ps(v + b + 8 * i, capped_relu2_vec(x, vc, vinv_c, use_mul));
        }
    }
}

void relu2_cap_avx2(float* v, int r0, int r1, float cap) {
    const float inv_c = 1.0f / cap;
    const bool use_mul = (cap * inv_c == 1.0f) && ((std::bit_cast<uint32_t>(cap) & 0x7fffffu) == 0);
    const __m256 vc = _mm256_set1_ps(cap);
    const __m256 vinv_c = _mm256_set1_ps(inv_c);
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        const __m256 x = _mm256_loadu_ps(v + r);
        _mm256_storeu_ps(v + r, capped_relu2_vec(x, vc, vinv_c, use_mul));
    }
    for (; r < r1; ++r) {
        const float x = v[r];
        const float t = x <= 0.f ? 0.f : cap * std::tanh(x / cap);
        v[r] = t * t;
    }
}

void rows_avx2(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) rows_avx2_vnni(k2, w, n_in, a, nt, out, r0, r1);
    else rows_avx2_base(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
