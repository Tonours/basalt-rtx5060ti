// src/kernels/cpu/mxfp4_avx2_rows.inc - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes. Included by mxfp4_avx2.cpp (BASALT_MXFP4_VNNI 0) and mxfp4_avx2_vnni.cpp (BASALT_MXFP4_VNNI 1: vpdpbusd).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once for the active tokens using unsigned weights
// shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired with a precomputed -12 * sum(y) four-wise seed per token block,
// avoiding per-element sign flips. For NT <= 4, every row is streamed sequentially in a single pass with separate even
// and odd accumulators (a1, a2) per token (2 rows fused for NT == 1, 2; 1 row for NT == 3, 4), preserving the exact
// two-accumulator FMA order of ggml_vec_dot_mxfp4_q8_0: same int32 sums per block, same d_y * e8m0_half scale, same
// (accum1, accum2) chains, and same final hsum8(accum1 + accum2). For NT = 5..8, even and odd blocks run in separate
// passes so every block is still decoded once across all NT tokens without spilling accumulators.

namespace basalt::kernels::cpu {
namespace {

struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], duplicated across both 128-bit lanes for 256-bit vpshufb.
// For any y in [-128, 127], 2 * 24 * 128 = 6144 <= 32767 so vpmaddubsw never saturates.
alignas(32) constexpr uint8_t kValuesU8[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Low 128-bit lane extracts low nibbles (shift 0), high 128-bit lane extracts high nibbles (shift 4).
alignas(32) constexpr int32_t kNibbleShift[8] = {0, 0, 0, 0, 4, 4, 4, 4};

constexpr int kMaxN = Mxfp4TokBatch::kMaxN;
constexpr int kMaxT = Mxfp4TokBatch::kMaxT;

// The pool streams the rows from DRAM, so each row asks for its bytes this far ahead of the decode (in bytes).
constexpr int kPrefetchAhead = 2048;
inline void row_ahead(const block_mxfp4* p) { _mm_prefetch((const char*) p + kPrefetchAhead, _MM_HINT_T0); }

Mxfp4TokBatch& batch_scratch() {
    static thread_local Mxfp4TokBatch buf;
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

BASALT_FORCEINLINE __m256i decode_blk(const block_mxfp4* x, const __m256i values, const __m256i m4b,
                                      const __m256i nibble) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x->qs));
    return _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
}

template <int NT>
inline void prep_batch_t(const void* const* act, int nb, Mxfp4TokBatch& dst) {
    const size_t total = (size_t) nb * NT;
    if (dst.blk.size() < total) dst.blk.resize(total);
    if (dst.d.size() < total) dst.d.resize(total);
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const __m256i bias = _mm256_set1_epi8(12);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    Mxfp4TokBatch::Blk* b_out = dst.blk.data();
    float* d_out = dst.d.data();
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < NT; ++t) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
            _mm256_store_si256((__m256i*) b_out[t].y, q);
#if BASALT_MXFP4_VNNI
            const __m256i seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q));
#else
            const __m256i seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q), neg_ones);
#endif
            _mm256_store_si256((__m256i*) b_out[t].seed, seed);
            d_out[t] = h2f(y[t][ib].d);
        }
        b_out += NT;
        d_out += NT;
    }
    dst.nt = NT;
    dst.nb = nb;
}

// Single-token (NT == 1): single sequential sweep over both blocks per pair, keeping all 2*R accumulators live.
template <int R>
inline void rows_dot_1tok(const block_mxfp4* const* w, int npairs, const Mxfp4TokBatch::Blk* tk, const float* td,
                          float (*res)[kMaxT]) {
    static_assert(R == 1 || R == 2);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp[R];
    __m256 acc1[R], acc2[R];
    for (int k = 0; k < R; ++k) {
        wp[k] = w[k];
        acc1[k] = acc2[k] = _mm256_setzero_ps();
    }

    for (int ip = 0; ip < npairs; ++ip) {
        const __m256i y0 = _mm256_load_si256((const __m256i*) tk[0].y);
        const __m256i seed0 = _mm256_load_si256((const __m256i*) tk[0].seed);
        const __m256 dv0 = _mm256_broadcast_ss(td + 0);
        // A loop over R can lose the second prefetch during optimization.
        row_ahead(wp[0]);
        if constexpr (R == 2) row_ahead(wp[1]);
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k], values, m4b, nibble);
            const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp[k]->e]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed0, wu, y0);
#else
            const __m256i p = _mm256_add_epi32(seed0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y0), ones));
#endif
            acc1[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv0, sv), _mm256_cvtepi32_ps(p), acc1[k]);
        }
        const __m256i y1 = _mm256_load_si256((const __m256i*) tk[1].y);
        const __m256i seed1 = _mm256_load_si256((const __m256i*) tk[1].seed);
        const __m256 dv1 = _mm256_broadcast_ss(td + 1);
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k] + 1, values, m4b, nibble);
            const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp[k][1].e]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed1, wu, y1);
#else
            const __m256i p = _mm256_add_epi32(seed1, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y1), ones));
#endif
            acc2[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv1, sv), _mm256_cvtepi32_ps(p), acc2[k]);
            wp[k] += 2;
        }
        tk += 2;
        td += 2;
    }
    for (int k = 0; k < R; ++k) res[k][0] = hsum8(_mm256_add_ps(acc1[k], acc2[k]));
}

// Single-pass 2-row fused dot for NT == 2: streams both rows sequentially once, sharing each block's token loads
// across both rows with 8 named YMM accumulators (even/odd x 2 rows x 2 tokens).
BASALT_FORCEINLINE void dot_2row_single_t2(const block_mxfp4* p0, const block_mxfp4* p1, int npairs,
                                           const Mxfp4TokBatch::Blk* tk, const float* td, const __m256i values,
                                           const __m256i m4b, const __m256i nibble,
#if !BASALT_MXFP4_VNNI
                                           const __m256i ones,
#endif
                                           float* r0_out, float* r1_out) {
    __m256 a0e0 = _mm256_setzero_ps(), a0e1 = _mm256_setzero_ps();
    __m256 a0o0 = _mm256_setzero_ps(), a0o1 = _mm256_setzero_ps();
    __m256 a1e0 = _mm256_setzero_ps(), a1e1 = _mm256_setzero_ps();
    __m256 a1o0 = _mm256_setzero_ps(), a1o1 = _mm256_setzero_ps();

    const auto step2 = [&](const block_mxfp4* x0, const block_mxfp4* x1, const Mxfp4TokBatch::Blk* t, const float* d,
                           __m256& c00, __m256& c01, __m256& c10, __m256& c11) {
        const __m256i wu0 = decode_blk(x0, values, m4b, nibble);
        const __m256 sv0 = _mm256_broadcast_ss(&kE8m0Lut.v[x0->e]);
#if BASALT_MXFP4_VNNI
        const __m256i p00 = _mm256_dpbusd_avx_epi32(_mm256_load_si256((const __m256i*) t[0].seed), wu0,
                                                    _mm256_load_si256((const __m256i*) t[0].y));
        const __m256i p01 = _mm256_dpbusd_avx_epi32(_mm256_load_si256((const __m256i*) t[1].seed), wu0,
                                                    _mm256_load_si256((const __m256i*) t[1].y));
#else
        const __m256i p00 = _mm256_add_epi32(
            _mm256_load_si256((const __m256i*) t[0].seed),
            _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, _mm256_load_si256((const __m256i*) t[0].y)), ones));
        const __m256i p01 = _mm256_add_epi32(
            _mm256_load_si256((const __m256i*) t[1].seed),
            _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, _mm256_load_si256((const __m256i*) t[1].y)), ones));
#endif
        c00 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_broadcast_ss(d + 0), sv0), _mm256_cvtepi32_ps(p00), c00);
        c01 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_broadcast_ss(d + 1), sv0), _mm256_cvtepi32_ps(p01), c01);

        const __m256i wu1 = decode_blk(x1, values, m4b, nibble);
        const __m256 sv1 = _mm256_broadcast_ss(&kE8m0Lut.v[x1->e]);
#if BASALT_MXFP4_VNNI
        const __m256i p10 = _mm256_dpbusd_avx_epi32(_mm256_load_si256((const __m256i*) t[0].seed), wu1,
                                                    _mm256_load_si256((const __m256i*) t[0].y));
        const __m256i p11 = _mm256_dpbusd_avx_epi32(_mm256_load_si256((const __m256i*) t[1].seed), wu1,
                                                    _mm256_load_si256((const __m256i*) t[1].y));
#else
        const __m256i p10 = _mm256_add_epi32(
            _mm256_load_si256((const __m256i*) t[0].seed),
            _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, _mm256_load_si256((const __m256i*) t[0].y)), ones));
        const __m256i p11 = _mm256_add_epi32(
            _mm256_load_si256((const __m256i*) t[1].seed),
            _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, _mm256_load_si256((const __m256i*) t[1].y)), ones));
#endif
        c10 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_broadcast_ss(d + 0), sv1), _mm256_cvtepi32_ps(p10), c10);
        c11 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_broadcast_ss(d + 1), sv1), _mm256_cvtepi32_ps(p11), c11);
    };

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        row_ahead(p1);
        step2(p0, p1, tk, td, a0e0, a0e1, a1e0, a1e1);
        step2(p0 + 1, p1 + 1, tk + 2, td + 2, a0o0, a0o1, a1o0, a1o1);
        p0 += 2;
        p1 += 2;
        tk += 4;
        td += 4;
    }
    r0_out[0] = hsum8(_mm256_add_ps(a0e0, a0o0));
    r0_out[1] = hsum8(_mm256_add_ps(a0e1, a0o1));
    r1_out[0] = hsum8(_mm256_add_ps(a1e0, a1o0));
    r1_out[1] = hsum8(_mm256_add_ps(a1e1, a1o1));
}

// Single-pass 1-row dot for NT in [2, 4]: streams every 17B block sequentially once with 2*NT named YMM accumulators
// (even and odd chains) and a single contiguous token stream, zero stack spills.
template <int NT>
BASALT_FORCEINLINE void dot_1row_single(const block_mxfp4* p0, int npairs, const Mxfp4TokBatch::Blk* tk,
                                        const float* td, const __m256i values, const __m256i m4b, const __m256i nibble,
#if !BASALT_MXFP4_VNNI
                                        const __m256i ones,
#endif
                                        float* res) {
    static_assert(NT >= 2 && NT <= 4);
    __m256 a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps();
    __m256 a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps();
    [[maybe_unused]] __m256 a1_2 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps();
    [[maybe_unused]] __m256 a1_3 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();

    const auto one_blk = [&](const block_mxfp4* px, const Mxfp4TokBatch::Blk* t, const float* d, __m256& c0,
                             __m256& c1, __m256& c2, __m256& c3) {
        const __m256i wu = decode_blk(px, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[px->e]);
        const auto acc_tok = [&](int ti, __m256& acc) {
            const __m256i y = _mm256_load_si256((const __m256i*) t[ti].y);
            const __m256i seed = _mm256_load_si256((const __m256i*) t[ti].seed);
            const __m256 dv = _mm256_broadcast_ss(d + ti);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed, wu, y);
#else
            const __m256i p = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y), ones));
#endif
            acc = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(p), acc);
        };
        acc_tok(0, c0);
        acc_tok(1, c1);
        if constexpr (NT >= 3) acc_tok(2, c2);
        if constexpr (NT >= 4) acc_tok(3, c3);
    };

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        one_blk(p0, tk, td, a1_0, a1_1, a1_2, a1_3);
        one_blk(p0 + 1, tk + NT, td + NT, a2_0, a2_1, a2_2, a2_3);
        p0 += 2;
        tk += 2 * NT;
        td += 2 * NT;
    }
    res[0] = hsum8(_mm256_add_ps(a1_0, a2_0));
    res[1] = hsum8(_mm256_add_ps(a1_1, a2_1));
    if constexpr (NT >= 3) res[2] = hsum8(_mm256_add_ps(a1_2, a2_2));
    if constexpr (NT >= 4) res[3] = hsum8(_mm256_add_ps(a1_3, a2_3));
}

// Two-pass 1-row half dot for NT in [5, 8]: decodes each block once across all NT tokens without spilling accumulators.
template <int NT>
inline void dot_half_1row(const block_mxfp4* p0, int npairs, const Mxfp4TokBatch::Blk* tk, const float* td,
                          __m256* acc_out) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT];
    for (int t = 0; t < NT; ++t) a0[t] = _mm256_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        const __m256i wu = decode_blk(p0, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        for (int t = 0; t < NT; ++t) {
            const __m256 dv = _mm256_broadcast_ss(td + t);
            const __m256i y = _mm256_load_si256((const __m256i*) tk[t].y);
            const __m256i seed = _mm256_load_si256((const __m256i*) tk[t].seed);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed, wu, y);
#else
            const __m256i p = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y), ones));
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(p), a0[t]);
        }
        p0 += 2;
        tk += 2 * NT;
        td += 2 * NT;
    }
    for (int t = 0; t < NT; ++t) acc_out[t] = a0[t];
}

template <int NT>
BASALT_NOINLINE void gu_rows_prepped_t(const uint8_t* blob, size_t gu_row, size_t up_off, int npairs, const SwiGlu& glu,
                                       const Mxfp4TokBatch::Blk* tk, const float* td, float* const* ff, int r0,
                                       int r1) {
    if constexpr (NT == 1) {
        float res[2][kMaxT];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
            rows_dot_1tok<2>(w, npairs, tk, td, res);
            ff[0][r] = swiglu(glu, res[0][0], res[1][0]);
        }
    } else if constexpr (NT == 2) {
        const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
        const __m256i m4b = _mm256_set1_epi8(0x0f);
        const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        float rg[2], ru[2];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* wg = (const block_mxfp4*) (blob + (size_t) r * gu_row);
            const block_mxfp4* wu = (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row);
#if !BASALT_MXFP4_VNNI
            dot_2row_single_t2(wg, wu, npairs, tk, td, values, m4b, nibble, ones, rg, ru);
#else
            dot_2row_single_t2(wg, wu, npairs, tk, td, values, m4b, nibble, rg, ru);
#endif
            ff[0][r] = swiglu(glu, rg[0], ru[0]);
            ff[1][r] = swiglu(glu, rg[1], ru[1]);
        }
    } else if constexpr (NT <= 4) {
        const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
        const __m256i m4b = _mm256_set1_epi8(0x0f);
        const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        float rg[NT], ru[NT];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* wg = (const block_mxfp4*) (blob + (size_t) r * gu_row);
            const block_mxfp4* wu = (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row);
#if !BASALT_MXFP4_VNNI
            dot_1row_single<NT>(wg, npairs, tk, td, values, m4b, nibble, ones, rg);
            dot_1row_single<NT>(wu, npairs, tk, td, values, m4b, nibble, ones, ru);
#else
            dot_1row_single<NT>(wg, npairs, tk, td, values, m4b, nibble, rg);
            dot_1row_single<NT>(wu, npairs, tk, td, values, m4b, nibble, ru);
#endif
            for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, rg[t], ru[t]);
        }
    } else {
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* wg = (const block_mxfp4*) (blob + (size_t) r * gu_row);
            const block_mxfp4* wu = (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row);
            dot_half_1row<NT>(wg, npairs, tk, td, acc1[0]);
            dot_half_1row<NT>(wu, npairs, tk, td, acc1[1]);
            dot_half_1row<NT>(wg + 1, npairs, tk + NT, td + NT, acc2[0]);
            dot_half_1row<NT>(wu + 1, npairs, tk + NT, td + NT, acc2[1]);
            for (int t = 0; t < NT; ++t)
                ff[t][r] = swiglu(glu, hsum8(_mm256_add_ps(acc1[0][t], acc2[0][t])),
                                  hsum8(_mm256_add_ps(acc1[1][t], acc2[1][t])));
        }
    }
}

template <int NT>
BASALT_NOINLINE void down_rows_prepped_t(const uint8_t* w0, size_t row_bytes, int npairs,
                                         const Mxfp4TokBatch::Blk* tk, const float* td, float* const* out, int r0,
                                         int r1) {
    if constexpr (NT == 1) {
        float res[2][kMaxT];
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            rows_dot_1tok<2>(w, npairs, tk, td, res);
            out[0][r] = res[0][0];
            out[0][r + 1] = res[1][0];
        }
        if (r < r1) {
            const block_mxfp4* w[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
            rows_dot_1tok<1>(w, npairs, tk, td, res);
            out[0][r] = res[0][0];
        }
    } else if constexpr (NT == 2) {
        const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
        const __m256i m4b = _mm256_set1_epi8(0x0f);
        const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        float rA[2], rB[2];
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* p0 = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
            const block_mxfp4* p1 = (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes);
#if !BASALT_MXFP4_VNNI
            dot_2row_single_t2(p0, p1, npairs, tk, td, values, m4b, nibble, ones, rA, rB);
#else
            dot_2row_single_t2(p0, p1, npairs, tk, td, values, m4b, nibble, rA, rB);
#endif
            out[0][r] = rA[0];
            out[1][r] = rA[1];
            out[0][r + 1] = rB[0];
            out[1][r + 1] = rB[1];
        }
        if (r < r1) {
            const block_mxfp4* p0 = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
#if !BASALT_MXFP4_VNNI
            dot_1row_single<2>(p0, npairs, tk, td, values, m4b, nibble, ones, rA);
#else
            dot_1row_single<2>(p0, npairs, tk, td, values, m4b, nibble, rA);
#endif
            out[0][r] = rA[0];
            out[1][r] = rA[1];
        }
    } else if constexpr (NT <= 4) {
        const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
        const __m256i m4b = _mm256_set1_epi8(0x0f);
        const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        float res[NT];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* rp = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
#if !BASALT_MXFP4_VNNI
            dot_1row_single<NT>(rp, npairs, tk, td, values, m4b, nibble, ones, res);
#else
            dot_1row_single<NT>(rp, npairs, tk, td, values, m4b, nibble, res);
#endif
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    } else {
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* p0 = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
            const block_mxfp4* p1 = (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes);
            dot_half_1row<NT>(p0, npairs, tk, td, acc1[0]);
            dot_half_1row<NT>(p1, npairs, tk, td, acc1[1]);
            dot_half_1row<NT>(p0 + 1, npairs, tk + NT, td + NT, acc2[0]);
            dot_half_1row<NT>(p1 + 1, npairs, tk + NT, td + NT, acc2[1]);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum8(_mm256_add_ps(acc1[0][t], acc2[0][t]));
                out[t][r + 1] = hsum8(_mm256_add_ps(acc1[1][t], acc2[1][t]));
            }
        }
        if (r < r1) {
            const block_mxfp4* p0 = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
            dot_half_1row<NT>(p0, npairs, tk, td, acc1[0]);
            dot_half_1row<NT>(p0 + 1, npairs, tk + NT, td + NT, acc2[0]);
            for (int t = 0; t < NT; ++t) out[t][r] = hsum8(_mm256_add_ps(acc1[0][t], acc2[0][t]));
        }
    }
}

void gu_rows_prepped_dispatch(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                              const Mxfp4TokBatch& batch, float* const* ff, int r0, int r1) {
    const int npairs = n / (2 * QK_MXFP4);
    const Mxfp4TokBatch::Blk* tk = batch.blk.data();
    const float* td = batch.d.data();
    switch (batch.nt) {
        case 1: gu_rows_prepped_t<1>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 2: gu_rows_prepped_t<2>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 3: gu_rows_prepped_t<3>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 4: gu_rows_prepped_t<4>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 5: gu_rows_prepped_t<5>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 6: gu_rows_prepped_t<6>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 7: gu_rows_prepped_t<7>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
        case 8: gu_rows_prepped_t<8>(blob, gu_row, up_off, npairs, glu, tk, td, ff, r0, r1); break;
    }
}

void down_rows_prepped_dispatch(const uint8_t* w, size_t row_bytes, int n, const Mxfp4TokBatch& batch,
                                float* const* out, int r0, int r1) {
    const int npairs = n / (2 * QK_MXFP4);
    const Mxfp4TokBatch::Blk* tk = batch.blk.data();
    const float* td = batch.d.data();
    switch (batch.nt) {
        case 1: down_rows_prepped_t<1>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 2: down_rows_prepped_t<2>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 3: down_rows_prepped_t<3>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 4: down_rows_prepped_t<4>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 5: down_rows_prepped_t<5>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 6: down_rows_prepped_t<6>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 7: down_rows_prepped_t<7>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
        case 8: down_rows_prepped_t<8>(w, row_bytes, npairs, tk, td, out, r0, r1); break;
    }
}

void prep_batch_dispatch(const void* const* act, int nt, int n, Mxfp4TokBatch& dst) {
    dst.nt = 0;
    dst.nb = 0;
    if (!act || nt <= 0 || nt > kMaxT || n <= 0) return;
    const int nb = n / QK_MXFP4;
    switch (nt) {
        case 1: prep_batch_t<1>(act, nb, dst); break;
        case 2: prep_batch_t<2>(act, nb, dst); break;
        case 3: prep_batch_t<3>(act, nb, dst); break;
        case 4: prep_batch_t<4>(act, nb, dst); break;
        case 5: prep_batch_t<5>(act, nb, dst); break;
        case 6: prep_batch_t<6>(act, nb, dst); break;
        case 7: prep_batch_t<7>(act, nb, dst); break;
        case 8: prep_batch_t<8>(act, nb, dst); break;
    }
}

}  // namespace

void BASALT_MXFP4_EXPORT(mxfp4_256_prep_batch)(const void* const* act, int nt, int n, Mxfp4TokBatch& dst) {
    prep_batch_dispatch(act, nt, n, dst);
}

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows_prepped)(const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                                    const SwiGlu& glu, const Mxfp4TokBatch& batch, float* const* ff,
                                                    int r0, int r1) {
    if (batch.nt <= 0 || r0 >= r1) return;
    gu_rows_prepped_dispatch(blob, gu_row, up_off, n, glu, batch, ff, r0, r1);
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows_prepped)(const uint8_t* w, size_t row_bytes, int n,
                                                      const Mxfp4TokBatch& batch, float* const* out, int r0, int r1) {
    if (batch.nt <= 0 || r0 >= r1) return;
    down_rows_prepped_dispatch(w, row_bytes, n, batch, out, r0, r1);
}

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                            const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    Mxfp4TokBatch& scratch = batch_scratch();
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        prep_batch_dispatch(act + t0, k, n, scratch);
        gu_rows_prepped_dispatch(blob, gu_row, up_off, n, glu, scratch, ff + t0, r0, r1);
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                              float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    Mxfp4TokBatch& scratch = batch_scratch();
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        prep_batch_dispatch(act + t0, k, n, scratch);
        down_rows_prepped_dispatch(w, row_bytes, n, scratch, out + t0, r0, r1);
    }
}

}  // namespace basalt::kernels::cpu
