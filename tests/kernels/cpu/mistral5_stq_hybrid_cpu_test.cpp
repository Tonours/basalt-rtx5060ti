// tests/kernels/cpu/mistral5_stq_hybrid_cpu_test.cpp - CPU parity tests for Mistral 5 gateless Hybrid
// (STQ-PAIR1 W_up + MXFP4 W_down, both sparse colmajor and canonical) and Full-STQ (STQ-PAIR1 W_up + W_down)
// experts across direct native_* calls and ExpertPool multi-token dispatch.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int kMxfp4 = GGML_TYPE_MXFP4;
constexpr int kNEmbd = 768;
constexpr int kNFf = 4096;
constexpr float kCap = 16.0f;

constexpr float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

void fill_random_stq_blob(const cpu::NativeFmt& f, uint64_t seed, std::vector<uint8_t>& blob) {
    blob.assign(f.bytes, 0);
    std::mt19937 rng((uint32_t) seed);
    std::uniform_int_distribution<uint32_t> u32(0, 0xffffffffu);
    std::uniform_real_distribution<float> scale_d(0.05f, 0.25f);
    std::uniform_int_distribution<int> sgn_d(0, 1);
    const size_t body = f.bytes - f.tail;
    for (size_t i = 0; i + 4 <= body; i += 4) {
        const uint32_t v = u32(rng);
        std::memcpy(blob.data() + i, &v, 4);
    }
    if (f.d_type == kMxfp4) {
        // Use sane UE8M0 exponents (120..126) in MXFP4 W_down so outputs stay well-conditioned.
        std::uniform_int_distribution<int> exp_d(120, 126);
        uint8_t* dn = blob.data() + f.down_off;
        const size_t nblk = (size_t) f.n_embd * (size_t) (f.n_ff / 32);
        for (size_t b = 0; b < nblk; ++b) dn[b * 17] = (uint8_t) exp_d(rng);
    }
    auto* vec = reinterpret_cast<uint16_t*>(blob.data() + f.bytes - f.tail);
    const size_t n_vec = f.tail / 2;
    for (size_t i = 0; i < n_vec; ++i) {
        const float v = (sgn_d(rng) ? 1.f : -1.f) * scale_d(rng);
        vec[i] = basalt::kernels::f16_from_f32(v);
    }
}

void dequant_mxfp4_matrix(const uint8_t* w, int n_out, int n_in, std::vector<double>& out) {
    out.assign((size_t) n_out * (size_t) n_in, 0.0);
    const int nb = n_in / 32;
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w + ((size_t) r * (size_t) nb + (size_t) b) * 17u;
            const uint8_t e = blk[0];
            const double d = e == 0 ? 0.0 : std::ldexp(1.0, (int) e - 127) * 0.5;
            // Note: ggml MXFP4 stores scale as E8M0 with kvalues_mxfp4 already doubled (* 2),
            // so e=127 -> scale 0.5 * (2 * e2m1) = 1.0 * e2m1.
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blk[1 + j];
                out[(size_t) r * (size_t) n_in + 32 * b + j] = (double) (2.0f * kE2M1[byte & 0x0f]) * d;
                out[(size_t) r * (size_t) n_in + 32 * b + 16 + j] = (double) (2.0f * kE2M1[byte >> 4]) * d;
            }
        }
    }
}

void ref_gateless_f64(const cpu::NativeFmt& f, const uint8_t* blob, const float* x, int nt,
                      std::vector<float>& y_out, bool quant_q8_0_h) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const auto* vec = reinterpret_cast<const uint16_t*>(blob + f.bytes - f.tail);
    std::vector<float> u((size_t) nt * (size_t) nf);
    cpu::stq_dense_ref_f64(f.gu_type, blob + f.up_off, vec, vec + ne, ne, nf, x, ne, nt, u.data(), nf);
    std::vector<float> h((size_t) nt * (size_t) nf);
    for (size_t i = 0; i < h.size(); ++i) {
        const double uv = (double) u[i];
        const double v = uv <= 0.0 ? 0.0 : (double) f.relu2_cap * std::tanh(uv / (double) f.relu2_cap);
        h[i] = (float) (v * v);
    }
    y_out.assign((size_t) nt * (size_t) ne, 0.f);
    if (cpu::stq_pair_supported(f.d_type)) {
        const uint16_t* suh_d = vec + ne + nf;
        const uint16_t* svh_d = suh_d + nf;
        cpu::stq_dense_ref_f64(f.d_type, blob + f.down_off, suh_d, svh_d, nf, ne, h.data(), nf, nt, y_out.data(), ne);
        return;
    }
    std::vector<double> wdn;
    dequant_mxfp4_matrix(blob + f.down_off, ne, nf, wdn);
    std::vector<double> h_use((size_t) nf);
    for (int t = 0; t < nt; ++t) {
        if (quant_q8_0_h) {
            std::vector<uint8_t> hq(f.h_bytes);
            cpu::native_quant_h(f, h.data() + (size_t) t * nf, hq.data());
            std::vector<float> hf((size_t) nf);
            ggml_get_type_traits((ggml_type) f.d_act)->to_float(hq.data(), hf.data(), nf);
            for (int c = 0; c < nf; ++c) h_use[(size_t) c] = (double) hf[(size_t) c];
        } else {
            for (int c = 0; c < nf; ++c) h_use[(size_t) c] = (double) h[(size_t) t * nf + c];
        }
        for (int r = 0; r < ne; ++r) {
            double acc = 0.0;
            const double* wr = wdn.data() + (size_t) r * nf;
            for (int c = 0; c < nf; ++c) acc += wr[c] * h_use[(size_t) c];
            y_out[(size_t) t * ne + r] = (float) acc;
        }
    }
}

void measure_err(const std::vector<float>& a, const std::vector<float>& b, double& max_abs, double& max_rel) {
    max_abs = 0.0;
    double l2_diff = 0.0, l2_ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        max_abs = std::max(max_abs, d);
        l2_diff += d * d;
        l2_ref += (double) b[i] * (double) b[i];
    }
    max_rel = std::sqrt(l2_diff / std::max(l2_ref, 1e-30));
}

int test_case(cpu::ExpertPool& pool, const char* label, int gu_type, int d_type, bool sparse_down, uint64_t seed) {
    cpu::NativeFmt f{};
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, kNEmbd, kNFf, f, err)) {
        std::printf("FAIL [%s]: native_fmt: %s\n", label, err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, kCap);
    std::vector<uint8_t> blob;
    fill_random_stq_blob(f, seed, blob);

    std::mt19937 rng((uint32_t) (seed + 101));
    std::normal_distribution<float> nd(0.f, 0.5f);
    constexpr int kMaxT = 8;
    std::vector<float> x((size_t) kMaxT * kNEmbd);
    for (float& v : x) v = nd(rng);

    std::vector<float> ref_f32;
    ref_gateless_f64(f, blob.data(), x.data(), kMaxT, ref_f32, /*quant_q8_0_h=*/!sparse_down && d_type == kMxfp4);

    if (sparse_down) {
        cpu::mxfp4_permute_down_colmajor(blob.data() + f.down_off, kNEmbd, kNFf);
        f.sparse_down = true;
    }

    // Check pool across nt = 1, 2, 4, 8 and check token-0 invariance across nt!
    std::vector<float> tok0_nt1;
    int bad = 0;
    for (int nt : {1, 2, 4, 8}) {
        std::vector<float> out((size_t) nt * kNEmbd, -999.f);
        cpu::ExpertJobMulti job{};
        job.blob = blob.data();
        job.nt = nt;
        for (int t = 0; t < nt; ++t) {
            job.nact[t] = x.data() + (size_t) t * kNEmbd;
            job.out[t] = out.data() + (size_t) t * kNEmbd;
        }
        pool.start_split_multi_native(f, &job, 1);
        pool.finish_split_multi_native();

        std::vector<float> ref_slice(ref_f32.begin(), ref_f32.begin() + (ptrdiff_t) ((size_t) nt * kNEmbd));
        double ma = 0.0, mr = 0.0;
        measure_err(out, ref_slice, ma, mr);
        // sparse_down and Full-STQ keep FP32 / 15-bit intermediate (~2.5e-4 rel_l2);
        // canonical MXFP4 W_down quantizes h to 8-bit Q8_0 (~2e-3 rel_l2 from 1-LSB block flips).
        const double rel_tol = (!sparse_down && d_type == kMxfp4) ? 5e-3 : 5e-4;
        if (mr > rel_tol || !std::isfinite(mr)) {
            std::printf("FAIL [%s nt=%d]: max_abs=%.3e rel_l2=%.3e > %.1e\n", label, nt, ma, mr, rel_tol);
            ++bad;
        } else {
            std::printf("PASS [%s nt=%d]: max_abs=%.3e rel_l2=%.3e\n", label, nt, ma, mr);
        }
        if (nt == 1) {
            tok0_nt1.assign(out.begin(), out.begin() + kNEmbd);
        } else {
            double inv_abs = 0.0;
            for (int c = 0; c < kNEmbd; ++c) inv_abs = std::max(inv_abs, std::fabs((double) out[(size_t) c] - tok0_nt1[(size_t) c]));
            if (inv_abs > 1e-5) {
                std::printf("FAIL [%s nt=%d]: token-0 invariance max_abs=%.3e\n", label, nt, inv_abs);
                ++bad;
            }
        }
    }

    // Also test direct native_gu_rows + native_down_rows when not sparse_down.
    if (!sparse_down) {
        std::vector<float> ff_buf((size_t) 4 * kNFf, 0.f);
        std::vector<float> out_dir((size_t) 4 * kNEmbd, 0.f);
        const void* act_p[4];
        float* ff_p[4];
        float* out_p[4];
        std::vector<uint8_t> hq_buf((size_t) 4 * f.h_bytes);
        const void* hq_p[4];
        for (int t = 0; t < 4; ++t) {
            act_p[t] = x.data() + (size_t) t * kNEmbd;
            ff_p[t] = ff_buf.data() + (size_t) t * kNFf;
            out_p[t] = out_dir.data() + (size_t) t * kNEmbd;
            hq_p[t] = hq_buf.data() + (size_t) t * f.h_bytes;
        }
        cpu::native_gu_rows(f, blob.data(), act_p, 4, ff_p, 0, kNFf);
        for (int t = 0; t < 4; ++t) cpu::native_quant_h(f, ff_p[t], hq_buf.data() + (size_t) t * f.h_bytes);
        cpu::native_down_rows(f, blob.data(), hq_p, 4, out_p, 0, kNEmbd);
        std::vector<float> ref_slice(ref_f32.begin(), ref_f32.begin() + (ptrdiff_t) ((size_t) 4 * kNEmbd));
        double ma = 0.0, mr = 0.0;
        measure_err(out_dir, ref_slice, ma, mr);
        const double dir_tol = d_type == kMxfp4 ? 5e-3 : 5e-4;
        if (mr > dir_tol || !std::isfinite(mr)) {
            std::printf("FAIL [%s direct]: max_abs=%.3e rel_l2=%.3e\n", label, ma, mr);
            ++bad;
        } else {
            std::printf("PASS [%s direct]: max_abs=%.3e rel_l2=%.3e\n", label, ma, mr);
        }
    }
    return bad;
}

}  // namespace

int main() {
    cpu::ExpertPool pool(4);
    int bad = 0;
    const int n40 = cpu::stq_pair_type_from_n(40);
    const int n44 = cpu::stq_pair_type_from_n(44);
    const int n48 = cpu::stq_pair_type_from_n(48);
    const int n48_w18 = cpu::kStqPairW18TypeBase + (48 - cpu::kStqPairW18MinN) / 2;
    bad += test_case(pool, "hybrid_n40_sparse", n40, kMxfp4, true, 1);
    bad += test_case(pool, "hybrid_n40_canon", n40, kMxfp4, false, 2);
    bad += test_case(pool, "hybrid_n44_sparse", n44, kMxfp4, true, 3);
    bad += test_case(pool, "hybrid_n48_w16_sparse", n48, kMxfp4, true, 4);
    bad += test_case(pool, "hybrid_n48_w18_sparse", n48_w18, kMxfp4, true, 5);
    bad += test_case(pool, "full_stq_n40", n40, n40, false, 6);
    bad += test_case(pool, "full_stq_n48_w16", n48, n48, false, 7);
    std::printf("mistral5_stq_hybrid_cpu_test: %d failures\n", bad);
    return bad == 0 ? 0 : 1;
}
