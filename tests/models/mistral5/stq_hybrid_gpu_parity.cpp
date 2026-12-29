// tests/models/mistral5/stq_hybrid_gpu_parity.cpp - GPU decode + prefill parity tests for Mistral 5 gateless
// Hybrid (STQ-PAIR1 W_up + MXFP4 W_down, sparse colmajor and canonical) and Full-STQ (STQ-PAIR1 W_up + W_down)
// experts against CPU ExpertPool and FP64 reference.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace mx = basalt::prefill::mxfp8;
namespace m5 = basalt::models::mistral5;

namespace {

constexpr int kMxfp4 = GGML_TYPE_MXFP4;
constexpr int kNEmbd = 768;
constexpr int kNFf = 4096;
constexpr int kNExp = 32;
constexpr int kUsed = 10;
constexpr float kCap = 16.0f;

constexpr float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#define CK(call)                                                                                   \
    do {                                                                                           \
        const cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                                   \
            std::printf("CUDA error %s at %d: %s\n", #call, __LINE__, cudaGetErrorString(_e));     \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

void fill_random_blob(const cpu::NativeFmt& f, uint64_t seed, uint8_t* dst) {
    std::memset(dst, 0, f.bytes);
    std::mt19937 rng((uint32_t) seed);
    std::uniform_int_distribution<uint32_t> u32(0, 0xffffffffu);
    std::uniform_real_distribution<float> scale_d(0.05f, 0.25f);
    std::uniform_int_distribution<int> sgn_d(0, 1);
    const size_t body = f.bytes - f.tail;
    for (size_t i = 0; i + 4 <= body; i += 4) {
        const uint32_t v = u32(rng);
        std::memcpy(dst + i, &v, 4);
    }
    if (f.d_type == kMxfp4) {
        std::uniform_int_distribution<int> exp_d(120, 126);
        uint8_t* dn = dst + f.down_off;
        const size_t nblk = (size_t) f.n_embd * (size_t) (f.n_ff / 32);
        for (size_t b = 0; b < nblk; ++b) dn[b * 17] = (uint8_t) exp_d(rng);
    }
    auto* vec = reinterpret_cast<uint16_t*>(dst + f.bytes - f.tail);
    for (size_t i = 0; i < f.tail / 2; ++i)
        vec[i] = bk::f16_from_f32((sgn_d(rng) ? 1.f : -1.f) * scale_d(rng));
}

void ref_one_expert_f64(const cpu::NativeFmt& f, const uint8_t* blob, const float* x, float* out) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const auto* vec = reinterpret_cast<const uint16_t*>(blob + f.bytes - f.tail);
    std::vector<float> u((size_t) nf);
    cpu::stq_dense_ref_f64(f.gu_type, blob + f.up_off, vec, vec + ne, ne, nf, x, ne, 1, u.data(), nf);
    std::vector<float> h((size_t) nf);
    for (int i = 0; i < nf; ++i) {
        const double uv = (double) u[(size_t) i];
        const double v = uv <= 0.0 ? 0.0 : (double) f.relu2_cap * std::tanh(uv / (double) f.relu2_cap);
        h[(size_t) i] = (float) (v * v);
    }
    if (cpu::stq_pair_supported(f.d_type)) {
        const uint16_t* suh_d = vec + ne + nf;
        const uint16_t* svh_d = suh_d + nf;
        cpu::stq_dense_ref_f64(f.d_type, blob + f.down_off, suh_d, svh_d, nf, ne, h.data(), nf, 1, out, ne);
        return;
    }
    const int nb = nf / 32;
    for (int r = 0; r < ne; ++r) {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = blob + f.down_off + ((size_t) r * (size_t) nb + (size_t) b) * 17u;
            const uint8_t e = blk[0];
            const double d = e == 0 ? 0.0 : std::ldexp(1.0, (int) e - 127) * 0.5;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blk[1 + j];
                acc += (double) (2.0f * kE2M1[byte & 0x0f]) * d * (double) h[(size_t) (32 * b + j)];
                acc += (double) (2.0f * kE2M1[byte >> 4]) * d * (double) h[(size_t) (32 * b + 16 + j)];
            }
        }
        out[r] = (float) acc;
    }
}

void measure_err(const std::vector<float>& a, const std::vector<float>& b, double& max_abs, double& rel_l2) {
    max_abs = 0.0;
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        max_abs = std::max(max_abs, d);
        d2 += d * d;
        r2 += (double) b[i] * (double) b[i];
    }
    rel_l2 = std::sqrt(d2 / std::max(r2, 1e-30));
}

int test_decode_and_prefill(cpu::ExpertPool& pool, const char* label, int gu_type, int d_type, bool sparse_down,
                            uint64_t seed) {
    cpu::NativeFmt f{};
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, kNEmbd, kNFf, f, err)) {
        std::printf("FAIL [%s]: native_fmt: %s\n", label, err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, kCap);
    bk::NativeExpertLayout L = bk::native_expert_layout(gu_type, d_type, kNEmbd, kNFf);
    bk::native_expert_gateless(L, kCap);
    if (L.bytes != f.bytes || L.down_off != f.down_off) {
        std::printf("FAIL [%s]: layout mismatch CPU (%zu, %zu) vs GPU (%zu, %zu)\n", label, f.bytes, f.down_off,
                    L.bytes, L.down_off);
        return 1;
    }

    const size_t stride = (f.bytes + 255u) & ~(size_t) 255u;
    std::vector<uint8_t> h_blobs((size_t) kNExp * stride, 0);
    for (int e = 0; e < kNExp; ++e) fill_random_blob(f, seed * 100 + (uint64_t) e, h_blobs.data() + (size_t) e * stride);

    constexpr int kRows = 4;
    constexpr int kPairs = kRows * kUsed;
    std::mt19937 rng((uint32_t) (seed * 777 + 3));
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::uniform_int_distribution<int> ed(0, kNExp - 1);
    std::vector<float> h_x((size_t) kRows * kNEmbd);
    for (float& v : h_x) v = nd(rng);
    std::vector<int32_t> h_ids((size_t) kPairs);
    for (int r = 0; r < kRows; ++r) {
        std::vector<int> perm(kNExp);
        for (int e = 0; e < kNExp; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < kUsed; ++s) h_ids[(size_t) r * kUsed + s] = perm[s];
    }

    // FP64 reference before permuting W_down.
    std::vector<float> ref_out((size_t) kPairs * kNEmbd, 0.f);
    for (int p = 0; p < kPairs; ++p) {
        const int r = p / kUsed, e = h_ids[(size_t) p];
        ref_one_expert_f64(f, h_blobs.data() + (size_t) e * stride, h_x.data() + (size_t) r * kNEmbd,
                           ref_out.data() + (size_t) p * kNEmbd);
    }

    if (sparse_down) {
        for (int e = 0; e < kNExp; ++e)
            cpu::mxfp4_permute_down_colmajor(h_blobs.data() + (size_t) e * stride + f.down_off, kNEmbd, kNFf);
        f.sparse_down = true;
        L.colmajor_down = true;
    }

    // CPU pool reference
    std::vector<float> cpu_out((size_t) kPairs * kNEmbd, 0.f);
    for (int p = 0; p < kPairs; ++p) {
        const int r = p / kUsed, e = h_ids[(size_t) p];
        cpu::ExpertJobMulti j{};
        j.blob = h_blobs.data() + (size_t) e * stride;
        j.nt = 1;
        j.nact[0] = h_x.data() + (size_t) r * kNEmbd;
        j.out[0] = cpu_out.data() + (size_t) p * kNEmbd;
        pool.start_split_multi_native(f, &j, 1);
        pool.finish_split_multi_native();
    }

    // Upload blobs & tables to GPU
    uint8_t* d_blobs = nullptr;
    unsigned long long* d_up_tab = nullptr;
    unsigned long long* d_dn_tab = nullptr;
    float* d_x = nullptr;
    int32_t* d_ids = nullptr;
    float* d_out = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    void* d_scr = nullptr;
    CK(cudaMalloc(&d_blobs, h_blobs.size() + 4096));
    CK(cudaMemset(d_blobs + h_blobs.size(), 0, 4096));
    CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> up_tab(kNExp), dn_tab(kNExp);
    for (int e = 0; e < kNExp; ++e) {
        up_tab[(size_t) e] = (unsigned long long) (d_blobs + (size_t) e * stride);
        dn_tab[(size_t) e] = (unsigned long long) (d_blobs + (size_t) e * stride + L.down_off);
    }
    CK(cudaMalloc(&d_up_tab, up_tab.size() * 8));
    CK(cudaMalloc(&d_dn_tab, dn_tab.size() * 8));
    CK(cudaMemcpy(d_up_tab, up_tab.data(), up_tab.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn_tab, dn_tab.data(), dn_tab.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ids, h_ids.size() * 4));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, (size_t) kPairs * kNEmbd * 4));
    CK(cudaMalloc(&d_ptr, (size_t) kPairs * 8));
    CK(cudaMalloc(&d_start, (size_t) (kPairs + 2) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) kPairs * 4));
    CK(cudaMalloc(&d_tok, (size_t) kPairs * 4));
    const size_t scr_b = bk::native_expert_scratch_bytes(L, kPairs);
    CK(cudaMalloc(&d_scr, scr_b));

    // 1. GPU decode (kRows = 4)
    CK(cudaMemset(d_out, 0, (size_t) kPairs * kNEmbd * 4));
    bk::moe_plan(d_ids, kRows, kUsed, kNExp, d_up_tab, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr);
    bk::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, std::min(kPairs, kNExp), kPairs, d_x, d_scr, d_out,
                              nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> gpu_dec((size_t) kPairs * kNEmbd);
    CK(cudaMemcpy(gpu_dec.data(), d_out, gpu_dec.size() * 4, cudaMemcpyDeviceToHost));

    // Also run rows = 1 to verify batch/position invariance of row 0!
    std::vector<float> gpu_dec1((size_t) kUsed * kNEmbd);
    CK(cudaMemset(d_out, 0, (size_t) kUsed * kNEmbd * 4));
    bk::moe_plan(d_ids, 1, kUsed, kNExp, d_up_tab, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr);
    bk::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, kUsed, kUsed, d_x, d_scr, d_out, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(gpu_dec1.data(), d_out, gpu_dec1.size() * 4, cudaMemcpyDeviceToHost));

    // 2. GPU prefill (mistral5::expert_products)
    m5::Geometry g{};
    g.n_expert = kNExp;
    g.n_used = kUsed;
    g.n_latent = kNEmbd;
    g.n_ff_exp = kNFf;
    g.clamp = kCap;
    m5::ExpertBufs eb{};
    void* d_xq_lat = nullptr;
    uint8_t* d_stq_mx8 = nullptr;
    const size_t stq_mx8_b = 16u * std::max(bk::exl3_mxfp8_mat_bytes(kNEmbd, kNFf), bk::exl3_mxfp8_mat_bytes(kNFf, kNEmbd));
    CK(cudaMalloc(&eb.sort_scr, bk::moe_sort_scratch(kPairs, kNExp)));
    CK(cudaMalloc(&eb.bounds, (size_t) (kNExp + 1) * 4));
    CK(cudaMalloc(&eb.tok, (size_t) kPairs * 4));
    CK(cudaMalloc(&eb.dst, (size_t) kPairs * 4));
    CK(cudaMalloc(&eb.blk, (size_t) (kNExp + 1) * 4));
    CK(cudaMalloc(&eb.xq_h, mx::act_bytes(kPairs, kNFf)));
    CK(cudaMalloc(&d_xq_lat, mx::act_bytes(kRows, kNEmbd)));
    CK(cudaMalloc(&d_stq_mx8, stq_mx8_b));
    CK(cudaMemset(d_out, 0, (size_t) kPairs * kNEmbd * 4));
    mx::quantize_tokens(d_x, kRows, kNEmbd, kNEmbd, d_xq_lat, nullptr);
    m5::expert_products(g, eb, d_up_tab, d_dn_tab, d_xq_lat, kRows, d_ids, kRows, kPairs, d_out, nullptr, sparse_down,
                        false, nullptr, gu_type, d_type, d_stq_mx8, stq_mx8_b);
    CK(cudaDeviceSynchronize());
    std::vector<float> gpu_pf((size_t) kPairs * kNEmbd);
    CK(cudaMemcpy(gpu_pf.data(), d_out, gpu_pf.size() * 4, cudaMemcpyDeviceToHost));

    int bad = 0;
    double ma_ref = 0, rl_ref = 0, ma_cpu = 0, rl_cpu = 0, ma_inv = 0, rl_inv = 0, ma_pf = 0, rl_pf = 0;
    measure_err(gpu_dec, ref_out, ma_ref, rl_ref);
    measure_err(gpu_dec, cpu_out, ma_cpu, rl_cpu);
    std::vector<float> gpu_dec_row0(gpu_dec.begin(), gpu_dec.begin() + (ptrdiff_t) ((size_t) kUsed * kNEmbd));
    measure_err(gpu_dec_row0, gpu_dec1, ma_inv, rl_inv);
    measure_err(gpu_pf, ref_out, ma_pf, rl_pf);

    // Decode uses q8_1 activations on MXFP4 down (~5e-3 rel L2 vs FP64) and FP16 split on STQ (~1e-3);
    // Prefill uses E4M3 MXFP8 activations + weights (~3e-2 rel L2 vs FP64).
    const double dec_tol = d_type == kMxfp4 ? 1.5e-2 : 2e-3;
    const double pf_tol = 6e-2;
    if (rl_ref > dec_tol || rl_cpu > dec_tol || ma_inv > 1e-5 || rl_pf > pf_tol ||
        !std::isfinite(rl_ref) || !std::isfinite(rl_pf)) {
        std::printf("FAIL [%s]: dec_vs_ref=%.3e(max %.3e) dec_vs_cpu=%.3e inv=%.3e pf_vs_ref=%.3e(max %.3e)\n",
                    label, rl_ref, ma_ref, rl_cpu, ma_inv, rl_pf, ma_pf);
        ++bad;
    } else {
        std::printf("PASS [%s]: dec_vs_ref=%.3e(max %.3e) dec_vs_cpu=%.3e inv=%.3e pf_vs_ref=%.3e(max %.3e)\n",
                    label, rl_ref, ma_ref, rl_cpu, ma_inv, rl_pf, ma_pf);
    }

    for (void* p : {(void*) d_blobs, (void*) d_up_tab, (void*) d_dn_tab, (void*) d_x, (void*) d_ids, (void*) d_out,
                    (void*) d_ptr, (void*) d_start, (void*) d_ng, (void*) d_dst, (void*) d_tok, d_scr, eb.sort_scr,
                    (void*) eb.bounds, (void*) eb.tok, (void*) eb.dst, (void*) eb.blk, eb.xq_h, d_xq_lat,
                    (void*) d_stq_mx8})
        cudaFree(p);
    return bad;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("stq_hybrid_gpu_parity: no CUDA device, skipping\n");
        return 77;
    }
    cpu::ExpertPool pool(4);
    int bad = 0;
    const int n40 = cpu::stq_pair_type_from_n(40);
    const int n44 = cpu::stq_pair_type_from_n(44);
    const int n48 = cpu::stq_pair_type_from_n(48);
    const int n48_w18 = cpu::kStqPairW18TypeBase + (48 - cpu::kStqPairW18MinN) / 2;
    bad += test_decode_and_prefill(pool, "hybrid_n40_sparse", n40, kMxfp4, true, 1);
    bad += test_decode_and_prefill(pool, "hybrid_n40_canon", n40, kMxfp4, false, 2);
    bad += test_decode_and_prefill(pool, "hybrid_n44_sparse", n44, kMxfp4, true, 3);
    bad += test_decode_and_prefill(pool, "hybrid_n48_w16_sparse", n48, kMxfp4, true, 4);
    bad += test_decode_and_prefill(pool, "hybrid_n48_w18_sparse", n48_w18, kMxfp4, true, 5);
    bad += test_decode_and_prefill(pool, "full_stq_n40", n40, n40, false, 6);
    bad += test_decode_and_prefill(pool, "full_stq_n48_w16", n48, n48, false, 7);
    std::printf("stq_hybrid_gpu_parity: %d failures\n", bad);
    return bad == 0 ? 0 : 1;
}
