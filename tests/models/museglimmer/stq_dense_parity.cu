// tests/models/museglimmer/stq_dense_parity.cu - GPU parity and microbenchmark for Muse Glimmer's dense STQ-Trellis
// (PAIR1) decode kernels:
//   - all 21 even rates n = 24..64 against double-precision CPU reference and SIMD CPU reference
//   - all 5 Muse Glimmer geometries (8704x6656, 6656x4096, 19968x6656, 6656x19968, 4096x6656) at n = 40, 48, 56, 64, and the
//     block drafter's own (1664x6656, 2048x6656, 6144x6656, 6656x6656)
//   - bitwise row identity across T = 1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64 and neighbor row perturbations
//   - SwiGLU epilogue (BF16 + FP32) and full fused MLP (gate+up+SwiGLU+down) parity and T-invariance
//   - mixed-rate fused MLP (the -v2 packs' gate/up/down rates): dual vs fallback gate+up launches, FP64 parity, T-invariance
//   - CUDA graph capture and replay bitwise identity
//   - what is fused around the products against the kernels it stands for: the attention's preparation, merge and gate, the norms
//   - optional --bench microbenchmark comparing STQ decode GB/s and us/call against NVFP4 wgemm
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace cpu = basalt::kernels::cpu;
namespace wg = basalt::kernels::wgemm;
namespace nvfp4p = basalt::kernels::nvfp4p;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct HostStqMat {
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh, svh;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    uint8_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;

    void fill_random(int64_t r, int64_t k, int n, uint32_t seed) {
        rows = r;
        K = k;
        rate_n = n;
        std::mt19937 rng(seed);
        const size_t tbytes = (size_t) rows * (size_t) K * (size_t) rate_n / 128u;
        trellis.resize(tbytes);
        for (size_t i = 0; i < tbytes; i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, std::min<size_t>(4, tbytes - i));
        }
        std::uniform_real_distribution<float> sd(0.25f, 1.5f);
        suh.resize((size_t) K);
        svh.resize((size_t) rows);
        for (int64_t i = 0; i < K; ++i) {
            const float v = (rng() & 1 ? 1.f : -1.f) * sd(rng);
            suh[(size_t) i] = basalt::kernels::f16_from_f32(v);
        }
        for (int64_t i = 0; i < rows; ++i) {
            const float v = (rng() & 1 ? 1.f : -1.f) * sd(rng);
            svh[(size_t) i] = basalt::kernels::f16_from_f32(v);
        }
    }

    void upload() {
        need_cuda(cudaMalloc(&d_trellis, trellis.size()), "malloc trellis");
        need_cuda(cudaMalloc(&d_suh, suh.size() * 2), "malloc suh");
        need_cuda(cudaMalloc(&d_svh, svh.size() * 2), "malloc svh");
        need_cuda(cudaMemcpy(d_trellis, trellis.data(), trellis.size(), cudaMemcpyHostToDevice), "copy trellis");
        need_cuda(cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice), "copy suh");
        need_cuda(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "copy svh");
    }

    mg::StqDenseMat dev() const { return {d_trellis, d_suh, d_svh, rows, K, rate_n}; }

    ~HostStqMat() {
        if (d_trellis) cudaFree(d_trellis);
        if (d_suh) cudaFree(d_suh);
        if (d_svh) cudaFree(d_svh);
    }
};

struct ErrorStats {
    double agg_rel = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrorStats compare_vecs(const float* got, const float* ref, size_t n) {
    double sum_e2 = 0.0, sum_r2 = 0.0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        const double d = std::fabs(g - r);
        sum_e2 += d * d;
        sum_r2 += r * r;
        max_abs = std::max(max_abs, d);
        if (std::fabs(r) > 1e-2) max_rel = std::max(max_rel, d / std::fabs(r));
    }
    return {sum_r2 > 0.0 ? std::sqrt(sum_e2 / sum_r2) : 0.0, max_abs, max_rel};
}

std::vector<float> make_inputs(int T, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& x, std::vector<float>& rounded) {
    std::vector<uint16_t> out(x.size());
    rounded.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(x[i]);
        out[i] = __bfloat16_as_ushort(b);
        rounded[i] = __bfloat162float(b);
    }
    return out;
}

void test_all_rates(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int rows = 256, K = 256, T = 4;
    const int type_base = cpu::kStqPairTypeBase;
    const std::vector<float> x = make_inputs(T, K, 101);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) T * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::vector<float> y_gpu((size_t) T * rows), y_f64((size_t) T * rows), y_cpu((size_t) T * rows);
    double worst_f64 = 0.0, worst_cpu = 0.0;
    for (int n = 24; n <= 64; n += 2) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (200 + n));
        m.upload();
        mg::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");
        const int tid = type_base + (n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T, y_f64.data(), rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T,
                                y_cpu.data(), rows);
        const ErrorStats e64 = compare_vecs(y_gpu.data(), y_f64.data(), y_gpu.size());
        const ErrorStats ec = compare_vecs(y_gpu.data(), y_cpu.data(), y_gpu.size());
        worst_f64 = std::max(worst_f64, e64.agg_rel);
        worst_cpu = std::max(worst_cpu, ec.agg_rel);
        if (e64.agg_rel >= 1.0e-3 || ec.agg_rel >= 1.2e-3) {
            std::printf("  rate n=%d: agg_rel vs f64=%.3e, vs cpu=%.3e (max_abs=%.3e)\n", n, e64.agg_rel, ec.agg_rel, e64.max_abs);
        }
    }
    check(worst_f64 < 1.0e-3 && worst_cpu < 1.2e-3,
          "all 21 PAIR1 rates (24..64) match CPU f64 (worst=" + std::to_string(worst_f64) + ") and CPU SIMD (worst=" +
              std::to_string(worst_cpu) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_geometries_and_t_identity(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    struct Geo {
        const char* name;
        int64_t rows, K;
        int rate_n;
    };
    const Geo geos[] = {
        {"attn_qgkv 8704x6656 n=56", 8704, 6656, 56},
        {"attn_o    6656x4096 n=48", 6656, 4096, 48},
        {"ffn_gate  19968x6656 n=40", 19968, 6656, 40},
        {"ffn_down  6656x19968 n=48", 6656, 19968, 48},
        {"q_only    4096x6656 n=64", 4096, 6656, 64},
        {"draft_qkv 6144x6656 n=48", 6144, 6656, 48},
        {"draft_kv  2048x6656 n=48", 2048, 6656, 48},
        {"draft_conv 1664x6656 n=48", 1664, 6656, 48},
        {"draft_fc  6656x6656 n=48", 6656, 6656, 48},
    };
    const int Ts[] = {1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64};

    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (1000 + gi * 17));
        m.upload();

        const std::vector<float> x64 = make_inputs(64, g.K, (uint32_t) (2000 + gi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

        uint16_t* d_x16 = nullptr;
        float* d_y = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
        need_cuda(cudaMalloc(&d_y, (size_t) 64 * (size_t) g.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

        // Reference on T = 2 rows against CPU f64 + CPU SIMD (covering K = 19968 too!).
        std::vector<float> y_t2((size_t) 2 * (size_t) g.rows);
        std::vector<float> y_f64((size_t) 2 * (size_t) g.rows), y_cpu((size_t) 2 * (size_t) g.rows);
        mg::stq_dense_gemm(m.dev(), d_x16, true, d_y, g.rows, 2, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync t2");
        need_cuda(cudaMemcpy(y_t2.data(), d_y, y_t2.size() * 4, cudaMemcpyDeviceToHost), "copy t2");
        const int tid = cpu::kStqPairTypeBase + (g.rate_n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows, x64_bf.data(),
                               (int) g.K, 2, y_f64.data(), (int) g.rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows,
                                x64_bf.data(), (int) g.K, 2, y_cpu.data(), (int) g.rows);
        const ErrorStats e64 = compare_vecs(y_t2.data(), y_f64.data(), y_t2.size());
        const ErrorStats ec = compare_vecs(y_t2.data(), y_cpu.data(), y_t2.size());
        check(e64.agg_rel < 1.0e-3 && ec.agg_rel < 1.2e-3,
              std::string(g.name) + ": vs f64 agg_rel=" + std::to_string(e64.agg_rel) +
                  " max_rel=" + std::to_string(e64.max_rel) + " vs cpu agg_rel=" + std::to_string(ec.agg_rel));

        // Reference solo row for EVERY position 0..63 via T = 1.
        std::vector<float> solo_all((size_t) 64 * (size_t) g.rows);
        for (int t = 0; t < 64; ++t) {
            mg::stq_dense_gemm(m.dev(), d_x16 + (size_t) t * (size_t) g.K, true, d_y, g.rows, 1, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync solo");
            need_cuda(cudaMemcpy(solo_all.data() + (size_t) t * (size_t) g.rows, d_y, (size_t) g.rows * 4,
                                 cudaMemcpyDeviceToHost),
                      "copy solo");
        }

        bool all_bits_match = true;
        int first_bad_T = 0;
        for (int T : Ts) {
            std::vector<float> yT((size_t) T * (size_t) g.rows);
            mg::stq_dense_gemm(m.dev(), d_x16, true, d_y, g.rows, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync T");
            need_cuda(cudaMemcpy(yT.data(), d_y, yT.size() * 4, cudaMemcpyDeviceToHost), "copy T");
            if (std::memcmp(yT.data(), solo_all.data(), yT.size() * 4) != 0) {
                all_bits_match = false;
                if (!first_bad_T) first_bad_T = T;
            }
        }
        check(all_bits_match, std::string(g.name) + ": bitwise row identity across T=1..64" +
                                  (first_bad_T ? " (first diff at T=" + std::to_string(first_bad_T) + ")" : ""));

        cudaFree(d_x16);
        cudaFree(d_y);
    }
}

// A full decode window has kernels of its own on the model's shapes, one a rate: each against the same rows as two windows of 8,
// launched as the engine does, each kernel while the one before it ends.
void test_full_window(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int T = 16;
    constexpr int64_t E = 6656, F = 19968, QGKV = 8704, QD = 4096;
    std::mt19937 rng(8100);
    std::vector<uint32_t> words((size_t) (F / 32) * (size_t) (E / 16) * 64);   // any bits are a trellis, at any rate
    for (uint32_t& w : words) w = rng();
    std::normal_distribution<float> nd(1.f, 0.1f);
    std::vector<__half> scales((size_t) F);
    for (__half& h : scales) h = __float2half(nd(rng));
    std::vector<float> rounded;
    const std::vector<uint16_t> x = to_bf16(make_inputs(T, F, 8101), rounded);
    uint8_t* d_w = nullptr;
    uint16_t *d_s = nullptr, *d_x = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_w, words.size() * 4), "malloc words");
    need_cuda(cudaMalloc(&d_s, scales.size() * 2), "malloc scales");
    need_cuda(cudaMalloc(&d_x, x.size() * 2), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) T * F * 4), "malloc y");
    need_cuda(cudaMemcpy(d_w, words.data(), words.size() * 4, cudaMemcpyHostToDevice), "copy words");
    need_cuda(cudaMemcpy(d_s, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice), "copy scales");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "copy x");
    const auto mat = [&](int64_t rows, int64_t K, int n) { return mg::StqDenseMat{d_w, d_s, d_s, rows, K, n}; };
    // go(first row, rows): that many rows' outputs, `width` each, into d_y
    const auto same = [&](int64_t width, const auto& go) {
        const basalt::kernels::PdlScope overlap(true);
        std::vector<float> whole((size_t) (T * width)), halves(whole.size());
        for (int again = 0; again < 3; ++again) go(0, T);
        need_cuda(cudaStreamSynchronize(st), "sync window");
        need_cuda(cudaMemcpy(whole.data(), d_y, whole.size() * 4, cudaMemcpyDeviceToHost), "copy window");
        for (int r = 0; r < T; r += T / 2) {
            go(r, T / 2);
            need_cuda(cudaStreamSynchronize(st), "sync half");
            need_cuda(cudaMemcpy(halves.data() + (size_t) (r * width), d_y, halves.size() * 2, cudaMemcpyDeviceToHost), "copy half");
        }
        const auto sound = [](float v) { return std::isfinite(v) && v != 0.f; };
        return std::memcmp(whole.data(), halves.data(), whole.size() * 4) == 0 && std::all_of(whole.begin(), whole.end(), sound);
    };
    struct Shape {
        const char* name;
        int64_t rows, K;
        int first;
    };
    for (const Shape& g : {Shape{"attn_qgkv", QGKV, E, 52}, Shape{"attn_o", E, QD, 40}, Shape{"draft_qkv", 6144, E, 40},
                           Shape{"draft_kv", 2048, E, 40}, Shape{"draft_conv", 1664, E, 40}, Shape{"draft_fc", E, E, 40}}) {
        std::string bad;
        for (int n = g.first; n <= 60; n += 2) {
            const mg::StqDenseMat m = mat(g.rows, g.K, n);
            if (!same(g.rows, [&](int r, int rows) { mg::stq_dense_gemm(m, d_x + (size_t) r * g.K, true, d_y, g.rows, rows, sc, st); }))
                bad += " " + std::to_string(n);
        }
        check(bad.empty(), std::string(g.name) + ": 16 rows bit-identical to 8 and 8 at n=" + std::to_string(g.first) + "..60" + (bad.empty() ? "" : ", not at" + bad));
    }
    std::string bad;
    int n_down = 40;   // each rate of `down` in turn
    for (int ng = 40; ng <= 54; ng += 2)
        for (int nu = ng; nu <= 56; nu += 2, n_down = n_down == 58 ? 40 : n_down + 2) {
            const mg::StqDenseMat gate = mat(F, E, ng), up = mat(F, E, nu), down = mat(E, F, n_down);
            if (!same(E, [&](int r, int rows) { mg::stq_dense_mlp(gate, up, down, d_x + (size_t) r * E, true, d_y, E, rows, sc, st); }))
                bad += " " + std::to_string(ng) + "/" + std::to_string(nu) + "/" + std::to_string(n_down);
        }
    check(bad.empty(), "feed-forward: 16 rows bit-identical to 8 and 8 at n=40..54 / n..56 / 40..58" + (bad.empty() ? std::string() : ", not at" + bad));
    for (void* p : {(void*) d_w, (void*) d_s, (void*) d_x, (void*) d_y}) cudaFree(p);
}

void test_swiglu_mlp_and_graph(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 512, F = 1024;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 3001);
    mup.fill_random(F, E, 48, 3002);
    mdown.fill_random(E, F, 40, 3003);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x64 = make_inputs(64, E, 3100);
    std::vector<float> x64_bf;
    const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

    uint16_t *d_x16 = nullptr, *d_act_h = nullptr;
    float *d_yf = nullptr, *d_ym = nullptr;
    need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
    need_cuda(cudaMalloc(&d_act_h, (size_t) 64 * F * 2), "malloc act_h");
    need_cuda(cudaMalloc(&d_yf, (size_t) 64 * F * 4), "malloc yf");
    need_cuda(cudaMalloc(&d_ym, (size_t) 64 * E * 4), "malloc ym");
    need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

    // SwiGLU parity (T = 4) vs FP64 reference.
    mg::stq_dense_swiglu(mgate.dev(), mup.dev(), d_x16, true, d_act_h, d_yf, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync swiglu");
    std::vector<float> h_gpu(4 * F), g_ref(4 * F), u_ref(4 * F), h_ref(4 * F);
    std::vector<uint16_t> h_bf16(4 * F);
    need_cuda(cudaMemcpy(h_gpu.data(), d_yf, h_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy h_gpu");
    need_cuda(cudaMemcpy(h_bf16.data(), d_act_h, h_bf16.size() * 2, cudaMemcpyDeviceToHost), "copy h_bf16");
    const int tid48 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tid40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    cpu::stq_dense_ref_f64(tid48, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4, g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid48, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4, u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    const ErrorStats es = compare_vecs(h_gpu.data(), h_ref.data(), h_ref.size());
    bool bf_ok = true;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_bf16[i] != __bfloat16_as_ushort(__float2bfloat16_rn(h_gpu[i]))) { bf_ok = false; break; }
    }
    check(es.agg_rel < 1.0e-3 && bf_ok, "stq_dense_swiglu parity vs f64 (agg_rel=" + std::to_string(es.agg_rel) + ") & exact BF16 pack");

    // Full fused MLP parity + T-invariance across T = 1, 4, 16, 64.
    std::vector<float> mlp_ref(4 * E);
    cpu::stq_dense_ref_f64(tid40, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4, mlp_ref.data(), E);
    mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp4");
    std::vector<float> mlp4(4 * E);
    need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "copy mlp4");
    const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
    check(em.agg_rel < 1.5e-3, "stq_dense_mlp fused parity vs f64 (agg_rel=" + std::to_string(em.agg_rel) + ")");

    // Compare row 0..3 across T = 1, 16, 64.
    std::vector<float> mlp1(E), mlp16(16 * E), mlp64(64 * E);
    mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 1, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp1");
    need_cuda(cudaMemcpy(mlp1.data(), d_ym, E * 4, cudaMemcpyDeviceToHost), "copy mlp1");
    mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp16");
    need_cuda(cudaMemcpy(mlp16.data(), d_ym, 16 * E * 4, cudaMemcpyDeviceToHost), "copy mlp16");
    mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 64, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp64");
    need_cuda(cudaMemcpy(mlp64.data(), d_ym, 64 * E * 4, cudaMemcpyDeviceToHost), "copy mlp64");
    const bool mlp_t_eq = std::memcmp(mlp1.data(), mlp4.data(), E * 4) == 0 &&
                          std::memcmp(mlp4.data(), mlp16.data(), 4 * E * 4) == 0 &&
                          std::memcmp(mlp16.data(), mlp64.data(), 16 * E * 4) == 0;
    check(mlp_t_eq, "stq_dense_mlp bitwise row identity across T=1, 4, 16, 64");

    // CUDA Graph capture + replay must match direct launch bit-for-bit.
    mg::stq_dense_prepare_device();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    need_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
    need_cuda(cudaStreamEndCapture(st, &graph), "end capture");
    need_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    need_cuda(cudaMemsetAsync(d_ym, 0, 16 * E * 4, st), "zero ym");
    need_cuda(cudaGraphLaunch(exec, st), "graph launch");
    need_cuda(cudaStreamSynchronize(st), "sync graph");
    std::vector<float> mlp16_gr(16 * E);
    need_cuda(cudaMemcpy(mlp16_gr.data(), d_ym, 16 * E * 4, cudaMemcpyDeviceToHost), "copy graph");
    check(std::memcmp(mlp16_gr.data(), mlp16.data(), 16 * E * 4) == 0, "CUDA graph capture & replay bit-identical");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    cudaFree(d_x16);
    cudaFree(d_act_h);
    cudaFree(d_yf);
    cudaFree(d_ym);
}

// Mixed-rate fused MLP (the -v2 packs' gate/up/down rates): a same-bucket pair runs the dual gate+up launch, an
// across-bucket pair the fallback's one launch per matrix; both against the FP64 reference and across T.
void test_mixed_rate_mlp(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 512, F = 1024;
    struct Mixed {
        const char* name;
        int gate_n, up_n, down_n;
    };
    const Mixed mixed[] = {
        {"mixed 54/60/60", 54, 60, 60},   // one Dyn bucket: dual gate+up, static down 60
        {"mixed 40/48/54", 40, 48, 54},   // across buckets: separate gate/up launches, static down 54
    };
    const int Ts[] = {1, 4, 16, 32, 64};
    for (size_t mi = 0; mi < sizeof(mixed) / sizeof(mixed[0]); ++mi) {
        const Mixed& mx = mixed[mi];
        HostStqMat mgate, mup, mdown;
        mgate.fill_random(F, E, mx.gate_n, (uint32_t) (4000 + 3 * mi));
        mup.fill_random(F, E, mx.up_n, (uint32_t) (4001 + 3 * mi));
        mdown.fill_random(E, F, mx.down_n, (uint32_t) (4002 + 3 * mi));
        mgate.upload();
        mup.upload();
        mdown.upload();

        const std::vector<float> x64 = make_inputs(64, E, (uint32_t) (4100 + mi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

        uint16_t* d_x16 = nullptr;
        float* d_ym = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
        need_cuda(cudaMalloc(&d_ym, (size_t) 64 * E * 4), "malloc ym");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

        // FP64 reference at T = 4: gate and up at their own rates, SwiGLU in f64, down from the f64 activations.
        std::vector<float> g_ref(4 * F), u_ref(4 * F), h_ref(4 * F), mlp_ref(4 * E);
        const int tg = cpu::kStqPairTypeBase + (mx.gate_n - 24) / 2;
        const int tu = cpu::kStqPairTypeBase + (mx.up_n - 24) / 2;
        const int td = cpu::kStqPairTypeBase + (mx.down_n - 24) / 2;
        cpu::stq_dense_ref_f64(tg, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4,
                               g_ref.data(), F);
        cpu::stq_dense_ref_f64(tu, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4,
                               u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        cpu::stq_dense_ref_f64(td, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4,
                               mlp_ref.data(), E);

        std::vector<float> mlp4(4 * E);
        mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync mixed mlp4");
        need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "copy mixed mlp4");
        const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
        check(em.agg_rel < 1.5e-3, std::string(mx.name) + ": stq_dense_mlp parity vs f64 (agg_rel=" +
                                     std::to_string(em.agg_rel) + ")");

        // Bitwise row identity across T = 1, 4, 16, 32, 64: row t of a larger T equals row t of the smaller ones.
        std::vector<float> prev;
        bool t_eq = true;
        for (int T : Ts) {
            std::vector<float> yT((size_t) T * E);
            mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed T");
            need_cuda(cudaMemcpy(yT.data(), d_ym, yT.size() * 4, cudaMemcpyDeviceToHost), "copy mixed T");
            if (!prev.empty() && std::memcmp(prev.data(), yT.data(), prev.size() * 4) != 0) t_eq = false;
            prev.swap(yT);
        }
        check(t_eq, std::string(mx.name) + ": stq_dense_mlp bitwise row identity across T=1, 4, 16, 32, 64");

        cudaFree(d_x16);
        cudaFree(d_ym);
    }
}

// Isolated regression test for fused attn_merge + stq_in(attn_o) + stq_dense_gemm_prepped, including multi-chunk
// attn_rows (stq_r0 / stq_T) at T = 33 > kRows (16) and exact 32-bit row identity across T = 1, 16, 33.
void test_attn_merge_stq_fusion(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int H = 8, KV = 2, HD = mg::kHeadDim, qd = H * HD, E = 512, T_MAX = 33, CAP = 128;
    HostStqMat mo;
    mo.fill_random(E, qd, 48, 5001);
    mo.upload();

    std::mt19937 rng(5100);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) T_MAX * qd), gate((size_t) T_MAX * qd);
    for (float& v : q) v = nd(rng) * 0.25f;
    for (float& v : gate) v = nd(rng);
    std::vector<__half> kc((size_t) CAP * KV * HD), vc((size_t) CAP * KV * HD);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = __float2half_rn(nd(rng));
        vc[i] = __float2half_rn(nd(rng));
    }
    std::vector<int32_t> pos(T_MAX);
    for (int t = 0; t < T_MAX; ++t) pos[t] = 32 + t;

    float *d_q = nullptr, *d_gate = nullptr, *d_scr = nullptr, *d_y = nullptr;
    uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_act = nullptr;
    int32_t* d_pos = nullptr;
    const size_t scr_bytes = mg::attn_scratch_floats(mg::kRows, H, HD) * sizeof(float);
    need_cuda(cudaMalloc(&d_q, q.size() * 4), "attn_stq q");
    need_cuda(cudaMalloc(&d_gate, gate.size() * 4), "attn_stq gate");
    need_cuda(cudaMalloc(&d_scr, scr_bytes), "attn_stq scr");
    need_cuda(cudaMalloc(&d_y, (size_t) T_MAX * E * 4), "attn_stq y");
    need_cuda(cudaMalloc(&d_kc, kc.size() * 2), "attn_stq kc");
    need_cuda(cudaMalloc(&d_vc, vc.size() * 2), "attn_stq vc");
    need_cuda(cudaMalloc(&d_act, (size_t) T_MAX * qd * 2), "attn_stq act");
    need_cuda(cudaMalloc(&d_pos, pos.size() * 4), "attn_stq pos");
    need_cuda(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "cp q");
    need_cuda(cudaMemcpy(d_gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "cp gate");
    need_cuda(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "cp kc");
    need_cuda(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "cp vc");
    need_cuda(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "cp pos");

    auto run_attn = [&](int T, bool fused, int row_offset) {
        for (int r0 = 0; r0 < T; r0 += mg::kRows) {
            const int n = std::min(mg::kRows, T - r0);
            mg::Attn a{};
            a.q = d_q + (size_t) (row_offset + r0) * qd;
            a.pos = d_pos + row_offset + r0;
            a.gate = d_gate + (size_t) (row_offset + r0) * qd;
            a.ld_gate = qd;
            a.sh = {H, KV, HD, 0, 0};
            a.kv_type = mg::KvType::F16;
            a.kv.c[0] = {d_kc, d_vc, CAP, 0, 0};
            a.max_keys = CAP;
            a.scratch = d_scr;
            a.act = d_act + (size_t) r0 * qd;
            if (fused) {
                a.stq_suh = mo.d_suh;
                a.stq_hi = sc.act_hi;
                a.stq_inv = sc.act_inv;
                a.stq_r0 = r0;
                a.stq_T = T;
            }
            mg::attn_decode(a, n, st);
        }
        if (fused) mg::stq_dense_gemm_prepped(mo.dev(), d_y, E, T, sc, st);
        else mg::stq_dense_gemm(mo.dev(), d_act, true, d_y, E, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync attn_stq");
        std::vector<float> out((size_t) T * E);
        need_cuda(cudaMemcpy(out.data(), d_y, out.size() * 4, cudaMemcpyDeviceToHost), "cp attn_stq y");
        return out;
    };

    const std::vector<float> ref33 = run_attn(T_MAX, false, 0);
    const std::vector<float> fus33 = run_attn(T_MAX, true, 0);
    const std::vector<float> fus16 = run_attn(16, true, 0);
    const ErrorStats es = compare_vecs(fus33.data(), ref33.data(), ref33.size());
    check(es.agg_rel < 4.0e-3,
          "attn_merge+stq_in fused vs unfused BF16 parity at T=33 (agg_rel=" + std::to_string(es.agg_rel) + ")");

    // Every row 0..32 of chunked T=33 must equal its solo T=1 fused run bit-for-bit, and rows 0..15 must equal T=16.
    bool bit_ok = std::memcmp(fus16.data(), fus33.data(), (size_t) 16 * E * 4) == 0;
    for (int t = 0; t < T_MAX && bit_ok; ++t) {
        const std::vector<float> solo = run_attn(1, true, t);
        if (std::memcmp(solo.data(), fus33.data() + (size_t) t * E, (size_t) E * 4) != 0) bit_ok = false;
    }
    check(bit_ok, "attn_merge+stq_in+gemm_prepped bitwise row identity across T=1, 16, 33 (chunked stq_r0)");

    cudaFree(d_q);
    cudaFree(d_gate);
    cudaFree(d_scr);
    cudaFree(d_y);
    cudaFree(d_kc);
    cudaFree(d_vc);
    cudaFree(d_act);
    cudaFree(d_pos);
}

// The projections as their product leaves them (a null y), read by attn_prep and by attn_decode's merge, against the same calls
// over its finished rows: the queries, the caches and the next product's input to the bit, over a window's ring and over global
// caches, at widths whose product leaves one sum or its quarters', the attention's rows in groups (stq_r0).
void test_projections_fusion(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, QD = H * HD, KD = KV * HD, QG = 2 * (QD + KD), E = 6656, T_MAX = 33;
    constexpr int CAP = 4096, POS = 3000;
    HostStqMat m;
    m.fill_random(QG, E, 56, 7301);
    m.upload();
    std::vector<float> rounded;
    const std::vector<uint16_t> x = to_bf16(make_inputs(T_MAX, E, 7302), rounded);
    std::vector<int32_t> pos((size_t) T_MAX);
    for (int t = 0; t < T_MAX; ++t) pos[(size_t) t] = POS + t;
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, CAP));
    mg::rope_tables(HD, HD / 2, 1e4, CAP, lo.data(), hi.data());
    const auto up = [](const auto& v) {
        void* d = nullptr;
        need_cuda(cudaMalloc(&d, v.size() * sizeof(v[0])), "projections: malloc");
        need_cuda(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice), "projections: copy");
        return d;
    };
    void *d_x = up(x), *d_pos = up(pos), *d_lo = up(lo), *d_hi = up(hi);
    float *d_qg = nullptr, *d_q = nullptr, *d_scr = nullptr;
    need_cuda(cudaMalloc(&d_qg, (size_t) T_MAX * QG * 4), "projections: rows");
    need_cuda(cudaMalloc(&d_q, (size_t) T_MAX * QD * 4), "projections: queries");
    need_cuda(cudaMalloc(&d_scr, mg::attn_scratch_floats(mg::kRows, H, HD) * 4), "projections: scratch");

    std::mt19937 rng(7303);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Cache {
        const char* name;
        mg::KvType type;
        int window;
    };
    for (const Cache& c : {Cache{"a window's fp16 ring", mg::KvType::F16, 2048}, Cache{"a global NVFP4 cache", mg::KvType::N4, 0},
                           Cache{"a global fp16 cache", mg::KvType::F16, 0}}) {
        const int64_t cell = mg::kv_cell_bytes(c.type, KV, HD);
        std::vector<uint8_t> cells((size_t) (CAP * cell));
        for (int64_t i = 0; i < CAP; ++i) {
            uint8_t* at = cells.data() + i * cell;
            if (c.type == mg::KvType::F16)
                for (int j = 0; j < KD; ++j) reinterpret_cast<__half*>(at)[j] = __float2half(nd(rng));
            else
                for (int j = 0; j < (int) cell; ++j) at[j] = (uint8_t) (j < KD / 2 ? rng() : 0x30 + rng() % 16);   // codes, then scales
        }
        void *d_k0 = up(cells), *d_k = up(cells), *d_v = up(cells);
        // the window of T rows: everything its layer leaves
        const auto run = [&](int T, bool fused) {
            for (void* d : {d_k, d_v}) need_cuda(cudaMemcpyAsync(d, d_k0, cells.size(), cudaMemcpyDeviceToDevice, st), "projections: cache");
            const basalt::kernels::PdlScope overlap(true, true);
            for (int again = 0; again < 3; ++again) {
                mg::stq_dense_gemm(m.dev(), d_x, true, fused ? nullptr : d_qg, QG, T, sc, st);
                mg::Prep p;
                if (fused) p.qgkv = mg::stq_inner(m.dev(), T, sc);
                else p.q = d_qg, p.k = d_qg + 2 * QD, p.v = d_qg + 2 * QD + KD, p.ldq = p.ldk = p.ldv = QG;
                p.pos = static_cast<int32_t*>(d_pos), p.q_scale = 0.25f;
                p.rope = {static_cast<float*>(d_lo), static_cast<float*>(d_hi)};
                p.sh = {H, KV, HD, c.window ? HD / 2 : 0, c.window}, p.kv_type = c.type;
                p.q_out = d_q, p.decode = true, p.warm_keys = 2048;
                p.kv.c[0] = {d_k, d_v, CAP, 0, 0};
                mg::attn_prep(p, T, st);
                for (int r0 = 0; r0 < T; r0 += mg::kRows) {
                    mg::Attn a;
                    a.q = d_q + (size_t) r0 * QD, a.pos = p.pos + r0, a.sh = p.sh, a.kv_type = c.type, a.kv = p.kv;
                    if (fused) a.qgkv = p.qgkv;
                    else a.gate = d_qg + (size_t) r0 * QG + QD, a.ld_gate = QG;
                    a.max_keys = c.window ? c.window : CAP, a.scratch = d_scr;
                    a.stq_suh = m.d_suh, a.stq_hi = sc.act_hi, a.stq_inv = sc.act_inv, a.stq_r0 = r0, a.stq_T = T;
                    mg::attn_decode(a, std::min(mg::kRows, T - r0), st);
                }
            }
            need_cuda(cudaStreamSynchronize(st), "projections: sync");
            std::vector<uint8_t> left;
            const auto take = [&](const void* d, size_t bytes) {
                left.resize(left.size() + bytes);
                need_cuda(cudaMemcpy(left.data() + left.size() - bytes, d, bytes, cudaMemcpyDeviceToHost), "projections: read");
            };
            take(d_q, (size_t) T * QD * 4), take(d_k, cells.size()), take(d_v, cells.size());
            take(sc.act_hi, (size_t) T * QD * 2), take(sc.act_inv, (size_t) T * (QD / 128) * 4);
            return left;
        };
        std::string bad;
        for (int T : {1, 8, 16, 33})
            if (run(T, true) != run(T, false)) bad += " " + std::to_string(T);
        check(bad.empty(), std::string("the projections as their product leaves them, over ") + c.name +
                               ": bit-identical to its rows at T=1, 8, 16, 33" + (bad.empty() ? "" : ", not at" + bad));
        for (void* d : {d_k0, d_k, d_v}) cudaFree(d);
    }
    for (void* d : {d_x, d_pos, d_lo, d_hi, (void*) d_qg, (void*) d_q, (void*) d_scr}) cudaFree(d);
}

// A sublayer's output as its product leaves it (a null y), read by add_norm_stq and by ffn_end, against the same calls over its
// finished rows: the residual and the next products' input to the bit, at widths whose product leaves one sum or its quarters'.
void test_sublayer_fusion(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 6656, F = 19968, QD = 4096, T_MAX = 33;
    HostStqMat o, down;
    o.fill_random(E, QD, 56, 7401);
    down.fill_random(E, F, 48, 7402);
    o.upload(), down.upload();
    std::vector<float> rounded;
    const std::vector<uint16_t> in = to_bf16(make_inputs(T_MAX, F, 7403), rounded);
    const std::vector<float> x0 = make_inputs(T_MAX, E, 7404), w = make_inputs(1, E, 7405), next = make_inputs(1, E, 7406);
    uint16_t* d_in = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_w = nullptr, *d_next = nullptr;
    need_cuda(cudaMalloc(&d_in, in.size() * 2), "sublayer: input");
    need_cuda(cudaMalloc(&d_x, x0.size() * 4), "sublayer: residual");
    need_cuda(cudaMalloc(&d_y, x0.size() * 4), "sublayer: rows");
    need_cuda(cudaMalloc(&d_w, w.size() * 4), "sublayer: norm");
    need_cuda(cudaMalloc(&d_next, next.size() * 4), "sublayer: next norm");
    need_cuda(cudaMemcpy(d_in, in.data(), in.size() * 2, cudaMemcpyHostToDevice), "sublayer: copy input");
    need_cuda(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "sublayer: copy norm");
    need_cuda(cudaMemcpy(d_next, next.data(), next.size() * 4, cudaMemcpyHostToDevice), "sublayer: copy next norm");
    const auto run = [&](const HostStqMat& m, bool ffn, int T, bool fused) {
        need_cuda(cudaMemcpy(d_x, x0.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice), "sublayer: copy residual");
        const basalt::kernels::PdlScope overlap(true, true);
        for (int again = 0; again < 3; ++again) {
            mg::stq_dense_gemm(m.dev(), d_in, true, fused ? nullptr : d_y, E, T, sc, st);
            const mg::StqInner y = fused ? mg::stq_inner(m.dev(), T, sc) : mg::StqInner{d_y, nullptr, E, T, 1};
            if (ffn) {
                mg::FfnEnd fe;
                fe.x = d_x, fe.mlp = y.u, fe.mlp_svh = y.svh, fe.mlp_parts = y.parts;
                fe.n_post = d_w, fe.eps_post = 1e-8f, fe.next_w = d_next, fe.eps = 1e-5f;
                fe.stq_suh = down.d_suh, fe.stq_hi = sc.act_hi, fe.stq_inv = sc.act_inv;
                mg::ffn_end(fe, T, E, st);
            } else {
                mg::add_norm_stq(d_x, y.u, d_w, 1e-8f, d_next, 1e-5f, down.d_suh, down.d_suh + E, sc.act_hi, sc.act_inv, T, E, st, y.svh, y.parts);
            }
        }
        need_cuda(cudaStreamSynchronize(st), "sublayer: sync");
        const size_t inputs = ffn ? 1 : 2, nx = (size_t) T * E * 4, nh = inputs * (size_t) T * E * 2, ni = inputs * (size_t) T * (E / 128) * 4;
        std::vector<uint8_t> left(nx + nh + ni);
        need_cuda(cudaMemcpy(left.data(), d_x, nx, cudaMemcpyDeviceToHost), "sublayer: read residual");
        need_cuda(cudaMemcpy(left.data() + nx, sc.act_hi, nh, cudaMemcpyDeviceToHost), "sublayer: read input");
        need_cuda(cudaMemcpy(left.data() + nx + nh, sc.act_inv, ni, cudaMemcpyDeviceToHost), "sublayer: read scales");
        return left;
    };
    for (const bool ffn : {false, true}) {
        std::string bad;
        for (int T : {1, 8, 16, 33})
            if (run(ffn ? down : o, ffn, T, true) != run(ffn ? down : o, ffn, T, false)) bad += " " + std::to_string(T);
        check(bad.empty(), std::string(ffn ? "ffn_end" : "add_norm_stq") + " over a product as it leaves it: bit-identical to its rows at T=1, 8, 16, 33" +
                               (bad.empty() ? "" : ", not at" + bad));
    }
    for (void* d : {(void*) d_in, (void*) d_x, (void*) d_y, (void*) d_w, (void*) d_next}) cudaFree(d);
}

// Regression test for fused add_norm_stq + stq_dense_mlp_prepped and ffn_end(stq_suh) + stq_dense_gemm_prepped:
// parity vs unfused BF16 path, residual bitwise identity, and row-invariance across T=1, 16, 33.
void test_glue_stq_fusion(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 6656, F = 4096, QG = 8704, T_MAX = 33;
    HostStqMat mqg, mgate, mup, mdown;
    mqg.fill_random(QG, E, 56, 7101);
    mgate.fill_random(F, E, 48, 7102);
    mup.fill_random(F, E, 48, 7103);
    mdown.fill_random(E, F, 48, 7104);
    mqg.upload();
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> h_x0 = make_inputs(T_MAX, E, 7201);
    const std::vector<float> h_y = make_inputs(T_MAX, E, 7202);
    const std::vector<float> h_w = make_inputs(1, E, 7203);
    const std::vector<float> h_wn = make_inputs(1, E, 7204);

    float *d_x = nullptr, *d_y = nullptr, *d_w = nullptr, *d_wn = nullptr, *d_out = nullptr;
    uint16_t* d_act = nullptr;
    need_cuda(cudaMalloc(&d_x, h_x0.size() * 4), "g_x");
    need_cuda(cudaMalloc(&d_y, h_y.size() * 4), "g_y");
    need_cuda(cudaMalloc(&d_w, h_w.size() * 4), "g_w");
    need_cuda(cudaMalloc(&d_wn, h_wn.size() * 4), "g_wn");
    need_cuda(cudaMalloc(&d_out, (size_t) T_MAX * QG * 4), "g_out");
    need_cuda(cudaMalloc(&d_act, h_x0.size() * 2), "g_act");
    need_cuda(cudaMemcpy(d_y, h_y.data(), h_y.size() * 4, cudaMemcpyHostToDevice), "cp g_y");
    need_cuda(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "cp g_w");
    need_cuda(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice), "cp g_wn");

    // 1. add_norm_stq + stq_dense_mlp_prepped vs add_norm_pack + stq_dense_mlp
    auto run_mlp = [&](int T, bool fused, int row_off, std::vector<float>& x_after) {
        need_cuda(cudaMemcpy(d_x, h_x0.data() + (size_t) row_off * E, (size_t) T * E * 4, cudaMemcpyHostToDevice), "cp x");
        const float* y_in = d_y + (size_t) row_off * E;
        if (fused) {
            mg::add_norm_stq(d_x, y_in, d_w, 1e-8f, d_wn, 1e-5f, mgate.d_suh, mup.d_suh, sc.act_hi, sc.act_inv, T, E, st);
            mg::stq_dense_mlp_prepped(mgate.dev(), mup.dev(), mdown.dev(), d_out, E, T, sc, st);
        } else {
            mg::add_norm_pack(d_x, y_in, d_w, 1e-8f, d_wn, 1e-5f, d_act, T, E, st);
            mg::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_act, true, d_out, E, T, sc, st);
        }
        need_cuda(cudaStreamSynchronize(st), "sync mlp");
        x_after.resize((size_t) T * E);
        std::vector<float> out((size_t) T * E);
        need_cuda(cudaMemcpy(x_after.data(), d_x, x_after.size() * 4, cudaMemcpyDeviceToHost), "cp xa");
        need_cuda(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost), "cp out");
        return out;
    };
    std::vector<float> xa_ref, xa_fus, xa_tmp;
    const std::vector<float> mlp_ref = run_mlp(T_MAX, false, 0, xa_ref);
    const std::vector<float> mlp_fus = run_mlp(T_MAX, true, 0, xa_fus);
    const std::vector<float> mlp_16 = run_mlp(16, true, 0, xa_tmp);
    check(std::memcmp(xa_ref.data(), xa_fus.data(), xa_ref.size() * 4) == 0,
          "add_norm_stq residual x bitwise identical to add_norm_pack");
    const ErrorStats es_mlp = compare_vecs(mlp_fus.data(), mlp_ref.data(), mlp_ref.size());
    check(es_mlp.agg_rel < 4.0e-3,
          "add_norm_stq+stq_dense_mlp_prepped parity vs unfused BF16 at T=33 (agg_rel=" + std::to_string(es_mlp.agg_rel) + ")");
    bool mlp_bit = std::memcmp(mlp_16.data(), mlp_fus.data(), (size_t) 16 * E * 4) == 0;
    for (int t = 0; t < T_MAX && mlp_bit; ++t) {
        const std::vector<float> solo = run_mlp(1, true, t, xa_tmp);
        if (std::memcmp(solo.data(), mlp_fus.data() + (size_t) t * E, (size_t) E * 4) != 0) mlp_bit = false;
    }
    check(mlp_bit, "add_norm_stq+stq_dense_mlp_prepped bitwise row identity across T=1, 16, 33");

    // 2. ffn_end(stq_suh) + stq_dense_gemm_prepped vs ffn_end(act) + stq_dense_gemm
    auto run_ffn = [&](int T, bool fused, int row_off, std::vector<float>& x_after) {
        need_cuda(cudaMemcpy(d_x, h_x0.data() + (size_t) row_off * E, (size_t) T * E * 4, cudaMemcpyHostToDevice), "cp x");
        mg::FfnEnd fe;
        fe.x = d_x;
        fe.mlp = d_y + (size_t) row_off * E;
        fe.n_post = d_w;
        fe.eps_post = 1e-8f;
        fe.eps = 1e-5f;
        fe.next_w = d_wn;
        if (fused) {
            fe.stq_suh = mqg.d_suh;
            fe.stq_hi = sc.act_hi;
            fe.stq_inv = sc.act_inv;
            mg::ffn_end(fe, T, E, st);
            mg::stq_dense_gemm_prepped(mqg.dev(), d_out, QG, T, sc, st);
        } else {
            fe.act = d_act;
            mg::ffn_end(fe, T, E, st);
            mg::stq_dense_gemm(mqg.dev(), d_act, true, d_out, QG, T, sc, st);
        }
        need_cuda(cudaStreamSynchronize(st), "sync ffn");
        x_after.resize((size_t) T * E);
        std::vector<float> out((size_t) T * QG);
        need_cuda(cudaMemcpy(x_after.data(), d_x, x_after.size() * 4, cudaMemcpyDeviceToHost), "cp xa");
        need_cuda(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost), "cp out");
        return out;
    };
    const std::vector<float> ffn_ref = run_ffn(T_MAX, false, 0, xa_ref);
    const std::vector<float> ffn_fus = run_ffn(T_MAX, true, 0, xa_fus);
    const std::vector<float> ffn_16 = run_ffn(16, true, 0, xa_tmp);
    check(std::memcmp(xa_ref.data(), xa_fus.data(), xa_ref.size() * 4) == 0,
          "ffn_end(stq_suh) residual x bitwise identical to ffn_end(act)");
    const ErrorStats es_ffn = compare_vecs(ffn_fus.data(), ffn_ref.data(), ffn_ref.size());
    check(es_ffn.agg_rel < 4.0e-3,
          "ffn_end(stq_suh)+stq_dense_gemm_prepped parity vs unfused BF16 at T=33 (agg_rel=" + std::to_string(es_ffn.agg_rel) + ")");
    bool ffn_bit = std::memcmp(ffn_16.data(), ffn_fus.data(), (size_t) 16 * QG * 4) == 0;
    for (int t = 0; t < T_MAX && ffn_bit; ++t) {
        const std::vector<float> solo = run_ffn(1, true, t, xa_tmp);
        if (std::memcmp(solo.data(), ffn_fus.data() + (size_t) t * QG, (size_t) QG * 4) != 0) ffn_bit = false;
    }
    check(ffn_bit, "ffn_end(stq_suh)+stq_dense_gemm_prepped bitwise row identity across T=1, 16, 33");

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_w);
    cudaFree(d_wn);
    cudaFree(d_out);
    cudaFree(d_act);
}

void run_bench(const mg::StqDecodeScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Decode Microbenchmark (vs NVFP4 wgemm) ===\n");
    struct Case {
        const char* name;
        int64_t rows, K;
    };
    const Case cases[] = {
        {"attn_qgkv 8704x6656", 8704, 6656},
        {"attn_o    6656x4096", 6656, 4096},
        {"ffn_gate  19968x6656", 19968, 6656},
        {"ffn_down  6656x19968", 6656, 19968},
    };
    const int Ts[] = {1, 4, 8, 16, 32, 64};
    uint16_t* d_x16 = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_x16, (size_t) 64 * 19968 * 2), "bench x16");
    need_cuda(cudaMalloc(&d_y, (size_t) 64 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x16, 0x3c, (size_t) 64 * 19968 * 2), "init x16");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    // Also prepare NVFP4 wgemm baseline workspace.
    wg::Workspace ws{};
    {
        wg::Call c{};
        c.fmt = wg::Format::Nvfp4;
        c.K = 19968;
        c.m[0].rows = 19968;
        wg::workspace_need(c, ws.partial_floats, ws.tickets_n);
        if (ws.tickets_n) {
            need_cuda(cudaMalloc(&ws.partial, ws.partial_floats * 4), "ws partial");
            need_cuda(cudaMalloc(&ws.tickets, ws.tickets_n * 4), "ws tickets");
            need_cuda(cudaMemset(ws.tickets, 0, ws.tickets_n * 4), "ws zero");
        }
    }
    float* d_scale = nullptr;
    need_cuda(cudaMalloc(&d_scale, 4), "scale");
    const float one = 1.0f;
    need_cuda(cudaMemcpy(d_scale, &one, 4, cudaMemcpyHostToDevice), "copy scale");

    for (const Case& c : cases) {
        // NVFP4 baseline.
        const size_t nv_bytes = (size_t) nvfp4p::bytes(c.rows, c.K);
        uint8_t* d_nv = nullptr;
        need_cuda(cudaMalloc(&d_nv, nv_bytes), "nv");
        need_cuda(cudaMemset(d_nv, 0x11, nv_bytes), "nv init");
        wg::Call wc{};
        wc.fmt = wg::Format::Nvfp4;
        wc.K = c.K;
        wc.m[0] = {d_nv, c.rows, d_scale, d_y, c.rows};
        wc.n = 1;
        std::printf("\n%s (NVFP4 %.1f MiB):\n", c.name, (double) nv_bytes / (1024.0 * 1024.0));
        for (int T : Ts) {
            for (int w = 0; w < 5; ++w) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaStreamSynchronize(st), "warm nv");
            constexpr int kIter = 40;
            need_cuda(cudaEventRecord(e0, st), "r0");
            for (int it = 0; it < kIter; ++it) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaEventRecord(e1, st), "r1");
            need_cuda(cudaEventSynchronize(e1), "sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            const double us = (double) ms * 1e3 / kIter;
            std::printf("  NVFP4  T=%2d: %7.1f us  (%5.1f GB/s)\n", T, us, (double) nv_bytes / (us * 1e3));
        }
        cudaFree(d_nv);

        for (int n : {40, 48, 56}) {
            HostStqMat m;
            m.fill_random(c.rows, c.K, n, (uint32_t) (9000 + n));
            m.upload();
            const double bytes = (double) (m.trellis.size() + m.suh.size() * 2 + m.svh.size() * 2);
            for (int T : Ts) {
                for (int w = 0; w < 5; ++w) mg::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm stq");
                constexpr int kIter = 40;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) mg::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double us = (double) ms * 1e3 / kIter;
                std::printf("  STQ%2d  T=%2d: %7.1f us  (%5.1f GB/s, %.2f bpw)\n", n, T, us, bytes / (us * 1e3), n / 16.0);
            }
        }
    }

    if (ws.partial) cudaFree(ws.partial);
    if (ws.tickets) cudaFree(ws.tickets);
    cudaFree(d_scale);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x16);
    cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");
    mg::stq_dense_prepare_device();

    const size_t sc_bytes = mg::stq_decode_scratch_bytes(64, 19968, 19968);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    mg::StqDecodeScratch sc;
    mg::stq_decode_scratch_init(sc, sc_buf, 64, 19968, 19968);

    test_all_rates(sc, st);
    test_geometries_and_t_identity(sc, st);
    test_full_window(sc, st);
    test_swiglu_mlp_and_graph(sc, st);
    test_mixed_rate_mlp(sc, st);
    test_attn_merge_stq_fusion(sc, st);
    test_projections_fusion(sc, st);
    test_sublayer_fusion(sc, st);
    test_glue_stq_fusion(sc, st);
    if (bench) run_bench(sc, st);

    cudaFree(sc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
