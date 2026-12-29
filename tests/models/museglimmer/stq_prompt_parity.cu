// tests/models/museglimmer/stq_prompt_parity.cu - GPU parity, chunk/row invariance gate, and microbenchmark for
// Muse Glimmer's dense STQ-Trellis (PAIR1) prompt kernels:
//   - all 21 even rates n = 24..64 against double-precision CPU reference
//   - all 5 Muse Glimmer geometries at n = 40, 48, 56, 64, and the block drafter's over a prompt's rows
//   - blocking row-invariance & chunk-split gate: exact 32-bit identity across M = 1, 16, 17, 64, 128, 129, 513, 2048
//     and across 2048 vs (500 + 1548) chunk splits
//   - fused stripped gate+up+SwiGLU+down prompt MLP parity and M-invariance
//   - the NVFP4 tile: its epilogues against fp4_dense's product and double, the rounding of down's input against fp4_dense's
//   - a fused layer at the model's shapes: a row's bits at every chunk length
//   - optional --bench microbenchmark (M = 64, 512, 2048, TFLOP/s)
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/museglimmer/kernels/stq_prompt_internal.cuh"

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
namespace sd = basalt::models::museglimmer::stq_detail;
namespace fp4d = basalt::prefill::fp4_dense;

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
        for (int64_t i = 0; i < K; ++i)
            suh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int64_t i = 0; i < rows; ++i)
            svh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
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

double agg_rel_err(const float* got, const float* ref, size_t n) {
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - (double) ref[i];
        e2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
    }
    return r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
}

std::vector<float> make_inputs(int M, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) M * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

void test_all_rates(const mg::StqPromptScratch& sc, cudaStream_t st, mg::StqPromptMode mode, const char* tag, double tol) {
    mg::stq_set_prompt_mode(mode);
    constexpr int rows = 256, K = 256, M = 17;
    const std::vector<float> x = make_inputs(M, K, 401);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::vector<float> y_gpu((size_t) M * rows), y_f64((size_t) M * rows);
    double worst = 0.0;
    for (int n = 24; n <= 64; n += 2) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (500 + n));
        m.upload();
        mg::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");
        const int tid = cpu::kStqPairTypeBase + (n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, M, y_f64.data(), rows);
        worst = std::max(worst, agg_rel_err(y_gpu.data(), y_f64.data(), y_gpu.size()));
    }
    check(worst < tol, std::string("prompt [") + tag + "] all 21 PAIR1 rates (24..64) vs CPU f64 (worst agg_rel=" +
                           std::to_string(worst) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_row_and_chunk_invariance(const mg::StqPromptScratch& sc, cudaStream_t st, mg::StqPromptMode mode,
                                   const char* tag, double tol) {
    mg::stq_set_prompt_mode(mode);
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
        {"half tile 2176x4096 n=48", 2176, 4096, 48},   // its last 128 rows fill half a weight tile
        {"draft_fc  6656x6656 n=42", 6656, 6656, 42},
        {"draft_kv  2048x6656 n=44", 2048, 6656, 44},
    };
    const int Ms[] = {1, 16, 17, 64, 128, 129, 513};

    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (6000 + gi * 19));
        m.upload();

        constexpr int kFull = 2048;
        const std::vector<float> x = make_inputs(kFull, g.K, (uint32_t) (7000 + gi));
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
        need_cuda(cudaMalloc(&d_y, (size_t) kFull * (size_t) g.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

        // Full 2048-row run.
        mg::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync full");
        std::vector<float> y_full((size_t) kFull * (size_t) g.rows);
        need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy full");

        // FP64 parity on first 2 rows.
        std::vector<float> y_f64((size_t) 2 * (size_t) g.rows);
        const int tid = cpu::kStqPairTypeBase + (g.rate_n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows, x.data(),
                               (int) g.K, 2, y_f64.data(), (int) g.rows);
        const double rel = agg_rel_err(y_full.data(), y_f64.data(), y_f64.size());
        check(rel < tol, std::string("[") + tag + "] " + g.name + ": prompt vs CPU f64 (agg_rel=" + std::to_string(rel) + ")");

        // Row invariance across M = 1, 16, 17, 64, 128, 129, 513.
        bool inv_ok = true;
        int bad_M = 0;
        for (int M : Ms) {
            std::vector<float> yM((size_t) M * (size_t) g.rows);
            mg::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync M");
            need_cuda(cudaMemcpy(yM.data(), d_y, yM.size() * 4, cudaMemcpyDeviceToHost), "copy M");
            if (std::memcmp(yM.data(), y_full.data(), yM.size() * 4) != 0) {
                inv_ok = false;
                if (!bad_M) bad_M = M;
            }
        }

        // Chunk-split invariance: 2048 vs (500 + 1548).
        constexpr int kSplit = 500;
        std::vector<float> y_split((size_t) kFull * (size_t) g.rows);
        mg::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync s0");
        need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) kSplit * (size_t) g.rows * 4, cudaMemcpyDeviceToHost), "copy s0");
        mg::stq_prompt_gemm(m.dev(), d_x + (size_t) kSplit * (size_t) g.K, false, d_y, g.rows, kFull - kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync s1");
        need_cuda(cudaMemcpy(y_split.data() + (size_t) kSplit * (size_t) g.rows, d_y,
                             (size_t) (kFull - kSplit) * (size_t) g.rows * 4, cudaMemcpyDeviceToHost),
                  "copy s1");
        const bool split_ok = std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0;
        check(inv_ok && split_ok, std::string("[") + tag + "] " + g.name +
                                      ": bitwise row & chunk-split (2048 vs 500+1548) invariance" +
                                      (bad_M ? " (bad M=" + std::to_string(bad_M) + ")" : ""));

        cudaFree(d_x);
        cudaFree(d_y);
    }
}

// Device memory of a test, freed with it.
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t n_) : n(n_) {
        need_cuda(cudaMalloc(&p, n * sizeof(T)), "malloc");
        need_cuda(cudaMemset(p, 0, n * sizeof(T)), "memset");
    }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { need_cuda(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "to device"); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host(size_t count = 0) const {
        std::vector<T> h(count ? count : n);
        need_cuda(cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "to host");
        return h;
    }
};

float bf16_value(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// m times the rows of x, in double.
std::vector<float> times(const HostStqMat& m, const std::vector<float>& x) {
    const int M = (int) (x.size() / (size_t) m.K);
    std::vector<float> y((size_t) M * (size_t) m.rows);
    cpu::stq_dense_ref_f64(cpu::kStqPairTypeBase + (m.rate_n - 24) / 2, m.trellis.data(), m.suh.data(), m.svh.data(), (int) m.K, (int) m.rows, x.data(),
                           (int) m.K, M, y.data(), (int) m.rows);
    return y;
}
// RMSNorm of the rows of x by the weight w, in double.
std::vector<float> normed(const std::vector<float>& x, const std::vector<float>& w, float eps) {
    const size_t K = w.size();
    std::vector<float> y(x.size());
    for (size_t at = 0; at < x.size(); at += K) {
        double ss = 0;
        for (size_t i = 0; i < K; ++i) ss += (double) x[at + i] * x[at + i];
        const double inv = 1.0 / std::sqrt(ss / (double) K + eps);
        for (size_t i = 0; i < K; ++i) y[at + i] = (float) (x[at + i] * inv * w[i]);
    }
    return y;
}
std::vector<float> mlp_ref(const HostStqMat& gate, const HostStqMat& up, const HostStqMat& down, const std::vector<float>& x) {
    const std::vector<float> g = times(gate, x), u = times(up, x);
    std::vector<float> h(g.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float) ((double) g[i] / (1.0 + std::exp(-(double) g[i])) * (double) u[i]);
    return times(down, h);
}

void test_prompt_mlp(const mg::StqPromptScratch& sc, cudaStream_t st, mg::StqPromptMode mode, const char* tag,
                     double tol) {
    mg::stq_set_prompt_mode(mode);
    // Use F > kStripRows (4608 = 2048 + 2048 + 512) so multi-strip + partial tail strip are both exercised!
    constexpr int E = 512, F = 4608, kFull = 1300;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 8001);
    mup.fill_random(F, E, 48, 8002);
    mdown.fill_random(E, F, 40, 8003);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x = make_inputs(kFull, E, 8100);
    const std::vector<float> nw = make_inputs(1, E, 8105);
    float *d_x = nullptr, *d_nw = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_nw, nw.size() * 4), "malloc nw");
    need_cuda(cudaMalloc(&d_y, (size_t) kFull * E * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    need_cuda(cudaMemcpy(d_nw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice), "copy nw");

    mg::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp full");
    std::vector<float> y_full((size_t) kFull * E);
    need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy mlp full");

    // CPU f64 reference on first 2 rows.
    const int tid48 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tid40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
    cpu::stq_dense_ref_f64(tid48, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2, g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid48, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2, u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(tid40, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2, y_ref.data(), E);
    const double rel = agg_rel_err(y_full.data(), y_ref.data(), y_ref.size());
    check(rel < tol, std::string("[") + tag + "] stq_prompt_mlp multi-strip (F=4608) parity vs f64 (agg_rel=" +
                         std::to_string(rel) + ")");

    // Chunk split invariance: 1300 vs (77 + 1223).
    std::vector<float> y_split((size_t) kFull * E);
    mg::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, 77, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp s0");
    need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) 77 * E * 4, cudaMemcpyDeviceToHost), "copy mlp s0");
    mg::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) 77 * E, false, d_y, E, kFull - 77, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp s1");
    need_cuda(cudaMemcpy(y_split.data() + (size_t) 77 * E, d_y, (size_t) (kFull - 77) * E * 4, cudaMemcpyDeviceToHost), "copy mlp s1");
    check(std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0,
          std::string("[") + tag + "] stq_prompt_mlp bitwise chunk-split (1300 vs 77+1223) invariance");

    // Stage-3 fused RMS norm + MLP parity against separate stq_rms_norm_f32 + stq_prompt_mlp.
    float* d_xn = nullptr;
    need_cuda(cudaMalloc(&d_xn, x.size() * 4), "malloc xn");
    mg::stq_rms_norm_f32(d_x, d_nw, 1e-6f, kFull, E, d_xn, st);
    mg::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_xn, false, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync sep norm mlp");
    std::vector<float> y_sep((size_t) kFull * E), y_fus((size_t) kFull * E);
    need_cuda(cudaMemcpy(y_sep.data(), d_y, y_sep.size() * 4, cudaMemcpyDeviceToHost), "copy sep");
    mg::stq_prompt_norm_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, d_nw, 1e-6f, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync fused norm mlp");
    need_cuda(cudaMemcpy(y_fus.data(), d_y, y_fus.size() * 4, cudaMemcpyDeviceToHost), "copy fus");
    if (mode == mg::StqPromptMode::Nvfp4All) {   // the norm enters with the token's scale, after the rounding: other codes, the same error
        const std::vector<float> ref = mlp_ref(mgate, mup, mdown, normed(std::vector<float>(x.begin(), x.begin() + 16 * E), nw, 1e-6f));
        const double sep = agg_rel_err(y_sep.data(), ref.data(), ref.size()), fus = agg_rel_err(y_fus.data(), ref.data(), ref.size());
        check(fus < 1.05 * sep, std::string("[") + tag + "] stq_prompt_norm_mlp vs f64 (agg_rel=" + std::to_string(fus) + "), norm by itself (agg_rel=" +
                                    std::to_string(sep) + ")");
    } else {
        const double rel_fus = agg_rel_err(y_fus.data(), y_sep.data(), y_sep.size());
        check(rel_fus < 1e-4, std::string("[") + tag + "] stq_prompt_norm_mlp fused vs separate (agg_rel=" + std::to_string(rel_fus) + ")");
    }

    cudaFree(d_xn);
    cudaFree(d_x);
    cudaFree(d_nw);
    cudaFree(d_y);
}


void test_prompt_fused_layer(mg::StqPromptScratch& sc, cudaStream_t st) {
    // Compare fused NVFP4 layer (prep_in + gemm_prepped + gemm_residual + mlp_residual)
    // and unfused NVFP4 (stq_rms_norm_f32 + gemm + add_norm + norm_mlp + ffn_end) with double at
    // both unaligned (M=77) and tile-aligned (M=256) batch sizes: other codes, the same error.
    const int64_t E = 512, QG = 512, OK = 256, F = 1024;
    HostStqMat qgkv, o, gate, up, down;
    qgkv.fill_random(QG, E, 48, 7101);
    o.fill_random(E, OK, 48, 7102);
    gate.fill_random(F, E, 48, 7103);
    up.fill_random(F, E, 48, 7104);
    down.fill_random(E, F, 48, 7105);
    qgkv.upload(); o.upload(); gate.upload(); up.upload(); down.upload();

    const mg::StqPromptMode prev = mg::stq_prompt_mode();
    mg::stq_set_prompt_mode(mg::StqPromptMode::Nvfp4All);

    for (int M : {77, 256}) {
        if (!mg::stq_prompt_fuses(qgkv.dev(), o.dev(), gate.dev(), up.dev(), down.dev(), M, sc)) {
            check(false, "[layer] M=" + std::to_string(M) + ": fuses");
            continue;
        }
        std::mt19937 rng(8100 + M);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        std::uniform_real_distribution<float> wdist(0.7f, 1.3f);
        std::vector<float> h_x((size_t) M * E), h_att((size_t) M * OK);
        std::vector<float> h_an(E), h_pa(E), h_fn(E), h_pf(E), h_na(E);
        for (float& v : h_x) v = dist(rng);
        for (float& v : h_att) v = dist(rng);
        for (int i = 0; i < E; ++i) {
            h_an[i] = wdist(rng); h_pa[i] = wdist(rng);
            h_fn[i] = wdist(rng); h_pf[i] = wdist(rng); h_na[i] = wdist(rng);
        }

        float *d_x_ref = nullptr, *d_x_fus = nullptr, *d_att = nullptr;
        float *d_qg_ref = nullptr, *d_qg_fus = nullptr, *d_tmp = nullptr, *d_mlp = nullptr;
        float *d_xn_ref = nullptr;
        float *d_an = nullptr, *d_pa = nullptr, *d_fn = nullptr, *d_pf = nullptr, *d_na = nullptr;
        need_cuda(cudaMalloc(&d_x_ref, h_x.size() * 4), "x_ref");
        need_cuda(cudaMalloc(&d_x_fus, h_x.size() * 4), "x_fus");
        need_cuda(cudaMalloc(&d_att, h_att.size() * 4), "att");
        need_cuda(cudaMalloc(&d_qg_ref, (size_t) M * QG * 4), "qg_ref");
        need_cuda(cudaMalloc(&d_qg_fus, (size_t) M * QG * 4), "qg_fus");
        need_cuda(cudaMalloc(&d_tmp, (size_t) M * E * 4), "tmp");
        need_cuda(cudaMalloc(&d_mlp, (size_t) M * E * 4), "mlp");
        need_cuda(cudaMalloc(&d_xn_ref, (size_t) M * E * 4), "xn_ref");
        need_cuda(cudaMalloc(&d_an, (size_t) E * 4), "an");
        need_cuda(cudaMalloc(&d_pa, (size_t) E * 4), "pa");
        need_cuda(cudaMalloc(&d_fn, (size_t) E * 4), "fn");
        need_cuda(cudaMalloc(&d_pf, (size_t) E * 4), "pf");
        need_cuda(cudaMalloc(&d_na, (size_t) E * 4), "na");
        need_cuda(cudaMemcpy(d_x_ref, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "cp x_ref");
        need_cuda(cudaMemcpy(d_x_fus, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "cp x_fus");
        need_cuda(cudaMemcpy(d_att, h_att.data(), h_att.size() * 4, cudaMemcpyHostToDevice), "cp att");
        need_cuda(cudaMemcpy(d_an, h_an.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "cp an");
        need_cuda(cudaMemcpy(d_pa, h_pa.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "cp pa");
        need_cuda(cudaMemcpy(d_fn, h_fn.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "cp fn");
        need_cuda(cudaMemcpy(d_pf, h_pf.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "cp pf");
        need_cuda(cudaMemcpy(d_na, h_na.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "cp na");

        const float eps = 1e-6f;
        // Unfused reference
        mg::stq_rms_norm_f32(d_x_ref, d_an, eps, M, (int) E, d_tmp, st);
        mg::stq_prompt_gemm(qgkv.dev(), d_tmp, false, d_qg_ref, QG, M, sc, st);
        mg::stq_prompt_gemm(o.dev(), d_att, false, d_tmp, E, M, sc, st);
        mg::add_norm(d_x_ref, d_tmp, d_pa, eps, M, (int) E, st);
        mg::stq_prompt_norm_mlp(gate.dev(), up.dev(), down.dev(), d_x_ref, d_fn, eps, d_mlp, E, M, sc, st);
        mg::FfnEnd fe{};
        fe.x = d_x_ref; fe.mlp = d_mlp; fe.n_post = d_pf; fe.eps_post = eps; fe.eps = eps;
        fe.next_w = d_na; fe.xn = d_xn_ref;
        mg::ffn_end(fe, M, (int) E, st);

        // Fused NVFP4 path
        mg::stq_prompt_prep_in(qgkv.dev(), d_x_fus, d_an, eps, M, sc, st);
        Dev<uint16_t> qg_bf16((size_t) M * QG);
        mg::stq_prompt_gemm_prepped(qgkv.dev(), qg_bf16.p, QG, M, sc, st);
        mg::StqPromptResidual res_o{};
        res_o.x = d_x_fus; res_o.post_w = d_pa; res_o.post_eps = eps;
        res_o.next_w = d_fn; res_o.next_eps = eps;
        const mg::StqDenseMat gate_d = gate.dev(), up_d = up.dev(), down_d = down.dev();
        res_o.next_gate = &gate_d; res_o.next_up = &up_d; res_o.next_down = &down_d;
        mg::stq_prompt_prep_in(o.dev(), d_att, nullptr, 0.0f, M, sc, st);
        mg::stq_prompt_gemm_residual(o.dev(), res_o, M, sc, st);
        mg::StqPromptResidual res_mlp{};
        res_mlp.x = d_x_fus; res_mlp.post_w = d_pf; res_mlp.post_eps = eps;
        res_mlp.held_w = d_pa; res_mlp.held_eps = eps;
        mg::stq_prompt_mlp_residual(gate.dev(), up.dev(), down.dev(), res_mlp, M, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync fused");

        std::vector<float> qg_fus;
        for (const uint16_t v : qg_bf16.host()) qg_fus.push_back(bf16_value(v));
        need_cuda(cudaMemcpy(d_qg_fus, qg_fus.data(), qg_fus.size() * 4, cudaMemcpyHostToDevice), "copy qg_fus");
        const std::vector<float> qg = times(qgkv, normed(h_x, h_an, eps)), attn = normed(times(o, h_att), h_pa, eps);
        std::vector<float> x_mid(h_x), delta(h_x.size());   // the residual after the attention; what the layer adds to it
        for (size_t i = 0; i < x_mid.size(); ++i) x_mid[i] += attn[i];
        const std::vector<float> mlp = normed(mlp_ref(gate, up, down, normed(x_mid, h_fn, eps)), h_pf, eps);
        for (size_t i = 0; i < delta.size(); ++i) delta[i] = attn[i] + mlp[i];
        const auto errors = [&](const char* tag, const float* d_sep, const float* d_fus, const std::vector<float>& ref, const float* base) {
            double e[2];
            for (int i = 0; i < 2; ++i) {
                std::vector<float> y(ref.size());
                need_cuda(cudaMemcpy(y.data(), i ? d_fus : d_sep, y.size() * 4, cudaMemcpyDeviceToHost), "copy layer");
                if (base)
                    for (size_t k = 0; k < y.size(); ++k) y[k] -= base[k];
                e[i] = agg_rel_err(y.data(), ref.data(), y.size());
            }
            check(e[1] < 1.02 * e[0], "[layer] M=" + std::to_string(M) + ": fused " + tag + " vs f64 (agg_rel=" + std::to_string(e[1]) + "), step by step (agg_rel=" +
                                          std::to_string(e[0]) + ")");
        };
        errors("qgkv", d_qg_ref, d_qg_fus, qg, nullptr);
        errors("residual", d_x_ref, d_x_fus, delta, h_x.data());

        cudaFree(d_x_ref); cudaFree(d_x_fus); cudaFree(d_att);
        cudaFree(d_qg_ref); cudaFree(d_qg_fus); cudaFree(d_tmp); cudaFree(d_mlp);
        cudaFree(d_xn_ref);
        cudaFree(d_an); cudaFree(d_pa); cudaFree(d_fn); cudaFree(d_pf); cudaFree(d_na);
    }
    mg::stq_set_prompt_mode(prev);
}

void had128(double* v) {
    for (int s = 1; s < 128; s <<= 1)
        for (int i = 0; i < 128; ++i)
            if (!(i & s)) {
                const double a = v[i], b = v[i | s];
                v[i] = a + b, v[i | s] = a - b;
            }
    for (int i = 0; i < 128; ++i) v[i] /= std::sqrt(128.0);
}

// Value k of token t in fp4_dense's activation planes of M tokens x K values.
double plane_value(const std::vector<uint8_t>& act, const std::vector<float>& gs, int M, int K, int t, int k) {
    constexpr double kMag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const uint8_t b = act[(size_t) t * (K / 2) + k / 2], c = k & 1 ? b >> 4 : b & 15;
    const uint8_t s = act[(size_t) M * (K / 2) + ((size_t) (t / 256) * (K / 256) + k / 256) * 4096 + (t % 256) * 16 + (k % 256) / 16];
    const double scale = s >> 3 ? std::ldexp(8.0 + (s & 7), (s >> 3) - 10) : std::ldexp((double) (s & 7), -9);
    return (c & 8 ? -1 : 1) * kMag[c & 7] * scale * gs[(size_t) t];
}

void test_prompt_tile(cudaStream_t st) {
    constexpr int K = 512, F = 1536, kRow0 = 256, kRows = 1024;   // the strip of gate and up, and of the next product's columns
    HostStqMat hgate, hup, hdown;
    hgate.fill_random(F, K, 40, 9001), hup.fill_random(F, K, 42, 9002), hdown.fill_random(K, F, 44, 9003);
    hgate.upload(), hup.upload(), hdown.upload();
    const mg::StqDenseMat gate = hgate.dev(), up = hup.dev(), down = hdown.dev();
    const size_t planes = basalt::kernels::nvfp4p::bytes(kRows, K);
    Dev<uint8_t> none(planes), wg(planes), wu(planes);
    const sd::StqStrip blank{&gate, kRow0, kRows, none.p}, sg{&gate, kRow0, kRows, wg.p}, su{&up, kRow0, kRows, wu.p};
    const Dev<float> w_scale(std::vector<float>{1.0f / 64.0f});
    for (const int M : {600, 200, 100, 17}) {
        const Dev<float> x(make_inputs(M, K, 9100 + (uint32_t) M));
        const int pad = (M + 255) & ~255;   // a tile's token scales are read whole
        Dev<uint8_t> act(fp4d::act_bytes(M, K));
        Dev<float> gs((size_t) pad), sums_g((size_t) M * kRows), sums_u((size_t) M * kRows), turned((size_t) M * kRows);
        Dev<uint16_t> rows((size_t) M * kRows), h((size_t) M * kRows);
        Dev<float> squares((size_t) M * F / 128);
        fp4d::quantize(x.p, M, K, K, act.p, gs.p, st);
        sd::StqTileProduct p;
        p.act = act.p, p.gs = gs.p, p.ld = kRows, p.dst = turned.p;
        sd::stq_prompt_tile(p, blank, &sg, M, st);   // the strips' planes from beside a product
        sd::stq_prompt_tile(p, blank, &su, M, st);
        sd::stq_prompt_tile(p, sg, nullptr, M, st);
        fp4d::product(wg.p, w_scale.p, kRows, K, act.p, gs.p, M, sums_g.p, kRows, false, st);
        fp4d::product(wu.p, w_scale.p, kRows, K, act.p, gs.p, M, sums_u.p, kRows, false, st);
        p.out = sd::StqTileOut::Rows, p.dst = rows.p, p.sums = squares.p, p.cols = F;
        sd::stq_prompt_tile(p, sg, nullptr, M, st);
        p.out = sd::StqTileOut::Gate, p.dst = h.p;
        sd::stq_prompt_tile(p, sg, nullptr, M, st);
        Dev<uint8_t> next(fp4d::act_bytes(M, F)), next_ref(fp4d::act_bytes(M, F));
        Dev<uint16_t> steps((size_t) M * F / 16);
        Dev<float> next_gs((size_t) pad), next_gs_ref((size_t) pad);
        p.out = sd::StqTileOut::Down, p.gate = h.p, p.suh = down.suh, p.codes = next.p, p.steps = steps.p, p.cols = F;
        sd::stq_prompt_tile(p, su, nullptr, M, st);
        sd::StqSteps scales;
        scales.steps[0] = steps.p, scales.act[0] = next.p, scales.gs[0] = next_gs.p, scales.cols = F;
        sd::stq_prompt_steps(scales, M, st);
        need_cuda(cudaStreamSynchronize(st), "sync tile");

        const std::vector<float> g = sums_g.host(), u = sums_u.host(), y = turned.host(), sq = squares.host();
        const std::vector<uint16_t> b = h.host(), rb = rows.host();
        std::vector<float> ref((size_t) M * F, 0.0f);
        double et = 0, rt = 0, eb = 0, es = 0, eg = 0, rg = 0;
        for (int t = 0; t < M; ++t)
            for (int r = 0; r < kRows; r += 128) {
                double a[128], c[128], v[128];
                const size_t at = (size_t) t * kRows + r;
                for (int i = 0; i < 128; ++i) a[i] = g[at + i], c[i] = u[at + i];
                had128(a), had128(c);
                double square = 0;
                for (int i = 0; i < 128; ++i) {
                    const size_t row = (size_t) (kRow0 + r + i);
                    a[i] *= basalt::kernels::f32_from_f16(hgate.svh[row]), c[i] *= basalt::kernels::f32_from_f16(hup.svh[row]);
                    et += (y[at + i] - a[i]) * (y[at + i] - a[i]), rt += a[i] * a[i], square += a[i] * a[i];
                    eb += (bf16_value(rb[at + i]) - a[i]) * (bf16_value(rb[at + i]) - a[i]);
                    const double s = a[i] / (1 + std::exp(-a[i])), got = bf16_value(b[at + i]);
                    eg += (got - s) * (got - s), rg += s * s;
                    v[i] = s * c[i] * basalt::kernels::f32_from_f16(hdown.suh[row]);
                }
                es = std::max(es, std::abs(sq[((size_t) t * F + kRow0 + r) / 128] / square - 1));
                had128(v);
                for (int i = 0; i < 128; ++i) ref[(size_t) t * F + kRow0 + r + i] = (float) v[i];
            }
        const Dev<float> ref_d(ref);
        fp4d::quantize(ref_d.p, M, F, F, next_ref.p, next_gs_ref.p, st);
        need_cuda(cudaStreamSynchronize(st), "sync quantize");
        const std::vector<uint8_t> q = next.host(), qr = next_ref.host();
        const std::vector<float> qs = next_gs.host(), qrs = next_gs_ref.host();
        double en = 0, eo = 0, rn = 0;
        for (int t = 0; t < M; ++t)
            for (int k = kRow0; k < kRow0 + kRows; ++k) {
                const double v = ref[(size_t) t * F + k], a = plane_value(q, qs, M, F, t, k) - v, o = plane_value(qr, qrs, M, F, t, k) - v;
                en += a * a, eo += o * o, rn += v * v;
            }
        const std::string at = "[tile] M=" + std::to_string(M) + ": ";
        check(std::sqrt(et / rt) < 1e-6, at + "fp4_dense's sums turned, vs f64 (agg_rel=" + std::to_string(std::sqrt(et / rt) * 1e6) + "e-6)");
        check(std::sqrt(eb / rt) < 2e-3 && es < 1e-5, at + "in BF16 vs f64 (agg_rel=" + std::to_string(std::sqrt(eb / rt)) +
                                                            "), their squares (max_rel=" + std::to_string(es * 1e6) + "e-6)");
        check(std::sqrt(eg / rg) < 2e-3, at + "gate's SiLU in BF16 vs f64 (agg_rel=" + std::to_string(std::sqrt(eg / rg)) + ")");
        check(std::sqrt(en) < 1.02 * std::sqrt(eo), at + "down's input: rounding error " + std::to_string(std::sqrt(en / rn)) + ", fp4_dense's " +
                                                        std::to_string(std::sqrt(eo / rn)));
    }
}

// Two layers' products and glue at the model's shapes by the chunk length: every row the bits it has in the longest.
void test_prompt_layer_rows(mg::StqPromptScratch& sc, cudaStream_t st) {
    constexpr int64_t E = 6656, QG = 8704, OK = 4096, F = 19968;
    constexpr int kFull = 2048;
    HostStqMat hq, ho, hg, hu, hd;
    hq.fill_random(QG, E, 56, 9201), ho.fill_random(E, OK, 52, 9202), hg.fill_random(F, E, 40, 9203), hu.fill_random(F, E, 42, 9204);
    hd.fill_random(E, F, 42, 9205);
    for (HostStqMat* m : {&hq, &ho, &hg, &hu, &hd}) m->upload();
    const mg::StqDenseMat qgkv = hq.dev(), o = ho.dev(), gate = hg.dev(), up = hu.dev(), down = hd.dev();
    const std::vector<float> h_x = make_inputs(kFull, E, 9210);
    const Dev<float> att(make_inputs(kFull, OK, 9211)), norm(std::vector<float>((size_t) E, 0.9f));
    Dev<float> x((size_t) kFull * E);
    Dev<uint16_t> y((size_t) kFull * QG);
    std::vector<float> x_full;
    std::vector<uint16_t> y_full;
    const mg::StqPromptMode prev = mg::stq_prompt_mode();
    mg::stq_set_prompt_mode(mg::StqPromptMode::Nvfp4All);
    for (const int M : {kFull, 1600, 1100, 700, 300, 200, 77, 1}) {
        check(mg::stq_prompt_fuses(qgkv, o, gate, up, down, M, sc), "[layer] M=" + std::to_string(M) + ": fuses");
        need_cuda(cudaMemcpy(x.p, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "copy x");
        mg::stq_prompt_prep_in(qgkv, x.p, norm.p, 1e-6f, M, sc, st);
        for (int layer = 0; layer < 2; ++layer) {
            mg::stq_prompt_gemm_prepped(qgkv, y.p, QG, M, sc, st);
            mg::StqPromptResidual r;
            r.x = x.p, r.post_w = r.held_w = r.next_w = norm.p, r.post_eps = r.held_eps = r.next_eps = 1e-6f;
            r.next_gate = &gate, r.next_up = &up, r.next_down = &down;
            mg::stq_prompt_prep_in(o, att.p, nullptr, 0.0f, M, sc, st);
            mg::stq_prompt_gemm_residual(o, r, M, sc, st);
            r.next_qgkv = &qgkv;
            mg::stq_prompt_mlp_residual(gate, up, down, r, M, sc, st);
        }
        mg::stq_prompt_gemm_prepped(qgkv, y.p, QG, M, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync layer rows");
        const std::vector<float> x_m = x.host((size_t) M * E);
        const std::vector<uint16_t> y_m = y.host((size_t) M * QG);
        if (M == kFull) {
            x_full = x_m, y_full = y_m;
            double s = 0;
            for (const uint16_t v : y_m) s += std::isfinite(bf16_value(v)) ? 0 : 1;
            check(s == 0, "[layer] finite outputs");
        } else {
            check(std::memcmp(x_m.data(), x_full.data(), x_m.size() * 4) == 0 && std::memcmp(y_m.data(), y_full.data(), y_m.size() * 2) == 0,
                  "[layer] M=" + std::to_string(M) + ": two layers' rows the bits of M=" + std::to_string(kFull));
        }
    }
    mg::stq_set_prompt_mode(prev);
}

void run_bench(const mg::StqPromptScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Prompt GEMM Microbenchmark (FP16->FP32 vs FP16->FP16 vs MXFP8 mxf8f6f4) ===\n");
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
    const int Ms[] = {64, 512, 2048};
    const mg::StqPromptMode modes[] = {mg::StqPromptMode::Fp16, mg::StqPromptMode::Hybrid, mg::StqPromptMode::Mxfp8All, mg::StqPromptMode::Nvfp4All};
    const char* mnames[] = {"fp16->f32", "fp16->f16", "mxfp8    ", "nvfp4    "};
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, (size_t) 2048 * 19968 * 4), "bench x");
    need_cuda(cudaMalloc(&d_y, (size_t) 2048 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x, 0x3f, (size_t) 2048 * 19968 * 4), "init x");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    const mg::StqPromptMode prev_mode = mg::stq_prompt_mode();
    for (const Case& c : cases) {
        HostStqMat m;
        m.fill_random(c.rows, c.K, 48, 9900);
        m.upload();
        std::printf("\n%s (n=48 / 3.0 bpw):\n", c.name);
        for (int M : Ms) {
            std::printf("  M=%4d:", M);
            for (int mi = 0; mi < 4; ++mi) {
                mg::stq_set_prompt_mode(modes[mi]);
                for (int w = 0; w < 3; ++w) mg::stq_prompt_gemm(m.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm");
                constexpr int kIter = 10;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) mg::stq_prompt_gemm(m.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double avg_ms = (double) ms / kIter;
                const double tflops = 2.0 * (double) M * (double) c.rows * (double) c.K / (avg_ms * 1e9);
                std::printf("  [%s %6.3f ms (%5.1f TF/s)]", mnames[mi], avg_ms, tflops);
            }
            std::printf("\n");
        }
    }
    mg::stq_set_prompt_mode(prev_mode);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x);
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

    mg::stq_dense_prepare_device();
    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");

    const size_t sc_bytes = mg::stq_prompt_scratch_bytes(2048, 6656, 19968);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    mg::StqPromptScratch sc;
    mg::stq_prompt_scratch_init(sc, sc_buf, 2048, 6656, 19968);

    test_all_rates(sc, st, mg::StqPromptMode::Fp16, "fp16->f32", 1e-3);
    test_all_rates(sc, st, mg::StqPromptMode::Hybrid, "fp16->f16", 2e-3);
    test_all_rates(sc, st, mg::StqPromptMode::Mxfp8All, "mxfp8", 0.06);
    test_row_and_chunk_invariance(sc, st, mg::StqPromptMode::Hybrid, "fp16->f16", 2e-3);
    test_row_and_chunk_invariance(sc, st, mg::StqPromptMode::Mxfp8All, "mxfp8", 0.06);
    // the weight strips in the spare memory, wider than the pool's; a fused layer's held rows
    mg::StqPromptScratch wide = sc;
    void* spare = nullptr;
    wide.spare_bytes = (size_t) 2048 * 19968 * 4;
    need_cuda(cudaMalloc(&spare, wide.spare_bytes), "malloc spare");
    wide.spare = static_cast<uint8_t*>(spare);
    test_row_and_chunk_invariance(wide, st, mg::StqPromptMode::Mxfp8All, "mxfp8, spare strips", 0.06);
    test_prompt_mlp(sc, st, mg::StqPromptMode::Fp16, "fp16", 1.5e-3);
    test_prompt_mlp(sc, st, mg::StqPromptMode::Hybrid, "hybrid-mxfp8", 0.08);
    // The W4A4 path rounds both operands to E2M1 per 16 values. Its error
    // budget against unquantized FP64 includes three projections for the MLP.
    // The row and chunk gates remain the same; a fused step is held to the error of the separate ones.
    test_all_rates(sc, st, mg::StqPromptMode::Nvfp4All, "nvfp4", 0.20);
    test_row_and_chunk_invariance(sc, st, mg::StqPromptMode::Nvfp4All, "nvfp4", 0.20);
    test_prompt_mlp(sc, st, mg::StqPromptMode::Nvfp4All, "nvfp4", 0.35);
    test_prompt_tile(st);
    test_prompt_fused_layer(wide, st);
    test_prompt_layer_rows(wide, st);
    if (bench) run_bench(sc, st);

    cudaFree(spare);
    cudaFree(sc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
