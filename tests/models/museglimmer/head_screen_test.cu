// tests/models/museglimmer/head_screen_test.cu - synthetic GPU parity & CUDA-graph test for Nvfp4HeadScreen.
#include "basalt/models/museglimmer/head_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;
namespace nv4 = basalt::kernels::nvfp4p;

namespace {

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

float e2m1_val(int code) {
    static constexpr float kTab[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                       -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return kTab[code & 15];
}

float ue4m3_host(uint8_t b) {
    const int exp = (b >> 3) & 15;
    const int man = b & 7;
    if (exp == 0) return std::ldexp((float) man / 8.0f, -6);
    if (exp == 15 && man == 7) return 0.f;
    return std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
}

void run_case(int V, int V_pad, int K, int n_rows, int top_k, bool with_picks, bool test_graph) {
    std::mt19937 rng(12345u + (unsigned) n_rows * 17u + (unsigned) V);
    std::uniform_int_distribution<int> code_d(0, 15);
    std::uniform_int_distribution<int> sc_d(40, 64);  // modest positive E4M3 scales
    std::normal_distribution<float> x_d(0.0f, 1.0f);

    const size_t plane_bytes = (size_t) nv4::bytes(V_pad, K);
    std::vector<uint8_t> h_planes(plane_bytes, 0);
    const size_t sc_off = (size_t) nv4::scale_offset(V_pad, K);
    const float gscale = 0.04f;

    // Populate NVFP4 planes and dequantized float reference W [V][K]
    std::vector<float> W((size_t) V * (size_t) K, 0.f);
    for (int r = 0; r < V_pad; ++r) {
        for (int g = 0; g < K / 16; ++g) {
            const uint8_t sb = (uint8_t) sc_d(rng);
            h_planes[sc_off + (size_t) nv4::scale_index(r, g, K)] = sb;
            const float sc = ue4m3_host(sb) * gscale;
            for (int i = 0; i < 16; i += 2) {
                const int c0 = code_d(rng), c1 = code_d(rng);
                h_planes[(size_t) r * (size_t) (K / 2) + (size_t) (g * 8 + i / 2)] = (uint8_t) (c0 | (c1 << 4));
                if (r < V) {
                    W[(size_t) r * (size_t) K + (size_t) (g * 16 + i)] = e2m1_val(c0) * sc;
                    W[(size_t) r * (size_t) K + (size_t) (g * 16 + i + 1)] = e2m1_val(c1) * sc;
                }
            }
        }
    }

    // Create activations x[n_rows][K] biased toward distinct target vocab rows (including hot chunk < 1024 and high IDs)
    std::vector<__nv_bfloat16> h_x((size_t) n_rows * (size_t) K);
    std::vector<float> x_f((size_t) n_rows * (size_t) K);
    std::vector<int32_t> h_picks((size_t) n_rows, 0);
    for (int r = 0; r < n_rows; ++r) {
        const int fav0 = (r % 2 == 0) ? (r * 7 + 5) % std::min(V, 1024) : (V - 1 - r * 13);
        const int fav1 = (fav0 + 17) % V;
        h_picks[(size_t) r] = (fav0 + 3) % V;
        for (int k = 0; k < K; ++k) {
            float v = 0.25f * x_d(rng) + 0.55f * W[(size_t) fav0 * (size_t) K + (size_t) k] +
                      0.35f * W[(size_t) fav1 * (size_t) K + (size_t) k];
            h_x[(size_t) r * (size_t) K + (size_t) k] = __float2bfloat16(v);
            x_f[(size_t) r * (size_t) K + (size_t) k] = __bfloat162float(h_x[(size_t) r * (size_t) K + (size_t) k]);
        }
    }

    // Exact host reference logits and top-4
    std::vector<int32_t> ref_top4((size_t) n_rows * 4);
    std::vector<float> ref_lp0((size_t) n_rows, 0.f);
    std::vector<float> ref_pick_lp((size_t) n_rows, 0.f);
    for (int r = 0; r < n_rows; ++r) {
        std::vector<std::pair<float, int32_t>> sc((size_t) V);
        double mx = -1e30;
        for (int v = 0; v < V; ++v) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double) W[(size_t) v * (size_t) K + (size_t) k] * (double) x_f[(size_t) r * (size_t) K + (size_t) k];
            sc[(size_t) v] = {(float) acc, v};
            mx = std::max(mx, acc);
        }
        double z = 0.0;
        for (int v = 0; v < V; ++v) z += std::exp((double) sc[(size_t) v].first - mx);
        const double lse = mx + std::log(z);
        ref_pick_lp[(size_t) r] = (float) ((double) sc[(size_t) h_picks[(size_t) r]].first - lse);
        std::partial_sort(sc.begin(), sc.begin() + 4, sc.end(), [](auto a, auto b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        for (int k = 0; k < 4; ++k) ref_top4[(size_t) r * 4 + (size_t) k] = sc[(size_t) k].second;
        ref_lp0[(size_t) r] = (float) ((double) sc[0].first - lse);
    }

    uint8_t* d_planes = nullptr;
    float* d_gs = nullptr;
    __nv_bfloat16* d_x = nullptr;
    int32_t* d_picks = nullptr;
    void* d_screen = nullptr;
    void* d_scratch = nullptr;
    float* d_lp = nullptr;

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    cudaMalloc(&d_planes, plane_bytes);
    cudaMalloc(&d_gs, sizeof(float));
    cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_picks, h_picks.size() * sizeof(int32_t));
    cudaMalloc(&d_screen, mg::nvfp4_head_screen_bytes(V_pad, K));
    cudaMalloc(&d_scratch, mg::nvfp4_head_screen_scratch_bytes(n_rows, V_pad, K));
    cudaMalloc(&d_lp, (size_t) n_rows * (size_t) bk::kLogprobStride * sizeof(float));

    cudaMemcpy(d_planes, h_planes.data(), plane_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gs, &gscale, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_picks, h_picks.data(), h_picks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    mg::Nvfp4HeadScreen scr;
    mg::nvfp4_head_screen_pack(d_planes, d_gs, V_pad, K, d_screen, scr, st);
    cudaMemsetAsync(d_lp, 0, (size_t) n_rows * (size_t) bk::kLogprobStride * sizeof(float), st);
    {
        bk::PdlScope pdl(true, true);
        mg::nvfp4_head_screen_logprobs(scr, d_planes, d_gs, d_x, n_rows, V, with_picks ? d_picks : nullptr, top_k, d_lp, d_scratch, st);
    }
    cudaStreamSynchronize(st);

    std::vector<float> h_lp((size_t) n_rows * (size_t) bk::kLogprobStride);
    cudaMemcpy(h_lp.data(), d_lp, h_lp.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool top4_ok = true;
    bool finite_ok = true;
    float max_lp_err = 0.f;
    for (int r = 0; r < n_rows; ++r) {
        const float* row = h_lp.data() + (size_t) r * (size_t) bk::kLogprobStride;
        for (int k = 0; k < top_k; ++k) {
            int32_t id = 0;
            std::memcpy(&id, row + 2 + 2 * k, 4);
            const float lp = row[3 + 2 * k];
            if (id < 0 || id >= V || !std::isfinite(lp)) finite_ok = false;
            if (k < 4 && id != ref_top4[(size_t) r * 4 + (size_t) k]) top4_ok = false;
        }
        max_lp_err = std::max(max_lp_err, std::fabs(row[3] - ref_lp0[(size_t) r]));
        if (with_picks) max_lp_err = std::max(max_lp_err, std::fabs(row[0] - ref_pick_lp[(size_t) r]));
    }
    char label[128];
    std::snprintf(label, sizeof label, "case V=%d/%d K=%d rows=%d picks=%d: top4 exact, finite, lp_err=%.4f",
                  V, V_pad, K, n_rows, (int) with_picks, max_lp_err);
    check(top4_ok && finite_ok && max_lp_err < 0.25f, label);

    if (test_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        {
            bk::PdlScope pdl(true, true);
            mg::nvfp4_head_screen_logprobs(scr, d_planes, d_gs, d_x, n_rows, V, with_picks ? d_picks : nullptr, top_k, d_lp, d_scratch, st);
        }
        cudaStreamEndCapture(st, &graph);
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaMemsetAsync(d_lp, 0, h_lp.size() * sizeof(float), st);
        cudaGraphLaunch(exec, st);
        cudaStreamSynchronize(st);
        std::vector<float> g_lp(h_lp.size());
        cudaMemcpy(g_lp.data(), d_lp, g_lp.size() * sizeof(float), cudaMemcpyDeviceToHost);
        check(std::memcmp(h_lp.data(), g_lp.data(), h_lp.size() * sizeof(float)) == 0,
              "CUDA graph capture/replay matches eager run bit-for-bit");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // Also test two-stage verify head (nvfp4_head_screen_verify): top-4 exact + exact softcapped values + graph parity
    {
        const float out_mult = 1.0f, softcap = 30.0f;
        float* d_logits = nullptr;
        cudaMalloc(&d_logits, (size_t) n_rows * (size_t) V * sizeof(float));
        {
            bk::PdlScope pdl(true, true);
            mg::nvfp4_head_screen_verify(scr, d_planes, d_gs, d_x, n_rows, V, out_mult, softcap, d_logits, d_scratch, st);
        }
        cudaStreamSynchronize(st);
        std::vector<float> h_log((size_t) n_rows * (size_t) V);
        cudaMemcpy(h_log.data(), d_logits, h_log.size() * sizeof(float), cudaMemcpyDeviceToHost);

        bool v_top4_ok = true;
        float v_max_err = 0.f;
        for (int r = 0; r < n_rows; ++r) {
            std::vector<std::pair<float, int32_t>> got((size_t) V);
            for (int v = 0; v < V; ++v) got[(size_t) v] = {h_log[(size_t) r * (size_t) V + (size_t) v], v};
            std::partial_sort(got.begin(), got.begin() + 4, got.end(), [](auto a, auto b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < 4; ++k) {
                if (got[(size_t) k].second != ref_top4[(size_t) r * 4 + (size_t) k]) v_top4_ok = false;
                double acc = 0.0;
                const int32_t tok = got[(size_t) k].second;
                for (int kk = 0; kk < K; ++kk)
                    acc += (double) W[(size_t) tok * (size_t) K + (size_t) kk] * (double) x_f[(size_t) r * (size_t) K + (size_t) kk];
                const float ref_sc = softcap * std::tanh((float) acc * out_mult / softcap);
                v_max_err = std::max(v_max_err, std::fabs(got[(size_t) k].first - ref_sc));
            }
        }
        char vlabel[128];
        std::snprintf(vlabel, sizeof vlabel, "verify V=%d/%d K=%d rows=%d: top4 exact, max_err=%.5f", V, V_pad, K, n_rows, v_max_err);
        check(v_top4_ok && v_max_err < 1e-3f, vlabel);

        int32_t* d_greedy = nullptr;
        cudaMalloc(&d_greedy, (size_t) n_rows * sizeof(int32_t));
        cudaMemsetAsync(d_greedy, 0xff, (size_t) n_rows * sizeof(int32_t), st);
        {
            bk::PdlScope pdl(true, true);
            mg::nvfp4_head_screen_verify(scr, d_planes, d_gs, d_x, n_rows, V, out_mult, softcap, nullptr, d_scratch, st, d_greedy);
        }
        cudaStreamSynchronize(st);
        std::vector<int32_t> h_greedy((size_t) n_rows);
        cudaMemcpy(h_greedy.data(), d_greedy, (size_t) n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost);
        bool v_greedy_ok = true;
        for (int r = 0; r < n_rows; ++r)
            if (h_greedy[(size_t) r] != ref_top4[(size_t) r * 4]) v_greedy_ok = false;
        check(v_greedy_ok, "verify greedy argmax matches exact top-1 without full logits");

        if (test_graph) {
            cudaGraph_t vg = nullptr;
            cudaGraphExec_t ve = nullptr;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            {
                bk::PdlScope pdl(true, true);
                mg::nvfp4_head_screen_verify(scr, d_planes, d_gs, d_x, n_rows, V, out_mult, softcap, d_logits, d_scratch, st);
            }
            cudaStreamEndCapture(st, &vg);
            cudaGraphInstantiate(&ve, vg, nullptr, nullptr, 0);
            cudaMemsetAsync(d_logits, 0, h_log.size() * sizeof(float), st);
            cudaGraphLaunch(ve, st);
            cudaStreamSynchronize(st);
            std::vector<float> g_log(h_log.size());
            cudaMemcpy(g_log.data(), d_logits, g_log.size() * sizeof(float), cudaMemcpyDeviceToHost);
            check(std::memcmp(h_log.data(), g_log.data(), h_log.size() * sizeof(float)) == 0,
                  "verify CUDA graph capture/replay matches eager run bit-for-bit");
            cudaGraphExecDestroy(ve);
            cudaGraphDestroy(vg);

            cudaGraph_t gg = nullptr;
            cudaGraphExec_t ge = nullptr;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            {
                bk::PdlScope pdl(true, true);
                mg::nvfp4_head_screen_verify(scr, d_planes, d_gs, d_x, n_rows, V, out_mult, softcap, nullptr, d_scratch, st, d_greedy);
            }
            cudaStreamEndCapture(st, &gg);
            cudaGraphInstantiate(&ge, gg, nullptr, nullptr, 0);
            cudaMemsetAsync(d_greedy, 0xff, (size_t) n_rows * sizeof(int32_t), st);
            cudaGraphLaunch(ge, st);
            cudaStreamSynchronize(st);
            std::vector<int32_t> g_greedy((size_t) n_rows);
            cudaMemcpy(g_greedy.data(), d_greedy, (size_t) n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost);
            check(g_greedy == h_greedy, "verify greedy CUDA graph capture/replay matches eager run bit-for-bit");
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(gg);
        }
        cudaFree(d_greedy);
        cudaFree(d_logits);
    }

    cudaFree(d_planes);
    cudaFree(d_gs);
    cudaFree(d_x);
    cudaFree(d_picks);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_lp);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major < 12) {
        std::printf("skip: requires sm_120+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }
    run_case(2000, 2048, 2048, 1, 16, true, false);
    run_case(2000, 2048, 2048, 7, 16, false, false);
    run_case(4000, 4096, 4096, 15, 32, true, true);
    run_case(4000, 4096, 4096, 23, 16, false, true);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
