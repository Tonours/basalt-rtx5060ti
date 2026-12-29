// tests/models/mistral5/head_screen_test.cu - parity, batch-invariance, missed-mass, and microbench test for Mistral 5's
// 1-bit Hadamard verify head + sample_lists direct candidate draw.
#include "basalt/models/mistral5/head_screen.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;

namespace {

constexpr int kMxBlock = 132;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float ue8m0_to_f32(uint8_t u) {
    uint32_t bits = (uint32_t) u << 23;
    if (u == 0) bits = 0x00400000u;
    if (u == 0xff) bits = 0u;
    float f = 0.f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float e4m3_to_f32(uint8_t c) {
    __nv_fp8_storage_t s = c;
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3)));
}

uint8_t f32_to_e4m3(float v) {
    return (uint8_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// Pack random float matrix [V][K] into MXFP8 [V][K/128 * 132] on host.
void pack_mxfp8(const std::vector<float>& w, int V, int K, std::vector<uint8_t>& out) {
    const size_t rb = (size_t) (K / 128) * kMxBlock;
    out.assign((size_t) V * rb, 0);
    for (int r = 0; r < V; ++r) {
        uint8_t* dst = out.data() + (size_t) r * rb;
        const float* src = w.data() + (size_t) r * K;
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = dst + (size_t) b * kMxBlock;
            for (int g = 0; g < 4; ++g) {
                const float* seg = src + b * 128 + g * 32;
                float amax = 0.f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(seg[i]));
                int e = amax > 0.f ? (int) std::ceil(std::log2((double) amax / 448.0)) + 127 : 127;
                e = std::clamp(e, 1, 254);
                blk[g] = (uint8_t) e;
                const float inv = 1.f / ue8m0_to_f32((uint8_t) e);
                for (int i = 0; i < 32; ++i) blk[4 + 32 * g + i] = f32_to_e4m3(seg[i] * inv);
            }
        }
    }
}

// Plain CPU FP64 reference dot product of MXFP8 row `tok` with Q8_1 column `xq_col`.
double cpu_ref_dot(const uint8_t* mxfp8_row, const uint8_t* xq_col, int K) {
    double acc = 0.0;
    const int nb = K / 32;
    for (int u = 0; u < nb; ++u) {
        const uint8_t* blk = mxfp8_row + (size_t) (u >> 2) * kMxBlock;
        const double dw = (double) ue8m0_to_f32(blk[u & 3]);
        const uint8_t* qa = blk + 4 + 32 * (u & 3);
        const uint8_t* xb = xq_col + (size_t) u * 36;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, xb, 2);
        const double dx = (double) __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(xb + 4);
        double dot = 0.0;
        for (int i = 0; i < 32; ++i) dot += (double) e4m3_to_f32(qa[i]) * (double) qs[i];
        acc += (dx * dw) * dot;
    }
    return acc;
}

int run_geom(int K, int V, int rows, bool bench) {
    std::printf("Testing mx_head_screen K=%d V=%d rows=%d...\n", K, V, rows);
    std::mt19937 rng(42 + K + V);
    std::normal_distribution<float> nd(0.f, 0.06f * std::sqrt(3072.f / (float) K));
    std::vector<float> h_w((size_t) V * K);
    for (float& v : h_w) v = nd(rng);
    // Add shared mean shift (tests centering).
    std::vector<float> mean(K);
    for (float& v : mean) v = nd(rng) * 2.f;
    for (int r = 0; r < V; ++r)
        for (int c = 0; c < K; ++c) h_w[(size_t) r * K + c] += mean[c];

    std::vector<uint8_t> h_mx;
    pack_mxfp8(h_w, V, K, h_mx);

    // Build realistic peaked inputs: linear combination of 8 correlated target tokens (realistic LLM top-k tail) + noise.
    std::vector<float> h_x((size_t) rows * K);
    for (int r = 0; r < rows; ++r) {
        std::fill(h_x.begin() + (size_t) r * K, h_x.begin() + (size_t) (r + 1) * K, 0.f);
        const float wt[8] = {1.10f, 0.95f, 0.85f, 0.78f, 0.72f, 0.66f, 0.60f, 0.55f};
        for (int j = 0; j < 8; ++j) {
            const int tj = (r * 997 + j * 1301 + 13) % V;
            for (int c = 0; c < K; ++c) h_x[(size_t) r * K + c] += wt[j] * (h_w[(size_t) tj * K + c] - mean[c]);
        }
        for (int c = 0; c < K; ++c) h_x[(size_t) r * K + c] += nd(rng) * 0.25f;
    }

    uint8_t *d_head = nullptr, *d_scr_buf = nullptr, *d_work = nullptr, *d_cand_buf = nullptr;
    float *d_x = nullptr, *d_ref = nullptr;
    void* d_xq = nullptr;
    int32_t *d_greedy = nullptr, *d_pick_lists = nullptr, *d_pick_full = nullptr;
    const size_t q8_bytes = (size_t) rows * (size_t) (K / 32) * 36;
    check_cuda(cudaMalloc(&d_head, h_mx.size()), "d_head");
    check_cuda(cudaMalloc(&d_scr_buf, m5::mx_head_screen_bytes(K, V)), "d_scr_buf");
    check_cuda(cudaMalloc(&d_work, m5::mx_head_screen_scratch_bytes(K)), "d_work");
    check_cuda(cudaMalloc(&d_cand_buf, m5::mx_head_candidates_bytes(rows)), "d_cand_buf");
    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
    check_cuda(cudaMalloc(&d_xq, q8_bytes), "d_xq");
    check_cuda(cudaMalloc(&d_ref, (size_t) std::max(rows, 16) * (size_t) V * sizeof(float)), "d_ref");
    check_cuda(cudaMalloc(&d_greedy, (size_t) rows * sizeof(int32_t)), "d_greedy");
    check_cuda(cudaMalloc(&d_pick_lists, (size_t) rows * sizeof(int32_t)), "d_pick_lists");
    check_cuda(cudaMalloc(&d_pick_full, (size_t) rows * sizeof(int32_t)), "d_pick_full");

    check_cuda(cudaMemcpy(d_head, h_mx.data(), h_mx.size(), cudaMemcpyHostToDevice), "copy head");
    check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "stream");

    m5::MxHeadScreen screen;
    m5::mx_head_screen_pack(d_head, K, V, d_scr_buf, screen, st);

    bk::native_quantize_q8_1(d_x, d_xq, K, rows, st);
    std::vector<uint8_t> h_xq(q8_bytes);
    check_cuda(cudaMemcpyAsync(h_xq.data(), d_xq, q8_bytes, cudaMemcpyDeviceToHost, st), "copy xq");

    // Exact full-vocab reference via native_mxfp8_mmvq.
    bk::native_mxfp8_mmvq(d_head, d_xq, d_ref, K, V, rows, st);
    std::vector<float> h_ref((size_t) rows * (size_t) V);
    check_cuda(cudaMemcpyAsync(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "copy ref");
    check_cuda(cudaStreamSynchronize(st), "sync ref");

    // Run 1-bit Hadamard verify head (reusing d_ref as idle hits buffer, just like Session::logits_).
    m5::HeadCandidates cand = m5::mx_head_candidates(d_cand_buf, rows);
    m5::mx_head_screen_verify(screen, d_head, d_x, d_xq, rows, V, cand, d_work, d_ref, st, d_greedy);
    std::vector<int32_t> h_ids((size_t) rows * m5::kHeadCandidates);
    std::vector<float> h_logits((size_t) rows * m5::kHeadCandidates);
    std::vector<int32_t> h_n((size_t) rows);
    std::vector<int32_t> h_greedy((size_t) rows);
    check_cuda(cudaMemcpyAsync(h_ids.data(), cand.ids, h_ids.size() * 4, cudaMemcpyDeviceToHost, st), "copy ids");
    check_cuda(cudaMemcpyAsync(h_logits.data(), cand.logits, h_logits.size() * 4, cudaMemcpyDeviceToHost, st), "copy logits");
    check_cuda(cudaMemcpyAsync(h_n.data(), cand.n, h_n.size() * 4, cudaMemcpyDeviceToHost, st), "copy n");
    check_cuda(cudaMemcpyAsync(h_greedy.data(), d_greedy, h_greedy.size() * 4, cudaMemcpyDeviceToHost, st), "copy greedy");
    check_cuda(cudaStreamSynchronize(st), "sync verify");

    int bad = 0;
    float max_mmvq_diff = 0.f;
    double max_cpu_abs = 0.0, max_cpu_rel = 0.0;
    double missed_mass_t06 = 0.0, missed_mass_t10 = 0.0;
    const size_t rb = (size_t) (K / 128) * kMxBlock;
    const size_t q8_row_bytes = (size_t) (K / 32) * 36;

    for (int r = 0; r < rows; ++r) {
        const int n = h_n[r];
        if (n < m5::kHeadLeast || n > m5::kHeadCandidates) {
            std::fprintf(stderr, "  FAIL row %d: candidate count %d outside [%d, %d]\n", r, n, m5::kHeadLeast,
                         m5::kHeadCandidates);
            ++bad;
        }
        // Check exact argmax match against full native_mxfp8_mmvq.
        const float* ref_row = h_ref.data() + (size_t) r * V;
        int ref_best = 0;
        for (int v = 1; v < V; ++v)
            if (ref_row[v] > ref_row[ref_best]) ref_best = v;
        if (h_greedy[r] != ref_best) {
            std::fprintf(stderr, "  FAIL row %d: greedy %d != ref %d (%.6f vs %.6f)\n", r, h_greedy[r], ref_best,
                         ref_row[h_greedy[r]], ref_row[ref_best]);
            ++bad;
        }
        std::vector<uint8_t> kept((size_t) V, 0);
        for (int i = 0; i < n; ++i) {
            const int id = h_ids[(size_t) r * m5::kHeadCandidates + i];
            const float val = h_logits[(size_t) r * m5::kHeadCandidates + i];
            if (id < 0 || id >= V || kept[(size_t) id]) {
                std::fprintf(stderr, "  FAIL row %d: bad/dup id %d\n", r, id);
                ++bad;
                break;
            }
            kept[(size_t) id] = 1;
            const float diff = std::fabs(val - ref_row[id]);
            max_mmvq_diff = std::max(max_mmvq_diff, diff);
            if (i < 16) {
                const double cpu = cpu_ref_dot(h_mx.data() + (size_t) id * rb, h_xq.data() + (size_t) r * q8_row_bytes, K);
                const double ad = std::fabs((double) val - cpu);
                const double rd = ad / std::max(1.0, std::fabs(cpu));
                max_cpu_abs = std::max(max_cpu_abs, ad);
                max_cpu_rel = std::max(max_cpu_rel, rd);
            }
        }
        // Missed mass under top_k=64 at T=0.6 and T=1.0.
        std::vector<int> idx(V);
        for (int v = 0; v < V; ++v) idx[v] = v;
        std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                          [&](int a, int b) { return ref_row[a] > ref_row[b] || (ref_row[a] == ref_row[b] && a < b); });
        const float mx = ref_row[idx[0]];
        for (double temp : {0.6, 1.0}) {
            double total = 0.0, miss = 0.0;
            for (int j = 0; j < 64; ++j) {
                const double p = std::exp((double) (ref_row[idx[j]] - mx) / temp);
                total += p;
                if (!kept[(size_t) idx[j]]) miss += p;
            }
            if (temp < 0.8) missed_mass_t06 += miss / total;
            else missed_mass_t10 += miss / total;
        }
    }
    missed_mass_t06 /= rows;
    missed_mass_t10 /= rows;
    std::printf("  mmvq_max_diff=%.3e cpu_fp64_max_abs=%.3e rel=%.3e missed_mass(T=0.6,k=64)=%.3e (T=1.0,k=64)=%.3e\n",
                max_mmvq_diff, max_cpu_abs, max_cpu_rel, missed_mass_t06, missed_mass_t10);
    if (max_mmvq_diff > 1e-6f) {
        std::fprintf(stderr, "  FAIL: candidate logits differ from native_mxfp8_mmvq (max_diff=%.3e > 1e-6)\n", max_mmvq_diff);
        ++bad;
    }
    if (max_cpu_rel > 1e-5) {
        std::fprintf(stderr, "  FAIL: CPU FP64 relative error %.3e > 1e-5\n", max_cpu_rel);
        ++bad;
    }
    if (missed_mass_t10 > 1e-3) {
        std::fprintf(stderr, "  FAIL: missed mass %.3e > 1e-3\n", missed_mass_t10);
        ++bad;
    }

    // Verify sample_lists matches sample_tokens on full logits with -inf outside candidates (temp=0.8, top_k=64).
    std::vector<float> h_masked((size_t) rows * V, -INFINITY);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < h_n[r]; ++i) {
            const int id = h_ids[(size_t) r * m5::kHeadCandidates + i];
            h_masked[(size_t) r * V + id] = h_logits[(size_t) r * m5::kHeadCandidates + i];
        }
    check_cuda(cudaMemcpy(d_ref, h_masked.data(), h_masked.size() * sizeof(float), cudaMemcpyHostToDevice), "copy masked");
    bk::SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 0.8f;
    sp.top_k = 64;
    sp.top_p = 0.95f;
    sp.seed = 12345;
    sp.counter = 7;
    bk::sample_lists(cand.ids, cand.logits, cand.n, m5::kHeadCandidates, rows, V, sp, d_pick_lists, st);
    bk::sample_tokens(d_ref, rows, V, nullptr, 0, sp, d_pick_full, st);
    std::vector<int32_t> p_lists(rows), p_full(rows);
    check_cuda(cudaMemcpyAsync(p_lists.data(), d_pick_lists, (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "p_lists");
    check_cuda(cudaMemcpyAsync(p_full.data(), d_pick_full, (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "p_full");
    check_cuda(cudaStreamSynchronize(st), "sync sample");
    for (int r = 0; r < rows; ++r) {
        if (p_lists[r] != p_full[r]) {
            std::fprintf(stderr, "  FAIL row %d: sample_lists %d != sample_tokens %d\n", r, p_lists[r], p_full[r]);
            ++bad;
        }
    }

    // Batch-width & row-position invariance: re-run row 0 and last row alone (n_rows=1), compare greedy & sample_lists.
    for (int solo_r : {0, rows - 1}) {
        m5::mx_head_screen_verify(screen, d_head, d_x + (size_t) solo_r * K,
                                  static_cast<const uint8_t*>(d_xq) + (size_t) solo_r * q8_row_bytes, 1, V, cand, d_work,
                                  d_ref, st, d_greedy);
        bk::SamplerParams sp1 = sp;
        sp1.counter = sp.counter + (uint64_t) solo_r;
        bk::sample_lists(cand.ids, cand.logits, cand.n, m5::kHeadCandidates, 1, V, sp1, d_pick_lists, st);
        int32_t g1 = -1, s1 = -1;
        check_cuda(cudaMemcpyAsync(&g1, d_greedy, 4, cudaMemcpyDeviceToHost, st), "g1");
        check_cuda(cudaMemcpyAsync(&s1, d_pick_lists, 4, cudaMemcpyDeviceToHost, st), "s1");
        check_cuda(cudaStreamSynchronize(st), "sync solo");
        if (g1 != h_greedy[solo_r] || s1 != p_lists[solo_r]) {
            std::fprintf(stderr, "  FAIL invariance row %d: greedy %d vs %d, sampled %d vs %d\n", solo_r, g1,
                         h_greedy[solo_r], s1, p_lists[solo_r]);
            ++bad;
        }
    }

    if (bench) {
        cudaEvent_t e0, e1;
        check_cuda(cudaEventCreate(&e0), "e0");
        check_cuda(cudaEventCreate(&e1), "e1");
        for (int i = 0; i < 5; ++i)
            m5::mx_head_screen_verify(screen, d_head, d_x, d_xq, rows, V, cand, d_work, d_ref, st, d_greedy);
        check_cuda(cudaStreamSynchronize(st), "warmup");
        constexpr int kIters = 50;
        check_cuda(cudaEventRecord(e0, st), "rec0");
        for (int i = 0; i < kIters; ++i)
            m5::mx_head_screen_verify(screen, d_head, d_x, d_xq, rows, V, cand, d_work, d_ref, st, d_greedy);
        check_cuda(cudaEventRecord(e1, st), "rec1");
        check_cuda(cudaEventSynchronize(e1), "sync bench");
        float ms = 0.f;
        check_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        const double us = ms * 1000.0 / kIters;
        const double bytes = (double) m5::mx_head_screen_bytes(K, V) + (double) rows * 600.0 * (double) rb;
        std::printf("  bench %d rows (V=%d, K=%d): %.1f us/call (eff %.1f GB/s, copy %.1f MiB)\n", rows, V, K, us,
                    bytes / us / 1000.0, (double) m5::mx_head_screen_bytes(K, V) / 1048576.0);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }

    cudaStreamDestroy(st);
    cudaFree(d_head);
    cudaFree(d_scr_buf);
    cudaFree(d_work);
    cudaFree(d_cand_buf);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_ref);
    cudaFree(d_greedy);
    cudaFree(d_pick_lists);
    cudaFree(d_pick_full);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;
    int bad = 0;
    bad += run_geom(3072, 131072, 16, bench);
    bad += run_geom(3072, 131072, 20, false);
    bad += run_geom(2048, 32768, 5, false);
    std::printf(bad ? "mistral5_head_screen_test FAIL (%d)\n" : "mistral5_head_screen_test OK\n", bad);
    return bad ? 1 : 0;
}
