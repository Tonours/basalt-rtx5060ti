// tests/models/mistral5/routed_prefill_test.cpp - CPU unit tests for cold-start routed prefill probing,
// Turn 1 / Turn 2 routed_pays crossover, 32-row solo window steps, and --reproducible invariance.
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/routed_split.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace m5 = basalt::models::mistral5;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

struct StepCut {
    int rows = 0;
    bool window = false;
    bool routed = false;
};

// Mirrors Session::prefill_chunk + Session::prefill_step cut selection for solo single-card requests.
std::vector<StepCut> plan_solo_prefill_steps(int n_tokens, int verify_rows, bool routed_ready, bool reproducible,
                                             bool tier_frozen, const auto& routed_pays_fn) {
    std::vector<StepCut> steps;
    const int base_rows = 16;
    const int win_rows = m5::prefill_step_window_rows(verify_rows, base_rows, reproducible, tier_frozen);
    const int chunk_from = m5::prompt_chunk_from(false, false, base_rows, routed_ready && !reproducible && !tier_frozen);
    constexpr int kMaxChunk = m5::kRoutedRows;
    constexpr int kPassLimit = 4;
    const int last = n_tokens % kMaxChunk;
    const int rides = n_tokens > last && last > chunk_from && last <= 4096 ? last : 0;
    for (int t0 = 0; t0 < n_tokens;) {
        const int left = n_tokens - t0;
        const int tail = left % kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from ? left - tail : left;
        const int rem = bulk % kMaxChunk;
        const int ride = bulk > rem && rem > 0 && rem <= rides ? rem : 0;
        const int chunks = (bulk - ride + kMaxChunk - 1) / kMaxChunk;
        const int passes_left = (chunks + kPassLimit - 1) / kPassLimit;
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * kMaxChunk + (passes_left == 1 ? ride : 0));
        if (n <= chunk_from) {
            n = std::min(win_rows, n);
            steps.push_back({n, true, false});
        } else {
            const bool is_routed = routed_ready && !reproducible && !tier_frozen && n <= kMaxChunk && routed_pays_fn(n);
            if (is_routed) n = std::min(n, kMaxChunk);
            steps.push_back({n, false, is_routed});
        }
        t0 += n;
    }
    return steps;
}

void test_cold_pool_probe() {
    cpu::ExpertPool pool(4);
    check(pool.multi_bytes == 0, "fresh ExpertPool starts with multi_bytes == 0");

    constexpr int kLatent = 768, kFf = 4096, kBlobs = 6;
    cpu::NativeFmt fmt{};
    std::string err;
    check(cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kLatent, kFf, fmt, err), "gateless MXFP4 native_fmt");
    cpu::native_fmt_gateless(fmt, 16.0f);

    std::vector<std::vector<uint8_t>> blobs(kBlobs, std::vector<uint8_t>(fmt.bytes, 0));
    uint32_t rng = 0x12345678u;
    for (int b = 0; b < kBlobs; ++b) {
        for (size_t i = 0; i + 4 <= fmt.bytes; i += 4) {
            rng = rng * 1664525u + 1013904223u;
            std::memcpy(blobs[(size_t) b].data() + i, &rng, 4);
        }
        const size_t up_blks = (size_t) kFf * (kLatent / 32);
        const size_t dn_blks = (size_t) kLatent * (kFf / 32);
        for (size_t k = 0; k < up_blks; ++k) blobs[(size_t) b][fmt.up_off + k * 17] = 123;
        for (size_t k = 0; k < dn_blks; ++k) blobs[(size_t) b][fmt.down_off + k * 17] = 123;
    }

    const int nt = cpu::MAXT;
    const size_t act_stride = std::max(m5::routed_act_stride(kLatent), (fmt.act_bytes + 63) & ~(size_t) 63);
    std::vector<float> lat((size_t) nt * kLatent);
    std::vector<uint8_t> acts((size_t) nt * act_stride, 0);
    std::vector<float> out((size_t) kBlobs * nt * kLatent, 0.f);
    for (int i = 0; i < nt * kLatent; ++i) {
        rng = rng * 1664525u + 1013904223u;
        lat[(size_t) i] = ((int32_t) (rng >> 16) - 32768) * (1.0f / 32768.0f);
    }
    for (int r = 0; r < nt; ++r)
        cpu::native_quant_act(fmt, lat.data() + (size_t) r * kLatent, acts.data() + (size_t) r * act_stride);

    std::vector<cpu::ExpertJobMulti> jobs(kBlobs);
    for (int i = 0; i < kBlobs; ++i) {
        jobs[(size_t) i].blob = blobs[(size_t) i].data();
        jobs[(size_t) i].nt = nt;
        for (int r = 0; r < nt; ++r) {
            jobs[(size_t) i].nact[r] = acts.data() + (size_t) r * act_stride;
            jobs[(size_t) i].out[r] = out.data() + ((size_t) i * nt + (size_t) r) * kLatent;
        }
    }

    const double saved_gu = pool.ms_multi_gu, saved_q = pool.ms_multi_q, saved_dn = pool.ms_multi_down;
    const int64_t saved_bytes = pool.multi_bytes;
    pool.run_split_multi_native(fmt, jobs.data(), 2);
    const auto t0 = std::chrono::steady_clock::now();
    pool.run_split_multi_native(fmt, jobs.data() + 2, kBlobs - 2);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pool.ms_multi_gu = saved_gu, pool.ms_multi_q = saved_q, pool.ms_multi_down = saved_dn;
    pool.multi_bytes = saved_bytes;

    const double job_ms = ms / (double) (kBlobs - 2);
    check(job_ms > 0.0 && std::isfinite(job_ms), "cold ExpertPool probe measures positive finite job_ms");
    check(pool.multi_bytes == 0, "cold ExpertPool probe restores pool counters cleanly");
    bool any_nonzero = false;
    for (size_t i = (size_t) 2 * nt * kLatent; i < out.size(); ++i) any_nonzero = any_nonzero || std::fabs(out[i]) > 0.f;
    check(any_nonzero, "cold ExpertPool probe exercises non-zero down projection");
}

void test_cold_and_warm_crossover() {
    constexpr int NL = 28, NE = 512, USED = 10, ON = 84, OFF = NE - ON, JOB = 8;
    constexpr uint64_t BLOB = 3342336, MiB = 1ull << 20;
    constexpr double COPY_MS = 0.139, JOB_MS = 0.055;

    m5::RoutedChoices choices;
    choices.open(NL, NE, USED);
    for (int l = 0; l < NL; ++l) choices.seed_ranked(l, [](int r) { return r; });
    std::vector<uint8_t> off_mask(NE, 0);
    for (int e = ON; e < NE; ++e) off_mask[(size_t) e] = 1;

    const uint64_t d2h_b = (uint64_t) (USED + 768) * 4;
    const double cold_slope = m5::routed_cold_card_slope_ms(46, d2h_b, BLOB, COPY_MS);
    double card_ms = 0, card_rows = 0, card_reads = 0;
    const auto eval_pays = [&](int rows) {
        const double card_layer =
            card_rows > 0 ? m5::routed_measured_card_layer_ms(rows, card_ms, card_rows, card_reads, cold_slope)
                          : m5::routed_cold_card_layer_ms(rows, 46, d2h_b, BLOB, COPY_MS);
        const int staged = m5::routed_pass_staged(OFF, 0, OFF, NL, NE, 0, 2600 * MiB, BLOB, 3600 * MiB);
        double split_sum = 0, copies_sum = 0;
        for (int l = 0; l < NL; ++l) {
            const m5::RoutedSplit sp =
                choices.expect(l, off_mask.data(), rows, std::min(OFF, m5::RoutedStage::kOwn), JOB, COPY_MS, JOB_MS, 0);
            split_sum += m5::routed_layer_ms(sp, COPY_MS, JOB_MS);
            copies_sum += m5::pass_layer_ms(OFF, staged, COPY_MS, COPY_MS);
        }
        return m5::routed_pays(split_sum, NL * card_layer, copies_sum);
    };

    // Cold Turn 1: selective routed prefill pays from 65 through 6,500 tokens, full-layer DMA wins at 16,384+.
    for (int s : {65, 96, 160, 320, 512, 1024, 2048, 4096, 6500})
        check(eval_pays(s), "cold Turn 1 routed_pays is true for short and medium prompts");
    check(!eval_pays(16384), "cold Turn 1 routed_pays is false at 16,384 tokens (full-layer DMA)");

    // Simulate a short 80-row Turn 1 routed read sampled from the Zipfian expert rank distribution.
    std::vector<double> cdf(NE, 0.0);
    double wsum = 0.0;
    for (int e = 0; e < NE; ++e) {
        wsum += 1.0 / ((double) e + 8.0);
        cdf[(size_t) e] = wsum;
    }
    std::vector<int> turn1_chosen(NE, 0);
    uint32_t lcg = 42u;
    for (int r = 0; r < 80; ++r) {
        int picked = 0;
        std::vector<uint8_t> seen_e(NE, 0);
        while (picked < USED) {
            lcg = lcg * 1664525u + 1013904223u;
            const double u = ((double) (lcg >> 8) / 16777216.0) * wsum;
            const int e = (int) (std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
            const int idx = std::clamp(e, 0, NE - 1);
            if (!seen_e[(size_t) idx]) {
                seen_e[(size_t) idx] = 1;
                ++turn1_chosen[(size_t) idx];
                ++picked;
            }
        }
    }
    for (int l = 0; l < NL; ++l) choices.saw(l, turn1_chosen, 80, 1.2);
    card_ms = m5::routed_cold_card_layer_ms(80, 46, (uint64_t) (USED + 768) * 4, BLOB, COPY_MS);
    card_rows = 80.0;
    card_reads = 1.0;

    // Turn 2 after a short Turn 1: medium 200-token and 5,000-token turns still pay as routed, 16K stays full-layer DMA.
    check(eval_pays(200), "Turn 2 200-row read pays after short Turn 1");
    check(eval_pays(5000), "Turn 2 5,000-row read pays after short Turn 1");
    check(!eval_pays(16384), "Turn 2 16,384-row read stays full-layer pass");

    // Step/chunk planner audit across 1..65,536 rows and --reproducible invariance.
    {
        const auto s24 = plan_solo_prefill_steps(24, 32, true, false, false, eval_pays);
        check(s24.size() == 1 && s24[0].window && s24[0].rows == 24, "24 tokens run in one 32-row decode window");

        const auto s32 = plan_solo_prefill_steps(32, 32, true, false, false, eval_pays);
        check(s32.size() == 1 && s32[0].window && s32[0].rows == 32, "32 tokens run in one 32-row decode window");

        const auto s60 = plan_solo_prefill_steps(60, 32, true, false, false, eval_pays);
        check(s60.size() == 2 && s60[0].window && s60[0].rows == 32 && s60[1].window && s60[1].rows == 28,
              "60 tokens run in two 32-row decode windows (32 + 28)");

        const auto s65 = plan_solo_prefill_steps(65, 32, true, false, false, eval_pays);
        check(s65.size() == 1 && !s65[0].window && s65[0].routed && s65[0].rows == 65,
              "65 tokens enter PromptPath with routed_pays");

        const auto s300 = plan_solo_prefill_steps(300, 32, true, false, false, eval_pays);
        check(s300.size() == 1 && !s300[0].window && s300[0].routed && s300[0].rows == 300,
              "300 tokens run one routed PromptPath chunk instead of 19 serial 16-row windows");

        const auto s4096 = plan_solo_prefill_steps(4096, 32, true, false, false, eval_pays);
        check(s4096.size() == 1 && !s4096[0].window && s4096[0].routed && s4096[0].rows == 4096,
              "4,096 tokens run one routed PromptPath chunk");

        const auto s16k = plan_solo_prefill_steps(16384, 32, true, false, false, eval_pays);
        check(s16k.size() == 1 && !s16k[0].window && !s16k[0].routed && s16k[0].rows == 16384,
              "16,384 tokens run full-layer DMA pass");

        const auto s16k_tail = plan_solo_prefill_steps(16384 + 32, 32, true, false, false, eval_pays);
        check(s16k_tail.size() == 2 && !s16k_tail[0].window && s16k_tail[0].rows == 16384 &&
                  s16k_tail[1].window && s16k_tail[1].rows == 32,
              "16,384 + 32 tail runs 16K pass plus one 32-row window");

        const auto s65k = plan_solo_prefill_steps(65536, 32, true, false, false, eval_pays);
        check(s65k.size() == 1 && !s65k[0].window && !s65k[0].routed && s65k[0].rows == 65536,
              "65,536 tokens run one 4-chunk full-layer DMA pass");

        // --reproducible and --diag-tier-frozen keep exact 16-row windows through 320 tokens.
        for (bool frozen : {false, true}) {
            const auto rep300 = plan_solo_prefill_steps(300, 32, true, !frozen, frozen, eval_pays);
            check(rep300.size() == 19 && rep300[0].window && rep300[0].rows == 16 && rep300.back().rows == 12,
                  "reproducible / tier-frozen preserves exact 16-row decode window cuts through 320 tokens");
        }
    }
}

void test_short_routed_then_wide_prompt() {
    // Regression: a 97-token routed read followed by a 14,856-token prompt must never choose routed mode.
    constexpr int NL = 28, NE = 512, USED = 10, ON = 103, OFF = NE - ON, JOB = 8;
    constexpr uint64_t BLOB = 3342336, MiB = 1ull << 20;
    constexpr double COPY_MS = 0.256, JOB_MS = 0.120;
    const uint64_t d2h_b = (uint64_t) (USED + 768) * 4;

    std::vector<double> cdf(NE, 0.0);
    double wsum = 0.0;
    for (int e = 0; e < NE; ++e) {
        wsum += 1.0 / ((double) e + 8.0);
        cdf[(size_t) e] = wsum;
    }
    std::vector<int> zipf_97(NE, 0);
    uint32_t lcg = 97u;
    for (int r = 0; r < 97; ++r) {
        int picked = 0;
        std::vector<uint8_t> seen(NE, 0);
        while (picked < USED) {
            lcg = lcg * 1664525u + 1013904223u;
            const double u = ((double) (lcg >> 8) / 16777216.0) * wsum;
            const int idx = std::clamp((int) (std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin()), 0, NE - 1);
            if (!seen[(size_t) idx]) {
                seen[(size_t) idx] = 1;
                ++zipf_97[(size_t) idx];
                ++picked;
            }
        }
    }
    // Concentrated 97-token prompt heavily hitting on-card and a narrow subset of off-card experts.
    std::vector<int> conc_97(NE, 0);
    for (int e = 0; e < ON; ++e) conc_97[(size_t) e] = 7;
    for (int e = ON; e < ON + 50; ++e) conc_97[(size_t) e] = 5;

    for (const int sm : {46, 70}) {
        const double cold_slope = m5::routed_cold_card_slope_ms(sm, d2h_b, BLOB, COPY_MS);
        for (const uint64_t avail_mib : {512ull, 8192ull}) {
            for (const std::vector<int>* sample : {&zipf_97, &conc_97}) {
                m5::RoutedChoices choices;
                choices.open(NL, NE, USED);
                for (int l = 0; l < NL; ++l) {
                    choices.seed_ranked(l, [](int r) { return r; });
                    choices.saw(l, *sample, 97, 0.4);
                }
                const double card_ms = 97.0 * 0.0039;   // 3.9 us/row measured on the 97-token routed read
                const auto pays = [&](int rows) {
                    const int want = std::min(m5::kRoutedRows, (rows + 511) / 512 * 512);
                    const uint64_t work_b = (256ull + (uint64_t) want * 2400ull / 16384ull) * MiB;
                    const double card_layer = m5::routed_measured_card_layer_ms(rows, card_ms, 97.0, 1.0, cold_slope);
                    const int disp = m5::routed_loan_displaced(NL, NE, 0, ON, work_b, 0, BLOB, avail_mib * MiB);
                    std::vector<uint8_t> off(NE, 0);
                    for (int e = ON - disp; e < NE; ++e) off[(size_t) e] = 1;
                    const int n_routed = OFF + disp;
                    const int staged = m5::routed_pass_staged(OFF, 0, OFF, NL, NE, 0, work_b, BLOB, avail_mib * MiB);
                    double split_sum = 0, copies_sum = 0;
                    for (int l = 0; l < NL; ++l) {
                        const m5::RoutedSplit sp = choices.expect(l, off.data(), rows,
                                                                  std::min(n_routed, m5::RoutedStage::kOwn), JOB,
                                                                  COPY_MS, JOB_MS, 0);
                        split_sum += m5::routed_layer_ms(sp, COPY_MS, JOB_MS);
                        copies_sum += m5::pass_layer_ms(OFF, staged, COPY_MS, COPY_MS);
                    }
                    return m5::routed_pays(split_sum, NL * card_layer, copies_sum);
                };
                for (int r : {65, 97, 512, 1024, 2048, 4096, 6500})
                    check(pays(r), "short/medium prompts still take routed mode after 97-token routed read");
                for (int r : {8192, 12000, 14856, 16384})
                    check(!pays(r), "wide prompt (including 14,856 tokens) stays full-layer pass after 97-token read");
            }
        }
    }
}

void test_parallel_quant_parity() {
    cpu::ExpertPool pool(4);
    constexpr int kLatent = 768, kFf = 4096;
    cpu::NativeFmt fmt{};
    std::string err;
    check(cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kLatent, kFf, fmt, err), "parallel quant native_fmt");
    cpu::native_fmt_gateless(fmt, 16.0f);

    const size_t stride = std::max(m5::routed_act_stride(kLatent), (fmt.act_bytes + 63) & ~(size_t) 63);
    for (const int rows : {1, 31, 63, 64, 97, 512, 1024}) {
        std::vector<float> lat((size_t) rows * kLatent);
        uint32_t rng = 0x517cc1b7u ^ (uint32_t) rows;
        for (float& v : lat) {
            rng = rng * 1664525u + 1013904223u;
            v = ((int32_t) (rng >> 16) - 32768) * (1.0f / 8192.0f);
        }
        for (const bool sparse : {false, true}) {
            std::vector<char> quant((size_t) rows, 1);
            if (sparse) {
                for (int r = 0; r < rows; ++r) quant[(size_t) r] = (r % 3 == 0 || r % 5 == 0) ? 1 : 0;
            }
            std::vector<uint8_t> ref((size_t) rows * stride, 0xa5);
            std::vector<uint8_t> got((size_t) rows * stride, 0xa5);
            for (int r = 0; r < rows; ++r)
                if (quant[(size_t) r])
                    cpu::native_quant_act(fmt, lat.data() + (size_t) r * kLatent, ref.data() + (size_t) r * stride);

            m5::routed_quant_rows(
                rows, quant.data(),
                [&pool](int blocks, cpu::ExpertPool::ParallelFn fn, void* ctx) { pool.parallel_for(blocks, fn, ctx); },
                [&](int r) {
                    cpu::native_quant_act(fmt, lat.data() + (size_t) r * kLatent, got.data() + (size_t) r * stride);
                });
            check(std::memcmp(ref.data(), got.data(), ref.size()) == 0,
                  "parallel routed_quant_rows matches serial native_quant_act bit-for-bit");
        }
    }
}

}  // namespace

int main() {
    test_cold_pool_probe();
    test_cold_and_warm_crossover();
    test_short_routed_then_wide_prompt();
    test_parallel_quant_parity();
    if (failures) return 1;
    std::printf("mistral5_routed_prefill_test: ok\n");
    return 0;
}
