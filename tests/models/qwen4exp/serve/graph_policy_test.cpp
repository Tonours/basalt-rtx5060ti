// tests/models/qwen4exp/serve/graph_policy_test.cpp - startup warmup gating, cross-slot solo graph reuse,
// and device-planned batch graph row bucketing invariants (host only).
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "models/qwen4exp/serve/graph_policy.hpp"

#include <cstdio>
#include <set>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int distinct_batch_graphs(int max_t, int dm_rows, bool ar_on) {
    std::set<int> buckets;
    for (int r = 1; r <= max_t; ++r) {
        const bool tail = dm_rows > 0 && r <= dm_rows;
        buckets.insert(basalt::core::Verifier::batch_graph_rows_for(r, max_t, dm_rows, ar_on, tail));
    }
    return (int) buckets.size();
}

}  // namespace

int main() {
    using basalt::core::Verifier;
    using namespace basalt::models::qwen4exp::serve;

    // ---- 1. Single startup solo graph warmup
    check(warm_home_solo_graphs(true, true, false),
          "slot-less serve warms the home session's solo graphs in capture_windows");
    check(!warm_home_solo_graphs(true, false, false),
          "slotted serve skips home solo warmup (warm_solo_graphs warms slot 0 once)");
    check(!warm_home_solo_graphs(true, true, true) && !warm_home_solo_graphs(false, true, false),
          "layer-split and non-serve runs skip home solo warmup");

    // ---- 2. Partial-resident batch warmup gating (runs when window_graph_bytes == 0)
    check(warm_host_planned_batch_graphs(2, false, false, false, true, 32) &&
          warm_host_planned_batch_graphs(4, false, false, false, true, 64),
          "multi-slot partial-resident server warms one decoding slot's batch buckets at startup");
    check(!warm_host_planned_batch_graphs(1, false, false, false, true, 18),
          "single-slot server does not warm unused batch graphs");
    check(!warm_host_planned_batch_graphs(4, true, false, false, true, 32) &&
          !warm_host_planned_batch_graphs(4, false, true, false, true, 32) &&
          !warm_host_planned_batch_graphs(4, false, false, true, true, 32) &&
          !warm_host_planned_batch_graphs(4, false, false, false, false, 32) &&
          !warm_host_planned_batch_graphs(4, false, false, false, true, 1),
          "batch warmup skips solo-only, turns, zero-doorbell, non-speculative and 1-row verifiers");

    // ---- 3. Cross-slot solo graph reuse eligibility (slot >= 1 and batch -> solo across drafters/doorbell states)
    check(!reuse_solo_graph_set(false, 0),
          "slot 0 startup with no cached set warms a fresh solo graph set");
    check(reuse_solo_graph_set(false, 1) && reuse_solo_graph_set(false, 2),
          "slot >= 1 and batch -> solo reuse existing compatible solo set across doorbell and drafter modes");
    check(!reuse_solo_graph_set(true, 1),
          "layer split never reuses solo graph sets");
    check(reuse_solo_graph_set(false, 1, true, 1) && !reuse_solo_graph_set(false, 1, true, 0),
          "TP=2 reuses solo graph sets only when both ranks hold a compatible set");

    // ---- 4. Device-planned batch_tail row bucketing & dm_rows boundary safety
    const int dm8 = basalt::kernels::dec_moe_max_rows(8);     // 32
    const int dm10 = basalt::kernels::dec_moe_max_rows(10);   // 25
    check(dm8 == 32 && dm10 == 25, "device-planned row caps match k=8 (32) and k=10 (25)");

    // k=8 (dm_rows = 32): device-planned tails bucket row counts across the full range
    check(distinct_batch_graphs(32, dm8, false) == 14 && distinct_batch_graphs(64, dm8, false) == 18 &&
          distinct_batch_graphs(78, dm8, false) == 19,
          "device-planned k=8 batch graphs bucket 1..78 into 19 distinct row counts");

    // k=10 (dm_rows = 25): R <= 25 never rounds past 25 (25 * 10 <= kDmCap = 256), R > 25 stays > 25
    check(Verifier::batch_graph_rows_for(24, 64, dm10, false, true) == 24 &&
          Verifier::batch_graph_rows_for(25, 64, dm10, false, true) == 25 &&
          Verifier::batch_graph_rows_for(26, 64, dm10, false, false) == 28,
          "device-planned k=10 clamps R=25 to 25 and keeps R=26 on the 28-row host-planned bucket");
    check(distinct_batch_graphs(64, dm10, false) == 19,
          "device-planned k=10 batch graphs bucket 1..64 into 19 graphs");

    bool bounds_ok = true;
    for (int k : {8, 10}) {
        const int dm = basalt::kernels::dec_moe_max_rows(k);
        for (int max_t : {16, 24, 25, 32, 64, 78, 128}) {
            for (int r = 1; r <= max_t; ++r) {
                for (bool ar : {false, true}) {
                    const bool tail = r <= dm;
                    const int rb = Verifier::batch_graph_rows_for(r, max_t, dm, ar, tail);
                    if (rb < r || rb > max_t) bounds_ok = false;
                    if (!ar && tail && (rb > dm || rb * k > basalt::kernels::kDmCap)) bounds_ok = false;
                    if (!ar && !tail && rb <= dm) bounds_ok = false;
                    // Idempotence: warm loops test R == batch_graph_rows(R)
                    const bool rb_tail = rb <= dm;
                    if (Verifier::batch_graph_rows_for(rb, max_t, dm, ar, rb_tail) != rb) bounds_ok = false;
                }
            }
        }
    }
    check(bounds_ok, "batch_graph_rows_for preserves tail mode, kDmCap bounds and bucket idempotence across all shapes");

    // ---- 5. Prompt warmup lengths cover streamed and routed-only regimes without redundant oversized chunks
    {
        const WarmPromptLengths w_fast = warm_prompt_lengths(16384, 2048, 65536);
        check(w_fast.n1 == 2049 && w_fast.n2 == 1025,
              "large auto chunk with 2048 stream_all_min warms 2049 (streamed) + 1025 (routed-only)");
        const WarmPromptLengths w_mid = warm_prompt_lengths(16384, 4096, 65536);
        check(w_mid.n1 == 4097 && w_mid.n2 == 1025,
              "large auto chunk with 4096 stream_all_min warms 4097 (streamed) + 1025 (routed-only)");
        const WarmPromptLengths w_slow = warm_prompt_lengths(16384, 8192, 65536);
        check(w_slow.n1 == 8193 && w_slow.n2 == 1025,
              "large auto chunk with 8192 stream_all_min warms 8193 (streamed) + 1025 (routed-only)");
        const WarmPromptLengths w_sub = warm_prompt_lengths(4096, 8192, 65536);
        check(w_sub.n1 == 1025 && w_sub.n2 == 513,
              "chunk below stream_all_min skips streamed pass and warms 1025 (FP4) + 513 (MMQ)");
        const WarmPromptLengths w_tp = warm_prompt_lengths(8192, 1024, 65536);
        check(w_tp.n1 == 1025 && w_tp.n2 == 513,
              "1024 stream_all_min avoids duplicate n2 and warms 1025 (streamed FP4) + 513 (MMQ)");
        const WarmPromptLengths w_small = warm_prompt_lengths(512, 2048, 65536);
        check(w_small.n1 == 513 && w_small.n2 == 0,
              "small explicit chunk below fp4_min runs one warmup pass without a duplicate");
        const WarmPromptLengths w_cap = warm_prompt_lengths(16384, 2048, 1026);
        check(w_cap.n1 == 1024 && w_cap.n2 == 0,
              "tight max_context clamps n1 to max_context - 2 and drops duplicate n2");
    }

    if (failures) std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
