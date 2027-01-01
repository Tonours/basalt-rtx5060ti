// tests/models/qwen4exp/reads_beside_test.cpp - single-card beside-read eligibility checks that keep startup
// on lazy kernel loading whenever experts or fixed weights cannot fit on one card (host only).
#include "models/qwen4exp/reads_beside.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    using namespace basalt::models::qwen4exp;

    // Spilled single-card start: experts alone are below card VRAM, but fixed dense/head/drafter/reserve exceed it.
    {
        SingleCardBesideInputs in;
        in.card_vram = 16303ull * kMiB;
        in.experts_bytes = 13800ull * kMiB;
        in.dense_proj_bytes = 2200ull * kMiB;
        in.head_bytes = 486ull * kMiB;
        in.hc_bytes = 64ull * kMiB;
        in.dflash2_vram_bytes = 1100ull * kMiB;
        in.vram_reserve_bytes = 544ull * kMiB;
        in.total_experts = 40 * 256;
        check(!single_card_may_read_beside(in),
              "spilled card where experts + fixed weights exceed card VRAM keeps lazy loading");
    }

    // Fully resident single-card start: ample headroom keeps eager loading for beside reads.
    {
        SingleCardBesideInputs in;
        in.card_vram = 32ull * kGiB;
        in.experts_bytes = 17500ull * kMiB;
        in.dense_proj_bytes = 2200ull * kMiB;
        in.head_bytes = 486ull * kMiB;
        in.hc_bytes = 64ull * kMiB;
        in.dflash2_vram_bytes = 1100ull * kMiB;
        in.vram_reserve_bytes = 544ull * kMiB;
        in.total_experts = 40 * 256;
        check(single_card_may_read_beside(in),
              "card holding all experts and fixed weights keeps beside reads enabled");
    }

    // Unknown card VRAM (e.g. NVML unavailable) stays conservative and allows beside reads.
    {
        SingleCardBesideInputs in;
        in.card_vram = 0;
        in.experts_bytes = 20ull * kGiB;
        check(single_card_may_read_beside(in), "unknown VRAM stays conservative");
    }

    // Multi-GPU modes and MTP/DMTP drafters never read beside.
    {
        SingleCardBesideInputs in;
        in.card_vram = 96ull * kGiB;
        in.multi_gpu_mode = true;
        check(!single_card_may_read_beside(in), "multi-GPU mode disables beside reads");
        in.multi_gpu_mode = false;
        in.mtp_active = true;
        check(!single_card_may_read_beside(in), "MTP drafter disables beside reads");
    }

    // Explicit --expert-cache cap below total experts prevents full residency.
    {
        SingleCardBesideInputs in;
        in.card_vram = 96ull * kGiB;
        in.total_experts = 40 * 256;
        in.expert_cache_cap = 40 * 256 - 1;
        check(!single_card_may_read_beside(in), "capped --expert-cache below total experts disables beside reads");
        in.expert_cache_cap = 40 * 256;
        check(single_card_may_read_beside(in), "--expert-cache covering all experts keeps beside reads");
    }

    // Host-streamed KV (--kv-resident below max_context) forces kv_mode == 1.
    {
        SingleCardBesideInputs in;
        in.card_vram = 96ull * kGiB;
        in.kv_resident = 8192;
        in.kv_resident_min = 5120;
        in.max_context = 65536;
        check(!single_card_may_read_beside(in), "streamed --kv-resident disables beside reads");
        in.kv_resident = 65536;
        check(single_card_may_read_beside(in), "--kv-resident covering max_context keeps beside reads");
    }

    // Overflow-safe sum does not wrap below card VRAM.
    {
        SingleCardBesideInputs in;
        in.card_vram = 32ull * kGiB;
        in.experts_bytes = std::numeric_limits<uint64_t>::max() - 1024;
        in.dense_proj_bytes = 4096;
        check(single_card_fixed_vram_floor(in) == std::numeric_limits<uint64_t>::max() &&
                  !single_card_may_read_beside(in),
              "saturated VRAM floor prevents uint64 wraparound");
    }

    if (failures) std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
