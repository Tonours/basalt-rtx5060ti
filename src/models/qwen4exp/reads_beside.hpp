// src/models/qwen4exp/reads_beside.hpp - single-card eligibility for reading prompts beside running decode windows,
// evaluated before CUDA context creation so startup keeps lazy kernel loading when beside reads can never run.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::models::qwen4exp {

struct SingleCardBesideInputs {
    uint64_t card_vram = 0;            ///< chosen main card's total VRAM (0 when unknown)
    uint64_t experts_bytes = 0;        ///< pack's routed experts section bytes
    uint64_t dense_proj_bytes = 0;     ///< guaranteed on-card dense projection bytes
    uint64_t head_bytes = 0;           ///< guaranteed on-card output head bytes
    uint64_t hc_bytes = 0;             ///< guaranteed on-card hyper-connection bytes
    uint64_t dflash2_vram_bytes = 0;   ///< guaranteed on-card DFlash 2 weights (excluding host codebooks)
    uint64_t vram_reserve_bytes = 0;   ///< VRAM reserve kept free when all experts fit on-card
    int64_t total_experts = 0;         ///< n_layers * n_expert (0 for dense models or when unknown)
    int64_t expert_cache_cap = 0;      ///< explicit --expert-cache limit (<= 0 when auto)
    int64_t kv_resident = 0;           ///< explicit --kv-resident window (0 when all KV stays in VRAM)
    int64_t max_context = 0;           ///< configured --max-context
    int64_t kv_resident_min = 0;       ///< minimum resident KV cells for streaming mode
    bool mtp_active = false;           ///< MTP or DMTP drafter will run
    bool multi_gpu_mode = false;       ///< non-empty --gpu-mode (peer, split, tensor)
};

inline uint64_t single_card_fixed_vram_floor(const SingleCardBesideInputs& in) {
    auto add_sat = [](uint64_t a, uint64_t b) {
        return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
    };
    uint64_t total = 0;
    total = add_sat(total, in.experts_bytes);
    total = add_sat(total, in.dense_proj_bytes);
    total = add_sat(total, in.head_bytes);
    total = add_sat(total, in.hc_bytes);
    total = add_sat(total, in.dflash2_vram_bytes);
    total = add_sat(total, in.vram_reserve_bytes);
    return total;
}

/// True when single-card beside reads are not ruled out up front; false guarantees `Engine::read_beside_ok()` would
/// refuse and startup can keep lazy kernel loading instead of paying eager module finalization and VRAM.
inline bool single_card_may_read_beside(const SingleCardBesideInputs& in) {
    if (in.multi_gpu_mode || in.mtp_active) return false;
    if (in.expert_cache_cap > 0 && in.total_experts > 0 && in.expert_cache_cap < in.total_experts) return false;
    if (in.kv_resident > 0 && in.max_context > 0 && in.kv_resident_min > 0 &&
        std::max(in.kv_resident, in.kv_resident_min) + 256 <= in.max_context)
        return false;
    if (in.card_vram > 0 && single_card_fixed_vram_floor(in) > in.card_vram) return false;
    return true;
}

}  // namespace basalt::models::qwen4exp
