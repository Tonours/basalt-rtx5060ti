// src/models/qwen4exp/serve/graph_policy.hpp - startup warmup and cross-slot solo graph reuse predicates.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// Capture solo graphs on the home session during Engine::capture_windows only when no slot sessions exist.
/// Slotted servers warm slot 0's view once in Engine::warm_solo_graphs instead of capturing both sets.
constexpr bool warm_home_solo_graphs(bool serve, bool solo_only, bool has_stages) {
    return serve && solo_only && !has_stages;
}

/// Partial-resident servers have window_graph_bytes == 0 because batch_graph_budget reserves room only beside a fully
/// resident expert set. Multi-slot partial-resident servers still warm one decoding slot's batch buckets at startup,
/// claiming room through graph_room(kHostPlannedWarmBytes).
constexpr bool warm_host_planned_batch_graphs(int batch_slots, bool solo_only, bool turns, bool zero_doorbell,
                                              bool batch_spec, int max_t) {
    return batch_slots >= 2 && !solo_only && !turns && !zero_doorbell && batch_spec && max_t >= 2;
}

/// Any non-split verifier holding a compatible solo graph set (matching base vs adapted topology) retargets that set
/// across slots via on-demand cudaGraphExecUpdate instead of instantiating a separate full graph set per slot.
constexpr bool reuse_solo_graph_set(bool multi_gpu, int alike, bool tp_active = false, int tp_alike = 0) {
    return !multi_gpu && alike > 0 && (!tp_active || tp_alike > 0);
}

struct WarmPromptLengths {
    int64_t n1 = 0;   ///< tokens for the primary warmup pass (prefill_chunk reads n1 - 1 rows)
    int64_t n2 = 0;   ///< tokens for the secondary routed-only warmup pass (0 when unnecessary)
};

/// Minimal warmup token counts that cover both the streamed (`T >= stream_all_min`) and routed-only (`T < stream_all_min`)
/// prefill kernel paths and pinned cuBLAS shapes without running redundant oversized chunks before READY.
constexpr WarmPromptLengths warm_prompt_lengths(int64_t prefill_chunk, int64_t stream_all_min,
                                                int64_t max_context, int64_t fp4_min_tokens = 1024) {
    const int64_t cap = max_context - 2;
    if (prefill_chunk <= 0 || cap <= 1) return {};
    const int64_t fp4_min = fp4_min_tokens > 0 ? fp4_min_tokens : 1024;
    const int64_t stream_t = stream_all_min > fp4_min ? stream_all_min : fp4_min;
    int64_t t1 = 0, t2 = 0;
    if (prefill_chunk >= stream_t) {
        t1 = stream_t;
        t2 = stream_t > fp4_min ? fp4_min : fp4_min / 2;
    } else {
        t1 = prefill_chunk < fp4_min ? prefill_chunk : fp4_min;
        t2 = t1 >= fp4_min ? fp4_min / 2 : 0;
    }
    const int64_t n1 = (t1 + 1) < cap ? (t1 + 1) : cap;
    int64_t n2 = t2 > 0 ? ((t2 + 1) < cap ? (t2 + 1) : cap) : 0;
    if (n2 >= n1) n2 = 0;
    return {n1, n2};
}

}  // namespace basalt::models::qwen4exp::serve
