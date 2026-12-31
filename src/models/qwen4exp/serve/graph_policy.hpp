// src/models/qwen4exp/serve/graph_policy.hpp - startup warmup and cross-slot solo graph reuse predicates.
#pragma once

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

}  // namespace basalt::models::qwen4exp::serve
