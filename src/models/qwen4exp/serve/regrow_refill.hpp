// src/models/qwen4exp/serve/regrow_refill.hpp - the refill of the slots an elastic-KV regrow maps again: every copy is
// queued and waited for before anything is published, so a copy that fails leaves the host table and the side's
// eviction list as they were and the next regrow refills the same slots.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// What `choose` answers for an evicted slot it gives no expert: drop the entry (nothing may refill the slot), or keep it
/// on the eviction list for a later regrow.
inline constexpr int64_t kRefillDrop = -1;
inline constexpr int64_t kRefillKeep = -2;

/// The refills: the expert (layer * n_expert + expert) and the slot it goes back into.
using RegrowFills = std::vector<std::pair<int32_t, int32_t>>;

/// Selected refills for a regrow pass, keeping each slot's original eviction entry alongside the chosen expert so
/// cancelled or failed async refills can return unlanded slots to the eviction list without losing them.
struct RegrowSelection {
    RegrowFills fills;
    RegrowFills origins;
    RegrowFills kept;
};

/// True when an entry of the eviction list lies below the live count: a slot a regrow mapped again and has yet to refill
/// (the last refill failed, or the slot keeps its own expert).  The regrow runs for it even with the cache at full size.
inline bool regrow_refill_due(const std::vector<std::pair<int32_t, int32_t>>& evicted, int64_t live) {
    for (const auto& [expert, slot] : evicted)
        if (slot < live) return true;
    return false;
}

/// True when a segmented cache still has unmapped bytes (including a kReadPast padding tail) or owed refills.
inline bool regrow_needed(int64_t mapped_bytes, int64_t full_mapped_bytes,
                          const std::vector<std::pair<int32_t, int32_t>>& evicted, int64_t live) {
    return mapped_bytes < full_mapped_bytes || regrow_refill_due(evicted, live);
}

/// Select the experts to refill for slots of `evicted` below `live` without mutating residency or the eviction list.
template <class Choose>
RegrowSelection select_regrow_refills(const std::vector<std::pair<int32_t, int32_t>>& evicted, size_t n_experts,
                                      int64_t live, Choose&& choose) {
    RegrowSelection sel;
    std::vector<char> queued(n_experts, 0);
    for (const auto& [i, slot] : evicted) {
        if (slot >= live) { sel.kept.emplace_back(i, slot); continue; }
        const int64_t pick = choose(i, slot, (const std::vector<char>&) queued);
        if (pick == kRefillKeep) { sel.kept.emplace_back(i, slot); continue; }
        if (pick < 0 || (size_t) pick >= n_experts) continue;
        queued[(size_t) pick] = 1;
        sel.fills.emplace_back((int32_t) pick, slot);
        sel.origins.emplace_back(i, slot);
    }
    return sel;
}

/// Refill the slots of `evicted` below `live`.  `choose(expert, slot, queued)` names the expert for a slot (the slot's
/// own or a substitute, never one `queued` already marks), or kRefillDrop / kRefillKeep; `queue(fills, err)` queues
/// every copy; `sync(err)` waits for them.  Only after the sync are the picks written to `host_res` and `evicted`
/// cut to the entries kept; `fills` lists the refills.  On a failure `host_res` and `evicted` are unchanged: no table
/// names a slot whose copy did not land, and every entry stays for the next regrow.
template <class Choose, class Queue, class Sync>
bool regrow_refill(std::vector<std::pair<int32_t, int32_t>>& evicted, std::vector<int32_t>& host_res, int64_t live,
                   Choose&& choose, Queue&& queue, Sync&& sync, RegrowFills& fills, std::string& e) {
    fills.clear();
    RegrowSelection sel = select_regrow_refills(evicted, host_res.size(), live, std::forward<Choose>(choose));
    std::string ferr;
    if (!sel.fills.empty() && !queue(sel.fills, ferr)) {
        e = "elastic KV: refilling the cache failed: " + ferr;
        return false;
    }
    if (!sel.fills.empty() && !sync(ferr)) {
        e = "elastic KV: " + ferr;
        return false;
    }
    fills = std::move(sel.fills);
    for (const auto& [pick, slot] : fills) host_res[(size_t) pick] = slot;
    evicted.swap(sel.kept);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
