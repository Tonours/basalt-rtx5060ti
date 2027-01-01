// src/models/qwen4exp/serve/pool_floor_room.hpp - the room of a KV floor (--kv-pool full|N) on one card of the elastic KV,
// and the cut of the expert cache that makes it.
//
// A floor's pages are device memory a conversation's grow would take: the card's free memory above the reserve and the
// window graphs' headroom, then the expert cache's tail. A shrink gives the tail back in whole segments (granules over
// the elastic tail, larger ones before it), so the room counts whole segments only: every count of tokens that fits the
// room has a cut that frees its pages, which is what lets the count a refusal names start. Nothing here reads engine state.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace basalt::models::qwen4exp::serve {

/// The device memory the pool keeps free for batch window graphs beyond the reserve (a few row counts' graphs and commits).
inline constexpr uint64_t kGraphHeadroom = 4ull * (28ull << 20);
/// Per-bucket allowance inside kGraphHeadroom (four bucketed row counts and their commits).
inline constexpr uint64_t kGraphHeadroomPerBucket = 28ull << 20;
/// What the KV pool keeps free beside the reserve: the headroom while batch slots run their windows on batch kernels (none
/// for the solo session, nor for slots that take their windows in turn). The start's floor room and --gpu-plan's.
inline constexpr uint64_t pool_graph_headroom(bool slots, bool batch_kernels) { return slots && batch_kernels ? kGraphHeadroom : 0; }

/// Uncaptured batch-graph headroom remaining at runtime: zero once every bucketed row count is held, otherwise
/// kGraphHeadroom less the batch-graph bytes already captured, bounded by any remaining uncaptured buckets.
inline constexpr uint64_t pool_remaining_graph_headroom(bool slots, bool batch_kernels, uint64_t captured_bytes,
                                                        int uncaptured_buckets = -1) {
    const uint64_t full = pool_graph_headroom(slots, batch_kernels);
    if (full == 0 || uncaptured_buckets == 0 || captured_bytes >= full) return 0;
    const uint64_t rem = full - captured_bytes;
    if (uncaptured_buckets < 0) return rem;
    const uint64_t need = (uint64_t) uncaptured_buckets * kGraphHeadroomPerBucket;
    return rem < need ? rem : need;
}

/// Settle tolerance allowed at initial cache sizing below --vram-reserve-mib.
inline constexpr int64_t kInitialSettleTolerance = 64ll << 20;
/// Paged-driver jitter cushion kept only while sessions actively hold expanded elastic-KV pages above their startup floor.
inline constexpr int64_t kPagedRegrowCushion = 64ll << 20;

/// Steady-state VRAM reserve floor for cache regrow: matches the post-warmup free VRAM when initial cache sizing
/// settled within kInitialSettleTolerance below `configured_reserve`, clamped above `allocator_floor` and never
/// exceeding `configured_reserve`.
inline constexpr int64_t regrow_steady_reserve(int64_t configured_reserve, int64_t startup_free,
                                               int64_t allocator_floor) {
    if (configured_reserve <= 0) return 0;
    const int64_t min_floor = std::min(configured_reserve,
                                       std::max(allocator_floor, configured_reserve - kInitialSettleTolerance));
    if (startup_free < 0) return configured_reserve;
    return std::clamp(startup_free, min_floor, configured_reserve);
}

/// Target reserve kept free when regrowing a segmented expert cache: segmented caches keep window-graph headroom
/// inside their elastic tail (reclaimed on demand by graph_room and kv_fit), and apply the paged-driver jitter
/// cushion only while elastic KV remains expanded above its idle floor.
inline constexpr int64_t regrow_target_reserve(int64_t steady_reserve, bool paged_driver, bool kv_expanded) {
    return steady_reserve + (paged_driver && kv_expanded ? kPagedRegrowCushion : 0);
}

/// The cells a batch slot needs for `positions`: the positions, a window of `seg` rows twice over and a margin, at most `max_cells`.
inline int64_t cells_for_positions(int64_t positions, int64_t max_cells, int seg) {
    return std::min<int64_t>(positions + 2 * seg + 64, max_cells);
}

/// The cells a position's step takes beyond it when a request grows: a slot's smaller step, or the solo session's.
inline int64_t kv_grow_cells(int batch) { return batch > 0 ? 4096 : 16384; }

/// Cells a slot keeps on kv_trim(positions): a lone slot (batch <= 1, slot 0) retains its startup elastic floor
/// when idle so back-to-back short requests do not unmap and immediately remap the base granule; multi-slot pools
/// and extra slots release to 0 so sibling slots can reclaim the pages.
inline int64_t trim_keep_cells(int batch, int slot, int64_t positions, int64_t kv_floor, int64_t needed,
                               int64_t grow_cells) {
    if (positions <= 0) return (batch <= 1 && slot == 0) ? kv_floor : 0;
    if (batch <= 0) return positions + grow_cells;
    return (batch == 1 && slot == 0) ? std::max(needed, kv_floor) : needed;
}

/// The cells a conversation of `positions` holds in the KV floor (--kv-pool): a slot's need under --max-running (`batch` > 0),
/// else the solo session's positions and its next step (at least the elastic base `elastic`), at most `max_cells`. The start's
/// floor (Engine::hold_pool_floor) and the plan (--gpu-plan) size a conversation from this one count.
inline int64_t floor_conv_cells(int batch, int64_t elastic, int64_t max_cells, int64_t positions, int seg) {
    return batch > 0 ? cells_for_positions(positions, max_cells, seg)
                     : std::min<int64_t>(std::max<int64_t>(positions + kv_grow_cells(batch), elastic), max_cells);
}

/// The expert cache as a shrink sees it (core::ExpertCache's own figures): `mapped` bytes backed now, `start_below(pos)` the
/// largest start of a mapped segment below `pos` (-1: none), `slots_after(keep)` the slots a shrink to `keep` bytes leaves.
struct CacheTail {
    int64_t mapped = 0;
    std::function<int64_t(int64_t)> start_below, slots_after;
};

/// The lowest start of a mapped segment a shrink may cut at with `floor` slots left; `mapped` when no segment may go.
inline int64_t lowest_cut(const CacheTail& c, int64_t floor) {
    int64_t cut = c.mapped;
    for (int64_t s = c.start_below(cut); s >= 0 && c.slots_after(s) >= floor; s = c.start_below(cut)) cut = s;
    return cut;
}

/// The room of a floor: the pages the card's sessions hold already (`out`), and what the card gives beyond them, its free
/// memory above the reserve and the headroom (`free_room`, signed: a card short of them gives that much less) and the cache
/// down to `cut` (lowest_cut).
inline uint64_t pool_floor_room(uint64_t out, int64_t free_room, const CacheTail& c, int64_t cut) {
    return out + (uint64_t) std::max<int64_t>(0, free_room + (c.mapped - cut));
}

/// Where the cache is cut so `lack` more bytes are free above the reserve and the headroom: the highest start of a mapped
/// segment that frees them, `mapped` when the free memory covers them, -1 when no cut does (a lack past the room).
inline int64_t pool_floor_cut(const CacheTail& c, int64_t lack, int64_t free_room) {
    if (lack <= std::max<int64_t>(0, free_room)) return c.mapped;
    return c.start_below(c.mapped - (lack - free_room) + 1);
}

/// Whether `graph_room_side` should release the split pipeline's chain B (`pipe_give_back`) before shrinking the
/// expert cache: matches `kv_fit_side`'s last-resort policy so shrinking the cache above `floor_slots` preserves
/// chain B (allowing pipelining to resume once the cache regrows), and chain B never releases itself.
inline bool graph_room_needs_pipe_give_back(int64_t slots_after_shrink, int64_t floor_slots, bool allow_pipe_give_back) {
    return allow_pipe_give_back && slots_after_shrink < floor_slots;
}

}  // namespace basalt::models::qwen4exp::serve
