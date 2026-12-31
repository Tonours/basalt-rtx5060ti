// src/core/expert_tier_ext.cpp - mapped extension prefixes and compaction before partial lending.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::count_ext_live() {
    if (ext_phys_.empty() || ext_per_layer_ == 0) {
        ext_live_.clear();
        return;
    }
    ext_live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = ext_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < ext_n(l) && ext_phys_[(size_t) (ext_lo(l) + k)] < mapped) ++k;
        ext_live_[(size_t) l] = k;
    }
}

void ExpertTier::keep_hottest_ext(const std::vector<int64_t>& keep_ext) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held, before_e;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t xlo = nb + ext_lo(l), cur = ext_live_n(l);
        const int64_t kept = std::min(keep_ext[(size_t) l], cur);
        held.clear();
        for (int64_t s = xlo; s < xlo + cur; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        before_e.clear();
        before_e.reserve(held.size());
        for (int32_t s : held) before_e.push_back(owner_[(size_t) s]);
        std::fill(hot.begin(), hot.end(), 0);
        auto move_slot = [&](int32_t src, int32_t dst) {
            const int32_t e = owner_[(size_t) src];
            const int32_t old = owner_[(size_t) dst];
            if (old >= 0 && res_[base + old] == dst) res_[base + old] = -1;
            if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src),
                                                       (size_t) blob_bytes_at(l, e), cudaMemcpyDeviceToDevice, copy_stream_);
                ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier ext keep copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
            }
            owner_[(size_t) dst] = e;
            res_[base + e] = dst;
            owner_[(size_t) src] = -1;
        };
        if (ext_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            int64_t d = xlo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= xlo && src < xlo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                move_slot(src, (int32_t) d);
                ++d;
            }
        } else if (kept > 0) {
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = xlo; s < xlo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) { pick = c; break; }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < xlo || src >= xlo + kept) outside_hot.push_back(src);
            }
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(xlo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (xlo + i));
                    if (c >= sz && c < direct_cap) { direct = i; direct_cap = c; }
                }
                if (direct >= 0) { move_slot(src, (int32_t) (xlo + direct)); continue; }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (xlo + i)) >= sz) { parent[(size_t) i] = -1; q.push_back(i); }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (xlo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (xlo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(xlo + v)) { sink = v; break; }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur_i = sink;
                    while (parent[(size_t) cur_i] >= 0) {
                        const int64_t prev = parent[(size_t) cur_i];
                        move_slot((int32_t) (xlo + prev), (int32_t) (xlo + cur_i));
                        cur_i = prev;
                    }
                    move_slot(src, (int32_t) (xlo + cur_i));
                }
            }
        }
        if (recall_.empty()) recall_.resize((size_t) n_layers_);
        std::vector<int32_t>& r = recall_[(size_t) l];
        for (int32_t e : before_e)
            if (e >= 0 && !hot[(size_t) e] && std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
        std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
        for (int64_t s = xlo + kept; s < xlo + cur; ++s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier ext keep sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
    }
}

uint64_t ExpertTier::slot_cap(int layer, int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot >= 0 && slot < nb) {
        if ((size_t) slot < base_cap_.size()) return base_cap_[(size_t) slot];
        return s_.layers[(size_t) layer].blob_bytes;
    }
    if (slot >= nb && (size_t) (slot - nb) < ext_cap_.size()) return ext_cap_[(size_t) (slot - nb)];
    return s_.layers[(size_t) layer].blob_bytes;
}

std::vector<int64_t> ExpertTier::base_counts_for(int64_t per_layer, bool allow_weighted) const {
    const bool weighted = allow_weighted && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    const int64_t cap = base_layer_cap_ > 0 ? std::clamp<int64_t>(base_layer_cap_, per_layer, n_expert_) : n_expert_;
    return weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), cap)
                    : std::vector<int64_t>((size_t) n_layers_, per_layer);
}

std::vector<int64_t> ExpertTier::ext_counts_for(int64_t ext_per_layer) const {
    if (ext_per_layer <= 0) return std::vector<int64_t>((size_t) n_layers_, 0);
    // When permanent GPU homes keep base_ uniform across layers, distribute elastic ext_ copy slots by
    // s_.layer_weights so total (base + ext) matches layer_slots() while giving every layer a dynamic LRU floor.
    const bool weighted = s_.weight_home_copies && homes_.main > 0 && homes_.peer == 0 && cover_ > 0 &&
                          peers_.empty() && !direct_vram_ssd_ && !s_.shared_pool && !any_per_expert() &&
                          cap_per_layer_ < 0 && !s_.diag_tier_frozen && s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 &&
                          !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_ &&
                          per_layer_ + ext_per_layer < n_expert_;
    if (!weighted) return std::vector<int64_t>((size_t) n_layers_, ext_per_layer);
    const int64_t min_ext = std::min<int64_t>(ext_per_layer, std::min<int64_t>(s_.top_k, 8));
    std::vector<int64_t> counts =
        core::policy::layer_slots(per_layer_ + ext_per_layer, s_.layer_weights, per_layer_ + min_ext, n_expert_);
    for (int l = 0; l < n_layers_; ++l) counts[(size_t) l] = std::max<int64_t>(0, counts[(size_t) l] - per_layer_);
    return counts;
}

void ExpertTier::plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    std::vector<uint64_t> szs;
    for (int e = 0; e < n_expert_; ++e) {
        const uint64_t b = (blob_bytes_at(layer, e) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(n_expert_, N);
    const int64_t K2 = std::min<int64_t>(n_expert_, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    // Walk largest-to-smallest capacity classes using cumulative upper tails (> szs[i - 1]) so Hall's condition holds
    // for the top-N profile prefix and top-100 density (+1 slack, floor 2 on the largest class when N < n_expert_).
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < n_expert_) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

bool ExpertTier::any_per_expert() const {
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l)) return true;
    return false;
}

int64_t ExpertTier::fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                                     bool allow_weighted) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && tiered_base_bytes(n_expert_, allow_weighted) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_base_bytes(mid, allow_weighted) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// The ext_ arena's classes mirror plan_layer_classes, but over the experts beyond the start's homes_.main: ext_ is the
// dynamic LRU cache for [rank_off, n_expert_), so its Hall condition counts only those ranks.
void ExpertTier::plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    const int64_t rank_off = homes_.file == 0 ? (homes_.main > 0 ? homes_.main : base_n(layer)) : 0;
    const int64_t avail = std::max<int64_t>(0, n_expert_ - rank_off);
    std::vector<uint64_t> szs;
    for (int64_t r = rank_off; r < n_expert_; ++r) {
        const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(avail, N);
    const int64_t K2 = std::min<int64_t>(avail, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) (rank_off + r))) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < avail) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

uint64_t ExpertTier::tiered_ext_bytes(int64_t ext_per_layer) const {
    const std::vector<int64_t> counts = ext_counts_for(ext_per_layer);
    std::vector<SlotClass> cls;
    uint64_t total = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l) {
        plan_ext_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

int64_t ExpertTier::fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t avail_b = free_b - (room_reserve + floor_b);
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - per_layer_);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_ext_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::tiered_base_bytes(int64_t per_layer, bool allow_weighted) const {
    const std::vector<int64_t> counts = base_counts_for(per_layer, allow_weighted);
    std::vector<SlotClass> cls;
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        plan_layer_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * (shared_base() ? direct_capacity(sc.cap) : sc.cap);
    }
    return total;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    const std::vector<int64_t> n = base_counts_for(per_layer, homes_.main == 0);
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

// Copies the most routed RAM tier experts the main card does not hold yet into `n` slots of each layer.
void ExpertTier::seed_copies_enqueue(int64_t n_each, bool base_shares) {
    if (!base_ready()) return;
    const bool sized = !base_cap_.empty() || !ext_cap_.empty();
    // Placement stamps each copy in profile order so prompt loans choose survivors by recency regardless of size;
    // a lead-copies tier stamps the hottest newest so a lend before any decode keeps them.
    int64_t want_all = 0, got_all = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : (ext_lo_.empty() ? n_each : ext_n(l));
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(n, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t placed = 0;
        for (int64_t r = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            if (!pinned(l, e) || res_[(size_t) l * n_expert_ + e] >= 0) continue;
            const uint64_t stamp = lead_on_ ? core::policy::seed_stamp(top, placed) : 0;
            if (!place_with_reloc(l, e, homes_.main == 0, stamp)) { if (sized) continue; break; }
            ++placed;
        }
        want_all += n, got_all += placed;
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier seed: %lld of %lld copy slots filled from the %d experts a layer held in RAM",
                      (long long) got_all, (long long) want_all, cover_);
}

bool ExpertTier::seed_copies(int64_t n_each, bool base_shares) {
    seed_copies_enqueue(n_each, base_shares);
    return finish_bulk();
}
}  // namespace basalt::core
