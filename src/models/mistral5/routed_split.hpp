// src/models/mistral5/routed_split.hpp - which experts of a routed read go over the link, and whether such a read pays (no GPU
// types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

/// The longest routed read: one chunk of the prompt path.
inline constexpr int kRoutedRows = 16384;
/// The pool's rows of a layer that have page-locked room at once. A layer that leaves the pool more takes them in turns.
inline constexpr int kRoutedPoolRows = 32768;

/// The bytes between two latent rows as the pool reads them: 8-bit values with an eighth of scales and sums, to whole 64.
inline size_t routed_act_stride(int n_latent) { return ((size_t) n_latent + (size_t) n_latent / 8 + 63) / 64 * 64; }

/// The host memory of the routed reads, the same for every length and opened once.
struct RoutedRoom {
    uint64_t choices = 0;    ///< [rows * used] int32: the choices, and again the pairs of the pool's rows
    uint64_t latent = 0;     ///< [rows][latent] FP32
    uint64_t table = 0;      ///< [2][experts] addresses
    uint64_t pool = 0;       ///< [kRoutedPoolRows][latent] FP32
    uint64_t pageable = 0;   ///< [rows] activations as the pool reads them
    uint64_t pinned() const { return 2 * choices + latent + table + pool; }
};

inline RoutedRoom routed_room(int experts, int used, int latent) {
    RoutedRoom r;
    r.choices = (uint64_t) kRoutedRows * used * sizeof(int32_t);
    r.latent = (uint64_t) kRoutedRows * latent * sizeof(float);
    r.table = (uint64_t) 2 * experts * sizeof(void*);
    r.pool = (uint64_t) kRoutedPoolRows * latent * sizeof(float);
    r.pageable = (uint64_t) kRoutedRows * routed_act_stride(latent);
    return r;
}

/// Whether the start opens that room, for the engine and its dry run alike: `ram` is what the expert tier could take when it was sized
/// (core::ram_tier_room), `taken` what it and the buffers beside it did take. The room only gets what is left, so no expert loses its
/// place for it. Without it every read copies all off-card experts in.
inline bool routed_room_opens(uint64_t ram, uint64_t taken, const RoutedRoom& r) {
    return ram >= taken && ram - taken >= r.pinned() + r.pageable;
}

/// The staging of a routed read, in experts. While a layer's rows read the experts that came ahead of its choices and those it copied in
/// itself, the next layer's ahead arrive. So odd layers get theirs at one end and even layers at the other, and a layer's own copies lie
/// between the two. Every slot takes a copy's place on the card, so it holds what the layers are expected to need.
struct RoutedStage {
    static constexpr int kOwn = 256, kAhead = 200;   ///< the most a layer copies in itself, and the most it gets ahead of its choices
    std::vector<int> own;                            ///< [layers] room for what each layer copies in itself
    std::vector<int> ahead;                          ///< [layers + 1] the experts each layer gets ahead, none after the last
    int slots = 0;                                   ///< the open staging's

    /// Room for a layer that is expected to copy `n` in itself: a quarter more, as its rows' choices are not those expected.
    static int own_for(int n) { return std::min(kOwn, n + n / 4 + 8); }

    bool any() const { return std::any_of(ahead.begin(), ahead.end(), [](int n) { return n > 0; }); }

    /// The slots it takes when a layer has at most `off` experts off the card.
    int need(int off) const {
        int most = std::min(off, ahead[0]);
        for (size_t l = 0; l < own.size(); ++l) most = std::max(most, std::min(off, own[l] + ahead[l]) + ahead[l + 1]);
        return most;
    }
    /// Fewer ahead where the open staging has fewer slots than that.
    void fit(int off) {
        ahead[0] = std::min(ahead[0], slots);
        for (size_t l = 0; l < own.size(); ++l) ahead[l + 1] = std::clamp(slots - std::min(off, own[l] + ahead[l]), 0, ahead[l + 1]);
    }

    /// The room for layer `l`'s own copies when `got` of its experts came ahead, and the slots of either kind's k-th.
    int own_room(int l, int got) const { return slots - got - ahead[(size_t) l + 1]; }
    int ahead_at(int l, int k) const { return l % 2 ? k : slots - 1 - k; }
    int own_at(int l, int k) const { return ahead_at(l + 1, ahead[(size_t) l + 1] + k); }
};

/// What must be left to page-lock before the start: the room, or what the link's probe takes for a moment where that is more.
inline uint64_t routed_pin_need(const RoutedRoom& r, uint64_t probe) { return std::max<uint64_t>(r.pinned(), probe); }

/// Whether the start may page-lock `need` bytes more. `told`: it is known what the driver still backs, `left`. Where it is not, only if
/// every layer was page-locked: past what a driver backs, a card can stop answering for good.
inline bool routed_room_backed(bool all_locked, bool told, uint64_t left, uint64_t need) { return told ? left >= need : all_locked; }

struct RoutedSplit {
    int copies = 0;          ///< the first experts of the order are copied in
    int pool_rows = 0;       ///< the rows of the others, the CPU pool's
    double pool_units = 0;   ///< their work, in full jobs
};

/// The work of `rows` rows of one expert in full jobs of `job_rows` rows. A job reads the expert's weights once: half its cost is
/// that read, half goes with its rows.
inline double routed_units(int rows, int job_rows) {
    return 0.5 * ((rows + job_rows - 1) / job_rows) + 0.5 * rows / job_rows;
}

/// The work of a turn of the pool: `jobs` jobs that hold `rows` rows between them.
inline double routed_turn_units(size_t jobs, int rows, int job_rows) { return 0.5 * (double) jobs + 0.5 * rows / job_rows; }

/// `order`: the off-card experts a layer's rows chose, the most rows first; `rows[e]`: the rows of expert e. Experts are copied in from
/// the front, at most `room`, until one more copy (`copy_ms` each) would end after the pool's work on the others (`job_ms` a full job).
/// The pool has `more_ms` beside the copies: the link may still bring what it was given ahead before them, and the card computes its own
/// experts' rows after them before it needs the pool's.
inline RoutedSplit routed_split(const std::vector<int>& order, const std::vector<int>& rows, int room, int job_rows, double copy_ms,
                                double job_ms, double more_ms = 0) {
    RoutedSplit s;
    for (int e : order) s.pool_rows += rows[(size_t) e], s.pool_units += routed_units(rows[(size_t) e], job_rows);
    room = std::min(room, (int) order.size());
    while (s.copies < room && more_ms + (s.copies + 1) * copy_ms <= s.pool_units * job_ms) {
        const int n = rows[(size_t) order[(size_t) s.copies++]];
        s.pool_rows -= n, s.pool_units -= routed_units(n, job_rows);
    }
    return s;
}

/// The time of a copy, or of a full job, after a layer in which `n` of them took `ms`. Fewer than 32 scatter and carry what a batch costs by
/// itself, so they only count when they took less than half as long as thought: a time that a hold-up made far too long leaves that side few,
/// and they bring it back. One layer raises it by a quarter at most.
inline double routed_retimed(double now, double ms, double n) {
    const double each = ms / n;
    if (n < 32 && !(each < 0.5 * now)) return now;
    return 0.75 * now + 0.25 * std::min(each, 2 * now);
}

/// The link's time an expert, one for page-locked memory and one for a layer the driver did not page-lock: such a copy goes through the
/// driver's own buffer. One that was not timed at the start (0) counts as twice as long.
struct LinkTimes {
    double locked = 0, held = 0;
    void probed(double ms, double held_ms) { locked = ms, held = ms > 0 && held_ms > 0 ? std::max(ms, held_ms) : 2 * ms; }
    double& of(bool layer_locked) { return layer_locked ? locked : held; }
};

/// A time with a part for every row and a part for none, from the reads before, each at half the weight of the next.
class RowTime {
public:
    void saw(int rows, double ms) {
        for (double* s : {&n_, &x_, &y_, &xx_, &xy_}) *s *= 0.5;
        n_ += 1, x_ += rows, y_ += ms, xx_ += (double) rows * rows, xy_ += rows * ms;
    }
    bool known() const { return n_ > 0; }
    /// That of `rows` rows. Reads of about one length do not tell the two parts apart: then all of it goes with the rows.
    double at(int rows) const {
        if (!known()) return 0;
        const double x = x_ / n_, y = y_ / n_, spread = xx_ / n_ - x * x, each = y / x;
        const double slope = spread > 0.01 * x * x ? std::clamp((xy_ / n_ - x * y) / spread, 0., each) : each;
        return y + slope * (rows - x);
    }

private:
    double n_ = 0, x_ = 0, y_ = 0, xx_ = 0, xy_ = 0;
};

/// What a layer of a routed read is expected to need of the link and the pool, from the choices of the reads before: the rows
/// that chose each expert, older reads at half the weight of the next. Before a layer's first read all experts are as likely.
/// And how long the link has nothing to do before those choices, by the rows.
class RoutedChoices {
public:
    void open(int layers, int experts, int used) {
        experts_ = experts, even_ = (double) used / experts;
        chosen_.assign((size_t) layers * experts, 0.f);
        prior_.assign((size_t) layers * experts, (float) even_);
        rows_.assign((size_t) layers, 0.);
        free_.assign((size_t) layers, {});
    }

    /// Seed layer `l`'s prior routing share from the startup expert order (`ranked(0)` hottest .. `ranked(experts - 1)` coldest).
    template <class Ranked> void seed_ranked(int l, const Ranked& ranked) {
        if (experts_ <= 0 || l < 0 || (size_t) (l + 1) * experts_ > prior_.size()) return;
        float* p = prior_.data() + (size_t) l * experts_;
        const double used = even_ * experts_;
        double sum = 0;
        for (int r = 0; r < experts_; ++r) sum += 1.0 / ((double) r + kPriorRank0);
        const double scale = sum > 0 ? used / sum : even_;
        for (int r = 0; r < experts_; ++r) {
            const int e = ranked(r);
            if (e >= 0 && e < experts_) p[e] = (float) (scale / ((double) r + kPriorRank0));
        }
    }

    /// Layer `l` of a read of `rows` rows: `chosen[e]` of them chose expert e. The link was free for `free_ms` before they had.
    void saw(int l, const std::vector<int>& chosen, int rows, double free_ms = 0) {
        float* c = chosen_.data() + (size_t) l * experts_;
        for (int e = 0; e < experts_; ++e) c[e] = 0.5f * c[e] + (float) chosen[(size_t) e];
        rows_[(size_t) l] = 0.5 * rows_[(size_t) l] + rows;
        free_[(size_t) l].saw(rows, free_ms);
    }

    /// The experts that fit into the link's free time before layer `l` of a read of `rows` rows chooses, `copy_ms` each
    /// (bounded by `max_ms` when non-negative). None before the layer's first read.
    int ahead(int l, int rows, double copy_ms, double max_ms = -1) const {
        double ms = free_[(size_t) l].at(rows);
        if (max_ms >= 0) ms = std::min(ms, max_ms);
        return ms > 0 && copy_ms > 0 ? (int) std::min<double>(RoutedStage::kAhead, ms / copy_ms) : 0;
    }

    /// The split of layer `l` a read of `rows` rows is expected to get; `off[e]`: expert e is off the card. The `ahead` busiest of them
    /// are on the card by then.
    RoutedSplit expect(int l, const uint8_t* off, int rows, int room, int job_rows, double copy_ms, double job_ms, int ahead = 0) {
        const float* c = chosen_.data() + (size_t) l * experts_;
        const float* p = prior_.data() + (size_t) l * experts_;
        const double seen = rows_[(size_t) l];
        const double prior_rows = kEvenRows + 0.25 * std::max(0.0, (double) rows - seen);
        const double denom = seen + prior_rows;
        expected_.assign((size_t) experts_, 0);
        rates_.assign((size_t) experts_, 0.);
        candidates_.clear();
        for (int e = 0; e < experts_; ++e) {
            if (!off[e]) continue;
            const double rate = (c[e] + prior_rows * p[e]) / denom;
            if (rate <= 0) continue;
            rates_[(size_t) e] = rate;
            candidates_.push_back(e);
        }
        std::sort(candidates_.begin(), candidates_.end(),
                  [&](int a, int b) { return rates_[(size_t) a] != rates_[(size_t) b] ? rates_[(size_t) a] > rates_[(size_t) b] : a < b; });
        order_.clear();
        double hits = 0, rem_rows = 0;   // unique experts hit by occupancy 1 - (1 - rate)^rows, conserving expected pair count
        int tail_e = -1;
        for (int e : candidates_) {
            const double rate = rates_[(size_t) e];
            const double mu = rows * rate;
            const double hit = rate >= 1.0 ? 1.0 : 1.0 - std::pow(1.0 - rate, rows);
            hits += hit;
            if (hits < 1.0 - 1e-9) {
                rem_rows += mu;
                tail_e = e;
                continue;
            }
            hits -= 1.0;
            const double tot = mu + rem_rows;
            const int cnt = std::max(1, (int) std::lround(tot));
            rem_rows = tot - cnt;
            expected_[(size_t) e] = cnt;
            order_.push_back(e);
        }
        if (tail_e >= 0 && hits >= 0.5 && rem_rows >= 0.5) {
            expected_[(size_t) tail_e] = std::max(1, (int) std::lround(rem_rows));
            order_.push_back(tail_e);
        }
        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return expected_[(size_t) a] > expected_[(size_t) b]; });
        order_.erase(order_.begin(), order_.begin() + std::min<std::ptrdiff_t>(ahead, (std::ptrdiff_t) order_.size()));
        return routed_split(order_, expected_, room, job_rows, copy_ms, job_ms);
    }

    /// The `n` experts that layer `l` most likely chooses of those `off(e)` names, by the reads before, the likeliest first.
    template <class Off> void likely(int l, const Off& off, int n, std::vector<int32_t>& out) const {
        const float* c = chosen_.data() + (size_t) l * experts_;
        const float* p = prior_.data() + (size_t) l * experts_;
        out.clear();
        for (int e = 0; e < experts_; ++e)
            if (off(e)) out.push_back(e);
        const size_t k = std::min(out.size(), (size_t) std::max(n, 0));
        std::partial_sort(out.begin(), out.begin() + (std::ptrdiff_t) k, out.end(), [c, p](int32_t a, int32_t b) {
            const float wa = c[a] + (float) kEvenRows * p[a], wb = c[b] + (float) kEvenRows * p[b];
            return wa != wb ? wa > wb : a < b;
        });
        out.resize(k);
    }

private:
    static constexpr double kEvenRows = 64;     // the rows' worth of prior choices beside the seen ones: a short read misses most experts
    static constexpr double kPriorRank0 = 8.0;  // Zipf rank offset for startup profile weights 1 / (rank + kPriorRank0)
    int experts_ = 0;
    double even_ = 0;
    std::vector<float> chosen_;   // [layer * experts + e]
    std::vector<float> prior_;    // [layer * experts + e]
    std::vector<double> rows_;    // [layer]
    std::vector<RowTime> free_;   // [layer]
    std::vector<double> rates_;
    std::vector<int> candidates_, expected_, order_;
};

/// What the link and the pool are expected to take for a layer, side by side. The rows past kRoutedPoolRows wait for their turn until the
/// card has done its part, so their share of the pool's time comes on top.
inline double routed_layer_ms(const RoutedSplit& s, double copy_ms, double job_ms) {
    const double pool = s.pool_units * job_ms, first = s.pool_rows > kRoutedPoolRows ? pool * kRoutedPoolRows / s.pool_rows : pool;
    return std::max(s.copies * copy_ms, first) + (pool - first);
}

/// What a layer's copies of a pass are expected to take. `off`: its experts off the card now; `staged`: what a layer of the last pass
/// copied in, more where the pass borrowed the card's copies of experts for its buffers (0: no pass yet). `pass_ms`: the link's time an
/// expert in a pass, whose hundreds of copies a layer run back to back; `routed_ms`: in a routed read, whose copies are fewer and run beside
/// the pool's reads of RAM. The shorter counts: a pass that was held up would otherwise keep every later one out.
inline double pass_layer_ms(int off, int staged, double pass_ms, double routed_ms) {
    return std::max(off, staged) * (pass_ms > 0 ? std::min(pass_ms, routed_ms) : routed_ms);
}

/// Off-card experts a layer of a full-layer pass stages: `max(off, staged)` once a pass was timed (`staged > 0`), else `off`
/// plus this layer's share of the copies displaced when `work_bytes + 2 * most_off * slot_bytes` exceeds `avail_bytes`.
inline int routed_pass_staged(int off, int staged, int most_off, int n_moe, int n_expert, int main_homes,
                              uint64_t work_bytes, uint64_t slot_bytes, uint64_t avail_bytes) {
    if (staged > 0 || n_moe <= 0 || slot_bytes == 0) return std::max(off, staged);
    const uint64_t need = work_bytes + 2ull * (uint64_t) std::max(0, most_off) * slot_bytes;
    if (need <= avail_bytes) return off;
    const uint64_t per_layer_b = (uint64_t) n_moe * slot_bytes;
    const int displaced = (int) std::min<uint64_t>((uint64_t) std::max(0, n_expert),
                                                   (need - avail_bytes + per_layer_b - 1) / per_layer_b);
    const int max_off = std::max(off, n_expert - std::max(0, main_homes));
    return std::min(max_off, off + displaced);
}

inline constexpr double kColdCardFixedMs = 0.25;
inline constexpr double kColdCardSmMs = 0.115;
inline constexpr double kCardSlopePriorRows = 512.0;

/// On-card experts per layer displaced when a routed read borrows `work_bytes + stage_slots * slot_bytes` above
/// `avail_bytes` from a partially-lendable tier.
inline int routed_loan_displaced(int n_moe, int n_expert, int main_homes, int on_card, uint64_t work_bytes,
                                 int stage_slots, uint64_t slot_bytes, uint64_t avail_bytes) {
    if (n_moe <= 0 || slot_bytes == 0 || on_card <= main_homes) return 0;
    const uint64_t need = work_bytes + (uint64_t) std::max(0, stage_slots) * slot_bytes;
    if (need <= avail_bytes) return 0;
    const uint64_t per_layer_b = (uint64_t) n_moe * slot_bytes;
    const int disp = (int) std::min<uint64_t>((uint64_t) std::max(0, n_expert),
                                              (need - avail_bytes + per_layer_b - 1) / per_layer_b);
    return std::min(disp, std::max(0, on_card - std::max(0, main_homes)));
}

/// Hardware-derived per-row device work and readback slope before routed reads have measured wider prompts.
inline double routed_cold_card_slope_ms(int sm_count, uint64_t d2h_row_bytes, uint64_t blob_bytes, double copy_ms) {
    const double gpu_per_row = kColdCardSmMs / (double) std::max(sm_count, 1);
    const double d2h_per_row =
        (blob_bytes > 0 && copy_ms > 0) ? copy_ms * (double) d2h_row_bytes / (double) blob_bytes : 0.0;
    return gpu_per_row + d2h_per_row;
}

/// Estimated per-layer device work and choice/activation readback before any routed read has measured it.
inline double routed_cold_card_layer_ms(int rows, int sm_count, uint64_t d2h_row_bytes, uint64_t blob_bytes,
                                        double copy_ms) {
    if (rows <= 0) return 0;
    return kColdCardFixedMs + (double) rows * routed_cold_card_slope_ms(sm_count, d2h_row_bytes, blob_bytes, copy_ms);
}

/// Extrapolate weighted-average per-layer device time (`card_ms / card_reads` at `card_rows / card_reads` rows) to `rows`
/// rows without multiplying fixed per-layer launch and sync overhead across wider reads. When `cold_slope > 0`, short
/// reads shrink toward the hardware per-row slope with weight `kCardSlopePriorRows`.
inline double routed_measured_card_layer_ms(int rows, double card_ms, double card_rows, double card_reads,
                                            double cold_slope = -1.0) {
    if (rows <= 0 || card_rows <= 0) return -1;
    const double w = card_reads > 0 ? card_reads : 1.0;
    const double mean_ms = card_ms / w, mean_rows = card_rows / w;
    const double fixed = std::min(0.8 * mean_ms, kColdCardFixedMs);
    const double meas_row_ms = std::max(0.0, mean_ms - fixed);
    const double slope = cold_slope > 0
                             ? (meas_row_ms + kCardSlopePriorRows * cold_slope) / (mean_rows + kCardSlopePriorRows)
                             : meas_row_ms / mean_rows;
    return fixed + slope * (double) rows;
}

/// Minimum row count to dispatch routed activation quantization across the CPU pool (chunked by `kRoutedQuantChunk`).
inline constexpr int kRoutedQuantParallelRows = 64;
inline constexpr int kRoutedQuantChunk = 16;

/// Quantize flagged rows (`quant[r] != 0`) over `[0, rows)` via `quant_row(r)`, dispatching chunks of
/// `kRoutedQuantChunk` rows through `parallel_for(n_chunks, fn, ctx)` once `rows >= kRoutedQuantParallelRows`.
template <class ParallelFor, class QuantRow>
inline void routed_quant_rows(int rows, const char* quant, ParallelFor&& parallel_for, QuantRow&& quant_row) {
    if (rows <= 0) return;
    if (rows < kRoutedQuantParallelRows) {
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) quant_row(r);
        return;
    }
    struct Ctx {
        const char* quant;
        int rows;
        QuantRow* fn;
    } ctx{quant, rows, &quant_row};
    auto chunk_fn = [](void* p, int block) {
        const auto& c = *static_cast<const Ctx*>(p);
        const int r0 = block * kRoutedQuantChunk;
        const int r1 = std::min(c.rows, r0 + kRoutedQuantChunk);
        for (int r = r0; r < r1; ++r)
            if (c.quant[(size_t) r]) (*c.fn)(r);
    };
    const int blocks = (rows + kRoutedQuantChunk - 1) / kRoutedQuantChunk;
    parallel_for(blocks, chunk_fn, &ctx);
}

/// Whether a routed read is expected to take less than a pass that copies every off-card expert in. All in milliseconds, summed over
/// the layers: `split`, the link and the pool side by side; `card`, the card's work until the choices are back, or its upper bound
/// from a pass (negative: neither yet, then taken as long as the split); `copies`, a pass's copies, which the card's work of a pass
/// can hide behind but not shorten. On a link fast enough that the card's own work outlasts the copies this is never true.
inline bool routed_pays(double split, double card, double copies) { return split + (card < 0 ? split : card) < copies; }

/// Whether a read of `rows` rows is tried as the first routed one although the estimate is against it. Before one there is only a split for even
/// choices, the longest there is, and a pass's time, which holds its copies: short reads would stay passes for good. What the first one
/// measures decides from then on.
inline constexpr int kRoutedTry = 2048;
inline bool routed_first(int rows, bool measured) { return !measured && rows <= kRoutedTry; }

}  // namespace basalt::models::mistral5
