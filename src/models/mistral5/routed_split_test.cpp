// src/models/mistral5/routed_split_test.cpp - the split of a routed read's experts between the link and the CPU pool, and the reads it
// pays for on a slow and on a fast link (routed_split.hpp).
#include "models/mistral5/routed_split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::models::mistral5;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }
}  // namespace

int main() {
    // a job of eight rows costs one unit; one row costs the weights' read and an eighth of the rows' half
    check(near(routed_units(8, 8), 1.0), "a full job is one unit");
    check(near(routed_units(1, 8), 0.5625), "one row pays the whole read");
    check(near(routed_units(9, 8), 1.5625), "a ninth row opens a second job");

    const std::vector<int> rows = {4, 80, 1, 24, 0, 2};
    const std::vector<int> order = {1, 3, 0, 5, 2};
    const auto total = [&] {
        double u = 0;
        for (int e : order) u += routed_units(rows[(size_t) e], 8);
        return u;
    }();

    const RoutedSplit none = routed_split(order, rows, 0, 8, 1.0, 1.0);
    check(none.copies == 0 && none.pool_rows == 111 && near(none.pool_units, total), "no staging: the pool takes every row");
    check(routed_split(order, rows, 8, 8, 1000.0, 1.0).copies == 0, "a slow link: nothing is copied in");

    const RoutedSplit all = routed_split(order, rows, 8, 8, 0.0, 1.0);
    check(all.copies == 5 && all.pool_rows == 0 && std::fabs(all.pool_units) < 1e-9, "a free link takes every expert");
    check(routed_split(order, rows, 2, 8, 0.0, 1.0).copies == 2, "never more copies than the staging holds");

    // the busiest experts go first, and neither side waits long for the other: one more copy would end after the pool
    for (double copy_ms : {0.2, 0.5, 1.0, 2.0, 4.0}) {
        const RoutedSplit s = routed_split(order, rows, 8, 8, copy_ms, 1.0);
        double units = 0;
        int left = 0;
        for (size_t i = (size_t) s.copies; i < order.size(); ++i) {
            units += routed_units(rows[(size_t) order[i]], 8);
            left += rows[(size_t) order[i]];
        }
        check(left == s.pool_rows && std::fabs(units - s.pool_units) < 1e-9, "the pool's share is what is not copied in");
        check(s.copies == (int) order.size() || (s.copies + 1) * copy_ms > s.pool_units, "one more copy would end after the pool");
    }
    check(routed_split({}, rows, 8, 8, 1.0, 1.0).copies == 0, "no expert off the card");
    // a link that still brings what it was given ahead starts later, and the pool gets as much more
    const RoutedSplit on_time = routed_split(order, rows, 8, 8, 0.5, 1.0), held_up = routed_split(order, rows, 8, 8, 0.5, 1.0, 2.0);
    check(held_up.copies < on_time.copies && 2.0 + (held_up.copies + 1) * 0.5 > held_up.pool_units, "a link that starts late copies less in");
    check(routed_split(order, rows, 8, 8, 0.5, 1.0, 100.0).copies == 0, "one that starts after the pool is done nothing");

    // the expected split follows the choices seen: even before the first read, then the busy experts' rows
    constexpr int NE = 512, K = 10, JOB = 8;
    const std::vector<uint8_t> off(NE, 1);
    RoutedChoices seen;
    seen.open(1, NE, K);
    const int even = seen.expect(0, off.data(), 1024, 0, JOB, 1, 1).pool_rows;
    check(std::abs(even - 1024 * K) < NE, "even choices add up to every row's");
    check(std::abs(seen.expect(0, off.data(), 16, 0, JOB, 1, 1).pool_rows - 16 * K) <= 1, "and so do those of a few rows");
    std::vector<int> busy(NE, 0);
    for (int e = 0; e < 40; ++e) busy[(size_t) e] = 4096 * K / 40;
    const double before = seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07).pool_units;
    seen.saw(0, busy, 4096);
    check(seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07).pool_units < 0.5 * before, "choices that fall on few experts leave the pool little");
    std::vector<uint8_t> held = off;
    for (int e = 0; e < 40; ++e) held[(size_t) e] = 0;
    check(seen.expect(0, held.data(), 4096, 256, JOB, 0.5, 0.07).pool_rows < 4096 * K / 20, "experts on the card are not counted");

    // the experts a layer gets while the card works towards its choices: the likeliest off the card, as many as the link brings meanwhile
    std::vector<int32_t> next;
    seen.likely(0, [](int) { return true; }, 40, next);
    check(next.size() == 40 && next.front() == 0 && next.back() == 39, "the experts the reads before chose come first");
    seen.likely(0, [&](int e) { return held[(size_t) e] != 0; }, 8, next);
    check(next.size() == 8 && next.front() == 40, "none that is on the card already");
    seen.likely(0, [](int e) { return e < 3; }, 8, next);
    check(next.size() == 3, "no more than are off the card");
    const RoutedSplit late = seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07), early = seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07, 40);
    check(early.pool_units < late.pool_units && early.pool_rows < 4096 * K / 20, "the pool and the link are spared those that came ahead");
    const RoutedSplit none_left = seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07, NE);
    check(none_left.copies == 0 && none_left.pool_rows == 0, "all of them ahead: nothing is left to split");

    // as many as the link brings in the time it was free before the layer's choices, by the rows, the reads before at half the weight
    RoutedChoices timed;
    timed.open(2, NE, K);
    check(timed.ahead(0, 1000, 0.07) == 0, "none before the layer's first read");
    timed.saw(0, busy, 1000, 5);
    check(timed.ahead(0, 1000, 0.07) == 71 && timed.ahead(0, 500, 0.07) == 35, "what fits into the time, less for fewer rows");
    check(timed.ahead(0, 100000, 0.07) == RoutedStage::kAhead, "no more than the staging has room for");
    check(timed.ahead(1, 1000, 0.07) == 0, "every layer has its own time");
    check(timed.ahead(0, 1000, 0) == 0 && timed.ahead(0, 1000, -1) == 0, "none on a link that was not timed");
    timed.saw(0, busy, 1000, 2);
    check(timed.ahead(0, 1000, 0.01) == 200 && timed.ahead(0, 1000, 0.03) == 100, "two thirds of the last read's time and one of that before");
    timed.saw(0, busy, 1000);
    check(timed.ahead(0, 1000, 0.03) < 100, "a read whose time could not be taken lowers it");

    // reads of different lengths tell what a layer takes whatever its rows
    RowTime both;
    check(!both.known() && both.at(1000) == 0, "nothing is known before the first read");
    both.saw(130, 1.0 + 130 * 0.002);
    check(near(both.at(1300), 12.6), "one length: all of it goes with the rows");
    both.saw(2000, 1.0 + 2000 * 0.002);
    check(std::fabs(both.at(1000) - 3.0) < 1e-6 && std::fabs(both.at(130) - 1.26) < 1e-6 && std::fabs(both.at(4000) - 9.0) < 1e-6, "two lengths: a part for every row and a part for none");
    RowTime falls;
    falls.saw(500, 4), falls.saw(1500, 3);
    check(falls.at(100) >= 3 && falls.at(100) <= 4 && falls.at(10000) <= 4, "a time that did not grow with the rows does not grow with them");
    RowTime steep;
    steep.saw(500, 1), steep.saw(1000, 4);
    check(steep.at(0) >= 0 && steep.at(100) >= 0, "never less than none");

    // the staging: what a layer's rows read never lies where the next layer's experts arrive, and all that is left to copy in has room
    uint32_t rnd = 1;
    const auto next_int = [&rnd](int n) { return (int) ((rnd = rnd * 1664525u + 1013904223u) >> 8) % n; };
    bool apart = true, inside = true, enough = true, exact = true;
    for (int round = 0; round < 2000; ++round) {
        const int off = 1 + next_int(NE), layers = 1 + next_int(6);
        RoutedStage stage;
        for (int l = 0; l < layers; ++l) {
            stage.own.push_back(RoutedStage::own_for(next_int(NE)));
            stage.ahead.push_back(std::min(off, next_int(RoutedStage::kAhead + 1)));
        }
        stage.ahead.push_back(0);
        stage.slots = stage.need(off);
        exact = exact && stage.slots <= 2 * off;
        RoutedStage as_open = stage;
        as_open.fit(off);
        exact = exact && as_open.ahead == stage.ahead;
        if (round % 2) stage.slots = std::max(1, stage.slots - next_int(stage.slots)), stage.fit(off);   // a staging opened for a shorter read
        for (int l = 0; l < layers; ++l) {
            const int got = stage.ahead[(size_t) l], own = stage.own_room(l, got);
            enough = enough && (round % 2 || own >= std::min(off - got, stage.own[(size_t) l]));
            std::vector<int> used((size_t) stage.slots, 0);
            const auto take = [&](int at) {
                if (at < 0 || at >= stage.slots) inside = false;
                else apart = apart && ++used[(size_t) at] == 1;
            };
            for (int k = 0; k < got; ++k) take(stage.ahead_at(l, k));
            for (int k = 0; k < own; ++k) take(stage.own_at(l, k));
            for (int k = 0; k < stage.ahead[(size_t) l + 1]; ++k) take(stage.ahead_at(l + 1, k));
        }
    }
    check(apart, "no slot is written while a layer still reads it");
    check(inside, "every slot is inside the staging");
    check(enough, "a layer has room for every expert left to copy in, or for as many as it is expected to");
    check(RoutedStage::own_for(0) > 0 && RoutedStage::own_for(40) > 40 && RoutedStage::own_for(NE) == RoutedStage::kOwn, "a little more than expected, at most kOwn");
    check(exact, "never more than two layers' experts, and a plan that fits stays as it is");

    // a layer of a card with a slow link and most experts off it, and of one with a fast link and fewer off it
    const auto pays = [&](int n, double copy_ms, int n_off, double card_ms_a_row) {
        RoutedChoices c;
        c.open(1, NE, K);
        std::vector<uint8_t> o(NE, 0);
        std::fill(o.begin(), o.begin() + n_off, (uint8_t) 1);
        const RoutedSplit s = c.expect(0, o.data(), n, 256, JOB, copy_ms, 0.07);
        return routed_pays(std::max(s.copies * copy_ms, s.pool_units * 0.07), card_ms_a_row < 0 ? -1 : card_ms_a_row * n, n_off * copy_ms);
    };
    check(pays(1024, 0.48, 446, -1), "slow link: a short read pays before anything is measured");
    check(pays(4096, 0.48, 446, 0.0045), "slow link: a longer one once the card's time is known");
    check(!pays(16384, 0.068, 292, -1), "fast link: a full chunk is not tried unmeasured");
    check(!pays(16384, 0.068, 292, 0.002), "fast link: nor when the card's time is known");
    check(pays(256, 0.068, 292, 0.002), "fast link: a short read still pays");
    check(!pays(512, 0.068, 292, -1) && pays(512, 0.068, 292, 292 * 0.068 / 4096), "fast link: the time of a longer pass is enough to try one");
    check(!routed_pays(0, 5, 5), "the card's own work outlasts the copies: never");
    check(routed_first(500, false) && routed_first(kRoutedTry, false) && !routed_first(kRoutedTry + 1, false), "a short read is tried unmeasured");
    check(!routed_first(500, true), "once: then its times decide");

    // a pass's copies have their own time: 10,034 rows on a fast link, 121 copies of 0.096 ms and 1.3 us a row, 26 ms a layer, against a
    // pass of 21 ms
    const double split = 121 * 0.096, card = 10034 * 0.0013;
    check(routed_pays(split, card, pass_layer_ms(267, 0, 0, 0.096)), "timed as a routed read's, the pass looks slower than it is");
    check(!routed_pays(split, card, pass_layer_ms(267, 317, 0.066, 0.096)), "by its own time it is the quicker one");
    check(routed_pays(70 * 0.096, 2013 * 0.0014, pass_layer_ms(267, 317, 0.066, 0.096)), "a short read stays a routed one");
    check(near(pass_layer_ms(267, 317, 0.066, 0.096), 317 * 0.066) && near(pass_layer_ms(400, 317, 0.066, 0.096), 400 * 0.066), "what it borrows is copied in too");
    check(near(pass_layer_ms(100, 0, 5, 0.1), 10) && near(pass_layer_ms(100, 0, 0, 0.1), 10), "one that was held up, or none yet: the routed reads' time");

    // a time that a hold-up made far too long is measured again, also where it leaves the link or the pool next to nothing
    std::vector<int> falling(NE), first(NE);
    for (int e = 0; e < NE; ++e) falling[(size_t) e] = std::max(1, 2500 / (e + 8)), first[(size_t) e] = e;
    const auto settles = [&](double copy_off, double job_off) {
        constexpr double REAL = 0.07;
        double copy_ms = REAL * copy_off, job_ms = REAL * job_off;
        for (int layer = 0; layer < 400; ++layer) {
            const RoutedSplit s = routed_split(first, falling, 256, JOB, copy_ms, job_ms);
            copy_ms = routed_retimed(copy_ms, s.copies * REAL, s.copies);
            job_ms = routed_retimed(job_ms, s.pool_units * REAL, s.pool_units);
        }
        return std::fabs(copy_ms / REAL - 1) < 0.1 && std::fabs(job_ms / REAL - 1) < 0.1;
    };
    check(settles(1, 1), "right times stay right");
    check(settles(20, 1) && settles(100, 1), "a link timed far too slow comes back");
    check(settles(1, 20) && settles(1, 100), "and so does the pool");
    check(settles(0.02, 1) && settles(1, 0.02), "or either of them timed too fast");
    check(near(routed_retimed(1, 48, 32), 1.125) && near(routed_retimed(1, 160, 320), 0.875), "from 32 on a layer counts a quarter");
    check(near(routed_retimed(1, 1e6, 100), 1.25), "a layer held up for long raises it by no more");
    check(near(routed_retimed(1, 200, 2), 1) && near(routed_retimed(1, 0.5, 2), 0.8125), "a few copies count when they were far quicker, not when slower");
    double few = 1;
    for (int layer = 0; layer < 400; ++layer) few = routed_retimed(few, layer % 2 ? 9.6 : 6.4, 8);
    check(near(few, 1) && near(routed_retimed(1, 0, 0), 1), "a few that scatter do not pull it down, none change nothing");

    // the host room: the same for every read, and only from what the experts leave
    const RoutedRoom room = routed_room(NE, K, 768);
    check(room.choices == 16384ull * 10 * 4 && room.latent == 16384ull * 768 * 4 && room.table == 2ull * 512 * sizeof(void*), "a chunk's rows");
    check(room.pool == 32768ull * 768 * 4, "the pool's rows");
    check(room.pinned() == 2 * room.choices + room.latent + room.table + room.pool, "the choices twice: the card's and the pool's");
    check(routed_act_stride(768) == 896 && room.pageable == 16384ull * 896, "an activation: 768 values and 96 bytes, to whole 64");
    const uint64_t need = room.pinned() + room.pageable, tier = 40ull << 30;
    check(routed_room_opens(tier + need, tier, room) && !routed_room_opens(tier + need - 1, tier, room), "a byte short: no room");
    check(!routed_room_opens(tier - 1, tier, room) && !routed_room_opens(0, 0, room), "a tier past its room, no reading of the RAM: no room");

    // a driver that refused a layer gets no more to page-lock on its silence, only on its word
    check(routed_room_backed(true, false, 0, 100) && !routed_room_backed(false, false, 0, 100), "nothing told: only after no refusal");
    for (const bool all : {false, true})
        check(routed_room_backed(all, true, 100, 100) && !routed_room_backed(all, true, 99, 100), "what is told decides");
    const uint64_t pins = room.pinned();
    check(routed_pin_need(room, 2 * pins) == 2 * pins && routed_pin_need(room, 1) == pins, "the probe's bytes where they are more than the room");

    // the two kinds of memory keep their own time
    LinkTimes link;
    link.probed(0.07, 0);
    check(near(link.of(true), 0.07) && near(link.of(false), 0.14), "not page-locked and not timed: twice as long");
    link.probed(0.07, 0.5);
    check(near(link.of(true), 0.07) && near(link.of(false), 0.5), "not page-locked: its own time from the start");
    link.probed(0.07, 0.01);
    check(near(link.of(false), 0.07), "never quicker than page-locked memory");
    for (int layer = 0; layer < 400; ++layer) link.of(false) = routed_retimed(link.of(false), 100 * 0.35, 100);
    check(std::fabs(link.of(false) / 0.35 - 1) < 0.01 && near(link.of(true), 0.07), "its layers move its time and leave the other");
    link.probed(-1, 0.5);
    check(link.of(true) < 0 && link.of(false) < 0, "a failed probe is one for both");

    // rows past the room wait for the card: below it a layer takes the longer of both sides, above it the pool's rest on top
    RoutedSplit s;
    s.copies = 100, s.pool_units = 1000, s.pool_rows = kRoutedPoolRows;
    check(near(routed_layer_ms(s, 0.5, 0.07), 70) && near(routed_layer_ms(s, 1.0, 0.07), 100), "one turn: side by side");
    s.pool_rows = 2 * kRoutedPoolRows;
    check(near(routed_layer_ms(s, 0.5, 0.07), 50 + 35) && near(routed_layer_ms(s, 0.1, 0.07), 70), "two turns: the second after the card");
    check(near(routed_turn_units(3, 20, 8), routed_units(20, 8)), "a turn's units are those of its jobs");

    // startup ranked prior: tie-breaks likely() by profile rank on cold start while conserving expected pair count
    {
        RoutedChoices ranked;
        ranked.open(1, NE, K);
        ranked.seed_ranked(0, [&](int r) { return NE - 1 - r; });   // reverse expert IDs: NE - 1 hottest
        std::vector<int32_t> top;
        ranked.likely(0, [](int) { return true; }, 5, top);
        check(top.size() == 5 && top[0] == NE - 1 && top[1] == NE - 2 && top[4] == NE - 5,
              "cold likely() follows startup profile rank");
        const RoutedSplit s64 = ranked.expect(0, off.data(), 64, 0, JOB, 1.0, 1.0);
        check(std::abs(s64.pool_rows - 64 * K) <= 2, "ranked prior conserves expected pairs at 64 rows");
        // With the hottest 84 experts on the card, occupancy at 64 rows hits far fewer than kOwn=256 off-card experts.
        std::vector<uint8_t> cold_off(NE, 1);
        for (int r = 0; r < 84; ++r) cold_off[(size_t) (NE - 1 - r)] = 0;
        const RoutedSplit free64 = ranked.expect(0, cold_off.data(), 64, RoutedStage::kOwn, JOB, 0.0, 1.0);
        check(free64.pool_rows == 0 && free64.copies < RoutedStage::kOwn,
              "off-card occupancy at 64 rows hits fewer unique experts than kOwn");
    }

    // cold full-layer pass staging displacement and card-time estimators
    {
        constexpr uint64_t MiB = 1ull << 20;
        check(routed_pass_staged(428, 468, 428, 28, 512, 0, 4000 * MiB, 3342336, 2000 * MiB) == 468,
              "measured pass_staged overrides cold estimate");
        check(routed_pass_staged(428, 0, 428, 28, 512, 0, 1000 * MiB, 3342336, 5000 * MiB) == 428,
              "ample VRAM displaces no extra copies");
        const int disp = routed_pass_staged(428, 0, 428, 28, 512, 0, 2600 * MiB, 3342336, 3600 * MiB);
        check(disp > 428 && disp <= 512, "borrowing VRAM for pass staging counts displaced copies");
        check(routed_pass_staged(426, 0, 426, 28, 512, 86, 9000 * MiB, 3342336, 1000 * MiB) == 512 - 86,
              "displaced copies never exceed experts past main homes");

        const uint64_t d2h_b = (10ull + 768ull) * 4ull;
        const double c64 = routed_cold_card_layer_ms(64, 46, d2h_b, 3342336, 0.139);
        const double c4096 = routed_cold_card_layer_ms(4096, 46, d2h_b, 3342336, 0.139);
        check(c64 > kColdCardFixedMs && c64 < 0.5 && c4096 > c64 && c4096 < 12.0,
              "cold card layer estimate stays bounded across short and medium reads");
        // After one 64-row routed read taking 0.39 ms/layer (0.25 ms fixed + 0.14 ms row-proportional),
        // extrapolating to 6,000 rows peels the fixed floor instead of multiplying 0.39 * (6000 / 64) = 36.6 ms.
        const double m6000 = routed_measured_card_layer_ms(6000, 0.39, 64.0, 1.0);
        check(m6000 > 10.0 && m6000 < 16.0, "measured card extrapolation peels fixed per-layer sync floor");

        // With the hardware cold_slope prior, a noisy 97-row read at 3.9 us/row (0.3783 ms) shrinks toward the
        // hardware slope when extrapolating to 14,856 rows instead of collapsing below half the cold estimate.
        const double cold_slope = routed_cold_card_slope_ms(70, d2h_b, 3342336, 0.256);
        const double m14856_raw = routed_measured_card_layer_ms(14856, 97.0 * 0.0039, 97.0, 1.0);
        const double m14856_prior = routed_measured_card_layer_ms(14856, 97.0 * 0.0039, 97.0, 1.0, cold_slope);
        check(m14856_prior > m14856_raw && m14856_prior > 24.0 && m14856_prior < 32.0,
              "short-read card extrapolation shrinks toward cold hardware slope");

        // Routed loan displacement counts on-card experts evicted when work bytes exceed available VRAM.
        check(routed_loan_displaced(28, 512, 0, 103, 500 * MiB, 0, 3342336, 512 * MiB) == 0,
              "routed work fitting in available VRAM displaces no experts");
        const int r_disp = routed_loan_displaced(28, 512, 0, 103, 2600 * MiB, 0, 3342336, 512 * MiB);
        check(r_disp > 15 && r_disp <= 103, "wide routed work exceeding available VRAM displaces on-card experts");
        check(routed_loan_displaced(28, 512, 86, 103, 9000 * MiB, 0, 3342336, 0) == 17,
              "routed loan displacement never exceeds non-home on-card slots");

        // A narrow 97-row observation cannot suppress off-card traffic on a 14,856-row prompt.
        RoutedChoices narrow;
        narrow.open(1, NE, K);
        narrow.seed_ranked(0, [](int r) { return r; });
        std::vector<int> narrow_97(NE, 0);
        for (int e = 0; e < 103; ++e) narrow_97[(size_t) e] = 7;
        for (int e = 103; e < 143; ++e) narrow_97[(size_t) e] = 6;
        narrow.saw(0, narrow_97, 97, 0.4);
        std::vector<uint8_t> off103(NE, 0);
        for (int e = 103; e < NE; ++e) off103[(size_t) e] = 1;
        const RoutedSplit s14k = narrow.expect(0, off103.data(), 14856, 256, JOB, 0.256, 0.120, 0);
        check(routed_layer_ms(s14k, 0.256, 0.120) > 150.0,
              "wide expectation after a narrow 97-row read stays anchored to the prior");
    }

    // 28-MoE-layer top-10 cold Turn 1 crossover: routed pays across 65..6,500 rows and yields to full-layer pass above ~7K
    {
        constexpr int NL = 28, USED = K, ON = 84, OFF = NE - ON;
        constexpr uint64_t BLOB = 3342336, MiB = 1ull << 20;
        constexpr double COPY_MS = 0.139, JOB_MS = 0.055;
        RoutedChoices cold;
        cold.open(NL, NE, USED);
        for (int l = 0; l < NL; ++l) cold.seed_ranked(l, [](int r) { return r; });
        std::vector<uint8_t> off_mask(NE, 0);
        for (int e = ON; e < NE; ++e) off_mask[(size_t) e] = 1;
        const auto cold_pays = [&](int n) {
            const int staged = routed_pass_staged(OFF, 0, OFF, NL, NE, 0, 2600 * MiB, BLOB, 3600 * MiB);
            double split_sum = 0, copies_sum = 0;
            for (int l = 0; l < NL; ++l) {
                const RoutedSplit sp = cold.expect(l, off_mask.data(), n, std::min(OFF, RoutedStage::kOwn), JOB, COPY_MS, JOB_MS);
                split_sum += routed_layer_ms(sp, COPY_MS, JOB_MS);
                copies_sum += pass_layer_ms(OFF, staged, COPY_MS, COPY_MS);
            }
            const double card_sum =
                NL * routed_cold_card_layer_ms(n, 46, (uint64_t) (USED + 768) * 4, BLOB, COPY_MS);
            return routed_pays(split_sum, card_sum, copies_sum);
        };
        for (int n : {65, 128, 256, 512, 1024, 2048, 4096, 6500})
            check(cold_pays(n), "cold Turn 1 routed_pays holds across 65..6,500 rows");
        check(!cold_pays(8192) && !cold_pays(16384), "cold Turn 1 switches to full-layer pass above ~7K rows");
    }

    if (failures) return 1;
    std::printf("mistral5 routed split: ok\n");
    return 0;
}
