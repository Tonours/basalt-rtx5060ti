// src/models/mistral5/prompt_file_ring_test.cpp - a pass's file-only experts reach the staging byte for byte through the ring of banks,
// ahead of their layers and never from a bank read into again too early (no GPU).
#include "models/mistral5/prompt_file_ring.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

namespace {

using basalt::models::mistral5::PromptFileRing;
using Plan = std::vector<std::vector<PromptFileRing::Expert>>;   // [layer]

int g_fail = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) {                                                 \
            std::printf("%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                               \
        }                                                           \
    } while (0)

constexpr int kExperts = 24;
constexpr uint8_t kUntouched = 0x5a;
// longer and shorter than a read's piece and than a page; the file ends with the last expert, inside a page
const std::vector<uint64_t> kBlob = {70001, (256u << 10) + 13, 4096, 100, 300000, 12289};
constexpr uint64_t kLargest = 300000;
constexpr uint64_t kSection = 777;   // the experts start inside a page

std::vector<uint8_t> g_file;

uint64_t expert_at(int layer, int e) {
    uint64_t at = kSection;
    for (int l = 0; l < layer; ++l) at += kBlob[(size_t) l] * kExperts;
    return at + kBlob[(size_t) layer] * (uint64_t) e;
}

// `counts[l]` experts of each layer picked at random, their staging slots in another order than their places in the file.
Plan make_plan(std::mt19937& rng, const std::vector<int>& counts) {
    Plan plan(counts.size());
    for (size_t l = 0; l < counts.size(); ++l) {
        std::vector<int> pick((size_t) kExperts);
        for (int e = 0; e < kExperts; ++e) pick[(size_t) e] = e;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int i = 0; i < counts[l]; ++i) plan[l].push_back({expert_at((int) l, pick[(size_t) i]), kBlob[l], counts[l] - 1 - i});
    }
    return plan;
}

enum class Lag { None, Waited, Random };

// The card's side. Copies queued from a bank read its bytes only when they run: at once, when somebody waits for them, or at some query.
// They run in the order they were queued, as a stream's do.
struct Card final : PromptFileRing::Copies {
    struct Copy {
        const uint8_t* from;
        const uint8_t* want;
        uint8_t* to;
        uint64_t bytes;
    };
    struct Job {
        int bank;
        std::vector<Copy> copies;
    };
    Lag lag;
    std::mt19937 rng{11};
    std::deque<Job> out;
    const Plan* plan = nullptr;
    int layer = 0;
    std::vector<std::vector<uint8_t>> staging;   // [layer] kExperts slots of kLargest bytes
    int reads = 0, waits = 0, queued = 0;        // banks given to a read, waited for, and copied from
    bool refuse = false;

    explicit Card(Lag l) : lag(l) {}

    void begin(const Plan& p) {
        plan = &p;
        staging.assign(p.size(), std::vector<uint8_t>((size_t) kExperts * kLargest, kUntouched));
        reads = waits = queued = 0;
    }
    bool is_out(int bank) const {
        return std::any_of(out.begin(), out.end(), [&](const Job& j) { return j.bank == bank; });
    }
    void run_one() {
        for (const Copy& c : out.front().copies) {
            CHECK(std::memcmp(c.from, c.want, c.bytes) == 0);   // the bank still holds what landed in it
            std::memcpy(c.to, c.from, c.bytes);
        }
        out.pop_front();
    }
    void run_through(int bank) {
        while (is_out(bank)) run_one();
    }
    void finish() {
        while (!out.empty()) run_one();
    }

    bool over(int bank) override {
        if (lag == Lag::Random && rng() % 2) run_through(bank);
        if (is_out(bank)) return false;
        ++reads;
        return true;
    }
    bool wait(int bank, std::string&) override {
        run_through(bank);
        ++waits, ++reads;
        return true;
    }
    bool queue(int bank, const std::vector<PromptFileRing::Landed>& experts, std::string& err) override {
        if (refuse) {
            err = "refused";
            return false;
        }
        CHECK(!is_out(bank));
        CHECK(!experts.empty() && experts.size() <= (size_t) PromptFileRing::kBatch);
        Job job{bank, {}};
        const auto& mine = (*plan)[(size_t) layer];
        for (const PromptFileRing::Landed& x : experts) {
            const auto it = std::find_if(mine.begin(), mine.end(), [&](const PromptFileRing::Expert& e) { return e.k == x.k; });
            CHECK(it != mine.end() && it->bytes == x.bytes);
            if (it == mine.end()) continue;
            const uint8_t* want = g_file.data() + it->at;
            CHECK(std::memcmp(x.from, want, x.bytes) == 0);   // landed before its copy is queued
            job.copies.push_back({x.from, want, staging[(size_t) layer].data() + (size_t) x.k * kLargest, x.bytes});
        }
        out.push_back(std::move(job));
        ++queued;
        if (lag == Lag::None) finish();
        return true;
    }

    // Every planned slot holds its expert and nothing past it, every other slot nothing.
    void check() const {
        for (size_t l = 0; l < plan->size(); ++l) {
            std::vector<uint8_t> want(staging[l].size(), kUntouched);
            for (const PromptFileRing::Expert& x : (*plan)[l])
                std::memcpy(want.data() + (size_t) x.k * kLargest, g_file.data() + x.at, x.bytes);
            CHECK(staging[l] == want);
        }
    }
};

struct Banks {
    explicit Banks(int n) : bytes(PromptFileRing::bytes(kLargest, n)) {
        host = (uint8_t*) basalt::platform::alloc_aligned(bytes + PromptFileRing::kAlign, PromptFileRing::kAlign);
        if (host) std::memset(host, 0, bytes), std::memset(host + bytes, kUntouched, PromptFileRing::kAlign);
    }
    ~Banks() {
        CHECK(host && std::all_of(host + bytes, host + bytes + PromptFileRing::kAlign, [](uint8_t b) { return b == kUntouched; }));
        basalt::platform::free_aligned(host);
    }
    Banks(const Banks&) = delete;
    Banks& operator=(const Banks&) = delete;
    uint64_t bytes;
    uint8_t* host;
};

void fill_pass(PromptFileRing& ring, const Plan& plan) {
    ring.begin_pass();
    for (size_t l = 0; l < plan.size(); ++l)
        for (const PromptFileRing::Expert& x : plan[l]) ring.add((int) l, x);
}

bool take(PromptFileRing& ring, Card& card, int layer, std::string& err) {
    card.layer = layer;
    ring.read_ahead(card);
    return ring.take(layer, card, err);
}

void whole_pass(PromptFileRing& ring, Card& card, const Plan& plan) {
    card.begin(plan);
    fill_pass(ring, plan);
    std::string err;
    int batches = 0;
    for (size_t l = 0; l < plan.size(); ++l) {
        CHECK(take(ring, card, (int) l, err));
        batches += ((int) plan[l].size() + PromptFileRing::kBatch - 1) / PromptFileRing::kBatch;
        CHECK(card.queued == batches);   // all of the layer's, none of a later one's
    }
    CHECK(card.reads == batches);
    card.finish();
    card.check();
}

void test_sizes() {
    const uint64_t four = PromptFileRing::bytes(kLargest, 4);
    CHECK(PromptFileRing::banks_in(four, kLargest) == 4);
    CHECK(PromptFileRing::banks_in(four - 1, kLargest) == 3);
    CHECK(PromptFileRing::banks_in(four / 4 - 1, kLargest) == 0);
    CHECK(PromptFileRing::banks_in(0, kLargest) == 0);
    CHECK(PromptFileRing::banks_in(UINT64_MAX, kLargest) == PromptFileRing::kBanks);
}

// Several passes over one ring, each with other experts, for every number of banks and every pace of the card.
void test_passes(const std::string& path, int fd) {
    std::mt19937 rng(7);
    for (int banks = 1; banks <= PromptFileRing::kBanks; ++banks)
        for (const Lag lag : {Lag::None, Lag::Waited, Lag::Random}) {
            const Banks host(banks);
            PromptFileRing ring;
            std::string err;
            CHECK(ring.open(path, fd, g_file.size(), host.host, banks, kLargest, err));
            if (!ring.is_open()) return;
            Card card(lag);
            whole_pass(ring, card, make_plan(rng, {20, 8, 0, 9, 24, 1}));
            whole_pass(ring, card, make_plan(rng, {0, 3, 24, 24, 0, 0}));   // the first and last layers have none
            whole_pass(ring, card, make_plan(rng, {24, 24, 24, 24, 24, 24}));
            whole_pass(ring, card, make_plan(rng, {1, 1, 1, 1, 1, 1}));
        }
}

// The banks fill with the next layers' experts before those are asked for, and wrap only behind the copies.
void test_read_ahead(const std::string& path, int fd) {
    std::mt19937 rng(8);
    const Banks host(PromptFileRing::kBanks);
    PromptFileRing ring;
    std::string err;
    CHECK(ring.open(path, fd, g_file.size(), host.host, PromptFileRing::kBanks, kLargest, err));
    if (!ring.is_open()) return;
    const Plan plan = make_plan(rng, {8, 8, 8, 8, 8, 8});
    Card card(Lag::Waited);
    card.begin(plan);
    fill_pass(ring, plan);
    ring.read_ahead(card);
    CHECK(card.reads == PromptFileRing::kBanks);
    for (int l = 0; l < PromptFileRing::kBanks; ++l) CHECK(take(ring, card, l, err));
    CHECK(card.reads == PromptFileRing::kBanks && card.waits == 0);   // each bank's copy is still out
    CHECK(take(ring, card, 4, err));
    CHECK(card.reads == 5 && card.waits == 1);
    CHECK(take(ring, card, 5, err));
    CHECK(card.reads == 6 && card.waits == 2);   // nothing is read past the last layer
    card.finish();
    card.check();
}

// A pass left in the middle: its reads end, its copies keep their bytes and the next pass takes none of what it had read ahead.
void test_left_pass(const std::string& path, int fd) {
    std::mt19937 rng(9);
    for (int stop = 0; stop < 3; ++stop) {
        const Banks host(PromptFileRing::kBanks);
        PromptFileRing ring;
        std::string err;
        CHECK(ring.open(path, fd, g_file.size(), host.host, PromptFileRing::kBanks, kLargest, err));
        if (!ring.is_open()) return;
        const Plan left = make_plan(rng, {8, 16, 24, 8, 24, 8});
        Card card(Lag::Waited);
        card.begin(left);
        fill_pass(ring, left);
        ring.read_ahead(card);
        for (int l = 0; l < stop; ++l) CHECK(take(ring, card, l, err));
        const Plan next = make_plan(rng, {24, 8, 8, 24, 8, 24});
        fill_pass(ring, next);
        ring.read_ahead(card);
        card.finish();   // the first pass's copies, which its staging still belongs to
        whole_pass(ring, card, next);
        fill_pass(ring, left);
        ring.read_ahead(card);
        ring.close();    // with reads out: they land before the banks may go
        CHECK(!ring.is_open());
        ring.close();
        ring.begin_pass();
    }
}

void test_failures(const std::string& path, int fd) {
    std::mt19937 rng(10);
    const Banks host(PromptFileRing::kBanks);
    PromptFileRing ring;
    std::string err;
    CHECK(!ring.open(path, fd, g_file.size(), nullptr, PromptFileRing::kBanks, kLargest, err) && !err.empty());
    CHECK(!ring.open(path, fd, g_file.size(), host.host + 1, PromptFileRing::kBanks, kLargest, err));
    CHECK(!ring.open(path, fd, g_file.size(), host.host, 0, kLargest, err));
    CHECK(!ring.is_open());
    CHECK(ring.open(path, fd, g_file.size(), host.host, PromptFileRing::kBanks, kLargest, err));
    if (!ring.is_open()) return;
    Card card(Lag::Random);

    // no expert in the file: no read, no bank, no copy
    const Plan none(kBlob.size());
    whole_pass(ring, card, none);
    CHECK(card.reads == 0 && card.waits == 0 && card.queued == 0);

    // an expert that cannot be read fails its own layer, not those read with it
    const Plan good = make_plan(rng, {8, 8, 8, 8, 8, 8});
    Plan bad = good;
    bad[2][3].at = g_file.size() - 10;
    card.begin(bad);
    fill_pass(ring, bad);
    err.clear();
    CHECK(take(ring, card, 0, err));
    CHECK(take(ring, card, 1, err));
    CHECK(!take(ring, card, 2, err));
    CHECK(err.find("layer 2") != std::string::npos);
    card.finish();
    whole_pass(ring, card, good);

    // copies the card refuses
    card.begin(good);
    fill_pass(ring, good);
    card.refuse = true;
    CHECK(!take(ring, card, 0, err));
    CHECK(err == "refused");
    card.refuse = false;
    whole_pass(ring, card, good);

    // a layer passed over would leave its staging as it was
    card.begin(good);
    fill_pass(ring, good);
    CHECK(!take(ring, card, 1, err));
    whole_pass(ring, card, good);
}

// File-backed MXFP4 W_down blocks permuted in PromptFileRing match RAM-tier init_sparse_down bit-for-bit,
// and produce identical ExpertPool outputs to row-major W_down.
void test_sparse_down_permutation() {
    namespace cpu = basalt::kernels::cpu;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/mistral5_prompt_file_ring_sparse_down.bin";
    constexpr int kNEmbd = 128;
    const int n_ffs[2] = {256, 128};   // main layer and smaller MTP-shaped layer
    const int counts[2] = {11, 5};     // > kBatch so reads span multiple banks
    cpu::NativeFmt fmts[2]{};
    std::string err;
    for (int l = 0; l < 2; ++l) {
        CHECK(cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kNEmbd, n_ffs[l], fmts[l], err));
        cpu::native_fmt_gateless(fmts[l], 20.0f);
        CHECK(cpu::mxfp4_sparse_down_fits((int) fmts[l].n_embd, (int) fmts[l].n_ff));
    }
    constexpr uint64_t kStart = 513;   // unaligned start inside a page
    const uint64_t l0_bytes = (uint64_t) counts[0] * fmts[0].bytes;
    const uint64_t total_bytes = kStart + l0_bytes + (uint64_t) counts[1] * fmts[1].bytes;
    std::vector<uint8_t> raw((size_t) total_bytes, 0x3c);
    std::mt19937 rng(42);
    auto fill_mxfp4 = [&](uint8_t* p, size_t bytes) {
        for (size_t i = 0; i < bytes; i += 17) {
            p[i] = (uint8_t) (120 + (rng() % 10));
            for (size_t j = 1; j < 17 && i + j < bytes; ++j) p[i + j] = (uint8_t) rng();
        }
    };
    std::vector<std::vector<uint8_t>> ram_ref[2];
    for (int l = 0; l < 2; ++l) {
        ram_ref[l].resize((size_t) counts[l]);
        const uint64_t base = kStart + (l == 0 ? 0 : l0_bytes);
        for (int e = 0; e < counts[l]; ++e) {
            uint8_t* src = raw.data() + base + (uint64_t) e * fmts[l].bytes;
            fill_mxfp4(src, fmts[l].bytes);
            ram_ref[l][(size_t) e].assign(src, src + fmts[l].bytes);
            cpu::mxfp4_permute_down_colmajor_stream(ram_ref[l][(size_t) e].data() + fmts[l].down_off,
                                                    (int) fmts[l].n_embd, (int) fmts[l].n_ff);
        }
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const bool written = f && std::fwrite(raw.data(), 1, raw.size(), f) == raw.size();
    if (f) std::fclose(f);
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(written && fd >= 0);
    if (written && fd >= 0) {
        const uint64_t largest = std::max<uint64_t>(fmts[0].bytes, fmts[1].bytes);
        const uint64_t bank_bytes = PromptFileRing::bytes(largest, 2);
        uint8_t* host = (uint8_t*) basalt::platform::alloc_aligned(bank_bytes, PromptFileRing::kAlign);
        CHECK(host != nullptr);
        for (const auto cache : {basalt::platform::FileCache::BypassOnLinux, basalt::platform::FileCache::Use}) {
            PromptFileRing ring;
            CHECK(ring.open(path, fd, raw.size(), host, 2, largest, err, cache));
            struct StagedCopies final : PromptFileRing::Copies {
                std::vector<std::vector<uint8_t>> slots[2];
                int cur_layer = 0;
                bool over(int) override { return true; }
                bool wait(int, std::string&) override { return true; }
                bool queue(int, const std::vector<PromptFileRing::Landed>& experts, std::string&) override {
                    for (const auto& x : experts)
                        slots[cur_layer][(size_t) x.k].assign(x.from, x.from + x.bytes);
                    return true;
                }
            } copies;
            copies.slots[0].resize((size_t) counts[0]);
            copies.slots[1].resize((size_t) counts[1]);
            ring.begin_pass();
            for (int l = 0; l < 2; ++l) {
                const uint64_t base = kStart + (l == 0 ? 0 : l0_bytes);
                for (int e = 0; e < counts[l]; ++e) {
                    const uint64_t at = base + (uint64_t) e * fmts[l].bytes;
                    ring.add(l, {at, fmts[l].bytes, counts[l] - 1 - e, fmts[l].down_off, (int) fmts[l].n_embd,
                                 (int) fmts[l].n_ff});
                }
            }
            ring.read_ahead(copies);
            for (int l = 0; l < 2; ++l) {
                copies.cur_layer = l;
                CHECK(ring.take(l, copies, err));
                for (int e = 0; e < counts[l]; ++e) {
                    const auto& landed = copies.slots[l][(size_t) (counts[l] - 1 - e)];
                    CHECK(landed == ram_ref[l][(size_t) e]);
                }
            }
            if (cpu::cpu_avx512_novbmi_ok() || cpu::cpu_avx2_ok()) {
                cpu::ExpertPool pool(2);
                std::normal_distribution<float> nd(0.0f, 0.5f);
                std::vector<float> x(2 * kNEmbd);
                for (float& v : x) v = nd(rng);
                for (int l = 0; l < 2; ++l) {
                    cpu::NativeFmt f_row = fmts[l], f_col = fmts[l];
                    f_col.sparse_down = true;
                    std::vector<uint8_t> act(2 * f_row.act_bytes);
                    cpu::native_quant_act(f_row, x.data(), act.data());
                    cpu::native_quant_act(f_row, x.data() + kNEmbd, act.data() + f_row.act_bytes);
                    const uint64_t base = kStart + (l == 0 ? 0 : l0_bytes);
                    for (int e = 0; e < counts[l]; ++e) {
                        std::vector<float> out_ram(2 * kNEmbd, 0.0f), out_file(2 * kNEmbd, 0.0f),
                            out_row(2 * kNEmbd, 0.0f), out_raw_bad(2 * kNEmbd, 0.0f);
                        cpu::ExpertJobMulti jram{}, jf{}, jrow{}, jbad{};
                        jram.blob = ram_ref[l][(size_t) e].data();
                        jf.blob = copies.slots[l][(size_t) (counts[l] - 1 - e)].data();
                        jrow.blob = raw.data() + base + (uint64_t) e * fmts[l].bytes;
                        jbad.blob = jrow.blob;   // unpermuted raw file bytes fed to sparse_down
                        jram.nt = jf.nt = jrow.nt = jbad.nt = 2;
                        for (int t = 0; t < 2; ++t) {
                            jram.nact[t] = jf.nact[t] = jrow.nact[t] = jbad.nact[t] = act.data() + (size_t) t * f_row.act_bytes;
                            jram.out[t] = out_ram.data() + (size_t) t * kNEmbd;
                            jf.out[t] = out_file.data() + (size_t) t * kNEmbd;
                            jrow.out[t] = out_row.data() + (size_t) t * kNEmbd;
                            jbad.out[t] = out_raw_bad.data() + (size_t) t * kNEmbd;
                        }
                        pool.run_split_multi_native(f_col, &jram, 1);
                        pool.run_split_multi_native(f_col, &jf, 1);
                        pool.run_split_multi_native(f_row, &jrow, 1);
                        pool.run_split_multi_native(f_col, &jbad, 1);
                        CHECK(out_file == out_ram);   // bitwise identical to RAM init_sparse_down
                        double err_good = 0.0, err_bad = 0.0, norm = 0.0;
                        for (size_t i = 0; i < out_row.size(); ++i) {
                            const double d_good = (double) out_file[i] - (double) out_row[i];
                            const double d_bad = (double) out_raw_bad[i] - (double) out_row[i];
                            err_good += d_good * d_good;
                            err_bad += d_bad * d_bad;
                            norm += (double) out_row[i] * (double) out_row[i];
                        }
                        CHECK(norm > 0.0 && err_good <= 1e-3 * norm && err_bad > 0.1 * norm);
                    }
                }
            }
        }
        basalt::platform::free_aligned(host);
    }
    if (fd >= 0) basalt::platform::close_fd(fd);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/mistral5_prompt_file_ring_test.bin";
    g_file.resize((size_t) (expert_at((int) kBlob.size() - 1, kExperts - 1) + kBlob.back()));
    std::mt19937 rng(6);
    for (uint8_t& b : g_file) b = (uint8_t) rng();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const bool written = f && std::fwrite(g_file.data(), 1, g_file.size(), f) == g_file.size();
    if (f) std::fclose(f);
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(written && fd >= 0);
    if (written && fd >= 0) {
        test_sizes();
        test_passes(path, fd);
        test_read_ahead(path, fd);
        test_left_pass(path, fd);
        test_failures(path, fd);
        test_sparse_down_permutation();
    }
    if (fd >= 0) basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("mistral5_prompt_file_ring_test: ok\n");
    return 0;
}
