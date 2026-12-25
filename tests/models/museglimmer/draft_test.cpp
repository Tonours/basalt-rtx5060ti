// tests/models/museglimmer/draft_test.cpp - the DFlash 2 drafter on a pack against a float32 reference of the same
// weights, after "The capital of France is" and its pick (Paris). A block drafted in a shared pass (draft_batch, two
// sessions on the same prompt) offers the path through its candidates: the reference's 15 draft ids exactly, their
// confidences within 0.018, and the same block for both sessions bit for bit. A block drafted alone (draft_begin) offers
// the candidates' best-first tree for a solo window instead: 15 nodes marked by the chance 2, the first the path's first
// draft, and the same tree when drafted again. Conversations decoded over such trees, two sessions taking turns, give the
// tokens, logits and log probabilities of windows of one row. A prompt's tail read whole by one window gives the bits of
// its rows a window each, in the caches, the drafter's context and the last row's draw. Needs a Muse Glimmer pack with its drafter (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The oracle follows PierpaoloPernici's community port (its
// reference's first draft after this anchor).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

// With the same causal prefix each row must have exactly the same logits in either width, across the attention groups.
void check_lookup(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.sessions = 1;
    req.kv = "int8";
    model::Started solo;
    need(adapter.start(req, solo), "start solo");
    model::ModelSession& s = *solo.sessions.front();
    need(s.prepare(), "prepare solo");
    for (int pos = 0; pos < 256; pos += 16) {
        const int limit = s.window_limit(pos);
        need(s.kv_back(pos + 16), "back one neural block");
        check(s.window_limit(pos) == limit, "backing a neural block leaves the lookup decision unchanged");
    }
    check(s.draft_on_admission(), "the solo session can seed its first slot window");
    check(s.max_lookup_window() == 64 && s.max_window() == 16, "solo lookup leaves the neural block unchanged");
    check(!s.skip_draft_for_series(16) && !s.skip_draft_for_series(31) && s.skip_draft_for_series(32) &&
          !s.skip_draft_for_series(63) && s.skip_draft_for_series(64),
          "only a full wide series can replace a draft pass");
    const int vocab = solo.model->desc().n_vocab;
    std::vector<float> ref((size_t) vocab * 64), row(vocab);
    int32_t tokens[64], picks[64];
    for (int i = 0; i < 64; ++i) tokens[i] = 1 + (i * 3967) % vocab;
    const auto read = [&](int pos, int n) {
        model::DecodeRequest r;
        r.tokens = tokens + pos, r.n_tokens = n, r.pos = pos, r.row_tokens = picks + pos;
        need(s.decode_window(r), "verify lookup");
    };
    for (int pos = 0; pos < 64; pos += 16) {
        read(pos, 16);
        for (int i = 0; i < 16; ++i) need(s.copy_logits(i, ref.data() + (size_t) (pos + i) * vocab), "copy block logits");
    }
    for (int n : {17, 31, 32, 33, 48, 63, 64, 64}) {
        read(0, n);
        bool exact = true;
        for (int i = 0; i < n; ++i) {
            need(s.copy_logits(i, row.data()), "copy lookup logits");
            exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
        }
        check(exact, "every logit matches the regular blocks at lookup width " + std::to_string(n));
    }
}

// A conversation decoded by windows of one row, or of the drafter's block.
struct Talk {
    model::ModelSession& s;
    int vocab;
    kernels::SamplerParams sp;
    std::vector<int32_t> ids{};       // the prompt, then the reply
    size_t prompt = 0;
    int trees = 0, branched = 0;      // windows verified as trees; those whose kept path leaves out a row before its end
    bool redrawn = true;              // a row drawn again gives its pick
    std::vector<std::vector<float>> logits{}, lps{};   // a reply token's row, when asked for
    static constexpr int kTop = 4;    // the likeliest tokens a log probability row lists

    void read(const std::vector<int32_t>& text) {   // the last token is the first window's
        ids = text, prompt = text.size();
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = ids.data(), r.n_tokens = (int) prompt - 1, r.pos = 0, r.next_token = &next;
        need(s.kv_back(512), "kv_back");
        need(s.decode_window(r), "read the prompt");
    }
    int made() const { return (int) (ids.size() - prompt); }
    model::DecodeRequest request(const int32_t* rows, int n, int32_t* picks) {
        sp.counter = (uint64_t) made();
        model::DecodeRequest r;
        r.tokens = rows, r.n_tokens = n, r.pos = (int64_t) ids.size() - 1, r.row_tokens = picks, r.sampling = &sp;
        return r;
    }
    void window(bool drafts, bool ask) {
        int32_t rows[16] = {ids.back()}, picks[16] = {};
        float conf[16];
        int n = 0, kept = -1;
        if (drafts) {
            need(s.draft_begin(rows[0], (int64_t) ids.size() - 1, 15), "draft_begin");
            need(s.draft_end(rows + 1, conf, 15, n, {}), "draft_end");
        }
        model::DecodeRequest r = request(rows, n + 1, picks);
        r.tree_accepted = &kept;
        need(s.decode_window(r), "decode");
        if (kept >= 0) ++trees;
        else
            for (kept = 0; kept < n && rows[kept + 1] == picks[kept]; ++kept) {}
        for (int k = 1; k <= kept; ++k)
            if (rows[k] != picks[k - 1]) {
                ++branched;
                break;
            }
        const size_t at = (size_t) made();
        ids.insert(ids.end(), picks, picks + kept + 1);
        logits.resize((size_t) made());
        lps.resize((size_t) made());
        if (!ask) return;
        std::vector<float> lp((size_t) (kept + 1) * kernels::kLogprobStride);
        need(s.row_logprobs(0, kept + 1, picks, kTop, lp.data()), "row_logprobs");
        for (int k = 0; k <= kept; ++k) {
            logits[at + (size_t) k].resize((size_t) vocab);
            need(s.copy_logits(k, logits[at + (size_t) k].data()), "copy_logits");
            lps[at + (size_t) k].assign(lp.begin() + k * kernels::kLogprobStride, lp.begin() + k * kernels::kLogprobStride + 2 + 2 * kTop);
            int32_t again = -1;
            need(s.resample_row(k, nullptr, nullptr, again), "resample_row");
            redrawn = redrawn && again == picks[k];
        }
    }
};

// Two conversations over the drafter's trees, their sessions taking turns on the shared scratch with a batch window now
// and then, against each decoded alone by windows of one row.
void check_trees(model::ModelSession* const* ss, int vocab, const std::string& name, const kernels::SamplerParams& sp) {
    const std::vector<int32_t> text[2] = {{954, 7963, 323, 11698, 373}, {954, 6996, 323, 290, 6996, 373, 310, 290, 3721, 26, 589}};
    constexpr int kReply = 48;
    std::vector<Talk> one, tree;
    for (int k = 0; k < 2; ++k) {
        one.push_back({*ss[k], vocab, sp});
        one[(size_t) k].read(text[k]);
        while (one[(size_t) k].made() < kReply) one[(size_t) k].window(false, true);
    }
    for (int k = 0; k < 2; ++k) {
        tree.push_back({*ss[k], vocab, sp});
        tree[(size_t) k].read(text[k]);
    }
    constexpr int kTurns[] = {0, 0, 1, 0, 1, 1, 2};   // 2: both in one window
    for (int i = 0; tree[0].made() < kReply || tree[1].made() < kReply; ++i) {
        if (const int turn = kTurns[i % 7]; turn < 2) {
            tree[(size_t) turn].window(true, i % 3 == 2);
            continue;
        }
        int32_t picks[2] = {-1, -1};
        const model::DecodeRequest both[2] = {tree[0].request(&tree[0].ids.back(), 1, &picks[0]),
                                              tree[1].request(&tree[1].ids.back(), 1, &picks[1])};
        need(ss[0]->decode_batch(ss, both, 2), "decode_batch");
        for (int k = 0; k < 2; ++k) tree[(size_t) k].ids.push_back(picks[k]);
    }
    for (int k = 0; k < 2; ++k) {
        const Talk &a = one[(size_t) k], &b = tree[(size_t) k];
        const std::string who = name + ", conversation " + std::to_string(k);
        check(std::equal(a.ids.begin(), a.ids.begin() + (int) a.prompt + kReply, b.ids.begin()), who + ": the plain windows' tokens");
        int asked = 0;
        bool same = true;
        for (size_t i = 0; i < std::min(a.logits.size(), b.logits.size()); ++i) {
            if (b.logits[i].empty()) continue;
            ++asked;
            same = same && std::memcmp(a.logits[i].data(), b.logits[i].data(), (size_t) vocab * sizeof(float)) == 0 &&
                   std::memcmp(a.lps[i].data(), b.lps[i].data(), a.lps[i].size() * sizeof(float)) == 0;
        }
        check(asked > 0 && same, who + ": the plain windows' logits and log probabilities on the kept rows");
        check(a.redrawn && b.redrawn, who + ": a row drawn again gives its pick");
        std::printf("  %s: %d tree windows, %d kept a branch, %d rows asked\n", who.c_str(), b.trees, b.branched, asked);
    }
    check(tree[0].trees > 0 && tree[1].trees > 0 && tree[0].branched + tree[1].branched > 0, name + ": trees and branches were verified");
    for (Talk& t : tree) {   // a read without a head after a window whose kept rows are not its first ones
        for (int n = t.branched, i = 0; i < 16 && t.branched == n; ++i) t.window(true, false);
        std::vector<float> row((size_t) vocab), lp(kernels::kLogprobStride);
        const bool held = t.s.copy_logits(1, row.data()).ok();
        model::PrefillRequest r;
        r.tokens = t.ids.data(), r.n_tokens = 4, r.pos = 0;
        need(t.s.prefill_chunk(r), "read a short prompt");
        int32_t token = 0;
        check(held && !t.s.copy_logits(1, row.data()).ok() && !t.s.row_logprobs(1, 1, &token, 1, lp.data()).ok() &&
                  !t.s.resample_row(1, nullptr, nullptr, token).ok(),
              name + ": a short prompt leaves no row of the last tree to ask for");
    }
}

// The last `rows` rows of a prompt as a request's first window reads them (only the last one draws, by its number in the
// window), against the same rows a window each: the draw, its logits, the state at a checkpoint among them, which is saved
// behind the last row, and the block drafted from there. The same with the reply's first two tokens and two wrong ones as
// drafts behind the prompt's rows.
void check_tail(model::ModelSession& s, int vocab, const kernels::SamplerParams& sp0) {
    constexpr int kBefore = 7;
    struct End {
        int32_t pick = -1, again = -1, drafts[16] = {};
        bool drawn = true;   // the drafts taken were the draws ahead of them
        int n = 0;
        std::vector<float> logits, lps;
        std::vector<uint8_t> state;
    };
    std::vector<int32_t> text((size_t) (kBefore + s.first_window_rows() + 2));
    for (size_t i = 0; i < text.size(); ++i) text[i] = (int32_t) (1 + (i * 3967) % (size_t) vocab);
    const auto run = [&](int rows, int width, bool every_pick, int drafts = 0) {
        End e;
        kernels::SamplerParams sp = sp0;
        std::vector<int32_t> picks((size_t) width + 2), drafted((size_t) width + 2, 1);
        model::DecodeRequest r;
        r.sampling = &sp;
        r.next_token = &e.pick;
        r.tokens = text.data(), r.n_tokens = kBefore, r.pos = 0;
        need(s.decode_window(r), "read before the tail");
        for (int t = 0; t < rows; t += width) {
            r.tokens = text.data() + kBefore + t, r.n_tokens = width, r.pos = kBefore + t;
            r.forced = width - 1 - drafts, sp.counter = (uint64_t) t;
            if (every_pick) r.row_tokens = picks.data(), r.next_token = nullptr;
            if (drafts > 0) {
                std::copy_n(r.tokens, width, drafted.begin());
                r.tokens = drafted.data(), r.n_tokens = width + 2;
            }
            need(s.decode_window(r), "read the tail");
            if (every_pick) e.pick = picks[(size_t) width - 1];
            for (int i = width - 1 - drafts; i < width - 1; ++i) e.drawn &= picks[(size_t) i] == drafted[(size_t) i + 1];
            if (model::ModelSession* one = &s; drafts > 0) need(s.decode_kept(&one, &width, 1), "decode_kept");
        }
        e.lps.resize((size_t) kernels::kLogprobStride);
        need(s.row_logprobs(width - 1, 1, &e.pick, Talk::kTop, e.lps.data()), "row_logprobs");
        e.lps.resize(2 + 2 * Talk::kTop);
        need(s.resample_row(width - 1, nullptr, nullptr, e.again), "resample_row");
        e.logits.resize((size_t) vocab);
        need(s.copy_logits(width - 1, e.logits.data()), "copy_logits");
        core::RunningState rs;
        std::string err;
        need(s.running_state(kBefore + rows / 2, true, rs), "running_state");
        e.state.resize(rs.bytes());
        std::memcpy(e.state.data(), rs.head.data(), rs.head.size());
        if (!core::running_copy_out(rs, e.state.data(), err)) need({model::Status::Error, err}, "running_copy_out");
        float conf[16];
        need(s.draft_begin(e.pick, kBefore + rows, 15), "draft_begin");
        need(s.draft_end(e.drafts, conf, 15, e.n, {}), "draft_end");
        return e;
    };
    for (const int rows : {2, 16, 17, 40, s.first_window_rows()}) {
        const End one = run(rows, 1, false);
        for (const bool every_pick : {false, true}) {
            const End tail = run(rows, rows, every_pick);
            const std::string who = "a tail of " + std::to_string(rows) + (every_pick ? " rows, its last one's pick by row" : " rows");
            check(tail.pick == one.pick && tail.again == one.again, who + ": the draw, and the row drawn again");
            check(tail.logits == one.logits && tail.lps == one.lps, who + ": the logits and log probabilities");
            check(tail.state == one.state, who + ": the checkpoint inside it");
            check(tail.n == one.n && std::equal(tail.drafts, tail.drafts + tail.n, one.drafts), who + ": the drafts after it");
        }
        text[(size_t) (kBefore + rows)] = one.pick;
        text[(size_t) (kBefore + rows) + 1] = run(rows + 1, 1, false).pick;
        const End plain = run(rows + 2, 1, false), opened = run(rows + 2, rows + 2, true, 2);
        const std::string who = "a tail of " + std::to_string(rows) + " rows with drafts behind it";
        check(opened.drawn && opened.pick == plain.pick && opened.again == plain.again, who + ": the draws, and the last one again");
        check(opened.logits == plain.logits && opened.lps == plain.lps, who + ": the last one's logits and log probabilities");
        check(opened.state == plain.state, who + ": the checkpoint inside it");
        check(opened.n == plain.n && std::equal(opened.drafts, opened.drafts + opened.n, plain.drafts), who + ": the drafts after it");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    bool own_rounding = false;   // an STQ or 8-bit pack: its own rounding, not the reference drafts' NVFP4
    {
        models::museglimmer::Pack pk;
        std::string perr;
        if (models::museglimmer::open_pack(pack, pk, perr)) own_rounding = pk.has_stq || pk.mx8;
    }
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2;
    req.draft = true;
    req.spec = 16;
    if (!own_rounding) check_lookup(*a, req);
    model::Started started;
    need(a->start(req, started), "start");
    check(started.sessions.size() == 2, "two sessions start");
    model::ModelSession* ss[2] = {started.sessions[0].get(), started.sessions[1].get()};
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    int32_t next[2] = {-1, -1};
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare");
        need(ss[k]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = prompt, r.n_tokens = 5, r.pos = 0, r.next_token = &next[k];
        need(ss[k]->decode_window(r), "decode");
    }
    check(next[0] == 13796 && next[1] == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want_ids[15] = {26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721};
    const float want_conf[15] = {0.359553f, 0.236964f, 0.736939f, 0.376204f, 0.388987f, 0.524322f, 0.934370f, 0.925524f,
                                 0.533260f, 0.912279f, 0.541244f, 0.341303f, 0.300127f, 0.447202f, 0.380739f};
    // the path: both sessions' blocks in one shared pass
    int32_t ids[2][16] = {};
    float conf[2][16] = {};
    int n[2] = {};
    const int64_t pos[2] = {5, 5};
    const int want_n[2] = {15, 15};
    need(ss[0]->draft_batch(ss, next, pos, want_n, 2), "draft_batch");
    for (int k = 0; k < 2; ++k) need(ss[k]->draft_end(ids[k], conf[k], 15, n[k], {}), "draft_end");
    check(n[0] == 15, "the shared pass offers 15 drafts");
    if (!own_rounding) {
        bool ids_ok = n[0] == 15;
        double max_d = 0;
        for (int i = 0; i < n[0]; ++i) {
            ids_ok = ids_ok && ids[0][i] == want_ids[i];
            max_d = std::max(max_d, (double) std::fabs(conf[0][i] - want_conf[i]));
            std::printf("  %2d: %6d %.4f  (reference %6d %.4f)\n", i, ids[0][i], conf[0][i], want_ids[i], want_conf[i]);
        }
        check(ids_ok, "the path's draft ids are the reference's");
        std::printf("confidences: max abs difference %.4g\n", max_d);
        check(max_d < 0.018, "the path's confidences are within 0.018 of the reference's");
    } else {
        bool valid_stq = n[0] == 15;
        for (int i = 0; i < n[0]; ++i)
            valid_stq = valid_stq && ids[0][i] >= 0 && std::isfinite(conf[0][i]) && conf[0][i] >= 0.f && conf[0][i] <= 1.f;
        check(valid_stq, "an STQ or 8-bit pack's drafter offers 15 valid draft ids and finite confidences");
    }
    check(n[1] == n[0] && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(conf[0], conf[1], sizeof conf[0]) == 0,
          "both sessions' paths are the same bit for bit");
    // the tree: one session's block alone, twice
    int32_t tids[2][16] = {};
    float tconf[2][16] = {};
    int tn[2] = {};
    for (int k = 0; k < 2; ++k) {
        need(ss[0]->draft_begin(next[0], 5, 15), "draft_begin");
        need(ss[0]->draft_end(tids[k], tconf[k], 15, tn[k], {}), "draft_end");
    }
    bool marked = tn[0] == 15;
    for (int i = 0; i < tn[0]; ++i) marked = marked && tconf[0][i] == 2.0f;
    std::printf("  tree: %d nodes after the root, first %d\n", tn[0], tids[0][0]);
    check(marked, "a lone block offers 15 tree nodes, each marked by the chance 2");
    check(tn[0] > 0 && tids[0][0] == (own_rounding ? ids[0][0] : want_ids[0]), "the tree's first node is the path's first draft");
    check(tn[1] == tn[0] && std::memcmp(tids[0], tids[1], sizeof tids[0]) == 0, "the same anchor drafts the same tree bit for bit");
    kernels::SamplerParams greedy, narrow, wide;
    greedy.greedy = true, greedy.temperature = 0.f;
    narrow.top_k = 64, narrow.seed = 11;
    wide.top_k = 0, wide.seed = 12;
    const int vocab = started.model->desc().n_vocab;
    check_trees(ss, vocab, "greedy", greedy);
    check_trees(ss, vocab, "top 64 drawn", narrow);
    check_trees(ss, vocab, "every token drawn", wide);
    if (ss[0]->first_window_rows() > 1) check_tail(*ss[0], vocab, narrow);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
