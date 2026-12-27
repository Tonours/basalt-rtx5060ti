// src/models/museglimmer/session_decode.cpp - a Muse Glimmer session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/museglimmer/session_internal.hpp"

#include <cstdlib>

namespace basalt::models::museglimmer {

namespace {

bool verify_head_screen_disabled() {
    static const bool off = std::getenv("BASALT_NO_VERIFY_HEAD_SCREEN") != nullptr;
    return off;
}

struct VerifyHeadMode {
    bool screen = false;
    bool greedy = false;
};

VerifyHeadMode verify_head_mode(const model::DecodeRequest& r, bool want, bool want_logits, const float* session_bias) {
    if (!want || want_logits || session_bias != nullptr || verify_head_screen_disabled()) return {};
    const bool no_modifiers =
        r.sampling == nullptr ||
        (r.sampling->logit_bias == nullptr && r.sampling->allow_mask == nullptr && r.sampling->top_ids == nullptr &&
         (r.sampling->penalty_last_n == 0 ||
          (r.sampling->penalty_repeat == 1.0f && r.sampling->penalty_freq == 0.0f &&
           r.sampling->penalty_present == 0.0f)));
    if (!no_modifiers) return {};
    const bool greedy =
        (r.history == nullptr || r.history_len == 0) &&
        (r.sampling == nullptr ||
         ((r.sampling->greedy || r.sampling->temperature <= 0.0f) && r.sampling->think_temperature <= 0.0f));
    if (greedy) return {true, true};
    if (r.sampling != nullptr && r.sampling->top_k > 0 && r.sampling->top_k <= bk::kSamplerNarrowMax)
        return {true, false};
    return {};
}

}  // namespace

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    keep_before(r.pos);
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (model::Result t; tree_window(r, t)) return t;
    std::string err;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    // rows from `head0` on draw, in one call whose logits stay; a prompt's rows ahead go as wide as the scratch holds
    const int head0 = r.row_tokens ? std::clamp(r.forced, 0, r.n_tokens - 1) : r.n_tokens - (r.next_token || r.logits ? 1 : 0);
    const int wide = std::max(m_.verify_rows(), sh_->R), cap = r.n_tokens - head0 > 1 ? m_.verify_rows() : wide;
    for (int t0 = 0, n; t0 < r.n_tokens; t0 += n) {
        n = r.n_tokens - t0;
        if (n > cap) n = t0 < head0 ? std::min(wide, head0 - t0) : cap;
        const bool last = t0 + n == r.n_tokens;
        const int head = std::clamp(t0 + n - head0, 0, n), first = t0 + n - head;
        const bool want = head > 0;
        const VerifyHeadMode vh = verify_head_mode(r, want, last && r.logits != nullptr, draws_.bias());
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err, nullptr, false, vh.screen, vh.greedy))
            return {model::Status::Error, "museglimmer: " + err};
        if (ds_) upload_positions(ds_->cpos_h, x_->draft.cpos, n, r.pos + t0, stream_);
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head, head_first_ = first;
        const int32_t* p = want ? draw(r, first, head, err, stream_, nullptr, !head_exact_ && vh.greedy) : nullptr;
        if (want && (!p || cudaEventRecord(copied_, stream_) != cudaSuccess)) return {model::Status::Error, "museglimmer: the pick failed"};
        if (!commit_behind(n, r.pos + t0, err)) return {model::Status::Error, "museglimmer: " + err};
        if (!want) {   // the next rows' staging waits for these
            if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the window failed"};
            continue;
        }
        if (core::window_sync::host_sync(copied_) != cudaSuccess) return {model::Status::Error, "museglimmer: the pick failed"};
        if (r.row_tokens) std::copy(p, p + head, r.row_tokens + first);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits)
            if (model::Result c = copy_logits(r.n_tokens - 1, r.logits); !c.ok()) return c;
    }
    return {};
}

// The drafter's commit of a solo window's n rows at pos (their positions in the scratch's cpos), behind its picks: the call
// returns while it runs, and the drafter's next block or whatever takes the scratch waits for it on the card.
bool Session::commit_behind(int n, int64_t pos, std::string& err) {
    if (!ds_) return true;
    draft_commit(x_->draft.dacc, n, pos, stream_, true);
    return leave(err);
}

// A solo window over the drafter's tree: the request's drafts are the tree's first nodes (draft_end; best-first, so a
// prefix is a tree), row t node t at position pos + depth(t), its k and v in the cell of pos + t, its keys the cells of its
// ancestors (kernels.hpp's key table), so each row gets the bits of a path window of its own path. Row t draws at its
// depth, as that window's row would; the kept path runs from the root through the nodes whose token is their parent's
// pick. The card walks it behind the draw (tree_compact): its cells and tap sums move to rows 0 .. L - 1, where a path
// window of the kept drafts leaves them, and the output is the plain decode's. The drafter's commit takes every row of the
// window: those past the path lie at positions the next block writes before it attends. The host walks the same path from
// the picks, and later requests find the head's rows through it (kept_). Rows after the tree's (a lookup's tokens the
// engine appended) are left out: the kept path is shorter, never wrong. Without trees() the block drafts a path and the
// window verifies it.
bool Session::tree_window(const model::DecodeRequest& r, model::Result& res) {
    if (!ds_ || !ds_->tree_ready) return false;
    ds_->tree_ready = false;
    const bk::DraftTree& tr = *ds_->tree_h;
    if (view_ || !trees() || !r.tree_accepted || !r.row_tokens || r.history_len > 0 || r.n_tokens < 2 || tr.n_nodes > kTreeNodes ||
        r.tokens[0] != tr.tokens[0])
        return false;
    const int most = std::min({r.n_tokens, tr.n_nodes, ds_->tree_offered + 1});
    int N = 1;
    while (N < most && r.tokens[N] == tr.tokens[N]) ++N;
    bool chain = true;   // a chain of nodes is a plain window (with whatever follows it)
    for (int t = 1; t < N && chain; ++t) chain = tr.parent[t] == t - 1;
    if (N < 2 || chain) return false;
    const int32_t* tok = tr.tokens;
    const int32_t* par = tr.parent;
    const int32_t* dep = tr.depth;
    int32_t pos[kTreeNodes];
    int32_t* tab = tree_h_;
    int32_t* depth = tree_h_ + (size_t) kTreeNodes * kTreeSlots;
    for (int t = 0; t < N; ++t) {
        depth[t] = dep[t];
        pos[t] = (int32_t) (r.pos + dep[t]);
        int32_t* row = tab + (size_t) t * kTreeSlots;
        row[0] = (int32_t) r.pos;
        for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = (int32_t) (r.pos + u);
    }
    std::string err;
    const VerifyHeadMode vh = verify_head_mode(r, true, r.logits != nullptr, draws_.bias());
    if (!forward(tok, N, r.pos, N, err, pos, true, vh.screen, vh.greedy)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    const int32_t* p = draw(r, 0, N, err, stream_, x_->tree + (size_t) kTreeNodes * kTreeSlots, !head_exact_ && vh.greedy);
    if (!p || cudaEventRecord(copied_, stream_) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: the pick failed"};
        return true;
    }
    TreeCompact tc;
    tc.n = g_.n_layers;
    for (int l = 0; l < g_.n_layers; ++l) {
        tc.c[l] = caches_[(size_t) l];
        tc.cell_bytes[l] = (int32_t) kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
    }
    tc.w0 = r.pos, tc.picks = pick_, tc.nodes = N;
    std::copy(tok, tok + N, tc.tokens);
    std::copy(par, par + N, tc.parents);
    tc.rows = x_->draft.dacc, tc.row_bytes = (int64_t) g_.n_embd * 4, tc.pos = x_->draft.cpos;
    tree_compact(tc, stream_);
    if (!commit_behind(N, r.pos, err)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    if (core::window_sync::host_sync(copied_) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: the pick failed"};
        return true;
    }
    const int L = tree_path(p, tok, par, N, kept_);
    tree_head_ = true;
    head_rows_ = L;
    ds_->end = r.pos + L;   // the rows past the path are no context
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int k = 0; k < L; ++k) {
        hist_.push_back(tok[kept_[k]]);
        r.row_tokens[k] = p[kept_[k]];
    }
    *r.tree_accepted = L - 1;
    if (r.next_token) *r.next_token = r.row_tokens[L - 1];
    res = r.logits ? copy_logits(L - 1, r.logits) : model::Result{};
    return true;
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    keep_before(0);
    if (!claim(err)) return false;
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string&) {
    stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data(), &v);
    if (adapted_) key.push_back(1);
    if (m_.kv_host_vmm()) {
        for (int i = 0; i < v.n; ++i) {
            key.push_back((uint64_t) host_dma_prefix(v.reqs[i].pos));
            key.push_back((uint64_t) host_stage_bucket(v.reqs[i].pos + v.reqs[i].n_tokens, m_.context()));
        }
    }
    if (ds_ && !no_context(v)) {   // the drafter context's positions (batch_commit, in the graph)
        int32_t* h = ds_->cpos_h;
        for (int r = 0; r < v.w.rows; ++r) h[r * 3] = h[r * 3 + 1] = h[r * 3 + 2] = v.w.positions[(size_t) r];
        cudaMemcpyAsync(sh_->draft.cpos, h, (size_t) v.w.rows * 3 * 4, cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    view_ = &v;
    bool ok = true;
    if (m_.cut().split()) ok = split_window(v.w.rows, v.w.rows, sh_->blog, 0, err);
    else body(v.w.rows, v.w.rows, sh_->blog);
    if (ok && ds_ && !no_context(v)) batch_commit(v);   // every segment's rows into its session's rings (batch_draft.cpp)
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    if (ds_ && !no_context(v)) note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    head_rows_ = h, head_first_ = 0;
    head_exact_ = true;
    tree_head_ = false;
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// Batched draw for a multi-slot window: all-greedy (one argmax launch) or all-sampled with top_k <= 64
// (one sample_rows_sorted launch over sh_->blog, matching per-slot sample_tokens bit-for-bit).
bool Session::batch_draw_together(const model::BatchView& v) {
    sh_->batch_draw_sampled = false;
    if (v.n < 2 || v.w.rows > kBatchRows) return false;
    bool all_greedy = true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto* sp = r.sampling;
        if (v.head[i] != v.w.segs[(size_t) i].rows || (r.history && r.history_len > 0) ||
            static_cast<Session*>(v.ss[i])->draws_.bias())
            return false;
        if (sp && (!(sp->greedy || sp->temperature <= 0.f) || sp->allow_mask || sp->penalty_last_n > 0))
            all_greedy = false;
    }
    if (all_greedy) return true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto& sg = v.w.segs[(size_t) i];
        const auto* sp = r.sampling;
        if (!sp || !bk::sampler_rows_batchable(*sp)) return false;
        for (int j = 0; j < sg.rows; ++j) {
            bk::SamplerParams rp = *sp;
            rp.counter = sp->counter + (uint64_t) j;
            sh_->batch_row_p[sg.row0 + j] = rp;
        }
    }
    if (!bk::sample_rows_supported(sh_->batch_row_p, v.w.rows, g_.n_vocab, v.stream)) return false;
    sh_->batch_draw_sampled = true;
    return true;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    if (sh_->batch_draw_sampled) {
        bk::sample_rows_sorted(sh_->blog, v.w.rows, g_.n_vocab, nullptr, 0, sh_->batch_row_p, pick_, v.stream);
    } else {
        bk::sample_tokens(sh_->blog, v.w.rows, g_.n_vocab, nullptr, 0, greedy, pick_, v.stream);
    }
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the batch pick failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) {
        auto& slot = *static_cast<Session*>(v.ss[i]);
        slot.history_len_ = 0;
        slot.sampling_ = v.reqs[i].sampling ? *v.reqs[i].sampling : greedy;
        slot.sampling_.logit_bias = nullptr;
        picks[i] = pick_h_ + v.w.segs[(size_t) i].row0;
    }
    return true;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    row -= head_first_;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    if (!ensure_exact_logits(e)) return {model::Status::Error, "museglimmer: " + e};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    row0 -= head_first_;
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "museglimmer: " + e};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

// the KV format and the weights' placement (a community row reads both)
std::string Session::info_words() const {
    return std::string("kv=") + kv_name(m_.kv_type()) + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
           " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.host_embedding_bytes()) + " " +
           program::spill_words({});
}

// The weights as the server's map: each layer's projection bytes, all on the one card.
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver.
model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    row -= head_first_;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "museglimmer: " + e};
    const size_t at = (size_t) (tree_head_ ? kept_[row] : row);
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        core::device_copy(out, logits_ + at * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    keep_before(n);
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::museglimmer
