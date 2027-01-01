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
    cells_valid_ = std::min(cells_valid_, r.pos);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const int cap = m_.verify_rows();
    for (int t0 = 0; t0 < r.n_tokens; t0 += cap) {
        const int n = std::min(cap, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        const int64_t left = std::min<int64_t>(r.output_remaining, m_.context() - r.pos);
        const VerifyHeadMode vh = verify_head_mode(r, want, last && r.logits != nullptr, draws_.bias());
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err, nullptr, false, left > t0 ? left - t0 : 0, vh.screen, vh.greedy))
            return {model::Status::Error, "museglimmer: " + err};
        if (ds_) upload_positions(ds_->cpos_h, x_->draft.cpos, n, r.pos + t0, stream_);
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        err.clear();
        const int32_t* p = want ? draw(r, t0, head, err, stream_, nullptr, !head_exact_ && vh.greedy) : nullptr;
        if (want && !p) return {model::Status::Error, model::pick_failure_message("museglimmer", nullptr, err)};
        if (want && cudaEventRecord(copied_, stream_) != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("museglimmer", "event record", err)};
        if (!commit_behind(n, r.pos + t0, err)) return {model::Status::Error, "museglimmer: " + err};
        cells_valid_ = r.pos + t0 + n;
        if (!want) {
            if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
                return {model::Status::Error, model::pick_failure_message("museglimmer", "host sync", {}, cudaGetErrorString(se))};
            continue;
        }
        if (const cudaError_t se = core::window_sync::host_sync(copied_); se != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("museglimmer", "host sync", {}, cudaGetErrorString(se))};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits)
            if (model::Result c = copy_logits(head - 1, r.logits); !c.ok()) return c;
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
// ancestors (attention.hpp's key table), so each row gets the bits of a path window of its own path. Row t draws at its
// depth, as that window's row would; the kept path runs from the root through the nodes whose token is their parent's
// pick. Its cells, tap sums and logits then move to rows 0 .. L - 1: the session is where a path window of the kept drafts
// leaves it, and the output is the plain decode's. Rows after the tree's (a lookup's tokens the engine appended) are left
// out: the kept path is shorter, never wrong. On a split every card gets the key tables with the window's rows
// (split_window) and runs the same attention over its own layers' cells, so a row's bits are still those of its path's
// window; the kept path's cells then move on each card, on that card's stream. The later cards' taps come back with the
// rows as in any window (split_head_body), so the tap sums, the logits and the draws stay on the main card.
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
    cells_valid_ = std::min(cells_valid_, r.pos);
    const VerifyHeadMode vh = verify_head_mode(r, true, r.logits != nullptr, draws_.bias());
    if (!forward(tok, N, r.pos, N, err, pos, true, 0, vh.screen, vh.greedy)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    err.clear();
    const int32_t* p = draw(r, 0, N, err, stream_, x_->tree + (size_t) kTreeNodes * kTreeSlots, !head_exact_ && vh.greedy);
    if (!p) {
        res = {model::Status::Error, model::pick_failure_message("museglimmer", "tree", err)};
        return true;
    }
    if (const cudaError_t ce = cudaEventRecord(copied_, stream_); ce != cudaSuccess) {
        res = {model::Status::Error, model::pick_failure_message("museglimmer", "tree event record", {}, cudaGetErrorString(ce))};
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
    cells_valid_ = r.pos + L;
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
    if (!claim(err)) return false;
    if (stale_) {
        err = stale().message;
        return false;
    }
    const int head = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
    if (head > m_.verify_rows()) {
        err = "window head rows (" + std::to_string(head) + ") exceed session capacity (" +
              std::to_string(m_.verify_rows()) + ")";
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    keep_before(r.pos);
    cells_valid_ = std::min(cells_valid_, r.pos);
    return true;
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    if (adapter_ >= 0 || adapted_) {
        err = "split pipeline does not support runtime adapters";
        return false;
    }
    const core::OnDevice on0(m_.device_of(0));
    if (!batch_reserve(r, err)) return false;
    if (pipe_ev_ && sh_->split && sh_->split->pipe_on) {
        if (cudaEventRecord(pipe_ev_, stream_) != cudaSuccess ||
            cudaStreamWaitEvent(sh_->split->stage0_stream, pipe_ev_, 0) != cudaSuccess) {
            err = "split stage 0 session wait failed";
            return false;
        }
    }
    return true;
}

bool Session::batch_reserve_stage1(const model::DecodeRequest&, std::string&) {
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    sh_->batch_vhead = false;
    sh_->batch_vhead_greedy = false;
    sh_->batch_draw_together_ok = false;
    if (sh_->split && sh_->split->pipe_on && v.stream == sh_->split->stage0_stream) {
        SplitShared& sp = *sh_->split;
        if (sp.pipe_broken.load(std::memory_order_acquire)) {
            err = "split pipeline disabled after an earlier error";
            return false;
        }
        const core::OnDevice on0(m_.device_of(0));
        const int ch = sp.chain_cursor;
        sp.chain_cursor ^= 1;
        pipe_chain_ = ch;
        SplitShared::PipeChain& pc = sp.pipe[ch];
        if (core::window_sync::host_sync(pc.chain_free) != cudaSuccess) {
            err = "split pipeline chain wait failed";
            return false;
        }
        const int R = x_->R;
        for (int r = 0; r < v.w.rows; ++r) {
            pc.io_h[r] = v.w.tokens[(size_t) r];
            pc.io_h[R + r] = v.w.positions[(size_t) r];
        }
        pc.rows = v.w.rows;
        pc.any_head = std::any_of(v.head, v.head + v.n, [](int h) { return h > 0; });
        pc.head = pc.any_head ? v.w.rows : 0;
        pc.commit = ds_ && !no_context(v);
        if (pc.commit)
            for (int r = 0; r < v.w.rows; ++r)
                pc.cpos_h[r * 3] = pc.cpos_h[r * 3 + 1] = pc.cpos_h[r * 3 + 2] = v.w.positions[(size_t) r];
        if (cudaStreamWaitEvent(sp.stage0_stream, pc.chain_free, 0) != cudaSuccess ||
            cudaMemcpyAsync(pc.io0, pc.io_h, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, sp.stage0_stream) != cudaSuccess) {
            err = "split stage 0 input staging failed";
            return false;
        }
        return true;
    }
    stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data(), &v);
    VerifyHeadMode vh{};
    if (!m_.cut().split() && !m_.pack().mx8 && m_.has_head_screen() && x_->head_scr && sh_->bcand.ids &&
        v.w.rows > 0 && v.w.rows <= sh_->R && !verify_head_screen_disabled()) {
        bool any_head = false, all_ok = true, all_greedy = true;
        for (int i = 0; i < v.n && all_ok; ++i) {
            if (v.head[i] <= 0) continue;
            any_head = true;
            const auto* s = static_cast<const Session*>(v.ss[i]);
            const auto& r = v.reqs[i];
            if (!s->vhead_x_ ||
                (r.sampling && (r.sampling->row_seeds != nullptr || r.sampling->row_counters != nullptr ||
                                r.sampling->n_drawn > 0 || r.sampling->draw_drafts))) {
                all_ok = false;
                break;
            }
            const VerifyHeadMode m = verify_head_mode(r, true, r.logits != nullptr, s->draws_.bias());
            if (!m.screen) all_ok = false;
            else if (!m.greedy) all_greedy = false;
        }
        if (any_head && all_ok) vh = {true, all_greedy};
    }
    sh_->batch_vhead = vh.screen;
    sh_->batch_vhead_greedy = vh.greedy;
    const uint64_t mode = (adapted_ ? 1ull : 0ull) | (vh.screen ? 2ull : 0ull) | (vh.greedy ? 4ull : 0ull);
    if (mode != 0) key.push_back(mode);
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

bool Session::batch_end(std::optional<cudaError_t> synced) {
    bool ok = synced == cudaSuccess;
    if (pipe_active_) {
        pipe_active_ = false;
        active_blog_ = nullptr;
        if (sh_ && sh_->split && sh_->split->pipe_on) {
            SplitShared& sp = *sh_->split;
            SplitShared::PipeChain& pc = sp.pipe[pipe_chain_];
            bool drained = true;
            if (!ok) {
                {
                    const core::OnDevice on0(sp.cards[0].dev);
                    if (pc.stage0_done && cudaEventSynchronize(pc.stage0_done) != cudaSuccess) drained = false;
                }
                if (sp.cards.size() > 1 && sp.cards[1].stream) {
                    const core::OnDevice on1(sp.cards[1].dev);
                    if (cudaStreamSynchronize(sp.cards[1].stream) != cudaSuccess) drained = false;
                }
                {
                    const core::OnDevice on0(sp.cards[0].dev);
                    if (sp.head_stream && cudaStreamSynchronize(sp.head_stream) != cudaSuccess) drained = false;
                }
                (void) cudaGetLastError();
            }
            const core::OnDevice on0(sp.cards[0].dev);
            if (!drained || cudaEventRecord(pc.chain_free, sp.head_stream) != cudaSuccess) {
                sp.pipe_broken.store(true, std::memory_order_release);
                ok = false;
            }
        }
    }
    return ok;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    mirrored_ = 0;
    view_ = &v;
    const bool any_head = std::any_of(v.head, v.head + v.n, [](int h) { return h > 0; });
    const int head = any_head ? v.w.rows : 0;
    bool ok = true;
    if (m_.cut().split()) ok = split_window(v.w.rows, head, sh_->blog, 0, err);
    else body(v.w.rows, head, sh_->blog, false, 0, sh_->batch_vhead, sh_->batch_vhead_greedy);
    if (ok && ds_ && !no_context(v)) batch_commit(v);   // every segment's rows into its session's rings (batch_draft.cpp)
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const core::OnDevice on0(m_.device_of(0));
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const float* blog = lead->active_blog_ ? lead->active_blog_ : sh_->blog;
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    cells_valid_ = r.pos + r.n_tokens;
    if (ds_) {
        if (no_context(v)) draft_reset(r.pos + r.n_tokens);   // a rewind can put these missing rows inside the old ring
        else note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    }
    head_rows_ = h;
    head_exact_ = true;
    tree_head_ = false;
    if (h == 0) return;
    const int r0 = sg.row0 + sg.rows - h;
    // When vhead ran, blog was not written. When exact head ran on a single card and batch_draw_all draws directly
    // from blog, skip the dead D2D logit copy too and keep only the compact BF16 hidden states in vhead_x_ so
    // row_logprobs / resample_row / copy_logits can reconstruct exact logits on demand.
    if (sh_->batch_vhead || (!m_.cut().split() && sh_->batch_draw_together_ok && vhead_x_ != nullptr)) {
        head_exact_ = false;
        cudaMemcpyAsync(vhead_x_, static_cast<const uint16_t*>(sh_->act) + (size_t) r0 * (size_t) g_.n_embd,
                        (size_t) h * (size_t) g_.n_embd * 2, cudaMemcpyDeviceToDevice, v.stream);
        if (r.logits)
            cudaMemcpyAsync(r.logits, blog + (size_t) (sg.row0 + sg.rows - 1) * V, (size_t) V * 4,
                            cudaMemcpyDeviceToHost, v.stream);
        return;
    }
    cudaMemcpyAsync(logits_, blog + (size_t) r0 * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// Batched draw for a multi-slot window: screened verify head (pre-picked greedy or per-slot sample_lists),
// all-greedy exact (one argmax launch), or all-sampled exact with top_k <= 64 (one sample_rows_sorted launch
// over sh_->blog, matching per-slot sample_tokens bit-for-bit).
bool Session::batch_draw_together(const model::BatchView& v) {
    sh_->batch_draw_sampled = false;
    sh_->batch_draw_together_ok = false;
    if (v.n < 2 || v.w.rows > kBatchRows) return false;
    if (sh_->batch_vhead) {
        for (int i = 0; i < v.n; ++i) {
            const auto& r = v.reqs[i];
            if (v.head[i] > 0 && r.history && r.history_len > 0) return false;
        }
        sh_->batch_draw_together_ok = true;
        return true;
    }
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
    if (all_greedy) {
        sh_->batch_draw_together_ok = true;
        return true;
    }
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
    sh_->batch_draw_together_ok = true;
    return true;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    const core::OnDevice on0(m_.device_of(0));
    const float* blog = active_blog_ ? active_blog_ : sh_->blog;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    if (sh_->batch_vhead) {
        if (!sh_->batch_vhead_greedy) {
            for (int i = 0; i < v.n; ++i) {
                const int h = v.head[i];
                if (h <= 0) continue;
                const auto& sg = v.w.segs[(size_t) i];
                const int r0 = sg.row0 + sg.rows - h;
                bk::SamplerParams sp = v.reqs[i].sampling ? *v.reqs[i].sampling : greedy;
                sp.logit_bias = nullptr;
                sp.row_offsets = nullptr;
                const size_t at = (size_t) r0 * kHeadCandidates;
                bk::sample_lists(sh_->bcand.ids + at, sh_->bcand.logits + at, sh_->bcand.n + r0, kHeadCandidates, h,
                                 g_.n_vocab, sp, pick_ + r0, v.stream);
            }
        }
        if (cudaMemcpyAsync(pick_h_, pick_, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            err = "the batch pick failed";
            return false;
        }
        for (int i = 0; i < v.n; ++i) {
            const int h = v.head[i];
            if (h <= 0) continue;
            const auto& sg = v.w.segs[(size_t) i];
            const int r0 = sg.row0 + sg.rows - h;
            auto& slot = *static_cast<Session*>(v.ss[i]);
            slot.history_len_ = 0;
            slot.sampling_ = v.reqs[i].sampling ? *v.reqs[i].sampling : greedy;
            slot.sampling_.logit_bias = nullptr;
            picks[i] = pick_h_ + r0;
        }
        return true;
    }
    if (sh_->batch_draw_sampled) {
        bk::sample_rows_sorted(blog, v.w.rows, g_.n_vocab, nullptr, 0, sh_->batch_row_p, pick_, v.stream);
    } else {
        bk::sample_tokens(blog, v.w.rows, g_.n_vocab, nullptr, 0, greedy, pick_, v.stream);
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

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    const core::OnDevice on0(m_.device_of(0));
    const int h = v.head[i];
    if (sh_->batch_vhead) {
        const auto& sg = v.w.segs[(size_t) i];
        const int r0 = sg.row0 + sg.rows - h;
        if (sh_->batch_vhead_greedy) {
            const Session* lead = static_cast<const Session*>(v.ss[0]);
            bk::SamplerParams sp;
            if (v.reqs[i].sampling) sp = *v.reqs[i].sampling;
            else {
                sp.greedy = true;
                sp.temperature = 0.f;
            }
            sp.logit_bias = nullptr;
            history_len_ = 0;
            sampling_ = sp;
            if (const cudaError_t ce =
                    cudaMemcpyAsync(pick_h_, lead->pick_ + r0, (size_t) h * 4, cudaMemcpyDeviceToHost, v.stream);
                ce != cudaSuccess) {
                err = std::string("pick copy: ") + cudaGetErrorString(ce);
                return nullptr;
            }
            return pick_h_;
        }
        const size_t at = (size_t) r0 * kHeadCandidates;
        const HeadCandidates slice{sh_->bcand.ids + at, sh_->bcand.logits + at, sh_->bcand.n + r0};
        return draw(v.reqs[i], 0, h, err, v.stream, nullptr, false, &slice);
    }
    return draw(v.reqs[i], 0, h, err, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    if (!ensure_exact_logits(e)) return {model::Status::Error, "museglimmer: " + e};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), tree_head_ ? kept_[row] : row, sampling_, allow_mask, bias, false, pick_, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "museglimmer: " + e};
    if (tree_head_) {
        for (int k = 1; k < head_rows_; ++k)
            if (kept_[k] != k)
                cudaMemcpyAsync(logits_ + (size_t) k * g_.n_vocab, logits_ + (size_t) kept_[k] * g_.n_vocab,
                                (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToDevice, stream_);
        tree_head_ = false;
    }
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
