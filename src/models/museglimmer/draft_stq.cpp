// src/models/museglimmer/draft_stq.cpp - the steps of an STQ drafter (DraftGeometry::stq): spec/dflash2_block.hpp's block and
// context with one kernel between two products (draft_glue.hpp), which turns what the first left and writes the second's input.
#include "models/museglimmer/drafter.hpp"

#include "basalt/kernels/pdl.hpp"

namespace basalt::models::museglimmer {
namespace {

// Every product runs at least a block's rows: the rows past the pass's are read by nothing.
struct Pass {
    const StqDecodeScratch& sc;
    int T;
    cudaStream_t s;
    StqNext next(std::initializer_list<const StqMat*> of) const {
        StqNext n;
        for (const StqMat* m : of) n.suh[n.n++] = m->suh();
        n.hi = sc.act_hi, n.inv = sc.act_inv, n.T = T;
        return n;
    }
    StqInner run(const StqDenseMat& m, int slot = 0) const {   // the product of input `slot`
        stq_dense_gemm_prepped(m, nullptr, 0, T, stq_input_slot(sc, slot, T, m.K), s);
        return stq_inner(m, T, sc);
    }
    StqInner run(const StqMat& m) const { return run(dense_of(m)); }
};

}  // namespace

void stq_block_layers(const DraftWeights& w, const Geometry& g, const DraftScratch& d, const StqDecodeScratch& sc,
                      const spec::dflash2::Seg* segs, int S, const int* r0, int R, cudaStream_t s) {
    const DraftGeometry& dg = w.g;
    const int64_t E = g.n_embd, groups = E / dg.conv_group, ld = 4 * groups;
    const Pass p{sc, std::max(R, kRows), s};
    const int splits = kernels::gqa_window_splits(d.att_cells, true);
    DraftRings rings;
    rings.segs.n = S;
    for (int k = 0; k < S; ++k) {
        rings.segs.row0[k + 1] = r0[k + 1];
        rings.cell0[k] = segs[k].pos, rings.cell0_dev[k] = segs[k].pos_dev, rings.cap = segs[k].cap;
    }
    // the residual, `before` a sublayer's kernel projection `conv` and its norm; after a sublayer, with its output added
    const auto residual = [&](const StqInner& y, const float* base, const float* norm, const StqMat* conv) {
        DraftResidual r;
        r.x = r.out = d.x, r.E = E, r.y = y, r.ss = d.ss, r.w = norm;
        if (y.u) r.conv = {base + 2 * E, d.dyn + 2 * groups, ld, dg.conv_group};
        if (norm) r.next = p.next({conv});
        draft_residual(r, R, rings.segs, s);
    };
    // the normed rows through the sublayer's first convolution, as the input of the products `of`
    const auto pre_conv = [&](const StqInner& y, const float* base, const float* norm, std::initializer_list<const StqMat*> of) {
        DraftPreConv c;
        c.d = y, c.x = d.x, c.w = norm, c.ss = d.ss, c.E = E, c.eps = dg.eps, c.conv = {base, d.dyn, ld, dg.conv_group}, c.next = p.next(of);
        draft_pre_conv(c, R, rings.segs, s);
    };
    residual({}, nullptr, w.layers[0].attn_norm, &w.layers[0].stq_conv_a);
    for (int l = 0; l < dg.layers; ++l) {
        const DraftLayer& L = w.layers[(size_t) l];
        pre_conv(p.run(L.stq_conv_a), L.base_a, L.attn_norm, {&L.stq_qkv});
        DraftHeads h;
        h.y = p.run(L.stq_qkv), h.q_norm = L.q_norm, h.k_norm = L.k_norm, h.eps = dg.eps;
        h.rope = spec::dflash2::block_rope(dg.hd, dg.rope_base), h.pos = d.bpos, h.n_head = dg.n_head, h.n_kv = dg.n_kv, h.q_out = d.bqo;
        kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
        for (int k = 0; k < S; ++k) {
            rings.k[k] = segs[k].dk[l], rings.v[k] = segs[k].dv[l];
            gs[k] = spec::dflash2::attn_seg(segs[k], l, dg.window);
        }
        draft_heads(h, rings, R, s);
        kernels::gqa_window_attn_segs(d.bqo, dg.n_head, dg.n_kv, dg.hd, gs, S, d.battn, d.att_cells, nullptr, s, true);
        draft_merge(d.battn, splits, dg.n_head, p.next({&L.stq_o}), R, s);
        residual(p.run(L.stq_o), L.base_a, L.ffn_norm, &L.stq_conv_f);
        pre_conv(p.run(L.stq_conv_f), L.base_f, L.ffn_norm, {&L.stq_gate, &L.stq_up});
        const StqDenseMat down = dense_of(L.stq_down);
        stq_dense_mlp_prepped(dense_of(L.stq_gate), dense_of(L.stq_up), down, nullptr, 0, p.T, sc, s);
        const DraftLayer* n = l + 1 < dg.layers ? &w.layers[(size_t) l + 1] : nullptr;
        residual(stq_inner(down, p.T, sc), L.base_f, n ? n->attn_norm : nullptr, n ? &n->stq_conv_a : nullptr);
    }
}

void stq_context_layers(const DraftWeights& w, const Geometry& g, const DraftScratch& d, const StqDecodeScratch& sc, const float* dacc,
                        DraftRings to, const DraftState* const* ds, int R, cudaStream_t s) {
    const DraftGeometry& dg = w.g;
    const kernels::PdlScope pdl(true, true);
    const Pass p{sc, std::max(R, kRows), s};
    DraftResidual r;   // the one norm, for every layer's matrix at once
    r.x = dacc, r.E = g.n_embd, r.w = w.hidden_norm, r.next = p.next({}), r.ss = d.ss;
    for (const DraftLayer& L : w.layers) r.next.suh[r.next.n++] = L.stq_qkv.suh();
    draft_residual(r, R, to.segs, s);
    for (int l = 0; l < dg.layers; ++l) {
        const DraftLayer& L = w.layers[(size_t) l];
        for (int i = 0; i < to.segs.n; ++i) to.k[i] = ds[i]->dk[(size_t) l], to.v[i] = ds[i]->dv[(size_t) l];
        DraftHeads h;
        h.y = p.run(kv_of(L, dg), l), h.ss = d.ss, h.E = g.n_embd, h.eps_in = dg.eps, h.k_norm = L.k_norm, h.eps = dg.eps;
        h.rope = spec::dflash2::block_rope(dg.hd, dg.rope_base), h.pos = d.cpos, h.n_kv = dg.n_kv;
        draft_heads(h, to, R, s);
    }
}

}  // namespace basalt::models::museglimmer
