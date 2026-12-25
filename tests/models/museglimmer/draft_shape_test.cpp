// tests/models/museglimmer/draft_shape_test.cpp - a drafter's shapes, on geometries and tensor tables built here (CPU, no pack).
// Which drafters run the fused steps (drafter_is_stq): the release's shapes in STQ do; one past what the fused kernels hold, or
// with a matrix of another type, runs its products one by one. The STQ products' scratch (stq_widths) holds every product of a
// drafter, wider than its model's too.
#include "models/museglimmer/drafter.hpp"

#include <cstdio>
#include <functional>
#include <string>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

mg::Geometry geometry() {
    mg::Geometry g;
    g.n_layers = 52, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968, g.n_head = 32, g.n_kv = 2, g.hd = 128;
    mg::DraftGeometry& d = g.draft;
    d.layers = 5, d.block = 16, d.n_head = 32, d.n_kv = 8, d.hd = 128, d.n_ff = 19968, d.window = 2048;
    d.conv_kernel = 2, d.conv_group = 16, d.rank = 256, d.top_k = 64;
    return g;
}

// Whether a pack of this geometry whose drafter is all STQ, but for the matrix `other`, runs the fused steps.
bool fused(const std::function<void(mg::Geometry&)>& change, const std::string& other = "") {
    mg::Pack p;
    p.geo = geometry();
    change(p.geo);
    const auto add = [&](const std::string& name) {
        mg::TensorRef t;
        t.name = "dflash." + name + ".weight", t.type = name == other ? 45 : 204, t.rate_n = name == other ? 0 : 48;
        p.tensors[t.name] = t;
    };
    for (int j = 0; j < mg::kTaps; ++j) add("fc." + std::to_string(j));
    for (int l = 0; l < p.geo.draft.layers; ++l)
        for (const char* m : {"attn_conv", "attn_qkv", "attn_output", "ffn_conv", "ffn_gate", "ffn_up", "ffn_down"})
            add("blk." + std::to_string(l) + "." + m);
    return mg::drafter_is_stq(p);
}

// Whether the scratch of this geometry holds every product of its drafter.
bool held(const std::function<void(mg::Geometry&)>& change) {
    mg::Geometry g = geometry();
    change(g);
    const mg::DraftGeometry& d = g.draft;
    const int64_t E = g.n_embd, dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    const mg::StqWidths w = mg::stq_widths(g, true);
    const auto fits = [&](int64_t rows, int64_t K) { return K <= w.in && rows <= w.out; };
    return fits(E, E) && fits(dq + 2 * dk, E) && fits(E, dq) && fits(d.n_ff, 2 * E) && fits(E, d.n_ff) && fits(4 * E / d.conv_group, E) &&
           (!d.stq || fits(2 * dk, d.layers * E));
}

}  // namespace

int main() {
    using G = mg::Geometry;
    check(fused([](G&) {}), "the release's shapes run fused");
    check(!fused([](G&) {}, "fc.4") && !fused([](G&) {}, "blk.3.ffn_conv"), "a matrix of another type");
    check(!fused([](G& g) { g.draft.layers = 0; }), "no drafter");
    check(fused([](G& g) { g.draft.layers = 8; }) && !fused([](G& g) { g.draft.layers = 9; }), "more layers than inputs of one norm");
    check(!fused([](G& g) { g.draft.window = 4096; }), "a window of more splits than the merge holds");
    check(!fused([](G& g) { g.draft.conv_group = 8; }), "a wider kernel projection than a row's warps");
    check(!fused([](G& g) { g.draft.conv_group = 64; }), "a kernel projection that is not whole blocks of 128");
    check(!fused([](G& g) { g.draft.conv_group = 26; }), "groups that part a lane's four channels");
    check(!fused([](G& g) { g.n_embd = 8192, g.draft.conv_group = 32; }), "wider rows than the convolution holds");
    check(held([](G&) {}) && held([](G& g) { g.draft.stq = true; }), "the release's products fit their scratch");
    check(held([](G& g) { g.draft.n_ff = 39936; }), "a feed-forward wider than the model's");
    check(held([](G& g) { g.draft.n_head = 192, g.draft.n_kv = 96; }), "more heads than the model's");
    check(held([](G& g) { g.draft.conv_group = 1; }), "a convolution of single channels");
    const mg::Geometry g = geometry();
    const mg::StqWidths alone = mg::stq_widths(g, false), with = mg::stq_widths(g, true);
    check(alone.in == 19968 && alone.out == 19968 && with.in == alone.in && with.out == alone.out, "the release's drafter widens nothing");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
