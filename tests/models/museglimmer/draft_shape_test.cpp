// tests/models/museglimmer/draft_shape_test.cpp - which drafters run the fused steps (drafter_is_stq), on tensor tables built
// here (CPU, no pack): the release's shapes in STQ do; one past what the fused kernels hold, or with a matrix of another type,
// runs its products one by one.
#include "models/museglimmer/model.hpp"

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
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
