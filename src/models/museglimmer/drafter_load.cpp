// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): the matrices of its products
// as the pack stores them (STQ, or the release's NVFP4 projections and BF16 kernel projections), the selector BF16 as stored,
// the norms' and base kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeI8 = 24;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

// The head's factor over the drafter's states (draft_head.hpp), where the pack holds one: its basis, then the tokens' bytes.
// An 8-bit pack's head takes no part in it: the candidates' products are NVFP4's.
bool MuseGlimmerModel::load_draft_head(DraftWeights& w, core::LoadPlan& reads, int file, std::string& err) {
    const std::string name = "dflash.head.factor";
    const TensorRef* t = pack_.find(name);
    if (!t || pack_.mx8) return true;
    const int64_t rows = pack_.geo.vocab_rows();
    if (t->type != kTypeI8 || t->bytes != (uint64_t) rows * kDraftHeadTokenBytes || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != kDraftHeadTokenBytes || (int64_t) t->shape[1] != rows) {
        err = name + " is not I8 [" + std::to_string(rows) + "][" + std::to_string(kDraftHeadTokenBytes) + "]";
        return false;
    }
    Mat basis;
    if (!mat("dflash.head.basis", kDraftHeadBasisRows, pack_.geo.n_embd, reads, file, basis, err)) return false;
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    w.head = {basis.w, basis.scale, static_cast<const uint8_t*>(p), rows};
    return true;
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    w->has_stq = d.stq;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    DraftSlab dslab;
    uint8_t* slab_base = nullptr;
    if (make_draft_slab(pack_, dslab)) {
        slab_base = static_cast<uint8_t*>(device_buf(dslab.slab_bytes));
        if (!slab_base) {
            err = "out of device memory loading drafter STQ slab";
            return false;
        }
    }
    const auto draft_proj = [&](const std::string& name, int64_t rows, int64_t K, Mat& nv, StqMat& stq) {
        if (slab_base) {
            auto it = dslab.offsets.find(name + ".weight");
            if (it != dslab.offsets.end())
                return proj_mat_into_dev(name, rows, K, reads, file, slab_base + it->second, dslab.slab_bytes - it->second, nv, stq, err);
        }
        return proj_mat(name, rows, K, reads, file, nv, stq, err);
    };
    for (int j = 0; j < kTaps; ++j)
        if (!draft_proj("dflash.fc." + std::to_string(j), E, E, w->fc[j], w->stq_fc[j])) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    if (!load_draft_head(*w, reads, file, err)) return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        Mat none;
        const auto stored_stq = [&](const std::string& name) {
            const TensorRef* t = pack_.find(b + name + ".weight");
            return t && t->rate_n > 0;
        };
        const auto conv = [&](const std::string& name, const uint16_t*& as_stored, StqMat& stq) {
            if (stored_stq(name)) return draft_proj(b + name, dyn, E, none, stq);
            return (as_stored = bf16_as_stored(b + name + ".weight", dyn, E, reads, file, err)) != nullptr;
        };
        if (stored_stq("attn_qkv")) {
            if (!draft_proj(b + "attn_qkv", qd + 2 * kd, E, none, L.stq_qkv)) return false;
        } else if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
                   !mat(b + "attn_v", kd, E, reads, file, L.v, err)) {
            return false;
        }
        if (!draft_proj(b + "attn_output", E, qd, L.o, L.stq_o) ||
            !draft_proj(b + "ffn_gate", d.n_ff, E, L.gate, L.stq_gate) ||
            !draft_proj(b + "ffn_up", d.n_ff, E, L.up, L.stq_up) ||
            !draft_proj(b + "ffn_down", E, d.n_ff, L.down, L.stq_down) || !conv("attn_conv", L.conv_a, L.stq_conv_a) ||
            !conv("ffn_conv", L.conv_f, L.stq_conv_f))
            return false;
        if (!L.stq_gate.blob != !L.stq_up.blob) {
            err = b + "ffn_gate and ffn_up are one product: both STQ or neither";
            return false;
        }
        if (!(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card%s", d.layers, d.block,
                      (double) w->bytes / (double) (1ull << 30), d.stq ? ", its products in STQ" : "");
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
