// include/basalt/models/museglimmer/draft_glue.hpp - what stands between two STQ products of Muse Glimmer's block drafter
// (spec/dflash2_block.hpp's layer), one kernel each: it turns the inner sums a product left (stq_dense.hpp, a null y) and
// writes the next product's input, turned by its suh and scaled, where a producer of a prepped product leaves it.
//
// The RMS norm before a product is one factor a row and a product is linear, so the factor goes on what the product gives:
// the norm's input times the norm's weights is what is turned, the row's sums of squares go beside it (`ss`), and the kernel
// after the product scales by 1 / rms. No kernel waits for a whole row, and each reads its values in one pass.
//
// Rows are independent: a row's bits do not depend on the rows beside it, on their number or on its place.
#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"

#include <cstdint>

namespace basalt::models::museglimmer {

/// Whether these kernels hold a drafter: rows of E values, convolutions of `conv_group` channels a group, heads of `head_dim`,
/// `layers` products of one norm's rows (a context's) and a window attention's scratch of `cells`.
bool draft_glue_fits(int64_t E, int conv_group, int head_dim, int layers, int64_t cells);

/// What a product of T rows left: [parts][T][rows] partial sums, and the scale of its outputs.
struct StqInner {
    const float* u = nullptr;
    const uint16_t* svh = nullptr;
    int64_t rows = 0;
    int T = 0, parts = 1;
};
/// The sums stq_dense_gemm_prepped(m, nullptr, .., T, sc) leaves.
StqInner stq_inner(const StqDenseMat& m, int T, const StqDecodeScratch& sc);

/// The inputs the next products read: input i for a matrix of scale suh[i], in slot i of `hi` and `inv` laid for T rows
/// (stq_input_slot).
constexpr int kStqNextMax = 8;
struct StqNext {
    const uint16_t* suh[kStqNextMax] = {};
    int n = 0;
    uint16_t* hi = nullptr;
    float* inv = nullptr;
    int T = 0;
};
/// `sc` with input slot i of T rows of K values as its first: where the product of matrix i of an StqNext reads.
StqDecodeScratch stq_input_slot(const StqDecodeScratch& sc, int i, int T, int64_t K);

/// A two-tap grouped convolution along the rows (kernels::dyn_conv2): `base` [2][E], and the kernel projection's rows `dyn`
/// [rows][ld], tap k's groups from k E / group on.
struct DraftConv {
    const float* base = nullptr;
    float* dyn = nullptr;
    int64_t ld = 0;
    int group = 0;
};

/// The residual's rows, and the input of what reads them next.
struct DraftResidual {
    const float* x = nullptr;   ///< [rows][E]
    int64_t E = 0;
    StqInner y;                 ///< a sublayer's output: x and it through `conv` go to `out`, x itself for one (kernels::dyn_conv2_add);
    DraftConv conv;             ///< null u: none, the rows are x
    float* out = nullptr;
    const float* w = nullptr;   ///< the next norm's weights: the rows times w are what the next products read, `ss` [rows][E / 128] the
    StqNext next;               ///< rows' sums of squares; null: nothing is read next
    float* ss = nullptr;
};
void draft_residual(const DraftResidual& r, int rows, const kernels::WindowSegs& segs, void* stream);

/// The convolution before a sublayer: the kernel projection's product `d` of the normed rows (its input left by draft_residual),
/// its rows to conv.dyn; the normed rows, x w / rms, through the convolution, as the input of the sublayer's products.
struct DraftPreConv {
    StqInner d;
    const float *x = nullptr, *w = nullptr, *ss = nullptr;
    int64_t E = 0;
    float eps = 0.f;
    DraftConv conv;
    StqNext next;
};
void draft_pre_conv(const DraftPreConv& p, int rows, const kernels::WindowSegs& segs, void* stream);

/// The rings a call's segments write: segment i's rows go to cells (cell0 + t) % cap, cell0 on the device when cell0_dev is given.
struct DraftRings {
    kernels::WindowSegs segs;
    uint16_t* k[kernels::kWindowSegsMax] = {};
    uint16_t* v[kernels::kWindowSegsMax] = {};
    int64_t cell0[kernels::kWindowSegsMax] = {};
    const int32_t* cell0_dev[kernels::kWindowSegsMax] = {};
    int64_t cap = 0;
};
/// The heads a product left, 128 outputs each: n_head query heads (0: none), n_kv keys, n_kv values. Queries and keys RMS-normed and
/// turned by their rows' positions, the queries to q_out [rows][n_head][128], the keys and values to the rings in fp16
/// (kernels::attn_qk_prepare). `ss`: the product's input was draft_residual's, its rows of E values normed with eps_in.
struct DraftHeads {
    StqInner y;
    const float* ss = nullptr;
    int64_t E = 0;
    float eps_in = 0.f;
    const float *q_norm = nullptr, *k_norm = nullptr;
    float eps = 0.f;
    kernels::RopeSpec rope;
    const int32_t* pos = nullptr;   ///< [rows][3]
    int n_head = 0, n_kv = 0;
    float* q_out = nullptr;
};
void draft_heads(const DraftHeads& h, const DraftRings& rings, int rows, void* stream);

/// The window attention's output as a product's input: `part` is the scratch where kernels::gqa_window_attn_segs left the splits'
/// partial rows of `segs` (none of them causal; wide, no output, a scratch of `cells`).
void draft_merge(const float* part, int64_t cells, int n_head, const kernels::GqaWindowSeg* segs, int n_seg, const StqNext& next, void* stream);

/// Outputs off .. off + n - 1 of what a product left into y [rows][ld], or added to it.
void stq_turn(const StqInner& in, int64_t off, int64_t n, float* y, int64_t ld, int rows, bool add, void* stream);

}  // namespace basalt::models::museglimmer
