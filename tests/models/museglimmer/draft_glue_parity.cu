// tests/models/museglimmer/draft_glue_parity.cu - the block drafter's glue between STQ products (draft_glue.hpp): each kernel
// against the plain kernels it stands for, run one after the other on what the same product left: the same bits, for one block,
// for blocks side by side and for windows narrower than the products run. The factor of a deferred norm is taken on the host
// there; the whole sublayer's input, norm before the product, against a double reference.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/draft_glue.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int E = 6656, kGroup = 16, kGroups = E / kGroup, LD = 4 * kGroups, NH = 32, NKV = 8, HD = 128, QD = NH * HD, KD = NKV * HD;
constexpr int kTMin = 16, kN = 48;
constexpr float kEps = 1e-5f;

int fails = 0;
cudaStream_t st = nullptr;

void ok(bool good, const std::string& what) {
    std::printf("%s %s\n", good ? "ok  " : "FAIL", what.c_str());
    if (!good) ++fails;
}
void need(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T>
struct Buf {   // values on the device
    T* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) {
        need(cudaMalloc((void**) &p, n * sizeof(T)));
        need(cudaMemset(p, 0, n * sizeof(T)));
    }
    explicit Buf(const std::vector<T>& v) : Buf(v.size()) { put(v); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { cudaFree(p); }
    void put(const std::vector<T>& v) { need(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        need(cudaStreamSynchronize(st));
        std::vector<T> v(n);
        need(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

std::vector<float> normals(size_t n, std::mt19937& g, float scale = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}
std::vector<uint16_t> scales(size_t n, std::mt19937& g) {
    std::uniform_real_distribution<float> d(0.25f, 1.5f);
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) x = bk::f16_from_f32((g() & 1 ? 1.f : -1.f) * d(g));
    return v;
}

struct Matrix {   // any bits are a trellis
    int64_t rows, K;
    std::vector<uint8_t> w;
    std::vector<uint16_t> suh, svh;
    Buf<uint8_t> dw;
    Buf<uint16_t> dsuh, dsvh;
    static std::vector<uint8_t> bits(size_t n, std::mt19937& g) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i + 4 <= n; i += 4) {
            const uint32_t x = g();
            std::memcpy(v.data() + i, &x, 4);
        }
        return v;
    }
    Matrix(int64_t r, int64_t k, std::mt19937& g)
        : rows(r), K(k), w(bits((size_t) (r * k * kN / 128), g)), suh(scales((size_t) k, g)), svh(scales((size_t) r, g)), dw(w), dsuh(suh), dsvh(svh) {}
    mg::StqDenseMat dev() const { return {dw.p, dsuh.p, dsvh.p, rows, K, kN}; }
    std::vector<float> f64(const std::vector<float>& x, int T) const {
        std::vector<float> y((size_t) (T * rows));
        cpu::stq_dense_ref_f64(cpu::kStqPairTypeBase + (kN - 24) / 2, w.data(), suh.data(), svh.data(), (int) K, (int) rows, x.data(), (int) K, T,
                               y.data(), (int) rows);
        return y;
    }
};

struct Scratch {
    void* p = nullptr;
    mg::StqDecodeScratch s;
    Scratch() {
        need(cudaMalloc(&p, mg::stq_decode_scratch_bytes(64, 5 * E, 19968)));
        mg::stq_decode_scratch_init(s, p, 64, 5 * E, 19968);
    }
    ~Scratch() { cudaFree(p); }
};

bool same(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    return std::memcmp(a.data(), b.data(), n * 4) == 0 && std::all_of(a.begin(), a.begin() + (long) n, [](float v) { return std::isfinite(v); }) &&
           std::any_of(a.begin(), a.begin() + (long) n, [](float v) { return v != 0.f; });
}
// the prepared input of `rows` rows in slot `slot` of T against the plain one of the values v
bool same_input(const mg::StqDecodeScratch& got, int slot, const mg::StqDenseMat& m, const std::vector<float>& v, int rows, int T,
                const mg::StqDecodeScratch& ref) {
    const Buf<float> dv(v);
    mg::stq_dense_gemm(m, dv.p, false, nullptr, 0, T, ref, st);
    need(cudaStreamSynchronize(st));
    const mg::StqDecodeScratch at = mg::stq_input_slot(got, slot, T, m.K);
    std::vector<uint16_t> a((size_t) (T * m.K)), b(a.size());
    std::vector<float> ia((size_t) (T * m.K / 128)), ib(ia.size());
    need(cudaMemcpy(a.data(), at.act_hi, a.size() * 2, cudaMemcpyDeviceToHost));
    need(cudaMemcpy(b.data(), ref.act_hi, b.size() * 2, cudaMemcpyDeviceToHost));
    need(cudaMemcpy(ia.data(), at.act_inv, ia.size() * 4, cudaMemcpyDeviceToHost));
    need(cudaMemcpy(ib.data(), ref.act_inv, ib.size() * 4, cudaMemcpyDeviceToHost));
    bool eq = true, any = false;
    for (int64_t kt = 0; kt < m.K / 16; ++kt)
        for (int r = 0; r < rows; ++r) {
            eq = eq && std::memcmp(&a[(size_t) (kt * T + r) * 16], &b[(size_t) (kt * T + r) * 16], 32) == 0;
            any = any || a[(size_t) (kt * T + r) * 16] != 0;
        }
    for (int64_t k = 0; k < m.K / 128; ++k)
        for (int r = 0; r < rows; ++r) eq = eq && ia[(size_t) (k * T + r)] == ib[(size_t) (k * T + r)];
    return eq && any;
}

// 1 / rms of each row from its blocks' sums of squares, the additions in the glue's order
__global__ void ref_rms_kernel(const float* ss, int nb, float width, float eps, float* out) {
    __shared__ float part[2];
    const int tid = threadIdx.x;
    float v = tid < nb ? ss[blockIdx.x * nb + tid] : 0.f;
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) out[blockIdx.x] = rsqrtf(__fadd_rn(__fadd_rn(part[0], part[1]) / width, eps));
}
std::vector<float> rms(const Buf<float>& ss, int rows, float eps) {
    Buf<float> out((size_t) rows);
    ref_rms_kernel<<<rows, 64, 0, st>>>(ss.p, E / 128, (float) E, eps, out.p);
    return out.get();
}
// a warp's sum of its lanes' four squares, on the host
float block_squares(const float* x) {
    float s[32], n[32];
    for (int l = 0; l < 32; ++l) {
        const float* v = x + 4 * l;
        s[l] = std::fma(v[3], v[3], std::fma(v[2], v[2], std::fma(v[1], v[1], v[0] * v[0])));
    }
    for (int o = 16; o; o >>= 1) {
        for (int l = 0; l < 32; ++l) n[l] = s[l] + s[l ^ o];
        std::copy(n, n + 32, s);
    }
    return s[0];
}

struct Case {
    const char* name;
    std::vector<int> row0;
    int rows() const { return row0.back(); }
    int T() const { return std::max(rows(), kTMin); }
    bk::WindowSegs segs() const {
        bk::WindowSegs s;
        s.n = (int32_t) row0.size() - 1;
        std::copy(row0.begin(), row0.end(), s.row0);
        return s;
    }
};

struct Rig {
    std::mt19937 g{71};
    Scratch got, ref;
    Matrix conv{LD, E, g}, qkv{QD + 2 * KD, E, g}, o{E, QD, g}, gate{128, E, g}, up{128, E, g};
    Buf<float> base{normals(4 * E, g, .02f)}, w{normals(E, g, .3f, 1.f)}, qn{normals(HD, g, .1f, 1.f)}, kn{normals(HD, g, .1f, 1.f)};
};

void residual(Rig& r, const Case& c) {
    const int rows = c.rows(), T = c.T();
    const bk::WindowSegs segs = c.segs();
    const std::vector<float> x = normals((size_t) T * E, r.g, 3.f), d = normals((size_t) T * LD, r.g, .3f);
    const Buf<float> in(normals((size_t) T * QD, r.g)), dyn(d);
    Buf<float> a(x), b(x), y((size_t) T * E), ss((size_t) T * E / 128);
    const mg::StqDenseMat o = r.o.dev(), next[3] = {r.gate.dev(), r.conv.dev(), r.up.dev()};
    mg::stq_dense_gemm(o, in.p, false, nullptr, 0, T, r.got.s, st);
    mg::DraftResidual p;
    p.x = p.out = a.p, p.E = E, p.y = mg::stq_inner(o, T, r.got.s), p.conv = {r.base.p + 2 * E, dyn.p + 2 * kGroups, LD, kGroup};
    p.w = r.w.p, p.ss = ss.p, p.next.n = 3, p.next.hi = r.got.s.act_hi, p.next.inv = r.got.s.act_inv, p.next.T = T;
    for (int m = 0; m < 3; ++m) p.next.suh[m] = next[m].suh;
    mg::draft_residual(p, rows, segs, st);
    mg::stq_dense_gemm(o, in.p, false, y.p, E, T, r.ref.s, st);
    bk::dyn_conv2_add(y.p, dyn.p + 2 * kGroups, LD, r.base.p + 2 * E, b.p, rows, E, kGroup, st, &segs);
    std::vector<float> xa = a.get();
    const std::vector<float> xb = b.get(), w = r.w.get(), sums = ss.get();
    ok(same(xa, xb, (size_t) rows * E), std::string("residual: a sublayer's output added, ") + c.name);
    std::vector<float> v((size_t) T * E, 0.f);
    bool sq = true;
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < E; ++i) {
            v[(size_t) t * E + i] = xa[(size_t) t * E + i] * w[(size_t) i];
            if (i % 128 == 0) sq = sq && block_squares(&xa[(size_t) t * E + i]) == sums[(size_t) (t * (E / 128) + i / 128)];
        }
    bool eq = true;
    for (int m = 0; m < 3; ++m) eq = same_input(r.got.s, m, next[m], v, rows, T, r.ref.s) && eq;
    ok(eq && sq, std::string("residual: the next products' inputs and the sums of squares, ") + c.name);
    // the rows as they stand, as a pass or a commit starts
    p.y = {}, p.next.n = 1;
    std::fill(xa.begin(), xa.end(), 0.f);
    mg::draft_residual(p, rows, segs, st);
    xa = a.get();
    ok(same(xa, xb, (size_t) rows * E) && same_input(r.got.s, 0, next[0], v, rows, T, r.ref.s) && ss.get() == sums,
       std::string("residual: no sublayer, ") + c.name);
}

void pre_conv(Rig& r, const Case& c) {
    const int rows = c.rows(), T = c.T();
    const bk::WindowSegs segs = c.segs();
    const Buf<float> x(normals((size_t) T * E, r.g, 3.f));
    Buf<float> ss((size_t) T * E / 128), dyn((size_t) T * LD), y((size_t) T * LD), out((size_t) T * E);
    const mg::StqDenseMat conv = r.conv.dev(), next[2] = {r.gate.dev(), r.up.dev()};
    mg::DraftResidual s;
    s.x = x.p, s.E = E, s.w = r.w.p, s.ss = ss.p, s.next.n = 1, s.next.suh[0] = conv.suh, s.next.hi = r.got.s.act_hi, s.next.inv = r.got.s.act_inv, s.next.T = T;
    mg::draft_residual(s, rows, segs, st);
    mg::stq_dense_gemm_prepped(conv, y.p, LD, T, r.got.s, st);   // the plain output, then the same sums for the kernel
    mg::DraftPreConv p;
    p.d = mg::stq_inner(conv, T, r.got.s), p.x = x.p, p.w = r.w.p, p.ss = ss.p, p.E = E, p.eps = kEps, p.conv = {r.base.p, dyn.p, LD, kGroup};
    p.next.n = 2, p.next.suh[0] = next[0].suh, p.next.suh[1] = next[1].suh, p.next.hi = r.got.s.act_hi, p.next.inv = r.got.s.act_inv, p.next.T = T;
    mg::draft_pre_conv(p, rows, segs, st);
    const std::vector<float> in = rms(ss, rows, kEps), w = r.w.get(), xs = x.get();
    std::vector<float> d = y.get(), xn((size_t) T * E, 0.f);
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < LD; ++i) d[(size_t) t * LD + i] *= in[(size_t) t];
        for (int i = 0; i < E; ++i) xn[(size_t) t * E + i] = xs[(size_t) t * E + i] * w[(size_t) i] * in[(size_t) t];
    }
    ok(same(dyn.get(), d, (size_t) rows * LD), std::string("pre-convolution: the kernel projection's rows, ") + c.name);
    const Buf<float> dn(xn);
    bk::dyn_conv2(dn.p, dyn.p, LD, r.base.p, out.p, rows, E, kGroup, st, &segs);
    const std::vector<float> v = out.get();
    ok(same_input(r.got.s, 0, next[0], v, rows, T, r.ref.s) && same_input(r.got.s, 1, next[1], v, rows, T, r.ref.s),
       std::string("pre-convolution: both products' inputs, ") + c.name);
}

void heads(Rig& r, const Case& c, bool commit) {
    const int rows = c.rows(), T = c.T(), nq = commit ? 0 : NH, width = (nq + 2 * NKV) * HD;
    constexpr int64_t cap = 40;
    const Buf<float> x(normals((size_t) T * E, r.g, 3.f));
    Buf<float> ss((size_t) T * E / 128), y((size_t) T * width), qa((size_t) T * QD), qb((size_t) T * QD);
    mg::StqDenseMat m = r.qkv.dev();
    if (commit) m.trellis += (int64_t) QD / 32 * (E / 16) * 2 * kN * 2, m.svh += QD, m.rows = width;   // its keys' and values' rows
    std::vector<int32_t> pos((size_t) T * 3);
    for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = 1000 + 7 * t;
    const Buf<int32_t> dpos(pos);
    mg::DraftResidual s;
    s.x = x.p, s.E = E, s.w = r.w.p, s.ss = ss.p, s.next.n = 1, s.next.suh[0] = m.suh, s.next.hi = r.got.s.act_hi, s.next.inv = r.got.s.act_inv, s.next.T = T;
    mg::draft_residual(s, rows, c.segs(), st);
    mg::stq_dense_gemm_prepped(m, y.p, width, T, r.got.s, st);
    const int S = (int) c.row0.size() - 1;
    Buf<uint16_t> ka((size_t) S * cap * KD), va(ka.n), kb(ka.n), vb(ka.n);
    std::vector<int32_t> cell(64);
    for (int i = 0; i < S; ++i) cell[(size_t) i] = 31 + 3 * i;
    const Buf<int32_t> dcell(cell);
    mg::DraftHeads p;
    p.y = mg::stq_inner(m, T, r.got.s), p.q_norm = r.qn.p, p.k_norm = r.kn.p, p.eps = kEps, p.rope.rot = HD, p.rope.theta = 5e5f, p.pos = dpos.p;
    p.n_head = nq, p.n_kv = NKV, p.q_out = qa.p;
    if (commit) p.ss = ss.p, p.E = E, p.eps_in = kEps;
    mg::DraftRings rings;
    rings.segs = c.segs(), rings.cap = cap;
    bk::PrepSegs ps;
    ps.n = S;
    for (int i = 0; i < S; ++i) {
        rings.k[i] = ka.p + (size_t) i * cap * KD, rings.v[i] = va.p + (size_t) i * cap * KD;
        ps.kc[i] = kb.p + (size_t) i * cap * KD, ps.vc[i] = vb.p + (size_t) i * cap * KD;
        ps.row0[i] = c.row0[(size_t) i], ps.cell_host[i] = rings.cell0[i] = cell[(size_t) i];
        if (i & 1) rings.cell0_dev[i] = ps.cell0[i] = dcell.p + i, rings.cell0[i] = 0;
    }
    ps.row0[S] = rows;
    mg::draft_heads(p, rings, rows, st);
    std::vector<float> v = y.get(), q((size_t) T * QD), k((size_t) T * KD), vv(k.size());
    if (commit) {
        const std::vector<float> in = rms(ss, rows, kEps);
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < width; ++i) v[(size_t) t * width + i] *= in[(size_t) t];
    }
    for (int t = 0; t < rows; ++t) {
        const float* at = &v[(size_t) t * width];
        std::copy(at, at + nq * HD, &q[(size_t) t * QD]);
        std::copy(at + nq * HD, at + nq * HD + KD, &k[(size_t) t * KD]);
        std::copy(at + nq * HD + KD, at + width, &vv[(size_t) t * KD]);
    }
    const Buf<float> dq(q), dk(k), dv(vv);
    bk::attn_qk_prepare_segs(commit ? nullptr : dq.p, dk.p, dv.p, r.qn.p, r.kn.p, kEps, p.rope, dpos.p, nq, NKV, qb.p, ps, st, HD, false, cap);
    const bool rows_same = ka.get() == kb.get() && va.get() == vb.get();
    ok(rows_same && (commit || same(qa.get(), qb.get(), (size_t) rows * QD)), std::string(commit ? "heads: a commit's, " : "heads: a block's, ") + c.name);
}

// The merge in a scratch that full windows went through just before: the splits past a short context hold their rows. Then the same
// launches captured once, at full windows, and replayed at the positions the card holds.
void merge(Rig& r, const Case& c) {
    const int rows = c.rows(), T = c.T(), S = (int) c.row0.size() - 1;
    constexpr int64_t cap = 2112;
    constexpr int64_t kAt[4][2] = {{1, 0}, {90, 0}, {600, 0}, {5000, 4970}};   // a segment's first position, the first one its rings hold
    const Buf<float> q(normals((size_t) rows * QD, r.g));
    std::vector<uint16_t> ring((size_t) cap * KD);
    std::normal_distribution<float> nd;
    for (uint16_t& v : ring) v = bk::f16_from_f32(nd(r.g));
    const Buf<uint16_t> k(ring);
    std::reverse(ring.begin(), ring.end());
    const Buf<uint16_t> v(ring);
    const auto segs = [&](int pass) {   // -1: every window full
        std::vector<bk::GqaWindowSeg> gs((size_t) S);
        for (int i = 0; i < S; ++i) {
            bk::GqaWindowSeg& g = gs[(size_t) i];
            const int64_t* at = kAt[(i + pass + 1) % 4];
            g.k_cache = k.p, g.v_cache = v.p, g.pos0 = pass < 0 ? 5000 + 33 * i : at[0] + i, g.min_pos = pass < 0 ? 0 : at[1];
            g.T = c.row0[(size_t) i + 1] - c.row0[(size_t) i], g.hi = g.pos0 + g.T, g.window = 2048, g.cap = cap;
        }
        return gs;
    };
    Buf<float> part(bk::gqa_decode_scratch_floats(cap, rows, NH, HD)), alone(part.n), out((size_t) T * QD);
    const mg::StqDenseMat o = r.o.dev();
    mg::StqNext next;
    next.n = 1, next.suh[0] = o.suh, next.hi = r.got.s.act_hi, next.inv = r.got.s.act_inv, next.T = T;
    const auto fused = [&](const std::vector<bk::GqaWindowSeg>& gs) {
        bk::gqa_window_attn_segs(q.p, NH, NKV, HD, gs.data(), S, part.p, cap, nullptr, st, true);
        mg::draft_merge(part.p, cap, NH, gs.data(), S, next, st);
    };
    const auto as_plain = [&](const std::vector<bk::GqaWindowSeg>& gs) {
        bk::gqa_window_attn_segs(q.p, NH, NKV, HD, gs.data(), S, alone.p, cap, out.p, st, true);
        return same_input(r.got.s, 0, o, out.get(), rows, T, r.ref.s);
    };
    bool direct = true, replayed = true;
    for (int pass = 0; pass < 4; ++pass) {
        fused(segs(-1));
        fused(segs(pass));
        direct = as_plain(segs(pass)) && direct;
    }
    ok(direct, std::string("the attention's merge after full windows, ") + c.name);
    Buf<int32_t> at((size_t) S * 2);
    const auto place = [&](const std::vector<bk::GqaWindowSeg>& gs) {
        std::vector<int32_t> p;
        for (const bk::GqaWindowSeg& g : gs) p.push_back((int32_t) g.pos0), p.push_back((int32_t) g.min_pos);
        at.put(p);
    };
    std::vector<bk::GqaWindowSeg> card = segs(-1);
    for (int i = 0; i < S; ++i) card[(size_t) i].pos_dev = at.p + 2 * i, card[(size_t) i].min_pos_dev = at.p + 2 * i + 1;
    place(card);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    need(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    {
        const bk::PdlScope chain(true, true);
        fused(card);
    }
    need(cudaStreamEndCapture(st, &graph));
    need(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int pass = -1; pass < 4; ++pass) {
        need(cudaStreamSynchronize(st));
        place(segs(-1));
        need(cudaGraphLaunch(exec, st));
        need(cudaStreamSynchronize(st));
        place(segs(pass));
        need(cudaGraphLaunch(exec, st));
        replayed = as_plain(segs(pass)) && replayed;
    }
    ok(replayed, std::string("the same in a captured pass, ") + c.name);
    need(cudaGraphExecDestroy(exec));
    need(cudaGraphDestroy(graph));
}

void turn(Rig& r, const Case& c) {
    const int rows = c.rows(), T = c.T();
    const Buf<float> x(normals((size_t) T * E, r.g));
    const std::vector<float> was = normals((size_t) T * KD, r.g);
    Buf<float> y((size_t) T * r.qkv.rows), a(was), b((size_t) T * KD);
    const mg::StqDenseMat m = r.qkv.dev();
    mg::stq_dense_gemm(m, x.p, false, y.p, m.rows, T, r.got.s, st);
    const mg::StqInner in = mg::stq_inner(m, T, r.got.s);
    mg::stq_turn(in, QD, KD, a.p, KD, rows, true, st);
    mg::stq_turn(in, QD, KD, b.p, KD, rows, false, st);
    const std::vector<float> all = y.get(), sum = a.get(), set = b.get();
    bool eq = true;
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < KD; ++i) {
            const float want = all[(size_t) t * (size_t) m.rows + QD + i], had = was[(size_t) t * KD + i];
            eq = eq && set[(size_t) t * KD + i] == want && sum[(size_t) t * KD + i] == had + want;
        }
    ok(eq, std::string("outputs as they are and added, ") + c.name);
}

// A sublayer's start against doubles: the rows normed, through the kernel projection and the convolution, then the queries',
// keys' and values' product of them.
void against_double(Rig& r) {
    constexpr int T = 16;
    const Case c{"", {0, T}};
    const std::vector<float> x = normals((size_t) T * E, r.g, 3.f), w = r.w.get(), base = r.base.get();
    const Buf<float> dx(x);
    Buf<float> ss((size_t) T * E / 128), dyn((size_t) T * LD), y((size_t) T * r.qkv.rows);
    const mg::StqDenseMat conv = r.conv.dev(), qkv = r.qkv.dev();
    {
        const bk::PdlScope chain(true);
        mg::DraftResidual s;
        s.x = dx.p, s.E = E, s.w = r.w.p, s.ss = ss.p, s.next.n = 1, s.next.suh[0] = conv.suh, s.next.hi = r.got.s.act_hi, s.next.inv = r.got.s.act_inv, s.next.T = T;
        mg::draft_residual(s, T, c.segs(), st);
        mg::stq_dense_gemm_prepped(conv, nullptr, 0, T, r.got.s, st);
        mg::DraftPreConv p;
        p.d = mg::stq_inner(conv, T, r.got.s), p.x = dx.p, p.w = r.w.p, p.ss = ss.p, p.E = E, p.eps = kEps, p.conv = {r.base.p, dyn.p, LD, kGroup};
        p.next = s.next, p.next.suh[0] = qkv.suh;
        mg::draft_pre_conv(p, T, c.segs(), st);
        mg::stq_dense_gemm_prepped(qkv, y.p, qkv.rows, T, r.got.s, st);
    }
    std::vector<float> xn((size_t) T * E), v(xn.size());
    for (int t = 0; t < T; ++t) {
        double s = 0;
        for (int i = 0; i < E; ++i) s += (double) x[(size_t) t * E + i] * x[(size_t) t * E + i];
        const double inv = 1. / std::sqrt(s / E + (double) kEps);
        for (int i = 0; i < E; ++i) xn[(size_t) t * E + i] = (float) (x[(size_t) t * E + i] * inv * w[(size_t) i]);
    }
    const std::vector<float> d = r.conv.f64(xn, T);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < E; ++i) {
            const float* k = &d[(size_t) t * LD + i / kGroup];
            double a = ((double) base[(size_t) i] + k[0]) * xn[(size_t) t * E + i];
            if (t) a += ((double) base[(size_t) E + i] + k[kGroups]) * xn[(size_t) (t - 1) * E + i];
            v[(size_t) t * E + i] = (float) a;
        }
    const std::vector<float> want = r.qkv.f64(v, T), got = y.get();
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < want.size(); ++i) e2 += std::pow((double) got[i] - want[i], 2), r2 += std::pow((double) want[i], 2);
    ok(std::sqrt(e2 / r2) < 2e-3, "norm, convolution and product against doubles, relative error " + std::to_string(std::sqrt(e2 / r2)));
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    need(cudaStreamCreate(&st));
    mg::stq_dense_prepare_device();
    {
        Rig r;
        for (const Case& c : {Case{"one block", {0, 16}}, Case{"one row", {0, 1}}, Case{"five rows", {0, 5}}, Case{"three blocks", {0, 16, 32, 48}},
                              Case{"blocks of 7, 9, 17 and 31", {0, 7, 16, 33, 64}}}) {
            residual(r, c);
            pre_conv(r, c);
            heads(r, c, false);
            heads(r, c, true);
            merge(r, c);
            turn(r, c);
        }
        against_double(r);
    }
    cudaStreamDestroy(st);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
