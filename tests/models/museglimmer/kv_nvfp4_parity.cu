// tests/models/museglimmer/kv_nvfp4_parity.cu - the NVFP4 KV cache (KvType::N4, kernels.hpp) against a CPU reference:
//  - the format: a cache cell's bytes written by attn_prep (the values' exactly, the keys' within a code step after their
//    norm), against a quantizer written from the format's definition (an E4M3 scale per 16 channels = amax / 6 to nearest,
//    E2M1 codes to nearest with ties to the even code, no tensor scale);
//  - the decode attention over an NVFP4 cache against the same cache held as fp16 (the decoded values are exact in fp16), whose
//    scores take the fp32 queries where the NVFP4 cache's take their terms; a window's rows together or alone, bit for bit;
//  - the prompt attention over an NVFP4 cache against a double reference over the decoded values: through fp16, and on the codes
//    as they are stored (AttnPrompt::coded), whose rows keep their bits in any cut of the chunk and any layout of the cells.
// Exits 77 without a GPU.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "next_input.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;

namespace {

constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
int fails = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T>
T* up(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(v.size() * sizeof(T), 16)));
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ---- the format, from its definition
const double kMag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double e4m3(uint8_t code) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3))); }
// the E4M3 byte nearest v (ties to even mantissa), searched over every positive code
uint8_t e4m3_nearest(double v) {
    int best = 1;
    for (int c = 1; c < 0x7f; ++c) {   // 0x7f is NaN
        const double d = std::fabs(e4m3((uint8_t) c) - v), b = std::fabs(e4m3((uint8_t) best) - v);
        if (d < b || (d == b && (c & 1) == 0)) best = c;
    }
    return (uint8_t) best;
}
int e2m1_nearest(double v) {   // the code of the nearest magnitude, ties to the even code, sign in bit 3
    const double a = std::fabs(v);
    int best = 0;
    for (int c = 1; c < 8; ++c) {
        const double d = std::fabs(kMag[c] - a), b = std::fabs(kMag[best] - a);
        if (d < b || (d == b && (c & 1) == 0)) best = c;
    }
    return best | (std::signbit(v) ? 8 : 0);
}
// one cell's n_kv heads of HD floats -> the cell's bytes
void quantize_cell(const float* x, uint8_t* cell) {
    std::memset(cell, 0, (size_t) mg::kv_cell_bytes(mg::KvType::N4, KV, HD));
    for (int h = 0; h < KV; ++h)
        for (int g = 0; g < HD / 16; ++g) {
            double amax = 0;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, (double) std::fabs(x[h * HD + g * 16 + i]));
            const uint8_t sb = e4m3_nearest(std::max(amax, 6.0 / 512) / 6);
            const float s = (float) e4m3(sb);
            cell[KV * HD / 2 + h * (HD / 16) + g] = sb;
            for (int i = 0; i < 16; i += 2) {
                int q[2];
                for (int j = 0; j < 2; ++j) q[j] = e2m1_nearest(std::max(-6.0f, std::min(6.0f, x[h * HD + g * 16 + i + j] / s)));
                cell[h * HD / 2 + g * 8 + i / 2] = (uint8_t) (q[0] | (q[1] << 4));
            }
        }
}
void dequantize_cell(const uint8_t* cell, float* x) {
    for (int h = 0; h < KV; ++h)
        for (int i = 0; i < HD; ++i) {
            const uint8_t b = cell[h * HD / 2 + i / 2];
            const int c = (i & 1) ? b >> 4 : b & 15;
            x[h * HD + i] = (float) ((c & 8 ? -1 : 1) * kMag[c & 7] * e4m3(cell[KV * HD / 2 + h * (HD / 16) + i / 16]));
        }
}

// The BF16 bits of `x`, which keeps their values.
std::vector<uint16_t> to_bf16(std::vector<float>& x) {
    std::vector<uint16_t> bits(x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = basalt::kernels::f32_from_bf16(bits[i] = basalt::kernels::bf16_from_f32(x[i]));
    return bits;
}

// ---- the written cells
void write_format(int rows) {
    std::mt19937 g(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD), cap = 64;
    std::vector<float> q((size_t) rows * H * HD), k((size_t) rows * KV * HD), v(k.size());
    for (float& x : q) x = nd(g);
    for (float& x : k) x = nd(g) * (g() % 5 == 0 ? 8.f : 1.f);   // some groups with outliers
    for (size_t i = 0; i < v.size(); ++i) v[i] = (i % 97 < 16 ? 0.f : nd(g)) * (i % 31 == 0 ? 40.f : 0.3f);   // zero groups, a wide range
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = r;
    float *dq = up(q), *dk = up(k), *dv = up(v), *dout = nullptr;
    int32_t* dp = up(pos);
    ck(cudaMalloc(&dout, q.size() * 4));
    std::vector<uint8_t> zero((size_t) cap * cb, 0xEE);
    uint8_t *ck_ = up(zero), *cv_ = up(zero);
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, cap));
    mg::rope_tables(HD, 0, 5e5, cap, lo.data(), hi.data());
    float *dlo = up(lo), *dhi = up(hi);
    mg::Prep p;
    p.q = dq, p.k = dk, p.v = dv, p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = dp;
    p.rope = {dlo, dhi};
    p.sh.n_head = H, p.sh.n_kv = KV, p.sh.rot = 0, p.sh.window = 0;
    p.kv_type = mg::KvType::N4;
    p.q_out = dout;
    p.kv.c[0].k = ck_, p.kv.c[0].v = cv_, p.kv.c[0].cap = cap, p.kv.c[0].cs = p.kv.c[0].vcs = cb;
    mg::attn_prep(p, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<uint8_t> kc = down(ck_, zero.size()), vc = down(cv_, zero.size());
    bool v_exact = true, k_close = true, pad_kept = true;
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<uint8_t> want((size_t) cb);
        quantize_cell(&v[(size_t) r * KV * HD], want.data());
        v_exact &= std::memcmp(want.data(), &vc[(size_t) r * cb], (size_t) cb) == 0;
        // the keys: normed per head (eps 1e-5, as the model's) then rounded to the format
        std::vector<float> kn((size_t) KV * HD), back((size_t) KV * HD);
        for (int h = 0; h < KV; ++h) {
            double ss = 0;
            for (int i = 0; i < HD; ++i) ss += (double) k[(size_t) r * KV * HD + h * HD + i] * k[(size_t) r * KV * HD + h * HD + i];
            const double inv = 1.0 / std::sqrt(ss / HD + 1e-5);
            for (int i = 0; i < HD; ++i) kn[(size_t) h * HD + i] = (float) (k[(size_t) r * KV * HD + h * HD + i] * inv);
        }
        dequantize_cell(&kc[(size_t) r * cb], back.data());
        for (int h = 0; h < KV; ++h)
            for (int gi = 0; gi < HD / 16; ++gi) {
                double amax = 0;
                for (int i = 0; i < 16; ++i) amax = std::max(amax, (double) std::fabs(kn[(size_t) h * HD + gi * 16 + i]));
                for (int i = 0; i < 16; ++i) {
                    const size_t at = (size_t) h * HD + gi * 16 + i;
                    const double e = std::fabs(back[at] - kn[at]) / std::max(amax / 6, 6.0 / 512 / 6);
                    worst = std::max(worst, e);
                    k_close &= e <= 1.6;   // half the widest code step (1 scale) and the scale's rounding
                }
            }
    }
    check(v_exact, "NVFP4 values written as the format defines them (every byte)");
    std::printf("  keys: largest error %.3f scales\n", worst);
    check(k_close, "NVFP4 keys written within a code step of their normed values");
    for (int r = rows; r < rows + 1 && r < cap; ++r) pad_kept &= kc[(size_t) r * cb] == 0xEE;
    check(pad_kept, "a cell not written is left as it was");
    for (uint8_t* c : {ck_, cv_}) ck(cudaMemset(c, 0xEE, zero.size()));
    p.q_out = nullptr;
    mg::attn_prep(p, rows, nullptr);
    check(down(ck_, zero.size()) == kc && down(cv_, zero.size()) == vc, "the same cells with no queries to prepare");
    const auto prep = [&](const void* x, const void* y, const void* z, bool bf16) {
        const size_t bytes = bf16 ? 2 : 4;
        ck(cudaMemcpy(dq, x, q.size() * bytes, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dk, y, k.size() * bytes, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dv, z, v.size() * bytes, cudaMemcpyHostToDevice));
        p.q_out = dout, p.bf16 = bf16;
        mg::attn_prep(p, rows, nullptr);
        return std::make_tuple(down(dout, q.size()), down(ck_, zero.size()), down(cv_, zero.size()));
    };
    const auto qb = to_bf16(q), kb = to_bf16(k), vb = to_bf16(v);
    check(prep(qb.data(), kb.data(), vb.data(), true) == prep(q.data(), k.data(), v.data(), false),
          "BF16 projections: the bits of their fp32 values");
    for (void* x : {(void*) dq, (void*) dk, (void*) dv, (void*) dout, (void*) dp, (void*) ck_, (void*) cv_, (void*) dlo, (void*) dhi}) cudaFree(x);
}

// ---- the decode attention over a random NVFP4 cache against the same values held as fp16
void decode(int rows, int pos0) {
    constexpr int cap = 8192;
    std::mt19937 g(5 + rows + pos0);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD);
    std::vector<uint8_t> k4((size_t) cap * cb), v4(k4.size());
    std::vector<__half> k16((size_t) cap * KV * HD), v16(k16.size());
    std::vector<float> x((size_t) KV * HD), y((size_t) KV * HD);
    for (int c = 0; c < cap; ++c) {
        for (float& t : x) t = nd(g);
        for (float& t : y) t = nd(g) * 0.7f;
        quantize_cell(x.data(), &k4[(size_t) c * cb]);
        quantize_cell(y.data(), &v4[(size_t) c * cb]);
        dequantize_cell(&k4[(size_t) c * cb], x.data());
        dequantize_cell(&v4[(size_t) c * cb], y.data());
        for (int i = 0; i < KV * HD; ++i) k16[(size_t) c * KV * HD + i] = __float2half(x[(size_t) i]), v16[(size_t) c * KV * HD + i] = __float2half(y[(size_t) i]);
    }
    std::vector<float> q((size_t) rows * H * HD), gate(q.size()), kv((size_t) rows * KV * HD, 1.f);
    for (float& t : q) t = nd(g);
    for (float& t : gate) t = nd(g) * 2.f;
    std::vector<int32_t> pos(rows), row(rows);
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r, row[r] = r;
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, 256));
    mg::rope_tables(HD, 0, 5e5, 256, lo.data(), hi.data());
    float *dq = up(q), *dg = up(gate), *dkv = up(kv), *dlo = up(lo), *dhi = up(hi), *scr = nullptr;
    int32_t *dp = up(pos), *drow = up(row);
    uint8_t *d4k = up(k4), *d4v = up(v4);
    __half *d16k = up(k16), *d16v = up(v16);
    ck(cudaMalloc(&scr, mg::attn_scratch_floats(rows, H, HD) * 4));
    uint16_t *a4 = nullptr, *a16 = nullptr, *one = nullptr;
    const size_t on = (size_t) rows * H * HD;
    ck(cudaMalloc(&a4, on * 2)), ck(cudaMalloc(&a16, on * 2)), ck(cudaMalloc(&one, on * 2));
    // the queries both ways, their keys and values to cells the attention does not read
    float *q32 = nullptr, *q4 = nullptr;
    uint8_t* cells = nullptr;
    ck(cudaMalloc(&q32, on * 4)), ck(cudaMalloc(&q4, on * 4)), ck(cudaMalloc(&cells, (size_t) rows * cb));
    mg::Prep p;
    p.q = dq, p.k = p.v = dkv, p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = drow, p.rope = {dlo, dhi};
    p.sh.n_head = H, p.sh.n_kv = KV, p.kv_type = mg::KvType::N4;
    p.kv.c[0] = {cells, cells, rows, cb, cb};
    p.q_out = q32;
    mg::attn_prep(p, rows, nullptr);
    p.q_out = q4, p.decode = true;
    mg::attn_prep(p, rows, nullptr);
    mg::Attn a;
    a.q = q4, a.pos = dp, a.gate = dg, a.ld_gate = H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV;
    a.max_keys = cap;
    a.scratch = scr;
    a.kv_type = mg::KvType::N4;
    a.kv.c[0] = {d4k, d4v, cap, cb, cb};
    a.act = a4;
    mg::attn_decode(a, rows, nullptr);
    for (int r = 0; r < rows; ++r) {   // each row alone
        mg::Attn o = a;
        o.q = q4 + (size_t) r * H * HD, o.pos = dp + r, o.gate = dg + (size_t) r * H * HD, o.act = one + (size_t) r * H * HD;
        mg::attn_decode(o, 1, nullptr);
    }
    a.kv_type = mg::KvType::F16;
    a.q = q32, a.kv.c[0] = {d16k, d16v, cap, 0, 0};
    a.act = a16;
    mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const auto h4 = down(a4, on), h16 = down(a16, on), h1 = down(one, on);
    double worst = 0, e2 = 0, r2 = 0;
    for (size_t i = 0; i < on; ++i) {
        const double u = bk::f32_from_bf16(h4[i]), v = bk::f32_from_bf16(h16[i]);
        worst = std::max(worst, std::fabs(u - v)), e2 += (u - v) * (u - v), r2 += v * v;
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-300));
    std::printf("  decode rows %d pos %d: against fp16 cells max abs %.3g, relative rms %.3g\n", rows, pos0, worst, rel);
    char what[96];
    std::snprintf(what, sizeof what, "decode NVFP4 against fp16 of the decoded values: rows %d pos %d", rows, pos0);
    check(rel < 5e-3 && worst < 3e-2, what);
    std::snprintf(what, sizeof what, "decode NVFP4 rows alone == together: rows %d pos %d", rows, pos0);
    check(h4 == h1, what);
    for (void* t : {(void*) dq, (void*) dg, (void*) dkv, (void*) dlo, (void*) dhi, (void*) scr, (void*) dp, (void*) drow, (void*) d4k, (void*) d4v,
                    (void*) d16k, (void*) d16v, (void*) a4, (void*) a16, (void*) one, (void*) q32, (void*) q4, (void*) cells})
        cudaFree(t);
}

// What attn_prompt makes of a projection's queries in a layer without rotation: a head over its rms, times `scale`.
std::vector<float> prepared(std::vector<float> x, float scale, float eps) {
    for (size_t h = 0; h < x.size(); h += HD) {
        double sum = 0;
        for (int i = 0; i < HD; ++i) sum += (double) x[h + i] * x[h + i];
        for (int i = 0; i < HD; ++i) x[h + i] = (float) (x[h + i] / std::sqrt(sum / HD + eps) * scale);
    }
    return x;
}

// The prompt attention over prepared queries `q` against a double reference over the decoded values.
void prompt_reference(int64_t pos0, int rows, const std::vector<float>& q, const std::vector<float>& gate,
                      const std::vector<float>& kd, const std::vector<float>& vd, const std::vector<float>& out, const char* label,
                      double rel_most = 2e-3, double max_most = 2e-2) {
    double max_err = 0, max_rel = 0, ref_at_max_rel = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            s.assign((size_t) (p + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = 0; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (double) __half2float(__float2half_rn(q[((size_t) r * H + h) * HD + i])) * kd[(size_t) ((j * KV + kh) * HD + i)];
                s[(size_t) j] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& t : s) l += (t = std::exp(t - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = 0; j <= p; ++j) o += s[(size_t) j] * vd[(size_t) ((j * KV + kh) * HD + i)];
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (o != 0 && e / std::fabs(o) > max_rel) max_rel = e / std::fabs(o), ref_at_max_rel = o;
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("  prompt pos0 %lld rows %d: max abs error %.3g, max rel %.3g (ref %.3g), relative rms %.3g\n",
                (long long) pos0, rows, max_err, max_rel, ref_at_max_rel, rel);
    check(rel < rel_most && max_err < max_most, label);
}

void prompt(int64_t pos0, int rows) {
    const int64_t keys = pos0 + rows, cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD);
    std::mt19937 g(77 + (unsigned) pos0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> k4((size_t) keys * cb), v4(k4.size());
    std::vector<float> kd((size_t) keys * KV * HD), vd(kd.size()), x((size_t) KV * HD);
    for (int64_t c = 0; c < keys; ++c) {
        for (float& t : x) t = nd(g);
        quantize_cell(x.data(), &k4[(size_t) c * cb]);
        dequantize_cell(&k4[(size_t) c * cb], &kd[(size_t) c * KV * HD]);
        for (float& t : x) t = nd(g);
        quantize_cell(x.data(), &v4[(size_t) c * cb]);
        dequantize_cell(&v4[(size_t) c * cb], &vd[(size_t) c * KV * HD]);
    }
    std::vector<float> q((size_t) rows * H * HD), gate(q.size());
    for (float& t : q) t = nd(g);
    for (float& t : gate) t = nd(g);
    float *dq = up(q), *dg = up(gate), *dout = nullptr;
    uint8_t *d4k = up(k4), *d4v = up(v4);
    ck(cudaMalloc(&dout, q.size() * 4));
    mg::AttnPrompt a;
    a.q = dq, a.ld_q = H * HD, a.q_scale = 0.25f, a.pos0 = pos0, a.gate = dg, a.ld_gate = H * HD, a.out = dout;
    a.sh.n_kv = KV, a.sh.n_head = H, a.sh.rot = 0, a.sh.window = 0;
    a.kv_type = mg::KvType::N4;
    a.kv.k = d4k, a.kv.v = d4v, a.kv.cap = keys, a.kv.cs = a.kv.vcs = cb;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<float> out = down(dout, q.size());
    prompt_reference(pos0, rows, prepared(q, a.q_scale, a.eps), gate, kd, vd, out, "prompt NVFP4 against the double reference");
    for (void* t : {(void*) dq, (void*) dg, (void*) dout, (void*) d4k, (void*) d4v}) cudaFree(t);
}

// The prompt attention on the stored codes: attn_prep's keys and values after cells of the format, in fp16 and coded, both against
// the double reference over the cells and attn_prep's fp32 queries, rotated; then the coded rows' bits with the chunk cut in
// two, and over cells side by side in place of a layer's among others.
void prompt_coded(int64_t pos0, int rows, const std::vector<int>& cuts) {
    const int64_t keys = pos0 + rows, cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD), stride = cb * 26;
    std::mt19937 g(501 + (unsigned) pos0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> k4((size_t) (keys * stride), 0xA5), v4(k4.size(), 0x5A);
    std::vector<float> x((size_t) KV * HD);
    const auto fill = [&](std::vector<uint8_t>& cells, int64_t c, bool even) {   // values of uneven size
        for (size_t i = 0; i < x.size(); ++i) x[i] = nd(g) * (even || i % 48 >= 16 ? 1.f : 0.05f);
        quantize_cell(x.data(), &cells[(size_t) (c * stride)]);
    };
    for (int64_t c = 0; c < pos0; ++c) fill(k4, c, true), fill(v4, c, false);
    std::vector<float> q((size_t) rows * H * HD), k((size_t) rows * KV * HD), v(k.size()), gate(q.size());
    for (std::vector<float>* t : {&q, &k, &v, &gate})
        for (float& y : *t) y = nd(g);
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = (int32_t) (pos0 + r);
    float *dq = up(q), *dk = up(k), *dv = up(v), *dg = up(gate), *q32 = nullptr, *out = nullptr;
    int32_t* dp = up(pos);
    uint8_t *ck4 = up(k4), *cv4 = up(v4);
    for (float** t : {&q32, &out}) ck(cudaMalloc(t, q.size() * 4));
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, keys));
    mg::rope_tables(HD, HD / 2, 5e5, keys, lo.data(), hi.data());
    float *dlo = up(lo), *dhi = up(hi);
    mg::Prep p;
    p.q = dq, p.k = dk, p.v = dv, p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = dp, p.rope = {dlo, dhi};
    p.q_scale = 3.87f / std::sqrt((float) HD);
    p.sh.n_head = H, p.sh.n_kv = KV, p.sh.rot = HD / 2, p.sh.window = 0, p.kv_type = mg::KvType::N4;
    p.kv.c[0].k = ck4, p.kv.c[0].v = cv4, p.kv.c[0].cap = keys, p.kv.c[0].cs = p.kv.c[0].vcs = stride;
    p.q_out = q32;
    mg::attn_prep(p, rows, nullptr);
    ck(cudaDeviceSynchronize());
    k4 = down(ck4, k4.size()), v4 = down(cv4, v4.size());
    std::vector<float> kd((size_t) (keys * KV * HD)), vd(kd.size());
    std::vector<uint8_t> kp((size_t) (keys * cb)), vp(kp.size());
    for (int64_t c = 0; c < keys; ++c) {
        std::copy_n(&k4[(size_t) (c * stride)], cb, &kp[(size_t) (c * cb)]), std::copy_n(&v4[(size_t) (c * stride)], cb, &vp[(size_t) (c * cb)]);
        dequantize_cell(&kp[(size_t) (c * cb)], &kd[(size_t) (c * KV * HD)]), dequantize_cell(&vp[(size_t) (c * cb)], &vd[(size_t) (c * KV * HD)]);
    }
    mg::AttnPrompt a;
    a.q = dq, a.ld_q = p.ldq, a.q_scale = p.q_scale, a.rope = p.rope, a.eps = p.eps;
    a.pos0 = pos0, a.gate = dg, a.ld_gate = H * HD, a.out = out, a.sh = p.sh, a.kv_type = p.kv_type, a.kv = p.kv.c[0];
    const std::vector<float> ref = down(q32, q.size());
    char what[128];
    const auto run = [&](const mg::AttnPrompt& at, int from, int n) {
        mg::AttnPrompt b = at;
        const size_t row = (size_t) from * H * HD;
        b.q += row, b.gate += row, b.out += row, b.pos0 += from;
        mg::attn_prompt(b, n, nullptr);
    };
    run(a, 0, rows);
    std::snprintf(what, sizeof what, "prompt NVFP4 through fp16 against the double reference: %d rows at %lld", rows, (long long) pos0);
    prompt_reference(pos0, rows, ref, gate, kd, vd, down(out, q.size()), what);
    a.coded = true, a.stage_bytes = mg::prompt_value_bytes(keys, HD);
    ck(cudaMalloc(&a.stage_k, a.stage_bytes)), ck(cudaMalloc(&a.stage_v, a.stage_bytes));
    run(a, 0, rows);
    const std::vector<float> whole = down(out, q.size());
    std::snprintf(what, sizeof what, "prompt NVFP4 on its codes against the double reference: %d rows at %lld", rows, (long long) pos0);
    prompt_reference(pos0, rows, ref, gate, kd, vd, whole, what, 4e-2, 0.25);
    const auto same = [&] {
        const std::vector<float> now = down(out, q.size());
        return std::memcmp(now.data(), whole.data(), whole.size() * sizeof(float)) == 0;
    };
    bool cut_ok = true;
    for (const int cut : cuts) {
        ck(cudaMemset(out, 0, q.size() * 4));
        run(a, 0, cut), run(a, cut, rows - cut);
        cut_ok &= same();
    }
    check(cut_ok, "prompt NVFP4 on its codes: a row's bits in any cut of the chunk");
    uint8_t *pk = up(kp), *pv = up(vp);
    a.kv.k = pk, a.kv.v = pv, a.kv.cs = a.kv.vcs = 0;
    ck(cudaMemset(out, 0, q.size() * 4));
    run(a, 0, rows);
    check(same(), "prompt NVFP4 on its codes: the same bits over cells side by side");
    const auto qb = to_bf16(q), gb = to_bf16(gate);
    const auto attend = [&](const void* x, const void* y, bool bf16) {
        const size_t bytes = q.size() * (bf16 ? 2 : 4);
        ck(cudaMemcpy(dq, x, bytes, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dg, y, bytes, cudaMemcpyHostToDevice));
        a.bf16 = bf16;
        mg::attn_prompt(a, rows, nullptr);
        return down(out, q.size());
    };
    for (const bool coded : {true, false}) {
        a.coded = coded;
        check(attend(qb.data(), gb.data(), true) == attend(q.data(), gate.data(), false),
              coded ? "prompt NVFP4 on its codes, BF16 queries and gates: the bits of their fp32 values"
                    : "prompt NVFP4 through fp16, BF16 queries and gates: the bits of their fp32 values");
        check(next_input_holds(a, rows, down(out, q.size())),
              coded ? "prompt NVFP4 on its codes: the rows as the next product's input" : "prompt NVFP4 through fp16: the rows as the next product's input");
    }
    for (void* t : {(void*) dq, (void*) dk, (void*) dv, (void*) dg, (void*) q32, (void*) out, (void*) dp, (void*) ck4, (void*) cv4,
                    (void*) dlo, (void*) dhi, a.stage_k, a.stage_v, (void*) pk, (void*) pv})
        cudaFree(t);
}

// Quantize one 32-element block to MXFP8 (UE8M0 scale + E4M3 codes), matching attn_prompt_fp8_swa.cu.
void quant_mxfp8_block32(const float* src, float* dst) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    if (amax == 0.f) {
        for (int i = 0; i < 32; ++i) dst[i] = 0.f;
        return;
    }
    const float ratio = amax * (1.0f / 448.0f);
    uint32_t bits = 0;
    std::memcpy(&bits, &ratio, 4);
    int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    e = std::max(-127, std::min(126, e));
    const uint32_t sb = (uint32_t) (e + 127);
    const uint32_t inv_bits = sb == 0u ? 0x7F000000u : ((254u - sb) << 23);
    float inv = 0.f, sc = 0.f;
    std::memcpy(&inv, &inv_bits, 4);
    const uint32_t sc_bits = sb == 0u ? 0x00400000u : (sb << 23);
    std::memcpy(&sc, &sc_bits, 4);
    for (int i = 0; i < 32; ++i) {
        const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(src[i] * inv, __NV_SATFINITE, __NV_E4M3);
        dst[i] = (float) (e4m3((uint8_t) c) * (double) sc);
    }
}

// Local SWA prompt attention on MXFP8 E4M3 m16n8k32 (AttnPrompt::coded with KvType::F16 and window > 0):
// verifies accuracy against double-precision E4M3 reference (exact Q/K/V quantization) and FP16 reference,
// bit-identical results across arbitrary chunk cuts (including ring wrap and non-multiple-of-64 ring capacity),
// strided vs packed rings, BF16 vs FP32 inputs, and fused STQ next-input epilogue.
void prompt_coded_swa_fp8(int window, int64_t cap, int64_t pos0, int rows, const std::vector<int>& cuts) {
    const int64_t keys = pos0 + rows, cb = mg::kv_cell_bytes(mg::KvType::F16, KV, HD), stride = cb * 19;
    std::mt19937 g(811 + (unsigned) pos0 + (unsigned) window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> k16((size_t) (cap * stride), 0xA5), v16(k16.size(), 0x5A);
    const int64_t k_first = std::max<int64_t>(0, pos0 - window + 1);
    // Fill prefix cells [k_first .. pos0) with normed-scale FP16 keys and uneven-scale FP16 values.
    for (int64_t p = k_first; p < pos0; ++p) {
        auto* kc = reinterpret_cast<__half*>(&k16[(size_t) ((p % cap) * stride)]);
        auto* vc = reinterpret_cast<__half*>(&v16[(size_t) ((p % cap) * stride)]);
        for (int i = 0; i < KV * HD; ++i) {
            kc[i] = __float2half_rn(nd(g));
            vc[i] = __float2half_rn(nd(g) * (i % 48 >= 16 ? 1.f : 0.05f));
        }
    }
    std::vector<float> q((size_t) rows * H * HD), k((size_t) rows * KV * HD), v(k.size()), gate(q.size());
    for (std::vector<float>* t : {&q, &k, &v, &gate})
        for (float& y : *t) y = nd(g);
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = (int32_t) (pos0 + r);
    float *dq = up(q), *dk = up(k), *dv = up(v), *dg = up(gate), *q32 = nullptr, *out = nullptr, *out_fp16 = nullptr;
    int32_t* dp = up(pos);
    uint8_t *dk_ring = up(k16), *cv = up(v16);
    for (float** t : {&q32, &out, &out_fp16}) ck(cudaMalloc(t, q.size() * 4));
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, keys));
    mg::rope_tables(HD, HD / 2, 5e5, keys, lo.data(), hi.data());
    float *dlo = up(lo), *dhi = up(hi);
    mg::Prep p;
    p.q = dq, p.k = dk, p.v = dv, p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = dp, p.rope = {dlo, dhi};
    p.q_scale = 3.87f / std::sqrt((float) HD);
    p.sh.n_head = H, p.sh.n_kv = KV, p.sh.rot = HD / 2, p.sh.window = window, p.kv_type = mg::KvType::F16;
    p.kv.c[0].k = dk_ring, p.kv.c[0].v = cv, p.kv.c[0].cap = cap, p.kv.c[0].cs = p.kv.c[0].vcs = stride;
    p.q_out = q32;
    mg::attn_prep(p, rows, nullptr);
    ck(cudaDeviceSynchronize());
    k16 = down(dk_ring, k16.size()), v16 = down(cv, v16.size());
    std::vector<uint8_t> kp((size_t) (cap * cb)), vp(kp.size());
    for (int64_t c = 0; c < cap; ++c) {
        std::copy_n(&k16[(size_t) (c * stride)], cb, &kp[(size_t) (c * cb)]);
        std::copy_n(&v16[(size_t) (c * stride)], cb, &vp[(size_t) (c * cb)]);
    }

    mg::AttnPrompt a;
    a.q = dq, a.ld_q = p.ldq, a.q_scale = p.q_scale, a.rope = p.rope, a.eps = p.eps;
    a.pos0 = pos0, a.gate = dg, a.ld_gate = H * HD, a.out = out_fp16, a.sh = p.sh, a.kv_type = p.kv_type, a.kv = p.kv.c[0];
    mg::attn_prompt(a, rows, nullptr);
    const std::vector<float> fp16_ref = down(out_fp16, q.size());

    a.out = out, a.coded = true;
    a.stage_bytes = mg::prompt_swa_fp8_bytes((int64_t) window + rows, HD);
    ck(cudaMalloc(&a.stage_k, a.stage_bytes)), ck(cudaMalloc(&a.stage_v, a.stage_bytes));
    const auto run = [&](const mg::AttnPrompt& at, int from, int n) {
        mg::AttnPrompt b = at;
        const size_t row = (size_t) from * H * HD;
        b.q += row, b.gate += row, b.out += row, b.pos0 += from;
        mg::attn_prompt(b, n, nullptr);
    };
    run(a, 0, rows);
    const std::vector<float> whole = down(out, q.size());
    const std::vector<float> q_ref = down(q32, q.size());

    // Double reference over the exact MXFP8-quantized Q/K and unit-scale E4M3 V values.
    const int64_t n_act = keys - k_first;
    std::vector<float> k_mx((size_t) n_act * KV * HD), v_e4((size_t) n_act * KV * HD);
    for (int64_t pos_k = k_first; pos_k < keys; ++pos_k) {
        const auto* kc = reinterpret_cast<const __half*>(&k16[(size_t) ((pos_k % cap) * stride)]);
        const auto* vc = reinterpret_cast<const __half*>(&v16[(size_t) ((pos_k % cap) * stride)]);
        for (int kh = 0; kh < KV; ++kh) {
            float kf[HD];
            for (int i = 0; i < HD; ++i) kf[i] = __half2float(kc[kh * HD + i]);
            for (int b = 0; b < HD; b += 32)
                quant_mxfp8_block32(kf + b, &k_mx[(size_t) (((pos_k - k_first) * KV + kh) * HD + b)]);
            for (int i = 0; i < HD; ++i) {
                const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(__half2float(vc[kh * HD + i]), __NV_SATFINITE, __NV_E4M3);
                v_e4[(size_t) (((pos_k - k_first) * KV + kh) * HD + i)] = (float) e4m3((uint8_t) c);
            }
        }
    }
    double e2_e4 = 0, r2_e4 = 0, max_e4 = 0;
    std::vector<double> scores;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t pr = pos0 + r, lo_k = std::max<int64_t>(0, pr - window + 1);
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            float q_mx[HD];
            for (int b = 0; b < HD; b += 32) quant_mxfp8_block32(&q_ref[((size_t) r * H + h) * HD + b], q_mx + b);
            scores.assign((size_t) (pr - lo_k + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo_k; j <= pr; ++j) {
                double d = 0;
                const float* kr = &k_mx[(size_t) (((j - k_first) * KV + kh) * HD)];
                for (int i = 0; i < HD; ++i) d += (double) q_mx[i] * (double) kr[i];
                scores[(size_t) (j - lo_k)] = d;
                mx = std::max(mx, d);
            }
            double lsum = 0;
            for (double& s : scores) lsum += (s = std::exp(s - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo_k; j <= pr; ++j)
                    o += scores[(size_t) (j - lo_k)] * (double) v_e4[(size_t) (((j - k_first) * KV + kh) * HD + i)];
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / lsum / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - whole[at]);
                max_e4 = std::max(max_e4, e), e2_e4 += e * e, r2_e4 += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel_e4 = std::sqrt(e2_e4 / std::max(r2_e4, 1e-300));
    double e2_f16 = 0, r2_f16 = 0;
    bool all_finite = true;
    for (size_t i = 0; i < whole.size(); ++i) {
        if (!std::isfinite(whole[i])) all_finite = false;
        const double e = (double) whole[i] - (double) fp16_ref[i];
        e2_f16 += e * e, r2_f16 += (double) fp16_ref[i] * (double) fp16_ref[i];
    }
    const double rel_f16 = std::sqrt(e2_f16 / std::max(r2_f16, 1e-300));
    std::printf("  prompt SWA FP8 W=%d cap=%lld pos0=%lld rows=%d: vs E4M3-ref rel=%.3g max=%.3g | vs FP16 rel=%.3g\n",
                window, (long long) cap, (long long) pos0, rows, rel_e4, max_e4, rel_f16);
    char what[160];
    std::snprintf(what, sizeof what, "prompt SWA FP8 vs E4M3 double ref & finite: W=%d pos0=%lld rows=%d", window, (long long) pos0, rows);
    check(all_finite && rel_e4 < 2.5e-2 && max_e4 < 0.15 && rel_f16 < 0.15, what);

    const auto same = [&] {
        const std::vector<float> now = down(out, q.size());
        return std::memcmp(now.data(), whole.data(), whole.size() * sizeof(float)) == 0;
    };
    bool cut_ok = true;
    for (const int cut : cuts) {
        ck(cudaMemset(out, 0, q.size() * 4));
        run(a, 0, cut), run(a, cut, rows - cut);
        cut_ok &= same();
    }
    std::snprintf(what, sizeof what, "prompt SWA FP8: bit-identical across chunk cuts (pos0=%lld rows=%d)", (long long) pos0, rows);
    check(cut_ok, what);

    uint8_t *pk = up(kp), *pv = up(vp);
    a.kv.k = pk, a.kv.v = pv, a.kv.cs = a.kv.vcs = 0;
    ck(cudaMemset(out, 0, q.size() * 4));
    run(a, 0, rows);
    check(same(), "prompt SWA FP8: bit-identical over packed vs strided ring");

    const auto qb = to_bf16(q), gb = to_bf16(gate);
    const auto attend = [&](const void* x, const void* y, bool bf16) {
        const size_t bytes = q.size() * (bf16 ? 2 : 4);
        ck(cudaMemcpy(dq, x, bytes, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dg, y, bytes, cudaMemcpyHostToDevice));
        a.bf16 = bf16;
        mg::attn_prompt(a, rows, nullptr);
        return down(out, q.size());
    };
    const auto b_out = attend(qb.data(), gb.data(), true);
    const auto f_out = attend(q.data(), gate.data(), false);
    check(b_out == f_out, "prompt SWA FP8: BF16 queries and gates match FP32 bits");
    check(next_input_holds(a, rows, f_out), "prompt SWA FP8: fused STQ next-input epilogue");

    for (void* t : {(void*) dq, (void*) dk, (void*) dv, (void*) dg, (void*) q32, (void*) out, (void*) out_fp16,
                    (void*) dp, (void*) dk_ring, (void*) cv, (void*) dlo, (void*) dhi, a.stage_k, a.stage_v, (void*) pk, (void*) pv})
        cudaFree(t);
}

// ---- prompt attention matches inline conversion bit for bit, including short prompts and strided caches
enum class Stage { Expanded, Inline, HostRaw, HostStrided };
void prompt_staged_bitwise(mg::KvType kt, const char* label, int window, int64_t cap, int64_t pos0, int64_t rows,
                           const char* kind, Stage stage, int64_t stage_cells = 0) {
    const int64_t cb = mg::kv_cell_bytes(kt, KV, HD);
    const bool raw = stage == Stage::HostRaw;
    const int64_t stride = raw ? cb : cb * 26;   // contiguous or interleaved K+V across 13 global layers
    std::mt19937 g(313 + (unsigned) kt + (unsigned) window + (unsigned) pos0);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::uniform_int_distribution<int> bd(1, 254);
    std::vector<float> q((size_t) rows * H * HD), gate(q.size());
    for (float& t : q) t = nd(g);
    for (float& t : gate) t = nd(g);
    std::vector<uint8_t> kc((size_t) cap * stride, 0xA5), vc((size_t) cap * stride, 0x5A);
    for (int64_t c = 0; c < cap; ++c) {
        uint8_t* kp = kc.data() + (size_t) c * stride;
        uint8_t* vp = vc.data() + (size_t) c * stride;
        for (int64_t i = 0; i < cb; ++i) {
            kp[i] = (uint8_t) bd(g), vp[i] = (uint8_t) bd(g);
            if (kt == mg::KvType::F8 && stage_cells && cap <= 4096) {
                // Keep the double reference away from saturated softmax scores.
                kp[i] &= 0xbf, vp[i] &= 0xbf;
            } else if (kt == mg::KvType::F8) {   // keep the E4M3 inputs finite
                if (kp[i] == 0x7f) kp[i] = 0;
                if (vp[i] == 0x7f) vp[i] = 0;
            }
        }
        if (kt == mg::KvType::I8) {
            const uint16_t sc = __half_as_ushort(__float2half(0.02f));
            auto* sk = reinterpret_cast<uint16_t*>(kp + KV * HD);
            auto* sv = reinterpret_cast<uint16_t*>(vp + KV * HD);
            for (int i = 0; i < KV * (HD / mg::kKvGroup); ++i) sk[i] = sv[i] = sc;
        } else if (kt == mg::KvType::N4) {
            uint8_t* sk = kp + KV * (HD / 2);
            uint8_t* sv = vp + KV * (HD / 2);
            for (int i = 0; i < KV * (HD / mg::kKvGroup4); ++i) sk[i] = sv[i] = 0x20;
        }
    }
    float *dq = up(q), *dg = up(gate), *dout_s = nullptr, *dout_i = nullptr;
    uint8_t *dk = up(kc), *dv = up(vc);
    ck(cudaMalloc(&dout_s, q.size() * 4));
    ck(cudaMalloc(&dout_i, q.size() * 4));
    mg::AttnPrompt a;
    a.q = dq, a.ld_q = H * HD, a.q_scale = 0.25f, a.pos0 = pos0, a.gate = dg, a.ld_gate = H * HD, a.out = dout_s;
    a.sh.n_kv = KV, a.sh.n_head = H, a.sh.rot = 0, a.sh.window = window;
    a.kv_type = kt;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap, a.kv.cs = a.kv.vcs = stride;
    const int64_t cells = std::min<int64_t>(cap, pos0 + rows);
    // Exercise the host dispatch on device allocations. A strided cache cannot take the packed copy.
    a.host_vmm = raw || stage == Stage::HostStrided;
    const size_t stage_bytes = raw ? (size_t) cells * cb : (size_t) (stage_cells ? stage_cells : cells) * KV * HD * sizeof(__half);
    const size_t state_bytes = (size_t) rows * H * 4 * 2 * sizeof(float);
    void *sk = nullptr, *sv = nullptr, *state = nullptr;
    ck(cudaMalloc(&sk, stage_bytes));
    ck(cudaMalloc(&sv, stage_bytes));
    if (stage_cells) ck(cudaMalloc(&state, state_bytes));
    // One byte short forces inline conversion, even for the packed host path.
    const auto untouched = [&](const void* plane) {
        const auto bytes = down(static_cast<const uint8_t*>(plane), stage_bytes);
        return std::all_of(bytes.begin(), bytes.end(), [](uint8_t x) { return x == 0x7f; });
    };
    ck(cudaMemset(sk, 0x7f, stage_bytes));
    ck(cudaMemset(sv, 0x7f, stage_bytes));
    a.out = dout_i, a.stage_k = sk, a.stage_v = sv, a.stage_bytes = stage_bytes - 1;
    mg::attn_prompt(a, (int) rows, nullptr);
    const bool fallback_ok = untouched(sk) && untouched(sv);
    bool state_fallback_ok = true;
    std::vector<float> state_fallback;
    if (stage_cells) {
        ck(cudaMemset(sk, 0x7f, stage_bytes));
        ck(cudaMemset(sv, 0x7f, stage_bytes));
        a.out = dout_s, a.stage_bytes = stage_bytes, a.stage_state = state, a.stage_state_bytes = state_bytes - 1;
        mg::attn_prompt(a, (int) rows, nullptr);
        state_fallback_ok = untouched(sk) && untouched(sv);
        state_fallback = down(dout_s, q.size());
    }
    // At exact capacity, check the chosen path as well as its output.
    ck(cudaMemset(sk, 0x7f, stage_bytes));
    ck(cudaMemset(sv, 0x7f, stage_bytes));
    a.out = dout_s, a.stage_bytes = stage_bytes, a.stage_state = state, a.stage_state_bytes = state_bytes;
    mg::attn_prompt(a, (int) rows, nullptr);
    uint32_t k_used = 0, v_used = 0;
    ck(cudaMemcpy(&k_used, sk, 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&v_used, sv, 4, cudaMemcpyDeviceToHost));
    ck(cudaDeviceSynchronize());
    const std::vector<float> os = down(dout_s, q.size()), oi = down(dout_i, q.size());
    const bool eq = std::memcmp(os.data(), oi.data(), q.size() * sizeof(float)) == 0;
    state_fallback_ok = state_fallback_ok &&
                        (state_fallback.empty() || std::memcmp(state_fallback.data(), oi.data(), q.size() * sizeof(float)) == 0);
    bool planes_ok = k_used != 0x7f7f7f7fu && v_used != 0x7f7f7f7fu;
    if (stage == Stage::Inline) planes_ok = untouched(sk) && untouched(sv);
    if (raw) {
        const auto copied = [&](const void* plane, const std::vector<uint8_t>& cache) {
            const auto bytes = down(static_cast<const uint8_t*>(plane), stage_bytes);
            return std::equal(bytes.begin(), bytes.end(), cache.begin());
        };
        planes_ok = copied(sk, kc) && copied(sv, vc);
    }
    char what[128];
    std::snprintf(what, sizeof what, "prompt bits, staging and fallback (%s, %s)", label, kind);
    const bool finite = std::all_of(os.begin(), os.end(), [](float x) { return std::isfinite(x); });
    check(eq && fallback_ok && state_fallback_ok && planes_ok && finite, what);
    if (stage_cells && cells <= 4096) {
        const auto decoded = [&](const std::vector<uint8_t>& cache) {
            std::vector<float> values((size_t) cells * KV * HD);
            for (int64_t c = 0; c < cells; ++c) {
                const auto* cell = cache.data() + (size_t) c * stride;
                float* dst = values.data() + (size_t) c * KV * HD;
                if (kt == mg::KvType::N4) {
                    dequantize_cell(cell, dst);
                    continue;
                }
                if (kt == mg::KvType::F8) {
                    for (int i = 0; i < KV * HD; ++i) dst[i] = (float) e4m3(cell[i]);
                    continue;
                }
                const auto* scales = reinterpret_cast<const uint16_t*>(cell + KV * HD);
                for (int i = 0; i < KV * HD; ++i) {
                    const float scale = __half2float(__ushort_as_half(scales[i / mg::kKvGroup]));
                    const int code = cell[i] < 128 ? cell[i] : cell[i] - 256;
                    dst[i] = code * scale;
                }
            }
            return values;
        };
        std::snprintf(what, sizeof what, "multi-stage %s against the double reference", label);
        prompt_reference(pos0, (int) rows, prepared(q, a.q_scale, a.eps), gate, decoded(kc), decoded(vc), os, what);
    }
    std::snprintf(what, sizeof what, "the rows as the next product's input (%s, %s)", label, kind);
    check(next_input_holds(a, (int) rows, oi), what);
    if (window == 0) {   // the chunk in two parts
        const int64_t cut = rows * 3 / 8, row_f = H * HD;
        a.stage_bytes = stage_bytes;
        mg::attn_prompt(a, (int) cut, nullptr);
        mg::AttnPrompt b = a;
        b.q = dq + cut * row_f, b.gate = dg + cut * row_f, b.out = dout_s + cut * row_f, b.pos0 = pos0 + cut;
        mg::attn_prompt(b, (int) (rows - cut), nullptr);
        ck(cudaDeviceSynchronize());
        const std::vector<float> op = down(dout_s, q.size());
        std::snprintf(what, sizeof what, "prompt in two parts == whole bitwise (%s, %s)", label, kind);
        check(std::memcmp(op.data(), oi.data(), q.size() * sizeof(float)) == 0, what);
    }
    if (stage_cells && !a.host_vmm) {
        const size_t full = (size_t) cells * KV * HD * sizeof(__half);
        ck(cudaFree(sk));
        ck(cudaFree(sv));
        ck(cudaMalloc(&sk, full));
        ck(cudaMalloc(&sv, full));
        a.stage_k = sk, a.stage_v = sv, a.stage_bytes = full;
        mg::attn_prompt(a, (int) rows, nullptr);
        const auto whole = down(dout_s, q.size());
        std::snprintf(what, sizeof what, "slabs == full planes bitwise (%s, %s)", label, kind);
        check(std::memcmp(os.data(), whole.data(), q.size() * sizeof(float)) == 0, what);
    }
    for (void* t : {(void*) dq, (void*) dg, (void*) dout_s, (void*) dout_i, (void*) dk, (void*) dv, sk, sv, state})
        if (t) cudaFree(t);
}

// ---- --bench: one global layer's staged prompt attention, a chunk of 2,048 rows
void bench(mg::KvType kt, const char* label, int64_t keys, int64_t stage_cells = 0) {
    constexpr int rows = 2048;
    const int kIter = keys > 131072 ? 5 : 20;
    const int64_t stride = mg::kv_cell_bytes(kt, KV, HD) * 26;
    const bool staged = stage_cells >= 0;
    const int64_t staged_cells = stage_cells > 0 ? stage_cells : keys;
    const size_t stage_bytes = staged ? (size_t) staged_cells * KV * HD * sizeof(__half) : 0;
    const size_t state_bytes = (size_t) rows * H * 4 * 2 * sizeof(float);
    const std::vector<float> x((size_t) rows * H * HD, 0.1f);
    float *dq = up(x), *dg = up(x), *out = nullptr;
    void *k = nullptr, *v = nullptr, *sk = nullptr, *sv = nullptr, *state = nullptr;
    ck(cudaMalloc(&out, x.size() * 4));
    for (void** t : {&k, &v}) ck(cudaMalloc(t, (size_t) (keys * stride))), ck(cudaMemset(*t, 0, (size_t) (keys * stride)));
    if (staged)
        for (void** t : {&sk, &sv}) ck(cudaMalloc(t, stage_bytes));
    if (stage_cells > 0) ck(cudaMalloc(&state, state_bytes));
    mg::AttnPrompt a;
    a.q = dq, a.ld_q = H * HD, a.q_scale = 0.1f, a.pos0 = keys - rows, a.gate = dg, a.ld_gate = H * HD, a.out = out;
    a.sh.n_kv = KV, a.sh.n_head = H, a.sh.rot = 0, a.sh.window = 0;
    a.kv_type = kt;
    a.kv.k = k, a.kv.v = v, a.kv.cap = keys, a.kv.cs = a.kv.vcs = stride;
    a.stage_k = sk, a.stage_v = sv, a.stage_bytes = stage_bytes;
    a.stage_state = state, a.stage_state_bytes = state_bytes;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i) mg::attn_prompt(a, rows, nullptr);
    ck(cudaEventRecord(e0));
    for (int i = 0; i < kIter; ++i) mg::attn_prompt(a, rows, nullptr);
    ck(cudaEventRecord(e1));
    ck(cudaEventSynchronize(e1));
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1));
    const double us = ms * 1000.0 / kIter, flop = 4.0 * rows * H * HD * ((double) keys - rows / 2);   // scores and values
    if (staged)
        std::printf("  bench %s, %lld keys, %s (%lld cells): %.1f us a call, %.1f TFLOP/s\n", label, (long long) keys,
                    stage_cells ? "bounded" : "full", (long long) staged_cells, us, flop / us * 1e-6);
    else
        std::printf("  bench %s, %lld keys, inline: %.1f us a call, %.1f TFLOP/s\n", label, (long long) keys, us,
                    flop / us * 1e-6);
    ck(cudaEventDestroy(e0));
    ck(cudaEventDestroy(e1));
    for (void* t : {(void*) dq, (void*) dg, (void*) out, k, v, sk, sv, state})
        if (t) cudaFree(t);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    for (int rows : {1, 7, 40}) write_format(rows);
    for (int rows : {1, 3, 8, 9, 16})
        for (int pos0 : {0, 40, 700, 2047, 5000}) decode(rows, pos0);
    prompt(0, 200);
    prompt(2048, 300);
    prompt(3000, 777);
    prompt_coded(0, 200, {1, 63, 64, 65, 199});
    prompt_coded(37, 5, {1, 3});
    prompt_coded(2048, 300, {27, 64, 150});
    prompt_coded(4001, 777, {1, 95, 640, 776});
    prompt_coded_swa_fp8(2048, 4128, 0, 200, {1, 31, 63, 64, 65, 199});
    prompt_coded_swa_fp8(2048, 4128, 37, 5, {1, 3});
    prompt_coded_swa_fp8(2048, 4128, 3000, 300, {27, 64, 150});
    prompt_coded_swa_fp8(2048, 4128, 4093, 99, {1, 35, 64, 98});
    prompt_coded_swa_fp8(1024, 3456, 3400, 128, {17, 56, 64, 127});
    struct Case { mg::KvType kt; const char* label; };
    for (const Case c : {Case{mg::KvType::I8, "int8"}, Case{mg::KvType::N4, "nvfp4"}, Case{mg::KvType::F8, "fp8"}}) {
        prompt_staged_bitwise(c.kt, c.label, 0, 4096 + 256, 4096, 256, "global strided", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 0, 6144, 4096, 2048, "global, a whole chunk", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 4093, 99, "short ring wrap", Stage::Inline);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 0, 129, "short ring partial tile", Stage::Inline);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 4093, 128, "expanded ring wrap", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 3971, 128, "expanded ring partial tile", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 0, 161, 97, 64, "short global", Stage::Inline);
        prompt_staged_bitwise(c.kt, c.label, 0, 161, 97, 64, "short packed host", Stage::HostRaw);
        prompt_staged_bitwise(c.kt, c.label, 0, 4096, 3968, 128, "global, small planes", Stage::Expanded, 256);
        prompt_staged_bitwise(c.kt, c.label, 0, 106496, 106367, 129, "global, exact fit", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 0, 106625, 106496, 129, "global, second slab", Stage::Expanded, 106496);
        prompt_staged_bitwise(c.kt, c.label, 0, 213121, 212992, 129, "global, third slab", Stage::Expanded, 106496);
        if (argc > 1 && std::string(argv[1]) == "--bench-slabs") {
            for (const int64_t keys : {106496, 131072, 524288}) {
                bench(c.kt, c.label, keys, -1);
                bench(c.kt, c.label, keys);
                bench(c.kt, c.label, keys, 106496);
            }
        }
    }
    prompt_staged_bitwise(mg::KvType::N4, "nvfp4", 0, 20480, 18432, 2048, "global, 16K L2 slabs", Stage::Expanded, 16384);
    if (argc > 1 && std::string(argv[1]) == "--bench-slabs") {
        for (const int64_t keys : {65536, 98304, 131072}) {
            bench(mg::KvType::N4, "nvfp4 inline", keys, -1);
            bench(mg::KvType::N4, "nvfp4 16K slabs", keys, 16384);
        }
    }
    prompt_staged_bitwise(mg::KvType::I8, "int8", 0, 161, 97, 64, "strided host, 32-cell slabs", Stage::HostStrided, 32);
    prompt_staged_bitwise(mg::KvType::I8, "int8", 0, 1071, 944, 127, "strided host, partial block", Stage::HostStrided, 256);
    prompt_staged_bitwise(mg::KvType::I8, "int8", 0, 106513, 104465, 2048, "global, partial last stage", Stage::Expanded, 106496);
    if (argc > 1 && std::string(argv[1]) == "--bench")
        for (const int64_t keys : {16384, 65536, 131072}) bench(mg::KvType::I8, "int8", keys), bench(mg::KvType::N4, "nvfp4", keys);
    std::printf(fails ? "museglimmer nvfp4 kv parity: %d FAILED\n" : "museglimmer nvfp4 kv parity: ok\n", fails);
    return fails ? 1 : 0;
}
