// tests/models/museglimmer/attn_decode_parity.cpp - decode attention parity across F16, F8, I8 and N4 caches: plain
// windows, branching draft trees (aligned and unaligned boundaries, ring wrap, w0 = 0, and 64K global context), and
// multi-segment batched windows (including strided pooled cells). Verifies exact bit-for-bit equality against running
// each row alone (rows = 1) and of a tree's row against a plain window over the row's own path, emits deterministic
// per-case 64-bit FNV-1a output hashes for cross-revision checks, and checks numerical accuracy (max abs, relative RMS, and
// max pointwise relative error with a 1e-2 denominator floor, 1e-1 over N4 cells, whose queries are rounded to a sum of
// NVFP4 terms) against a double-precision CPU reference. Exits 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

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
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

struct CacheHost {
    mg::KvType type = mg::KvType::F16;
    int64_t cap = 0, stride = 0;
    int n_kv = 2;
    std::vector<uint8_t> k, v;
    std::vector<float> kf_deq, vf_deq;   // exact fp16-dequantized values [cap][n_kv][HD]
};

void encode_cell(const float* src, int n_kv, mg::KvType type, uint8_t* dst, float* deq) {
    constexpr int HD = mg::kHeadDim;
    if (type == mg::KvType::F16) {
        __half* out = reinterpret_cast<__half*>(dst);
        for (int i = 0; i < n_kv * HD; ++i) {
            const __half h = __float2half_rn(src[i]);
            out[i] = h;
            deq[i] = __half2float(h);
        }
        return;
    }
    if (type == mg::KvType::F8) {
        for (int i = 0; i < n_kv * HD; ++i) {
            const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(src[i], __NV_SATFINITE, __NV_E4M3);
            dst[i] = (uint8_t) c;
            deq[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3)));
        }
        return;
    }
    if (type == mg::KvType::N4) {
        static constexpr float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        uint8_t* sc = dst + (size_t) n_kv * (HD / 2);
        for (int h = 0; h < n_kv; ++h) {
            for (int g = 0; g < HD / mg::kKvGroup4; ++g) {
                float amax = 0.f;
                for (int i = 0; i < mg::kKvGroup4; ++i)
                    amax = std::max(amax, std::fabs(src[h * HD + g * mg::kKvGroup4 + i]));
                const __nv_fp8_storage_t sb =
                    __nv_cvt_float_to_fp8(std::max(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
                sc[h * (HD / mg::kKvGroup4) + g] = (uint8_t) sb;
                const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                const float inv = sd > 0.f ? 1.0f / sd : 0.f;
                for (int i = 0; i < mg::kKvGroup4; i += 2) {
                    uint8_t nib[2] = {};
                    for (int k = 0; k < 2; ++k) {
                        const float v = std::max(-6.f, std::min(6.f, src[h * HD + g * mg::kKvGroup4 + i + k] * inv));
                        const float a = std::fabs(v);
                        int best = 0;
                        for (int c = 1; c < 8; ++c) {
                            const float dc = std::fabs(kE2M1[c] - a), db = std::fabs(kE2M1[best] - a);
                            if (dc < db || (dc == db && (c & 1) == 0)) best = c;
                        }
                        nib[k] = (uint8_t) (best | (std::signbit(v) ? 8 : 0));
                        deq[h * HD + g * mg::kKvGroup4 + i + k] = (std::signbit(v) ? -1.f : 1.f) * kE2M1[best] * sd;
                    }
                    dst[h * (HD / 2) + g * (mg::kKvGroup4 / 2) + i / 2] = (uint8_t) (nib[0] | (nib[1] << 4));
                }
            }
        }
        return;
    }
    __half* sc = reinterpret_cast<__half*>(dst + (size_t) n_kv * HD);
    for (int h = 0; h < n_kv; ++h) {
        for (int g = 0; g < HD / mg::kKvGroup; ++g) {
            float amax = 0.f;
            for (int i = 0; i < mg::kKvGroup; ++i) amax = std::max(amax, std::fabs(src[h * HD + g * mg::kKvGroup + i]));
            const __half sh = __float2half_rn(amax / 127.0f);
            sc[h * (HD / mg::kKvGroup) + g] = sh;
            const float sd = __half2float(sh);
            const float inv = sd > 0.f ? 1.0f / sd : 0.f;
            for (int i = 0; i < mg::kKvGroup; ++i) {
                const int idx = h * HD + g * mg::kKvGroup + i;
                const int q = std::max(-127, std::min(127, (int) std::nearbyintf(src[idx] * inv)));
                dst[idx] = (uint8_t) (int8_t) q;
                deq[idx] = __half2float(__float2half_rn((float) q * sd));
            }
        }
    }
}

CacheHost make_cache(mg::KvType type, int64_t cap, int64_t stride_bytes, uint32_t seed) {
    constexpr int KV = 2, HD = mg::kHeadDim;
    CacheHost c;
    c.type = type;
    c.cap = cap;
    c.n_kv = KV;
    const int64_t cb = mg::kv_cell_bytes(type, KV, HD);
    c.stride = stride_bytes > 0 ? stride_bytes : cb;
    c.k.assign((size_t) cap * (size_t) c.stride, 0);
    c.v.assign((size_t) cap * (size_t) c.stride, 0);
    c.kf_deq.resize((size_t) cap * KV * HD);
    c.vf_deq.resize((size_t) cap * KV * HD);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> tmp((size_t) KV * HD);
    for (int64_t p = 0; p < cap; ++p) {
        for (float& x : tmp) x = nd(rng);
        encode_cell(tmp.data(), KV, type, c.k.data() + (size_t) p * (size_t) c.stride, &c.kf_deq[(size_t) p * KV * HD]);
        for (float& x : tmp) x = nd(rng);
        encode_cell(tmp.data(), KV, type, c.v.data() + (size_t) p * (size_t) c.stride, &c.vf_deq[(size_t) p * KV * HD]);
    }
    return c;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint64_t fnv1a64(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

// Double-precision CPU reference for row r over its cache (and optional tree table).
void cpu_ref_row(const CacheHost& ch, int window, const float* q_row, const float* g_row, int pos, const int32_t* tt,
                 std::vector<float>& out_f32) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    out_f32.resize((size_t) H * HD);
    const int64_t lo = window > 0 ? std::max<int64_t>(0, (int64_t) pos - window + 1) : 0;
    const int64_t n = (int64_t) pos - lo + 1;
    std::vector<double> scores((size_t) n);
    for (int h = 0; h < H; ++h) {
        const int kh = h / G;
        const float* qr = q_row + (size_t) h * HD;
        double mx = -1e300;
        for (int64_t j = 0; j < n; ++j) {
            const int64_t key = lo + j;
            const int64_t cell = mg::tree_cell(tt, key) % ch.cap;
            const float* kr = &ch.kf_deq[((size_t) cell * KV + (size_t) kh) * HD];
            double dot = 0.0;
            for (int i = 0; i < HD; ++i) dot += (double) qr[i] * (double) kr[i];
            scores[(size_t) j] = dot;
            mx = std::max(mx, dot);
        }
        double denom = 0.0;
        for (double& s : scores) denom += (s = std::exp(s - mx));
        for (int i = 0; i < HD; ++i) {
            double acc = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                const int64_t key = lo + j;
                const int64_t cell = mg::tree_cell(tt, key) % ch.cap;
                acc += scores[(size_t) j] * (double) ch.vf_deq[((size_t) cell * KV + (size_t) kh) * HD + i];
            }
            const size_t at = (size_t) h * HD + i;
            const double val = acc / denom / (1.0 + std::exp(-(double) g_row[at]));
            out_f32[at] = (float) val;
        }
    }
}

// The rows' queries as attn_prep leaves them: fp32 in `ref`, and on the device in the form attn_decode reads over a cache of
// `type` and `window`.
float* prepared_queries(const std::vector<float>& raw, mg::KvType type, int window, int rows, std::vector<float>& ref) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, 256)), kv((size_t) rows * KV * HD, 1.f);
    std::vector<int32_t> pos((size_t) rows);
    for (int r = 0; r < rows; ++r) pos[(size_t) r] = r;
    mg::rope_tables(HD, 0, 5e5, 256, lo.data(), hi.data());
    const auto up = [](const auto& v) {
        void* d = nullptr;
        ck(cudaMalloc(&d, v.size() * sizeof(v[0])));
        ck(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice));
        return d;
    };
    void *dr = up(raw), *dkv = up(kv), *dp = up(pos), *dlo = up(lo), *dhi = up(hi), *cells = nullptr;
    float *f32 = nullptr, *out = nullptr;
    const int64_t cb = mg::kv_cell_bytes(type, KV, HD);
    ck(cudaMalloc(&cells, (size_t) (rows * cb)));
    ck(cudaMalloc(&f32, raw.size() * 4));
    ck(cudaMalloc(&out, raw.size() * 4));
    mg::Prep p;
    p.q = static_cast<float*>(dr), p.k = p.v = static_cast<float*>(dkv);
    p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = static_cast<int32_t*>(dp);
    p.q_scale = 0.25f, p.rope = {static_cast<float*>(dlo), static_cast<float*>(dhi)};
    p.sh.n_head = H, p.sh.n_kv = KV, p.sh.window = window, p.kv_type = type;
    p.kv.c[0] = {cells, cells, rows, cb, cb};
    p.q_out = f32;
    mg::attn_prep(p, rows, nullptr);
    p.q_out = out, p.decode = true;
    mg::attn_prep(p, rows, nullptr);
    ref.resize(raw.size());
    ck(cudaMemcpy(ref.data(), f32, ref.size() * 4, cudaMemcpyDeviceToHost));
    for (void* d : {dr, dkv, dp, dlo, dhi, cells, (void*) f32}) cudaFree(d);
    return out;
}

struct CaseSpec {
    const char* name;
    mg::KvType kv_type;
    int window;
    int64_t cap;
    int64_t stride;
    std::vector<int> seg_lens;
    std::vector<int32_t> pos;
    bool is_tree;
    int64_t tree_w0;
    std::vector<int> tree_parent;
    bool check_cpu;
    bool reversed = false;   // the tree's nodes in the window's cells last to first
};

void run_case(const CaseSpec& cs, uint32_t seed) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    const int rows = (int) cs.pos.size();
    const int nseg = (int) cs.seg_lens.size();
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD);
    for (float& x : q) x = nd(rng);
    for (float& x : gate) x = nd(rng) * 4.f;

    std::vector<CacheHost> hosts((size_t) nseg);
    std::vector<void*> d_k((size_t) nseg, nullptr), d_v((size_t) nseg, nullptr);
    for (int s = 0; s < nseg; ++s) {
        hosts[(size_t) s] = make_cache(cs.kv_type, cs.cap, cs.stride, seed + 100u * (uint32_t) (s + 1));
        ck(cudaMalloc(&d_k[(size_t) s], hosts[(size_t) s].k.size()));
        ck(cudaMalloc(&d_v[(size_t) s], hosts[(size_t) s].v.size()));
        ck(cudaMemcpy(d_k[(size_t) s], hosts[(size_t) s].k.data(), hosts[(size_t) s].k.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_v[(size_t) s], hosts[(size_t) s].v.data(), hosts[(size_t) s].v.size(), cudaMemcpyHostToDevice));
    }

    std::vector<int32_t> tree_h;
    int32_t* d_tree = nullptr;
    if (cs.is_tree) {
        tree_h.assign((size_t) rows * mg::kTreeSlots, -999999);
        std::vector<int> dep((size_t) rows, 0);
        for (int t = 1; t < rows; ++t) dep[(size_t) t] = dep[(size_t) cs.tree_parent[(size_t) t]] + 1;
        for (int t = 0; t < rows; ++t) {
            int32_t* row = &tree_h[(size_t) t * mg::kTreeSlots];
            row[0] = (int32_t) cs.tree_w0;
            for (int u = t; u >= 0; u = cs.tree_parent[(size_t) u]) row[1 + dep[(size_t) u]] = (int32_t) (cs.tree_w0 + (cs.reversed ? rows - 1 - u : u));
        }
        ck(cudaMalloc(&d_tree, tree_h.size() * 4));
        ck(cudaMemcpy(d_tree, tree_h.data(), tree_h.size() * 4, cudaMemcpyHostToDevice));
    }

    std::vector<float> raw = q;
    float *dq = prepared_queries(raw, cs.kv_type, cs.window, rows, q), *dg = nullptr, *dscr = nullptr;
    int32_t* dpos = nullptr;
    uint16_t* dact = nullptr;
    const size_t scr_bytes = mg::attn_scratch_floats(rows, H, HD) * 4;
    const size_t act_bytes = (size_t) rows * H * HD * 2;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dpos, (size_t) rows * 4));
    ck(cudaMalloc(&dscr, scr_bytes));
    ck(cudaMalloc(&dact, act_bytes));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dpos, cs.pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice));

    int64_t max_pos = 0;
    for (int32_t p : cs.pos) max_pos = std::max<int64_t>(max_pos, p);
    const int64_t max_keys = cs.window > 0 ? (int64_t) cs.window : (max_pos + 1);

    mg::Attn a;
    a.q = dq, a.pos = dpos, a.gate = dg, a.ld_gate = (int64_t) H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = HD, a.sh.rot = 0, a.sh.window = cs.window;
    a.kv_type = cs.kv_type;
    a.max_keys = max_keys;
    a.scratch = dscr;
    a.act = dact;
    a.tree = d_tree;
    const int64_t kv_cs = (cs.stride > 0 || cs.kv_type == mg::KvType::I8 || cs.kv_type == mg::KvType::N4) ? hosts[0].stride : 0;
    if (nseg > 1) {
        a.kv.at.n = nseg;
        int cur = 0;
        for (int s = 0; s < nseg; ++s) {
            a.kv.at.row0[s] = cur;
            cur += cs.seg_lens[(size_t) s];
            a.kv.c[s] = {d_k[(size_t) s], d_v[(size_t) s], cs.cap, kv_cs, kv_cs};
        }
        a.kv.at.row0[nseg] = cur;
    } else {
        a.kv.at.n = 0;
        a.kv.c[0] = {d_k[0], d_v[0], cs.cap, kv_cs, kv_cs};
    }

    // Poison scratch and output with 0xFF (BF16 -NaN) before each launch so stale or unwritten elements always fail.
    ck(cudaMemset(dscr, 0xFF, scr_bytes));
    ck(cudaMemset(dact, 0xFF, act_bytes));
    mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<uint16_t> got((size_t) rows * H * HD);
    ck(cudaMemcpy(got.data(), dact, got.size() * 2, cudaMemcpyDeviceToHost));

    // Bitwise reference: run every single row alone with rows = 1 (RG = 1) into freshly poisoned buffers.
    ck(cudaMemset(dscr, 0xFF, scr_bytes));
    ck(cudaMemset(dact, 0xFF, act_bytes));
    std::vector<uint16_t> solo((size_t) rows * H * HD);
    for (int r = 0; r < rows; ++r) {
        int seg = 0, acc = 0;
        for (int s = 0; s < nseg; ++s) {
            if (r < acc + cs.seg_lens[(size_t) s]) { seg = s; break; }
            acc += cs.seg_lens[(size_t) s];
        }
        mg::Attn one = a;
        one.q = dq + (size_t) r * H * HD;
        one.pos = dpos + r;
        one.gate = dg + (size_t) r * H * HD;
        one.act = dact + (size_t) r * H * HD;
        one.tree = d_tree ? d_tree + (size_t) r * mg::kTreeSlots : nullptr;
        one.kv.at.n = 0;
        one.kv.c[0] = {d_k[(size_t) seg], d_v[(size_t) seg], cs.cap, kv_cs, kv_cs};
        mg::attn_decode(one, 1, nullptr);
    }
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(solo.data(), dact, solo.size() * 2, cudaMemcpyDeviceToHost));

    const uint64_t out_hash = fnv1a64(got.data(), got.size() * sizeof(uint16_t));
    int bit_diffs = 0;
    int nonfinite = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != solo[i]) ++bit_diffs;
        if (!std::isfinite(bf16_to_f32(got[i])) || !std::isfinite(bf16_to_f32(solo[i]))) ++nonfinite;
    }

    // A tree's row against a plain window's: the cells of its path copied to their own positions, no key table.
    int path_diffs = 0;
    for (int r = 0; cs.is_tree && r < rows; ++r) {
        const CacheHost& ch = hosts[0];
        const size_t cb = (size_t) mg::kv_cell_bytes(cs.kv_type, KV, HD);
        const int depth = (int) (cs.pos[(size_t) r] - cs.tree_w0);
        const auto put = [&](bool path) {
            for (int j = 0; j <= depth; ++j) {
                const size_t to = (size_t) ((cs.tree_w0 + j) % ch.cap) * (size_t) ch.stride;
                const size_t from = path ? (size_t) (tree_h[(size_t) r * mg::kTreeSlots + 1 + (size_t) j] % ch.cap) * (size_t) ch.stride : to;
                ck(cudaMemcpy(static_cast<uint8_t*>(d_k[0]) + to, ch.k.data() + from, cb, cudaMemcpyHostToDevice));
                ck(cudaMemcpy(static_cast<uint8_t*>(d_v[0]) + to, ch.v.data() + from, cb, cudaMemcpyHostToDevice));
            }
        };
        put(true);
        mg::Attn one = a;
        one.q = dq + (size_t) r * H * HD, one.pos = dpos + r, one.gate = dg + (size_t) r * H * HD, one.tree = nullptr;
        mg::attn_decode(one, 1, nullptr);
        ck(cudaDeviceSynchronize());
        std::vector<uint16_t> path((size_t) H * HD);
        ck(cudaMemcpy(path.data(), dact, path.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < path.size(); ++i)
            if (path[i] != got[(size_t) r * H * HD + i]) ++path_diffs;
        put(false);
    }

    const double kRelFloor = cs.kv_type == mg::KvType::N4 ? 1e-1 : 1e-2;
    double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    if (cs.check_cpu) {
        std::vector<float> ref_row;
        for (int r = 0; r < rows; r += std::max(1, rows / 4)) {
            int seg = 0, acc = 0;
            for (int s = 0; s < nseg; ++s) {
                if (r < acc + cs.seg_lens[(size_t) s]) { seg = s; break; }
                acc += cs.seg_lens[(size_t) s];
            }
            const int32_t* tt = cs.is_tree ? &tree_h[(size_t) r * mg::kTreeSlots] : nullptr;
            cpu_ref_row(hosts[(size_t) seg], cs.window, &q[(size_t) r * H * HD], &gate[(size_t) r * H * HD], cs.pos[(size_t) r], tt, ref_row);
            for (size_t i = 0; i < ref_row.size(); ++i) {
                const double gval = (double) bf16_to_f32(got[(size_t) r * H * HD + i]);
                const double rval = (double) ref_row[i];
                const double e = std::fabs(gval - rval);
                max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, e / std::max(std::fabs(rval), kRelFloor));
                sum_sq += e * e;
                ref_sq += rval * rval;
            }
        }
    }
    const double rms_rel = cs.check_cpu ? std::sqrt(sum_sq / std::max(ref_sq, 1e-300)) : 0.0;
    const bool ok = bit_diffs == 0 && nonfinite == 0 && path_diffs == 0 && (!cs.check_cpu || (rms_rel < 5e-3 && max_abs < 3e-2 && max_rel < 2e-2));
    if (cs.check_cpu) {
        std::printf("%s %-48s | fnv=%016llx | bit_diffs=%d nonfinite=%d path_diffs=%d | cpu_max=%.3g cpu_rms_rel=%.3g cpu_max_rel=%.3g (floor=%g)\n",
                    ok ? "ok  " : "FAIL", cs.name, (unsigned long long) out_hash, bit_diffs, nonfinite, path_diffs, max_abs, rms_rel, max_rel, kRelFloor);
    } else {
        std::printf("%s %-48s | fnv=%016llx | bit_diffs=%d nonfinite=%d path_diffs=%d | cpu=skipped\n",
                    ok ? "ok  " : "FAIL", cs.name, (unsigned long long) out_hash, bit_diffs, nonfinite, path_diffs);
    }
    if (!ok) ++g_failures;

    ck(cudaFree(dq));
    ck(cudaFree(dg));
    ck(cudaFree(dpos));
    ck(cudaFree(dscr));
    ck(cudaFree(dact));
    if (d_tree) ck(cudaFree(d_tree));
    for (int s = 0; s < nseg; ++s) {
        ck(cudaFree(d_k[(size_t) s]));
        ck(cudaFree(d_v[(size_t) s]));
    }
}

// Build a realistic branching DFlash-2 tree of N <= 16 nodes at w0.
void fill_tree(CaseSpec& cs, int N, int64_t w0) {
    cs.is_tree = true;
    cs.tree_w0 = w0;
    cs.seg_lens = {N};
    // Mixed deep chain + multi-branch bush at depths 1, 2, 3
    const int base_par[16] = {-1, 0, 1, 2, 0, 1, 4, 2, 3, 5, 6, 7, 0, 4, 8, 9};
    cs.tree_parent.assign(base_par, base_par + N);
    cs.pos.resize((size_t) N);
    std::vector<int> dep((size_t) N, 0);
    for (int t = 1; t < N; ++t) dep[(size_t) t] = dep[(size_t) cs.tree_parent[(size_t) t]] + 1;
    for (int t = 0; t < N; ++t) cs.pos[(size_t) t] = (int32_t) (w0 + dep[(size_t) t]);
}

void bench_decode(const char* label, mg::KvType kt, int window, int64_t ctx, int rows) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    const int64_t cb = mg::kv_cell_bytes(kt, KV, HD);
    const int64_t cap = window > 0 ? 4128 : (ctx + rows + 64);
    float *dq = nullptr, *dg = nullptr, *dscr = nullptr;
    int32_t* dpos = nullptr;
    uint16_t* dact = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    ck(cudaMalloc(&dq, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMalloc(&dg, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMalloc(&dpos, (size_t) rows * sizeof(int32_t)));
    ck(cudaMalloc(&dscr, mg::attn_scratch_floats(rows, H, HD) * sizeof(float)));
    ck(cudaMalloc(&dact, (size_t) rows * H * HD * sizeof(uint16_t)));
    ck(cudaMalloc(&dk, (size_t) cap * (size_t) cb));
    ck(cudaMalloc(&dv, (size_t) cap * (size_t) cb));
    ck(cudaMemset(dq, 0, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMemset(dg, 0, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMemset(dk, 0, (size_t) cap * (size_t) cb));
    ck(cudaMemset(dv, 0, (size_t) cap * (size_t) cb));
    std::vector<int32_t> pos((size_t) rows);
    for (int r = 0; r < rows; ++r) pos[(size_t) r] = (int32_t) (ctx - rows + r);
    ck(cudaMemcpy(dpos, pos.data(), (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    mg::Attn a;
    a.q = dq, a.pos = dpos, a.gate = dg, a.ld_gate = (int64_t) H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = HD, a.sh.rot = window > 0 ? 64 : 0, a.sh.window = window;
    a.kv_type = kt;
    a.max_keys = window > 0 ? window : ctx;
    a.scratch = dscr, a.act = dact;
    a.kv.c[0] = {dk, dv, cap, cb, cb};
    for (int i = 0; i < 10; ++i) mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));
    constexpr int kIters = 100;
    ck(cudaEventRecord(e0));
    for (int i = 0; i < kIters; ++i) mg::attn_decode(a, rows, nullptr);
    ck(cudaEventRecord(e1));
    ck(cudaEventSynchronize(e1));
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1));
    const double us = (double) ms * 1000.0 / kIters;
    const int64_t active_keys = window > 0 ? std::min<int64_t>(ctx, window) : ctx;
    const double bytes = 2.0 * (double) active_keys * (double) cb + (double) rows * H * HD * (4.0 + 4.0 + 2.0);
    std::printf("bench %-34s: %7.2f us | %7.1f GB/s\n", label, us, bytes / (us * 1e3));
    ck(cudaEventDestroy(e0));
    ck(cudaEventDestroy(e1));
    ck(cudaFree(dq));
    ck(cudaFree(dg));
    ck(cudaFree(dpos));
    ck(cudaFree(dscr));
    ck(cudaFree(dact));
    ck(cudaFree(dk));
    ck(cudaFree(dv));
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    bool fast = false;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    if (do_bench) {
        for (mg::KvType kt : {mg::KvType::N4, mg::KvType::I8, mg::KvType::F8, mg::KvType::F16}) {
            const char* kn = mg::kv_name(kt);
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "%s SWA 2K r=1 (RG=1)", kn);
            bench_decode(lbl, kt, 2048, 3000, 1);
            std::snprintf(lbl, sizeof lbl, "%s GLB 16K r=1 (RG=1)", kn);
            bench_decode(lbl, kt, 0, 16384, 1);
            std::snprintf(lbl, sizeof lbl, "%s GLB 64K r=1 (RG=1)", kn);
            bench_decode(lbl, kt, 0, 65536, 1);
            std::snprintf(lbl, sizeof lbl, "%s GLB 64K r=16 (RG=16)", kn);
            bench_decode(lbl, kt, 0, 65536, 16);
            std::snprintf(lbl, sizeof lbl, "%s GLB 128K r=16 (RG=16)", kn);
            bench_decode(lbl, kt, 0, 131072, 16);
            std::snprintf(lbl, sizeof lbl, "%s GLB 128K r=32 (RG=16)", kn);
            bench_decode(lbl, kt, 0, 131072, 32);
        }
        return 0;
    }

    uint32_t seed = 1000;
    for (mg::KvType kt : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) {
        const char* kn = mg::kv_name(kt);
        const bool window_layers = mg::layer_kv(kt, true) == kt;   // this format is held by the window layers too
        // 1. Plain chain windows: rows = 3 (RG=4 partial), 4 (RG=4), 16 (RG=4 SWA and RG=8 global)
        if (window_layers) {
            CaseSpec c{"", kt, 2048, 4128, 0, {16}, {}, false, 0, {}, true};
            std::string nm = std::string("chain SWA 16r ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(3000 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {16}, {}, false, 0, {}, true};
            std::string nm = std::string("chain GLB 16r (5K, RG=16) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(4980 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {32}, {}, false, 0, {}, true};
            std::string nm = std::string("chain GLB 32r (5K, RG=16) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 32; ++r) c.pos.push_back(4960 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {16, 6}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 2-seg 16+6 partial (5K, RG=16) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(4920 + r);
            for (int r = 0; r < 6; ++r) c.pos.push_back(3100 + r);
            run_case(c, seed++);
        }
        if (window_layers) {
            CaseSpec c{"", kt, 2048, 4128, 0, {32}, {}, false, 0, {}, true};
            std::string nm = std::string("chain SWA 32r (RG=16) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 32; ++r) c.pos.push_back(3000 + r);
            run_case(c, seed++);
        }
        if (window_layers) {
            CaseSpec c{"", kt, 2048, 4128, 0, {16, 16}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 2-seg 16+16 SWA (RG=16) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(4115 + r);
            for (int r = 0; r < 16; ++r) c.pos.push_back(2500 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 600, 0, {3}, {}, false, 0, {}, true};
            std::string nm = std::string("chain GLB 3r partial ") + kn;
            c.name = nm.c_str();
            c.pos = {500, 501, 502};
            run_case(c, seed++);
        }
        // 2. Branching trees: w0=0 (no prefix), w0=5 (partial tile), w0=16 (aligned), SWA ring wrap, GLB 5K unaligned
        {
            CaseSpec c{"", kt, 0, 64, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB w0=0 16r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, 0);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 64, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB w0=5 12r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 12, 5);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 64, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB w0=16 8r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 8, 16);
            run_case(c, seed++);
        }
        if (window_layers) {
            CaseSpec c{"", kt, 2048, 4128, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree SWA ring-wrap w0=4120 16r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, 4120);
            run_case(c, seed++);
            nm = std::string("tree SWA ring-wrap w0=4120 16r reversed cells ") + kn;
            c.name = nm.c_str(), c.reversed = true;
            run_case(c, seed++);
        }
        if (window_layers) {   // a last chunk of one key: a block's keys all in the ring's next turn, a cell of its tree in this one
            CaseSpec c{"", kt, 1025, 1056, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree SWA 1025 ring-wrap w0=2111 16r reversed cells ") + kn;
            c.name = nm.c_str(), c.reversed = true;
            fill_tree(c, 16, 2111);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB unaligned w0=4900 16r (RG=8) ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, 4900);
            run_case(c, seed++);
        }
        for (const int64_t w0 : {63, 64, 120, 1151, 4863}) {   // the window's tiles against a tile's and a chunk's ends
            CaseSpec c{"", kt, 0, 5000, 0, {}, {}, true, 0, {}, true};
            std::string nm = "tree GLB w0=" + std::to_string(w0) + " 16r " + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, w0);
            run_case(c, seed++);
            if (w0 != 120) continue;
            nm += " reversed cells";
            c.name = nm.c_str(), c.reversed = true;
            run_case(c, seed++);
        }
        // 3. Multi-segment batched windows (unaligned segs 5+7+4, multi-group split 10+6, 1-row-per-seg, strided pooled cs)
        {
            const int64_t strided = mg::kv_cell_bytes(kt, 2, mg::kHeadDim) + 64;
            CaseSpec c{"", kt, 0, 5000, strided, {5, 7, 4}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 3-seg 5+7+4 strided (RG=8) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 5; ++r) c.pos.push_back(4900 + r);
            for (int r = 0; r < 7; ++r) c.pos.push_back(120 + r);
            for (int r = 0; r < 4; ++r) c.pos.push_back(4200 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {10, 6}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 2-seg 10+6 split (RG=8) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 10; ++r) c.pos.push_back(4920 + r);
            for (int r = 0; r < 6; ++r) c.pos.push_back(3100 + r);
            run_case(c, seed++);
        }
        if (window_layers) {
            CaseSpec c{"", kt, 2048, 4128, 0, {10, 6}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 2-seg 10+6 SWA split (RG=4) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 10; ++r) c.pos.push_back(4122 + r);
            for (int r = 0; r < 6; ++r) c.pos.push_back(2500 + r);
            run_case(c, seed++);
        }
        if (window_layers) {
            CaseSpec c{"", kt, 2048, 4128, 0, {1, 1, 1, 1, 1, 1, 1, 1}, {10, 500, 2050, 3000, 4127, 77, 1500, 2500}, false, 0, {}, true};
            std::string nm = std::string("batch 8-seg 1r-each SWA (RG=1) ") + kn;
            c.name = nm.c_str();
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 256, 0, {1, 1, 1, 1, 1, 1}, {10, 20, 40, 55, 64, 130}, false, 0, {}, true};
            std::string nm = std::string("batch 6-seg 1r-each GLB 1..9t (RG=1) ") + kn;
            c.name = nm.c_str();
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {1}, {4980}, false, 0, {}, true};
            std::string nm = std::string("solo 1r GLB 5K (RG=1) ") + kn;
            c.name = nm.c_str();
            run_case(c, seed++);
        }
    }
    // 4. Production 64K global tree tests (aligned and unaligned across I8, F16, and N4)
    if (!fast) {
        CaseSpec c{"tree GLB 64K aligned w0=65536 16r int8", mg::KvType::I8, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c, 16, 65536);
        run_case(c, seed++);
        CaseSpec c2{"tree GLB 64K unaligned w0=65540 16r int8", mg::KvType::I8, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c2, 16, 65540);
        run_case(c2, seed++);
        CaseSpec c3{"tree GLB 64K unaligned w0=65540 16r fp16", mg::KvType::F16, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c3, 16, 65540);
        run_case(c3, seed++);
        CaseSpec c4{"tree GLB 64K unaligned w0=65540 16r nvfp4", mg::KvType::N4, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c4, 16, 65540);
        run_case(c4, seed++);
    }

    // 5. Extreme FP16 V magnitude regression test: 64 equal-score keys with V=8192 must stay finite (4096 after sigmoid(0)).
    for (const int window : {0, 2048}) {
        constexpr int H = 32, KV = 2, HD = mg::kHeadDim, kRows = 16, kCap = 64;
        const int64_t cb = mg::kv_cell_bytes(mg::KvType::F16, KV, HD);
        std::vector<float> q((size_t) kRows * H * HD, 0.f), gate((size_t) kRows * H * HD, 0.f);
        std::vector<uint16_t> k_h((size_t) kCap * KV * HD, 0u);
        const uint16_t v8192 = __half_as_ushort(__float2half(8192.f));
        std::vector<uint16_t> v_h((size_t) kCap * KV * HD, v8192);
        std::vector<int32_t> pos(kRows);
        for (int r = 0; r < kRows; ++r) pos[(size_t) r] = 48 + r;
        float *dq = nullptr, *dg = nullptr, *dscr = nullptr;
        void *dk = nullptr, *dv = nullptr;
        int32_t* dpos = nullptr;
        uint16_t* dact = nullptr;
        ck(cudaMalloc(&dq, q.size() * 4));
        ck(cudaMalloc(&dg, gate.size() * 4));
        ck(cudaMalloc(&dk, k_h.size() * 2));
        ck(cudaMalloc(&dv, v_h.size() * 2));
        ck(cudaMalloc(&dpos, pos.size() * 4));
        ck(cudaMalloc(&dscr, mg::attn_scratch_floats(kRows, H, HD) * 4));
        ck(cudaMalloc(&dact, (size_t) kRows * H * HD * 2));
        ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dk, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dv, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
        mg::Attn d{};
        d.q = dq, d.gate = dg, d.ld_gate = H * HD, d.pos = dpos;
        d.sh.n_head = H, d.sh.n_kv = KV, d.sh.hd = HD, d.sh.rot = 0, d.sh.window = window;
        d.kv_type = mg::KvType::F16;
        d.kv.at.n = 0;
        d.kv.c[0] = {dk, dv, kCap, cb, cb};
        d.max_keys = kCap;
        d.scratch = dscr;
        d.act = dact;
        mg::attn_decode(d, kRows, nullptr);
        ck(cudaDeviceSynchronize());
        std::vector<uint16_t> out((size_t) kRows * H * HD);
        ck(cudaMemcpy(out.data(), dact, out.size() * 2, cudaMemcpyDeviceToHost));
        bool ok = true;
        double max_err = 0.0;
        for (uint16_t bits : out) {
            const float val = bf16_to_f32(bits);
            if (!std::isfinite(val)) ok = false;
            else max_err = std::max(max_err, std::fabs((double) val - 4096.0));
        }
        if (max_err > 32.0) ok = false;
        std::printf("%s %-48s | max_err=%.2f\n", ok ? "ok  " : "FAIL",
                    window ? "fp16 window extreme V=8192 equal scores" : "fp16 extreme V=8192 equal scores (no PV overflow)", max_err);
        if (!ok) ++g_failures;
        for (void* p : {(void*) dq, (void*) dg, dk, dv, (void*) dpos, (void*) dscr, (void*) dact}) cudaFree(p);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
