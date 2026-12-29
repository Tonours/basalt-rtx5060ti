// tests/models/museglimmer/head_screen_test.cu - the screened head (head_screen.hpp) on synthetic heads: the one-bit copy
// against a double reference of its definition, the kept tokens against a reference of the rule, the exact scores bit for
// bit and against doubles, the picks, the draws from the lists against sample_tokens on whole rows, rows alone against
// rows together, and both calls in a captured graph.
#include "basalt/models/museglimmer/head_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;
namespace nv4 = basalt::kernels::nvfp4p;

namespace {

constexpr int K = 6656, kSlices = 26, kStored = 20;
constexpr int kColumn[kSlices] = {45, 21, 46, 34, 56, 11, 44, 10, 49, 39, 63, 35, 57, 6, 55, 52, 23, 17, 15, 18, 1, 2, 4, 8, 16, 32};
constexpr float kMult = 0.196f, kSoftcap = 20.0f;
constexpr float kInf = std::numeric_limits<float>::infinity();

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}
void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    }
    double uniform() { return (double) (next() >> 11) * 0x1p-53; }
    double normal() { return std::sqrt(-2.0 * std::log(1.0 - uniform())) * std::cos(6.283185307179586 * uniform()); }
};

float e2m1(int c) {
    constexpr float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return c & 8 ? -v[c & 7] : v[c & 7];
}
float ue4m3(uint8_t b) { return b >> 3 ? std::ldexp(1.0f + (float) (b & 7) / 8.0f, (b >> 3) - 7) : std::ldexp((float) (b & 7) / 8.0f, -6); }

struct Head {
    int V, V_pad;
    float gscale = 0.0173f;
    std::vector<uint8_t> planes;
    Head(int v, int pad, Rng& rng) : V(v), V_pad(pad), planes(nv4::bytes(pad, K)) {   // rows that lean the same way
        std::vector<uint64_t> lean(K / 16);
        for (uint64_t& w : lean) w = rng.next();
        uint64_t* codes = reinterpret_cast<uint64_t*>(planes.data());
        for (size_t r = 0, at = 0; r < (size_t) pad; ++r)
            for (int g = 0; g < K / 16; ++g, ++at) {
                const uint64_t w = rng.next();
                codes[at] = w ^ ((w ^ lean[(size_t) g]) & rng.next() & rng.next());
            }
        for (size_t i = nv4::scale_offset(pad, K); i < planes.size(); ++i) planes[i] = (uint8_t) (40 + (rng.next() >> 40) % 25);
    }
    float scale(int64_t t, int g) const { return ue4m3(planes[nv4::scale_offset(V_pad, K) + (size_t) nv4::scale_index(t, g, K)]); }
    float code(int64_t t, int k) const { return e2m1(planes[(size_t) t * (K / 2) + (size_t) (k / 2)] >> 4 * (k & 1) & 15); }
    std::vector<double> row(int64_t t) const {   // less the matrix's scale
        std::vector<double> w(K);
        for (int k = 0; k < K; ++k) w[(size_t) k] = (double) code(t, k) * scale(t, k / 16);
        return w;
    }
    // The product as the engine defines it: 128 threads' sums over their groups, warps by butterfly, then the four warps.
    float product(int64_t t, const float* x) const {
        float acc[128] = {};
        for (int g = 0; g < K / 16; ++g) {
            float s = 0.f;
            for (int k = g * 16; k < g * 16 + 16; ++k) s = std::fma(code(t, k), x[k], s);
            acc[g & 127] = std::fma(s, scale(t, g), acc[g & 127]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            float to[128];
            for (int i = 0; i < 128; ++i) to[i] = acc[i] + acc[i ^ o];
            std::copy(to, to + 128, acc);
        }
        return (acc[0] + acc[32] + acc[64] + acc[96]) * gscale;
    }
};

void turn(std::vector<double>& v) {   // an orthonormal Hadamard of each 128
    for (int b = 0; b < K; b += 128) {
        double* p = v.data() + b;
        for (int h = 1; h < 128; h *= 2)
            for (int i = 0; i < 128; ++i)
                if (!(i & h)) {
                    const double a = p[i], c = p[i + h];
                    p[i] = a + c, p[i + h] = a - c;
                }
        for (int i = 0; i < 128; ++i) p[i] /= std::sqrt(128.0);
    }
}

// A row's inputs: noise and some tokens' directions, each weaker than the one before; `kind` 1 noise alone, 2 one token's own
// row, 3 zeros.
std::vector<float> input(const Head& h, int kind, Rng& rng) {
    std::vector<double> x(K, 0.0);
    if (kind == 3) return std::vector<float>(K, 0.0f);
    if (kind != 2)
        for (double& v : x) v = rng.normal() / std::sqrt((double) K);
    for (int j = 0; j < (kind == 0 ? 60 : kind == 2 ? 1 : 0); ++j) {
        const std::vector<double> w = h.row((int64_t) (rng.next() >> 20) % h.V_pad);
        double n = 0.0;
        for (double v : w) n += v * v;
        const double a = 0.3 * std::exp(-j / 15.0) / std::sqrt(n);
        for (int k = 0; k < K; ++k) x[(size_t) k] += a * w[(size_t) k];
    }
    std::vector<float> f(K);
    for (int k = 0; k < K; ++k) f[(size_t) k] = __bfloat162float(__float2bfloat16((float) (37.0 * x[(size_t) k])));
    return f;
}

struct Copy {   // the one-bit copy, read back
    std::vector<uint32_t> codes;
    std::vector<float> scales;
    // word (t, hi) of a slice: bit 8 b + s is the sign of input 32 s + 16 hi + 4 t + b
    void words(int64_t tok, uint32_t (&w)[kSlices][8]) const {
        for (int q = kStored; q < kSlices; ++q) std::fill_n(w[q], 8, 0u);
        for (int q = 0; q < kStored; ++q)
            for (int j = 0; j < 8; ++j) {
                w[q][j] = codes[(((size_t) (tok / 16) * kStored + q) * 32 + (tok & 7) * 4 + (j & 3)) * 4 + (j >> 2) * 2 + (tok >> 3 & 1)];
                for (int p = 0; p < kSlices - kStored; ++p)
                    if (kColumn[q] >> p & 1) w[kStored + p][j] ^= w[q][j];
            }
    }
};

// Tokens of the copy against its definition: the signs reach the most a codeword can over the turned, centred row, and the
// scale is that sum in units of the mean one.
void check_copy(const Head& h, const Copy& c, const std::vector<int64_t>& toks) {
    std::vector<double> mean(K, 0.0);
    for (int64_t t = 0; t < h.V_pad; ++t)
        for (int g = 0; g < K / 16; ++g) {
            const double s = h.scale(t, g);
            for (int k = g * 16; k < g * 16 + 16; ++k) mean[(size_t) k] += s * h.code(t, k);
        }
    double worst = 0.0, ratio = 0.0, spread = 0.0, unit = 0.0;
    for (const int64_t t : toks) {
        std::vector<double> v = h.row(t);
        for (int k = 0; k < K; ++k) v[(size_t) k] -= mean[(size_t) k] / h.V_pad;
        turn(v);
        uint32_t w[kSlices][8];
        c.words(t, w);
        double got = 0.0, most = 0.0;
        for (int r = 0; r < 256; ++r) {
            const int s = r / 32, j = r / 4 % 8, b = r % 4;
            for (int q = 0; q < kSlices; ++q) got += (w[q][j] >> (8 * b + s) & 1 ? 1.0 : -1.0) * v[(size_t) (r + 256 * q)];
            std::vector<double> best(64, -1e30);
            best[0] = 0.0;
            for (int q = 0; q < kSlices; ++q) {
                std::vector<double> to(64);
                const double x = v[(size_t) (r + 256 * q)];
                for (int m = 0; m < 64; ++m) to[(size_t) m] = std::max(best[(size_t) m] - x, best[(size_t) (m ^ kColumn[q])] + x);
                best = to;
            }
            most += best[0];
        }
        worst = std::max(worst, std::fabs(got / most - 1.0));
        const double u = c.scales[(size_t) t] / most;
        if (unit == 0.0) unit = u;
        spread = std::max(spread, std::fabs(u / unit - 1.0));
    }
    for (int t = 0; t < h.V_pad; ++t) ratio += c.scales[(size_t) t];
    char msg[200];
    std::snprintf(msg, sizeof msg, "copy of %d rows: %zu tokens' signs within %.1e of the best codewords', scales within %.1e, mean %.6f", h.V_pad,
                  toks.size(), worst, spread, ratio / h.V_pad);
    check(worst < 1e-6 && spread < 1e-5 && std::fabs(ratio / h.V_pad - 1.0) < 1e-5, msg);
}

// Every token's screened score of a row, from the copy's own signs.
std::vector<double> screened(const Head& h, const Copy& c, const std::vector<float>& x) {
    std::vector<double> v(x.begin(), x.end()), z((size_t) h.V);
    turn(v);
    double top = 0.0, len = 0.0, sum = 0.0;
    for (double a : v) top = std::max(top, std::fabs(a));
    for (double& a : v) a = top > 0.0 ? std::nearbyint(a * 127.0 / top) : 0.0, len += a * a, sum += a;
    std::vector<int32_t> tab((size_t) kSlices * 32 * 256, 0);   // [slice][word][byte][its value]
    for (int q = 0; q < kSlices; ++q)
        for (int j = 0; j < 8; ++j)
            for (int b = 0; b < 4; ++b)
                for (int m = 0; m < 256; ++m)
                    for (int s = 0; s < 8; ++s)
                        if (m >> s & 1) tab[(size_t) (((q * 8 + j) * 4 + b) * 256 + m)] += (int32_t) v[(size_t) (256 * q + 32 * s + 4 * j + b)];
    for (int64_t t = 0; t < h.V; ++t) {
        uint32_t w[kSlices][8];
        c.words(t, w);
        int32_t dot = 0;
        for (int q = 0; q < kSlices; ++q)
            for (int j = 0; j < 8; ++j)
                for (int b = 0; b < 4; ++b) dot += tab[(size_t) (((q * 8 + j) * 4 + b) * 256 + (w[q][j] >> 8 * b & 255))];
        z[(size_t) t] = len > 0.0 ? (2.0 * dot - sum) * c.scales[(size_t) t] / std::sqrt(len) : 0.0;
    }
    return z;
}

using List = std::vector<std::pair<int32_t, float>>;   // by token
bool same(const std::vector<List>& a, const std::vector<List>& b) {
    if (a.size() != b.size()) return false;
    for (size_t r = 0; r < a.size(); ++r)
        if (a[r].size() != b[r].size() || std::memcmp(a[r].data(), b[r].data(), a[r].size() * sizeof(a[r][0])) != 0) return false;
    return true;
}

void run_case(int V, int V_pad, int rows, int referenced, bool whole_copy) {
    Rng rng{0x9e3779b97f4a7c15ull + (uint64_t) V * 31 + (uint64_t) rows};
    const Head h(V, V_pad, rng);
    std::vector<std::vector<float>> x;
    std::vector<__nv_bfloat16> packed;
    std::vector<int> kind;
    for (int r = 0; r < rows; ++r) {
        kind.push_back(r % 8 == 3 ? 1 : r % 8 == 5 ? 2 : r % 16 == 6 ? 3 : 0);
        x.push_back(input(h, kind.back(), rng));
        for (float v : x.back()) packed.push_back(__float2bfloat16(v));
    }
    char msg[256];
    std::printf("-- V %d of %d, %d rows\n", V, V_pad, rows);

    cudaStream_t st = nullptr;
    cu(cudaStreamCreate(&st), "stream");
    std::vector<void*> bufs;
    const auto dev = [&](size_t bytes) {
        void* p = nullptr;
        cu(cudaMalloc(&p, bytes), "malloc");
        cu(cudaMemset(p, 0xa5, bytes), "fill");   // nothing may count on what a buffer holds
        bufs.push_back(p);
        return p;
    };
    void *planes = dev(h.planes.size()), *gs = dev(4), *dx = dev(packed.size() * 2), *copy = dev(mg::nvfp4_head_screen_bytes(V_pad));
    void *scratch = dev(mg::nvfp4_head_screen_scratch_bytes()), *hits = dev(mg::nvfp4_head_screen_hits_bytes(V_pad));
    const mg::HeadCandidates cand = mg::nvfp4_head_candidates(dev(mg::nvfp4_head_candidates_bytes(rows)), rows);
    int32_t* pick = static_cast<int32_t*>(dev((size_t) rows * 4));
    float* lp = static_cast<float*>(dev((size_t) rows * bk::kLogprobStride * 4));
    cu(cudaMemcpy(planes, h.planes.data(), h.planes.size(), cudaMemcpyHostToDevice), "planes");
    cu(cudaMemcpy(gs, &h.gscale, 4, cudaMemcpyHostToDevice), "scale");
    cu(cudaMemcpy(dx, packed.data(), packed.size() * 2, cudaMemcpyHostToDevice), "rows");
    const float* gscale = static_cast<const float*>(gs);
    const auto at = [&](int r) { return static_cast<const uint16_t*>(dx) + (size_t) r * K; };

    mg::Nvfp4HeadScreen screen;
    mg::nvfp4_head_screen_pack(planes, V_pad, copy, screen, st);
    Copy c;
    c.codes.resize((size_t) V_pad * kStored * 8);
    c.scales.resize((size_t) V_pad);
    cu(cudaMemcpy(c.codes.data(), screen.codes, c.codes.size() * 4, cudaMemcpyDeviceToHost), "copy back");
    cu(cudaMemcpy(c.scales.data(), screen.scales, c.scales.size() * 4, cudaMemcpyDeviceToHost), "copy back");
    std::vector<int64_t> toks;
    for (int64_t t = 0; t < V_pad; t += whole_copy ? 3 : V_pad / 64 + 1) toks.push_back(t);
    check_copy(h, c, toks);

    const auto lists = [&](int n) {
        std::vector<int32_t> id((size_t) n * mg::kHeadCandidates), len((size_t) n);
        std::vector<float> v(id.size());
        cu(cudaStreamSynchronize(st), "sync");
        cu(cudaMemcpy(id.data(), cand.ids, id.size() * 4, cudaMemcpyDeviceToHost), "ids");
        cu(cudaMemcpy(v.data(), cand.logits, v.size() * 4, cudaMemcpyDeviceToHost), "logits");
        cu(cudaMemcpy(len.data(), cand.n, len.size() * 4, cudaMemcpyDeviceToHost), "lengths");
        std::vector<List> out((size_t) n);
        for (int r = 0; r < n; ++r) {
            for (int i = 0; i < len[(size_t) r]; ++i) out[(size_t) r].push_back({id[(size_t) r * mg::kHeadCandidates + i], v[(size_t) r * mg::kHeadCandidates + i]});
            std::sort(out[(size_t) r].begin(), out[(size_t) r].end());
        }
        return out;
    };
    const auto verify = [&](const uint16_t* xr, int n, float mult, float cap, int32_t* greedy) {
        bk::PdlScope pdl(true, true);
        mg::nvfp4_head_screen_verify(screen, planes, gscale, xr, n, V, mult, cap, cand, scratch, hits, st, greedy);
    };
    const auto drafter = [&](const uint16_t* xr, int n) {
        bk::PdlScope pdl(true, true);
        mg::nvfp4_head_screen_logprobs(screen, planes, gscale, xr, n, V, 16, lp, scratch, hits, st);
    };
    const auto pairs = [&](int n) {
        std::vector<float> all((size_t) n * bk::kLogprobStride), out;
        cu(cudaStreamSynchronize(st), "sync");
        cu(cudaMemcpy(all.data(), lp, all.size() * 4, cudaMemcpyDeviceToHost), "pairs");
        for (int r = 0; r < n; ++r) out.insert(out.end(), all.begin() + (size_t) r * bk::kLogprobStride + 2, all.begin() + (size_t) r * bk::kLogprobStride + 34);
        return out;
    };

    // The products themselves (no multiplier, no softcap): the kept tokens and their bits.
    verify(at(0), rows, 1.0f, 0.0f, nullptr);
    const std::vector<List> raw = lists(rows);
    size_t kept = 0, bits = 0, strays = 0;
    for (int r = 0; r < rows; ++r)
        for (size_t i = 0; i < raw[(size_t) r].size(); ++i) {
            const auto [t, v] = raw[(size_t) r][i];
            ++kept;
            if (t < 0 || t >= V || (i > 0 && t == raw[(size_t) r][i - 1].first)) { ++strays; continue; }
            const float want = h.product(t, x[(size_t) r].data());
            bits += std::memcmp(&want, &v, 4) != 0;
        }
    std::snprintf(msg, sizeof msg, "%zu tokens kept in %d rows: %zu out of the vocabulary or twice, %zu products with other bits", kept, rows, strays, bits);
    check(strays == 0 && bits == 0, msg);

    // Which tokens: those over a cut that lies kHeadReach under the best one or at the kHeadLeast-th best, the lower of the
    // two, but not under the floor that a quarter more than the list's length of unrelated tokens would reach, and higher
    // where the next bin (1/16) would overfill the list.
    double floor = 0.0;
    while (0.5 * V * std::erfc(floor / std::sqrt(2.0)) > 1.25 * mg::kHeadCandidates) floor += 1e-4;
    size_t mixed = 0, off = 0;
    for (int r = 0; r < std::min(rows, referenced); ++r) {
        const std::vector<double> z = screened(h, c, x[(size_t) r]);
        std::vector<char> in((size_t) V, 0);
        for (const auto& e : raw[(size_t) r]) in[(size_t) e.first] = 1;
        double best = -1e9, low = 1e9, high = -1e9;
        for (int t = 0; t < V; ++t) {
            best = std::max(best, z[(size_t) t]);
            if (in[(size_t) t]) low = std::min(low, z[(size_t) t]);
            else high = std::max(high, z[(size_t) t]);
        }
        size_t next = 0;   // left out, in the highest such bin
        for (int t = 0; t < V; ++t) next += !in[(size_t) t] && z[(size_t) t] > floor + std::floor((high - floor) * 16.0) / 16.0 - 1e-3;
        const size_t n = raw[(size_t) r].size();
        std::vector<double> order(z.begin(), z.begin() + V);
        const int least = std::min(V, mg::kHeadLeast) - 1;
        std::nth_element(order.begin(), order.begin() + least, order.end(), std::greater<>());
        const double cut = std::max(floor, std::min(best - mg::kHeadReach, order[(size_t) least]));
        std::printf("     row %d kind %d: best score %.2f, %zu kept down to %.2f, the best left out %.2f (%zu in its bin)\n", r, kind[(size_t) r],
                    best, n, low, high, next);
        if (kind[(size_t) r] == 3) { mixed += n != 0; continue; }
        mixed += high > low + 1e-3;
        off += n > (size_t) mg::kHeadCandidates || low < cut - 0.07 || (high > cut + 0.07 && n + next <= (size_t) mg::kHeadCandidates && kind[(size_t) r] != 2);
    }
    std::snprintf(msg, sizeof msg, "the kept sets of %d rows: %zu not a cut in the screened scores, %zu cut elsewhere than the rule", std::min(rows, referenced), mixed, off);
    check(mixed == 0 && off == 0, msg);

    // The verify step's logits against doubles, its greedy picks against the exact best token.
    verify(at(0), rows, kMult, kSoftcap, pick);
    const std::vector<List> got = lists(rows);
    std::vector<int32_t> greedy((size_t) rows);
    cu(cudaMemcpy(greedy.data(), pick, greedy.size() * 4, cudaMemcpyDeviceToHost), "picks");
    double worst = 0.0;
    int wrong = 0;
    for (int r = 0; r < rows; ++r) {
        int32_t best = 0;
        float bv = -kInf;
        for (const auto& [t, v] : got[(size_t) r]) {
            double y = 0.0;
            if (r < 8 || V < 10000) {
                for (int k = 0; k < K; ++k) y += (double) h.code(t, k) * h.scale(t, k / 16) * x[(size_t) r][(size_t) k];
                worst = std::max(worst, std::fabs(kSoftcap * std::tanh(y * h.gscale * kMult / kSoftcap) - v));
            }
            if (v > bv) bv = v, best = t;
        }
        if (V < 10000 && (kind[(size_t) r] == 0 || kind[(size_t) r] == 2)) {   // over the whole vocabulary
            double top = -1e30;
            for (int t = 0; t < V; ++t) {
                double y = 0.0;
                for (int k = 0; k < K; ++k) y += (double) h.code(t, k) * h.scale(t, k / 16) * x[(size_t) r][(size_t) k];
                if (y > top) top = y, best = t;
            }
        }
        wrong += greedy[(size_t) r] != best;
    }
    std::snprintf(msg, sizeof msg, "verify logits within %.2e of the double reference, %d of %d greedy picks not the best token", worst, wrong, rows);
    check(worst < 2e-5 && wrong == 0, msg);

    // The drafter's sixteen: the best of the same products, best first, a tie by the lower id, then (-1, -inf).
    drafter(at(0), rows);
    const std::vector<float> best16 = pairs(rows);
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        List order = raw[(size_t) r];
        std::sort(order.begin(), order.end(), [](auto a, auto b) { return a.second > b.second || (a.second == b.second && a.first < b.first); });
        order.resize(std::max(order.size(), (size_t) 16), {-1, -kInf});
        for (int i = 0; i < 16; ++i) bad += std::memcmp(&order[(size_t) i], best16.data() + (size_t) r * 32 + 2 * i, 8) != 0;
    }
    std::snprintf(msg, sizeof msg, "the drafter's pairs: %d of %d are not the row's best products in order", bad, 16 * rows);
    check(bad == 0, msg);

    // Draws from the lists against sample_tokens on whole rows, -inf where no token was kept.
    {
        std::vector<float> full((size_t) rows * V, -kInf);
        for (int r = 0; r < rows; ++r)
            for (const auto& [t, v] : got[(size_t) r]) full[(size_t) r * V + t] = v;
        float* dl = static_cast<float*>(dev(full.size() * 4));
        int32_t* other = static_cast<int32_t*>(dev((size_t) rows * 4));
        cu(cudaMemcpy(dl, full.data(), full.size() * 4, cudaMemcpyHostToDevice), "whole rows");
        verify(at(0), rows, kMult, kSoftcap, nullptr);
        int draws = 0, differ = 0;
        for (const int k : {64, 20, 40, 1})
            for (const float temp : {0.6f, 1.0f, 2.5f})
                for (int s = 0; s < 40; ++s) {
                    bk::SamplerParams p;
                    p.top_k = k, p.temperature = temp, p.top_p = s % 2 ? 0.95f : 1.0f, p.min_p = s % 5 == 4 ? 0.02f : 0.0f;
                    p.seed = 11 + (uint64_t) s, p.counter = (uint64_t) s * 100;
                    bk::sample_tokens(dl, rows, V, nullptr, 0, p, other, st);
                    bk::sample_lists(cand.ids, cand.logits, cand.n, mg::kHeadCandidates, rows, V, p, pick, st);
                    cu(cudaStreamSynchronize(st), "sync");
                    std::vector<int32_t> a((size_t) rows), b((size_t) rows);
                    cu(cudaMemcpy(a.data(), other, a.size() * 4, cudaMemcpyDeviceToHost), "draws");
                    cu(cudaMemcpy(b.data(), pick, b.size() * 4, cudaMemcpyDeviceToHost), "draws");
                    for (int r = 0; r < rows; ++r) ++draws, differ += a[(size_t) r] != b[(size_t) r];
                }
        std::snprintf(msg, sizeof msg, "%d draws from the lists: %d not sample_tokens'", draws, differ);
        check(differ == 0, msg);
    }

    // Each row alone.
    int alone = 0;
    for (int r = 0; r < rows; ++r) {
        verify(at(r), 1, kMult, kSoftcap, nullptr);
        alone += !same(lists(1), {got[(size_t) r]});
        drafter(at(r), 1);
        alone += std::memcmp(pairs(1).data(), best16.data() + (size_t) r * 32, 32 * 4) != 0;
    }
    std::snprintf(msg, sizeof msg, "%d of %d rows alone give other bits", alone, 2 * rows);
    check(alone == 0, msg);

    // In a captured graph, more than once.
    const auto replay = [&](const std::function<void()>& call, const std::function<bool()>& ok, const char* what) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        call();
        cu(cudaStreamEndCapture(st, &graph), "capture");
        cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        bool good = true;
        for (int i = 0; i < 3; ++i) {
            cu(cudaMemsetAsync(cand.ids, 0xff, mg::nvfp4_head_candidates_bytes(rows), st), "clear");
            cu(cudaMemsetAsync(lp, 0xff, (size_t) rows * bk::kLogprobStride * 4, st), "clear");
            cu(cudaGraphLaunch(exec, st), "launch");
            good &= ok();
        }
        check(good, what);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    };
    replay([&] { verify(at(0), rows, kMult, kSoftcap, pick); },
           [&] {
               std::vector<int32_t> p((size_t) rows);
               const bool ok = same(lists(rows), got);
               cu(cudaMemcpy(p.data(), pick, p.size() * 4, cudaMemcpyDeviceToHost), "picks");
               return ok && p == greedy;
           },
           "the verify step replayed from a graph gives the same bits");
    replay([&] { drafter(at(0), rows); }, [&] { const std::vector<float> p = pairs(rows); return std::memcmp(p.data(), best16.data(), p.size() * 4) == 0; },
           "the drafter's head replayed from a graph gives the same bits");
    for (void* p : bufs) cudaFree(p);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major < 12) {
        std::printf("skip: requires sm_120+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }
    check(mg::nvfp4_head_screen_supported(K, 202112) && !mg::nvfp4_head_screen_supported(K / 2, 202112) && !mg::nvfp4_head_screen_supported(K, 202048),
          "the shapes it takes");
    run_case(2000, 2048, 7, 7, true);
    run_case(4000, 4096, 23, 23, false);
    run_case(202048, 202112, 16, 6, false);   // the model's vocabulary
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
