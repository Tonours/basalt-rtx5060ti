// tests/models/museglimmer/draft_head_test.cu - the drafter's head through its factor: a row's candidates and their products
// against a host reference that reads the factor as draft_head.hpp lays it out, its best tokens against the whole head in
// double and against the one-bit screen, a row alone against the same row among others, and a CUDA graph's replay.
#include "basalt/models/museglimmer/draft_head.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/head_screen.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;
namespace nv4 = basalt::kernels::nvfp4p;
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int D4 = mg::kDraftHeadDims4, D2 = mg::kDraftHeadDims2, kRank = mg::kDraftHeadRank;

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

struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { cu(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

float e2m1(int code) {
    static constexpr float kAbs[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return code & 8 ? -kAbs[code & 7] : kAbs[code & 7];
}
float ue4m3(uint8_t b) {
    const int e = b >> 3 & 15, m = b & 7;
    return e == 0 ? std::ldexp((float) m / 8.f, -6) : std::ldexp(1.f + (float) m / 8.f, e - 7);
}

// A random NVFP4 head and the reading of its rows.
struct Head {
    int V, rows, K;
    float scale = 0.04f;
    std::vector<uint8_t> planes;
    Head(int v, int k, uint64_t seed) : V(v), rows((v + 127) / 128 * 128), K(k), planes(nv4::bytes(rows, k)) {
        std::mt19937_64 rng(seed);
        const size_t codes = nv4::scale_offset(rows, K);
        for (size_t i = 0; i < codes; i += 8) {
            const uint64_t r = rng();
            std::memcpy(&planes[i], &r, 8);
        }
        for (size_t i = codes; i < planes.size(); i += 4) {
            const uint64_t r = rng();
            for (int j = 0; j < 4; ++j) planes[i + (size_t) j] = (uint8_t) (40 + (r >> (16 * j) & 0xffff) % 25);
        }
    }
    float at(int t, int k) const {
        const uint8_t b = planes[(size_t) t * (size_t) (K / 2) + (size_t) (k / 2)];
        const uint8_t s = planes[nv4::scale_offset(rows, K) + (size_t) nv4::scale_index(t, k / 16, K)];
        return e2m1(k & 1 ? b >> 4 : b & 15) * ue4m3(s) * scale;
    }
};

// The head's columns `col` as a factor, behind a basis that reads those columns of a state (twice their value).
struct Factor {
    int n;   // chunks
    std::vector<int> col;
    std::vector<uint8_t> basis, bytes;
    float basis_scale = 2.f;
    struct Token {
        float a, b, s4, s2;
        uint8_t c[D4 + D2];
    };
    std::vector<Token> tok;

    Factor(const Head& h, uint64_t seed) : n(h.rows / mg::kDraftHeadChunk), col((size_t) h.K), basis(nv4::bytes(mg::kDraftHeadBasisRows, h.K)),
                                           bytes((size_t) h.rows * mg::kDraftHeadTokenBytes), tok((size_t) h.rows) {
        std::mt19937_64 rng(seed);
        std::iota(col.begin(), col.end(), 0);
        std::shuffle(col.begin(), col.end(), rng);
        col.resize(kRank);
        std::fill(basis.begin() + (std::ptrdiff_t) nv4::scale_offset(mg::kDraftHeadBasisRows, h.K), basis.end(), (uint8_t) 0x38);   // ones
        for (int i = 0; i < kRank; ++i) basis[(size_t) i * (size_t) (h.K / 2) + (size_t) (col[(size_t) i] / 2)] = (uint8_t) (col[(size_t) i] & 1 ? 0x20 : 0x02);
        std::normal_distribution<float> bias(0.f, 0.05f);
        for (int t = 0; t < h.V; ++t) {
            Token& k = tok[(size_t) t];
            float w[kRank];
            for (int i = 0; i < kRank; ++i) w[i] = h.at(t, col[(size_t) i]) / basis_scale;
            const auto half = [](float x) { return __half2float(__float2half(x)); };
            const auto band = [&](int i0, int count, float step, float mid, float& s) {
                double e = 0;
                for (int i = 0; i < count; ++i) e += (double) w[i0 + i] * w[i0 + i];
                s = half((float) std::sqrt(e / count) * step);
                for (int i = 0; i < count; ++i) k.c[i0 - 1 + i] = (uint8_t) std::clamp(std::nearbyint(w[i0 + i] / s + mid), 0.f, 2 * mid);
            };
            k.a = half(w[0]), k.b = half(bias(rng));
            band(1, D4, 0.335f, 7.5f, k.s4);
            band(1 + D4, D2, 0.996f, 1.5f, k.s2);
        }
        for (int t = 0; t < h.rows; ++t) store(t);
    }
    void store(int t) {
        const Token& k = tok[(size_t) t];
        const int slot = t / n, tile = slot / 16, g = slot & 7, e = slot >> 3 & 1, words = D4 / 64 + D2 / 128;
        uint8_t* chunk = &bytes[(size_t) (t % n) * mg::kDraftHeadChunk * mg::kDraftHeadTokenBytes];
        const auto byte = [&](int word, int dim) -> uint8_t& {   // dim of 32
            return chunk[((size_t) (tile * words + word) * 32 + (size_t) (4 * g + (dim & 15) / 4)) * 16 + (size_t) (8 * (dim >> 4) + 4 * e + (dim & 3))];
        };
        for (int i = 0; i < D4; ++i) byte(i / 64, i & 31) |= (uint8_t) (k.c[i] << (i & 32 ? 4 : 0));
        for (int i = 0; i < D2; ++i) byte(D4 / 64 + i / 128, i & 31) |= (uint8_t) (k.c[D4 + i] << 2 * (i >> 5 & 3));
        const __half num[4] = {__float2half(k.a), __float2half(k.b), __float2half(k.s4), __float2half(k.s2)};
        std::memcpy(chunk + (size_t) 8 * words * 512 + (size_t) (tile * 8 + g) * 16 + (size_t) (8 * e), num, 8);
    }

    // A row's candidates by the header's rule, its coordinates z rounded to int8 a band as the kernel rounds them.
    std::vector<int> candidates(const float* z, int V) const {
        int q[D4 + D2], sum[2] = {};
        float unit[2];
        for (int band = 0; band < 2; ++band) {
            const int i0 = band ? D4 : 0, i1 = band ? D4 + D2 : D4;
            float top = 0.f;
            for (int i = i0; i < i1; ++i) top = std::max(top, std::fabs(z[1 + i]));
            const float inv = top > 0.f ? 127.f / top : 0.f;
            unit[band] = top / 127.f;
            for (int i = i0; i < i1; ++i) sum[band] += q[i] = (int) std::lrint(z[1 + i] * inv);
        }
        const float mid[2] = {7.5f * (float) sum[0], 1.5f * (float) sum[1]};
        std::vector<int> best;   // every chunk's four best: (score in fixed point, token)
        std::vector<int> score((size_t) V);
        for (int t = 0; t < V; ++t) {
            const Token& k = tok[(size_t) t];
            int acc[2] = {};
            for (int i = 0; i < D4 + D2; ++i) acc[i >= D4] += k.c[i] * q[i];
            const float p4 = ((float) acc[0] - mid[0]) * unit[0], p2 = ((float) acc[1] - mid[1]) * unit[1];
            const float v = std::fma(k.s4, p4, std::fma(k.s2, p2, std::fma(k.a, z[0], k.b)));
            score[(size_t) t] = (int) std::floor(std::clamp(v, -500.f, 500.f) * 32768.f);
        }
        for (int c = 0; c < n; ++c) {
            std::vector<int> in;
            for (int t = c; t < V; t += n) in.push_back(t);
            const size_t m = std::min<size_t>(4, in.size());
            std::partial_sort(in.begin(), in.begin() + (std::ptrdiff_t) m, in.end(), [&](int x, int y) {
                return score[(size_t) x] > score[(size_t) y] || (score[(size_t) x] == score[(size_t) y] && x > y);
            });
            best.insert(best.end(), in.begin(), in.begin() + (std::ptrdiff_t) m);
        }
        std::sort(best.begin(), best.end(), [&](int x, int y) { return score[(size_t) x] > score[(size_t) y]; });
        const int least = score[(size_t) best[0]] - (int) (mg::kDraftHeadMargin * 32768.f);
        size_t m = 0;
        while (m < best.size() && score[(size_t) best[m]] >= least) ++m;
        if (m > mg::kDraftHeadKeep) {   // no floor keeps only some of equal scores
            m = mg::kDraftHeadKeep;
            while (m > 0 && score[(size_t) best[m - 1]] == score[(size_t) best[m]]) --m;
        }
        best.resize(m);
        return best;
    }
};

template <class F>
void in_parallel(int n, F&& f) {
    const int w = (int) std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    std::vector<std::thread> t;
    for (int i = 0; i < w; ++i) t.emplace_back([&, i] {
        for (int k = (int) ((int64_t) n * i / w), e = (int) ((int64_t) n * (i + 1) / w); k < e; ++k) f(k);
    });
    for (auto& x : t) x.join();
}

void run_case(int V, int K, int R, bool screen) {
    const Head h(V, K, 11u + (unsigned) V);
    const Factor f(h, 5u);
    const size_t stride = bk::kLogprobStride;

    // a row leans to a few tokens, which so stand out; its size sets how many candidates come within the margin (past 1 the
    // codes' rounding outgrows it)
    std::mt19937 rng(77u + (unsigned) V);
    std::normal_distribution<float> noise(0.f, 1.f);
    static constexpr float kSize[4] = {1.f, 6.f, 0.2f, 30.f};
    std::vector<__nv_bfloat16> x((size_t) R * (size_t) K);
    for (int r = 0; r < R; ++r) {
        std::vector<float> v((size_t) K);
        for (float& e : v) e = 0.01f * noise(rng);
        for (int j = 0; j < 20; ++j) {
            const int t = (int) (rng() % (unsigned) V);
            for (int c : f.col) v[(size_t) c] += (1.f - 0.03f * (float) j) * h.at(t, c);
        }
        for (int k = 0; k < K; ++k) x[(size_t) r * (size_t) K + (size_t) k] = __float2bfloat16(v[(size_t) k] * kSize[r % 4]);
    }

    // the whole head's products in double
    std::vector<double> y((size_t) R * (size_t) V);
    in_parallel(V, [&](int t) {
        std::vector<float> w((size_t) K);
        for (int k = 0; k < K; ++k) w[(size_t) k] = h.at(t, k);
        for (int r = 0; r < R; ++r) {
            double a = 0;
            for (int k = 0; k < K; ++k) a += (double) w[(size_t) k] * (double) __bfloat162float(x[(size_t) r * (size_t) K + (size_t) k]);
            y[(size_t) r * (size_t) V + (size_t) t] = a;
        }
    });

    cudaStream_t st = nullptr;
    cu(cudaStreamCreate(&st), "stream");
    Buffer planes(h.planes.size()), hs(4), basis(f.basis.size()), bs(4), factor(f.bytes.size()), dx(x.size() * 2);
    Buffer z((size_t) R * mg::kDraftHeadBasisRows * 4), scratch(mg::draft_head_scratch_bytes(h.rows)), lp((size_t) R * stride * 4);
    cudaMemcpy(planes.p, h.planes.data(), h.planes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(hs.p, &h.scale, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(basis.p, f.basis.data(), f.basis.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(bs.p, &f.basis_scale, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(factor.p, f.bytes.data(), f.bytes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.m[0] = {basis.as<uint8_t>(), mg::kDraftHeadBasisRows, bs.as<float>(), z.as<float>(), mg::kDraftHeadBasisRows};
    wg::Workspace ws;
    wg::workspace_need(c, ws.partial_floats, ws.tickets_n);
    Buffer partial(ws.partial_floats * 4 + 4), tickets(ws.tickets_n * 4 + 4);
    cudaMemset(tickets.p, 0, ws.tickets_n * 4 + 4);
    ws.partial = partial.as<float>(), ws.tickets = tickets.as<int32_t>();
    const mg::DraftHead head{basis.as<uint8_t>(), bs.as<float>(), factor.as<uint8_t>(), h.rows};
    const auto pass = [&](int r0, int rows, int top_k, float* out) {
        bk::PdlScope pdl(true, true);
        const auto* in = dx.as<uint16_t>() + (size_t) r0 * (size_t) K;
        wg::gemm(c, in, rows, ws, st);
        mg::draft_head_logprobs(head, z.as<float>(), mg::kDraftHeadBasisRows, planes.p, hs.as<float>(), in, K, rows, V, top_k, out, scratch.p, st);
    };
    const auto read = [&] {
        cu(cudaStreamSynchronize(st), "a pass");
        std::vector<float> v((size_t) R * stride);
        cudaMemcpy(v.data(), lp.p, v.size() * 4, cudaMemcpyDeviceToHost);
        return v;
    };
    const auto id_of = [](const float* row, int k) {
        int32_t id;
        std::memcpy(&id, row + 2 + 2 * k, 4);
        return id;
    };

    // the candidates by the rule, in the order of their exact products
    const int deep = bk::kLogprobMaxTop;
    cudaMemset(lp.p, 0, (size_t) R * stride * 4);
    pass(0, R, deep, lp.as<float>());
    const std::vector<float> all = read();
    std::vector<char> right((size_t) R, 1), whole((size_t) R, 1);
    std::vector<double> off((size_t) R, 0.0);
    std::vector<int> kept((size_t) R);
    in_parallel(R, [&](int r) {
        std::vector<float> zr(kRank);
        for (int i = 0; i < kRank; ++i) zr[(size_t) i] = f.basis_scale * __bfloat162float(x[(size_t) r * (size_t) K + (size_t) f.col[(size_t) i]]);
        const double* yr = &y[(size_t) r * (size_t) V];
        const auto before = [&](int a, int b) { return yr[a] > yr[b] || (yr[a] == yr[b] && a < b); };
        std::vector<int> want = f.candidates(zr.data(), V), best((size_t) V);
        std::sort(want.begin(), want.end(), before);
        kept[(size_t) r] = (int) want.size();
        const float* row = &all[(size_t) r * stride];
        const double size = std::max(std::fabs(yr[want[0]]), 1.0);
        for (int k = 0; k < deep; ++k) {
            const int32_t id = id_of(row, k);
            if (k >= (int) want.size()) {
                if (id != -1 || row[3 + 2 * k] != -INFINITY) right[(size_t) r] = 0;
                continue;
            }
            if (id < 0 || id >= V || std::fabs(yr[id] - yr[want[(size_t) k]]) > 1e-5 * size) {   // the same product: rounding may swap them
                right[(size_t) r] = 0;
                continue;
            }
            off[(size_t) r] = std::max(off[(size_t) r], std::fabs((double) row[1] + (double) row[3 + 2 * k] - yr[id]) / size);
        }
        if (kSize[r % 4] > 1.f || f.n < 64) return;
        std::iota(best.begin(), best.end(), 0);
        const int top = 16;
        std::partial_sort(best.begin(), best.begin() + top, best.end(), before);
        for (int k = 0; k < top; ++k) whole[(size_t) r] &= id_of(row, k) == best[(size_t) k] || std::fabs(yr[best[(size_t) k]] - yr[id_of(row, k)]) <= 1e-5 * size;
    });
    const auto every = [](const std::vector<char>& v) { return std::all_of(v.begin(), v.end(), [](char b) { return b != 0; }); };
    char msg[200];
    std::snprintf(msg, sizeof msg, "V=%d K=%d rows=%d: the rule's candidates (%d to %d a row) in order, products within %.1e", V, K, R,
                  *std::min_element(kept.begin(), kept.end()), *std::max_element(kept.begin(), kept.end()), *std::max_element(off.begin(), off.end()));
    check(every(right) && *std::max_element(off.begin(), off.end()) < 2e-6, msg);
    if (f.n >= 64) check(every(whole), "the best tokens are the whole head's in double");

    // a row alone, among fewer rows and at other places
    cudaMemset(lp.p, 0, (size_t) R * stride * 4);
    pass(0, R, 16, lp.as<float>());
    const std::vector<float> ref = read();
    for (int w : {1, 7, 15, 16}) {
        if (w > R) continue;
        cudaMemset(lp.p, 0, (size_t) R * stride * 4);
        for (int r = 0; r < R; r += w) pass(r, std::min(w, R - r), 16, lp.as<float>() + (size_t) r * stride);
        std::snprintf(msg, sizeof msg, "the same bits %d at a time", w);
        check(read() == ref || std::memcmp(read().data(), ref.data(), ref.size() * 4) == 0, msg);
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
    pass(0, R, 16, lp.as<float>());
    cu(cudaStreamEndCapture(st, &graph), "capture");
    cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph");
    for (int k = 0; k < 2; ++k) {
        cudaMemsetAsync(lp.p, 0, (size_t) R * stride * 4, st);
        cu(cudaGraphLaunch(exec, st), "graph");
    }
    check(std::memcmp(read().data(), ref.data(), ref.size() * 4) == 0, "the same bits from a captured graph");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    if (screen) {   // the screen this head stands in for: the same best tokens and distances between them
        Buffer packed(mg::nvfp4_head_screen_bytes(h.rows)), scr(mg::nvfp4_head_screen_scratch_bytes()), hits(mg::nvfp4_head_screen_hits_bytes(h.rows));
        mg::Nvfp4HeadScreen one;
        mg::nvfp4_head_screen_pack(planes.p, h.rows, packed.p, one, st);
        // Contiguous head_screen.exact scales must produce bit-identical draft_head_logprobs output.
        cudaMemset(lp.p, 0, (size_t) R * stride * 4);
        {
            bk::PdlScope pdl(true, true);
            wg::gemm(c, dx.as<uint16_t>(), R, ws, st);
            mg::draft_head_logprobs(head, z.as<float>(), mg::kDraftHeadBasisRows, planes.p, hs.as<float>(), dx.as<uint16_t>(), K, R, V, 16,
                                    lp.as<float>(), scratch.p, st, one.exact, std::min<int64_t>(one.V_pad, mg::kHeadScreenExactRows));
        }
        check(std::memcmp(read().data(), ref.data(), ref.size() * 4) == 0, "the same bits with contiguous head_screen.exact scales");
        {
            bk::PdlScope pdl(true, true);
            mg::nvfp4_head_screen_logprobs(one, planes.p, hs.as<float>(), dx.p, R, V, 16, lp.as<float>(), scr.p, hits.p, st);
        }
        const std::vector<float> old = read();
        int shared = 0;
        float far = 0.f;
        bool first = true;
        for (int r = 0; r < R; ++r) {
            if (kSize[r % 4] > 1.f) continue;
            const float *a = &ref[(size_t) r * stride], *b = &old[(size_t) r * stride];
            first &= id_of(a, 0) == id_of(b, 0);
            for (int i = 0; i < 16; ++i)
                for (int k = 0; k < 16; ++k)
                    if (id_of(a, i) >= 0 && id_of(a, i) == id_of(b, k)) ++shared, far = std::max(far, std::fabs((a[3 + 2 * i] - a[3]) - (b[3 + 2 * k] - b[3])) / std::max(1.f, std::fabs(a[1])));
        }
        std::snprintf(msg, sizeof msg, "the one-bit screen's best token, and its distances for %d shared tokens within %.1e", shared, far);
        check(first && shared > 2 * R && far < 1e-5f, msg);
    }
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
    run_case(20000, 2048, 23, false);
    run_case(700, 1024, 5, false);
    run_case(202048, 6656, 15, true);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
