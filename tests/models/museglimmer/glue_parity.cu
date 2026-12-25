// tests/models/museglimmer/glue_parity.cu - Muse Glimmer's glue kernels (embed_rows, add_norm, add_norm_pack, ffn_end) and
// the decode attention's merge against plain references (a thread per value walking the row in a loop, thread 0 walking the
// chunks): the same bits, at window widths and at a prompt chunk's rows. embed_rows also against the values in double, and
// tree_compact against the same moves on the host.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "ring_queries.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

constexpr int kRef = 256, kRefEnd = 1024;

template <int T>
__device__ float ref_block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}
template <int T>
__device__ float ref_inv_rms(const float* x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(ref_block_sum<T>(ss) / (float) width + eps);
}
__host__ __device__ float ref_e2m1(int c) {
    const float v = (c & 7) < 4 ? 0.5f * (c & 7) : (c & 7) < 6 ? (float) ((c & 7) - 2) : (float) (2 * (c & 7) - 8);
    return c & 8 ? -v : v;
}
// a row read a byte of codes and its scale at a time
__global__ void ref_embed(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int width, float eps,
                          bool norm, float* out) {
    extern __shared__ float row[];
    const int64_t tok = tokens[blockIdx.x];
    const uint8_t* codes = table + tok * (width / 2);
    const uint8_t* scales = table + basalt::kernels::nvfp4p::scale_offset(n_rows, width);
    float ss = 0.f;
    for (int b = threadIdx.x; b < width / 2; b += kRef) {
        const uint8_t c = codes[b], s = scales[basalt::kernels::nvfp4p::scale_index(tok, b / 8, width)];
        const float gs = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&s)) * *scale;
        const float lo = ref_e2m1(c & 15) * gs, hi = ref_e2m1(c >> 4) * gs;
        row[2 * b] = lo;
        row[2 * b + 1] = hi;
        ss += lo * lo + hi * hi;
    }
    const float total = ref_block_sum<kRef>(ss);
    const float inv = norm ? 1.0f / sqrtf(total / (float) width + eps) : 1.0f;
    for (int i = threadIdx.x; i < width; i += kRef) out[(size_t) blockIdx.x * width + i] = row[i] * inv;
}
__global__ void ref_add_norm(float* x, const float* y, const float* w, float eps, int width) {
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    const float inv = ref_inv_rms<kRef>(yr, width, eps);
    for (int i = threadIdx.x; i < width; i += kRef) x[(size_t) r * width + i] += yr[i] * inv * w[i];
}
__global__ void ref_ffn_end(mg::FfnEnd f, int width) {
    extern __shared__ float b[];
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    const float ip = ref_inv_rms<kRefEnd>(mlp, width, f.eps_post);
    float* x = f.x + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = x[i] + mlp[i] * ip * f.n_post[i];
        x[i] = v;
        b[i] = v;
        ss += v * v;
    }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(ref_block_sum<kRefEnd>(ss) / (float) width + f.eps);
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = b[i] * in * f.next_w[i];
        if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + i] = basalt::kernels::bf16_from_f32(v);
        if (f.xn) f.xn[(size_t) r * width + i] = v;
    }
}
// the merge as thread 0 walking the chunks (kMaxChunks 36, chunk_len as attn_split.cuh)
constexpr int kChunks = 36;
__global__ void ref_merge(const float* scratch, const int32_t* pos, const float* gate, int64_t ld_gate, int n_head, int window,
                          int split, int unit, uint16_t* act) {
    __shared__ float wt[kChunks];
    __shared__ float inv_l;
    constexpr int hd = mg::kHeadDim;
    const int r = blockIdx.x / n_head, head = blockIdx.x % n_head;
    const int p = pos[r];
    const int64_t lo = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0, n = p - lo + 1;
    int64_t len = (n + split - 1) / split;   // at most `split` chunks of whole `unit`s of keys
    len = len < 16 ? 16 : (len + unit - 1) / unit * unit;
    const int chunks = (int) ((n + len - 1) / len);
    // a chunk's output at [row][head][chunk][hd], its (max, sum) after every row's ([row][head][chunk][2])
    const int rows = (int) gridDim.x / n_head;
    const float* part = scratch + ((size_t) r * n_head + head) * kChunks * hd;
    const float* ml = scratch + (size_t) rows * n_head * kChunks * hd + ((size_t) r * n_head + head) * kChunks * 2;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < chunks; ++c) M = fmaxf(M, ml[2 * c]);
        float L = 0.f;
        for (int c = 0; c < chunks; ++c) {
            wt[c] = expf(ml[2 * c] - M);
            L += ml[2 * c + 1] * wt[c];
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.f;
        for (int c = 0; c < chunks; ++c) A += part[(size_t) c * hd + d] * wt[c];
        const float gt = gate[(size_t) r * ld_gate + (size_t) head * hd + d];
        act[((size_t) r * n_head + head) * hd + d] = basalt::kernels::bf16_from_f32(A * inv_l * (1.0f / (1.0f + expf(-gt))));
    }
}

int fails = 0;
void ok(const char* what, int rows, const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost);
    if (std::memcmp(x.data(), y.data(), bytes) != 0) {
        size_t i = 0;
        while (x[i] == y[i]) ++i;
        std::printf("FAIL %s rows %d: byte %zu differs\n", what, rows, i);
        ++fails;
    }
}
template <class T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T>
T* zeros(size_t n) {
    T* d = nullptr;
    cudaMalloc(&d, n * sizeof(T));
    cudaMemset(d, 0, n * sizeof(T));
    return d;
}
std::vector<float> rnd(size_t n, std::mt19937& g, float sd, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (float& f : v) f = nd(g);
    return v;
}

void glue(int rows, std::mt19937& g) {
    constexpr int E = 6656;
    const size_t n = (size_t) rows * E;
    const std::vector<float> x0 = rnd(n, g, 3.f), y = rnd(n, g, 0.7f), mlp = rnd(n, g, 5.f), w = rnd(E, g, 0.3f, 1.f),
                             w2 = rnd(E, g, 0.2f, 1.f), w3 = rnd(E, g, 0.2f, 0.9f);
    float *dy = up(y), *dm = up(mlp), *dw = up(w), *dw2 = up(w2), *dw3 = up(w3);
    float *xa = up(x0), *xb = up(x0);
    // add_norm
    ref_add_norm<<<rows, kRef>>>(xa, dy, dw, 1e-8f, E);
    mg::add_norm(xb, dy, dw, 1e-8f, rows, E, nullptr);
    ok("add_norm", rows, xa, xb, n * 4);
    // add_norm_pack = add_norm, then norm_pack
    uint16_t *aa = zeros<uint16_t>(n), *ab = zeros<uint16_t>(n);
    cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
    ref_add_norm<<<rows, kRef>>>(xa, dy, dw, 1e-8f, E);
    basalt::kernels::wgemm::norm_pack(xa, dw2, 1e-5f, E, rows, aa, nullptr, nullptr);
    mg::add_norm_pack(xb, dy, dw, 1e-8f, dw2, 1e-5f, ab, rows, E, nullptr);
    ok("add_norm_pack x", rows, xa, xb, n * 4);
    ok("add_norm_pack act", rows, aa, ab, n * 2);
    // ffn_end: bf16 rows out, fp32 rows out, no next norm
    float *na = zeros<float>(n), *nb = zeros<float>(n);
    for (int mode = 0; mode < 3; ++mode) {
        cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
        mg::FfnEnd fa, fb;
        fa.x = xa, fb.x = xb;
        fa.mlp = fb.mlp = dm;
        fa.n_post = fb.n_post = dw;
        fa.eps_post = fb.eps_post = 1e-8f;
        fa.eps = fb.eps = 1e-5f;
        if (mode < 2) fa.next_w = fb.next_w = dw3;
        if (mode == 0) fa.act = aa, fb.act = ab;
        if (mode == 1) fa.xn = na, fb.xn = nb;
        ref_ffn_end<<<rows, kRefEnd, E * 4>>>(fa, E);
        mg::ffn_end(fb, rows, E, nullptr);
        ok("ffn_end x", rows, xa, xb, n * 4);
        if (mode == 0) ok("ffn_end act", rows, aa, ab, n * 2);
        if (mode == 1) ok("ffn_end xn", rows, na, nb, n * 4);
    }
    for (void* p : {(void*) dy, (void*) dm, (void*) dw, (void*) dw2, (void*) dw3, (void*) xa, (void*) xb, (void*) aa, (void*) ab,
                    (void*) na, (void*) nb})
        cudaFree(p);
}

// embed_rows on a random table: the reference's bits, the values in double, a row alone, and the rows of a token held
void embed(int rows, int width, std::mt19937& g) {
    namespace np = basalt::kernels::nvfp4p;
    constexpr int kTable = 384;
    constexpr float eps = 1e-5f, scale = 0.0173f;
    std::vector<uint8_t> t(np::bytes(kTable, width));
    for (size_t i = 0; i < t.size(); ++i) t[i] = i < np::scale_offset(kTable, width) ? (uint8_t) g() : (uint8_t) (0x08 + g() % 0x58);
    std::vector<int32_t> tok((size_t) rows);
    for (int32_t& v : tok) v = (int32_t) (g() % kTable);
    tok[0] = kTable - 1;
    const int32_t held = tok[(size_t) rows / 2];
    for (int r = rows / 3; r < rows; r += 3) tok[(size_t) r] = held;
    const size_t n = (size_t) rows * width;
    uint8_t* dt = up(t);
    float* ds = up(std::vector<float>{scale});
    int32_t* dk = up(tok);
    float *a = zeros<float>(n), *b = zeros<float>(n);
    std::vector<float> got(n);
    char what[64];
    for (const bool norm : {true, false}) {
        std::snprintf(what, sizeof what, "embed_rows width %d norm %d", width, (int) norm);
        ref_embed<<<rows, kRef, (size_t) width * 4>>>(dt, ds, kTable, dk, width, eps, norm, a);
        mg::embed_rows(dt, ds, kTable, dk, rows, width, eps, b, nullptr, norm);
        ok(what, rows, a, b, n * 4);
        cudaMemcpy(got.data(), b, n * 4, cudaMemcpyDeviceToHost);
        double worst = 0.;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> v((size_t) width);
            double ss = 0.;
            for (int i = 0; i < width; ++i) {
                const uint8_t c = t[(size_t) tok[(size_t) r] * (width / 2) + i / 2];
                const uint8_t s = t[np::scale_offset(kTable, width) + (size_t) np::scale_index(tok[(size_t) r], i / 16, width)];
                v[(size_t) i] = (double) ref_e2m1(i & 1 ? c >> 4 : c & 15) * std::ldexp((s & 7) + (s >> 3 ? 8 : 0), std::max(s >> 3, 1) - 10) * scale;
                ss += v[(size_t) i] * v[(size_t) i];
            }
            const double inv = norm ? 1. / std::sqrt(ss / width + eps) : 1.;
            for (int i = 0; i < width; ++i) {
                const double want = v[(size_t) i] * inv, err = std::abs(got[(size_t) r * width + i] - want);
                worst = std::max(worst, want == 0. ? err : err / std::abs(want));
            }
        }
        if (worst > 1e-6) std::printf("FAIL %s rows %d: %g off the values in double\n", what, rows, worst), ++fails;
        cudaMemset(b, 0xff, n * 4);
        for (int r = 0; r < rows; ++r) mg::embed_rows(dt, ds, kTable, dk + r, 1, width, eps, b + (size_t) r * width, nullptr, norm);
        std::snprintf(what, sizeof what, "embed_rows alone width %d norm %d", width, (int) norm);
        ok(what, rows, a, b, n * 4);
        float* row = zeros<float>((size_t) width);
        mg::embed_rows(dt, ds, kTable, dk + rows / 2, 1, width, eps, row, nullptr, norm);
        cudaMemset(b, 0xff, n * 4);
        mg::embed_rows(dt, ds, kTable, dk, rows, width, eps, b, nullptr, norm, {held, row});
        std::snprintf(what, sizeof what, "embed_rows held width %d norm %d", width, (int) norm);
        ok(what, rows, a, b, n * 4);
        cudaFree(row);
    }
    for (void* p : {(void*) dt, (void*) ds, (void*) dk, (void*) a, (void*) b}) cudaFree(p);
}

// attn_decode on random queries and an fp16 cache, its merge against ref_merge over the chunks' scratch
void merge(int rows, int window, int pos0, mg::KvType kt, std::mt19937& g) {
    constexpr int H = 32, KV = 2, hd = mg::kHeadDim, cap = 8192;
    mg::LayerShape sh;
    sh.n_head = H, sh.n_kv = KV, sh.rot = window > 0 ? 64 : 0, sh.window = window;
    const std::vector<float> q = rnd((size_t) rows * H * hd, g, 1.f), gate = rnd((size_t) rows * H * hd, g, 2.f);
    // fp16 values, or int8 cells (codes, then a scale per 64 channels) side by side
    const int64_t cb = mg::kv_cell_bytes(kt, KV, hd);
    std::vector<uint8_t> kv((size_t) cap * cb);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    for (int64_t c = 0; c < cap; ++c) {
        uint8_t* cell = kv.data() + c * cb;
        if (kt == mg::KvType::F16) {
            for (int i = 0; i < KV * hd; ++i) reinterpret_cast<__half*>(cell)[i] = __float2half(nd(g));
            continue;
        }
        for (int i = 0; i < KV * hd; ++i) cell[i] = (uint8_t) (int8_t) code(g);
        for (int i = 0; i < KV * (hd / mg::kKvGroup); ++i)
            reinterpret_cast<__half*>(cell + KV * hd)[i] = __float2half(0.005f + 0.01f * (float) (i + c % 7));
    }
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r;
    const bool ring = window > 0 && kt == mg::KvType::F16;
    float *dq = up(ring ? ring_queries(q) : q), *dg = up(gate);
    uint8_t *dk = up(kv), *dv = up(kv);
    int32_t* dp = up(pos);
    float* scr = zeros<float>(mg::attn_scratch_floats(rows, H, hd));
    uint16_t *aa = zeros<uint16_t>((size_t) rows * H * hd), *ab = zeros<uint16_t>((size_t) rows * H * hd);
    mg::Attn a;
    a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = H * hd, a.sh = sh, a.kv_type = kt;
    a.kv.c[0].k = dk, a.kv.c[0].v = dv, a.kv.c[0].cap = cap;
    if (kt != mg::KvType::F16) a.kv.c[0].cs = a.kv.c[0].vcs = cb;
    a.max_keys = window > 0 ? window : cap;
    a.scratch = scr, a.act = ab;
    mg::attn_decode(a, rows, nullptr);
    ref_merge<<<rows * H, 128>>>(scr, dp, dg, H * hd, H, window, ring ? 9 : 36, ring ? 16 : 32, aa);
    char what[64];
    std::snprintf(what, sizeof what, "merge kv %d window %d pos %d", (int) kt, window, pos0);
    ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
    // each row alone (a block of one row) against the call's (rows sharing a block's tiles)
    for (int r = 0; r < rows; ++r) {
        mg::Attn one = a;
        one.q = dq + (size_t) r * H * hd, one.pos = dp + r, one.gate = dg + (size_t) r * H * hd;
        one.act = aa + (size_t) r * H * hd;
        mg::attn_decode(one, 1, nullptr);
    }
    std::snprintf(what, sizeof what, "rows alone kv %d window %d pos %d", (int) kt, window, pos0);
    ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
    if (window > 0 && pos0 >= window - 1) {
        // Shift one turn of the ring and store the new keys in reverse order. A tree path through
        // those cells must see exactly the original keys, including tiles shared with the prefix.
        std::vector<int32_t> path((size_t) rows * mg::kTreeSlots);
        for (int r = 0; r < rows; ++r) {
            pos[r] += cap;
            int32_t* t = path.data() + r * mg::kTreeSlots;
            t[0] = pos0 + cap;
            for (int j = 0; j <= r; ++j) t[1 + j] = t[0] + rows - 1 - j;
        }
        for (int j = 0; j < rows / 2; ++j) {
            uint8_t* first = kv.data() + ((pos0 + j) % cap) * cb;
            uint8_t* last = kv.data() + ((pos0 + rows - 1 - j) % cap) * cb;
            std::swap_ranges(first, first + cb, last);
        }
        cudaMemcpy(dk, kv.data(), kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, kv.data(), kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        int32_t* tree = up(path);
        a.tree = tree, a.act = aa;
        cudaMemset(aa, 0xff, (size_t) rows * H * hd * 2);
        mg::attn_decode(a, rows, nullptr);
        std::snprintf(what, sizeof what, "wrapped path kv %d pos %d", (int) kt, pos0);
        ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
        cudaFree(tree);
    }
    for (void* p : {(void*) dq, (void*) dg, (void*) dk, (void*) dv, (void*) dp, (void*) scr, (void*) aa, (void*) ab}) cudaFree(p);
}

// tree_compact on a random tree: the path's cells (in rings, a cell's bytes apart or side by side with other layers'), rows
// and positions, against the same moves on the host along the nodes marked as reached
void compact(int64_t w0, int nodes, int keep_of_4, std::mt19937& g) {
    constexpr int kLayers = 3;
    constexpr int64_t kCells[kLayers] = {71, 2048, 97}, kCell[kLayers] = {264, 516, 1024}, kStride[kLayers] = {264, 1320, 0};
    constexpr int64_t kRow = 26624;
    mg::TreeCompact t;
    std::vector<int32_t> picks((size_t) nodes), next((size_t) nodes, 1000), path{0};
    std::vector<char> reached((size_t) nodes, 0);
    for (int32_t& p : picks) p = (int32_t) (1000 + g() % 4);
    reached[0] = 1;
    for (int c = 1; c < nodes; ++c) {   // a node's children take its tokens in turn, now and then its pick
        const int at = (int) (g() % (unsigned) c);
        t.parents[c] = at;
        t.tokens[c] = next[(size_t) at]++;
        if (t.tokens[c] == 1000 && (int) (g() % 4) < keep_of_4) picks[(size_t) at] = 1000;
    }
    for (int c = 1; c < nodes; ++c)
        if ((reached[(size_t) c] = reached[(size_t) t.parents[c]] && t.tokens[c] == picks[(size_t) t.parents[c]])) path.push_back(c);
    int32_t walked[mg::kTreeSlots - 1] = {};
    if (mg::tree_path(picks.data(), t.tokens, t.parents, nodes, walked) != (int) path.size() ||
        !std::equal(path.begin(), path.end(), walked))
        std::printf("FAIL tree_path nodes %d\n", nodes), ++fails;
    std::vector<std::vector<uint8_t>> host;
    std::vector<uint8_t*> dev;
    const auto buffer = [&](int64_t bytes) {
        std::vector<uint8_t> h((size_t) bytes);
        for (uint8_t& v : h) v = (uint8_t) g();
        dev.push_back(up(h));
        host.push_back(std::move(h));
        return dev.back();
    };
    const auto move = [&](std::vector<uint8_t>& h, int64_t stride, int64_t bytes, int64_t first, int64_t cap) {
        for (size_t k = 1; k < path.size(); ++k)
            std::memmove(h.data() + (first + (int64_t) k) % cap * stride, h.data() + (first + path[k]) % cap * stride, (size_t) bytes);
    };
    int32_t* dp = up(picks);
    t.n = kLayers, t.w0 = w0, t.nodes = nodes, t.picks = dp;
    for (int l = 0; l < kLayers; ++l) {
        const int64_t stride = kStride[l] ? kStride[l] : kCell[l];
        t.cell_bytes[l] = (int32_t) kCell[l];
        t.c[l].cap = kCells[l], t.c[l].cs = t.c[l].vcs = kStride[l];
        t.c[l].k = buffer(kCells[l] * stride);
        move(host.back(), stride, kCell[l], w0, kCells[l]);
        t.c[l].v = buffer(kCells[l] * stride);
        move(host.back(), stride, kCell[l], w0, kCells[l]);
    }
    t.rows = buffer(nodes * kRow), t.row_bytes = kRow;
    move(host.back(), kRow, kRow, 0, nodes);
    t.pos = reinterpret_cast<int32_t*>(buffer(nodes * 12));
    for (int i = 0; i < 3 * nodes; ++i) reinterpret_cast<int32_t*>(host.back().data())[i] = (int32_t) (w0 + i / 3);
    mg::tree_compact(t, nullptr);
    for (size_t i = 0; i < dev.size(); ++i) {
        uint8_t* want = up(host[i]);
        ok("tree_compact", nodes, want, dev[i], host[i].size());
        cudaFree(want);
        cudaFree(dev[i]);
    }
    cudaFree(dp);
}

__global__ void ref_softcap(const float* x, int ld, int n, float mult, float cap, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[blockIdx.y * n + i] = cap * tanhf(x[blockIdx.y * ld + i] * mult * (1.0f / cap));
}

void softcap(int rows, int n, int ld, int offset, std::mt19937& g) {
    std::normal_distribution<float> dist(0.f, 32.f);
    std::vector<float> x((size_t) rows * ld + offset);
    for (auto& v : x) v = dist(g);
    float *dx = up(x), *ref = up(x), *dst = up(x);
    constexpr float mult = 0.673f, cap = 30.f;
    ref_softcap<<<dim3((n + 255) / 256, rows), 256>>>(dx + offset, ld, n, mult, cap, ref);
    mg::softcap_rows(dx + offset, ld, rows, n, mult, cap, dst + offset, nullptr);
    ok("softcap", rows, ref, dst + offset, (size_t) rows * n * sizeof(float));
    for (int t = 0; t < rows; ++t)
        mg::softcap_rows(dx + offset + t * ld, ld, 1, n, mult, cap, dst + offset + t * n, nullptr);
    ok("softcap single rows", rows, ref, dst + offset, (size_t) rows * n * sizeof(float));
    cudaFree(dx);
    cudaFree(ref);
    cudaFree(dst);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 g(7);
    for (int rows : {1, 2, 3, 5, 8, 16, 64, 2048}) glue(rows, g);
    for (int rows : {1, 2, 5, 16, 64, 700})
        for (int width : {64, 2112, 6656, 8192}) embed(rows, width, g);
    for (int rows : {1, 3, 4, 6, 16})
        for (int window : {2048, 0})
            for (int pos0 : {0, 40, 700, 2047, 5000})
                for (mg::KvType kt : {mg::KvType::F16, mg::KvType::I8}) merge(rows, window, pos0, kt, g);
    softcap(16, 202048, 202240, 0, g);
    softcap(3, 777, 789, 0, g);
    softcap(5, 1024, 1025, 0, g);
    softcap(2, 1024, 1024, 1, g);
    merge(16, 2048, 8184, mg::KvType::I8, g);   // the path straddles the end of the ring
    for (const int64_t w0 : {0, 33, 2041, 100000})
        for (int nodes : {1, 2, 7, 16, 16, 16, 64})
            for (int keep = 1; keep <= 4; ++keep) compact(w0, nodes, keep, g);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::printf(fails ? "museglimmer glue parity: %d FAILED\n" : "museglimmer glue parity: ok\n", fails);
    return fails ? 1 : 0;
}
