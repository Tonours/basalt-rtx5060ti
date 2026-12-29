#include "sampler_parity.hpp"

#include <numeric>
#include <random>

namespace sampler_parity_test {

namespace {

// The chain's settings, one set a case.
basalt::kernels::SamplerParams lists_params(int c) {
    basalt::kernels::SamplerParams p;
    const int tk[] = {64, 20, 1, 32, 33, 40, 5, 63};
    p.top_k = tk[c % 8];
    p.top_p = c % 5 == 0 ? 1.0f : (c % 5 == 3 ? 0.5f : 0.95f);
    p.min_p = c % 6 == 3 ? 0.05f : 0.0f;
    p.temperature = c % 4 == 2 ? 1.3f : (c % 4 == 1 ? 1.0f : 0.6f);
    p.min_keep = c % 11 == 7 ? 3 : 1;
    p.seed = 7000 + (uint64_t) c;
    if (c >= 24) {   // the list filters, dynamic temperature and smoothing
        if (c % 6 == 0) p.top_a = 0.4f;
        if (c % 6 == 1) p.tfs_z = 0.9f;
        if (c % 6 == 2) p.typical_p = 0.8f;
        if (c % 6 == 3) p.xtc_prob = 0.5f, p.xtc_thresh = 0.08f;
        if (c % 6 == 4) p.dyna_low = 0.5f, p.dyna_high = 1.6f, p.dyna_exp = 1.2f;
        if (c % 6 == 5) p.smooth_factor = 0.3f, p.smooth_curve = 1.8f;
    }
    if (c % 12 == 10) p.penalty_last_n = 64;   // a window whose penalties change nothing
    if (c % 16 == 9) p.greedy = true;
    if (c % 16 == 14) p.temperature = 0.0f, p.top_k = 0;
    return p;
}

}  // namespace

// `--lists`: sample_lists against sample_tokens on the whole rows its lists stand for (-inf at every other id), over the
// chain's settings, lists from empty to full, ties, -inf, NaN and +inf entries, drawn drafts and rows with a draw offset
// of their own: the same tokens.  A list in another order and a row alone give them again, and on the plain chain the
// host's double reference does.  `bench`: both calls' time on 16 rows.
int lists_parity(bool bench) {
    using namespace basalt::kernels;
    constexpr int T = 16, W = kSamplerListMax, kSeeds = 24, Q = 16;
    const float inf = std::numeric_limits<float>::infinity();
    std::mt19937 rng(2718);
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    const int vocabs[] = {202048, 4097, 1500, 40};
    float *d_full = nullptr, *d_logit = nullptr, *d_qp = nullptr;
    int *d_ids = nullptr, *d_n = nullptr, *d_o = nullptr, *d_hist = nullptr, *d_at = nullptr, *d_drafts = nullptr, *d_qi = nullptr;
    check(cudaMalloc(&d_full, (size_t) T * vocabs[0] * 4), "rows");
    check(cudaMalloc(&d_logit, (size_t) T * W * 4), "list logits");
    check(cudaMalloc(&d_ids, (size_t) T * W * 4), "list ids");
    check(cudaMalloc(&d_n, T * 4), "list lengths");
    check(cudaMalloc(&d_o, T * 4), "out");
    check(cudaMalloc(&d_hist, (size_t) T * 64 * 4), "history");
    check(cudaMalloc(&d_at, T * 4), "offsets");
    check(cudaMalloc(&d_drafts, T * 4), "drafts");
    check(cudaMalloc(&d_qi, (size_t) T * Q * 4), "proposal ids");
    check(cudaMalloc(&d_qp, (size_t) T * Q * 4), "proposal");
    check(cudaMemset(d_hist, 0, (size_t) T * 64 * 4), "history");
    const auto tokens = [&](int rows) {
        check(cudaStreamSynchronize(s), "sync");
        std::vector<int> o((size_t) rows);
        check(cudaMemcpy(o.data(), d_o, o.size() * 4, cudaMemcpyDeviceToHost), "back");
        check(cudaMemset(d_o, 0xff, T * 4), "fill out");
        return o;
    };
    int draws = 0, wrong = 0, moved = 0, alone = 0, host = 0, host_wrong = 0;
    for (const int nv : vocabs) {
        for (int c = 0; c < 48; ++c) {
            const int lens[] = {W, 0, 1, 2, 31, 32, 33, 63, 64, 65, 200, 370, 513, 1000, 256, 5};
            std::normal_distribution<float> g(0.0f, c % 3 == 0 ? 1.0f : 4.0f);
            std::vector<float> full((size_t) T * nv, -inf), logit((size_t) T * W, 1e9f);
            std::vector<int> ids((size_t) T * W, 0), n((size_t) T), at((size_t) T), drafts((size_t) T), qi((size_t) T * Q);
            std::vector<float> qp((size_t) T * Q, 1.0f / Q);
            for (int t = 0; t < T; ++t) {
                n[(size_t) t] = std::min(lens[(t + c) % 16], nv);
                std::vector<int> id((size_t) n[(size_t) t]);
                std::vector<char> used((size_t) nv, 0);
                for (int& v : id) {
                    do v = (int) (rng() % (unsigned) nv); while (used[(size_t) v]);
                    used[(size_t) v] = 1;
                }
                for (int i = 0; i < n[(size_t) t]; ++i) {
                    float v = g(rng) + (i == 7 && t % 2 ? 12.0f : 0.0f);
                    if (c % 4 == 1) v = std::round(v * 2.0f) / 2.0f;   // many exact ties
                    if (c % 9 == 4 && i % 5 == 0) v = i % 2 ? -inf : std::numeric_limits<float>::quiet_NaN();
                    if (c % 16 == 15 && i == 3) v = inf;
                    ids[(size_t) t * W + i] = id[(size_t) i];
                    logit[(size_t) t * W + i] = v;
                    full[(size_t) t * nv + id[(size_t) i]] = v;
                }
                at[(size_t) t] = (t * 5) % 7;
                for (int j = 0; j < Q; ++j)   // listed ids, then others
                    qi[(size_t) t * Q + j] = j < 12 && j < n[(size_t) t] ? id[(size_t) j] : (int) (((unsigned) j * 7919u + 13u) % (unsigned) nv);
                drafts[(size_t) t] = qi[(size_t) t * Q + (c + t) % Q];
            }
            const auto put = [&] {
                check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
                check(cudaMemcpy(d_logit, logit.data(), logit.size() * 4, cudaMemcpyHostToDevice), "logits");
            };
            put();
            check(cudaMemcpy(d_full, full.data(), full.size() * 4, cudaMemcpyHostToDevice), "rows");
            check(cudaMemcpy(d_n, n.data(), T * 4, cudaMemcpyHostToDevice), "lengths");
            check(cudaMemcpy(d_at, at.data(), T * 4, cudaMemcpyHostToDevice), "offsets");
            check(cudaMemcpy(d_drafts, drafts.data(), T * 4, cudaMemcpyHostToDevice), "drafts");
            check(cudaMemcpy(d_qi, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice), "proposal ids");
            check(cudaMemcpy(d_qp, qp.data(), qp.size() * 4, cudaMemcpyHostToDevice), "proposal");
            SamplerParams p = lists_params(c);
            const bool drawn = c % 8 == 3, offsets = c % 7 == 5;
            if (offsets) p.row_offsets = d_at;
            if (drawn) p.drafts = d_drafts, p.q_ids = d_qi, p.q_p = d_qp, p.q_n = Q, p.n_drawn = T - 1;
            const bool window = p.penalty_last_n > 0;
            std::vector<std::vector<int>> want;
            for (int k = 0; k < kSeeds; ++k) {
                p.counter = (uint64_t) k * 1000;
                sample_tokens(d_full, T, nv, window ? d_hist : nullptr, window ? 64 : 0, p, d_o, s);
                want.push_back(tokens(T));
                sample_lists(d_ids, d_logit, d_n, W, T, nv, p, d_o, s);
                const std::vector<int> got = tokens(T);
                ++draws;
                if (got != want.back()) {
                    if (++wrong <= 5)
                        for (int t = 0; t < T; ++t)
                            if (got[(size_t) t] != want.back()[(size_t) t])
                                std::printf("  FAIL nv %d case %d draw %d row %d (%d listed, top_k %d): %d, sample_tokens %d\n", nv, c, k, t,
                                            n[(size_t) t], p.top_k, got[(size_t) t], want.back()[(size_t) t]);
                }
            }
            if (c < 24 && !drawn && !p.greedy && p.temperature > 0.0f && nv <= 4097) {   // the host chain on the plain settings
                const int kk = sampled_k(p.top_k, nv);
                for (int t = 0; t < T; ++t) {
                    const SelList sel = mirror_select(full.data() + (size_t) t * nv, nv, {}, p, kk);
                    if (std::isinf(sel.logit[0])) continue;   // nothing to draw from, or +inf: no distribution
                    for (int k = 0; k < kSeeds; ++k) {
                        p.counter = (uint64_t) k * 1000;
                        ++host;
                        host_wrong += mirror_pick(sel, kk, p, offsets ? at[(size_t) t] : t) != want[(size_t) k][(size_t) t];
                    }
                }
            }
            for (int t = 0; t < T && !offsets && !drawn; ++t) {   // each row alone
                SamplerParams one = p;
                one.counter = 2000 + (uint64_t) t;
                sample_lists(d_ids + (size_t) t * W, d_logit + (size_t) t * W, d_n + t, W, 1, nv, one, d_o, s);
                alone += tokens(1)[0] != want[2][(size_t) t];
            }
            for (int t = 0; t < T; ++t) {   // every list in another order
                std::vector<int> order((size_t) n[(size_t) t]);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                const std::vector<int> id(ids.begin() + (size_t) t * W, ids.begin() + (size_t) t * W + n[(size_t) t]);
                const std::vector<float> v(logit.begin() + (size_t) t * W, logit.begin() + (size_t) t * W + n[(size_t) t]);
                for (size_t i = 0; i < order.size(); ++i)
                    ids[(size_t) t * W + i] = id[(size_t) order[i]], logit[(size_t) t * W + i] = v[(size_t) order[i]];
            }
            put();
            p.counter = 5000;
            sample_lists(d_ids, d_logit, d_n, W, T, nv, p, d_o, s);
            moved += tokens(T) != want[5];
        }
    }
    std::printf("lists parity: %d draws of %d rows against sample_tokens, %d differ; reordered lists: %d differ; rows alone: %d differ; "
                "host chain: %d draws, %d differ\n", draws, T, wrong, moved, alone, host, host_wrong);
    if (bench) {
        const int NV = vocabs[0], n = 370;
        std::normal_distribution<float> g(0.0f, 3.0f);
        std::vector<float> full((size_t) T * NV, -inf), logit((size_t) T * W);
        std::vector<int> ids((size_t) T * W), len((size_t) T, n);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < n; ++i) {
                ids[(size_t) t * W + i] = i * 541 + t;
                full[(size_t) t * NV + i * 541 + t] = logit[(size_t) t * W + i] = g(rng);
            }
        check(cudaMemcpy(d_full, full.data(), full.size() * 4, cudaMemcpyHostToDevice), "rows");
        check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
        check(cudaMemcpy(d_logit, logit.data(), logit.size() * 4, cudaMemcpyHostToDevice), "logits");
        check(cudaMemcpy(d_n, len.data(), T * 4, cudaMemcpyHostToDevice), "lengths");
        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0), "event");
        check(cudaEventCreate(&e1), "event");
        for (const int k : {20, 64})
            for (const bool lists : {false, true}) {
                SamplerParams p;
                p.top_k = k; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 3;
                float us = 0.0f;
                for (int pass = 0; pass < 2; ++pass) {   // the first one warms up
                    check(cudaEventRecord(e0, s), "record");
                    for (int it = 0; it < 200; ++it) {
                        p.counter = (uint64_t) it;
                        if (lists) sample_lists(d_ids, d_logit, d_n, W, T, NV, p, d_o, s);
                        else sample_tokens(d_full, T, NV, nullptr, 0, p, d_o, s);
                    }
                    check(cudaEventRecord(e1, s), "record");
                    check(cudaEventSynchronize(e1), "sync");
                    check(cudaEventElapsedTime(&us, e0, e1), "elapsed");
                }
                std::printf("  bench: n_vocab %d, rows %d, top_k %d, %-28s %7.2f us per call\n", NV, T, k,
                            lists ? "lists of 370" : "whole rows", 1000.0 * (double) us / 200);
            }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    for (void* p : {(void*) d_full, (void*) d_logit, (void*) d_ids, (void*) d_n, (void*) d_o, (void*) d_hist, (void*) d_at, (void*) d_drafts,
                    (void*) d_qi, (void*) d_qp})
        cudaFree(p);
    cudaStreamDestroy(s);
    return wrong + moved + alone + host_wrong;
}

}  // namespace sampler_parity_test
