// src/models/mistral5/tp_experts_sparse.hpp - Unified col-major W_down across RAM, GPU VRAM, and prefill staging.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace basalt::models::mistral5::tp_ex_sparse {

// Permutes every RAM layer's W_down in place into 32-column-major groups BEFORE initial VRAM fill so RAM, GPU 0/1
// VRAM (native_down_colmajor_sparse_kernel), and prefill staging (moe_mxfp8::Product::colmajor_w4) share the exact
// same col-major bytes with zero GPU unpermuting anywhere.
inline bool enable_sparse_down(int NL, int NE, int width, int n_ff_exp, const std::vector<uint64_t>& blob_bytes,
                               std::vector<core::RamAllocation>& ram, std::vector<kernels::cpu::NativeFmt>& fmt,
                               size_t& down_off_out, size_t& down_bytes_out) {
    if (!(kernels::cpu::cpu_avx512_ok() || kernels::cpu::cpu_avx2_ok()) || !kernels::cpu::mxfp4_sparse_down_fits(width, n_ff_exp))
        return false;
    const size_t db = (size_t) width * (size_t) (n_ff_exp / 32) * 17;   // one MXFP4 W_down [width][n_ff_exp]
    const size_t up_b = (size_t) n_ff_exp * (size_t) (width / 32) * 17;
    for (int l = 0; l < NL; ++l)
        if (blob_bytes[(size_t) l] != up_b + db) return false;

    struct Chunk { int layer; int e0; int e1; };
    std::vector<Chunk> chunks;
    chunks.reserve((size_t) NL * (size_t) ((NE + 15) / 16));
    for (int l = 0; l < NL; ++l)
        for (int e0 = 0; e0 < NE; e0 += 16)
            chunks.push_back({l, e0, std::min(NE, e0 + 16)});
    const auto topo = platform::detect_cpu_topology(/*skip_first=*/false, platform::CpuAffinity::All);
    const int phys = (int) topo.worker_cores.size();
    const int n_thr = (int) std::min<size_t>(
        (size_t) std::clamp(phys > 0 ? phys : (int) std::thread::hardware_concurrency(), 1, 16), chunks.size());
    std::atomic<size_t> next_c{0};
    auto run = [&] {
        for (size_t ci; (ci = next_c.fetch_add(1, std::memory_order_relaxed)) < chunks.size();) {
            const Chunk& ch = chunks[ci];
            uint8_t* base = ram[(size_t) ch.layer].data();
            const uint64_t bb = blob_bytes[(size_t) ch.layer];
            for (int e = ch.e0; e < ch.e1; ++e)
                kernels::cpu::mxfp4_permute_down_colmajor_stream(base + (size_t) e * bb + up_b, width, n_ff_exp);
        }
    };
    std::vector<std::thread> ths;
    ths.reserve((size_t) std::max(0, n_thr - 1));
    for (int t = 1; t < n_thr; ++t) ths.emplace_back(run);
    run();
    for (std::thread& th : ths) th.join();
    for (kernels::cpu::NativeFmt& f : fmt) f.sparse_down = true;
    down_off_out = up_b;
    down_bytes_out = db;
    basalt::log::info("basalt mistral5",
                      "tensor-mode experts: unified col-major sparse W_down enabled (RAM + GPU decode + prefill, %d layers, %d threads)",
                      NL, n_thr);
    return true;
}

}  // namespace basalt::models::mistral5::tp_ex_sparse
