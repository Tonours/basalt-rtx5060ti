// src/models/museglimmer/kernels/stq_dense_internal.cuh - internal declarations shared between stq_dense.cu
// (T = 1..8 decode + input/output/SwiGLU stages), stq_dense_ws.cu and stq_dense_ws_spec.cu (T = 9..64 weight-stationary
// decode) and stq_dense_rows.cu (a full window, T = 16).
#pragma once

#include "stq_pair_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

constexpr int kDecodeWarps = 4;

// Each group of four lanes writes four token pairs for one row.
// XOR the two bits that select the pair into the row's
// high bits: both fragment stores and full 32-row reduction loads use all banks.
__device__ __forceinline__ int partial_col(int token, int row) {
    return row ^ ((token & 6) << 2);
}

/// Cached SM count of the current CUDA device (lock-free, safe inside CUDA Graph capture).
inline int current_device_sm_count() {
    static std::atomic<int> cache[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return 70;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
            n = attr;
            cache[dev].store(n, std::memory_order_relaxed);
        } else {
            n = 70;
        }
    }
    return n;
}

struct DenseRowsArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int K, rows, T, n, n_mat;
    uint32_t mult, mask0, mask1;
    // The second matrix's rate (a lone launch or a same-rate dual carries m0's): a mixed-rate dual decodes each
    // matrix at its own rate. Appended last so w0/w1 keep their parameter offsets.
    int n1;
    uint32_t mult1, mask0_1, mask1_1;
};

/// One matrix's PAIR1 decode parameters (a mixed-rate dual's two matrices differ).
struct PairParams {
    uint32_t mult, mask0, mask1;
};

// Compile-time vs runtime PAIR1 decoder policies so one stage body serves static (hot rates) and dynamic rates; the
// dynamic policy resolves the rate and decode parameters per matrix (m = 0: w0, m = 1: w1) of a dual launch.
template<int N>
struct StaticDecodePolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDecodePolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, af);
    }
};

/// Launches the T = 9..64 weight-stationary dense STQ decode kernels (implemented in stq_dense_ws.cu).
void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st);

/// Cached max shared memory per SM of the current CUDA device (lock-free, safe inside CUDA Graph capture).
inline int current_device_smem_per_sm() {
    static std::atomic<int> cache[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return 102400;
    int smem = cache[dev].load(std::memory_order_relaxed);
    if (smem > 0) return smem;
    if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess || smem <= 0)
        smem = 102400;
    cache[dev].store(smem, std::memory_order_relaxed);
    return smem;
}

/// Returns true if (gate_n, up_n) has a double-static specialized kernel for (rows=19968, K=6656).
bool has_spec_gate_up_pair(int ng, int nu);

/// Specialized constant-dimension weight-stationary dispatcher for Muse Glimmer shapes (returns true if handled).
bool launch_dense_ws_spec(const DenseRowsArgs& a, cudaStream_t st);

/// The kernels of a full window (T = 16) on Muse Glimmer's shapes (returns true if handled). They leave the sums of K's quarters,
/// or of its halves for a pair of matrices, in a.out, [parts][n_mat][T][rows]; dense_rows_parts is a launch's count, 1 when they do
/// not take it.
bool launch_dense_rows(const DenseRowsArgs& a, cudaStream_t st);
int dense_rows_parts(const DenseRowsArgs& a);

}  // namespace basalt::models::museglimmer::stq_detail
