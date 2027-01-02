// src/models/museglimmer/kernels/stq_dense_ws_spec.cu - Blackwell sm_120 specialized weight-stationary STQ PAIR1
// decode kernels dispatcher and qgkv/o specializations.
#include "stq_dense_ws_spec_common.cuh"

namespace basalt::models::museglimmer::stq_detail {
namespace {

template<int G_MAX, int T_MAX, int kBlks, bool kTwoBp, bool FT, bool kUnrollHalf = true>
bool dispatch_qgkv(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grd(kTwoBp ? 136u : 272u, 1u);
    switch (a.n) {
#define CASE_QG(N) \
    case N: \
        if constexpr (kTwoBp) launch_spec_grid(stq_one_spec2_kernel<G_MAX, T_MAX, N, 8704, 6656, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        else launch_spec_grid(stq_one_spec_kernel<G_MAX, T_MAX, N, 8704, 6656, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        return true
        CASE_QG(52); CASE_QG(54); CASE_QG(56); CASE_QG(58); CASE_QG(60);
#undef CASE_QG
        default: return false;
    }
}

template<int G_MAX, int T_MAX, int kBlks, bool kTwoBp, bool FT, bool kUnrollHalf = true>
bool dispatch_o(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grd(kTwoBp ? 104u : 208u, 1u);
    switch (a.n) {
#define CASE_O(N) \
    case N: \
        if constexpr (kTwoBp) launch_spec_grid(stq_one_spec2_kernel<G_MAX, T_MAX, N, 6656, 4096, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        else launch_spec_grid(stq_one_spec_kernel<G_MAX, T_MAX, N, 6656, 4096, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        return true
        CASE_O(52); CASE_O(54); CASE_O(56); CASE_O(58); CASE_O(60);
#undef CASE_O
        default: return false;
    }
}

}  // namespace

bool has_spec_gate_up_pair(int ng, int nu) {
    switch ((ng << 8) | nu) {
        case (40 << 8) | 40: case (46 << 8) | 54: case (46 << 8) | 50: case (48 << 8) | 52:
        case (46 << 8) | 52: case (42 << 8) | 44: case (40 << 8) | 42: case (44 << 8) | 46:
        case (44 << 8) | 50: case (46 << 8) | 56: case (42 << 8) | 46: case (48 << 8) | 54:
        case (48 << 8) | 56: case (48 << 8) | 50: case (50 << 8) | 52: case (50 << 8) | 54:
        case (54 << 8) | 56:
            return true;
        default:
            return false;
    }
}

bool launch_dense_ws_spec(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.T < 1 || a.T > 64) return false;
    if (a.n_mat == 2 && a.rows == 19968 && a.K == 6656) {
        return a.T <= 24 ? launch_dense_ws_spec_gu_low(a, st)
             : a.T <= 32 ? launch_dense_ws_spec_gu_t32(a, st)
                         : launch_dense_ws_spec_gu_wide(a, st);
    }
    if (a.n_mat == 1 && a.rows == 6656 && a.K == 19968) {
        return launch_dense_ws_spec_down(a, st);
    }
    if (a.n_mat == 1 && a.rows == 8704 && a.K == 6656) {
        if (a.T <= 8) return dispatch_qgkv<1, 8, 8, false, false>(a, st);
        if (a.T <= 16) return dispatch_qgkv<2, 16, 4, true, false>(a, st);   // a full window's own: stq_dense_rows.cu
        if (a.T <= 24) return a.T == 24 ? dispatch_qgkv<3, 24, 5, false, true>(a, st)
                                        : dispatch_qgkv<3, 24, 4, false, false>(a, st);
        if (a.T <= 32) return a.T == 32 ? dispatch_qgkv<4, 32, 5, false, true>(a, st)
                                        : dispatch_qgkv<4, 32, 4, false, false>(a, st);
        if (a.T <= 48) return a.T == 48 ? dispatch_qgkv<6, 48, 4, false, true>(a, st)
                                        : dispatch_qgkv<6, 48, 4, false, false>(a, st);
        return a.T == 64 ? dispatch_qgkv<8, 64, 3, false, true>(a, st)
                         : dispatch_qgkv<8, 64, 3, false, false>(a, st);
    }
    if (a.n_mat == 1 && a.rows == 6656 && a.K == 4096) {
        if (a.T <= 8) return dispatch_o<1, 8, 8, false, false>(a, st);
        if (a.T <= 16) return dispatch_o<2, 16, 4, true, false>(a, st);   // a full window's own: stq_dense_rows.cu
        if (a.T <= 24) return a.T == 24 ? dispatch_o<3, 24, 3, true, true>(a, st)
                                        : dispatch_o<3, 24, 3, true, false>(a, st);
        if (a.T <= 32) return a.T == 32 ? dispatch_o<4, 32, 3, true, true>(a, st)
                                        : dispatch_o<4, 32, 3, true, false, false>(a, st);
        if (a.T <= 48) return a.T == 48 ? dispatch_o<6, 48, 4, false, true>(a, st)
                                        : dispatch_o<6, 48, 4, false, false>(a, st);
        return a.T == 64 ? dispatch_o<8, 64, 3, false, true>(a, st)
                         : dispatch_o<8, 64, 3, false, false>(a, st);
    }
    return false;
}

}  // namespace basalt::models::museglimmer::stq_detail
