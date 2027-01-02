// src/models/museglimmer/kernels/stq_dense_ws_spec_down.cu - specialized STQ PAIR1 ffn_down decode kernels (6656x19968).
#include "stq_dense_ws_spec_common.cuh"

namespace basalt::models::museglimmer::stq_detail {
namespace {

template<int G_MAX, int T_MAX, int kBlks, bool kTwoBp, bool FT, bool kUnrollHalf = true>
bool dispatch_down(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grd(kTwoBp ? 104u : 208u, 1u);
    switch (a.n) {
#define CASE_DN(N) \
    case N: \
        if constexpr (kTwoBp) launch_spec_grid(stq_one_spec2_kernel<G_MAX, T_MAX, N, 6656, 19968, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        else launch_spec_grid(stq_one_spec_kernel<G_MAX, T_MAX, N, 6656, 19968, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        return true
        CASE_DN(40); CASE_DN(42); CASE_DN(44); CASE_DN(46); CASE_DN(48);
        CASE_DN(50); CASE_DN(52); CASE_DN(54); CASE_DN(56); CASE_DN(58);
#undef CASE_DN
        default: return false;
    }
}

}  // namespace

bool launch_dense_ws_spec_down(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.T <= 8) return dispatch_down<1, 8, 4, true, false>(a, st);
    if (a.T <= 16) return dispatch_down<2, 16, 4, true, false>(a, st);   // a full window's own: stq_dense_rows.cu
    if (a.T <= 24) return a.T == 24 ? dispatch_down<3, 24, 3, true, true>(a, st)
                                    : dispatch_down<3, 24, 3, true, false>(a, st);
    if (a.T <= 32) return a.T == 32 ? dispatch_down<4, 32, 3, true, true>(a, st)
                                    : dispatch_down<4, 32, 3, true, false>(a, st);
    if (a.T <= 48) return a.T == 48 ? dispatch_down<6, 48, 4, false, true>(a, st)
                                    : dispatch_down<6, 48, 4, false, false>(a, st);
    return a.T == 64 ? dispatch_down<8, 64, 3, false, true>(a, st)
                     : dispatch_down<8, 64, 3, false, false>(a, st);
}

}  // namespace basalt::models::museglimmer::stq_detail
