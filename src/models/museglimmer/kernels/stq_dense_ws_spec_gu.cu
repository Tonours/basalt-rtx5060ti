// src/models/museglimmer/kernels/stq_dense_ws_spec_gu.cu - specialized STQ PAIR1 gate+up decode kernels (T<=24).
#include "stq_dense_ws_spec_common.cuh"

namespace basalt::models::museglimmer::stq_detail {
namespace {

template<int G_MAX, int T_MAX, int kBlks, bool kTwoBp, bool FT, bool kUnrollHalf = true>
bool dispatch_gu_pair(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grd(kTwoBp ? 624u : 1248u, 1u);
    const int key = (a.n << 8) | a.n1;
    switch (key) {
#define CASE_GU(NG, NU) \
    case ((NG) << 8) | (NU): \
        if constexpr (kTwoBp) launch_spec_grid(stq_gu_spec2_kernel<G_MAX, T_MAX, NG, NU, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        else launch_spec_grid(stq_gu_spec_kernel<G_MAX, T_MAX, NG, NU, kBlks, FT, kUnrollHalf>, grd, kBlks, 0, st, a); \
        return true
        CASE_GU(40, 40);
        CASE_GU(46, 54);
        CASE_GU(46, 50);
        CASE_GU(48, 52);
        CASE_GU(46, 52);
        CASE_GU(42, 44);
        CASE_GU(40, 42);
        CASE_GU(44, 46);
        CASE_GU(44, 50);
        CASE_GU(46, 56);
        CASE_GU(42, 46);
        CASE_GU(48, 54);
        CASE_GU(48, 56);
        CASE_GU(48, 50);
        CASE_GU(50, 52);
        CASE_GU(50, 54);
        CASE_GU(54, 56);
#undef CASE_GU
        default: return false;
    }
}

}  // namespace

bool launch_dense_ws_spec_gu_low(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.T <= 8) return dispatch_gu_pair<1, 8, 6, false, false>(a, st);
    if (a.T <= 16) return dispatch_gu_pair<2, 16, 4, true, false>(a, st);   // a full window's own: stq_dense_rows.cu
    return a.T == 24 ? dispatch_gu_pair<3, 24, 3, true, true>(a, st)
                     : dispatch_gu_pair<3, 24, 3, true, false>(a, st);
}

}  // namespace basalt::models::museglimmer::stq_detail
