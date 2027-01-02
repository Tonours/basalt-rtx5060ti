// src/models/qwen4exp/kernels/i8p_head_wide.inc - wide (9..32 col) i8p head kernels and launch helpers.
// Included inside basalt::kernels' anonymous namespace by i8p_head.cu.

// Single-pass 6-bit screening kernel for 9..32 columns (NTILES in {2, 3, 4}): reads each superblock's 48 KiB hi6 plane
// once in 12 KiB K-group stages, decodes each block once, and issues NTILES m16n8k32 MMAs across all columns.
template <int NTILES>
__global__ void __launch_bounds__(kTcNT, 1) i8p_screen_wide_kernel(const uint8_t* __restrict__ w,
                                                                   const float* __restrict__ sw, const int8_t* x,
                                                                   const float* xs, float* __restrict__ y, int n_out,
                                                                   int ld, int ncols, const int* __restrict__ k,
                                                                   VScratch* __restrict__ vs) {
    static_assert(NTILES >= 2 && NTILES <= 4 && kWideScreenSmem<NTILES> <= 96 * 1024,
                  "wide screen SMEM fits 99 KiB opt-in with static headroom");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int MAXC = NTILES * kCols;
    constexpr int STAGES = kWideScreenStages<NTILES>;
    constexpr int STAGE_BYTES = kWideScreenStageBytes<NTILES>;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* buf = smem;
    auto* sx = reinterpret_cast<uint32_t (*)[MAXC][8]>(smem + STAGES * STAGE_BYTES);
    __shared__ uint64_t full[STAGES], empty[STAGES];
    __shared__ int off[MAXC][2];
    __shared__ float sa[MAXC];
    __shared__ int bad[MAXC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);
    const int n_sb = n_out / i8p::kSuperRows;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            bar_init(full + s, 1);
            bar_init(empty + s, kTcCW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    if (keep != 0 && warp == kTcCW && lane == 0 && (int) blockIdx.x < n_sb) {
        bar_expect_arrive(full + 0, STAGE_BYTES);
        bulk_g2s(buf, w + (size_t) blockIdx.x * i8p::kSuperBytes, STAGE_BYTES, full + 0, pol);
    }
    pdl_wait();
    if (keep == 0) return;
    load_x_tc_wide<MAXC>(x, sx, ncols);
    if (tid < ncols) {
        sa[tid] = xs[tid];
        bad[tid] = (__float_as_uint(sa[tid]) & 0x7f800000u) == 0x7f800000u;
    }
    __syncthreads();
    for (int j = warp; j < ncols; j += kTcWarps) {
        int sum = 0, sabs = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int blk = lane + 32 * i;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int v = (int) sx[blk][j][c];
                sum = __dp4a(v, 0x01010101, sum);
                sabs = __dp4a((int) __vabs4((unsigned) v), 0x01010101, sabs);
            }
        }
        sum = __reduce_add_sync(0xffffffffu, sum);
        sabs = __reduce_add_sync(0xffffffffu, sabs);
        if (lane == 0) {
            if (!blockIdx.x) vs->high[j] = 3 * ((sum + sabs) / 2);
            off[j][0] = -128 * sum + 3 * ((sum - sabs) / 2);
            off[j][1] = -128 * sum + 3 * ((sum + sabs) / 2);
        }
    }
    __syncthreads();
    if (warp == kTcCW) {
        if (lane == 0) {
            int st = 1;
            uint32_t ph = 0;
            bool first = true;
            for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
                const uint8_t* sbp = w + (size_t) sb * i8p::kSuperBytes;
#pragma unroll
                for (int kg = 0; kg < i8p::kGroups; ++kg) {
                    if (first) { first = false; continue; }
                    bar_wait(empty + st, ph ^ 1u);
                    bar_expect_arrive(full + st, STAGE_BYTES);
                    bulk_g2s(buf + st * STAGE_BYTES, sbp + (size_t) kg * i8p::kSuperGroupHiBytes, STAGE_BYTES,
                             full + st, pol);
                    if (++st == STAGES) { st = 0; ph ^= 1u; }
                }
            }
        }
    } else {
        const int gid = lane >> 2, tid4 = lane & 3;
        const int p = ((tid4 & 1) << 1) | (tid4 >> 1);
        const bool odd = (tid4 & 1) != 0;
        const int row_a = warp * 16 + gid, row_b = row_a + 8;
        const int chunk_sb = max(1, (n_sb * kTcCW) / VTARGET);
        int sub_cnt = 0;
        float lmax[NTILES][2];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            lmax[nt][0] = __int_as_float(0xff800000);
            lmax[nt][1] = __int_as_float(0xff800000);
        }
        int st = 0;
        uint32_t ph = 0;
        for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
            int acc[NTILES][4];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0;
#pragma unroll 1
            for (int kg = 0; kg < i8p::kGroups; ++kg) {
                bar_wait(full + st, ph);
                const uint8_t* stage = buf + st * STAGE_BYTES;
                const uint8_t* ra = stage + (size_t) row_a * i8p::kGroupHiBytes;
                const uint8_t* rb = stage + (size_t) row_b * i8p::kGroupHiBytes;
#pragma unroll
                for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l) {
                    const uint8_t* ta_base = ra + kt_l * i8p::kTileHiBytes;
                    const uint8_t* tb_base = rb + kt_l * i8p::kTileHiBytes;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t na = *reinterpret_cast<const uint32_t*>(ta_base + j * 16 + p * 4);
                        const uint32_t ta = *reinterpret_cast<const uint32_t*>(ta_base + 64 + j * 8 + (p >> 1) * 4);
                        const uint32_t nb = *reinterpret_cast<const uint32_t*>(tb_base + j * 16 + p * 4);
                        const uint32_t tb = *reinterpret_cast<const uint32_t*>(tb_base + 64 + j * 8 + (p >> 1) * 4);
                        uint32_t ha0, ha1, hb0, hb1;
                        q80p::hi6(na, ta, p, ha0, ha1);
                        q80p::hi6(nb, tb, p, hb0, hb1);
                        const uint32_t exa = __shfl_xor_sync(0xffffffffu, odd ? ha0 : ha1, 1);
                        const uint32_t exb = __shfl_xor_sync(0xffffffffu, odd ? hb0 : hb1, 1);
                        const uint32_t a0 = odd ? exa : ha0, a2 = odd ? ha1 : exa;
                        const uint32_t a1 = odd ? exb : hb0, a3 = odd ? hb1 : exb;
                        const int blk = kg * 16 + kt_l * 4 + j;
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const int c = nt * kCols + gid;
                            const uint32_t b0 = c < ncols ? sx[blk][c][tid4] : 0u;
                            const uint32_t b1 = c < ncols ? sx[blk][c][4 + tid4] : 0u;
                            mma_s8(acc[nt], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                fence_reads();
                __syncwarp();
                if (lane == 0) bar_arrive(empty + st);
                if (++st == STAGES) { st = 0; ph ^= 1u; }
            }
            const int r_a = sb * i8p::kSuperRows + row_a, r_b = sb * i8p::kSuperRows + row_b;
            const float sw_a = __ldg(sw + r_a), sw_b = __ldg(sw + r_b);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int col0 = nt * kCols + 2 * tid4, col1 = col0 + 1;
                if (col0 < ncols) {
                    const int lo0 = off[col0][0], hi0 = off[col0][1];
                    const float sa0 = sa[col0];
                    y[(size_t) col0 * ld + r_a] = __int_as_float(4 * acc[nt][0] + hi0);
                    y[(size_t) col0 * ld + r_b] = __int_as_float(4 * acc[nt][2] + hi0);
                    lmax[nt][0] = fmaxf(lmax[nt][0], fmaxf(i8_value(4 * acc[nt][0] + lo0, sa0, sw_a),
                                                           i8_value(4 * acc[nt][2] + lo0, sa0, sw_b)));
                }
                if (col1 < ncols) {
                    const int lo1 = off[col1][0], hi1 = off[col1][1];
                    const float sa1 = sa[col1];
                    y[(size_t) col1 * ld + r_a] = __int_as_float(4 * acc[nt][1] + hi1);
                    y[(size_t) col1 * ld + r_b] = __int_as_float(4 * acc[nt][3] + hi1);
                    lmax[nt][1] = fmaxf(lmax[nt][1], fmaxf(i8_value(4 * acc[nt][1] + lo1, sa1, sw_a),
                                                           i8_value(4 * acc[nt][3] + lo1, sa1, sw_b)));
                }
            }
            if (++sub_cnt == chunk_sb) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
                    emit_max_pair_wide(lmax[nt][0], lmax[nt][1], bad, gid, tid4, nt * kCols, ncols, vs);
                sub_cnt = 0;
            }
        }
        if (sub_cnt > 0) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
                emit_max_pair_wide(lmax[nt][0], lmax[nt][1], bad, gid, tid4, nt * kCols, ncols, vs);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kI8pKeepMax);
    for (int c = warp; c < ncols; c += kTcWarps) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
#else
    (void) w; (void) sw; (void) x; (void) xs; (void) y; (void) n_out; (void) ld; (void) ncols; (void) k; (void) vs;
    __trap();
#endif
}

// Single-pass exact 8-bit fallback for wide i8p_vhead when *k == 0 (exits immediately when *k != 0).
template <int NTILES>
__global__ void __launch_bounds__(kTcNT, 1) i8p_exact_wide_kernel(const uint8_t* __restrict__ w,
                                                                  const float* __restrict__ sw, const int8_t* x,
                                                                  const float* xs, float* __restrict__ y, int n_rows,
                                                                  int ld, int ncols, const int* __restrict__ k) {
    static_assert(NTILES >= 2 && NTILES <= 4 && kWideExactSmem<NTILES> <= 96 * 1024,
                  "wide exact SMEM fits 99 KiB opt-in with static headroom");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int MAXC = NTILES * kCols;
    constexpr int STAGES = kWideExactStages<NTILES>;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* buf = smem;
    auto* sx = reinterpret_cast<uint32_t (*)[MAXC][8]>(smem + STAGES * kExactStageBytes);
    __shared__ uint64_t full[STAGES], empty[STAGES];
    __shared__ float sa[MAXC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);
    const int n_sb = n_rows / i8p::kSuperRows;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            bar_init(full + s, 1);
            bar_init(empty + s, kTcCW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    const auto issue = [&](uint8_t* dst, int sb, int kg, uint64_t* bar) {
        const uint8_t* sbp = w + (size_t) sb * i8p::kSuperBytes;
        bar_expect_arrive(bar, kExactStageBytes);
        bulk_g2s(dst, sbp + (size_t) kg * i8p::kSuperGroupHiBytes, i8p::kSuperGroupHiBytes, bar, pol);
        bulk_g2s(dst + i8p::kSuperGroupHiBytes, sbp + i8p::kSuperLowOff + (size_t) kg * i8p::kSuperGroupLowBytes,
                 i8p::kSuperGroupLowBytes, bar, pol);
    };
    if (keep == 0 && warp == kTcCW && lane == 0 && (int) blockIdx.x < n_sb) issue(buf, (int) blockIdx.x, 0, full + 0);
    pdl_wait();
    if (keep != 0) return;
    load_x_tc_wide<MAXC>(x, sx, ncols);
    if (tid < ncols) sa[tid] = xs[tid];
    __syncthreads();
    if (warp == kTcCW) {
        if (lane == 0) {
            int st = 1;
            uint32_t ph = 0;
            bool first = true;
            for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
#pragma unroll
                for (int kg = 0; kg < i8p::kGroups; ++kg) {
                    if (first) { first = false; continue; }
                    bar_wait(empty + st, ph ^ 1u);
                    issue(buf + st * kExactStageBytes, sb, kg, full + st);
                    if (++st == STAGES) { st = 0; ph ^= 1u; }
                }
            }
        }
        return;
    }
    const int gid = lane >> 2, tid4 = lane & 3;
    const int p = ((tid4 & 1) << 1) | (tid4 >> 1);
    const bool odd = (tid4 & 1) != 0;
    const int row_a = warp * 16 + gid, row_b = row_a + 8;
    int st = 0;
    uint32_t ph = 0;
    for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
        int acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0;
#pragma unroll 1
        for (int kg = 0; kg < i8p::kGroups; ++kg) {
            bar_wait(full + st, ph);
            const uint8_t* stage = buf + st * kExactStageBytes;
            const uint8_t* ra = stage + (size_t) row_a * i8p::kGroupHiBytes;
            const uint8_t* rb = stage + (size_t) row_b * i8p::kGroupHiBytes;
            const uint8_t* la_row = stage + i8p::kSuperGroupHiBytes + (size_t) row_a * i8p::kGroupLowBytes;
            const uint8_t* lb_row = stage + i8p::kSuperGroupHiBytes + (size_t) row_b * i8p::kGroupLowBytes;
#pragma unroll
            for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l) {
                const uint8_t* ta_base = ra + kt_l * i8p::kTileHiBytes;
                const uint8_t* tb_base = rb + kt_l * i8p::kTileHiBytes;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int lb_i = kt_l * 4 + j;
                    const int blk = kg * 16 + lb_i;
                    const uint32_t na = *reinterpret_cast<const uint32_t*>(ta_base + j * 16 + p * 4);
                    const uint32_t ta = *reinterpret_cast<const uint32_t*>(ta_base + 64 + j * 8 + (p >> 1) * 4);
                    const uint32_t la = *reinterpret_cast<const uint32_t*>(la_row + lb_i * 8 + (p >> 1) * 4);
                    const uint32_t nb = *reinterpret_cast<const uint32_t*>(tb_base + j * 16 + p * 4);
                    const uint32_t tb = *reinterpret_cast<const uint32_t*>(tb_base + 64 + j * 8 + (p >> 1) * 4);
                    const uint32_t lb = *reinterpret_cast<const uint32_t*>(lb_row + lb_i * 8 + (p >> 1) * 4);
                    int qa0, qa1, qb0, qb1;
                    q80p::codes(na, ta, la, p, qa0, qa1);
                    q80p::codes(nb, tb, lb, p, qb0, qb1);
                    const uint32_t exa = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t) qa0 : (uint32_t) qa1, 1);
                    const uint32_t exb = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t) qb0 : (uint32_t) qb1, 1);
                    const uint32_t a0 = odd ? exa : (uint32_t) qa0, a2 = odd ? (uint32_t) qa1 : exa;
                    const uint32_t a1 = odd ? exb : (uint32_t) qb0, a3 = odd ? (uint32_t) qb1 : exb;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int c = nt * kCols + gid;
                        const uint32_t b0 = c < ncols ? sx[blk][c][tid4] : 0u;
                        const uint32_t b1 = c < ncols ? sx[blk][c][4 + tid4] : 0u;
                        mma_s8(acc[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            fence_reads();
            __syncwarp();
            if (lane == 0) bar_arrive(empty + st);
            if (++st == STAGES) { st = 0; ph ^= 1u; }
        }
        const int r_a = sb * i8p::kSuperRows + row_a, r_b = sb * i8p::kSuperRows + row_b;
        const float sw_a = __ldg(sw + r_a), sw_b = __ldg(sw + r_b);
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * kCols + 2 * tid4, col1 = col0 + 1;
            if (col0 < ncols) {
                const float sa0 = sa[col0];
                y[(size_t) col0 * ld + r_a] = i8_value(acc[nt][0], sa0, sw_a);
                y[(size_t) col0 * ld + r_b] = i8_value(acc[nt][2], sa0, sw_b);
            }
            if (col1 < ncols) {
                const float sa1 = sa[col1];
                y[(size_t) col1 * ld + r_a] = i8_value(acc[nt][1], sa1, sw_a);
                y[(size_t) col1 * ld + r_b] = i8_value(acc[nt][3], sa1, sw_b);
            }
        }
    }
#else
    (void) w; (void) sw; (void) x; (void) xs; (void) y; (void) n_rows; (void) ld; (void) ncols; (void) k;
    __trap();
#endif
}

template <int NTILES>
void grids_wide(int& screen, int& exact, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][3];
    const int dev = opt_in_device("i8p head");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(i8p_screen_wide_kernel<NTILES>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, kWideScreenSmem<NTILES>),
                         "i8p screen wide");
            opt_in_check(cudaFuncSetAttribute(i8p_exact_wide_kernel<NTILES>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, kWideExactSmem<NTILES>),
                         "i8p exact wide");
            int sms = 0, a = 0, e = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_wide_kernel<NTILES>, kTcNT,
                                                          kWideScreenSmem<NTILES>);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&e, i8p_exact_wide_kernel<NTILES>, kTcNT,
                                                          kWideExactSmem<NTILES>);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<kCols, true>, NT, 0);
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (e > 0 ? e : 1);
            g[dev][2] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    exact = g[dev][1];
    rows = g[dev][2];
}

void launch_rows_wide(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, int per_block, int grid,
                      int nc, int col0, const int* k, const VScratch* vs, cudaStream_t s) {
    const auto run = [&](auto kernel) {
        launch_pdl(kernel, dim3((unsigned) grid), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, ld,
                   (const int32_t*) nullptr, per_block, k, vs, col0);
    };
    switch (nc) {
        case 1: run(i8p_rows_kernel<1, true>); break;
        case 2: run(i8p_rows_kernel<2, true>); break;
        case 3: run(i8p_rows_kernel<3, true>); break;
        case 4: run(i8p_rows_kernel<4, true>); break;
        case 5: run(i8p_rows_kernel<5, true>); break;
        case 6: run(i8p_rows_kernel<6, true>); break;
        case 7: run(i8p_rows_kernel<7, true>); break;
        default: run(i8p_rows_kernel<8, true>); break;
    }
}

template <int NTILES>
void launch_wide(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, int ncols, const int* k,
                 VScratch* vs, cudaStream_t s) {
    int screen = 0, exact = 0, grid = 0;
    grids_wide<NTILES>(screen, exact, grid);
    launch_pdl(i8p_screen_wide_kernel<NTILES>, dim3((unsigned) screen), dim3(kTcNT), kWideScreenSmem<NTILES>, s, w, sw,
               x.codes, x.scales, y, n_rows, ld, ncols, k, vs);
    if ((long long) grid * kListCap < n_rows) grid = (n_rows + kListCap - 1) / kListCap;
    const int per_block = (n_rows + grid - 1) / grid;
    grid = (n_rows + per_block - 1) / per_block;
    for (int c0 = 0; c0 < ncols; c0 += kCols) {
        const int nc = std::min(kCols, ncols - c0);
        const Act xc{x.codes + (size_t) c0 * i8p::kIn, x.scales + c0};
        float* yc = y + (size_t) c0 * ld;
        launch_rows_wide(w, sw, xc, yc, n_rows, ld, per_block, grid, nc, c0, k, (const VScratch*) vs, s);
    }
    const int n_sb = n_rows / i8p::kSuperRows;
    const int eg = std::min(exact, std::max(n_sb, 1));
    launch_pdl(i8p_exact_wide_kernel<NTILES>, dim3((unsigned) eg), dim3(kTcNT), kWideExactSmem<NTILES>, s, w, sw,
               x.codes, x.scales, y, n_rows, ld, ncols, k);
}

void launch_vhead_wide(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, int ncols, const int* k,
                       VScratch* vs, cudaStream_t s) {
    if (ncols <= 2 * kCols) launch_wide<2>(w, sw, x, y, n_rows, ld, ncols, k, vs, s);
    else if (ncols <= 3 * kCols) launch_wide<3>(w, sw, x, y, n_rows, ld, ncols, k, vs, s);
    else launch_wide<4>(w, sw, x, y, n_rows, ld, ncols, k, vs, s);
}

