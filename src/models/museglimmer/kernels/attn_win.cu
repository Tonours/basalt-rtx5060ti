// src/models/museglimmer/kernels/attn_win.cu - the decode attention's chunks (attn_split.cuh) over a window layer's fp16 ring.
//
// A block takes one chunk of up to 8 rows of one segment for the query heads of one key/value head: a warp a row, its 16
// heads the products' rows. Keys stream in tiles of 16 on a fixed grid of positions, kStages of them held, staged once for the
// block. A query is its fp16 rounding and what the rounding leaves; the softmax is online, in fp32, base 2. A tree window's
// rows share the tiles under the window's first position; the tiles the window itself reaches are read through each row's
// own cells.
#include "attn_frag.cuh"
#include "attn_split.cuh"
#include "basalt/kernels/pdl.hpp"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int kRowsBlock = 8;                           // warps per block (256 threads); RG=8 takes 1 row/warp
constexpr int kRowsBlock16 = 16;                        // wide block: 8 warps x 2 rows/warp = 16 rows/block (256 threads)
constexpr int kTile = 16, kGroups = kTile / 8;          // keys a tile, and a product's 8 columns in it
constexpr int kSteps = kQuerySteps;                     // a score's products
constexpr int kStages = 3;
constexpr int kRow = 2 * (HD + 8);                      // bytes of a staged row, padded: ldmatrix without bank conflicts
constexpr int kSide = kTile * kRow, kStage = 2 * kSide; // a tile's keys (or values), then both
constexpr int kSmem = kStages * kStage + (int) sizeof(int[kRowsBlock]);   // the stages, then last_cell's
// RG=16 SMEM layout: 3 stages (25.5 KiB) + 16-row Q residual halves (64 KiB) + last_cell (32 B) = 89.53 KiB <= 99 KiB
constexpr int kQloAt16 = kStages * kStage;
constexpr int kQloBytes16 = kRowsBlock16 * kSteps * 32 * 16;
constexpr int kLastAt16 = kQloAt16 + kQloBytes16;
constexpr int kSmem16 = kLastAt16 + (int) sizeof(int[kRowsBlock]);
static_assert(kQloAt16 % 16 == 0 && kSmem16 <= 99 * 1024, "RG=16 window decode block fits within dynamic shared memory");
constexpr float kShift = 4.f;                           // the weights carry 2^-4: a tile's 16 of them sum to one at most
constexpr Cut kCut = cut_of(KvType::F16, 1);
static_assert(kTile - 1 + kRows <= kStages * kTile, "a tree window's own cells fit in the stages");

struct WinArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    const int32_t* tree = nullptr;   // the rows' key tables (kernels.hpp kTreeSlots), or null
    float* out = nullptr;            // the scratch
    int rows = 0, n_head = 0, n_kv = 0, window = 0;
    KvSegs kv;
    RowGroups g;                     // of at most kRowsBlock rows
};
static_assert(sizeof(WinArgs) <= 4096, "WinArgs fits in standard CUDA parameter space");

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// A lane's part of its row's queries (attn_split.cuh): fp16, and the fp16 rest.
struct Query {
    unsigned hi[kSteps][4], lo[kSteps][4];
};
__device__ __forceinline__ void load_query(Query& q, const float* group, int lane) {
    const auto load = [&](unsigned (&w)[4], int step) {
        const uint4 v = *reinterpret_cast<const uint4*>(group + query_words(step, lane));
        w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
    };
#pragma unroll
    for (int s = 0; s < kSteps; ++s) load(q.hi[s], s), load(q.lo[s], kQuerySteps + s);
}

// The tile's scores.
template <class At>
__device__ __forceinline__ void score(float (&s)[kGroups][4], const Query& q, const At& at) {
    unsigned rest[kGroups][2];
#pragma unroll
    for (int n = 0; n < kGroups; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f, rest[n][0] = rest[n][1] = 0u;
    for_seq<kSteps>([&]<int step>() {
        unsigned b[4];
        at.template keys<0, step>(b);
        mma16816(s[0], q.hi[step], b[0], b[1]);
        mma16816(s[1], q.hi[step], b[2], b[3]);
        mma16816(rest[0], q.lo[step], b[0], b[1]);
        mma16816(rest[1], q.lo[step], b[2], b[3]);
    });
#pragma unroll
    for (int n = 0; n < kGroups; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float2 x = unpack_h2(rest[n][e]);
            s[n][2 * e] += x.x, s[n][2 * e + 1] += x.y;
        }
}

// The segment's ring for key/value head h: a position's keys and values. `base` is a multiple of the ring's length no key of the
// block is under, nor two lengths over.
struct Ring {
    const uint8_t *k, *v;
    uint32_t ks, vs;   // bytes from a cell to the next
    int cap, base;
    __device__ __forceinline__ size_t cell(int key) const {
        const int c = key - base;
        return (size_t) (c >= cap ? c - cap : c);
    }
    // Positions tile * kTile .. + kTile - 1 (the ones in [lo, hi]; the others zeros) into the stage at `to`, 16 bytes a copy.
    __device__ __forceinline__ void load(int tile, unsigned to, int lo, int hi, int tid) const {
#pragma unroll
        for (int i = tid; i < 2 * kTile * 16; i += 32 * kRowsBlock) {
            const int row = (i >> 4) & (kTile - 1), part = 16 * (i & 15), key = tile * kTile + row;
            const bool value = i >= kTile * 16, ok = key >= lo && key <= hi;
            const size_t c = ok ? cell(key) : 0u;
            cp16(to + (value ? kSide : 0) + row * kRow + part, (value ? v + c * vs : k + c * ks) + part, ok);
        }
    }
};

__global__ void __launch_bounds__(32 * kRowsBlock, 1) attn_win_kernel(WinArgs a) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();   // not before the wait: the merge reads its gate as it starts
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int gi = blockIdx.x, ch = blockIdx.y, h = blockIdx.z, r0 = a.g.r0[gi], rn = a.g.rn[gi];
    const ChunkKeys keys = chunk_keys(a.pos + r0, rn, warp, a.window, kCut, ch);
    if (keys.max < 0) return;
    const bool on = keys.hi >= 0;   // this warp has a row, and the row this chunk
    const int r = warp < rn ? r0 + warp : r0;
    const int t0 = keys.min / kTile, t1 = keys.max / kTile, w0 = keys.lo / kTile, w1 = keys.hi / kTile;
    // the tiles every row reads in the same cells end under a tree window's first position
    const int32_t* tree = a.tree ? a.tree + (size_t) r * kTreeSlots : nullptr;
    const int own = tree ? tree[0] / kTile : INT_MAX, s1 = min(t1, own - 1);

    const SegKv c = a.kv.c[a.g.seg[gi]];
    const uint32_t cell = (uint32_t) kv_cell_bytes(KvType::F16, a.n_kv, HD);
    Ring ring;
    ring.k = static_cast<const uint8_t*>(c.k) + h * 2 * HD, ring.v = static_cast<const uint8_t*>(c.v) + h * 2 * HD;
    ring.ks = c.cs ? (uint32_t) c.cs : cell, ring.vs = c.vcs ? (uint32_t) c.vcs : cell;
    ring.cap = (int) c.cap, ring.base = min(t0, own) * kTile / ring.cap * ring.cap;   // under every tile staged
    const unsigned base = smem_base(sm);
    const auto stage = [&](int slot) { return base + slot * kStage; };
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
        if (t0 + i <= s1) ring.load(t0 + i, stage(i), keys.min, keys.max, tid);
        cp_commit();
    }
    Query q;
    load_query(q, a.q + ((size_t) r * a.n_head + h * kMaxGroup) * HD, lane);
    Running run;
    clear(run);
    const float unit[2] = {kLog2e, kLog2e};
    // the lane's rows in a tile: of keys (ldmatrix's four fragments: two halves of 8 keys, 8 channels each) and of values
    // (transposed)
    const int krow = (lane & 7) + ((lane >> 4) << 3), vrow = lane & 15;
    const unsigned kbyte = 16 * ((lane >> 3) & 1), vbyte = kSide + 16 * (lane >> 4);
    const auto attend = [&](int tile, const auto& at) {
        float s[kGroups][4], old[2];
        score(s, q, at);
        if (tile == w0 || tile == w1) mask(s, tile * kTile, t, keys);
        soften(s, old, run, unit, kShift);
        mix(s, old, run, at);
    };

    int slot = 0;
#pragma unroll 1
    for (int tile = t0; tile <= s1; ++tile) {
        cp_wait<kStages - 2>();
        __syncthreads();   // the tile is in, and no warp reads the one its successors' rows go over
        if (tile + kStages - 1 <= s1) ring.load(tile + kStages - 1, stage(slot == 0 ? kStages - 1 : slot - 1), keys.min, keys.max, tid);
        cp_commit();
        if (on && tile >= w0 && tile <= w1) attend(tile, TileRows<kRow, kRow>{stage(slot) + krow * kRow + kbyte, 0u, stage(slot) + vrow * kRow + vbyte});
        slot = slot == kStages - 1 ? 0 : slot + 1;
    }

    if (own <= t1) {   // the window's own tiles: every cell they reach, then each row through its table
        cp_wait<0>();
        const int first = own * kTile;   // past last_cell's barrier no warp reads the shared tiles any more
        const int last = last_cell<kRowsBlock>(tree, a.pos[r], lane, warp, reinterpret_cast<int*>(sm + kStages * kStage));
#pragma unroll
        for (int i = 0; i < kStages; ++i)
            if (first + i * kTile <= last) ring.load(own + i, stage(i), first, last, tid);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        if (on)
#pragma unroll 1
            for (int tile = max(w0, own); tile <= w1; ++tile) {
                const auto row = [&](int key) {   // where the cell of the row's key is staged
                    const int i = (int) tree_cell(tree, min(max(tile * kTile + key, keys.lo), keys.hi)) - first;
                    return stage(i / kTile) + (i % kTile) * kRow;
                };
                attend(tile, OwnRows<kGroups>{{row(krow) + kbyte}, {}, {row(vrow) + vbyte}});
            }
    }
    if (on) store_chunk(run, a.out, part_ml(a.rows, a.n_head), (size_t) r * a.n_head + h * kMaxGroup + g, ch, t);
}

template <int Off>
__device__ __forceinline__ void lds4(unsigned (&r)[4], unsigned p) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4 + %5];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(Off));
}
template <int Off>
__device__ __forceinline__ void sts4(unsigned p, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("st.shared.v4.b32 [%0 + %1], {%2,%3,%4,%5};"
                 ::"r"(p), "n"(Off), "r"(r0), "r"(r1), "r"(r2), "r"(r3));
}

struct QueryHi {
    unsigned hi[kSteps][4];
};
__device__ __forceinline__ void load_query_rg16(QueryHi& qhi, unsigned qlo_row, const float* group, int lane) {
    for_seq<kSteps>([&]<int s>() {
        const uint4 vh = *reinterpret_cast<const uint4*>(group + query_words(s, lane));
        qhi.hi[s][0] = vh.x, qhi.hi[s][1] = vh.y, qhi.hi[s][2] = vh.z, qhi.hi[s][3] = vh.w;
        const uint4 vl = *reinterpret_cast<const uint4*>(group + query_words(kQuerySteps + s, lane));
        sts4<s * 512>(qlo_row, vl.x, vl.y, vl.z, vl.w);
    });
}

template <class At>
__device__ __forceinline__ void score_rg16(float (&s)[kGroups][4], const QueryHi& qhi, unsigned qlo_row, const At& at) {
    unsigned rest[kGroups][2];
#pragma unroll
    for (int n = 0; n < kGroups; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f, rest[n][0] = rest[n][1] = 0u;
    for_seq<kSteps>([&]<int step>() {
        unsigned b[4], qlo[4];
        at.template keys<0, step>(b);
        lds4<step * 512>(qlo, qlo_row);
        mma16816(s[0], qhi.hi[step], b[0], b[1]);
        mma16816(s[1], qhi.hi[step], b[2], b[3]);
        mma16816(rest[0], qlo, b[0], b[1]);
        mma16816(rest[1], qlo, b[2], b[3]);
    });
#pragma unroll
    for (int n = 0; n < kGroups; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float2 x = unpack_h2(rest[n][e]);
            s[n][2 * e] += x.x, s[n][2 * e + 1] += x.y;
        }
}

// Wide RG=16 kernel for T>=32 / multi-session SWA batches where RG=16 still fills all 36 SMs (ngrp16*chunks*n_kv >= 36):
// 8 warps (256 threads) handle 2 rows/warp with q.lo staged in SMEM (64 KiB; total SMEM 89.53 KiB <= 99 KiB).
__global__ void __launch_bounds__(32 * kRowsBlock, 1) attn_win_kernel_rg16(WinArgs a) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int gi = blockIdx.x, ch = blockIdx.y, h = blockIdx.z, r0 = a.g.r0[gi], rn = a.g.rn[gi];

    int kmin = INT_MAX, kmax = -1;
    int wlo[2] = {0, 0}, whi[2] = {-1, -1};
#pragma unroll 1
    for (int j = 0; j < rn; ++j) {
        const Split sp = split_of(a.pos[r0 + j], a.window, kCut);
        const int at = ch * sp.len;
        if (at >= sp.n) continue;
        const int lo = sp.lo + at, hi = sp.lo + min(at + sp.len, sp.n) - 1;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (j == warp) wlo[0] = lo, whi[0] = hi;
        if (j == warp + kRowsBlock) wlo[1] = lo, whi[1] = hi;
    }
    if (kmax < 0) return;

    const bool on[2] = {whi[0] >= 0, whi[1] >= 0};
    const int r[2] = {warp < rn ? r0 + warp : r0, warp + kRowsBlock < rn ? r0 + warp + kRowsBlock : r0};
    const int t0 = kmin / kTile, t1 = kmax / kTile;
    const int w0[2] = {wlo[0] / kTile, wlo[1] / kTile};
    const int w1[2] = {whi[0] / kTile, whi[1] / kTile};
    const int32_t* tree[2] = {a.tree ? a.tree + (size_t) r[0] * kTreeSlots : nullptr,
                              a.tree ? a.tree + (size_t) r[1] * kTreeSlots : nullptr};
    const int own = tree[0] ? tree[0][0] / kTile : INT_MAX, s1 = min(t1, own - 1);

    const SegKv c = a.kv.c[a.g.seg[gi]];
    const uint32_t cell = (uint32_t) kv_cell_bytes(KvType::F16, a.n_kv, HD);
    Ring ring;
    ring.k = static_cast<const uint8_t*>(c.k) + h * 2 * HD, ring.v = static_cast<const uint8_t*>(c.v) + h * 2 * HD;
    ring.ks = c.cs ? (uint32_t) c.cs : cell, ring.vs = c.vcs ? (uint32_t) c.vcs : cell;
    ring.cap = (int) c.cap, ring.base = min(t0, own) * kTile / ring.cap * ring.cap;
    const unsigned base = smem_base(sm);
    const auto stage = [&](int slot) { return base + slot * kStage; };
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
        if (t0 + i <= s1) ring.load(t0 + i, stage(i), kmin, kmax, tid);
        cp_commit();
    }

    QueryHi qhi[2];
    const unsigned qlo_row[2] = {base + kQloAt16 + (warp * (kSteps * 32) + lane) * 16,
                                 base + kQloAt16 + ((warp + kRowsBlock) * (kSteps * 32) + lane) * 16};
    for_seq<2>([&]<int p>() {
        load_query_rg16(qhi[p], qlo_row[p], a.q + ((size_t) r[p] * a.n_head + h * kMaxGroup) * HD, lane);
    });
    Running run[2];
    clear(run[0]);
    clear(run[1]);
    const float unit[2] = {kLog2e, kLog2e};
    const int krow = (lane & 7) + ((lane >> 4) << 3), vrow = lane & 15;
    const unsigned kbyte = 16 * ((lane >> 3) & 1), vbyte = kSide + 16 * (lane >> 4);
    const auto attend = [&]<int p, class At>(int tile, const At& at) {
        float s[kGroups][4], old[2];
        score_rg16(s, qhi[p], qlo_row[p], at);
        if (tile == w0[p] || tile == w1[p]) mask(s, tile * kTile, t, ChunkKeys{kmin, kmax, wlo[p], whi[p]});
        soften(s, old, run[p], unit, kShift);
        mix(s, old, run[p], at);
    };

    int slot = 0;
#pragma unroll 1
    for (int tile = t0; tile <= s1; ++tile) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (tile + kStages - 1 <= s1) ring.load(tile + kStages - 1, stage(slot == 0 ? kStages - 1 : slot - 1), kmin, kmax, tid);
        cp_commit();
        const TileRows<kRow, kRow> tr{stage(slot) + krow * kRow + kbyte, 0u, stage(slot) + vrow * kRow + vbyte};
        for_seq<2>([&]<int p>() {
            if (on[p] && tile >= w0[p] && tile <= w1[p]) attend.template operator()<p>(tile, tr);
        });
        slot = slot == kStages - 1 ? 0 : slot + 1;
    }

    if (own <= t1) {
        cp_wait<0>();
        const int first = own * kTile;
        int my_max = __reduce_max_sync(0xffffffffu, (int) tree_cell(tree[0], min(tree[0][0] + lane, a.pos[r[0]])));
        if (warp + kRowsBlock < rn)
            my_max = max(my_max, __reduce_max_sync(0xffffffffu, (int) tree_cell(tree[1], min(tree[1][0] + lane, a.pos[r[1]]))));
        int* of_warp = reinterpret_cast<int*>(sm + kLastAt16);
        of_warp[warp] = my_max;
        __syncthreads();
        const int last = tree_reduce<kRowsBlock>([&](int w) { return of_warp[w]; }, [](int x, int y) { return max(x, y); });
#pragma unroll
        for (int i = 0; i < kStages; ++i)
            if (first + i * kTile <= last) ring.load(own + i, stage(i), first, last, tid);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        for_seq<2>([&]<int p>() {
            if (!on[p]) return;
#pragma unroll 1
            for (int tile = max(w0[p], own); tile <= w1[p]; ++tile) {
                const auto row = [&](int key) {
                    const int i = (int) tree_cell(tree[p], min(max(tile * kTile + key, wlo[p]), whi[p])) - first;
                    return stage(i / kTile) + (i % kTile) * kRow;
                };
                attend.template operator()<p>(tile, OwnRows<kGroups>{{row(krow) + kbyte}, {}, {row(vrow) + vbyte}});
            }
        });
    }
    for_seq<2>([&]<int p>() {
        if (on[p]) store_chunk(run[p], a.out, part_ml(a.rows, a.n_head), (size_t) r[p] * a.n_head + h * kMaxGroup + g, ch, t);
    });
}

}  // namespace

void attn_chunks_win(const Attn& d, int rows, cudaStream_t st) {
    if (d.sh.hd != HD || d.sh.n_kv < 1 || d.sh.n_head != d.sh.n_kv * kMaxGroup || d.sh.window < 1)
        throw std::invalid_argument("museglimmer window attention: unsupported shape");
    if (rows > (d.tree ? kRows : kBatchRows)) throw std::invalid_argument("museglimmer attention: too many rows");
    WinArgs a;
    a.q = d.q, a.pos = d.pos, a.tree = d.tree, a.out = d.scratch;
    a.rows = rows, a.n_head = d.sh.n_head, a.n_kv = d.sh.n_kv, a.window = d.sh.window, a.kv = d.kv;
    const int chunks = chunk_bound(std::min<int64_t>(d.max_keys, d.sh.window), kCut);
    const int n_kv_grid = d.first_group ? 1 : d.sh.n_kv;
    int max_seg = 0;
    const int nseg = d.kv.at.n > 0 ? d.kv.at.n : 1;
    for (int s = 0; s < nseg; ++s) {
        const int b = d.kv.at.n > 0 ? d.kv.at.row0[s] : 0;
        const int e = d.kv.at.n > 0 ? d.kv.at.row0[s + 1] : rows;
        if (e - b > max_seg) max_seg = e - b;
    }
    RowGroups g16;
    const int ngrp16 = row_groups(d.kv, rows, kRowsBlock16, g16);
    // Only switch SWA decode to RG=16 when the grid still saturates all 36 SMs (e.g. T=32 / conc2 / conc4);
    // solo T=16 (1*9*2 = 18 < 36) stays on RG=8 (36 blocks = 100% SM fill).
    if (max_seg > kRowsBlock && ngrp16 * chunks * n_kv_grid >= 36) {
        a.g = g16;
        const dim3 grid((unsigned) ngrp16, (unsigned) chunks, (unsigned) n_kv_grid);
        cudaFuncSetAttribute(attn_win_kernel_rg16, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem16);
        bk::launch_pdl(attn_win_kernel_rg16, grid, dim3(32 * kRowsBlock), (size_t) kSmem16, st, a);
    } else {
        const dim3 grid((unsigned) row_groups(d.kv, rows, kRowsBlock, a.g), (unsigned) chunks, (unsigned) n_kv_grid);
        cudaFuncSetAttribute(attn_win_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        bk::launch_pdl(attn_win_kernel, grid, dim3(32 * kRowsBlock), (size_t) kSmem, st, a);
    }
    check("attn_chunks_win");
}

}  // namespace basalt::models::museglimmer
