// src/models/museglimmer/kernels/attn_fp4.cu - the decode attention's chunks (attn_split.cuh) over a global layer's NVFP4
// cache. The scores multiply the cache's codes as they are stored, on the NVFP4 tensor-core products, by queries held as a sum
// of NVFP4 terms (kv_fp4.cuh); the values, decoded to fp16 (exactly), multiply the weights on the fp16 ones.
//
// A block takes one chunk of up to 8 rows of one segment for the query heads of one key/value head: a warp a row, its 16
// heads the products' rows. Keys stream in tiles of 64 on a fixed grid of positions, staged and decoded once for the block.
// Warps 0-3 score a tile and then take its values; warps 4-7 take the last tile's values and then score this one, so
// both kinds of product stay busy between two barriers. The softmax is online, in fp32, base 2. A tree window's rows share the
// tiles under the window's first position; the tiles the window itself reaches are read through each row's own cells.
#include "attn_frag.cuh"
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int kRowsBlock = 8;                                // warps per block (256 threads); RG=8 takes 1 row/warp
constexpr int kRowsBlock16 = 16;                             // wide block: 8 warps x 2 rows/warp = 16 rows/block (256 threads)
constexpr int kTile = 64, kGroups = kTile / 8;               // keys a tile, and a product's 8 columns in it
constexpr int kRawRow = HD / 2 + 16;                         // bytes of a staged row: its codes, then two heads' scales
constexpr int kValRow = 2 * (HD + 8);                        // bytes of a decoded row, padded: ldmatrix without bank conflicts
constexpr int kRaw = kTile * kRawRow, kVal = kTile * kValRow;
constexpr int kKeyTiles = 3, kRawTiles = 2, kValTiles = 3;   // staged keys, staged values, decoded values
constexpr int kTiles = (kKeyTiles + kRawTiles) * kRaw + kValTiles * kVal;
constexpr int kSmem = kTiles + (int) sizeof(int[kRowsBlock]);   // the tiles, then last_cell's
// RG=16 SMEM layout: 2 key tiles (10 KiB) + 1 raw tile (5 KiB) + 2 val tiles (34 KiB) + 16-row Q codes (48 KiB) + last_cell
constexpr int kKeyTiles16 = 2, kRawTiles16 = 1, kValTiles16 = 2;
constexpr int kTiles16 = (kKeyTiles16 + kRawTiles16) * kRaw + kValTiles16 * kVal;   // 50176 B
constexpr int kQsmBytes16 = kRowsBlock16 * kTerms * 2 * 32 * 16;                    // 49152 B (48 KiB)
constexpr int kLastAt16 = kTiles16 + kQsmBytes16;                                   // 99328 B
constexpr int kSmem16 = kLastAt16 + (int) sizeof(int[kRowsBlock]);                  // 99360 B (97.03 KiB)
static_assert(kTiles16 % 16 == 0 && kSmem16 <= 99 * 1024, "RG=16 NVFP4 decode block fits within dynamic shared memory");
constexpr float kShift = 2.f;                                // the weights carry 2^-2: a tile's 64 of them times any cached value stay in fp16
constexpr Cut kCut = cut_of(KvType::N4, 0);
using Rows = TileRows<kRawRow, kValRow>;
static_assert(kCut.unit % kTile == 0 && kCut.least % kTile == 0, "a chunk starts on a tile");

struct Fp4Args {
    const uint32_t* q = nullptr;     // attn_prep's terms
    const int32_t* pos = nullptr;
    const int32_t* tree = nullptr;   // the rows' key tables (kernels.hpp kTreeSlots), or null
    float* out = nullptr;            // the scratch
    int rows = 0, n_head = 0, n_kv = 0;
    KvSegs kv;
    RowGroups g;                     // of at most kRowsBlock rows
};
static_assert(sizeof(Fp4Args) <= 4096, "Fp4Args fits in standard CUDA parameter space");

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// The lane's part of its row's queries (kv_fp4.cuh).
__device__ __forceinline__ void load_query(Query<kTerms>& q, const uint32_t* w) {
    uint32_t v[kTermWords];
#pragma unroll
    for (int i = 0; i < kTermWords; i += 4) {
        const uint4 x = *reinterpret_cast<const uint4*>(w + i);
        v[i] = x.x, v[i + 1] = x.y, v[i + 2] = x.z, v[i + 3] = x.w;
    }
#pragma unroll
    for (int m = 0; m < kTerms; ++m)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int x = 0; x < 4; ++x) q.code[m][s][x] = v[8 * m + 4 * s + x];
            q.scale[m][s] = v[8 * kTerms + 2 * m + s];
        }
#pragma unroll
    for (int e = 0; e < 2; ++e) q.unit[e] = __uint_as_float(v[10 * kTerms + e]) * kLog2e;
}

// The tile's scores. Eight sums side by side, a step's products a term after the other.
template <class At>
__device__ __forceinline__ void score(float (&s)[kGroups][4], const Query<kTerms>& q, const At& at) {
#pragma unroll
    for (int n = 0; n < kGroups; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
    uint32_t z[kGroups][2];
    for_seq<kGroups>([&]<int n>() { at.template scales<n>(z[n]); });
    for_seq<2>([&]<int step>() {
        unsigned b[4][4];
        for_seq<4>([&]<int k>() { at.template keys<k, step>(b[k]); });
#pragma unroll
        for (int m = 0; m < kTerms; ++m)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_nvfp4(s[2 * k], q.code[m][step], b[k][0], b[k][1], q.scale[m][step], z[2 * k][step]);
                mma_nvfp4(s[2 * k + 1], q.code[m][step], b[k][2], b[k][3], q.scale[m][step], z[2 * k + 1][step]);
            }
    });
}

// The block's shared memory and its copies: kKeyTiles tiles of raw keys, kRawTiles of raw values, kValTiles of decoded ones.
struct Stage {
    unsigned keys, raw, vals;
    const uint8_t *k, *v;      // key/value head h's codes in cell 0
    const uint8_t *kz, *vz;    // the 16 bytes of scales that hold head h's
    uint32_t ks, vs;           // bytes from a cell to the next
    int h, tid;

    __device__ __forceinline__ unsigned key_tile(unsigned slot) const { return keys + slot * kRaw; }
    __device__ __forceinline__ unsigned val_tile(unsigned slot) const { return vals + slot * kVal; }

    // Cells tile * kTile .. + kTile - 1 (the ones in [lo, hi]; the others zeros): a thread takes 16 bytes of a key's codes and of
    // a value's, half of them the scales of one row too.
    __device__ __forceinline__ void load(int tile, unsigned key_slot, unsigned raw_slot, int lo, int hi) const {
        const int row = tid >> 2, part = tid & 3, zrow = tid & (kTile - 1);
        const int c = tile * kTile + row, cz = tile * kTile + zrow;
        const bool ok = c >= lo && c <= hi, okz = cz >= lo && cz <= hi;
        const unsigned at = row * kRawRow + 16 * part, atz = zrow * kRawRow + HD / 2;
        const size_t cell = ok ? (size_t) c : 0u, cellz = okz ? (size_t) cz : 0u;
        cp16(keys + key_slot * kRaw + at, k + 16 * part + cell * ks, ok);
        cp16(raw + raw_slot * kRaw + at, v + 16 * part + cell * vs, ok);
        if (tid < kTile) cp16(keys + key_slot * kRaw + atz, kz + cellz * ks, okz);
        else if (tid < 2 * kTile) cp16(raw + raw_slot * kRaw + atz, vz + cellz * vs, okz);
    }
    // A staged tile of values to fp16: a thread decodes 8 channels of 4 rows.
    __device__ __forceinline__ void decode(unsigned raw_slot, unsigned val_slot) const {
        const int row = tid >> 4, part = tid & 15;
        const unsigned src = raw + raw_slot * kRaw + row * kRawRow, dst = val_tile(val_slot) + row * kValRow + 16 * part;
        uint32_t c[4], z[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(c[n]) : "r"(src + 16 * n * kRawRow + 4 * part));
            asm volatile("ld.shared.u8 %0, [%1];" : "=r"(z[n]) : "r"(src + 16 * n * kRawRow + HD / 2 + 8 * (h & 1) + (part >> 1)));
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint4 o = kv4_decode8(c[n], z[n]);
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(dst + 16 * n * kValRow), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w));
        }
    }
};

__global__ void __launch_bounds__(32 * kRowsBlock, 1) attn_fp4_kernel(Fp4Args a) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();   // not before the wait: the merge reads its gate as it starts
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, late = warp >> 2;
    const int gi = blockIdx.x, ch = blockIdx.y, h = blockIdx.z, r0 = a.g.r0[gi], rn = a.g.rn[gi];
    const ChunkKeys keys = chunk_keys(a.pos + r0, rn, warp, 0, kCut, ch);
    if (keys.max < 0) return;
    const bool on = keys.hi >= 0;   // this warp has a row, and the row this chunk
    const int r = warp < rn ? r0 + warp : r0;
    const int t0 = keys.min / kTile, t1 = keys.max / kTile, w0 = keys.lo / kTile, w1 = keys.hi / kTile;
    // the tiles every row reads in the same cells end under a tree window's first position
    const int32_t* tree = a.tree ? a.tree + (size_t) r * kTreeSlots : nullptr;
    const int own = tree ? tree[0] / kTile : INT_MAX, s1 = min(t1, own - 1), ws1 = min(w1, own - 1);

    const SegKv c = a.kv.c[a.g.seg[gi]];
    Stage st;
    st.keys = smem_base(sm), st.raw = st.keys + kKeyTiles * kRaw, st.vals = st.raw + kRawTiles * kRaw;
    const int codes = a.n_kv * (HD / 2), zat = codes + (h >> 1) * 16;
    st.k = static_cast<const uint8_t*>(c.k) + h * (HD / 2), st.v = static_cast<const uint8_t*>(c.v) + h * (HD / 2);
    st.kz = static_cast<const uint8_t*>(c.k) + zat, st.vz = static_cast<const uint8_t*>(c.v) + zat;
    const uint32_t cell = (uint32_t) kv_cell_bytes(KvType::N4, a.n_kv, HD);
    st.ks = c.cs ? (uint32_t) c.cs : cell, st.vs = c.vcs ? (uint32_t) c.vcs : cell;
    st.h = h, st.tid = tid;
    if (t0 <= s1) {
        st.load(t0, 0, 0, keys.min, keys.max);
        cp_commit();
        if (t0 < s1) st.load(t0 + 1, 1, 1, keys.min, keys.max);
        cp_commit();
    }
    Query<kTerms> q;
    load_query(q, a.q + term_offset(r, h, a.n_head) + lane * kTermWords);
    Running run;
    clear(run);
    float s[kGroups][4], old[2];
    // the lane's rows in a tile: of keys (ldmatrix's four fragments: two halves of 8 keys, 16 code bytes each), of their
    // scales, and of values (transposed)
    const int krow = (lane & 7) + ((lane >> 4) << 3), vrow = lane & 15;
    const unsigned kbyte = 16 * ((lane >> 3) & 1), zbyte = HD / 2 + 8 * (h & 1), vbyte = 16 * (lane >> 4);
    const auto weigh = [&](int tile, const auto& at) {
        if (tile == w1) mask(s, tile * kTile, t, keys);   // (a chunk starts on a tile)
        soften(s, old, run, q.unit, kShift);
        mix(s, old, run, at);
    };

    if (t0 <= s1) {
        cp_wait<1>();
        __syncthreads();
        st.decode(0, 0);
        unsigned key = 0, raw = 0, val = 0;   // the slots of this tile
#pragma unroll 1
        for (int tile = t0; tile <= s1 + 1; ++tile) {
            if (tile <= s1) {   // the tile is in, its values decoded, and the next one's rows staged; no warp reads older slots
                cp_wait<0>();
                __syncthreads();
            }
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                if (half == late) {
                    if (!on || tile < w0 || tile > ws1) continue;
                    score(s, q, Rows{st.key_tile(key) + krow * kRawRow + kbyte, st.key_tile(key) + g * kRawRow + zbyte, 0u});
                } else {
                    if (tile < s1) {
                        if (tile + 1 < s1) st.load(tile + 2, key == 0 ? 2 : key - 1, raw, keys.min, keys.max);
                        st.decode(raw ^ 1, val == 2 ? 0 : val + 1);
                    }
                    if (tile <= s1) cp_commit();
                    const int mine = tile - late;
                    if (!on || mine < w0 || mine > ws1) continue;
                    weigh(mine, Rows{0u, 0u, st.val_tile(late ? (val == 0 ? 2 : val - 1) : val) + vrow * kValRow + vbyte});
                }
            }
            key = key == 2 ? 0 : key + 1, raw ^= 1, val = val == 2 ? 0 : val + 1;
        }
    }

    if (own <= t1) {   // the window's own tiles, two at most: every cell they reach, then each row through its table
        const int first = own * kTile;   // past last_cell's barrier no warp reads the shared tiles any more
        const int last = last_cell<kRowsBlock>(tree, a.pos[r], lane, warp, reinterpret_cast<int*>(sm + kTiles));
        const bool two = last >= first + kTile;
        st.load(own, 0, 0, first, last);
        if (two) st.load(own + 1, 1, 1, first, last);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        st.decode(0, 0);
        if (two) st.decode(1, 1);
        __syncthreads();
        if (on)
#pragma unroll 1
            for (int tile = max(w0, own); tile <= w1; ++tile) {
                const auto slot = [&](int key) { return (int) tree_cell(tree, min(tile * kTile + key, keys.hi)) - first; };
                OwnRows<kGroups> at;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    at.k[k] = st.keys + slot(16 * k + krow) * kRawRow + kbyte;
                    at.v[k] = st.vals + slot(16 * k + vrow) * kValRow + vbyte;
                }
#pragma unroll
                for (int n = 0; n < kGroups; ++n) at.z[n] = st.keys + slot(8 * n + g) * kRawRow + zbyte;
                score(s, q, at);
                weigh(tile, at);
            }
    }

    if (on) store_chunk(run, a.out, part_ml(a.rows, a.n_head), (size_t) r * a.n_head + h * kMaxGroup + g, ch, t);
}

template <int Off>
__device__ __forceinline__ void lds4(uint32_t (&r)[4], unsigned p) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4 + %5];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(Off));
}
template <int Off>
__device__ __forceinline__ void sts4(unsigned p, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("st.shared.v4.b32 [%0 + %1], {%2,%3,%4,%5};"
                 ::"r"(p), "n"(Off), "r"(r0), "r"(r1), "r"(r2), "r"(r3));
}

__device__ __forceinline__ void load_query_smem(uint32_t (&q_scale)[kTerms][2], float (&q_unit)[2], unsigned qsm_row,
                                                const uint32_t* w) {
    uint32_t v[kTermWords];
#pragma unroll
    for (int i = 0; i < kTermWords; i += 4) {
        const uint4 x = *reinterpret_cast<const uint4*>(w + i);
        v[i] = x.x, v[i + 1] = x.y, v[i + 2] = x.z, v[i + 3] = x.w;
    }
    for_seq<2>([&]<int s>() {
        for_seq<kTerms>([&]<int m>() {
            sts4<(s * kTerms + m) * 512>(qsm_row, v[8 * m + 4 * s], v[8 * m + 4 * s + 1], v[8 * m + 4 * s + 2],
                                         v[8 * m + 4 * s + 3]);
            q_scale[m][s] = v[8 * kTerms + 2 * m + s];
        });
    });
#pragma unroll
    for (int e = 0; e < 2; ++e) q_unit[e] = __uint_as_float(v[10 * kTerms + e]) * kLog2e;
}

template <class At>
__device__ __forceinline__ void score_smem(float (&s)[kGroups][4], const uint32_t (&q_scale)[kTerms][2], unsigned qsm_row,
                                           const At& at) {
#pragma unroll
    for (int n = 0; n < kGroups; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
    uint32_t z[kGroups][2];
    for_seq<kGroups>([&]<int n>() { at.template scales<n>(z[n]); });
    for_seq<2>([&]<int step>() {
        unsigned b[4][4];
        for_seq<4>([&]<int k>() { at.template keys<k, step>(b[k]); });
        for_seq<kTerms>([&]<int m>() {
            uint32_t a4[4];
            lds4<(step * kTerms + m) * 512>(a4, qsm_row);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_nvfp4(s[2 * k], a4, b[k][0], b[k][1], q_scale[m][step], z[2 * k][step]);
                mma_nvfp4(s[2 * k + 1], a4, b[k][2], b[k][3], q_scale[m][step], z[2 * k + 1][step]);
            }
        });
    });
}

// Wide RG=16 kernel: 8 warps (256 threads) handle up to 16 rows (2 rows per warp), halving KV DRAM reads on T>=16
// windows while keeping 255 regs/thread headroom by staging Q codes in SMEM (48 KiB; total SMEM 97.03 KiB <= 99 KiB).
__global__ void __launch_bounds__(32 * kRowsBlock, 1) attn_fp4_kernel_rg16(Fp4Args a) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int gi = blockIdx.x, ch = blockIdx.y, h = blockIdx.z, r0 = a.g.r0[gi], rn = a.g.rn[gi];

    int kmin = INT_MAX, kmax = -1;
    int wlo[2] = {0, 0}, whi[2] = {-1, -1};
#pragma unroll 1
    for (int j = 0; j < rn; ++j) {
        const Split sp = split_of(a.pos[r0 + j], 0, kCut);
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
    const int own = tree[0] ? tree[0][0] / kTile : INT_MAX;
    const int s1 = min(t1, own - 1);
    const int ws1[2] = {min(w1[0], own - 1), min(w1[1], own - 1)};

    const SegKv c = a.kv.c[a.g.seg[gi]];
    const unsigned base = smem_base(sm);
    Stage st;
    st.keys = base, st.raw = st.keys + kKeyTiles16 * kRaw, st.vals = st.raw + kRawTiles16 * kRaw;
    const int codes = a.n_kv * (HD / 2), zat = codes + (h >> 1) * 16;
    st.k = static_cast<const uint8_t*>(c.k) + h * (HD / 2), st.v = static_cast<const uint8_t*>(c.v) + h * (HD / 2);
    st.kz = static_cast<const uint8_t*>(c.k) + zat, st.vz = static_cast<const uint8_t*>(c.v) + zat;
    const uint32_t cell = (uint32_t) kv_cell_bytes(KvType::N4, a.n_kv, HD);
    st.ks = c.cs ? (uint32_t) c.cs : cell, st.vs = c.vcs ? (uint32_t) c.vcs : cell;
    st.h = h, st.tid = tid;

    if (t0 <= s1) {
        st.load(t0, 0, 0, kmin, kmax);
        cp_commit();
    }

    uint32_t q_scale[2][kTerms][2];
    float q_unit[2][2];
    const unsigned qsm_row[2] = {base + kTiles16 + (warp * (kTerms * 2 * 32) + lane) * 16,
                                 base + kTiles16 + ((warp + kRowsBlock) * (kTerms * 2 * 32) + lane) * 16};
    for_seq<2>([&]<int p>() {
        load_query_smem(q_scale[p], q_unit[p], qsm_row[p], a.q + term_offset(r[p], h, a.n_head) + lane * kTermWords);
    });

    Running run[2];
    clear(run[0]);
    clear(run[1]);
    float s[kGroups][4], old[2];
    const int krow = (lane & 7) + ((lane >> 4) << 3), vrow = lane & 15;
    const unsigned kbyte = 16 * ((lane >> 3) & 1), zbyte = HD / 2 + 8 * (h & 1), vbyte = 16 * (lane >> 4);

    if (t0 <= s1) {
        cp_wait<0>();
        __syncthreads();
        st.decode(0, 0);
        __syncthreads();
        unsigned buf = 0;
#pragma unroll 1
        for (int tile = t0; tile <= s1; ++tile) {
            if (tile < s1) {
                st.load(tile + 1, buf ^ 1, 0, kmin, kmax);
                cp_commit();
            }
            for_seq<2>([&]<int p>() {
                if (!on[p] || tile < w0[p] || tile > ws1[p]) return;
                score_smem(s, q_scale[p], qsm_row[p],
                           Rows{st.key_tile(buf) + krow * kRawRow + kbyte, st.key_tile(buf) + g * kRawRow + zbyte, 0u});
                if (tile == w1[p]) mask(s, tile * kTile, t, ChunkKeys{kmin, kmax, wlo[p], whi[p]});
                soften(s, old, run[p], q_unit[p], kShift);
                mix(s, old, run[p], Rows{0u, 0u, st.val_tile(buf) + vrow * kValRow + vbyte});
            });
            if (tile < s1) {
                cp_wait<0>();
                __syncthreads();
                st.decode(0, buf ^ 1);
                __syncthreads();
            }
            buf ^= 1;
        }
    }

    if (own <= t1) {
        const int first = own * kTile;
        int my_max = __reduce_max_sync(0xffffffffu, (int) tree_cell(tree[0], min(tree[0][0] + lane, a.pos[r[0]])));
        if (warp + kRowsBlock < rn)
            my_max = max(my_max, __reduce_max_sync(0xffffffffu, (int) tree_cell(tree[1], min(tree[1][0] + lane, a.pos[r[1]]))));
        int* of_warp = reinterpret_cast<int*>(sm + kLastAt16);
        of_warp[warp] = my_max;
        __syncthreads();
        const int last = tree_reduce<kRowsBlock>([&](int w) { return of_warp[w]; }, [](int x, int y) { return max(x, y); });
        const bool two = last >= first + kTile;
        st.load(own, 0, 0, first, last);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        st.decode(0, 0);
        if (two) {
            __syncthreads();
            st.load(own + 1, 1, 0, first, last);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            st.decode(0, 1);
        }
        __syncthreads();
        for_seq<2>([&]<int p>() {
            if (!on[p]) return;
#pragma unroll 1
            for (int tile = max(w0[p], own); tile <= w1[p]; ++tile) {
                const auto slot = [&](int key) { return (int) tree_cell(tree[p], min(tile * kTile + key, whi[p])) - first; };
                OwnRows<kGroups> at;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    at.k[k] = st.keys + slot(16 * k + krow) * kRawRow + kbyte;
                    at.v[k] = st.vals + slot(16 * k + vrow) * kValRow + vbyte;
                }
#pragma unroll
                for (int n = 0; n < kGroups; ++n) at.z[n] = st.keys + slot(8 * n + g) * kRawRow + zbyte;
                score_smem(s, q_scale[p], qsm_row[p], at);
                if (tile == w1[p]) mask(s, tile * kTile, t, ChunkKeys{kmin, kmax, wlo[p], whi[p]});
                soften(s, old, run[p], q_unit[p], kShift);
                mix(s, old, run[p], at);
            }
        });
    }

    for_seq<2>([&]<int p>() {
        if (on[p]) store_chunk(run[p], a.out, part_ml(a.rows, a.n_head), (size_t) r[p] * a.n_head + h * kMaxGroup + g, ch, t);
    });
}

}  // namespace

void attn_chunks_fp4(const Attn& d, int rows, cudaStream_t st) {
    if (d.sh.hd != HD || d.sh.n_kv < 1 || d.sh.n_head != d.sh.n_kv * kMaxGroup || d.sh.window != 0 || d.sh.rot != 0)
        throw std::invalid_argument("museglimmer nvfp4 attention: unsupported shape");
    if (rows > (d.tree ? kRows : kBatchRows)) throw std::invalid_argument("museglimmer attention: too many rows");
    Fp4Args a;
    a.q = reinterpret_cast<const uint32_t*>(d.q), a.pos = d.pos, a.tree = d.tree, a.out = d.scratch;
    a.rows = rows, a.n_head = d.sh.n_head, a.n_kv = d.sh.n_kv, a.kv = d.kv;
    int max_seg = 0;
    const int nseg = d.kv.at.n > 0 ? d.kv.at.n : 1;
    for (int s = 0; s < nseg; ++s) {
        const int b = d.kv.at.n > 0 ? d.kv.at.row0[s] : 0;
        const int e = d.kv.at.n > 0 ? d.kv.at.row0[s + 1] : rows;
        if (e - b > max_seg) max_seg = e - b;
    }
    const int chunks = chunk_bound(d.max_keys, kCut);
    const int n_kv_grid = d.first_group ? 1 : d.sh.n_kv;
    // Enable RG=16 when segments exceed 8 rows and chunks*kv_heads fills all 36 SMs (18*2=36 at max_keys>=1152),
    // halving KV DRAM reads on 16-row trees and 32/64-row batches without underfilling short-context grids.
    const bool use_rg16 = max_seg > kRowsBlock && d.max_keys >= 1152 && (n_kv_grid >= 2 || d.max_keys >= 16384);
    if (use_rg16) {
        const dim3 grid((unsigned) row_groups(d.kv, rows, kRowsBlock16, a.g), (unsigned) chunks, (unsigned) n_kv_grid);
        cudaFuncSetAttribute(attn_fp4_kernel_rg16, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem16);
        bk::launch_pdl(attn_fp4_kernel_rg16, grid, dim3(32 * kRowsBlock), (size_t) kSmem16, st, a);
    } else {
        const dim3 grid((unsigned) row_groups(d.kv, rows, kRowsBlock, a.g), (unsigned) chunks, (unsigned) n_kv_grid);
        cudaFuncSetAttribute(attn_fp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        bk::launch_pdl(attn_fp4_kernel, grid, dim3(32 * kRowsBlock), (size_t) kSmem, st, a);
    }
    check("attn_chunks_fp4");
}

}  // namespace basalt::models::museglimmer
