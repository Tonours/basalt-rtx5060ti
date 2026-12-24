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
constexpr int kRowsBlock = 8;                                // rows a block takes, a warp each
constexpr int kTile = 64, kGroups = kTile / 8;               // keys a tile, and a product's 8 columns in it
constexpr int kOuts = HD / 8;                                // the outputs in groups of 8 channels
constexpr int kRawRow = HD / 2 + 16;                         // bytes of a staged row: its codes, then two heads' scales
constexpr int kValRow = 2 * (HD + 8);                        // bytes of a decoded row, padded: ldmatrix without bank conflicts
constexpr int kRaw = kTile * kRawRow, kVal = kTile * kValRow;
constexpr int kKeyTiles = 3, kRawTiles = 2, kValTiles = 3;   // staged keys, staged values, decoded values
constexpr int kSmem = (kKeyTiles + kRawTiles) * kRaw + kValTiles * kVal;
constexpr Cut kCut = cut_of(KvType::N4);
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

// c += a x b over 64 channels of 16 queries and 8 keys, both E2M1 codes with an E4M3 scale per 16 channels.
__device__ __forceinline__ void mma_nvfp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
template <int Off>
__device__ __forceinline__ void lds2(uint32_t (&r)[2], unsigned p) {
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2 + %3];" : "=r"(r[0]), "=r"(r[1]) : "r"(p), "n"(Off));
}

// A lane's part of its row's queries (kv_fp4.cuh): the codes and scales of a term's two steps, and what turns a score of
// query head g + 8 e into log2 units.
struct Query {
    uint32_t code[kTerms][2][4], scale[kTerms][2];
    float unit[2];
};
__device__ __forceinline__ void load_query(Query& q, const uint32_t* w) {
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

// Where a lane reads its fragments of a tile. Every row's: at even steps from the lane's first row of keys, of their scales
// and of values.
struct TileRows {
    unsigned k, z, v;
    template <int K, int Step>
    __device__ __forceinline__ void keys(unsigned (&b)[4]) const { ldsm_x4<16 * K * kRawRow + 32 * Step>(b, k); }
    template <int N>
    __device__ __forceinline__ void scales(uint32_t (&b)[2]) const { lds2<8 * N * kRawRow>(b, z); }
    template <int K, int Col>
    __device__ __forceinline__ void values(unsigned (&b)[4]) const { ldsm_x4_t<16 * K * kValRow + 32 * Col>(b, v); }
};
// One row's own: each fragment's row at its own address.
struct OwnRows {
    unsigned k[4], z[kGroups], v[4];
    template <int K, int Step>
    __device__ __forceinline__ void keys(unsigned (&b)[4]) const { ldsm_x4<32 * Step>(b, k[K]); }
    template <int N>
    __device__ __forceinline__ void scales(uint32_t (&b)[2]) const { lds2<0>(b, z[N]); }
    template <int K, int Col>
    __device__ __forceinline__ void values(unsigned (&b)[4]) const { ldsm_x4_t<32 * Col>(b, v[K]); }
};

// The tile's scores: s[n][2 e + c] is query head g + 8 e's of key 8 n + 2 t + c. Eight sums side by side, a term's
// products of a step after the other's.
template <class At>
__device__ __forceinline__ void score(float (&s)[kGroups][4], const Query& q, const At& at) {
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

// A lane's part of its row's running sums for query heads g + 8 e: the largest score so far (log2), the weights' sum
// (a quarter of the keys' of the lane's quad) and the outputs at channels 8 i + 2 t + c, both against that score.
struct Running {
    float top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f}, out[kOuts][4];
};

// The tile's scores into its weights, against the row's largest score up to this tile; `old` is what the sums before it are
// worth against that score. The weights carry 2^-2, so that a tile's 64 of them times any cached value stay in fp16.
__device__ __forceinline__ void soften(float (&s)[kGroups][4], float (&old)[2], Running& run, const Query& q) {
    float top[2];
#pragma unroll
    for (int e = 0; e < 2; ++e)
        top[e] = tree_reduce<2 * kGroups>([&](int i) { return s[i >> 1][2 * e + (i & 1)]; }, [](float x, float y) { return fmaxf(x, y); });
#pragma unroll
    for (int x = 1; x < 3; ++x) {
        const float a = __shfl_xor_sync(0xffffffffu, top[0], x), b = __shfl_xor_sync(0xffffffffu, top[1], x);
        top[0] = fmaxf(top[0], a), top[1] = fmaxf(top[1], b);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        top[e] = fmaxf(run.top[e], top[e] * q.unit[e]);
        old[e] = ex2_ftz(run.top[e] - top[e]);
        run.top[e] = top[e];
    }
#pragma unroll
    for (int n = 0; n < kGroups; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) s[n][c] = ex2_ftz(__fmaf_rn(s[n][c], q.unit[c >> 1], -(top[c >> 1] + 2.f)));
#pragma unroll
    for (int e = 0; e < 2; ++e)
        run.sum[e] = __fmaf_rn(run.sum[e], old[e],
                               tree_reduce<2 * kGroups>([&](int i) { return s[i >> 1][2 * e + (i & 1)]; }, [](float x, float y) { return x + y; }));
}

// The weights times the tile's values into the running outputs. Two groups of 8 channels at a time, 16 keys a step, their
// fp16 sums folded into the fp32 ones while the next two are under way; each step's values are loaded two steps ahead.
template <class At>
__device__ __forceinline__ void mix(const float (&s)[kGroups][4], const float (&old)[2], Running& run, const At& at) {
    unsigned w[4][4], v[3][4], d[2][2][2];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int x = 0; x < 4; ++x) w[k][x] = pack_h2(s[2 * k + (x >> 1)][2 * (x & 1)], s[2 * k + (x >> 1)][2 * (x & 1) + 1]);
    constexpr int kSteps = kOuts / 2 * 4;
    const auto load = [&]<int i>() {
        if constexpr (i < kSteps) at.template values<i % 4, i / 4>(v[i % 3]);
    };
    const auto fold = [&]<int col>() {
#pragma unroll
        for (int x = 0; x < 2; ++x)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 f = unpack_h2(d[col & 1][x][e]);
                float(&o)[4] = run.out[2 * col + x];
                o[2 * e] = __fmaf_rn(o[2 * e], old[e], f.x);
                o[2 * e + 1] = __fmaf_rn(o[2 * e + 1], old[e], f.y);
            }
    };
    load.template operator()<0>();
    load.template operator()<1>();
    for_seq<kSteps>([&]<int i>() {
        constexpr int col = i / 4, k = i % 4;
        load.template operator()<i + 2>();
        if constexpr (k == 0) d[col & 1][0][0] = d[col & 1][0][1] = d[col & 1][1][0] = d[col & 1][1][1] = 0u;
        mma16816(d[col & 1][0], w[k], v[i % 3][0], v[i % 3][1]);
        mma16816(d[col & 1][1], w[k], v[i % 3][2], v[i % 3][3]);
        if constexpr (col > 0 && k == 1) fold.template operator()<col - 1>();
    });
    fold.template operator()<kSteps / 4 - 1>();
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
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, late = warp >> 2;
    const int gi = blockIdx.x, ch = blockIdx.y, h = blockIdx.z, r0 = a.g.r0[gi], rn = a.g.rn[gi];
    // the chunk's keys: of any of the block's rows, of this warp's
    int kmin = INT_MAX, kmax = -1, lo = 0, hi = -1;
#pragma unroll 1
    for (int j = 0; j < rn; ++j) {
        const Split sp = split_of(a.pos[r0 + j], 0, kCut);
        const int b = ch * sp.len;
        if (b >= sp.n) continue;
        const int e = min(b + sp.len, sp.n) - 1;
        kmin = min(kmin, b), kmax = max(kmax, e);
        if (j == warp) lo = b, hi = e;
    }
    if (kmax < 0) return;
    const bool on = hi >= 0;   // this warp has a row, and the row this chunk
    const int r = warp < rn ? r0 + warp : r0;
    const int t0 = kmin / kTile, t1 = kmax / kTile, w0 = lo / kTile, w1 = hi / kTile;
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
        st.load(t0, 0, 0, kmin, kmax);
        cp_commit();
        if (t0 < s1) st.load(t0 + 1, 1, 1, kmin, kmax);
        cp_commit();
    }
    Query q;
    load_query(q, a.q + term_offset(r, h, a.n_head) + lane * kTermWords);
    Running run;
#pragma unroll
    for (int i = 0; i < kOuts; ++i) run.out[i][0] = run.out[i][1] = run.out[i][2] = run.out[i][3] = 0.f;
    float s[kGroups][4], old[2];
    // the lane's rows in a tile: of keys (ldmatrix's four fragments: two halves of 8 keys, 16 code bytes each), of their
    // scales, and of values (transposed)
    const int krow = (lane & 7) + ((lane >> 4) << 3), vrow = lane & 15;
    const unsigned kbyte = 16 * ((lane >> 3) & 1), zbyte = HD / 2 + 8 * (h & 1), vbyte = 16 * (lane >> 4);
    // keys of the tile past the row's own weigh nothing (a chunk starts on a tile)
    const auto mask = [&](int tile) {
        if (tile != w1) return;
#pragma unroll
        for (int n = 0; n < kGroups; ++n)
#pragma unroll
            for (int x = 0; x < 2; ++x)
                if (tile * kTile + 8 * n + 2 * t + x > hi) s[n][x] = s[n][2 + x] = -INFINITY;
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
                    TileRows at;
                    at.k = st.key_tile(key) + krow * kRawRow + kbyte, at.z = st.key_tile(key) + g * kRawRow + zbyte;
                    score(s, q, at);
                } else {
                    if (tile < s1) {
                        if (tile + 1 < s1) st.load(tile + 2, key == 0 ? 2 : key - 1, raw, kmin, kmax);
                        st.decode(raw ^ 1, val == 2 ? 0 : val + 1);
                    }
                    if (tile <= s1) cp_commit();
                    const int mine = tile - late;
                    if (!on || mine < w0 || mine > ws1) continue;
                    TileRows at;
                    at.v = st.val_tile(late ? (val == 0 ? 2 : val - 1) : val) + vrow * kValRow + vbyte;
                    mask(mine);
                    soften(s, old, run, q);
                    mix(s, old, run, at);
                }
            }
            key = key == 2 ? 0 : key + 1, raw ^= 1, val = val == 2 ? 0 : val + 1;
        }
    }

    if (own <= t1) {   // the window's own tiles, two at most: every cell they reach, then each row through its table
        const int first = own * kTile;
        int last = first;
#pragma unroll 1
        for (int j = 0; j < rn; ++j) {   // a row's own cell is the last of its path
            const int32_t* tt = a.tree + (size_t) (r0 + j) * kTreeSlots;
            last = max(last, (int) tree_cell(tt, a.pos[r0 + j]));
        }
        const bool two = last >= first + kTile;
        __syncthreads();   // no warp reads the shared tiles any more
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
                const auto slot = [&](int key) { return (int) tree_cell(tree, min(tile * kTile + key, hi)) - first; };
                OwnRows at;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    at.k[k] = st.keys + slot(16 * k + krow) * kRawRow + kbyte;
                    at.v[k] = st.vals + slot(16 * k + vrow) * kValRow + vbyte;
                }
#pragma unroll
                for (int n = 0; n < kGroups; ++n) at.z[n] = st.keys + slot(8 * n + g) * kRawRow + zbyte;
                score(s, q, at);
                mask(tile);
                soften(s, old, run, q);
                mix(s, old, run, at);
            }
    }

    const float sum[2] = {quad_sum(run.sum[0]), quad_sum(run.sum[1])};
    if (!on) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {   // the chunk's unnormalized output, its max (natural log units) and sum (attn_split.cuh)
        const size_t at = ((size_t) r * a.n_head + h * kMaxGroup + g + 8 * e) * kMaxChunks + ch;
        if (t == 0) *reinterpret_cast<float2*>(a.out + part_ml(a.rows, a.n_head) + 2 * at) = make_float2(run.top[e] * kLn2, sum[e]);
#pragma unroll
        for (int i = 0; i < kOuts; ++i)
            *reinterpret_cast<float2*>(a.out + at * HD + 8 * i + 2 * t) = make_float2(run.out[i][2 * e], run.out[i][2 * e + 1]);
    }
}

}  // namespace

void attn_chunks_fp4(const Attn& d, int rows, cudaStream_t st) {
    if (d.sh.hd != HD || d.sh.n_kv < 1 || d.sh.n_head != d.sh.n_kv * kMaxGroup || d.sh.window != 0 || d.sh.rot != 0)
        throw std::invalid_argument("museglimmer nvfp4 attention: unsupported shape");
    if (rows > kBatchRows) throw std::invalid_argument("museglimmer attention: rows exceed kBatchRows");
    Fp4Args a;
    a.q = reinterpret_cast<const uint32_t*>(d.q), a.pos = d.pos, a.tree = d.tree, a.out = d.scratch;
    a.rows = rows, a.n_head = d.sh.n_head, a.n_kv = d.sh.n_kv, a.kv = d.kv;
    const dim3 grid((unsigned) row_groups(d.kv, rows, kRowsBlock, a.g), (unsigned) chunk_bound(d.max_keys, kCut), (unsigned) d.sh.n_kv);
    cudaFuncSetAttribute(attn_fp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    bk::launch_pdl(attn_fp4_kernel, grid, dim3(32 * kRowsBlock), (size_t) kSmem, st, a);
    check("attn_chunks_fp4");
}

}  // namespace basalt::models::museglimmer
