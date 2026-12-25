// src/models/museglimmer/kernels/attn_prompt_fp4.cu - a prompt chunk's attention over a global layer's NVFP4 cache
// (AttnPrompt::coded), nothing of it decoded to fp16. The scores multiply the keys' codes as they are stored, on the NVFP4
// tensor-core products, by queries held as a sum of two NVFP4 terms (kv_fp4.cuh). The values are rounded to E4M3 once for the
// chunk, laid out as the columns of the MXFP8 products, and multiply weights rounded to E4M3 too, a tile's weights of a row a
// power of two apart from the next tile's.
//
// A block takes a run of positions for the 16 query heads of one key/value head: a warp a position, its heads the products'
// rows, so a row's arithmetic is its own position's and its keys'. Keys stream in tiles of 64 on a fixed grid of positions into
// a ring of stages, by tensor copies the first lane issues between its own tiles, an mbarrier a stage full and one a stage read.
// The softmax is online, in fp32, base 2. A score is the product of two normed vectors, small enough for 2^score and a row's
// sums of it to be fp32 numbers as they are: no running maximum, nothing rescaled.
#include "attn_prompt.cuh"
#include "kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int kTile = 64, kGroups = kTile / 8;          // keys a tile, and a score product's 8 columns in it
constexpr int kWarps = 8, kStages = 6;                  // positions a block takes, a warp each; tiles staged
constexpr int kCodeRow = HD / 2, kScaleRow = 16;        // bytes of a staged key: its codes, two heads' scales
constexpr int kScalesAt = kTile * kCodeRow, kValuesAt = kScalesAt + kTile * kScaleRow;
constexpr int kSixteen = 16 * HD, kValues = 4 * kSixteen;   // bytes of 16 keys' values and of a tile's
constexpr int kStage = kValuesAt + kValues;
constexpr int kBarsAt = kStages * kStage;
constexpr size_t kSmem = kBarsAt + 2 * kStages * sizeof(uint64_t);
static_assert(kSmem <= 99 * 1024, "one block an SM");

struct Fp4PromptArgs {
    Queries q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    float* out;
    int rows, n_head, n_kv;
    Blocks blocks;          // of kWarps positions
    MapArg codes, scales;   // the keys' cells: [cells][n_kv][kCodeRow] bytes of codes, [cells][kScaleRow] of scales
    MapArg values[2];       // a key/value head's plane: [8 rows a tile][1024 bytes]
};

// c += a x b over 32 keys: 16 rows of weights, 8 channels of values, both E4M3; a row's power of two is a byte of the quad's
// first two lanes.
__device__ __forceinline__ void mma_mxfp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(0x7f7f7f7fu));
}

// ---- the values once for the chunk: a head's plane holds a tile after the other, [4 sixteens][HD channels][16 keys] of E4M3

// Column p of a sixteen: its key, in the order the scores' fragments hold them (weigh).
__device__ __forceinline__ constexpr int key_at(int p) { return 8 * ((p >> 1) & 1) + 2 * (p >> 2) + (p & 1); }

// Thread i of head h: 8 channels of 16 keys, zeros past the last key.
__device__ __forceinline__ void stage_values(const uint8_t* __restrict__ v, int64_t cs, int n_kv, int64_t keys, uint8_t* out, int h, int64_t i) {
    const int64_t sixteen = i >> 4;
    const int part = (int) (i & 15);
    if (sixteen * 16 >= (keys + kTile - 1) / kTile * kTile) return;
    uint32_t o[8][4] = {};
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int64_t key = sixteen * 16 + key_at(p);
        if (key >= keys) continue;
        const uint8_t* cell = v + key * cs;
        const uint4 x = kv4_decode8(*reinterpret_cast<const uint32_t*>(cell + h * kCodeRow + 4 * part),
                                    cell[n_kv * kCodeRow + h * (HD / kKvGroup4) + (part >> 1)]);
        const uint32_t two[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int c = 0; c < 8; c += 2) {
            const uint32_t b = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2*>(&two[c / 2]), __NV_SATFINITE, __NV_E4M3);
            o[c][p >> 2] |= (b & 0xffu) << (8 * (p & 3));
            o[c + 1][p >> 2] |= (b >> 8) << (8 * (p & 3));
        }
    }
    uint4* d = reinterpret_cast<uint4*>(out + sixteen * kSixteen) + 8 * part;
#pragma unroll
    for (int c = 0; c < 8; ++c) d[c] = make_uint4(o[c][0], o[c][1], o[c][2], o[c][3]);
}

__global__ void __launch_bounds__(256) stage_values_kernel(const uint8_t* __restrict__ v, int64_t cs, int n_kv, int64_t keys,
                                                           uint8_t* out0, uint8_t* out1) {
    bk::pdl_wait();   // the rows' own values
    bk::pdl_launch_dependents();
    stage_values(v, cs, n_kv, keys, blockIdx.y ? out1 : out0, blockIdx.y, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

// ---- the attention: a warp a position; lane 4 g + t holds query heads g + 8 e and, of a tile's groups of 8 keys n, keys
// 8 n + 2 t + c (e, c in 0..1)

// The block's ring of staged tiles: tile i in stage i % kStages.
struct Ring {
    unsigned base;           // shared memory
    uint64_t *full, *read;   // a stage's bytes in; a stage read by every warp

    __device__ __forceinline__ void init(int warps) const {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, 1), bar_init(read + s, warps);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // Tile i's copies, once its stage's last use is over (one lane of the block).
    __device__ __forceinline__ void fetch(const Fp4PromptArgs& a, int h, int i) const {
        const int s = i % kStages;
        const unsigned at = base + s * kStage;
        if (i >= kStages) bar_wait(read + s, (unsigned) ((i / kStages - 1) & 1));
        bar_expect(full + s, kStage);
        tma3(at, &a.codes, 0, h, i * kTile, full + s);
        tma2(at + kScalesAt, &a.scales, 0, i * kTile, full + s);
        tma2(at + kValuesAt, &a.values[h], 0, 8 * i, full + s);
    }
    __device__ __forceinline__ unsigned wait(int i) const {
        bar_wait(full + i % kStages, (unsigned) ((i / kStages) & 1));
        return base + i % kStages * kStage;
    }
    __device__ __forceinline__ void done(int i, int lane) const {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // the warp's reads before the refill
        __syncwarp();
        if (lane == 0) bar_arrive(read + i % kStages);
    }
};

// The lane's part of the queries of its row's heads h * kMaxGroup + g + 8 e as NVFP4 terms (kv_fp4.cuh), of the E4M3 scales each
// the better of the nearest to a sixth of the group's largest and the one five codes up.
__device__ __forceinline__ void make_query(Query<kPromptTerms>& q, const Queries& a, int row, int h, int pos, int g, int t) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        float x[32];
        prepare_query<8>(x, a, row, h * kMaxGroup + g + 8 * e, pos, t);
        float top = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) top = fmaxf(top, fabsf(x[i]));
        top = quad_max(top);
        const int up = top > 0x1p-100f ? 134 - (int) (__float_as_uint(top) >> 23) : 0;   // the head's largest into [128, 256)
        q.unit[e] = __uint_as_float((uint32_t) (127 - up) << 23) * kLog2e;
        const float f = __uint_as_float((uint32_t) (127 + up) << 23);
#pragma unroll
        for (int i = 0; i < 32; ++i) x[i] *= f;
#pragma unroll
        for (int m = 0; m < kPromptTerms; ++m) {
            uint32_t scales[2] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {   // channels 32 j + 8 t + 0..7, half of a group of 16
                float y[8];
                uint32_t c[8], codes = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = x[8 * j + i];
                scales[j >> 1] |= kv4_term<OverPair, 0, 5, 5>(y, c) << (8 * (2 * (j & 1) + (t >> 1)));
#pragma unroll
                for (int i = 0; i < 8; ++i) x[8 * j + i] = y[i], codes |= c[i] << (4 * i);
                q.code[m][j >> 1][2 * (j & 1) + e] = codes;
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint32_t four = scales[s] | __shfl_xor_sync(0xffffffffu, scales[s], 2);
                if (e == 0 || (t & 1)) q.scale[m][s] = four;
            }
        }
    }
}

// The lane's rows in a stage, as ldmatrix takes them: of the codes' two halves of 64 channels (a row's four 16-byte pieces
// where the copies' 64-byte swizzle leaves them), of the keys' scales, of the values.
struct Rows {
    unsigned codes[2], scales, values;

    __device__ __forceinline__ Rows(int lane, int h) {
        const int row = (lane & 7) + ((lane >> 4) << 3), piece = ((lane >> 3) & 1) ^ ((row >> 1) & 3);
        codes[0] = row * kCodeRow + piece * 16, codes[1] = row * kCodeRow + (piece ^ 2) * 16;
        scales = kScalesAt + (8 * (lane & 3) + (lane >> 2)) * kScaleRow + h * (HD / kKvGroup4);   // key 8 t + g
        values = kValuesAt + ((lane >> 3) & 1) * kSixteen + row * 16;
    }
};

// The scores of the tile at `at`, s[n][2 e + c].
__device__ __forceinline__ void score(float (&s)[kGroups][4], const Query<kPromptTerms>& q, unsigned at, const Rows& rows) {
#pragma unroll
    for (int n = 0; n < kGroups; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
    unsigned z[2][2];   // of keys 8 t + g and 8 t + g + 32: the quad's lanes hold four groups' columns
    lds2<0>(z[0], at + rows.scales);
    lds2<32 * kScaleRow>(z[1], at + rows.scales);
    for_seq<2>([&]<int step>() {
        for_seq<4>([&]<int k>() {
            unsigned b[4];
            ldsm_x4<16 * kCodeRow * k>(b, at + rows.codes[step]);
#pragma unroll
            for (int m = 0; m < kPromptTerms; ++m) {
                mma_nvfp4<(2 * k) & 3>(s[2 * k], q.code[m][step], b[0], b[1], q.scale[m][step], z[k >> 1][step]);
                mma_nvfp4<(2 * k + 1) & 3>(s[2 * k + 1], q.code[m][step], b[2], b[3], q.scale[m][step], z[k >> 1][step]);
            }
        });
    });
}

// A tile's weights 2^score as the values' products take them. Of a row, each is 2^e, e an integer over its largest score, times a
// number at most 1 rounded down to E4M3 (which reads it 2^8 higher): made 2^-112 lower in fp32, whose bits 20..26 are then the
// code. The rounded weights also make the sum they are divided by.
struct Weights {
    uint32_t code[2][4], scale;
};
__device__ __forceinline__ void weigh(Weights& w, float (&sum)[2], float (&s)[kGroups][4], const float (&unit)[2], int t) {
    float top[2];
#pragma unroll
    for (int e = 0; e < 2; ++e)
        top[e] = quad_max(tree_reduce<2 * kGroups>([&](int x) { return s[x >> 1][2 * e + (x & 1)]; }, [](float x, float y) { return fmaxf(x, y); }));
    uint32_t power[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        constexpr float whole = 12582912.f;   // added to a small number leaves its nearest integer in the low bits
        const float up = __fmaf_rn(top[e], unit[e], .5f) + whole, off = -112.f - (up - whole);
        power[e] = __float_as_uint(up) + 127u;
#pragma unroll
        for (int x = 0; x < 2 * kGroups; ++x) {
            float& y = s[x >> 1][2 * e + (x & 1)];
            y = __uint_as_float(__float_as_uint(ex2_ftz(__fmaf_rn(y, unit[e], off))) & 0xfff00000u);
        }
        const float all = tree_reduce<2 * kGroups>([&](int x) { return s[x >> 1][2 * e + (x & 1)]; }, [](float x, float y) { return x + y; });
        sum[e] = __fmaf_rn(all * 0x1p112f, __uint_as_float(power[e] << 23), sum[e]);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int n = 4 * k + 2 * (x >> 1), e = 2 * (x & 1);
            w.code[k][x] = (__float_as_uint(s[n][e]) >> 20) | (__float_as_uint(s[n][e + 1]) >> 12) |
                           (__float_as_uint(s[n + 1][e]) >> 4) | (__float_as_uint(s[n + 1][e + 1]) << 4);
        }
    w.scale = (t & 1 ? power[1] : power[0]) - 8u;   // a UE8M0 byte in the low bits
}

// The warp's position's outputs, channels 8 i + 2 t + c of query head g + 8 e at o[i][2 e + c]: plus the weights times the values
// of the tile at `at`.
__device__ __forceinline__ void take(float (&o)[HD / 8][4], const Weights& w, unsigned at, const Rows& rows) {
    for_seq<2>([&]<int k>() {
        for_seq<HD / 16>([&]<int d>() {
            unsigned b[4];
            ldsm_x4<2 * kSixteen * k + 256 * d>(b, at + rows.values);
            mma_mxfp8(o[2 * d], w.code[k], b[0], b[1], w.scale);
            mma_mxfp8(o[2 * d + 1], w.code[k], b[2], b[3], w.scale);
        });
    });
}

__global__ void __launch_bounds__(kWarps * 32, 1) attn_prompt_fp4_kernel(const __grid_constant__ Fp4PromptArgs a) {
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const Run run = run_of(a.blocks, blockIdx.x, a.n_kv, a.rows, kWarps);
    const int warps = run.last - run.first + 1, tiles = (int) ((a.pos0 + run.last) / kTile) + 1;
    uint64_t* bars = reinterpret_cast<uint64_t*>(sm + kBarsAt);
    const Ring ring{smem_base(sm), bars, bars + kStages};
    if (tid == 0) ring.init(warps);
    __syncthreads();
    if (tid == 0)
        for (int i = 0; i < min(kStages, tiles); ++i) ring.fetch(a, run.h, i);
    if (warp >= warps) return;
    warm_gates(a.gate, a.ld_gate, run, kMaxGroup, tid, warps * 32);
    const int row = run.first + warp, pos = (int) a.pos0 + row, own = pos / kTile;   // the tile with the row's own key
    Query<kPromptTerms> q;
    make_query(q, a.q, row, run.h, pos, g, t);
    const Rows rows(lane, run.h);
    float o[HD / 8][4] = {}, sum[2] = {};
#pragma unroll 1
    for (int i = 0; i < tiles; ++i) {
        const unsigned at = ring.wait(i);
        if (tid == 0 && i >= 2 && i - 2 + kStages < tiles) ring.fetch(a, run.h, i - 2 + kStages);   // every warp has long left tile i - 2
        if (i <= own) {
            float s[kGroups][4];
            score(s, q, at, rows);
            if (i == own)
#pragma unroll
                for (int x = 0; x < 2 * kGroups; ++x)
                    if (i * kTile + 8 * (x >> 1) + 2 * t + (x & 1) > pos) s[x >> 1][x & 1] = s[x >> 1][2 + (x & 1)] = -INFINITY;
            Weights w;
            weigh(w, sum, s, q.unit, t);
            take(o, w, at, rows);
        }
        ring.done(i, lane);
    }
    const size_t head = run.h * kMaxGroup + g;
    float2 y[2][HD / 8];   // every gate is asked for before the first is used
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float* gate = a.gate + (size_t) row * a.ld_gate + (head + 8 * e) * HD + 2 * t;
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) y[e][d] = *reinterpret_cast<const float2*>(gate + 8 * d);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float inv = 1.f / quad_sum(sum[e]);
        float* out = a.out + ((size_t) row * a.n_head + head + 8 * e) * HD + 2 * t;
#pragma unroll
        for (int d = 0; d < HD / 8; ++d)
            *reinterpret_cast<float2*>(out + 8 * d) =
                make_float2(o[d][2 * e] * inv * (1.f / (1.f + expf(-y[e][d].x))), o[d][2 * e + 1] * inv * (1.f / (1.f + expf(-y[e][d].y))));
    }
}

}  // namespace

void attn_prompt_fp4(const AttnPrompt& p, int rows, cudaStream_t st) {
    const LayerShape& sh = p.sh;
    const int64_t keys = p.pos0 + rows;
    if (p.kv_type != KvType::N4 || sh.window > 0 || sh.hd != HD || sh.n_kv < 1 || sh.n_kv > 2 || sh.n_head != sh.n_kv * kMaxGroup || keys > p.kv.cap)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported coded cache");
    uint8_t* const plane[2] = {static_cast<uint8_t*>(p.stage_k), static_cast<uint8_t*>(p.stage_v)};
    if (!plane[0] || !plane[1] || prompt_value_bytes(keys, HD) > p.stage_bytes)
        throw std::invalid_argument("museglimmer attn_prompt: no room for a coded cache's values");
    const int64_t cell = kv_cell_bytes(KvType::N4, sh.n_kv, HD), ks = p.kv.cs ? p.kv.cs : cell, vs = p.kv.vcs ? p.kv.vcs : cell;
    const auto* k = static_cast<const uint8_t*>(p.kv.k);
    Fp4PromptArgs a{};
    a.q = queries_of(p), a.pos0 = p.pos0, a.gate = p.gate, a.ld_gate = p.ld_gate, a.out = p.out;
    a.rows = rows, a.n_head = sh.n_head, a.n_kv = sh.n_kv;
    const cuuint64_t cells = (cuuint64_t) keys, step = (cuuint64_t) ks, tiles = (cells + kTile - 1) / kTile;
    const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    const cuuint64_t cdim[3] = {kCodeRow, (cuuint64_t) sh.n_kv, cells}, cstep[2] = {kCodeRow, step};
    const cuuint32_t cbox[3] = {kCodeRow, 1, kTile};
    a.codes = encode(u8, 3, k, cdim, cstep, cbox, CU_TENSOR_MAP_SWIZZLE_64B);
    const cuuint64_t zdim[2] = {kScaleRow, cells};
    const cuuint32_t zbox[2] = {kScaleRow, kTile};
    a.scales = encode(u8, 2, k + (int64_t) sh.n_kv * kCodeRow, zdim, &step, zbox, CU_TENSOR_MAP_SWIZZLE_NONE);
    const cuuint64_t vdim[2] = {256, tiles * 8}, vstep = 1024;   // 32-bit elements
    const cuuint32_t vbox[2] = {256, 8};
    for (int h = 0; h < sh.n_kv; ++h) a.values[h] = encode(CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, plane[h], vdim, &vstep, vbox, CU_TENSOR_MAP_SWIZZLE_NONE);
    const dim3 grid((unsigned) cut_blocks(a.blocks, rows, sh.n_kv, kWarps));
    bk::launch_pdl(stage_values_kernel, dim3((unsigned) ((tiles * 4 * 16 + 255) / 256), (unsigned) sh.n_kv), dim3(256), 0, st,
                   static_cast<const uint8_t*>(p.kv.v), vs, sh.n_kv, keys, plane[0], plane[1]);
    cudaFuncSetAttribute(attn_prompt_fp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
    bk::launch_pdl(attn_prompt_fp4_kernel, grid, dim3(kWarps * 32), kSmem, st, a);
}

}  // namespace basalt::models::museglimmer
