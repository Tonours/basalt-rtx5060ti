// src/models/museglimmer/kernels/attn_mma_internal.cuh - shared layout and launch args for attn_mma.cu and attn_mma_rg16.cu.
#pragma once

#include "attn_frag.cuh"
#include "attn_split.cuh"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer::attn_mma_detail {

// What a launch reads: the decode rows at their own positions in their segments' caches, `out` the scratch.
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    LayerShape sh;
    KvSegs kv;
    KvType kv_type = KvType::F16;
    float* out = nullptr;
    const int32_t* tree = nullptr;   // decode: the rows' key tables (kernels.hpp kTreeSlots), or null
    RowGroups g;                     // of at most RG rows
};
static_assert(sizeof(MmaArgs) <= 4096, "MmaArgs fits in standard CUDA parameter space");

constexpr int kDecKeys = 16;               // keys a tile
constexpr int kDecRows4 = 4;               // small multi-row group
constexpr int kDecRows8 = 8;               // wide multi-row group (8 warps = 256 threads)
constexpr int kDecRows16 = 16;             // 16-row group (8 warps x 2 rows/warp = 256 threads, halves KV DRAM reads)
constexpr int HD = kHeadDim;
constexpr Cut kCut = cut_of(KvType::F8, 0);  // every cache this file takes is cut alike

template <int RG, int kKeys>
struct Cfg {
    static constexpr int kThreads = RG * 32;
    static constexpr int kLd = HD + 8;               // a tile row in halves, padded: ldmatrix without bank conflicts
    static constexpr int kTile = 2 * kKeys * kLd * 2;   // bytes of a stage of fp16 key and value tiles
    // a stage of raw rows (an E4M3 or int8 cache): the keys' codes, the values' codes, then (int8) their scales
    static constexpr int kRawCodes = 2 * kKeys * HD, kRawScales = 2 * kKeys * (HD / kKvGroup) * 2;
    static constexpr int kRaw = kRawCodes + kRawScales;
    // a one-row decode block over an E4M3, int8 or NVFP4 cache reads its fragments from the raw rows (no fp16 tiles):
    // rows padded so a fragment's rows fall in different banks
    static constexpr int kRowF = HD + 16;
    static constexpr int kRawCodesF = 2 * kKeys * kRowF, kRawF = kRawCodesF + kRawScales;
    static constexpr int kRowN4F = HD / 2 + (HD / kKvGroup4) + 8;   // 64 code bytes + 8 scale bytes + 8 pad (16-byte aligned)
    static_assert(kRowN4F % 16 == 0, "NVFP4 raw fragment row stride must be 16-byte aligned");
    static constexpr int kRawN4F = 2 * kKeys * kRowN4F;
    // two stages of tiles, then (an E4M3, int8 or NVFP4 cache) two stages of raw rows; `frag`: two stages of raw rows
    // alone. For multi-row tree windows, each warp stages its own private tile in SMEM for the <= 2 boundary/tree tiles
    // in parallel without inter-warp serialization: RG * kRawF for E4M3/int8/NVFP4, RG * kTile for fp16.
    static constexpr size_t smem(bool direct, bool frag = false, bool has_tree = false, bool n4 = false) {
        if (frag) return 2 * (size_t) (n4 ? kRawN4F : kRawF);
        const size_t base = 2 * (size_t) kTile + (direct ? 0 : 2 * (size_t) kRaw);
        if (!has_tree) return base;
        const size_t tree = direct ? (size_t) RG * kTile : (size_t) RG * kRawF;
        return base > tree ? base : tree;
    }
};

__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}

void launch_rg16(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st);

}  // namespace basalt::models::museglimmer::attn_mma_detail
