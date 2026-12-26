// src/models/mistral5/decode_copies.hpp - whole layers borrowed from RAM (or file) for sustained decode.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/residency.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

// The tier keeps its original homes. Freeze promotions in the selected layers while the
// transfers use their RAM addresses. Publish a whole layer only after its last copy lands.
// When experts spill to the file (`tier.reads_open()`), copy batches synchronously between
// windows in `advance()` using live addresses so `visit()` cannot evict a RAM slot in flight.
class DecodeCopies {
    static constexpr uint64_t kGuard = 512ull << 20;   // graph capture and eager KV growth above the tier floor
    static constexpr uint64_t kPad = core::ExpertCache::kReadPast;
    DecodePlan plan_;
    std::vector<const uint8_t*> table_;
    cudaStream_t copy_ = nullptr;
    uint8_t* data_ = nullptr;
    uint8_t* bounce_ = nullptr;
    std::vector<uint64_t> layer_bytes_;
    uint64_t max_bytes_ = 0;
    size_t sent_ = 0;
    bool pending_ = false;
    bool file_backed_ = false;
    bool mtp_logged_ = false;

    bool start(core::ExpertTier& tier, std::string& err) {
        tier.settle();
        if (tier.tier_failed() || tier.closed_wanted(0)) return true;
        size_t free = 0, total = 0;
        if (core::gpu_mem_info(&free, &total) != cudaSuccess) {
            err = "cannot query memory for decode copies";
            return false;
        }
        if (free <= tier.free_floor() + kGuard) return true;
        const uint64_t room = free - tier.free_floor() - kGuard;
        const bool file_backed = tier.reads_open();
        DecodePlan next;
        next.build(layer_bytes_, kPad, room, [&](int layer, int expert) {
            const auto s = tier.locate(layer, expert);
            const uint8_t* src =
                s.dev ? nullptr : (file_backed ? tier.host_blob(layer, expert) : tier.pinned_blob(layer, expert));
            return DecodePlan::Source{s.dev != nullptr, src};
        });
        if (!next.size) return true;
        if (!copy_ && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cannot create the decode copy stream";
            return false;
        }
        const cudaError_t rc = cudaMalloc(&data_, next.size);
        if (rc == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            return true;
        }
        if (rc != cudaSuccess) {
            err = "cannot allocate decode copies";
            return false;
        }
        table_.assign(DecodePlan::kExperts * (DecodePlan::kDraft + 1), nullptr);
        plan_ = std::move(next);
        file_backed_ = file_backed;
        mtp_logged_ = false;
        basalt::log::info("basalt mistral5", "decode copies: %zu experts, %.1f MiB, layer mask 0x%x%s",
                          plan_.copies.size(), plan_.size / 1048576.0, plan_.reserved,
                          file_backed_ ? " (file-safe)" : "");
        return true;
    }

    bool copy_file_safe_batch(core::ExpertTier& tier, std::string& err) {
        constexpr int kBatch = 48;
        for (int i = 0; i < kBatch && sent_ < plan_.copies.size(); ++i) {
            const auto& c = plan_.copies[sent_++];
            uint8_t* dst = data_ + c.offset;
            const auto s = tier.locate(c.layer, c.expert);
            cudaError_t ce = cudaSuccess;
            if (s.dev) {
                ce = cudaMemcpyAsync(dst, s.dev, c.bytes, cudaMemcpyDeviceToDevice, copy_);
            } else if (const uint8_t* pin = tier.pinned_blob(c.layer, c.expert)) {
                ce = cudaMemcpyAsync(dst, pin, c.bytes, cudaMemcpyHostToDevice, copy_);
            } else if (s.pinned) {
                ce = cudaMemcpyAsync(dst, s.pinned, c.bytes, cudaMemcpyHostToDevice, copy_);
            } else if (const uint8_t* file_src = tier.host_blob(c.layer, c.expert)) {
                if (!bounce_ && cudaHostAlloc((void**) &bounce_, max_bytes_, cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "cannot allocate decode copy bounce buffer";
                    return false;
                }
                if (cudaStreamSynchronize(copy_) != cudaSuccess) {
                    err = "decode copy stream failed";
                    return false;
                }
                std::memcpy(bounce_, file_src, c.bytes);
                const auto& f = tier.fmt(c.layer);
                if (f.sparse_down)
                    kernels::cpu::mxfp4_permute_down_colmajor(bounce_ + f.down_off, f.n_embd, f.n_ff);
                ce = cudaMemcpyAsync(dst, bounce_, c.bytes, cudaMemcpyHostToDevice, copy_);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(copy_);
            } else {
                err = "decode copy expert has no backing source";
                return false;
            }
            if (ce != cudaSuccess) {
                err = "cannot stage a decode expert";
                return false;
            }
            table_[c.layer * DecodePlan::kExperts + c.expert] = dst;
            if (plan_.end_layer(sent_)) {
                if (cudaMemsetAsync(dst + c.bytes, 0, kPad, copy_) != cudaSuccess) {
                    err = "cannot pad decode copies";
                    return false;
                }
                break;
            }
        }
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            err = "decode copy stream failed";
            return false;
        }
        plan_.publish(sent_);
        if (!mtp_logged_ && DecodePlan::has(plan_.ready, DecodePlan::kDraft)) {
            mtp_logged_ = true;
            basalt::log::info("basalt mistral5", "decode copies: MTP layer published (512/512 experts in VRAM)");
        }
        return true;
    }

public:
    DecodeCopies() = default;
    DecodeCopies(const DecodeCopies&) = delete;
    DecodeCopies& operator=(const DecodeCopies&) = delete;
    ~DecodeCopies() {
        if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
        if (data_) cudaFree(data_);
        if (bounce_) cudaFreeHost(bounce_);
    }

    void enable(std::vector<uint64_t> layer_bytes) {
        layer_bytes_ = std::move(layer_bytes);
        max_bytes_ = 0;
        for (uint64_t b : layer_bytes_) max_bytes_ = std::max(max_bytes_, b);
    }
    void enable(uint64_t bytes) { enable(std::vector<uint64_t>((size_t) DecodePlan::kDraft + 1, bytes)); }
    bool active() const { return data_ != nullptr; }
    uint64_t size() const { return plan_.size; }
    void new_request() { if (!active()) plan_.age = 0; }
    bool held(int l) const { return DecodePlan::has(plan_.reserved, l); }
    uint32_t ready() const { return plan_.ready; }
    const uint8_t* get(int l, int e) const {
        return DecodePlan::has(ready(), l) ? table_[l * DecodePlan::kExperts + e] : nullptr;
    }

    bool advance(core::ExpertTier& tier, std::string& err) {
        if (!max_bytes_ || pending_) return true;
        if (!active() && plan_.due() && !start(tier, err)) return false;
        if (plan_.reserved == plan_.ready) return true;
        if (file_backed_) return copy_file_safe_batch(tier, err);
        if (sent_) {
            const auto rc = cudaStreamQuery(copy_);
            if (rc == cudaErrorNotReady) return true;
            if (rc != cudaSuccess) { err = "decode copy stream failed"; return false; }
            plan_.publish(sent_);
            if (!mtp_logged_ && DecodePlan::has(plan_.ready, DecodePlan::kDraft)) {
                mtp_logged_ = true;
                basalt::log::info("basalt mistral5", "decode copies: MTP layer published (512/512 experts in VRAM)");
            }
        }
        pending_ = sent_ < plan_.copies.size();
        return true;
    }

    // Submit behind the target launch. Stop at each layer so another draft can consume it.
    bool submit(std::string& err) {
        if (!pending_ || file_backed_) return true;
        pending_ = false;
        constexpr int kBatch = 48;
        for (int i = 0; i < kBatch; ++i) {
            const auto& c = plan_.copies[sent_++];
            uint8_t* dst = data_ + c.offset;
            if (cudaMemcpyAsync(dst, c.src, c.bytes, cudaMemcpyHostToDevice, copy_) != cudaSuccess) {
                err = "cannot stage a decode expert";
                return false;
            }
            table_[c.layer * DecodePlan::kExperts + c.expert] = dst;
            if (plan_.end_layer(sent_)) {
                if (cudaMemsetAsync(dst + c.bytes, 0, kPad, copy_) != cudaSuccess) {
                    err = "cannot pad decode copies";
                    return false;
                }
                break;
            }
        }
        return true;
    }

    bool release(cudaStream_t stream, std::string& err) {
        if (data_) {
            if (cudaStreamSynchronize(stream) != cudaSuccess || cudaStreamSynchronize(copy_) != cudaSuccess ||
                cudaFree(data_) != cudaSuccess) {
                err = "cannot release decode copies";
                return false;
            }
            data_ = nullptr;
        }
        if (bounce_) {
            cudaFreeHost(bounce_);
            bounce_ = nullptr;
        }
        plan_ = {};
        sent_ = 0;
        pending_ = false;
        file_backed_ = false;
        mtp_logged_ = false;
        return true;
    }
};

}  // namespace basalt::models::mistral5
