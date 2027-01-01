// src/models/mistral5/prompt_files.cpp - the prompt path's experts that only the pack file holds: the page-locked banks their reads land
// in (prompt_file_ring.hpp), the copies from those to the staging and the events that free a bank.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/deferred_restore.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// A bank's copies to one half of the staging, on the copy stream with the others of the layer, and the bank's event behind them.
struct PromptPath::FileCopies final : PromptFileRing::Copies {
    PromptPath& path;
    uint8_t* half;

    FileCopies(PromptPath& p, int layer)
        : path(p), half(p.staging_ + (size_t) (layer % p.banks_) * (size_t) p.stage_n_ * p.m_.stage_slot()) {}

    bool over(int bank) override {
        if (cudaEventQuery(path.file_done_[(size_t) bank]) == cudaSuccess) return true;
        (void) cudaGetLastError();   // "not ready" is no error of the launches after it; wait() tells the others
        return false;
    }
    bool wait(int bank, std::string& err) override {
        return told(cudaEventSynchronize(path.file_done_[(size_t) bank]), err);
    }
    bool queue(int bank, const std::vector<PromptFileRing::Landed>& experts, std::string& err) override {
        for (const PromptFileRing::Landed& x : experts) {
            path.batch_dst_.push_back(half + (size_t) x.k * path.m_.stage_slot());
            path.batch_src_.push_back(x.from);
            path.batch_len_.push_back(x.bytes);
        }
        path.flush_copies(cudaMemcpyHostToDevice, path.copy_);
        if (!told(cudaEventRecord(path.file_done_[(size_t) bank], path.copy_), err)) return false;
        (void) over(bank);   // submits them: the host may wait for the next bank's reads
        return true;
    }

private:
    static bool told(cudaError_t e, std::string& err) {
        if (e == cudaSuccess) return true;
        err = std::string("cannot copy experts of the pack file to the card: ") + cudaGetErrorString(e);
        return false;
    }
};

// Asked for once, by the first staging with such experts, and kept while the model is loaded. Without it they are copied from the mapped file.
void PromptPath::open_files() {
    if (file_asked_) return;
    file_asked_ = true;
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    const core::FileRange& experts = m_.pack().experts_range;
    uint64_t largest = 0;
    for (const ExpertLayer& e : m_.pack().experts) largest = std::max(largest, e.blob_bytes);
    // as for the routed reads' room: what the driver still backs or, where it does not tell, only beside a RAM tier it page-locked whole
    bool locked = true;
    for (int l = 0; l < g.n_moe && locked; ++l)
        for (int e = 0; e < g.n_expert && locked; ++e) locked = !tier->ram_blob(l, e) || tier->pinned_blob(l, e);
    uint64_t left = 0;
    const bool known = routed_pins_left(left);
    int banks = PromptFileRing::kBanks;
    if (known) banks = PromptFileRing::banks_in(left - std::min(left, PromptFileRing::kAlign), largest);
    else if (!locked) banks = 0;
    std::string why = "no room is left to page-lock for their reads";
    for (; banks > 0; banks /= 2) {
        if (cudaHostAlloc(&file_pin_, PromptFileRing::bytes(largest, banks) + PromptFileRing::kAlign, cudaHostAllocDefault) == cudaSuccess) break;
        (void) cudaGetLastError();
        file_pin_ = nullptr;
    }
    bool ok = banks > 0;
    for (int b = 0; b < banks && ok; ++b) {
        cudaEvent_t done = nullptr;
        const cudaError_t e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
        ok = e == cudaSuccess;
        if (ok) {
            file_done_.push_back(done);
        } else {
            (void) cudaGetLastError();
            why = std::string("no events for their copies: ") + cudaGetErrorString(e);
        }
    }
    const bool keep_cache = core::should_keep_page_cache(experts.bytes);
    const bool need_ring = tier && tier->sparse_down();
    // past what the driver backs a card stops answering: it gets the room back then
    ok = ok && core::devices_allocate({-1}, why);
    if (ok) {
        uint8_t* host = static_cast<uint8_t*>(file_pin_);
        if (const uint64_t in = reinterpret_cast<uintptr_t>(host) % PromptFileRing::kAlign) host += PromptFileRing::kAlign - in;
        const platform::FileCache cache =
            (need_ring && keep_cache) ? platform::FileCache::Use : platform::FileCache::BypassOnLinux;
        ok = file_ring_.open(experts.path, m_.fd(), experts.offset + experts.bytes, host, banks, largest, why, cache);
    }
    if (!ok) {
        close_files();
        basalt::log::warn("basalt mistral5", "prompt path: experts only the pack file holds are copied in from its mapping, not read ahead (%s)",
                          why.c_str());
        return;
    }
    // Where the RAM keeps the whole file cached the mapping gives them as fast as RAM does: no reads around that cache,
    // unless column-major W_down needs staging to permute raw file bytes.
    if (!need_ring && file_ring_.unbuffered() && keep_cache) {
        close_files();
        basalt::log::info("basalt mistral5", "prompt path: experts only the pack file holds are copied in from the file cache, which has room for all");
        return;
    }
    basalt::log::info("basalt mistral5", "prompt path: experts only the pack file holds are read ahead through %llu MiB of page-locked memory",
                      (unsigned long long) (PromptFileRing::bytes(largest, banks) >> 20));
}

void PromptPath::close_files() {
    file_ring_.close();   // what is being read lands first
    for (cudaEvent_t e : file_done_) cudaEventDestroy(e);
    file_done_.clear();
    if (file_pin_) cudaFreeHost(file_pin_);
    file_pin_ = nullptr;
    if (file_stage_) platform::free_aligned(file_stage_);
    file_stage_ = nullptr;
    file_stage_cap_ = 0;
}

// The reads of layer `l` on their way, as far as banks are free. A pass begins with layer 0; a copy that begin() staged from a displaced one
// serves the first pass, so that one does not read it.
void PromptPath::read_files(int l) {
    if (l == 0) {
        file_ring_.begin_pass();
        const core::ExpertTier* tier = m_.tier();
        for (size_t i = 0; i < ram_.size(); ++i) {
            uint64_t down_off = 0;
            int ne = 0, nf = 0;
            if (tier && tier->fmt((int) i).sparse_down) {
                const auto& f = tier->fmt((int) i);
                down_off = f.down_off;
                ne = (int) f.n_embd;
                nf = (int) f.n_ff;
            }
            for (const Staged& x : ram_[i])
                if (x.file && !x.ready) file_ring_.add((int) i, {x.at, x.bytes, x.k, down_off, ne, nf});
        }
    }
    FileCopies copies(*this, l);
    file_ring_.read_ahead(copies);
}

bool PromptPath::copy_files(int l, cudaStream_t st, std::string& err) {
    // The host may wait for reads now. The driver can hold queued work until a query: submit the layer before's kernels and the RAM tier's copies.
    (void) cudaStreamQuery(st);
    (void) cudaStreamQuery(copy_);
    (void) cudaGetLastError();
    FileCopies copies(*this, l);
    if (file_ring_.take(l, copies, err)) return true;
    err = "mistral5 prompt: " + err;
    return false;
}

cudaError_t PromptPath::copy_unringed_expert(int l, const Staged& x, uint8_t* to) {
    const core::ExpertTier* tier = m_.tier();
    if (!x.file || !tier || !tier->fmt(l).sparse_down)
        return cudaMemcpyAsync(to, x.host, (size_t) x.bytes, cudaMemcpyHostToDevice, copy_);
    if (file_stage_cap_ < (size_t) x.bytes) {
        if (file_stage_) platform::free_aligned(file_stage_);
        file_stage_ = static_cast<uint8_t*>(platform::alloc_aligned((size_t) x.bytes, 64));
        file_stage_cap_ = file_stage_ ? (size_t) x.bytes : 0;
        if (!file_stage_) return cudaErrorMemoryAllocation;
    }
    std::memcpy(file_stage_, x.host, (size_t) x.bytes);
    const auto& f = tier->fmt(l);
    kernels::cpu::mxfp4_permute_down_colmajor(file_stage_ + f.down_off, (int) f.n_embd, (int) f.n_ff);
    const cudaError_t e = cudaMemcpyAsync(to, file_stage_, (size_t) x.bytes, cudaMemcpyHostToDevice, copy_);
    return e == cudaSuccess ? cudaStreamSynchronize(copy_) : e;
}

bool PromptPath::end(cudaStream_t st, std::string& err, bool defer_peer) {
    if (!began_) {
        const bool has_def = m_.tier() && m_.tier()->has_deferred_restore();
        return core::drain_deferred_on_end(began_, defer_peer, has_def,
                                           [&] { return restore_tier(st, err, /*boundary=*/-1, /*defer_peer=*/false); });
    }
    began_ = aged_ = false;
    tier_epoch_ = 0;
    routed_end();
    const cudaError_t se = cudaStreamSynchronize(st);
    const cudaError_t ce = copy_ ? cudaStreamSynchronize(copy_) : cudaSuccess;
    free_all();
    if (se != cudaSuccess || ce != cudaSuccess) {
        err = std::string("prompt stream sync failed before tier restore: ") +
              cudaGetErrorString(se != cudaSuccess ? se : ce);
        return false;
    }
    return restore_tier(st, err, boundary_, defer_peer);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, int64_t boundary, bool defer_peer) {
    if (!m_.experts()->release_copies(st, err)) return false;
    core::ExpertTier* tier = m_.tier();
    if (boundary >= 0) {
        if (!tier->reclaim_to(boundary, err)) return false;
        defer_peer = false;
    } else {
        // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
        bool no_room = false;
        if (!tier->reclaim(err, true, &no_room, defer_peer)) {
            if (!no_room) return false;
            basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
            err.clear();
        }
        if (!m_.vram_loan() && !tier->grow(/*live_fit=*/true)) {
            err = "cannot restore the expert tier copies after the prompt";
            return false;
        }
    }
    if (!m_.experts()->prompt_begin(st, err, /*drain_restore=*/!defer_peer)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

}  // namespace basalt::models::mistral5
