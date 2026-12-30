// src/core/conversation_store_write.cpp - writing a conversation into the store: entries, put, the writer thread and the container writes.
#include "basalt/core/conversation_store.hpp"
#include "conversation_store_format.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <optional>


namespace basalt::core {

// ------------------------------------------------------------------------------------------------ writing

namespace {

using Checks = std::vector<const ConversationCheckpoint*>;

// The same live prefix can be saved with different checkpoint boundaries or kinds.
std::string snapshot_name(uint64_t identity, uint64_t key, const Checks& checks) {
    for (const auto* c : checks) {
        const uint64_t boundary[] = {c->ids.size(), (uint64_t) c->source};
        key = conversation_store_hash(boundary, sizeof boundary, key);
    }
    return conversation_name(identity, key);
}

Checks refs_of(const std::vector<ConversationCheckpoint>& v) {
    Checks r;
    for (const auto& c : v) r.push_back(&c);
    return r;
}

// Whether a conversation can be stored: live tokens, and checkpoints that are prefixes of them with their pictures.
bool storable(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, const Checks& checks) {
    if (ids.empty()) return false;
    for (const ConversationCheckpoint* c : checks)
        if (c->ids.empty() || c->ids.size() > ids.size() || !std::equal(c->ids.begin(), c->ids.end(), ids.begin()) ||
            c->imgs != imgs_below(imgs, (int64_t) c->ids.size()) || !c->stage_parts.empty())
            return false;
    return true;
}

// The live end a reply past the last checkpoint: stored as of that checkpoint (the next turn goes on from there; a
// reply sent back as it was is read again), whose state file then stands in for the live state.  The tokens it is
// stored with, or 0 when the live end is stored.
size_t stored_end(const std::vector<int32_t>& ids, const Checks& checks) {
    size_t deepest = 0;
    for (const ConversationCheckpoint* c : checks) deepest = std::max(deepest, c->ids.size());
    return deepest >= 2 && deepest < ids.size() && ids.size() - deepest <= (size_t) kLiveSlack ? deepest : 0;
}

// Whether `prefix_imgs` matches the subset of `all` whose start position is below `tokens` (allocation-free).
bool imgs_match_prefix(const std::vector<ConversationImageKey>& prefix_imgs,
                       const std::vector<ConversationImageKey>& all, int64_t tokens) noexcept {
    size_t i = 0;
    for (const auto& k : all) {
        if (k.start >= tokens) continue;
        if (i >= prefix_imgs.size() || !(prefix_imgs[i] == k)) return false;
        ++i;
    }
    return i == prefix_imgs.size();
}

}  // namespace

// The entry of a conversation of `bytes`, not indexed yet: what its indexing allocates, allocated.
std::unique_ptr<ConversationStore::Entry> ConversationStore::entry_of(const ConversationSource& c, uint64_t bytes) const {
    auto e = std::make_unique<Entry>();
    e->key = key_of(*c.ids, *c.imgs, c.adapter);
    e->name = snapshot_name(identity_, e->key, c.checkpoints);
    e->bytes = bytes;
    e->adapter = c.adapter;
    e->ids = *c.ids;
    e->imgs = *c.imgs;
    for (const ConversationCheckpoint* k : c.checkpoints) {
        e->checks.push_back((int64_t) k->ids.size());
        e->sources.push_back((uint8_t) k->source);
    }
    return e;
}

void ConversationStore::stamp_entry_locked(Entry& e) {
    e.mtime = basalt::platform::file_time_now();
    ++revision_;
    e.used = ++clock_;
    e.id = ++next_id_;
}

// Under value eviction, a growing conversation inherits reuse hits from any stored shorter (or equal) prefix so its
// newest turn does not start at 0 hits and lose to its own older snapshot.
void ConversationStore::inherit_prefix_hits_locked(Entry& fresh) const noexcept {
    if (!value_eviction_) return;
    for (const auto& old_ptr : entries_) {
        const Entry& old = *old_ptr;
        if (&old == &fresh || !old.mine || old.adapter != fresh.adapter || old.hits <= fresh.hits) continue;
        if (old.ids.size() > fresh.ids.size() || !std::equal(old.ids.begin(), old.ids.end(), fresh.ids.begin())) continue;
        if (!imgs_match_prefix(old.imgs, fresh.imgs, (int64_t) old.ids.size())) continue;
        fresh.hits = old.hits;
    }
}

// A rewrite replaces only the same snapshot. Other checkpoint sets still serve older branches.
void ConversationStore::drop_previous_locked(Entry& fresh, bool keep_file) {
    inherit_prefix_hits_locked(fresh);
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& old = *entries_[i];
        if (&old != &fresh && old.mine && old.name == fresh.name) {
            if (old.hits > fresh.hits) fresh.hits = old.hits;
            drop_locked(i, keep_file);
            return;
        }
    }
}

bool ConversationStore::put(SavedConversation&& image, uint64_t queue_cap) {
    if (!open_ || !image.stage_images.empty()) return false;
    const Checks checks = refs_of(image.checkpoints);
    if (!storable(image.live.ids, image.live.imgs, checks)) return false;
    if (const size_t end = stored_end(image.live.ids, checks); end > 0) {
        auto imgs = imgs_below(image.live.imgs, (int64_t) end);
        image.live.ids.resize(end);
        image.live.imgs = std::move(imgs);
        image.live.state_a = {};
        image.live.state_b = {};
        image.live.state_c = {};
        image.live.state_d = {};
        image.live.state_e = {};
    }
    const uint64_t bytes = image.bytes();
    if (!within_budget(bytes) || !within_queue(bytes, queue_cap)) return false;
    DirLock dl(*this);   // before mu_: the eviction below runs under the directory's lock, without waiting on it
    std::unique_lock<std::mutex> lk(mu_);
    if (const uint64_t queued = queue_bytes_ + writing_bytes_; !conversation_queue_takes(queued, bytes, queue_cap)) {
        lk.unlock();
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %zu tokens (%llu MiB) is not written "
                          "to disk: %llu MiB still wait for the writer, whose queue holds %llu MiB "
                          "(--conversation-cache-disk-queue-mib)", image.live.ids.size(),
                          (unsigned long long) (bytes >> 20), (unsigned long long) (queued >> 20),
                          (unsigned long long) (queue_cap >> 20));
        return false;
    }
    const auto refuse_budget = [&](uint64_t have) {
        ++refused_budget_;
        const bool say = !over_said_.exchange(true);
        lk.unlock();
        if (say)
            basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to "
                              "disk: the folder holds %llu MiB of %llu MiB and no eviction can make room "
                              "(--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                              (unsigned long long) (have >> 20), (unsigned long long) (budget_ >> 20));
        return false;
    };
    const uint64_t counted = counted_bytes_locked();
    if (!projected_budget_locked(bytes, counted)) return refuse_budget(counted);
    auto job = std::make_shared<Job>();
    auto fresh = entry_of(image_source(image), 0);
    fresh->hits = image.hits;
    inherit_prefix_hits_locked(*fresh);
    job->key = fresh->key;
    job->name = fresh->name;
    job->bytes = bytes;
    fresh->job = job;
    // Allocate both slots before trimming. The unnamed, zero-byte entry stays out of the refresh and eviction decisions.
    std::string name;
    name.swap(fresh->name);
    Entry* entry = fresh.get();
    queue_.push_back(job);
    try {
        entries_.push_back(std::move(fresh));
    } catch (...) {
        queue_.pop_back();
        throw;
    }
    if (counted > budget_ - bytes) {
        const auto discard = [&] {
            std::erase_if(entries_, [entry](const auto& e) { return e.get() == entry; });
            queue_.pop_back();
        };
        try {
            evict_locked(bytes);
        } catch (...) {
            discard();
            throw;
        }
        if (const uint64_t have = counted_bytes_locked(); have > budget_ - bytes) {
            discard();
            return refuse_budget(have);
        }
    }
    entry->name.swap(name);
    entry->bytes = bytes;
    stamp_entry_locked(*entry);
    // The writer keeps the prior snapshot until the replacement is written and indexed.
    static_assert(std::is_nothrow_move_assignable_v<SavedConversation>);
    job->image = std::move(image);
    queue_bytes_ += bytes;
    cv_.notify_all();
    return true;
}

uint64_t ConversationStore::write_bytes(size_t tokens) {
    // the write buffer, the files' tables (a hash per MiB, a section per part), the tokens as stored and as indexed
    return kStage + (2ull << 20) + (uint64_t) tokens * 8;
}

bool ConversationStore::may_take(uint64_t bytes) const {
    // a write from the source holds no image in the writer's queue, so the queue's cap does not apply to it
    return bytes <= budget_ && fits(bytes, std::numeric_limits<uint64_t>::max());
}

namespace {
thread_local const ConversationStore* t_writing = nullptr;   // the store whose write() runs on this thread
}

bool ConversationStore::writing_here() const {
    return t_writing == this;
}

bool ConversationStore::write(const ConversationSource& src, std::string& error,
                              const std::function<void()>& progress) try {
    if (!open_ || !src.ids || !src.imgs) { error = "conversation store: nothing to write"; return false; }
    // from its own progress it would wait for write_mu_, which it holds or will take next
    if (writing_here()) { error = "conversation store: a write is in progress on this thread"; return false; }
    struct Here {
        const ConversationStore* was;
        ~Here() { t_writing = was; }
    } here{t_writing};
    t_writing = this;
    // what put() stores of an image: its checkpoints, and the live end as of the last one when it is a reply
    // past it
    ConversationSource img = src;
    if (!storable(*src.ids, *src.imgs, img.checkpoints)) {
        error = "conversation store: its checkpoints are not prefixes of it";
        return false;
    }
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    if (const size_t end = stored_end(*src.ids, img.checkpoints); end > 0) {
        ids.assign(src.ids->begin(), src.ids->begin() + (std::ptrdiff_t) end);
        imgs = imgs_below(*src.imgs, (int64_t) end);
        img.ids = &ids;
        img.imgs = &imgs;
        img.live = {};
    }
    Job job;
    job.key = key_of(*img.ids, *img.imgs, img.adapter);
    job.name = snapshot_name(identity_, job.key, img.checkpoints);
    job.bytes = img.bytes();
    if (job.bytes > budget_) {   // the eviction after it would remove it again
        char text[160];
        std::snprintf(text, sizeof text, "conversation store: %.2f GiB of state do not fit the %.2f GiB budget",
                      (double) job.bytes / 1073741824.0, (double) budget_ / 1073741824.0);
        error = text;
        return false;
    }
    if (progress) {
        const auto note = [&progress](ConversationBytes& b) {
            if (!b.read) return;
            b.read = [read = std::move(b.read), &progress](uint64_t o, uint8_t* d, uint64_t n) {
                progress();
                return read(o, d, n);
            };
        };
        for (auto& part : img.live) note(part);
        for (auto& layer : img.kv)
            for (auto& part : layer.parts) note(part);
    }
    {   // after a write in progress on the writer thread, before the queued ones
        std::lock_guard<std::mutex> lk(mu_);
        ++direct_waiting_;
    }
    std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
    while (!wl.try_lock_for(std::chrono::seconds(1)))
        if (progress) progress();
    uint64_t revision = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        --direct_waiting_;
        if (!projected_budget_locked(job.bytes, counted_bytes_locked())) {
            ++refused_budget_;
            cv_.notify_all();
            error = "conversation store: the disk budget has no room for the write";
            return false;
        }
        revision = revision_;
        active_write_ = &job;
    }
    // The conversation file stays beside its name until it has been checked: the index and the files it names are
    // as they were while this can still fail.  What a write that is not published holds goes whichever way it ends.
    std::string staged;
    struct End {
        ConversationStore& st;
        Job& job;
        const std::string& staged;
        bool published = false;
        ~End() {
            // a failed allocation here leaves the files to a later pass
            try {
                if (!published && !staged.empty()) basalt::platform::remove_file(staged);
            } catch (const std::bad_alloc&) {
            }
            DirLock dl(st);   // before mu_: the clean-up below runs under the directory's lock
            std::lock_guard<std::mutex> lk(st.mu_);
            st.active_write_ = nullptr;
            if (!published) {
                st.release_locked(job.held);
                ++st.stats_.dropped;
            }
            try {
                if (st.queue_.empty()) st.gc_locked(0);
                st.unlink_unread_locked();
            } catch (const std::bad_alloc&) {
            }
            basalt::platform::unlock_file(st.writer_lock_);
            st.cv_.notify_all();
        }
    } end{*this, job, staged};
    uint64_t wrote = 0, whole = 0, file_bytes = 0;
    std::string why;
    bool ok = write_now(job, img, wrote, whole, why, &staged, false, progress);
    // its entry before the file takes its name: from there to the index taking it, nothing allocates
    std::unique_ptr<Entry> fresh;
    if (ok) {
        file_bytes = job.file_bytes;
        fresh = entry_of(img, file_bytes);
        fresh->head = job.head;
        fresh->table = std::move(job.table);
        fresh->blocks = std::move(job.blocks);
        fresh->check_keys = std::move(job.check_keys);
    }
    std::optional<DirLock> dl;   // before publish_mu_ / mu_: the rename below needs the directory's lock
    if (ok) dl.emplace(*this);
    std::unique_lock<std::shared_mutex> publication(publish_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    stats_.written_bytes += wrote;
    if (ok && revision != revision_) {
        ok = false;
        why = "the index changed during the write";
    }
    if (ok) {
        entries_.reserve(entries_.size() + 1);
        // what the budget keeps once it has evicted every other conversation: this one's files against the whole
        // budget — the queued images count against it too, and files larger than it are not put in place
        std::vector<std::string> held = job.held;
        std::sort(held.begin(), held.end());
        held.erase(std::unique(held.begin(), held.end()), held.end());
        uint64_t kept = file_bytes;
        for (const std::string& name : held)
            if (auto it = parts_.find(name); it != parts_.end()) kept += it->second.bytes;
        if (kept > budget_) {   // its eviction would follow every other one's
            char text[160];
            std::snprintf(text, sizeof text, "its files, %.2f GiB, do not fit the %.2f GiB budget",
                          (double) kept / 1073741824.0, (double) budget_ / 1073741824.0);
            ok = false;
            why = text;
        }
    }
    if (ok && !dl->held()) {
        ok = false;
        why = "cannot lock the directory";
    } else if (ok && !basalt::platform::rename_replace(staged, dir_ + "/" + job.name)) {
        ok = false;
        why = "cannot replace " + job.name;
    }
    if (ok) {
        fresh->refs = std::move(job.held);
        inherit_prefix_hits_locked(*fresh);
        Entry& e = *entries_.emplace_back(std::move(fresh));
        stamp_entry_locked(e);
        const uint64_t entry_id = e.id;
        end.published = true;
        active_write_ = nullptr;
        ++stats_.written;
        ++stats_.streamed;   // the caller-thread path: no image of it was ever in RAM
        stats_.streamed_bytes += wrote;
        stats_.whole_bytes += whole;
        try {   // indexed: an allocation that fails from here leaves the rest to a later write's eviction
            drop_previous_locked(e, true);
            evict_locked(0, entry_id);
        } catch (const std::bad_alloc&) {
        }
        ok = std::any_of(entries_.begin(), entries_.end(), [&](const auto& k) { return k->id == entry_id; });
        if (!ok) why = "the budget did not hold it: evicted as it was written";
    }
    if (!ok) error = "conversation store: " + why;
    return ok;
} catch (const std::bad_alloc&) {
    error = "conversation store: allocation failed";
    return false;
}

void ConversationStore::writer() {
    // Favor foreground reads while allowing saves to progress on a busy drive.
    platform::low_priority_thread_io();
    for (;;) {
        std::shared_ptr<Job> job;
        // one write at a time: a write() holds the files until it has finished, and one that waits goes first
        std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || (!queue_.empty() && direct_waiting_ == 0); });
            if (queue_.empty()) return;   // stop_ with nothing left
            lk.unlock();
            wl.lock();
            lk.lock();
            if (queue_.empty()) {   // dropped meanwhile
                idle_.notify_all();
                continue;
            }
            if (direct_waiting_ > 0 && !stop_) continue;
            job = std::move(queue_.front());
            queue_.pop_front();
            queue_bytes_ -= job->bytes;
            writing_bytes_ = job->bytes;
            active_write_ = job.get();
            busy_ = true;
        }
        std::string why;
        const char* oom = nullptr;
        uint64_t wrote = 0, whole = 0;
        bool ok = false;
        try {
            ok = write_now(*job, image_source(job->image), wrote, whole, why, nullptr, true, {});
        } catch (const std::bad_alloc&) {
            ok = false;
            oom = "conversation store: allocation failed";
        }
        if (!ok) basalt::log::warn("basalt serve", "conversation cache: %s", oom ? oom : why.c_str());
        std::unique_lock<std::mutex> lk(mu_);
        writing_bytes_ = 0;
        active_write_ = nullptr;
        stats_.written_bytes += wrote;
        uint64_t published_id = 0;
        Entry* mine = nullptr;
        for (auto& e : entries_) if (e->job == job) mine = e.get();
        if (mine == nullptr) {
            // dropped while it was being written: the file is nobody's
            if (ok) {
                try { basalt::platform::remove_file(dir_ + "/" + job->name); } catch (const std::bad_alloc&) {}
            }
            release_locked(job->held);
        } else if (!ok) {
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
            release_locked(job->held);
            ++stats_.dropped;
        } else {
            // the index switches to the file: header and table as written
            mine->head = job->head;
            mine->table = std::move(job->table);
            mine->bytes = job->file_bytes;
            mine->blocks = std::move(job->blocks);
            mine->check_keys = std::move(job->check_keys);
            mine->refs = std::move(job->held);
            mine->job.reset();
            ++stats_.written;
            over_said_ = false;
            queue_said_ = false;
            stats_.whole_bytes += whole;
            published_id = mine->id;
            drop_previous_locked(*mine, true);   // the replacement landed: the previous copy goes now
        }
        lk.unlock();
        DirLock dl(*this);   // before mu_ again: the clean-up below runs under the directory's lock
        lk.lock();
        try {
            if (queue_.empty()) gc_locked(0);   // between bursts: the files the writes left behind
            evict_locked(0, published_id);
            unlink_unread_locked();
        } catch (const std::bad_alloc&) {}
        basalt::platform::unlock_file(writer_lock_);
        lk.unlock();
        job.reset();   // its image's RAM is free before a flush returns
        lk.lock();
        busy_ = false;
        idle_.notify_all();
    }
}

// Writes `job` from `src`; false with the reason when the volume is short of room or the write failed.
// `background` (the writer thread) queues behind a slow legitimate writer instead of abandoning the job;
// a write() on a request thread keeps the single bound.
bool ConversationStore::write_now(Job& job, const ConversationSource& src, uint64_t& wrote, uint64_t& whole,
                                  std::string& why, std::string* staged, bool background,
                                  const std::function<void()>& progress) {
    const uint64_t free_bytes = basalt::platform::disk_free_bytes(dir_);
    if (free_bytes >= kSpaceFloor && job.bytes <= free_bytes - kSpaceFloor)
        return write_job(job, src, wrote, whole, why, staged, background, progress);
    char text[512];
    std::snprintf(text, sizeof text, "%s has %.1f GiB free, not written (%.1f GiB image, %.0f GiB kept free)",
                  dir_.c_str(), (double) free_bytes / 1073741824.0, (double) job.bytes / 1073741824.0,
                  (double) kSpaceFloor / 1073741824.0);
    why = text;
    return false;
}

// `staged`: the conversation file is left written under a temporary name, given there, for the caller to put in place.
bool ConversationStore::write_job(Job& job, const ConversationSource& img, uint64_t& wrote, uint64_t& whole,
                                  std::string& error, std::string* staged, bool background,
                                  const std::function<void()>& progress) {
    for (const ConversationKvSource& kv : img.kv)   // the head section keeps held_from + 1, 0 when not known
        if (kv.held_from < -1 || kv.held_from == std::numeric_limits<int64_t>::max()) {
            error = "conversation store: a K/V layer's held cell is out of range";
            return false;
        }
    const std::vector<int32_t>& ids = *img.ids;
    const std::vector<ConversationImageKey>& imgs = *img.imgs;
    const int64_t n_ids = (int64_t) ids.size();
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    // each layer's bytes per cell and per pooled row; whole blocks need every layer's buffers to divide evenly
    std::vector<Rate> rates(img.kv.size());
    bool blocky = !img.kv.empty() && kBlockCells % ib == 0;
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        for (int k = 0; k < 4; ++k) {
            const uint64_t size = kv.parts[(size_t) k].size;
            rates[i].cell[k] = kv.cells > 0 ? size / (uint64_t) kv.cells : 0;
            if (kv.cells <= 0 || size % (uint64_t) kv.cells) blocky = false;
        }
        const uint64_t pooled = kv.parts[4].size;
        rates[i].row = kv.pooled_rows > 0 ? pooled / (uint64_t) kv.pooled_rows : 0;
        if ((kv.pooled_rows > 0 && pooled % (uint64_t) kv.pooled_rows) || (kv.pooled_rows == 0 && pooled != 0))
            blocky = false;
        if (kv.page_size <= 0 || kBlockCells % kv.page_size || kv.cells < n_ids ||
            (kv.pooled_rows > 0 && kv.pooled_rows < n_ids / ib))
            blocky = false;
    }
    const int64_t nb = blocky ? n_ids / kBlockCells : 0;
    const int64_t tail_from = nb * kBlockCells;
    Aligned stage(kStage);
    if (!stage.p) { error = "no write buffer"; return false; }
    // One process writes at a time: from here until the index has the conversation (the caller then lets go), no other
    // removes a file this one finds there.  Both locks are taken before mu_: a holder that does not let go costs
    // this write, never a mutex held through the wait.  The writer thread parks behind a slow legitimate writer
    // (re-checking the job is still wanted) instead of abandoning it at the bound; a request thread keeps it.
    basalt::platform::FileLock taken;
    if (!basalt::platform::lock_file_within(dir_ + "/" + kWriterName, kWriterLockWaitMs, taken, progress)) {
        // Only real contention is worth waiting out again: a permanent error (the lock path is a directory, say)
        // fails identically on every retry, so the writer fails the job at once and keeps the stored snapshot
        // instead of spinning a core or parking behind it.
        while (background && basalt::platform::lock_failed_on_contention()) {
            std::unique_lock<std::mutex> lk(mu_);
            const bool wanted = !stop_ && std::any_of(entries_.begin(), entries_.end(),
                                                      [&](const auto& e) { return e->job.get() == &job; });
            if (!wanted) break;
            lk.unlock();
            if (!basalt::platform::lock_file_within(dir_ + "/" + kWriterName, kWriterLockWaitMs, taken, progress)) {
                if (basalt::platform::lock_failed_on_contention()) continue;
                break;   // turned permanent while waiting: stop, the error below says why
            }
            break;
        }
        if (taken.handle == -1) {
            error = "cannot lock the conversation store for writing: " +
                    basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + " (" +
                    std::to_string(basalt::platform::lock_waited_ms()) + " ms waited)";
            return false;
        }
    }
    {
        std::optional<DirLock> dl;   // refresh only, as before: the parts below run under the writer lock alone
        int64_t backoff_ms = 100;
        while (true) {
            dl.emplace(*this);
            if (dl->held() || !background) break;
            std::unique_lock<std::mutex> lk(mu_);
            const bool wanted = !stop_ && std::any_of(entries_.begin(), entries_.end(),
                                                      [&](const auto& e) { return e->job.get() == &job; });
            if (!wanted) break;
            lk.unlock();
            // read the failure's kind before the failed lock goes away; a permanent one ends the wait
            if (!basalt::platform::lock_failed_on_contention()) break;
            dl.reset();
            std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
            backoff_ms = std::min<int64_t>(backoff_ms * 2, 1000);
        }
        if (!dl->held()) {
            basalt::platform::unlock_file(taken);
            error = "conversation store: cannot lock the directory: " +
                    basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + " (" +
                    std::to_string(basalt::platform::lock_waited_ms()) + " ms waited)";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        writer_lock_ = std::move(taken);
        refresh_locked();
    }
    // Part files (K/V blocks and checkpoint states): named by prefix and content hashes, written in parallel
    // (when reading from immutable host memory in background mode) with batched durability syncing before rename.
    // Every referenced part is synced and renamed into place before the root conversation file is written,
    // preserving atomic crash consistency.
    struct PartSpec {
        char kind = 0;
        size_t result_idx = 0;
        Srcs srcs;
        Header h{};
        std::vector<uint64_t> hashes;
        uint64_t key = 0;
        std::string name, path, tmp;
        uint64_t file_bytes = 0;
        int fd = -1;
        bool placed = false;
    };
    std::vector<PartSpec> specs;
    specs.reserve((size_t) nb + img.checkpoints.size());
    job.blocks.assign((size_t) nb, 0);
    job.check_keys.assign(img.checkpoints.size(), 0);
    const uint64_t prefix_seed = adapter_seed(img.adapter);
    Xxh64Stream prefix_stream(prefix_seed);
    for (int64_t b = 0; b < nb; ++b) {
        PartSpec sp;
        sp.kind = 'b';
        sp.result_idx = (size_t) b;
        const int64_t c0 = b * kBlockCells;
        prefix_stream.update(ids.data() + c0, (size_t) kBlockCells * sizeof(int32_t));
        for (size_t i = 0; i < img.kv.size(); ++i) {
            const ConversationKvSource& kv = img.kv[i];
            for (int k = 0; k < 5; ++k) {
                const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
                const uint64_t base = unit * (uint64_t) (k < 4 ? c0 : c0 / ib);
                const uint64_t n = unit * (uint64_t) (k < 4 ? kBlockCells : kBlockCells / ib);
                add(sp.srcs, kK + k, (uint32_t) i, n, kv.parts[(size_t) k], base);
            }
        }
        std::memset(&sp.h, 0, sizeof sp.h);
        sp.h.file_kind = kBlockFile;
        sp.h.prefix_key = key_from_ids_hash(prefix_stream.digest(), (size_t) (c0 + kBlockCells), imgs);
        sp.h.n_kv = (int64_t) img.kv.size();
        sp.h.block_cells = kBlockCells;
        sp.h.position = b;
        specs.push_back(std::move(sp));
    }
    Xxh64Stream ck_stream(prefix_seed);
    size_t ck_hashed = 0;
    for (size_t j = 0; j < img.checkpoints.size(); ++j) {
        const ConversationCheckpoint* c = img.checkpoints[j];
        PartSpec sp;
        sp.kind = 's';
        sp.result_idx = j;
        add_state(sp.srcs, state_bytes(*c), 0);
        std::memset(&sp.h, 0, sizeof sp.h);
        sp.h.file_kind = kStateFile;
        if (c->ids.size() >= ck_hashed) {
            ck_stream.update(ids.data() + ck_hashed, (c->ids.size() - ck_hashed) * sizeof(int32_t));
            ck_hashed = c->ids.size();
            sp.h.prefix_key = key_from_ids_hash(ck_stream.digest(), ck_hashed, imgs);
        } else {
            sp.h.prefix_key = key_of(ids.data(), c->ids.size(), imgs, img.adapter);
        }
        sp.h.n_ids = 0;
        sp.h.position = (int64_t) c->ids.size();
        specs.push_back(std::move(sp));
    }
    std::vector<PartSpec*> to_write;
    std::vector<std::string> in_job_dups;
    struct PartsGuard {
        ConversationStore& st;
        std::vector<PartSpec*>& list;
        ~PartsGuard() {
            for (PartSpec* sp : list) {
                if (sp->fd >= 0) {
                    basalt::platform::close_fd(sp->fd);
                    sp->fd = -1;
                }
            }
            bool any_unplaced = false;
            for (PartSpec* sp : list) {
                if (!sp->placed) {
                    any_unplaced = true;
                    try { basalt::platform::remove_file(sp->tmp); } catch (const std::bad_alloc&) {}
                }
            }
            if (any_unplaced) {
                std::lock_guard<std::mutex> lk(st.mu_);
                for (PartSpec* sp : list)
                    if (!sp->placed) st.parts_.erase(sp->name);
            }
        }
    } parts_guard{*this, to_write};
    constexpr size_t kMaxOpenParts = 64;
    constexpr size_t kPartWorkers = 4;
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t max_threads = hw > 1u ? std::min<size_t>(hw, kPartWorkers) : 1;
    std::vector<std::unique_ptr<Aligned>> extra_stages;
    if (background && specs.size() > 1 && max_threads > 1) {
        const size_t want = std::min(max_threads, specs.size());
        extra_stages.reserve(want - 1);
        for (size_t t = 1; t < want; ++t) {
            auto buf = std::make_unique<Aligned>(kStage);
            if (!buf->p) break;
            extra_stages.push_back(std::move(buf));
        }
    }
    if (background && specs.size() > 1 && !extra_stages.empty()) {
        const size_t active_threads = 1 + extra_stages.size();
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false}, oom{false};
        auto hash_work = [&](Aligned& buf) {
            try {
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= specs.size()) break;
                    PartSpec& sp = specs[i];
                    number_blocks(sp.srcs);
                    if (!hash_srcs(sp.srcs, buf, sp.hashes, /*parallel=*/false)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    sp.key = content_key(table_of(sp.srcs), sp.hashes, sp.h.prefix_key);
                }
            } catch (const std::bad_alloc&) {
                oom.store(true, std::memory_order_relaxed);
                failed.store(true, std::memory_order_relaxed);
            }
        };
        {
            struct Pool {
                std::vector<std::thread> threads;
                ~Pool() {
                    for (std::thread& t : threads)
                        if (t.joinable()) t.join();
                }
            } pool;
            try {
                pool.threads.reserve(active_threads - 1);
                for (size_t t = 1; t < active_threads; ++t)
                    pool.threads.emplace_back(hash_work, std::ref(*extra_stages[t - 1]));
            } catch (const std::system_error&) {
            } catch (const std::bad_alloc&) {
            }
            hash_work(stage);
        }
        if (oom.load(std::memory_order_relaxed)) throw std::bad_alloc();
        if (failed.load(std::memory_order_relaxed)) {
            error = "cannot read the state to write";
            return false;
        }
    } else {
        for (PartSpec& sp : specs) {
            number_blocks(sp.srcs);
            if (!hash_srcs(sp.srcs, stage, sp.hashes)) {
                error = "cannot read the state to write";
                return false;
            }
            sp.key = content_key(table_of(sp.srcs), sp.hashes, sp.h.prefix_key);
        }
    }
    for (PartSpec& sp : specs) {
        (sp.kind == 'b' ? job.blocks : job.check_keys)[sp.result_idx] = sp.key;
        sp.name = part_name(identity_, sp.kind, sp.key);
        bool is_new = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = parts_.find(sp.name);
            job.held.push_back(sp.name);
            if (it != parts_.end()) {
                ++it->second.refs;
                if (it->second.bytes > 0) whole += it->second.bytes;
                else in_job_dups.push_back(sp.name);
            } else {
                PartFile& p = parts_[sp.name];
                p.refs = 1;
                p.mtime = basalt::platform::file_time_now();
                is_new = true;
            }
        }
        if (is_new) {
            sp.h.identity = identity_;
            sp.h.key = sp.key;
            std::copy(img.geometry.begin(), img.geometry.end(), sp.h.geometry);
            sp.h.layer_lo = img.layer_lo;
            sp.h.layer_hi = img.layer_hi;
            sp.path = dir_ + "/" + sp.name;
            sp.tmp = temp_path(sp.path);
            to_write.push_back(&sp);
        }
    }
    // Process new part files in bounded batches so open file descriptors stay well below OS limits while
    // overlapping writes (up to 4 workers in background mode) and coalescing fdatasync calls before rename.
    for (size_t off = 0; off < to_write.size(); off += kMaxOpenParts) {
        const size_t count = std::min(kMaxOpenParts, to_write.size() - off);
        // 1) Write payload + metadata to .tmp files without per-file fdatasync yet.
        if (background && count > 1 && !extra_stages.empty()) {
            const size_t active_threads = std::min(1 + extra_stages.size(), count);
            std::atomic<size_t> next{0};
            std::atomic<bool> failed{false}, oom{false};
            std::mutex err_mu;
            std::string first_err;
            auto work = [&](Aligned& buf) {
                try {
                    for (;;) {
                        if (failed.load(std::memory_order_relaxed)) break;
                        const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= count) break;
                        PartSpec* sp = to_write[off + i];
                        std::string local_err;
                        if (!write_container(sp->tmp, sp->h, sp->srcs, &sp->hashes, buf, sp->file_bytes, local_err,
                                             /*sync=*/false, &sp->fd)) {
                            if (!failed.exchange(true)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = std::move(local_err);
                            }
                            break;
                        }
                    }
                } catch (const std::bad_alloc&) {
                    oom.store(true, std::memory_order_relaxed);
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            {
                struct Pool {
                    std::vector<std::thread> threads;
                    ~Pool() {
                        for (std::thread& t : threads)
                            if (t.joinable()) t.join();
                    }
                } pool;
                try {
                    pool.threads.reserve(active_threads - 1);
                    for (size_t t = 1; t < active_threads; ++t)
                        pool.threads.emplace_back(work, std::ref(*extra_stages[t - 1]));
                } catch (const std::system_error&) {
                } catch (const std::bad_alloc&) {
                }
                work(stage);
            }
            if (oom.load(std::memory_order_relaxed)) throw std::bad_alloc();
            if (failed.load(std::memory_order_relaxed)) {
                error = std::move(first_err);
                return false;
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                PartSpec* sp = to_write[off + i];
                if (!write_container(sp->tmp, sp->h, sp->srcs, &sp->hashes, stage, sp->file_bytes, error,
                                     /*sync=*/false, &sp->fd))
                    return false;
            }
        }
        // 2) Sync and close all part fds in this batch (in parallel when multiple parts were written).
        if (count > 1 && max_threads > 1) {
            const size_t n_threads = std::min(max_threads, count);
            std::atomic<size_t> next{0};
            std::atomic<bool> failed{false};
            std::mutex err_mu;
            std::string first_err;
            auto sync_work = [&] {
                for (;;) {
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    PartSpec* sp = to_write[off + i];
                    const int fd = sp->fd;
                    sp->fd = -1;
                    bool ok_sync = false;
                    if (fd >= 0) {
                        ok_sync = !failed.load(std::memory_order_relaxed) && basalt::platform::sync_fd(fd);
                        basalt::platform::close_fd(fd);
                    }
                    if (!ok_sync && !failed.exchange(true)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "cannot write " + sp->tmp;
                    }
                }
            };
            {
                struct Pool {
                    std::vector<std::thread> threads;
                    ~Pool() {
                        for (std::thread& t : threads)
                            if (t.joinable()) t.join();
                    }
                } pool;
                try {
                    pool.threads.reserve(n_threads - 1);
                    for (size_t t = 1; t < n_threads; ++t) pool.threads.emplace_back(sync_work);
                } catch (const std::system_error&) {
                } catch (const std::bad_alloc&) {
                }
                sync_work();
            }
            if (failed.load(std::memory_order_relaxed)) {
                error = std::move(first_err);
                return false;
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                PartSpec* sp = to_write[off + i];
                const int fd = sp->fd;
                sp->fd = -1;
                const bool ok_sync = fd >= 0 && basalt::platform::sync_fd(fd);
                if (fd >= 0) basalt::platform::close_fd(fd);
                if (!ok_sync) {
                    error = "cannot write " + sp->tmp;
                    return false;
                }
            }
        }
        // 3) Rename every durable part into place and record its final byte size.
        for (size_t i = 0; i < count; ++i) {
            PartSpec* sp = to_write[off + i];
            if (!place(sp->tmp, sp->path, error)) return false;
            sp->placed = true;
            wrote += sp->file_bytes;
            whole += sp->file_bytes;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < count; ++i) {
                PartSpec* sp = to_write[off + i];
                parts_[sp->name].bytes = sp->file_bytes;
            }
        }
    }
    if (!in_job_dups.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const std::string& dup : in_job_dups)
            if (auto it = parts_.find(dup); it != parts_.end()) whole += it->second.bytes;
    }
    // the conversation file: tokens, pictures, the live state, the checkpoints, the K/V shapes and its tail
    Srcs srcs;
    srcs.reserve(16 + img.checkpoints.size() + img.kv.size() * 7);
    add(srcs, kIds, 0, ids.size() * 4, host_bytes(ids.data(), ids.size() * 4));
    add(srcs, kImgs, 0, imgs.size() * sizeof(ConversationImageKey),
        host_bytes(imgs.data(), imgs.size() * sizeof(ConversationImageKey)));
    bool live_checked = false;   // a checkpoint at the live end: its state file holds the live state
    for (const ConversationCheckpoint* c : img.checkpoints)
        live_checked = live_checked || (int64_t) c->ids.size() == n_ids;
    if (!live_checked) add_state(srcs, img.live, kLive);
    for (size_t j = 0; j < img.checkpoints.size(); ++j) {
        Section& s = add(srcs, kCheck, (uint32_t) j, 0);
        s.meta[0] = (int64_t) img.checkpoints[j]->ids.size();
        s.meta[1] = (int64_t) img.checkpoints[j]->imgs.size();
        s.meta[2] = (int64_t) job.check_keys[j];
        s.meta[3] = (int64_t) img.checkpoints[j]->source;
    }
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        Section& s = add(srcs, kKvHead, (uint32_t) i, 0);
        const int64_t meta[8] = {kv.format, kv.cells, kv.heads, kv.head_dim, kv.page_size, kv.pooled_rows, kv.idx_dim,
                                 kv.held_from + 1};
        std::copy(meta, meta + 8, s.meta);
        Section& r = add(srcs, kKvRate, (uint32_t) i, 0);
        for (int k = 0; k < 4; ++k) r.meta[k] = (int64_t) rates[i].cell[k];
        r.meta[4] = (int64_t) rates[i].row;
        r.meta[5] = kv.cells;
        for (int k = 0; k < 5; ++k) {
            const ConversationBytes& buf = kv.parts[(size_t) k];
            // with no blocks the rates are not needed: the whole buffer is the tail
            const uint64_t base = nb == 0 ? 0 : (k < 4 ? rates[i].cell[k] * (uint64_t) tail_from
                                                       : rates[i].row * (uint64_t) (tail_from / ib));
            const uint64_t n = buf.size > base ? buf.size - base : 0;
            add(srcs, kK + k, (uint32_t) i, n, buf, base);
        }
    }
    add(srcs, kRefs, 0, job.blocks.size() * 8, host_bytes(job.blocks.data(), job.blocks.size() * 8));
    Header h;
    std::memset(&h, 0, sizeof h);
    h.file_kind = kConversationFile;
    h.identity = identity_;
    h.key = job.key;
    std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
    h.layer_lo = img.layer_lo;
    h.layer_hi = img.layer_hi;
    h.position = (int64_t) img.adapter;
    h.n_ids = n_ids;
    h.n_imgs = (int64_t) imgs.size();
    h.n_checks = (int64_t) img.checkpoints.size();
    h.n_kv = (int64_t) img.kv.size();
    h.block_cells = nb > 0 ? kBlockCells : 0;
    h.n_blocks = nb;
    uint64_t conv_bytes = 0;
    const std::string path = dir_ + "/" + job.name, tmp = temp_path(path);
    if (!write_container(tmp, h, srcs, nullptr, stage, conv_bytes, error, /*sync=*/true, nullptr, &job.head, &job.table))
        return false;
    job.file_bytes = conv_bytes;
    if (staged) {
        *staged = tmp;
    } else {   // placed under the directory's lock: another process's removal sees it or does not run meanwhile
        DirLock dl(*this);   // before mu_, and only when held
        if (!dl.held()) { error = "conversation store: cannot lock the directory"; return false; }
        std::lock_guard<std::mutex> lk(mu_);
        if (!place(tmp, path, error)) return false;
    }
    wrote += conv_bytes;
    whole += conv_bytes;
    return true;
}

}  // namespace basalt::core
