// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget (an image larger than the budget not written), an image
// larger than the writer's queue cap not written, and older turn and periodic checkpoints retained until eviction. A read that leaves
// the K/V in its files gives the same bytes through its sink as a whole read. A conversation written from its source a
// buffer at a time (as from a session's device buffers) leaves the same files as the queued write of its image, and a
// write that fails leaves the files and the index as they were; one the budget does not hold is refused or reported,
// and the budget counts what a read still holds open and what a write has queued; one that fails before its entry is
// indexed leaves the copy it would replace. A match reads the entry it matched or none, and one touched is evicted
// last. A read buffer that could not be allocated is allocated again by the next read, and the conversation stays. A
// write asked from within a write on the same thread is refused instead of waiting for itself.
#include "conversation_store_fixture.hpp"

#include <filesystem>

using namespace conversation_store_test;

namespace conversation_store_test {
void xxh64_and_parallel_hash_parity();
}  // namespace conversation_store_test


// The test's operator new: one allocation of `fail_new_of` bytes fails (0: none), or of up to kFailSlack bytes more,
// which a standard library may add to align a large block.  Its delete frees through a pointer, which the compiler
// does not pair with a new it sees.
namespace {
constexpr size_t kFailSlack = 64;
thread_local unsigned picture_allocations_until_failure = 0;
void free_new(void* p) { std::free(p); }
void (*volatile release)(void*) = free_new;
}  // namespace

void* operator new(std::size_t n) {
    if (n == sizeof(ConversationImageKey) && picture_allocations_until_failure > 0 &&
        --picture_allocations_until_failure == 0)
        throw std::bad_alloc();
    size_t want = fail_new_of.load();
    if (want != 0 && n >= want && n < want + kFailSlack && fail_new_of.compare_exchange_strong(want, 0))
        throw std::bad_alloc();
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }


#include "conversation_store_shared.inc"

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-store-test-" + std::to_string((long long) basalt::platform::process_id()));
    std::error_code scratch_error;
    // One exclusively owned root contains malformed lock paths that individual cases deliberately leave behind.
    if (!std::filesystem::create_directory(path, scratch_error)) {
        std::fprintf(stderr, "conversation_store_test: scratch directory exists or cannot be created\n");
        return 1;
    }
    const auto utf8_path = (path / "case").u8string();
    const std::string dir(utf8_path.begin(), utf8_path.end());
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation src = [&] {   // its live end far past the last checkpoint
        SavedConversation c = image(ids, {2048, 4096, 5000});
        c.checkpoints[0].source = ConversationCheckpoint::kRoot;
        c.kv.back().held_from = 1234;   // the draft layer's pages hold its own cells from there
        return c;
    }();
    const uint64_t id = 42;
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        CHECK(st.holds(src.live.ids, src.live.imgs, src.adapter));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(st.load(m, got, err));   // possibly still queued: out of RAM
        check_cut(got, src, 5000, src.checkpoints[2]);
        st.flush();
        CHECK(st.stats().written == 1);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));   // from the files: a whole block and part of the next
        check_cut(got2, src, 5000, src.checkpoints[2]);
        // a cut on the first block's edge: its cells from one block, the pooled row past them from the next
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, 0);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another adapter or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, 1).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, 0).tokens == 4096);
    }
    {
        // a fresh store on the same directory: the index comes from the file (as after a restart)
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(other.open(dir, id + 1, 1ull << 30, err));
        CHECK(other.best(p.data(), p.size(), {}, 0).tokens == 0);
    }
    {
        // the same conversation a turn on, with the bytes it had: only its new state and its tail are written; its live
        // end a reply past the turn's checkpoint, it is stored as of that checkpoint
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> ids2 = ids;
        for (int i = 0; i < 300; ++i) ids2.push_back(91 + i);
        SavedConversation next = src;
        next.checkpoints.pop_back();   // the saved 5000-token checkpoint is absent from the new image
        next.live = state(ids2, ids2.size());
        next.checkpoints.push_back(state(ids2, ids.size()));
        next.checkpoints.back().state_a = src.live.state_a;   // the turn's checkpoint: the state the conversation had
        next.checkpoints.back().state_b = src.live.state_b;
        next.checkpoints.back().state_c = src.live.state_c;
        next.checkpoints.back().state_d = src.live.state_d;
        next.checkpoints.back().state_e = src.live.state_e;
        next.live.ids = ids2;
        SavedConversation longer = image(ids2, {});
        for (size_t i = 0; i < next.kv.size(); ++i) {   // the old cells' bytes, then new ones
            ConversationKv k = longer.kv[i];
            const ConversationKv& old = src.kv[i];
            k.held_from = old.held_from;   // a turn on, its draft pages hold its own cells from the same cell
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
            for (int b = 0; b < 5; ++b) {
                std::vector<uint8_t> tmp(from[b]->size());
                from[b]->read(tmp.data(), 0, tmp.size());
                to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
            }
            next.kv[i] = std::move(k);
        }
        const uint64_t before = dir_bytes(dir);
        const SavedConversation keep = next;
        CHECK(st.put(std::move(next), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 2 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        CHECK(dir_bytes(dir) == before + s.written_bytes);
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        p.assign(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 5000);
        SavedConversation older;
        CHECK(st.load(m, older, err));
        check_cut(older, src, 5000, src.checkpoints[2]);
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, 0);
        CHECK(m2.tokens == 5000);
        SavedConversation got2;
        CHECK(st.load(m2, got2, err));
        check_cut(got2, src, 5000, src.checkpoints[2]);
    }
    {
        // a fresh store again: the conversation stored as of its checkpoint reads back from the checkpoint's state file
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
    }
    {
        // one changed payload byte of a shared block: the read fails, the conversation and the block go
        std::vector<basalt::platform::DirFile> files;
        CHECK(basalt::platform::list_files(dir, files));
        std::string block;
        uint64_t block_bytes = 0;
        for (const auto& f : files)
            if (f.name.size() > 18 && f.name[17] == 'b') { block = f.name; block_bytes = f.bytes; }
        CHECK(!block.empty());
        const std::string path = dir + "/" + block;
        std::FILE* f = block.empty() ? nullptr : basalt::platform::open_file_utf8(path, "r+b");
        CHECK(f != nullptr);
        if (f) {
            basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            const int c = std::fgetc(f);
            basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            std::fputc(c ^ 0x5a, f);
            std::fclose(f);
        }
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 2);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens > 0);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        uint64_t sz = 0;
        CHECK(!basalt::platform::file_size(path, sz));
    }
    {
        // the budget: a second conversation pushes the least recently used one out
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        SavedConversation a = src;
        const uint64_t one = a.bytes();
        CHECK(st.open(dir, id, one + one / 2, err));
        CHECK(st.put(std::move(a), 1ull << 30));
        st.flush();
        std::vector<int32_t> ids2(ids.size());
        for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 5 + 1);
        SavedConversation b = image(ids2, {4096});
        CHECK(st.put(std::move(b), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);
        std::vector<int32_t> p = ids2;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 10000);
        // the next image exceeds the budget, so the previous one is evicted
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 2);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 10000);   // as of its checkpoint, 300 tokens back
    }
    {
        // the root, older turns and periodic checkpoints all reach disk
        const std::string d2 = dir + "-keep";
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(d2, id, 1ull << 30, err));
            const SavedConversation sparse = chat(a, {{1000, R}, {9500, P}});
            CHECK(st.write(source(sparse), err));
            CHECK(st.holds_checkpoints(sparse.checkpoints, sparse.adapter));
            CHECK(!st.holds_checkpoints(sa.checkpoints, sa.adapter));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            CHECK(st.holds_checkpoints(sa.checkpoints, sa.adapter));
            st.flush();
            CHECK(st.stats().written == 2 && st.stats().files == 2);
            CHECK(state_files(d2) == sa.checkpoints.size() + sparse.checkpoints.size());
            CHECK(st.holds_checkpoints(sa.checkpoints, sa.adapter));
            CHECK(!st.holds_checkpoints(sa.checkpoints, sa.adapter + 1));
            // A cut at an older turn uses that exact checkpoint.
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, 0);
            CHECK(m.tokens == 6000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 6000 && same_state(got.live, sa.checkpoints[4]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the periodic checkpoint, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, 0);
            CHECK(m.tokens == 9500);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[8]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == P);
            // the live end is a reply past the last checkpoint: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 9500);
            // A streamed save can have the same end with fewer checkpoints than the queued save.
            CHECK(st.write(source(sparse), err));
            CHECK(st.stats().files == 2);
            std::vector<int32_t> later = a;
            later.push_back(77);
            CHECK(st.put(chat(later, {{1000, R}, {9500, P}, {12000, T}}), 1ull << 30));
            st.flush();
            CHECK(st.stats().files == 3 && st.stats().evicted == 0);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file
            CHECK(st.open(d2, id, 1ull << 30, err));
            CHECK(st.stats().files == 3 && st.holds_checkpoints(sa.checkpoints, sa.adapter));
            std::vector<int32_t> p(a.begin(), a.begin() + 5200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, 0);
            CHECK(m.tokens == 5000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[3]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == P);
        }
        remove_dir(d2);
        // two chats that share a root: its state file is shared, and stays while either chat is stored
        const std::string d3 = dir + "-share";
        std::vector<int32_t> b = a;
        for (size_t i = 1500; i < b.size(); ++i) b[i] = (int32_t) (i * 13 + 2);
        SavedConversation sb = chat(b, {{1000, R}, {7000, T}, {8000, T}, {9000, T}});
        copy_state_bytes(sb.checkpoints[0], sa.checkpoints[0]);
        {
            SavedConversation first = sa;
            ConversationStore probe;
            CHECK(probe.open(d3, id, 1ull << 30, err));
            CHECK(probe.put(std::move(first), 1ull << 30));
            probe.flush();
        }
        const uint64_t one = dir_bytes(d3);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(d3, id, one + one / 4, err));
        CHECK(st.stats().files == 1 && state_files(d3) == 9);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK(state_files(d3) == 4);   // the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    kv_left_in_files(dir + "-kv", id);
    written_from_source(dir + "-source", id);
    the_writers_are_told_apart(dir + "-tellers", id);
    cleared_store(dir + "-cleared", id);
    failed_write_keeps_stored(dir + "-failed", id);
    put_failure_keeps_stored(dir + "-put-failure", id);
    dir_lock_fail_closed(dir + "-dirlock", id);
    permanent_blockers_after_open(dir + "-blockers", id);
    index_leaves_the_loads_buffers(dir + "-index-buffers", id);
    index_before_name(dir + "-index", id);
    retry_after_picture_trim_failure(dir + "-picture-trim", id);
    failed_allocation_in_load(dir + "-allocload", id);
    failed_allocation_in_writer(dir + "-allocwrite", id);
    stale_match(dir + "-stale", id);
    touched_evicted_last(dir + "-touched", id);
    written_within_budget(dir + "-budget", id);
    queued_writes_count_against_budget(dir + "-queued-budget", id);
    read_held_files_count_against_budget(dir + "-readheld-budget", id);
    refusal_releases_after_lru_trim(dir + "-lru-trim", id);
    same_name_again(dir + "-again", id);
    interrupted_write(dir + "-interrupted", id);
    xxh64_and_parallel_hash_parity();
    write_within_a_write(dir + "-within", id);
    ram_tier_to_store(dir + "-tiers", id);
    put_room_names_the_check(dir + "-room", id);
    read_without_buffers(dir + "-buffers", id);
    bad_block_after_its_reader_left(dir + "-reader-left", id);
    shared_by_stores(dir + "-shared", id);
    kept_apart_by_adapter(dir + "-shared", id);
    value_eviction_keeps_reused_conversation(dir + "-valevict", id);
    continued_by_another_store(dir + "-continued", id);
    full_of_another_stores(dir + "-full", id);
    full_while_another_writes(dir + "-writing", id);
    {
        const std::string dir2 = dir + "-rows";
        compressed_rows(dir2);
        std::vector<basalt::platform::DirFile> rows_left;
        if (basalt::platform::list_files(dir2, rows_left))
            for (const auto& f : rows_left) basalt::platform::remove_file(dir2 + "/" + f.name);
        basalt::platform::remove_file(dir2);
    }
    {
        const std::string dir3 = dir + "-fp16pool";
        fp16_pooled_rows(dir3);
        std::vector<basalt::platform::DirFile> pool_left;
        if (basalt::platform::list_files(dir3, pool_left))
            for (const auto& f : pool_left) basalt::platform::remove_file(dir3 + "/" + f.name);
        basalt::platform::remove_file(dir3);
    }
    {
        // Stale Match::index TOCTOU: erasing an earlier entry shifts indices in entries_.
        // 1) A match on a surviving entry must still resolve to that entry (not its shifted neighbor).
        // 2) A match on a dropped/superseded entry must miss cleanly without loading or deleting its shifted neighbor.
        const std::string dir4 = dir + "-toctou";
        std::string err;
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(dir4, id, 1ull << 30, err));
        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(10000, 500), b = seq(20000, 500), c = seq(30000, 500);
        const SavedConversation sa = chat(a, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sb = chat(b, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sc = chat(c, {{200, Src::kRoot}, {500, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        CHECK(st.put(SavedConversation(sc), 1ull << 30));
        st.flush();

        std::vector<int32_t> pa = a, pb = b;
        pa.push_back(-1);
        pb.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, 0);
        const auto mb = st.best(pb.data(), pb.size(), {}, 0);
        CHECK(ma.tokens == 500 && mb.tokens == 500);

        // Rewrite A (drops entry 0, shifting B and C down by 1).
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
        st.flush();

        // Surviving match B must load B (not C, which now sits at B's old index).
        SavedConversation got_b;
        CHECK(st.load_bytes(mb) > 0);
        CHECK(st.load(mb, got_b, err));
        CHECK(got_b.live.ids == b && same_state(got_b.live, sb.checkpoints[1]));

        // Stale match A (superseded) must return false without loading B or deleting B from disk.
        const size_t dropped_before = st.stats().dropped;
        SavedConversation got_a;
        CHECK(st.load_bytes(ma) == 0);
        CHECK(!st.load(ma, got_a, err));
        CHECK(st.stats().dropped == dropped_before);

        // Also test mismatched-length neighbor: load() must not hit "no state at the match" and delete the neighbor.
        const std::vector<int32_t> d = seq(40000, 520), e = seq(50000, 700);
        const SavedConversation sd = chat(d, {{200, Src::kRoot}, {520, Src::kTurnEnd}}),
                                se = chat(e, {{300, Src::kRoot}, {700, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sd), 1ull << 30));
        CHECK(st.put(SavedConversation(se), 1ull << 30));
        st.flush();
        std::vector<int32_t> pd = d, pe = e;
        pd.push_back(-1);
        pe.push_back(-1);
        const auto md = st.best(pd.data(), pd.size(), {}, 0);
        CHECK(md.tokens == 520);
        CHECK(st.put(SavedConversation(sd), 1ull << 30));
        st.flush();
        const size_t dropped_before2 = st.stats().dropped;
        SavedConversation got_d;
        CHECK(!st.load(md, got_d, err));
        CHECK(st.stats().dropped == dropped_before2);
        const auto me = st.best(pe.data(), pe.size(), {}, 0);
        SavedConversation got_e;
        CHECK(me.tokens == 700 && st.load(me, got_e, err) && got_e.live.ids == e);
        remove_dir(dir4);
    }
    {
        // Hybrid pooled-only (ratio=128) + per-position (k/v, no pooled rows) layout:
        // verifies multi-block writes, cuts on exact 4096-cell block boundaries, queued & reopened loads.
        const std::string dir5 = dir + "-hybrid";
        remove_dir(dir5);
        constexpr int64_t kRatio = 128, kHcaRow = 528, kDsaRow = 592, kIdxRow = 72;
        std::vector<int32_t> hids(13000);   // > 8192 + kLiveSlack (4096) so the live tail is stored too
        for (size_t i = 0; i < hids.size(); ++i) hids[i] = (int32_t) (i * 31 + 7);
        SavedConversation hsrc;
        hsrc.live = state(hids, hids.size());
        for (size_t ck : {size_t(2048), size_t(4096), size_t(5000), size_t(8192)})
            hsrc.checkpoints.push_back(state(hids, ck));
        hsrc.checkpoints[0].source = ConversationCheckpoint::kRoot;
        // Layer 0: HCA compressed cache (pooled-only, k/v empty)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 512;
            k.idx_dim = 512;
            k.pooled_rows = k.cells / kRatio + 1;
            fill(k.pooled, (size_t) (k.pooled_rows * kHcaRow));
            hsrc.kv.push_back(std::move(k));
        }
        // Layer 1: DSA latent + indexer cache (k/v per position, pooled_rows = 0)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 576;
            k.idx_dim = 128;
            k.pooled_rows = 0;
            fill(k.k, (size_t) (k.cells * kDsaRow));
            fill(k.v, (size_t) (k.cells * kIdxRow));
            hsrc.kv.push_back(std::move(k));
        }
        auto check_hybrid = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& want) {
            CHECK((int64_t) got.live.ids.size() == at && same_state(got.live, want));
            CHECK(got.kv.size() == 2);
            if (got.kv.size() != 2) return;
            const ConversationKv& hca = got.kv[0];
            const int64_t rows = at / kRatio + 1;
            CHECK(hca.format == 1 && hca.page_size == 1 && hca.cells == at && hca.pooled_rows == rows);
            CHECK(hca.k.size() == 0 && hca.v.size() == 0 && hca.pooled.size() == (size_t) (rows * kHcaRow));
            CHECK(prefix_of(hca.pooled, hsrc.kv[0].pooled));
            const ConversationKv& dsa = got.kv[1];
            CHECK(dsa.format == 1 && dsa.page_size == 1 && dsa.cells == at && dsa.pooled_rows == 0);
            CHECK(dsa.k.size() == (size_t) (at * kDsaRow) && dsa.v.size() == (size_t) (at * kIdxRow) && dsa.pooled.size() == 0);
            CHECK(prefix_of(dsa.k, hsrc.kv[1].k) && prefix_of(dsa.v, hsrc.kv[1].v));
        };
        {
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(st.open(dir5, 99, 1ull << 30, err));
            CHECK(st.put(SavedConversation(hsrc), 1ull << 30));
            // Queued RAM cut at 5000
            std::vector<int32_t> p5(hids.begin(), hids.begin() + 6000);
            p5.push_back(-9);
            auto m5 = st.best(p5.data(), p5.size(), {}, 0);
            CHECK(m5.tokens == 5000);
            SavedConversation got;
            CHECK(st.load(m5, got, err));
            check_hybrid(got, 5000, hsrc.checkpoints[2]);
            st.flush();
            CHECK(st.stats().written == 1);
            // Disk cuts at 4096 (block edge), 5000 (mid-block), 8192 (second block edge)
            for (const auto& [cut_at, ck_idx] : std::vector<std::pair<int64_t, size_t>>{{4096, 1}, {5000, 2}, {8192, 3}}) {
                std::vector<int32_t> pc(hids.begin(), hids.begin() + (size_t) cut_at + 100);
                pc.push_back(-9);
                auto mc = st.best(pc.data(), pc.size(), {}, 0);
                CHECK(mc.tokens == cut_at);
                SavedConversation gc;
                CHECK(st.load(mc, gc, err));
                check_hybrid(gc, cut_at, hsrc.checkpoints[ck_idx]);
            }
        }
        {
            // Reopen store and load full 13000-token live conversation (3 blocks + tail) from disk
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(st.open(dir5, 99, 1ull << 30, err));
            std::vector<int32_t> pf = hids;
            pf.push_back(-9);
            auto mf = st.best(pf.data(), pf.size(), {}, 0);
            CHECK(mf.tokens == 13000);
            SavedConversation gf;
            CHECK(st.load(mf, gf, err));
            check_hybrid(gf, 13000, hsrc.live);
        }
        remove_dir(dir5);
    }
    {
        // Queue cap & disk fits overflow guards, row_cells == 0 guard, and corrupt shared part cascading drop.
        const std::string dir6 = dir + "-hardening";
        std::string err;
        ConversationStore st;
        st.set_row_cells(0);   // must clamp to >= 1 instead of dividing by zero
        CHECK(st.open(dir6, id, 1ull << 30, err));
        CHECK(!st.fits(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max()));

        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(60000, 600);
        SavedConversation sa = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        // Keep only non-pooled K/V so row_cells == 0 (clamped to 1) round-trips cleanly without divide-by-zero.
        sa.kv = {kv_layer((int64_t) a.size(), false)};

        // The queue's cap bounds the images on their way to the disk together, so also each alone (no uint64 wrap at
        // either end).
        CHECK(conversation_queue_takes(0, 4ull << 30, 4ull << 30));
        CHECK(!conversation_queue_takes(0, (4ull << 30) + 1, 4ull << 30));
        CHECK(conversation_queue_takes(1ull << 30, 3ull << 30, 4ull << 30));
        CHECK(!conversation_queue_takes(1ull << 30, (3ull << 30) + 1, 4ull << 30));
        CHECK(!conversation_queue_takes(0, 1, 0));
        CHECK(!conversation_queue_takes(0, std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max() - 1));
        CHECK(!conversation_queue_takes(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(),
                                        std::numeric_limits<uint64_t>::max()));

        // An image larger than the cap is not written, whatever the budget and the volume hold.
        CHECK(!st.fits(sa.bytes(), 16));
        CHECK(!st.takes(sa.bytes(), 16));
        CHECK(!st.put(SavedConversation(sa), 16));
        CHECK(st.queued_bytes() == 0);
        st.flush();
        CHECK(st.stats().files == 0 && st.stats().written == 0);

        // One the cap holds exactly is.
        CHECK(st.takes(sa.bytes(), sa.bytes()));
        CHECK(st.put(SavedConversation(sa), sa.bytes()));
        st.flush();
        CHECK(st.queued_bytes() == 0);
        CHECK(st.stats().files == 1 && st.stats().written == 1);

        // Load with row_cells == 0 works cleanly without divide-by-zero.
        std::vector<int32_t> pa = a;
        pa.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, 0);
        CHECK(ma.tokens == 600 && st.load_bytes(ma) > 0);
        SavedConversation got_ok;
        CHECK(st.load(ma, got_ok, err) && got_ok.live.ids == a);
        remove_dir(dir6);

        // An image larger than the whole budget is not written: it would push every other conversation out, then
        // itself. The conversation the store holds stays.
        const std::string dir8 = dir + "-over-budget";
        const std::vector<int32_t> big_ids = seq(90000, 20000);
        const SavedConversation big = chat(big_ids, {{200, Src::kRoot}, {20000, Src::kTurnEnd}});
        const uint64_t budget8 = sa.bytes() * 2;
        CHECK(big.bytes() > budget8);
        ConversationStore st8;
        st8.set_row_cells(4);
        CHECK(st8.open(dir8, id, budget8, err));
        CHECK(st8.put(SavedConversation(sa), 1ull << 30));
        st8.flush();
        CHECK(!st8.fits(big.bytes(), 1ull << 30));
        CHECK(!st8.put(SavedConversation(big), 1ull << 30));
        CHECK(st8.queued_bytes() == 0);
        st8.flush();
        CHECK(st8.stats().files == 1 && st8.stats().written == 1 && st8.stats().evicted == 0);
        std::vector<int32_t> pbig = big_ids;
        pbig.push_back(-1);
        CHECK(st8.best(pbig.data(), pbig.size(), {}, 0).tokens == 0);
        CHECK(st8.best(pa.data(), pa.size(), {}, 0).tokens == 600);
        remove_dir(dir8);

        // Corrupt a shared root state file referenced by two chats: loading the first must fail,
        // delete the corrupt state file, drop BOTH on-disk entries referencing it, and GC their orphaned parts.
        const std::string dir7 = dir + "-corrupt-shared";
        ConversationStore st2;
        st2.set_row_cells(4);
        CHECK(st2.open(dir7, id, 1ull << 30, err));
        std::vector<int32_t> lb = a;
        for (size_t i = 300; i < lb.size(); ++i) lb[i] = 70000 + (int32_t) i;
        SavedConversation ra = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        SavedConversation rb = chat(lb, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        ra.checkpoints[0].state_a.assign(65536, 0x33);   // distinct small size so the shared root file is uniquely identifiable
        copy_state_bytes(rb.checkpoints[0], ra.checkpoints[0]);
        CHECK(st2.put(SavedConversation(ra), 1ull << 30));
        CHECK(st2.put(SavedConversation(rb), 1ull << 30));
        st2.flush();
        CHECK(st2.stats().files == 2 && state_files(dir7) == 3);

        std::vector<basalt::platform::DirFile> files7;
        CHECK(basalt::platform::list_files(dir7, files7));
        std::string root_file;
        uint64_t root_bytes = std::numeric_limits<uint64_t>::max();
        for (const auto& f : files7) {
            if (f.name.size() > 18 && f.name[17] == 's' && f.bytes < root_bytes) {
                root_file = dir7 + "/" + f.name;
                root_bytes = f.bytes;
            }
        }
        CHECK(!root_file.empty() && root_bytes > 8192 && root_bytes < (1u << 20));
        {
            std::FILE* fp = basalt::platform::open_file_utf8(root_file, "r+b");
            CHECK(fp != nullptr);
            if (fp) {
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                const int c = std::fgetc(fp);
                CHECK(c != EOF);
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                CHECK(std::fputc(c ^ 0x5a, fp) != EOF);
                std::fclose(fp);
            }
        }
        std::vector<int32_t> qa(a.begin(), a.begin() + 250);
        qa.push_back(-9);
        const auto mra = st2.best(qa.data(), qa.size(), {}, 0);
        CHECK(mra.tokens == 200);
        SavedConversation dummy;
        CHECK(!st2.load(mra, dummy, err));
        CHECK(st2.stats().files == 0 && state_files(dir7) == 0);
        std::vector<int32_t> qb(lb.begin(), lb.begin() + 250);
        qb.push_back(-9);
        CHECK(st2.best(qb.data(), qb.size(), {}, 0).tokens == 0);
        remove_dir(dir7);
    }
    {
        // Multi-block cold disk restore with non-zero adapter, images spanning block boundaries, and both root
        // and live checkpoints: verifies incremental Xxh64Stream prefix hashing in load() matches write() bit-for-bit.
        const std::string dir8 = dir + "-multiblock-stream";
        const uint64_t adapter = 0xfeedfacecafe1234ull;
        constexpr int64_t kTotal = 21000;   // 5 full 4096-cell blocks + 520-cell tail
        std::vector<int32_t> ids(kTotal);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = 50000 + (int32_t) ((i * 37) % 90000);
        const std::vector<ConversationImageKey> imgs = {
            {120, 0x1111ull}, {4096, 0x2222ull}, {10000, 0x3333ull}, {16384, 0x4444ull}, {20500, 0x5555ull},
        };
        SavedConversation src = chat(ids, {{1024, Src::kRoot}, {9000, Src::kTurnEnd}, {16500, Src::kTurnEnd}});
        src.live.imgs = imgs;
        for (auto& ck : src.checkpoints)
            for (const auto& im : imgs)
                if (im.start < (int64_t) ck.ids.size()) ck.imgs.push_back(im);
        src.adapter = adapter;
        {
            ConversationStore st;
            st.set_row_cells(basalt::kernels::qsa_real_shapes().idx_block);
            std::string err;
            CHECK(st.open(dir8, id, 1ull << 30, err));
            CHECK(st.put(SavedConversation(src), 1ull << 30));
            st.flush();
            CHECK(st.stats().written == 1);
        }
        {
            // Cold reopen from disk: test checkpoint cuts (root + live state files + blocks) and full live restore.
            ConversationStore st;
            st.set_row_cells(basalt::kernels::qsa_real_shapes().idx_block);
            std::string err;
            CHECK(st.open(dir8, id, 1ull << 30, err));
            for (const int64_t cut_at : {int64_t{9000}, int64_t{16500}, kTotal}) {
                std::vector<int32_t> q(ids.begin(), ids.begin() + (size_t) cut_at);
                q.push_back(-9);
                std::vector<ConversationImageKey> qimgs;
                for (const auto& im : imgs)
                    if (im.start < cut_at) qimgs.push_back(im);
                const auto m = st.best(q.data(), q.size(), qimgs, adapter);
                CHECK(m.tokens == cut_at);
                SavedConversation got;
                CHECK(st.load(m, got, err));
                CHECK(got.adapter == adapter && (int64_t) got.live.ids.size() == cut_at);
                CHECK(got.live.imgs == qimgs);
                CHECK(got.kv.size() == src.kv.size());
                for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
                    CHECK(prefix_of(got.kv[i].k, src.kv[i].k) && prefix_of(got.kv[i].v, src.kv[i].v));
                }
            }
        }
        remove_dir(dir8);
    }
    {
        // Pre-thinking turn anchor round-trip across queued RAM cuts, .bcs disk cuts, streamed source writes,
        // store restarts, and backward compatibility with legacy v0 kCheck flags (Section::meta[4] == 0).
        const std::string dir9 = dir + "-anchor";
        remove_dir(dir9);
        std::vector<int32_t> aids(13500);
        for (size_t i = 0; i < aids.size(); ++i) aids[i] = (int32_t) (i * 17 + 9);
        const Src T = ConversationCheckpoint::kTurnEnd, R = ConversationCheckpoint::kRoot;
        SavedConversation anchored = chat(aids, {{1000, R}, {3000, T}, {5000, T}, {7000, T}, {9000, T}});
        anchored.checkpoints[1].anchor = true;   // pre-tool-loop turn anchor at 3000
        SavedConversation unanchored = anchored;
        unanchored.checkpoints[1].anchor = false;
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(dir9, id, 1ull << 30, err));
            // Unanchored snapshot does not satisfy holds_checkpoints for an anchored chain.
            CHECK(st.write(source(unanchored), err));
            CHECK(st.holds_checkpoints(unanchored.checkpoints, 0));
            CHECK(!st.holds_checkpoints(anchored.checkpoints, 0));
            st.clear();

            // Queued put(): verify queued RAM cuts before flush() preserve anchor across live, deeper, and exact-anchor cuts.
            auto hold = ConversationStoreFixture::hold_writer(st);
            CHECK(st.put(SavedConversation(anchored), 1ull << 30));
            CHECK(st.holds_checkpoints(anchored.checkpoints, 0));
            {
                const auto p_deep = prompt_at(aids, 9200);
                const auto m_deep = st.best(p_deep.data(), p_deep.size(), {}, 0);
                CHECK(m_deep.tokens == 9000 && !m_deep.live);
                SavedConversation got;
                CHECK(st.load(m_deep, got, err));
                CHECK(got.checkpoints.size() == 3 &&
                      got.checkpoints[0].ids.size() == 1000 && !got.checkpoints[0].anchor &&
                      got.checkpoints[1].ids.size() == 3000 && got.checkpoints[1].anchor &&
                      same_state(got.checkpoints[1], anchored.checkpoints[1]) &&
                      got.checkpoints[2].ids.size() == 9000 && !got.checkpoints[2].anchor &&
                      same_state(got.checkpoints[2], anchored.checkpoints[4]));

                const auto p_anc = prompt_at(aids, 3200);
                const auto m_anc = st.best(p_anc.data(), p_anc.size(), {}, 0);
                CHECK(m_anc.tokens == 3000 && !m_anc.live);
                SavedConversation got_anc;
                CHECK(st.load(m_anc, got_anc, err));
                CHECK(got_anc.checkpoints.size() == 2 &&
                      got_anc.checkpoints[0].ids.size() == 1000 && !got_anc.checkpoints[0].anchor &&
                      got_anc.checkpoints[1].ids.size() == 3000 && got_anc.checkpoints[1].anchor &&
                      same_state(got_anc.checkpoints[1], anchored.checkpoints[1]));
            }
            hold.unlock();
            st.flush();
            CHECK(st.stats().written == 2 && st.stats().files == 1);
        }
        for (int pass = 0; pass < 2; ++pass) {
            // pass 0: reopen .bcs written by put(); pass 1: rewrite via streamed write() and reopen.
            if (pass == 1) {
                ConversationStore writer_st;
                writer_st.set_row_cells(4);
                CHECK(writer_st.open(dir9, id, 1ull << 30, err));
                writer_st.clear();
                CHECK(writer_st.write(source(anchored), err));
            }
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(dir9, id, 1ull << 30, err));
            CHECK(st.stats().files == 1 && st.holds_checkpoints(anchored.checkpoints, 0));

            // 1) Full live cut (13500): retains root (1000) and anchor (3000) in out.checkpoints.
            const auto p_live = prompt_at(aids, 13500);
            const auto m_live = st.best(p_live.data(), p_live.size(), {}, 0);
            CHECK(m_live.tokens == 13500 && m_live.live);
            SavedConversation got_live;
            CHECK(st.load(m_live, got_live, err));
            CHECK(got_live.checkpoints.size() == 2 &&
                  got_live.checkpoints[0].ids.size() == 1000 && got_live.checkpoints[0].source == R &&
                  !got_live.checkpoints[0].anchor && same_state(got_live.checkpoints[0], anchored.checkpoints[0]) &&
                  got_live.checkpoints[1].ids.size() == 3000 && got_live.checkpoints[1].source == T &&
                  got_live.checkpoints[1].anchor && same_state(got_live.checkpoints[1], anchored.checkpoints[1]));

            // 2) Deeper tool-call checkpoint cut (9000): retains root (1000), anchor (3000), and cut checkpoint (9000).
            const auto p_deep = prompt_at(aids, 9200);
            const auto m_deep = st.best(p_deep.data(), p_deep.size(), {}, 0);
            CHECK(m_deep.tokens == 9000 && !m_deep.live);
            check_kv_read(st, m_deep);
            SavedConversation got_deep;
            CHECK(st.load(m_deep, got_deep, err));
            CHECK(got_deep.checkpoints.size() == 3 &&
                  got_deep.checkpoints[0].ids.size() == 1000 && !got_deep.checkpoints[0].anchor &&
                  got_deep.checkpoints[1].ids.size() == 3000 && got_deep.checkpoints[1].anchor &&
                  same_state(got_deep.checkpoints[1], anchored.checkpoints[1]) &&
                  got_deep.checkpoints[2].ids.size() == 9000 && !got_deep.checkpoints[2].anchor &&
                  same_state(got_deep.checkpoints[2], anchored.checkpoints[4]));

            // 3) Cut directly at the anchor (3000, stripped reasoning): no duplicate entry, anchor=true preserved.
            const auto p_anc = prompt_at(aids, 3200);
            const auto m_anc = st.best(p_anc.data(), p_anc.size(), {}, 0);
            CHECK(m_anc.tokens == 3000 && !m_anc.live);
            SavedConversation got_anc;
            CHECK(st.load(m_anc, got_anc, err));
            CHECK(got_anc.checkpoints.size() == 2 &&
                  got_anc.checkpoints[0].ids.size() == 1000 && !got_anc.checkpoints[0].anchor &&
                  got_anc.checkpoints[1].ids.size() == 3000 && got_anc.checkpoints[1].anchor &&
                  same_state(got_anc.checkpoints[1], anchored.checkpoints[1]));
        }
        {
            // Backward compatibility: rewrite the on-disk .bcs conversation file with legacy v0 kCheck flags
            // (Section::meta[4] == 0) and valid header/table hashes, then reopen in a fresh ConversationStore.
            const auto conv_files = files_of(dir9, 0);
            CHECK(conv_files.size() == 1);
            if (conv_files.size() == 1) {
                struct RawHeader {
                    char magic[8];
                    uint32_t version, header_bytes;
                    uint32_t file_kind, one;
                    uint64_t identity, key, prefix_key, file_bytes;
                    int64_t geometry[18];
                    int64_t layer_lo, layer_hi;
                    int64_t n_ids, n_imgs, n_checks, n_kv;
                    int64_t block_cells, n_blocks, position;
                    uint32_t n_sections, pad;
                    uint64_t table_offset, table_bytes, hash_offset, hash_count;
                    uint64_t table_hash, hashes_hash, header_hash;
                };
                struct RawSection {
                    uint32_t kind, index;
                    uint64_t offset, bytes, first_hash;
                    int64_t meta[8];
                };
                static_assert(sizeof(RawSection) == 96);
                constexpr uint32_t kRawCheckKind = 3;
                const std::string cpath = dir9 + "/" + conv_files[0];
                uint64_t fbytes = 0;
                CHECK(basalt::platform::file_size(cpath, fbytes) && fbytes >= 8192);
                std::vector<uint8_t> raw((size_t) fbytes);
                {
                    std::FILE* fp = basalt::platform::open_file_utf8(cpath, "rb");
                    CHECK(fp != nullptr && std::fread(raw.data(), 1, raw.size(), fp) == raw.size());
                    if (fp) std::fclose(fp);
                }
                RawHeader hdr{};
                std::memcpy(&hdr, raw.data(), sizeof hdr);
                std::vector<RawSection> tab(hdr.n_sections);
                std::memcpy(tab.data(), raw.data() + hdr.table_offset, hdr.table_bytes);
                bool cleared_flag = false;
                for (auto& sec : tab) {
                    if (sec.kind == kRawCheckKind && sec.meta[4] != 0) {
                        sec.meta[4] = 0;
                        cleared_flag = true;
                    }
                }
                CHECK(cleared_flag);
                std::memcpy(raw.data() + hdr.table_offset, tab.data(), hdr.table_bytes);
                hdr.table_hash = conversation_store_hash(tab.data(), hdr.table_bytes, 11);
                hdr.header_hash = 0;
                hdr.header_hash = conversation_store_hash(&hdr, sizeof hdr, 7);
                std::memcpy(raw.data(), &hdr, sizeof hdr);
                {
                    std::FILE* fp = basalt::platform::open_file_utf8(cpath, "wb");
                    CHECK(fp != nullptr && std::fwrite(raw.data(), 1, raw.size(), fp) == raw.size());
                    if (fp) std::fclose(fp);
                }
                ConversationStore legacy;
                legacy.set_row_cells(4);
                CHECK(legacy.open(dir9, id, 1ull << 30, err));
                CHECK(legacy.stats().dropped == 0 && legacy.stats().files == 1);
                CHECK(!legacy.holds_checkpoints(anchored.checkpoints, 0));
                CHECK(legacy.holds_checkpoints(unanchored.checkpoints, 0));
                const auto p_deep = prompt_at(aids, 9200);
                const auto m_deep = legacy.best(p_deep.data(), p_deep.size(), {}, 0);
                SavedConversation got_legacy;
                CHECK(m_deep.tokens == 9000 && legacy.load(m_deep, got_legacy, err));
                CHECK(got_legacy.checkpoints.size() == 2 &&
                      got_legacy.checkpoints[0].ids.size() == 1000 && !got_legacy.checkpoints[0].anchor &&
                      got_legacy.checkpoints[1].ids.size() == 9000 && !got_legacy.checkpoints[1].anchor);
            }
        }
        remove_dir(dir9);
    }
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
    std::filesystem::remove_all(path, scratch_error);
    CHECK(!scratch_error);
    CHECK(!std::filesystem::exists(path, scratch_error) && !scratch_error);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
