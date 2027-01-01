// src/program/grammar/grammar_cache.cpp - see grammar_cache.hpp.
#include "grammar_cache.hpp"

#include "grammar_pattern_set.hpp"

#include <algorithm>
#include <cstring>
#include <list>
#include <stdexcept>
#include <unordered_map>

namespace basalt::program::grammar {

namespace {

constexpr size_t kMaxCacheEntries = 64;
constexpr size_t kMaxKeyBytes = 2u * 1024u * 1024u;
constexpr size_t kMaxGrammarCacheBytes = 64u * 1024u * 1024u;
constexpr size_t kMaxRequestCacheBytes = 32u * 1024u * 1024u;
constexpr size_t kMaxSeedCacheBytes = 64u * 1024u * 1024u;

uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    v *= 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h;
}

uint64_t hash_bytes(std::string_view s) noexcept {
    uint64_t h = 0x517CC1B727220A95ull ^ (uint64_t) s.size();
    const char* p = s.data();
    size_t rem = s.size();
    while (rem >= 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        h = hash_mix(h, w);
        p += 8;
        rem -= 8;
    }
    if (rem > 0) {
        uint64_t w = 0;
        for (size_t i = 0; i < rem; ++i) w |= (uint64_t) (unsigned char) p[i] << (i * 8);
        h = hash_mix(h, w);
    }
    return h;
}

template <typename Key, typename Value, typename Hash>
class BoundedLruCache {
public:
    BoundedLruCache(size_t max_entries, size_t max_bytes = 0)
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    bool get(const Key& key, Value& out) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = map_.find(key);
        if (it == map_.end()) return false;
        order_.splice(order_.begin(), order_, it->second);
        out = it->second->value;
        return true;
    }

    template <typename MakeFn>
    Value get_or_insert(const Key& key, size_t approx_bytes, MakeFn&& make_empty) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = map_.find(key);
        if (it != map_.end()) {
            order_.splice(order_.begin(), order_, it->second);
            return it->second->value;
        }
        Value val = make_empty();
        evict_for(approx_bytes);
        order_.push_front({key, val, approx_bytes});
        map_.emplace(order_.front().key, order_.begin());
        total_bytes_ += approx_bytes;
        return val;
    }

    void put(Key key, Value val, size_t approx_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = map_.find(key);
        if (it != map_.end()) {
            total_bytes_ -= it->second->bytes;
            it->second->value = std::move(val);
            it->second->bytes = approx_bytes;
            total_bytes_ += approx_bytes;
            order_.splice(order_.begin(), order_, it->second);
            evict_for(0);
            return;
        }
        evict_for(approx_bytes);
        order_.push_front({std::move(key), std::move(val), approx_bytes});
        map_.emplace(order_.front().key, order_.begin());
        total_bytes_ += approx_bytes;
    }

private:
    struct Entry {
        Key key;
        Value value;
        size_t bytes = 0;
    };
    using List = std::list<Entry>;

    void evict_for(size_t add_bytes) {
        while (!order_.empty() &&
               (order_.size() >= max_entries_ ||
                (max_bytes_ > 0 && order_.size() > 1 && total_bytes_ + add_bytes > max_bytes_))) {
            const Entry& back = order_.back();
            total_bytes_ -= back.bytes;
            map_.erase(back.key);
            order_.pop_back();
        }
    }

    size_t max_entries_;
    size_t max_bytes_;
    size_t total_bytes_ = 0;
    std::mutex mu_;
    List order_;
    std::unordered_map<Key, typename List::iterator, Hash> map_;
};

struct GrammarCacheKey {
    std::string root;
    std::string gbnf;
    bool operator==(const GrammarCacheKey& o) const noexcept { return root == o.root && gbnf == o.gbnf; }
};
struct GrammarCacheHash {
    size_t operator()(const GrammarCacheKey& k) const noexcept {
        return (size_t) hash_mix(hash_bytes(k.root), hash_bytes(k.gbnf));
    }
};

struct PatternCacheKey {
    std::vector<std::string> patterns;
    bool operator==(const PatternCacheKey& o) const noexcept { return patterns == o.patterns; }
};
struct PatternCacheHash {
    size_t operator()(const PatternCacheKey& k) const noexcept {
        uint64_t h = (uint64_t) k.patterns.size();
        for (const std::string& p : k.patterns) h = hash_mix(h, hash_bytes(p));
        return (size_t) h;
    }
};

struct SeedCacheKey {
    uint64_t grammar_id = 0;
    std::vector<std::string> words;
    bool lazy = false;
    bool operator==(const SeedCacheKey& o) const noexcept {
        return grammar_id == o.grammar_id && lazy == o.lazy && words == o.words;
    }
};
struct SeedCacheHash {
    size_t operator()(const SeedCacheKey& k) const noexcept {
        uint64_t h = hash_mix(k.grammar_id, k.lazy ? 1ull : 0ull);
        for (const std::string& w : k.words) h = hash_mix(h, hash_bytes(w));
        return (size_t) h;
    }
};

struct BundleCacheKey {
    VocabKey vocab;
    uint64_t grammar_id = 0;
    std::vector<std::string> words;
    std::vector<int32_t> tokens;
    std::vector<std::string> patterns;
    bool operator==(const BundleCacheKey& o) const noexcept {
        return vocab == o.vocab && grammar_id == o.grammar_id && words == o.words &&
               tokens == o.tokens && patterns == o.patterns;
    }
};
struct BundleCacheHash {
    size_t operator()(const BundleCacheKey& k) const noexcept {
        uint64_t h = hash_mix(k.vocab.id, k.vocab.fingerprint);
        h = hash_mix(h, k.vocab.size);
        h = hash_mix(h, k.grammar_id);
        for (const std::string& w : k.words) h = hash_mix(h, hash_bytes(w));
        for (int32_t t : k.tokens) h = hash_mix(h, (uint64_t) (uint32_t) t);
        for (const std::string& p : k.patterns) h = hash_mix(h, hash_bytes(p));
        return (size_t) h;
    }
};

struct RequestCacheKey {
    uint64_t tool_epoch = 0;
    uint64_t reply_epoch = 0;
    std::string json;
    bool operator==(const RequestCacheKey& o) const noexcept {
        return tool_epoch == o.tool_epoch && reply_epoch == o.reply_epoch && json == o.json;
    }
};
struct RequestCacheHash {
    size_t operator()(const RequestCacheKey& k) const noexcept {
        return (size_t) hash_mix(hash_mix(k.tool_epoch, k.reply_epoch), hash_bytes(k.json));
    }
};

BoundedLruCache<GrammarCacheKey, std::shared_ptr<const Grammar>, GrammarCacheHash>& grammar_lru() {
    static BoundedLruCache<GrammarCacheKey, std::shared_ptr<const Grammar>, GrammarCacheHash> c(
        kMaxCacheEntries, kMaxGrammarCacheBytes);
    return c;
}

BoundedLruCache<RequestCacheKey, RequestGrammar, RequestCacheHash>& request_lru() {
    static BoundedLruCache<RequestCacheKey, RequestGrammar, RequestCacheHash> c(
        kMaxCacheEntries, kMaxRequestCacheBytes);
    return c;
}

}  // namespace

std::shared_ptr<const Grammar> lookup_cached_grammar(const std::string& root, const std::string& gbnf) {
    if (gbnf.size() > kMaxKeyBytes) return nullptr;
    std::shared_ptr<const Grammar> out;
    grammar_lru().get({root, gbnf}, out);
    return out;
}

void store_cached_grammar(const std::string& root, const std::string& gbnf, std::shared_ptr<const Grammar> g) {
    if (!g || gbnf.size() > kMaxKeyBytes) return;
    const size_t bytes = root.size() + gbnf.size() + g->elements().size() * sizeof(Element) +
                         g->rule_count() * sizeof(uint32_t);
    grammar_lru().put({root, gbnf}, std::move(g), bytes);
}

std::shared_ptr<const GrammarState::PatternSet> GrammarCacheAccess::compile_patterns(
    const std::vector<std::string>& patterns) {
    static BoundedLruCache<PatternCacheKey, std::shared_ptr<const GrammarState::PatternSet>, PatternCacheHash> lru(
        kMaxCacheEntries);
    std::shared_ptr<const GrammarState::PatternSet> hit;
    if (lru.get({patterns}, hit)) return hit;
    auto set = std::make_shared<GrammarState::PatternSet>();
    set->re.reserve(patterns.size());
    set->src.reserve(patterns.size());
    set->literal_prefix.reserve(patterns.size());
    set->max_bytes.reserve(patterns.size());
    size_t bytes = sizeof(*set);
    for (const std::string& p : patterns) {
        try {
            set->re.emplace_back(p);
        } catch (const std::regex_error& e) {
            throw std::invalid_argument("trigger pattern '" + p + "': " + e.what());
        }
        set->src.push_back(p);
        std::string lp = pattern_literal_prefix(p);
        if (lp.empty()) set->all_have_prefix = false;
        set->literal_prefix.push_back(std::move(lp));
        const size_t mb = pattern_max_match_bytes(p);
        set->max_bytes.push_back(mb);
        if (mb == 0) set->all_bounded = false;
        else set->max_keep = (std::max)(set->max_keep, mb - 1);
        bytes += p.size() * 2 + 256;
    }
    lru.put({patterns}, set, bytes);
    return set;
}

std::shared_ptr<const GrammarState::Seed> GrammarCacheAccess::get_seed(const std::shared_ptr<const Grammar>& g,
                                                                       const Triggers& triggers) {
    struct SeedEntry {
        std::shared_ptr<const Grammar> grammar;
        std::shared_ptr<const GrammarState::Seed> seed;
    };
    static BoundedLruCache<SeedCacheKey, SeedEntry, SeedCacheHash> lru(
        kMaxCacheEntries, kMaxSeedCacheBytes);
    if (!g) return nullptr;
    SeedCacheKey key{g->id(), triggers.words, triggers.lazy()};
    SeedEntry hit;
    if (lru.get(key, hit)) return hit.seed;

    GrammarState tmp(GrammarState::InternalTag{}, g, nullptr, triggers, nullptr);
    const int32_t rset = tmp.root_set();
    const int32_t wrset = tmp.word_root_set();

    auto seed = std::make_shared<GrammarState::Seed>();
    seed->root_set_id = rset;
    seed->word_root_set_id = wrset;
    seed->word_after_set.assign(triggers.words.size(), 0);
    seed->word_after_utf8.assign(triggers.words.size(), GrammarState::Utf8{});
    for (size_t wi = 0; wi < triggers.words.size(); ++wi) {
        const std::string& w = triggers.words[wi];
        if (w.empty()) continue;
        int32_t st = wrset;
        GrammarState::Utf8 u;
        if (st != 0 && tmp.feed(w, st, u)) {
            seed->word_after_set[wi] = st;
            seed->word_after_utf8[wi] = u;
        }
    }
    if (!triggers.lazy()) {
        // Pre-intern deterministic forced-prefix states from root so eager schemas cache both root and first branch masks.
        const std::string fp = tmp.forced_prefix(64);
        if (!fp.empty()) {
            int32_t st = rset;
            GrammarState::Utf8 u;
            (void) tmp.feed(fp, st, u);
        }
    }

    GrammarState::Arena& a = *tmp.arena_;
    seed->cls_ascii_lo = std::move(a.cls_ascii_lo);
    seed->cls_ascii_hi = std::move(a.cls_ascii_hi);
    seed->nodes = std::move(a.nodes);
    seed->sets.assign(a.sets.begin(), a.sets.end());
    seed->set_flags = std::move(a.set_flags);
    seed->self_loop_coarse = std::move(a.self_loop_coarse);
    seed->self_loops = std::move(a.self_loops);
    seed->closure_set = std::move(a.closure_set);
    seed->node_step = std::move(a.node_step);
    seed->node_step_overflow = std::move(a.node_step_overflow);
    seed->set_trans = std::move(a.set_trans);
    seed->set_trans_overflow = std::move(a.set_trans_overflow);

    const size_t bytes = seed->approx_bytes();
    lru.put(std::move(key), {g, seed}, bytes);
    return seed;
}

GrammarState::CompiledBundle::CompiledBundle(VocabKey vk, std::shared_ptr<const Grammar> gr,
                                             std::shared_ptr<const Seed> sd, Triggers tr,
                                             std::shared_ptr<const PatternSet> pat)
    : vocab_key(vk),
      grammar(std::move(gr)),
      seed(std::move(sd)),
      triggers(std::move(tr)),
      patterns(std::move(pat)),
      num_seed_sets(seed ? seed->sets.size() : 0),
      seed_mask_once(num_seed_sets > 0 ? std::make_unique<std::once_flag[]>(num_seed_sets) : nullptr),
      seed_masks(num_seed_sets) {}

const GrammarState::Arena::WordCache& GrammarState::CompiledBundle::ensure_word_cache(const Vocab& vocab) const {
    std::call_once(word_once, [&] { build_word_cache(vocab); });
    return word_cache;
}

const GrammarState::Arena::PatternCache& GrammarState::CompiledBundle::ensure_pattern_cache(const Vocab& vocab) const {
    std::call_once(pattern_once, [&] { build_pattern_cache(vocab); });
    return pattern_cache;
}

const std::vector<uint32_t>& GrammarState::CompiledBundle::ensure_token_only_mask(const Vocab& vocab) const {
    std::call_once(token_once, [&] { build_token_only_mask(vocab); });
    return token_only_mask;
}

const std::vector<uint32_t>& GrammarState::CompiledBundle::ensure_seed_mask(const Vocab& vocab, int32_t set_id) const {
    std::call_once(seed_mask_once[(size_t) set_id], [&] { build_seed_mask(vocab, set_id); });
    return seed_masks[(size_t) set_id];
}

void GrammarState::CompiledBundle::build_word_cache(const Vocab& vocab) const {
    const size_t n = vocab.size();
    const size_t n_words = bitmask_words(n);
    GrammarState tmp(InternalTag{}, grammar, seed, triggers, patterns);
    const int32_t rset = seed->root_set_id;
    const int32_t wrset = seed->word_root_set_id;

    word_cache.base_mask.assign(n_words, ~0u);
    if ((n & 31u) != 0u) word_cache.base_mask.back() &= (1u << (unsigned) (n & 31u)) - 1u;

    auto is_trigger_tok = [&](int32_t id) {
        return !triggers.tokens.empty() &&
               std::find(triggers.tokens.begin(), triggers.tokens.end(), id) != triggers.tokens.end();
    };

    size_t min_word_len = SIZE_MAX;
    word_cache.words.resize(triggers.words.size());
    for (size_t wi = 0; wi < triggers.words.size(); ++wi) {
        const std::string& w = triggers.words[wi];
        if (w.empty()) continue;
        if (w.size() < min_word_len) min_word_len = w.size();
        Arena::WordCache::WordInfo& info = word_cache.words[wi];
        info.after_set = seed->word_after_set[wi];
        info.after_utf8 = seed->word_after_utf8[wi];
        info.suffix_node.assign(w.size(), 0u);
        for (size_t k = 1; k < w.size(); ++k) {
            info.suffix_node[k] = find_trie_node(vocab, std::string_view(w).substr(k));
        }
    }

    // Mask out tokens whose own bytes contain a trigger word and fail the grammar immediately.
    for (size_t id = 0; id < n; ++id) {
        if (is_trigger_tok((int32_t) id)) continue;
        const std::string& b = vocab.bytes((int32_t) id);
        if (b.size() < min_word_len) continue;
        size_t min_q = std::string::npos;
        for (const std::string& w : triggers.words) {
            if (w.empty() || b.size() < w.size()) continue;
            const size_t q = b.find(w);
            if (q != std::string::npos && q < min_q) min_q = q;
        }
        if (min_q == std::string::npos) continue;
        int32_t st = wrset;
        Utf8 u;
        if (st == 0 || !tmp.feed(std::string_view(b).substr(min_q), st, u)) {
            word_cache.base_mask[id >> 5] &= ~(1u << (unsigned) (id & 31u));
        }
    }

    for (int32_t t : triggers.tokens) {
        if (t < 0 || (size_t) t >= n) continue;
        int32_t st = rset;
        Utf8 u;
        const bool ok = tmp.advance(st, u, vocab.bytes(t), t);
        word_cache.token_checks.push_back({t, ok});
        const uint32_t bit = 1u << (unsigned) ((uint32_t) t & 31u);
        if (ok) word_cache.base_mask[(size_t) t >> 5] |= bit;
        else word_cache.base_mask[(size_t) t >> 5] &= ~bit;
    }

    // Vocab omits end_ids from its trie, so track any end_id with non-empty text for boundary checks.
    for (int32_t e : vocab.end_ids()) {
        if (e < 0 || (size_t) e >= n || is_trigger_tok(e)) continue;
        if (!vocab.bytes(e).empty()) word_cache.non_empty_end_ids.push_back(e);
    }
}

void GrammarState::CompiledBundle::build_pattern_cache(const Vocab& vocab) const {
    const size_t n = vocab.size();
    const size_t n_words = bitmask_words(n);
    auto is_trigger_tok = [&](int32_t id) {
        return !triggers.tokens.empty() &&
               std::find(triggers.tokens.begin(), triggers.tokens.end(), id) != triggers.tokens.end();
    };

    for (const std::string& w : triggers.words) {
        if (!w.empty()) pattern_cache.reqs.push_back({w, w.size(), {}});
    }
    for (size_t i = 0; i < patterns->literal_prefix.size(); ++i) {
        pattern_cache.reqs.push_back({patterns->literal_prefix[i], patterns->max_bytes[i], {}});
    }
    for (Arena::PatternCache::ReqInfo& ri : pattern_cache.reqs) {
        for (size_t k = 1; k < ri.req.size(); ++k) {
            const uint32_t node = find_trie_node(vocab, std::string_view(ri.req).substr(k));
            if (node != 0) ri.suffixes.push_back({k, node});
        }
    }
    for (size_t id = 0; id < n; ++id) {
        const std::string& b = vocab.bytes((int32_t) id);
        if (b.empty()) continue;
        for (const Arena::PatternCache::ReqInfo& ri : pattern_cache.reqs) {
            if (b.size() >= ri.req.size() && b.find(ri.req) != std::string::npos) {
                pattern_cache.contain_ids.push_back((int32_t) id);
                break;
            }
        }
    }
    for (int32_t e : vocab.end_ids()) {
        if (e < 0 || (size_t) e >= n || is_trigger_tok(e)) continue;
        if (!vocab.bytes(e).empty()) pattern_cache.non_empty_end_ids.push_back(e);
    }

    // Precompute the exact inactive bitmask for an empty tail buffer.
    pattern_cache.empty_tail_mask.assign(n_words, ~0u);
    if ((n & 31u) != 0u) pattern_cache.empty_tail_mask.back() &= (1u << (unsigned) (n & 31u)) - 1u;

    GrammarState tmp(InternalTag{}, grammar, seed, triggers, patterns);
    const int32_t rset = seed->root_set_id;
    for (int32_t t : triggers.tokens) {
        if (t < 0 || (size_t) t >= n) continue;
        int32_t st = rset;
        Utf8 u;
        if (!tmp.advance(st, u, vocab.bytes(t), t)) {
            pattern_cache.empty_tail_mask[(size_t) t >> 5] &= ~(1u << ((uint32_t) t & 31u));
        }
    }
    auto check_empty_tail = [&](size_t id) {
        if (((pattern_cache.empty_tail_mask[id >> 5] >> (unsigned) (id & 31u)) & 1u) == 0u) return;
        if (is_trigger_tok((int32_t) id)) return;
        const std::string& b = vocab.bytes((int32_t) id);
        if (b.empty()) return;
        size_t from = std::string::npos;
        for (const std::string& w : triggers.words) {
            if (w.empty()) continue;
            const size_t p = b.find(w);
            if (p != std::string::npos) from = (std::min)(from, p);
        }
        for (size_t i = 0; i < patterns->src.size(); ++i) {
            const size_t p = patterns->find(i, b, 0);
            if (p != std::string::npos) {
                from = (std::min)(from, p);
                break;
            }
        }
        if (from == std::string::npos) return;
        int32_t st = rset;
        Utf8 u;
        if (!tmp.advance(st, u, std::string_view(b).substr(from), (int32_t) id)) {
            pattern_cache.empty_tail_mask[id >> 5] &= ~(1u << (unsigned) (id & 31u));
        }
    };
    for (int32_t id : pattern_cache.contain_ids) check_empty_tail((size_t) id);
    for (int32_t id : pattern_cache.non_empty_end_ids) check_empty_tail((size_t) id);
}

void GrammarState::CompiledBundle::build_token_only_mask(const Vocab& vocab) const {
    const size_t n = vocab.size();
    const size_t n_words = bitmask_words(n);
    token_only_mask.assign(n_words, ~0u);
    if ((n & 31u) != 0u) token_only_mask.back() &= (1u << (unsigned) (n & 31u)) - 1u;
    GrammarState tmp(InternalTag{}, grammar, seed, triggers, patterns);
    const int32_t rset = seed->root_set_id;
    for (int32_t t : triggers.tokens) {
        if (t < 0 || (size_t) t >= n) continue;
        int32_t st = rset;
        Utf8 u;
        if (!tmp.advance(st, u, vocab.bytes(t), t)) {
            token_only_mask[(size_t) t >> 5] &= ~(1u << ((uint32_t) t & 31u));
        }
    }
}

void GrammarState::CompiledBundle::build_seed_mask(const Vocab& vocab, int32_t set_id) const {
    GrammarState tmp(InternalTag{}, grammar, seed, {}, nullptr);
    tmp.active_ = true;
    tmp.set_id_ = set_id;
    tmp.utf8_ = Utf8{};
    tmp.compute_active_mask(vocab, seed_masks[(size_t) set_id]);
}

std::shared_ptr<const GrammarState::CompiledBundle> GrammarCacheAccess::get_bundle(
    const Vocab& vocab, const std::shared_ptr<const Grammar>& g,
    const std::shared_ptr<const GrammarState::Seed>& seed,
    const Triggers& triggers, const std::shared_ptr<const GrammarState::PatternSet>& patterns) {
    static BoundedLruCache<BundleCacheKey, std::shared_ptr<const GrammarState::CompiledBundle>, BundleCacheHash> lru(
        kMaxCacheEntries);
    const VocabKey vk{vocab.id(), vocab.fingerprint(), (uint64_t) vocab.size()};
    const BundleCacheKey key{vk, g ? g->id() : 0, triggers.words, triggers.tokens, triggers.patterns};
    return lru.get_or_insert(key, sizeof(GrammarState::CompiledBundle), [&] {
        return std::make_shared<const GrammarState::CompiledBundle>(vk, g, seed, triggers, patterns);
    });
}

const GrammarState::CompiledBundle& GrammarState::Arena::bundle_for(
    const Vocab& vocab, const std::shared_ptr<const Grammar>& gr,
    const Triggers& triggers, const std::shared_ptr<const PatternSet>& patterns) {
    const VocabKey vk{vocab.id(), vocab.fingerprint(), (uint64_t) vocab.size()};
    for (BundleRef& ref : bundle_refs) {
        if (ref.vocab == vk) {
            ref.used = ++tick;
            return *ref.bundle;
        }
    }
    auto bundle = GrammarCacheAccess::get_bundle(vocab, gr, seed, triggers, patterns);
    if (bundle_refs.size() < kBundleRefs) {
        bundle_refs.push_back({vk, ++tick, std::move(bundle)});
        return *bundle_refs.back().bundle;
    }
    auto oldest = std::min_element(bundle_refs.begin(), bundle_refs.end(),
                                   [](const BundleRef& a, const BundleRef& b) { return a.used < b.used; });
    *oldest = {vk, ++tick, std::move(bundle)};
    return *oldest->bundle;
}

bool lookup_cached_request(uint64_t tool_epoch, uint64_t reply_epoch, const std::string& grammar_json,
                           RequestGrammar& out) {
    if (grammar_json.size() > kMaxKeyBytes) return false;
    return request_lru().get({tool_epoch, reply_epoch, grammar_json}, out);
}

void store_cached_request(uint64_t tool_epoch, uint64_t reply_epoch, const std::string& grammar_json,
                          const RequestGrammar& rg) {
    if (grammar_json.size() > kMaxKeyBytes) return;
    size_t bytes = sizeof(RequestGrammar) + grammar_json.size();
    for (const std::string& n : rg.call_names) bytes += n.size();
    request_lru().put({tool_epoch, reply_epoch, grammar_json}, rg, bytes);
}

}  // namespace basalt::program::grammar
