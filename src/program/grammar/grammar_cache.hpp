// src/program/grammar/grammar_cache.hpp - bounded thread-safe LRU caches for compiled grammars, trigger patterns,
// initial automaton seeds, and vocabulary-specific bitmask bundles.
#pragma once

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "grammar_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::program::grammar {

struct GrammarState::CompiledBundle {
    VocabKey vocab_key;
    std::shared_ptr<const Grammar> grammar;
    std::shared_ptr<const Seed> seed;
    Triggers triggers;
    std::shared_ptr<const PatternSet> patterns;
    size_t num_seed_sets = 0;

    mutable std::once_flag word_once;
    mutable Arena::WordCache word_cache;

    mutable std::once_flag pattern_once;
    mutable Arena::PatternCache pattern_cache;

    mutable std::once_flag token_once;
    mutable std::vector<uint32_t> token_only_mask;

    std::unique_ptr<std::once_flag[]> seed_mask_once;
    mutable std::vector<std::vector<uint32_t>> seed_masks;

    CompiledBundle(VocabKey vk, std::shared_ptr<const Grammar> gr, std::shared_ptr<const Seed> sd,
                   Triggers tr, std::shared_ptr<const PatternSet> pat);

    const Arena::WordCache& ensure_word_cache(const Vocab& vocab) const;
    const Arena::PatternCache& ensure_pattern_cache(const Vocab& vocab) const;
    const std::vector<uint32_t>& ensure_token_only_mask(const Vocab& vocab) const;
    const std::vector<uint32_t>& ensure_seed_mask(const Vocab& vocab, int32_t set_id) const;

private:
    void build_word_cache(const Vocab& vocab) const;
    void build_pattern_cache(const Vocab& vocab) const;
    void build_token_only_mask(const Vocab& vocab) const;
    void build_seed_mask(const Vocab& vocab, int32_t set_id) const;
};

std::shared_ptr<const Grammar> lookup_cached_grammar(const std::string& root, const std::string& gbnf);
void store_cached_grammar(const std::string& root, const std::string& gbnf, std::shared_ptr<const Grammar> g);

struct GrammarCacheAccess {
    static std::shared_ptr<const GrammarState::PatternSet> compile_patterns(const std::vector<std::string>& patterns);
    static std::shared_ptr<const GrammarState::Seed> get_seed(const std::shared_ptr<const Grammar>& g,
                                                              const Triggers& triggers);
    static std::shared_ptr<const GrammarState::CompiledBundle> get_bundle(
        const Vocab& vocab, const std::shared_ptr<const Grammar>& g,
        const std::shared_ptr<const GrammarState::Seed>& seed,
        const Triggers& triggers, const std::shared_ptr<const GrammarState::PatternSet>& patterns);
};

bool lookup_cached_request(uint64_t tool_epoch, uint64_t reply_epoch, const std::string& grammar_json,
                           RequestGrammar& out);
void store_cached_request(uint64_t tool_epoch, uint64_t reply_epoch, const std::string& grammar_json,
                          const RequestGrammar& rg);

}  // namespace basalt::program::grammar
