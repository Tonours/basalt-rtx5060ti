// tests/program/grammar_cache_test.cpp - compiled grammar bundle cache tests: JsonValue direct overloads, cold vs
// warm multi-step bit-exactness on 20+ tool schemas and 160K+ vocabularies, placement-new ABA protection, 8-thread
// concurrent masking with LRU eviction, and cold vs warm compile + first-mask latency.
#include "tool_form_fixture.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "json_value.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace grammar_cache_test {

using namespace basalt::program::grammar;

static int g_fail = 0;
#define CACHE_CHECK(c)                                                                \
    do {                                                                              \
        if (!(c)) {                                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                  \
            ++g_fail;                                                                 \
        }                                                                             \
    } while (0)

static double elapsed_us(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return (double) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / 1000.0;
}

static ToolForm regex_trigger_tool_form() {
    ToolForm f;
    f.call_open = "<atem:function_calls>\n";
    f.call_close = "\n</atem:function_calls>";
    f.fn_open = "<atem:invoke name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</atem:invoke>";
    f.param_open = "<atem:parameter name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</atem:parameter>\n";
    f.text_end = "</atem:parameter>";
    f.trigger = "<atem:function_calls>";
    f.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";
    return f;
}

// Builds a realistic N-tool OpenAI request JSON with regex patterns, date/uuid formats, integer bounds, enums,
// nested objects, arrays, and required-key permutations. `tag` makes distinct uncached schemas on demand.
static std::string build_multi_tool_request(int n_tools, const std::string& tag, bool parallel = true) {
    std::string tools = "[";
    for (int i = 0; i < n_tools; ++i) {
        if (i > 0) tools += ",";
        const std::string fn = "tool_" + tag + "_" + std::to_string(i);
        tools += R"({"type":"function","function":{"name":")" + fn + R"(","parameters":{"type":"object","properties":{)"
                 R"("query":{"type":"string","minLength":1,"maxLength":64},)"
                 R"("slug":{"type":"string","pattern":"^[a-z0-9_-]{3,24}$"},)"
                 R"("limit":{"type":"integer","minimum":1,"maximum":100},)"
                 R"("mode":{"type":"string","enum":["fast","exact","deep"]},)"
                 R"("due":{"type":"string","format":"date"},)"
                 R"("filter":{"type":"object","properties":{"tag":{"type":"string","pattern":"^[A-Z]{2,6}$"},"active":{"type":"boolean"}},"required":["tag"],"additionalProperties":false},)"
                 R"("ids":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":4})"
                 R"(},"required":["query","slug","mode"],"additionalProperties":false}}})";
    }
    tools += "]";
    return std::string(R"({"kind":"tools","tool_choice":"auto","parallel":)") +
           (parallel ? "true" : "false") + R"(,"tools":)" + tools + "}";
}

static std::string build_structured_schema_request(int n_fields, const std::string& tag) {
    std::string props = "{";
    std::string req = "[";
    for (int i = 0; i < n_fields; ++i) {
        if (i > 0) props += ",";
        const std::string key = "field_" + tag + "_" + std::to_string(i);
        if (i % 4 == 0) {
            props += "\"" + key + R"(":{"type":"string","pattern":"^[a-zA-Z0-9_.-]{2,20}$"})";
        } else if (i % 4 == 1) {
            props += "\"" + key + R"(":{"type":"integer","minimum":0,"maximum":500})";
        } else if (i % 4 == 2) {
            props += "\"" + key + R"(":{"type":"string","enum":["ok","warn","err"]})";
        } else {
            props += "\"" + key + R"(":{"type":"array","items":{"type":"string","format":"date"},"maxItems":3})";
        }
        if (i < 6) {
            if (i > 0) req += ",";
            req += "\"" + key + "\"";
        }
    }
    props += "}";
    req += "]";
    return R"({"kind":"json_schema","schema":{"type":"object","properties":)" + props +
           R"(,"required":)" + req + R"(,"additionalProperties":false}})";
}

// Synthetic vocabulary of size `n` including all byte tokens, tool/JSON framing tokens, invalid trigger-violating
// tokens, words, digits, and multi-byte UTF-8 sequences.
static std::shared_ptr<const Vocab> build_large_vocab(size_t n, int32_t& eos_out) {
    std::vector<std::string> v;
    v.reserve(n);
    for (int i = 0; i < 256; ++i) v.push_back(std::string(1, (char) i));
    const char* specials[] = {
        "<tool_call>", "<tool_call>\n", "<tool_call>INVALID", "</tool_call>", "<function=", ">\n",
        "</function>", "<parameter=", "\n</parameter>\n", "</parameter>", "<tool_", "call>",
        "<|message|>", "<|message|>\n", "<|message|><atem:function_calls>BAD", "<|", "|message|>",
        "<atem:function_calls>", "<atem:function_calls>\n", "</atem:function_calls>",
        "<atem:invoke name=\"", "</atem:invoke>", "<atem:parameter name=\"", "</atem:parameter>\n",
        "{\"", "\":", "\": ", "\",", "\"}", "},", "],", "true", "false", "null",
        "fast", "exact", "deep", "2026-05-19", "abc_123", "ok", "warn", "err", "field_", "tool_",
    };
    for (const char* s : specials) v.push_back(s);

    uint64_t x = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    };
    const char* punct[] = {"\"", "\":", "\",", "{\"", "\"}", "},", "],", "\\n", "\\\"", "://", "  ", "    ", "\n\n"};
    while (v.size() + 1 < n) {
        std::string t;
        const uint64_t k = rnd() % 100;
        if (k < 62) {
            if (rnd() % 2) t += ' ';
            const size_t len = 2 + (size_t) (rnd() % 8);
            for (size_t i = 0; i < len; ++i) t += (char) ('a' + (rnd() % 26));
        } else if (k < 74) {
            const size_t len = 1 + (size_t) (rnd() % 4);
            for (size_t i = 0; i < len; ++i) t += (char) ('0' + (rnd() % 10));
        } else if (k < 86) {
            t = punct[rnd() % 13];
        } else {
            const size_t len = 1 + (size_t) (rnd() % 3);
            for (size_t i = 0; i < len; ++i) {
                const uint32_t cp = 0x4E00u + (uint32_t) (rnd() % 20000);
                t += (char) (0xE0u | (cp >> 12));
                t += (char) (0x80u | ((cp >> 6) & 0x3Fu));
                t += (char) (0x80u | (cp & 0x3Fu));
            }
        }
        v.push_back(std::move(t));
    }
    eos_out = (int32_t) v.size();
    v.push_back("");
    return std::make_shared<const Vocab>(std::move(v), std::vector<int32_t>{eos_out});
}

static int32_t find_token_id(const Vocab& v, std::string_view text) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (v.bytes((int32_t) i) == text) return (int32_t) i;
    }
    return -1;
}

static std::vector<int32_t> tokenize_greedy(const Vocab& v, std::string_view text) {
    std::vector<int32_t> ids;
    size_t off = 0;
    while (off < text.size()) {
        size_t len = 0;
        const int32_t id = v.longest_match(text.substr(off), len);
        CACHE_CHECK(id >= 0 && len > 0);
        if (id < 0 || len == 0) break;
        ids.push_back(id);
        off += len;
    }
    return ids;
}

// 1. Direct JsonValue overloads produce identical GBNF, RequestGrammar, and Guard state without dump + re-parse,
//    and set_tool_form / set_reply_form epochs invalidate RequestGrammar cache entries immediately.
static void test_json_value_overloads_and_form_epochs(const std::shared_ptr<const Vocab>& voc, int32_t eos) {
    set_test_tool_form();
    set_reply_form(ReplyForm());

    const std::string schema_str =
        R"({"type":"object","properties":{"id":{"type":"integer","minimum":1},"code":{"type":"string","pattern":"^[A-Z]{3}$"}},"required":["id","code"],"additionalProperties":false})";
    JsonValue schema_val;
    std::string err1, err2;
    CACHE_CHECK(JsonReader::parse(schema_str, schema_val, err1));
    const std::string gbnf_str = json_schema_to_gbnf(schema_str, err1, "Answer: ");
    const std::string gbnf_val = json_schema_to_gbnf(schema_val, err2, "Answer: ");
    CACHE_CHECK(err1.empty() && err2.empty() && !gbnf_str.empty() && gbnf_str == gbnf_val);

    const std::string tools_req_str = build_multi_tool_request(6, "jv_overload");
    JsonValue tools_req_val;
    CACHE_CHECK(JsonReader::parse(tools_req_str, tools_req_val, err1));

    const JsonValue* tools_arr = tools_req_val.get("tools");
    CACHE_CHECK(tools_arr != nullptr);
    ToolGrammarOptions opt;
    opt.answer_schema = schema_str;
    const std::string tg_str = tool_call_gbnf(tools_arr->dump(), opt, err1);
    ToolGrammarOptions opt_direct;
    const std::string tg_val = tool_call_gbnf(*tools_arr, opt_direct, err2, &schema_val);
    CACHE_CHECK(err1.empty() && err2.empty() && !tg_str.empty() && tg_str == tg_val);

    // RequestGrammar from string (populates RequestGrammar cache) vs from JsonValue (shares cached Grammar::id)
    RequestGrammar rg_str = grammar_from_request(tools_req_str, err1);
    RequestGrammar rg_val = grammar_from_request(tools_req_val, err2);
    CACHE_CHECK(err1.empty() && err2.empty() && rg_str.grammar && rg_val.grammar);
    CACHE_CHECK(rg_str.grammar->id() == rg_val.grammar->id());
    CACHE_CHECK(rg_str.call_names == rg_val.call_names && rg_str.triggers.words == rg_val.triggers.words);

    // Guard::begin(const std::string&) vs Guard::begin(const JsonValue&)
    PackVocab pv;
    pv.vocab = voc;
    Guard g_str(pv), g_val(pv);
    CACHE_CHECK(g_str.begin(tools_req_str, nullptr, 0, err1) && g_str.on());
    CACHE_CHECK(g_val.begin(tools_req_val, nullptr, 0, err2) && g_val.on());
    const std::vector<int32_t> call_ids = tokenize_greedy(
        *voc,
        "Thinking first.\n<tool_call>\n<function=tool_jv_overload_2>\n"
        "<parameter=query>\nhello\n</parameter>\n"
        "<parameter=slug>\nabc_123\n</parameter>\n"
        "<parameter=mode>\nfast\n</parameter>\n"
        "</function>\n</tool_call>");
    CACHE_CHECK(g_str.scan(call_ids.data(), (int) call_ids.size(), 0) == -1);
    CACHE_CHECK(g_val.scan(call_ids.data(), (int) call_ids.size(), 0) == -1);
    CACHE_CHECK(g_str.scan(&eos, 1, 0) == -1);
    CACHE_CHECK(g_val.scan(&eos, 1, 0) == -1);

    // Form epoch invalidation: same request JSON under a different ToolForm / ReplyForm must recompile cleanly.
    set_tool_form(regex_trigger_tool_form());
    RequestGrammar rg_regex = grammar_from_request(tools_req_str, err1);
    CACHE_CHECK(err1.empty() && rg_regex.grammar && rg_regex.grammar->id() != rg_str.grammar->id());
    CACHE_CHECK(rg_regex.triggers.words.empty() && rg_regex.triggers.patterns.size() == 1);

    set_test_tool_form();
    const std::string js_req = R"({"kind":"json_object"})";
    RequestGrammar rg_plain = grammar_from_request(js_req, err1);
    ReplyForm rf;
    rf.answer_header = "FINAL_JSON:\n";
    set_reply_form(rf);
    RequestGrammar rg_hdr = grammar_from_request(js_req, err2);
    CACHE_CHECK(err1.empty() && err2.empty() && rg_plain.grammar && rg_hdr.grammar);
    CACHE_CHECK(!rg_plain.triggers.lazy() && rg_hdr.triggers.lazy());
    CACHE_CHECK(rg_plain.grammar->id() != rg_hdr.grammar->id());
    set_reply_form(ReplyForm());
}

// 2. Multi-step decoding bit-exactness across all 160,000 token IDs comparing cold compilation, warm cached bundle,
//    and uncached fill_bitmask_view(..., false) on a 20-tool JSON schema + regex patterns.
static void verify_multistep_bit_exact(const Vocab& voc, const std::string& req_json,
                                       const std::vector<int32_t>& trace, const char* label) {
    const size_t n_words = GrammarState::bitmask_words(voc.size());
    std::string err_cold, err_warm;

    // Step 1: Cold compile and multi-step decode (recording cached masks and uncached reference masks at every step).
    RequestGrammar rg_cold = grammar_from_request(req_json, err_cold);
    CACHE_CHECK(err_cold.empty() && rg_cold.grammar != nullptr);
    if (!rg_cold.grammar) return;
    GrammarState st_cold(rg_cold.grammar, rg_cold.triggers);

    std::vector<std::vector<uint32_t>> cold_masks;
    cold_masks.reserve(trace.size() + 1);
    for (size_t step = 0; step <= trace.size(); ++step) {
        std::vector<uint32_t> sc_cached, sc_uncached;
        const uint32_t* p_cold = st_cold.fill_bitmask_view(voc, sc_cached, true);
        std::vector<uint32_t> snap_cold(p_cold, p_cold + n_words);
        const uint32_t* p_ref = st_cold.fill_bitmask_view(voc, sc_uncached, false);
        if (std::memcmp(snap_cold.data(), p_ref, n_words * sizeof(uint32_t)) != 0) {
            std::printf("bitmask mismatch cold vs uncached (%s) at step %zu\n", label, step);
            CACHE_CHECK(false);
            return;
        }
        cold_masks.push_back(std::move(snap_cold));
        if (step < trace.size()) {
            const int32_t tok = trace[step];
            const bool bit_ok = ((cold_masks.back()[(size_t) tok >> 5] >> (unsigned) ((uint32_t) tok & 31u)) & 1u) != 0u;
            const bool acc_ok = st_cold.accept(voc.bytes(tok), tok);
            if (!bit_ok || !acc_ok) {
                std::printf("trace token rejected (%s) step=%zu tok=%d bit=%d acc=%d\n",
                            label, step, (int) tok, (int) bit_ok, (int) acc_ok);
                CACHE_CHECK(bit_ok && acc_ok);
                return;
            }
        }
    }
    CACHE_CHECK(st_cold.accepting());

    // Step 2: Warm compile and multi-step decode (hits cached RequestGrammar, Grammar, PatternSet, Seed, CompiledBundle).
    RequestGrammar rg_warm = grammar_from_request(req_json, err_warm);
    CACHE_CHECK(err_warm.empty() && rg_warm.grammar == rg_cold.grammar);
    GrammarState st_warm(rg_warm.grammar, rg_warm.triggers);
    for (size_t step = 0; step <= trace.size(); ++step) {
        std::vector<uint32_t> sc_warm;
        const uint32_t* p_warm = st_warm.fill_bitmask_view(voc, sc_warm, true);
        if (std::memcmp(p_warm, cold_masks[step].data(), n_words * sizeof(uint32_t)) != 0) {
            std::printf("bitmask mismatch warm vs cold (%s) at step %zu\n", label, step);
            CACHE_CHECK(false);
            return;
        }
        if (step < trace.size()) {
            const int32_t tok = trace[step];
            CACHE_CHECK(st_warm.accept(voc.bytes(tok), tok));
        }
    }
    CACHE_CHECK(st_warm.accepting());
}

static void test_20_tool_multistep_bit_exactness(const Vocab& voc) {
    // (a) 20-tool lazy word-triggered schema (<tool_call>), including partial boundary prefix "<tool_" + "call>"
    set_test_tool_form();
    set_reply_form(ReplyForm());
    const std::string req_word = build_multi_tool_request(20, "cold_word20");
    std::vector<int32_t> word_trace = tokenize_greedy(voc, "Let me run a lookup first. ");
    const int32_t partial_a = find_token_id(voc, "<tool_");
    const int32_t partial_b = find_token_id(voc, "call>");
    CACHE_CHECK(partial_a >= 0 && partial_b >= 0);
    word_trace.push_back(partial_a);
    word_trace.push_back(partial_b);
    const std::vector<int32_t> word_body = tokenize_greedy(
        voc,
        "\n<function=tool_cold_word20_17>\n"
        "<parameter=slug>\nitem_42-ok\n</parameter>\n"
        "<parameter=query>\nfast grammar cache\n</parameter>\n"
        "<parameter=mode>\nexact\n</parameter>\n"
        "<parameter=limit>\n25\n</parameter>\n"
        "<parameter=due>\n2026-05-19\n</parameter>\n"
        "<parameter=filter>\n{\"tag\":\"ABCD\",\"active\":true}\n</parameter>\n"
        "<parameter=ids>\n[1,2,3]\n</parameter>\n"
        "</function>\n</tool_call>");
    word_trace.insert(word_trace.end(), word_body.begin(), word_body.end());
    verify_multistep_bit_exact(voc, req_word, word_trace, "20_tools_word_trigger");

    // (b) 20-tool lazy regex-pattern-triggered schema (<|message|>\n?(<atem:function_calls>)), including partial "<|"
    set_tool_form(regex_trigger_tool_form());
    const std::string req_pat = build_multi_tool_request(20, "cold_pat20");
    std::vector<int32_t> pat_trace = tokenize_greedy(voc, "Reasoning note before calling ");
    const int32_t p_open = find_token_id(voc, "<|");
    const int32_t p_mid = find_token_id(voc, "|message|>");
    CACHE_CHECK(p_open >= 0 && p_mid >= 0);
    pat_trace.push_back(p_open);
    pat_trace.push_back(p_mid);
    const std::vector<int32_t> pat_body = tokenize_greedy(
        voc,
        "\n<atem:function_calls>\n"
        "<atem:invoke name=\"tool_cold_pat20_11\">\n"
        "<atem:parameter name=\"query\">status check</atem:parameter>\n"
        "<atem:parameter name=\"mode\">deep</atem:parameter>\n"
        "<atem:parameter name=\"slug\">node-99_a</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>");
    pat_trace.insert(pat_trace.end(), pat_body.begin(), pat_body.end());
    verify_multistep_bit_exact(voc, req_pat, pat_trace, "20_tools_regex_trigger");

    // (c) Eager structured-output JSON schema with regex pattern fields and forced root prefix
    set_test_tool_form();
    const std::string req_struct = build_structured_schema_request(8, "struct8");
    const std::vector<int32_t> struct_trace = tokenize_greedy(
        voc,
        R"({"field_struct8_0":"alpha_01.ok","field_struct8_1":128,"field_struct8_2":"ok","field_struct8_3":["2026-05-19"],"field_struct8_4":"beta-99","field_struct8_5":42})");
    verify_multistep_bit_exact(voc, req_struct, struct_trace, "structured_json_schema");
}

// 3. Strict Placement-New ABA test: two different Vocab objects constructed sequentially at the EXACT SAME memory
//    address must never collide in WordCache, PatternCache, or active seed/state masks.
static void test_vocab_aba_same_address() {
    set_test_tool_form();
    set_reply_form(ReplyForm());

    std::string err;
    auto g_eager = Grammar::parse(R"(root ::= "{" "\"k\":" ("\"alpha\"" | "123") "}")", err);
    auto g_lazy = Grammar::parse(R"(root ::= "<go>" ("alpha" | "123"))", err);
    CACHE_CHECK(g_eager && g_lazy);

    Triggers tr_word;
    tr_word.words = {"<go>"};
    Triggers tr_pat;
    tr_pat.patterns = {"<\\|m\\|>(<go>)"};

    alignas(Vocab) std::byte storage[sizeof(Vocab)];

    auto verify_against_allows = [](const GrammarState& st, const Vocab& v, int32_t eos, const char* tag) {
        std::vector<uint32_t> sc;
        const uint32_t* bits = st.fill_bitmask_view(v, sc, true);
        for (size_t id = 0; id < v.size(); ++id) {
            const bool got = ((bits[id >> 5] >> (unsigned) (id & 31u)) & 1u) != 0u;
            bool want = false;
            if (st.active()) {
                want = ((int32_t) id == eos) ? st.accepting() : (!v.bytes((int32_t) id).empty() && st.allows(v.bytes((int32_t) id), (int32_t) id));
            } else {
                want = v.bytes((int32_t) id).empty() || st.allows(v.bytes((int32_t) id), (int32_t) id);
            }
            if (got != want) {
                std::printf("ABA mismatch (%s) id=%zu token='%s' got=%d want=%d\n",
                            tag, id, v.bytes((int32_t) id).c_str(), (int) got, (int) want);
                CACHE_CHECK(got == want);
                return;
            }
        }
    };

    // Vocab 1 at `storage`
    std::vector<std::string> toks1 = {
        "{", "\"k\":", "\"alpha\"", "123", "}", "bad", "<go>alpha", "<go>bad", "<|m|><go>alpha", "<|m|><go>bad",
        "<go", "alpha", "bad2", ""
    };
    Vocab* v1 = new (storage) Vocab(toks1, {13});
    const void* addr1 = v1;
    const uint64_t id1 = v1->id();
    const uint64_t fp1 = v1->fingerprint();

    GrammarState se1(g_eager);
    GrammarState sw1(g_lazy, tr_word);
    GrammarState sp1(g_lazy, tr_pat);
    verify_against_allows(se1, *v1, 13, "v1_eager");
    verify_against_allows(sw1, *v1, 13, "v1_word");
    verify_against_allows(sp1, *v1, 13, "v1_pat");
    v1->~Vocab();

    // Vocab 2 at the EXACT SAME address `storage`, SAME token count (14), permuted/different token strings!
    std::vector<std::string> toks2 = {
        "bad", "<go>bad", "<|m|><go>bad", "{", "\"k\":", "123", "}", "<go>alpha", "<|m|><go>alpha", "\"alpha\"",
        "alpha", "<go", "zzz", ""
    };
    Vocab* v2 = new (storage) Vocab(toks2, {13});
    const void* addr2 = v2;
    CACHE_CHECK(addr1 == addr2);
    CACHE_CHECK(v2->id() != id1 && v2->fingerprint() != fp1);

    // Query both NEW states and the EXISTING states (whose Arena caches still hold v1's bundle ref!) against *v2:
    verify_against_allows(se1, *v2, 13, "v2_on_se1");
    verify_against_allows(sw1, *v2, 13, "v2_on_sw1");
    verify_against_allows(sp1, *v2, 13, "v2_on_sp1");
    GrammarState se2(g_eager);
    GrammarState sw2(g_lazy, tr_word);
    GrammarState sp2(g_lazy, tr_pat);
    verify_against_allows(se2, *v2, 13, "v2_fresh_eager");
    verify_against_allows(sw2, *v2, 13, "v2_fresh_word");
    verify_against_allows(sp2, *v2, 13, "v2_fresh_pat");
    v2->~Vocab();

    // Vocab 3 at the EXACT SAME address `storage`, DIFFERENT token count (9):
    std::vector<std::string> toks3 = {"{", "<go>bad", "<go>123", "<|m|><go>bad", "<|m|><go>123", "}", "x", "y", ""};
    Vocab* v3 = new (storage) Vocab(toks3, {8});
    CACHE_CHECK((const void*) v3 == addr1);
    CACHE_CHECK(v3->id() != id1 && v3->fingerprint() != fp1);
    verify_against_allows(se2, *v3, 8, "v3_on_se2");
    verify_against_allows(sw2, *v3, 8, "v3_on_sw2");
    verify_against_allows(sp2, *v3, 8, "v3_on_sp2");
    v3->~Vocab();
}

// 4. Multi-threaded concurrent grammar compilation & masking across 8 threads:
//    (a) Cold stampede + warm steady-state sharing the exact same 20-tool schema.
//    (b) 96 distinct dynamic schemas across 8 threads (> 64 LRU bound), forcing concurrent LRU eviction while threads
//        read cached mask views and step active parse states.
static void test_multithreaded_concurrency_and_lru(const Vocab& voc) {
    set_test_tool_form();
    set_reply_form(ReplyForm());

    const size_t n_words = GrammarState::bitmask_words(voc.size());
    const std::string shared_req = build_multi_tool_request(20, "mt_shared20");
    const std::vector<int32_t> shared_trace = tokenize_greedy(
        voc,
        "Checking now.\n<tool_call>\n<function=tool_mt_shared20_5>\n"
        "<parameter=query>\nconcurrent test\n</parameter>\n"
        "<parameter=slug>\nmt_slot-05\n</parameter>\n"
        "<parameter=mode>\nfast\n</parameter>\n"
        "</function>\n</tool_call>");

    // Compute ground-truth masks single-threaded using uncached fill_bitmask_view(..., false) on a separate Grammar::parse
    std::vector<std::vector<uint32_t>> expected_masks;
    {
        JsonValue jv;
        std::string err;
        CACHE_CHECK(JsonReader::parse(shared_req, jv, err));
        ToolGrammarOptions opt;
        const std::string gbnf = tool_call_gbnf(*jv.get("tools"), opt, err);
        ParseOptions popt;
        popt.token = [](std::string_view, uint32_t&) { return false; };  // bypasses grammar cache for independent ref
        auto g_ref = Grammar::parse(gbnf, err, popt);
        CACHE_CHECK(g_ref != nullptr);
        Triggers tr;
        tr.words = {tool_form().trigger};
        GrammarState s_ref(g_ref, tr);
        for (size_t step = 0; step <= shared_trace.size(); ++step) {
            std::vector<uint32_t> sc;
            const uint32_t* p = s_ref.fill_bitmask_view(voc, sc, false);
            expected_masks.emplace_back(p, p + n_words);
            if (step < shared_trace.size()) {
                CACHE_CHECK(s_ref.accept(voc.bytes(shared_trace[step]), shared_trace[step]));
            }
        }
    }

    // (a) 8 threads stampeding on cold `shared_req` simultaneously, then running 6 warm decodes each.
    constexpr int kThreads = 8;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> thread_failures{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int tid = 0; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int iter = 0; iter < 6; ++iter) {
                std::string err;
                RequestGrammar rg = grammar_from_request(shared_req, err);
                if (!err.empty() || !rg.grammar) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                GrammarState st(rg.grammar, rg.triggers);
                for (size_t step = 0; step <= shared_trace.size(); ++step) {
                    std::vector<uint32_t> sc;
                    const uint32_t* bits = st.fill_bitmask_view(voc, sc, true);
                    if (std::memcmp(bits, expected_masks[step].data(), n_words * sizeof(uint32_t)) != 0) {
                        std::printf("MT shared mask mismatch tid=%d iter=%d step=%zu\n", tid, iter, step);
                        thread_failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    if (step < shared_trace.size()) {
                        const int32_t tok = shared_trace[step];
                        if (!st.accept(voc.bytes(tok), tok)) {
                            thread_failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    CACHE_CHECK(thread_failures.load() == 0);

    // (b) LRU eviction stress across 96 distinct dynamic schemas (> 64 LRU capacity) concurrently across 8 threads.
    constexpr int kSchemas = 96;
    std::vector<std::string> dyn_reqs(kSchemas);
    std::vector<std::vector<int32_t>> dyn_traces(kSchemas);
    for (int i = 0; i < kSchemas; ++i) {
        const std::string tag = "lru_" + std::to_string(i);
        dyn_reqs[(size_t) i] = build_structured_schema_request(4, tag);
        const std::string sample = "{\"field_" + tag + "_0\":\"val_" + std::to_string(i) +
                                   "\",\"field_" + tag + "_1\":" + std::to_string(i + 1) +
                                   ",\"field_" + tag + "_2\":\"ok\",\"field_" + tag + "_3\":[\"2026-05-19\"]}";
        dyn_traces[(size_t) i] = tokenize_greedy(voc, sample);
    }

    ready.store(0);
    go.store(false);
    threads.clear();
    for (int tid = 0; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int step_idx = 0; step_idx < 32; ++step_idx) {
                const size_t si = (size_t) ((tid * 13 + step_idx * 7) % kSchemas);
                std::string err;
                RequestGrammar rg = grammar_from_request(dyn_reqs[si], err);
                if (!err.empty() || !rg.grammar) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                GrammarState st(rg.grammar, rg.triggers);
                std::vector<uint32_t> sc_c, sc_nc;
                const uint32_t* p_c = st.fill_bitmask_view(voc, sc_c, true);
                const std::vector<uint32_t> snap(p_c, p_c + n_words);
                const uint32_t* p_nc = st.fill_bitmask_view(voc, sc_nc, false);
                if (std::memcmp(snap.data(), p_nc, n_words * sizeof(uint32_t)) != 0) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                for (int32_t tok : dyn_traces[si]) {
                    if (!st.accept(voc.bytes(tok), tok)) {
                        thread_failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
                if (!st.accepting()) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    CACHE_CHECK(thread_failures.load() == 0);
}

// 5. Cold vs warm compile + first-mask latency benchmark on 152K and 262K token vocabularies + 25-tool JSON schema.
static void bench_cold_vs_warm_25_tools() {
    for (size_t vocab_n : {size_t{152064}, size_t{262144}}) {
        int32_t eos = 0;
        auto voc = build_large_vocab(vocab_n, eos);
        const size_t n_words = GrammarState::bitmask_words(voc->size());
        const std::string vtag = std::to_string(vocab_n);

        auto measure_case = [&](const char* label, const std::string& req_json) {
            std::string err;
            std::vector<uint32_t> cold_mask, warm_mask;

            // Cold: unseen schema JSON -> RequestGrammar -> GrammarState -> first fill_bitmask_view
            const auto c0 = std::chrono::steady_clock::now();
            RequestGrammar rg_cold = grammar_from_request(req_json, err);
            GrammarState st_cold(rg_cold.grammar, rg_cold.triggers);
            std::vector<uint32_t> sc_cold;
            const uint32_t* p_cold = st_cold.fill_bitmask_view(*voc, sc_cold, true);
            const auto c1 = std::chrono::steady_clock::now();
            const double cold_us = elapsed_us(c0, c1);
            CACHE_CHECK(err.empty() && rg_cold.grammar != nullptr && p_cold != nullptr);
            cold_mask.assign(p_cold, p_cold + n_words);

            // Warm: 200 back-to-back requests (RequestGrammar lookup + GrammarState init + first fill_bitmask_view)
            constexpr int kWarmReps = 200;
            std::vector<double> samples;
            samples.reserve(kWarmReps);
            double total_warm_us = 0.0;
            for (int r = 0; r < kWarmReps; ++r) {
                std::string werr;
                const auto w0 = std::chrono::steady_clock::now();
                RequestGrammar rg_w = grammar_from_request(req_json, werr);
                GrammarState st_w(rg_w.grammar, rg_w.triggers);
                std::vector<uint32_t> sc_w;
                const uint32_t* p_w = st_w.fill_bitmask_view(*voc, sc_w, true);
                const auto w1 = std::chrono::steady_clock::now();
                const double us = elapsed_us(w0, w1);
                samples.push_back(us);
                total_warm_us += us;
                if (r == 0) warm_mask.assign(p_w, p_w + n_words);
            }
            std::sort(samples.begin(), samples.end());
            const double median_us = samples[kWarmReps / 2];
            const double mean_us = total_warm_us / (double) kWarmReps;
            CACHE_CHECK(warm_mask == cold_mask);
            std::printf("grammar_cache bench [%6zu vocab]: %-34s cold %8.2f us  warm median %6.2f us (mean %6.2f us)  speedup %6.1fx\n",
                        vocab_n, label, cold_us, median_us, mean_us, median_us > 0.0 ? cold_us / median_us : 0.0);
            CACHE_CHECK(median_us < 80.0);
        };

        set_test_tool_form();
        set_reply_form(ReplyForm());
        measure_case("25-tool schema (word trigger)", build_multi_tool_request(25, "bench_word25_" + vtag));

        set_tool_form(regex_trigger_tool_form());
        measure_case("25-tool schema (regex trigger)", build_multi_tool_request(25, "bench_regex25_" + vtag));

        set_test_tool_form();
        measure_case("25-field structured json_schema", build_structured_schema_request(25, "bench_struct25_" + vtag));
    }
}

}  // namespace grammar_cache_test

int run_grammar_cache_test() {
    using namespace grammar_cache_test;
    g_fail = 0;
    int32_t eos = 0;
    auto voc160k = build_large_vocab(160000, eos);

    test_json_value_overloads_and_form_epochs(voc160k, eos);
    test_20_tool_multistep_bit_exactness(*voc160k);
    test_vocab_aba_same_address();
    test_multithreaded_concurrency_and_lru(*voc160k);
    bench_cold_vs_warm_25_tools();

    set_test_tool_form();
    set_reply_form(ReplyForm());
    if (g_fail) {
        std::printf("grammar_cache_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("grammar_cache_test: ok\n");
    return 0;
}
