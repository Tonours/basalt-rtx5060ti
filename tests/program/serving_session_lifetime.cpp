#include "serving_session_fixture.hpp"
#include "basalt/platform/system.hpp"

#include <filesystem>

using namespace serving_session_test;

namespace {

std::string csv_ids(const std::vector<int32_t>& ids) {
    std::string out;
    out.reserve(ids.size() * 4);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(ids[i]);
    }
    return out;
}

void serving_session_tool_loop_anchor() {
    static constexpr int32_t kTurn = 211, kSys = 1, kUser = 2, kReply = 3, kTool = 4;
    const auto append_turn = [](std::vector<int32_t>& ids, int32_t role, size_t body_len, int32_t fill) {
        ids.push_back(kTurn);
        ids.push_back(role);
        ids.insert(ids.end(), body_len, fill);
    };
    const auto open_reply = [](std::vector<int32_t>& ids, int32_t lead = 13) {
        ids.push_back(kTurn);
        ids.push_back(kReply);
        ids.push_back(lead);
    };

    // Exercise solo (batch=0) and batch-slot (batch=1, batch=2) paths across 8 tool-call sub-turns with --prompt-cache 6,
    // plus a disk-tier (.bcs) spill mid-loop and after tool call #8.
    for (const int mode : {0, 1, 2, 3}) {
        const bool use_disk = mode == 3;
        const int slots = mode == 0 ? 1 : (mode == 2 ? 2 : 1);
        Fixture fixture(true, use_disk ? 0 : (32 << 20), slots);
        fixture.options.batch = mode == 0 ? 0 : slots;
        fixture.options.prompt_cache = 6;
        fixture.options.prompt_cache_root = 2048;
        fixture.options.conversation_cache_disk_min_tokens = 1;
        fixture.options.conversation_cache_park_mode = basalt::program::CommonOptions::ConversationParkMode::Image;
        fixture.options.turn_token = kTurn;
        fixture.options.system_role_token = kSys;
        fixture.options.reply_role_token = kReply;
        auto& rt = *fixture.runtime;
        const std::string disk_dir = basalt::platform::temp_dir() + "/basalt-anchor-loop-" +
                                     std::to_string(basalt::platform::process_id()) + "-" + std::to_string(mode);
        if (use_disk) {
            std::error_code ec;
            std::filesystem::remove_all(disk_dir, ec);
            check(rt.disk.open(disk_dir, 91, 64 << 20, fixture.error), "tool-loop disk tier opens");
        }
        const int target_slot = mode == 2 ? 1 : 0;
        const auto run_turn = [&](const std::vector<int32_t>& prompt, int gen_tokens = 16) -> int64_t {
            if (mode == 0) {
                {
                    std::lock_guard<std::mutex> lk(rt.in_mu);
                    rt.in_lines.push_back("GEN " + std::to_string(gen_tokens) + " temperature=0 " + csv_ids(prompt));
                }
                check(rt.dispatch() == Flow::next, "solo turn dispatches");
                return rt.pp_from;
            }
            const int64_t reused = fixture.admit(target_slot, fixture.hold(prompt), false, gen_tokens);
            fixture.finish();
            return reused;
        };
        const auto active_chain = [&]() -> const std::vector<ConvCheckpoint>& {
            return mode == 0 ? rt.checks : rt.bs[(size_t) target_slot].checks;
        };

        // User turn 1: system prompt [0..3002), user message [3002..4004), reply header [4004..4007).
        std::vector<int32_t> prompt;
        append_turn(prompt, kSys, 3000, 11);
        const int64_t root_pos = (int64_t) prompt.size();
        append_turn(prompt, kUser, 1000, 12);
        const int64_t anchor1_pos = (int64_t) prompt.size();
        open_reply(prompt, 13);
        check(root_pos == 3002 && anchor1_pos == 4004, "turn 1 places root at 3002 and pre-thinking anchor at 4004");
        check(run_turn(prompt) == 0, "first user turn reads cold from token 0");

        // Run 8 tool-call sub-turns keeping historical generated tokens (thinking + tool call) intact.
        for (int t = 1; t <= 8; ++t) {
            std::vector<int32_t> live_cells = fixture.sessions[(size_t) target_slot]->cells;
            const int64_t expected_live = (int64_t) live_cells.size();
            if (use_disk && t == 4) {
                check(rt.spill_to_disk(true, SIZE_MAX) == 1,
                      "mid-tool-loop conversation spills to disk after tool call #3");
                rt.drop_slot(target_slot);
                rt.live.clear();
                rt.live_imgs.clear();
                rt.live_ok = false;
                rt.checks.clear();
                check(rt.disk.stats().written >= 1 && active_chain().empty(), "VRAM chain is empty after disk spill");
            }
            std::vector<int32_t> tool_prompt = std::move(live_cells);
            const int64_t prev_turn_end = expected_live - 18;   // 3 reply-header tokens + 15 post-prompt decode cells
            append_turn(tool_prompt, kTool, 320, (int32_t) (30 + t));
            open_reply(tool_prompt, 13);
            const int64_t reused = run_turn(tool_prompt);
            if (use_disk && t == 4) {
                // Disk stored_end trims the 19-token reply tail (<= kLiveSlack) to the deepest checkpoint.
                check(reused == prev_turn_end, "tool call #4 restores from disk at tool call #3 checkpoint");
            } else {
                check(reused == expected_live, "tool call continues exact live history");
            }
            if (t >= 6) {
                const auto& chain = active_chain();
                const bool has_root = std::any_of(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) {
                    return (int64_t) c.ids.size() == root_pos && c.source == ConvCheckpoint::kRoot;
                });
                const bool has_anchor = std::any_of(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) {
                    return (int64_t) c.ids.size() == anchor1_pos && c.anchor;
                });
                check(has_root && has_anchor,
                      "both system root and pre-tool-loop turn anchor survive tool calls #6..#8 under --prompt-cache 6");
                if (mode == 0) check(chain.size() == 6, "solo chain stays capped at --prompt-cache 6");
            }
        }

        if (use_disk) {
            check(rt.spill_to_disk(true, SIZE_MAX) == 1,
                  "post-tool-loop conversation spills to disk after tool call #8");
            rt.drop_slot(target_slot);
            rt.live.clear();
            rt.live_imgs.clear();
            rt.live_ok = false;
            rt.checks.clear();
        }

        // User turn 2: chat template strips historical reasoning_content from all 8 tool calls, diverging right
        // after [0..4004) + [kTurn, kReply] (token 4006 becomes 99 instead of 13).
        std::vector<int32_t> user2(prompt.begin(), prompt.begin() + anchor1_pos);
        user2.push_back(kTurn);
        user2.push_back(kReply);
        user2.insert(user2.end(), 800, 99);   // compacted tool call + tool result history without thinking blocks
        append_turn(user2, kUser, 400, 55);
        const int64_t anchor2_pos = (int64_t) user2.size();
        open_reply(user2, 14);

        const int64_t reused_user2 = run_turn(user2);
        check(reused_user2 == anchor1_pos,
              "next user turn with stripped reasoning hits the pre-tool-loop anchor instead of dropping to root or 0");
        check(fixture.counts.full_reads == 1, "zero redundant full prefills across the entire 8-tool-call loop");

        // User turn 2 must also advance the chain's anchor to anchor2_pos and survive another 6+ tool calls.
        {
            const auto& chain = active_chain();
            const bool advanced = std::any_of(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) {
                return (int64_t) c.ids.size() == anchor2_pos && c.anchor;
            });
            const bool cleared_old = std::none_of(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) {
                return (int64_t) c.ids.size() == anchor1_pos && c.anchor;
            });
            check(advanced && cleared_old, "next user turn advances the anchor to its own turn boundary");
        }

        if (use_disk) {
            std::error_code ec;
            std::filesystem::remove_all(disk_dir, ec);
        }
    }
}

}  // namespace

void serving_session_lifetime() {
    const std::vector<int32_t> prompt(8193, 17);
    for (const bool evicted : {false, true}) {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        fixture.admit(1, fixture.hold(std::vector<int32_t>(8193, 23)));
        fixture.finish();
        auto& source = fixture.runtime->bs[0].checks;
        check(!source.empty(), "a source checkpoint survives the first turn");
        source.reserve(source.size() + 1);
        bool changed = false;
        fixture.sessions[1]->on_save = [&] {
            changed = true;
            if (evicted) source.clear();
            else {
                auto unrelated = source.front();
                unrelated.ids[0] = 31;
                source.insert(source.begin(), std::move(unrelated));
            }
        };
        const int reads = fixture.counts.full_reads;
        const int64_t reused = fixture.admit(1, handle);
        fixture.sessions[1]->on_save = {};
        check(changed, "parking the displaced conversation changes the selected source chain");
        check(reused == (evicted ? 0 : 8192), "a moved checkpoint is re-found and an evicted checkpoint safely misses");
        check(fixture.counts.full_reads == reads + (evicted ? 1 : 0),
              "source-chain changes never mount another checkpoint at the stale extent");
        fixture.finish();
    }
    {
        Fixture fixture(false);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        std::vector<int32_t> longer(prompt.begin(), prompt.end() - 1);
        longer.insert(longer.end(), 8192, 29);
        auto saved = fixture.image(longer);
        const auto& chain = fixture.runtime->bs[0].checks;
        const auto at = std::find_if(chain.begin(), chain.end(), [](const ConvCheckpoint& c) { return c.ids.size() == 8192; });
        check(at != chain.end(), "the live source exposes the shared checkpoint");
        saved.checkpoints.push_back(*at);
        const size_t budget = saved.bytes();
        fixture.runtime->conversations.emplace(budget, 8);
        check(fixture.runtime->conversations->put(std::move(saved)), "a longer host image fits the RAM tier");
        const int captured = fixture.counts.captured;
        for (int slot = 1; slot < 6; ++slot) {
            fixture.sessions[(size_t) slot]->max_restore_positions = 8192;
            check(fixture.admit(slot, handle, slot < 5) == 8192,
                  "a shorter receiver restores only its admitted checkpoint extent");
            check(fixture.counts.captured == captured + 1, "one exact prefix image serves every shorter receiver");
            check(fixture.runtime->conversations->bytes() <= budget, "canonical prefix captures stay within the original budget");
        }
        fixture.finish();
        check(fixture.counts.full_reads == 1, "a longer parked tail cannot force a redundant full read");
    }
    serving_session_tool_loop_anchor();
}

void serving_session_greedy_lookup() {
    // Models that do not override max_greedy_lookup_window() inherit max_lookup_window().
    struct DefaultCeiling final : basalt::model::ModelSession {
        Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
        Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
        Result set_logit_bias(const float*) override { return {}; }
        int max_window() const override { return 3; }
        int max_lookup_window() const override { return 5; }
    };
    const DefaultCeiling default_session;
    check(default_session.max_greedy_lookup_window() == 5,
          "default max_greedy_lookup_window() inherits max_lookup_window()");

    // Tokens 1..11 form a compact ASCII/JSON vocabulary: 1="\"", 2..9="a".."h" (repeating 8-token series),
    // 10="\""-free prompt token, 11=CJK token (for ScriptVocab), 0=EOS.
    const std::string vocab_json =
        R"({"":0,"\"":1,"a":2,"b":3,"c":4,"d":5,"e":6,"f":7,"g":8,"h":9,"x":10,"中":11})";
    const std::string vocab_types = "[3,1,1,1,1,1,1,1,1,1,1,1]";
    std::vector<std::string> gram_bytes = {"", "\"", "a", "b", "c", "d", "e", "f", "g", "h", "x", "\xE4\xB8\xAD"};
    const std::vector<int32_t> gram_ends = {0};

    auto setup = [&](bool batch_mode, int64_t limit_from = -1) {
        auto fixture = std::make_unique<Fixture>(false, 16 << 20, 1);
        fixture->options.batch = batch_mode ? 1 : 0;
        fixture->options.suffix_draft = 3;
        fixture->options.grammar = true;
        auto& rt = *fixture->runtime;
        std::string terr;
        check(rt.text_tokenizer.load(vocab_json, "", vocab_types, terr), "greedy lookup fixture loads tokenizer");
        basalt::program::grammar::PackVocab pv;
        pv.vocab = std::make_shared<const basalt::program::grammar::Vocab>(gram_bytes, gram_ends);
        rt.grammar_vocab = std::move(pv);
        auto sv = std::make_shared<basalt::program::ScriptVocab>();
        sv->build(*rt.grammar_vocab->vocab);
        rt.script_vocab = std::move(sv);

        auto* s = fixture->sessions[0];
        s->max_win = 3;
        s->max_lookup = 3;
        s->max_greedy_lookup = 16;
        s->copy_drafts_on = true;
        s->limit_from = limit_from;
        // Emit '"' at the first generated position (valid JSON string opener), then cycle tokens 2..9 ("a".."h").
        s->next_token = [](int64_t pos) -> int32_t {
            if (pos == 1) return 1;
            return 2 + (int32_t) ((pos - 2) % 8);
        };
        rt.policy.emplace(3);
        rt.bpolicy.emplace(3);
        rt.sfx.emplace(3, 64, 4096, 8);
        return fixture;
    };

    auto run_case = [&](bool batch_mode, const std::string& extra_args, int64_t limit_from = -1) {
        auto fixture = setup(batch_mode, limit_from);
        auto& rt = *fixture->runtime;
        const std::string prefix = batch_mode ? "BGEN 0 48 " : "GEN 48 ";
        {
            std::lock_guard<std::mutex> lock(rt.in_mu);
            rt.in_lines.push_back(prefix + extra_args + (extra_args.empty() ? "" : " ") + "10,10");
        }
        check(rt.dispatch() == Flow::next, "greedy lookup request dispatches cleanly");
        if (batch_mode) {
            int rounds = 0;
            while (rt.batch_running() && ++rounds <= 64)
                check(rt.next_batch_window(), "batch lookup rounds complete");
            check(!rt.batch_running(), "batch lookup slot finishes within bounded rounds");
        }
        check(fixture->sessions[0]->cells.size() >= 49, "greedy lookup request generated the full reply");
        return fixture->sessions[0]->max_seen_window;
    };

    for (const bool batch_mode : {false, true}) {
        check(run_case(batch_mode, "temperature=0") == 16,
              "greedy unconstrained lookup reaches max_greedy_lookup_window()");
        const int sampled_w = run_case(batch_mode, "temperature=0.6");
        check(sampled_w >= 2 && sampled_w <= 3,
              "sampled lookup stays within max_lookup_window()");
        const int script_w = run_case(batch_mode, "temperature=0 script_filter=ban-cjk");
        check(script_w >= 2 && script_w <= 3,
              "script-filtered lookup stays within max_lookup_window()");
        const int grammar_w = run_case(batch_mode, R"(temperature=0 grammar={"kind":"json_schema","schema":{"type":"string"}})");
        check(grammar_w >= 2 && grammar_w <= 3,
              "grammar-constrained lookup stays within max_lookup_window()");
        const int limited_w = run_case(batch_mode, "temperature=0", /*limit_from=*/1);
        check(limited_w >= 2 && limited_w <= 3,
              "window_limit() clamps wide greedy lookup back to max_window()");
    }
}
