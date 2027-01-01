"""Pass 1 answer-room auto behavior: single-pass completion under budget, disabled-thinking opt-out, and burst coalescing."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.models.mistral5 import Mistral5, Mistral5Template
from serve.models.museglimmer import END_TEXT, EOM, EOT, MESSAGE, START, MuseGlimmer
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
QWEN_TEMPLATE = ROOT / "serve/chat_template.jinja"
GLIMMER_TEMPLATE = (ROOT / "serve/tests/fixtures/museglimmer_chat_template.jinja").read_text(encoding="utf-8")


class _QwenThinkTok(ByteTokenizer):
    """ByteTokenizer with <think>, </think>, <|im_start|>, <|im_end|> as single control token IDs."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class _MistralThinkTok(ByteTokenizer):
    """ByteTokenizer with Mistral 5 control tokens as single IDs."""

    SPECIALS = ByteTokenizer.SPECIALS + ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"]


class _GlimmerTok(ByteTokenizer):
    """ByteTokenizer with Muse Glimmer framing tokens as single IDs."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<|begin_of_text|>", START, MESSAGE, EOM, EOT, END_TEXT]


class _SoftScriptEngine(MockEngine):
    """Text-prompt engine supporting `stop_soon`, recording every `generate()` call and when `stop_soon` fired."""

    takes_text = True

    def __init__(self, tok, pass1_tokens: list[int], pass2_tokens: list[int] | None = None,
                 *, bursts: list[list[int]] | None = None, max_context: int = 8192):
        super().__init__(tok, "x", max_context=max_context)
        self.pass1_tokens = list(pass1_tokens)
        self.pass2_tokens = list(pass2_tokens or [])
        self.bursts = bursts
        self.calls: list[dict] = []
        self.stop_fired_at: list[int] = []
        self._local = threading.local()

    def has_buffered_token(self) -> bool:
        return bool(getattr(self._local, "more", False))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        if isinstance(ids, PromptText):
            raw = ids.ids()
            n = len(raw)
            if ids.clip:
                max_new = min(max_new, self.max_context - CTX_SLACK - n)
            ids.set_counted(n, max_new, ctx=self.max_context)
            yield None
            ids = raw
        call_no = len(self.calls)
        rec = {"prompt": list(ids), "cap": max_new, "emitted": 0}
        self.calls.append(rec)
        seq = self.pass1_tokens if call_no == 0 else self.pass2_tokens
        toks = seq[:max_new]
        groups = self.bursts if (call_no == 0 and self.bursts is not None) else [[t] for t in toks]
        stopped_soft = False
        try:
            for grp in groups:
                for i, t in enumerate(grp):
                    if rec["emitted"] >= max_new or cancel.is_set():
                        return
                    self._local.more = (i + 1 < len(grp)) and (rec["emitted"] + 1 < max_new)
                    rec["emitted"] += 1
                    yield t
                    if stop_soon is not None and stop_soon.is_set():
                        self.stop_fired_at.append(rec["emitted"])
                        stopped_soft = True
                        return
        finally:
            self._local.more = False
            finish = "cancel" if stopped_soft or cancel.is_set() else (
                "length" if rec["emitted"] >= max_new else "stop"
            )
            self.last = {
                "generated": rec["emitted"],
                "prompt_tokens": len(ids),
                "prompt_ms": 1.0,
                "decode_ms": 1.0,
                "finish": finish,
                "reused": 0,
            }


class _HardScriptEngine(MockEngine):
    """Engine stub without `stop_soon` (`soft_stops=False`)."""

    takes_text = True

    def __init__(self, tok, pass1_tokens: list[int], pass2_tokens: list[int] | None = None,
                 *, max_context: int = 8192):
        super().__init__(tok, "x", max_context=max_context)
        self.pass1_tokens = list(pass1_tokens)
        self.pass2_tokens = list(pass2_tokens or [])
        self.calls: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        if isinstance(ids, PromptText):
            raw = ids.ids()
            n = len(raw)
            if ids.clip:
                max_new = min(max_new, self.max_context - CTX_SLACK - n)
            ids.set_counted(n, max_new, ctx=self.max_context)
            yield None
            ids = raw
        call_no = len(self.calls)
        rec = {"prompt": list(ids), "cap": max_new, "emitted": 0}
        self.calls.append(rec)
        seq = (self.pass1_tokens if call_no == 0 else self.pass2_tokens)[:max_new]
        for t in seq:
            if cancel.is_set():
                return
            rec["emitted"] += 1
            yield t
        self.last = {
            "generated": rec["emitted"],
            "prompt_tokens": len(ids),
            "prompt_ms": 1.0,
            "decode_ms": 1.0,
            "finish": "length" if rec["emitted"] >= max_new else "stop",
            "reused": 0,
        }


class TestPass1AnswerRoom(unittest.TestCase):
    def _collect(self, svc: Service, ids, thinking: bool, max_new: int, sampling: dict | None = None):
        reasoning, content, events = [], [], []
        done = None
        for kind, val in svc.run(ids, thinking, None, max_new, sampling or {}, threading.Event()):
            if kind == "event":
                events.append(val)
                if val.kind == "reasoning":
                    reasoning.append(val.text)
                elif val.kind == "content":
                    content.append(val.text)
            elif kind == "done":
                done = val
        return "".join(reasoning), "".join(content), events, done

    def test_zero_thinking_plus_150_content_completes_in_one_pass(self):
        # Mistral 5 starts in "content" and opens [THINK] only if it decides to think.
        # With fit_max_tokens=False -> ids.clip=False, max_new=192, answer_room="auto" (budget=96):
        # 0 thinking tokens + 150 content tokens must complete in 1 generate() call, not 2.
        tok = _MistralThinkTok()
        answer_text = ("A" * 150)
        seq = tok.encode(answer_text + "</s>", parse_special=True)
        eng = _SoftScriptEngine(tok, seq)
        svc = Service(eng, tok, Mistral5Template(), dialect=Mistral5(), fit_max_tokens=False)
        self.assertEqual(svc.answer_room, "auto")

        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        self.assertIsInstance(ids, PromptText)
        self.assertFalse(ids.clip)
        self.assertTrue(thinking)
        self.assertEqual(max_new, 192)

        reasoning, content, _, done = self._collect(svc, ids, thinking, max_new)
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0]["cap"], 192)
        self.assertEqual(eng.stop_fired_at, [])
        self.assertEqual(reasoning, "")
        self.assertEqual(content, answer_text)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["completion_tokens"], 151)

        # Also verify Qwen when 0 thinking tokens precede </think> + 150 content tokens.
        qtok = _QwenThinkTok()
        q_answer = "B" * 150
        q_seq = qtok.encode("</think>" + q_answer + "<|im_end|>", parse_special=True)
        q_eng = _SoftScriptEngine(qtok, q_seq)
        q_svc = Service(q_eng, qtok, ChatTemplate.from_file(QWEN_TEMPLATE), dialect=Qwen(), fit_max_tokens=False)
        q_svc.reasoning_wrap_up_mode = "bare"  # wrap_up_cost=0 -> budget=96
        q_ids, q_thinking, q_max = q_svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        self.assertFalse(q_ids.clip)
        q_reasoning, q_content, _, q_done = self._collect(q_svc, q_ids, q_thinking, q_max)
        self.assertEqual(len(q_eng.calls), 1)
        self.assertEqual(q_eng.calls[0]["cap"], 192)
        self.assertEqual(q_reasoning, "")
        self.assertEqual(q_content, q_answer)
        self.assertEqual(q_done["finish"], "stop")

    def test_short_thinking_under_budget_plus_120_content_completes_in_one_pass(self):
        # 30 thinking tokens (< budget=96) + </think> + 120 content tokens -> 1 generate() call, bit-exact.
        tok = _QwenThinkTok()
        thought_text = "t" * 30
        answer_text = "c" * 120
        seq = tok.encode(thought_text + "</think>\n\n" + answer_text + "<|im_end|>", parse_special=True)
        eng = _SoftScriptEngine(tok, seq)
        svc = Service(eng, tok, ChatTemplate.from_file(QWEN_TEMPLATE), dialect=Qwen(), fit_max_tokens=False)
        svc.reasoning_wrap_up_mode = "bare"  # budget = 96

        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        self.assertFalse(ids.clip)
        self.assertEqual(svc.answer_budget({}, 192, None), 96)

        reasoning, content, _, done = self._collect(svc, ids, thinking, max_new)
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0]["cap"], 192)
        self.assertEqual(eng.stop_fired_at, [])
        self.assertEqual(reasoning, thought_text)
        self.assertEqual(content, answer_text)
        self.assertEqual(done["finish"], "stop")

        # Same on Mistral 5 ([THINK] + 29 bytes = 30 reasoning-state tokens < 96, [/THINK] + 120 content bytes).
        mtok = _MistralThinkTok()
        m_thought = "m" * 29
        m_answer = "a" * 120
        m_seq = mtok.encode("[THINK]" + m_thought + "[/THINK]" + m_answer + "</s>", parse_special=True)
        m_eng = _SoftScriptEngine(mtok, m_seq)
        m_svc = Service(m_eng, mtok, Mistral5Template(), dialect=Mistral5(), fit_max_tokens=False)
        m_ids, m_thinking, m_max = m_svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        self.assertFalse(m_ids.clip)
        m_reasoning, m_content, _, m_done = self._collect(m_svc, m_ids, m_thinking, m_max)
        self.assertEqual(len(m_eng.calls), 1)
        self.assertEqual(m_reasoning, m_thought)
        self.assertEqual(m_content, m_answer)
        self.assertEqual(m_done["finish"], "stop")

    def test_continuous_thinking_hitting_budget_fires_stop_soon_and_runs_pass2(self):
        # Continuous thinking hitting budget=96 -> stop_soon fires on token 96, closes thinking, and runs Pass 2.
        tok = _QwenThinkTok()
        continuous_thought = tok.encode("r" * 180)
        answer_text = "Final answer within reserve."
        pass2 = tok.encode(answer_text + "<|im_end|>", parse_special=True)
        eng = _SoftScriptEngine(tok, continuous_thought, pass2)
        svc = Service(eng, tok, ChatTemplate.from_file(QWEN_TEMPLATE), dialect=Qwen(), fit_max_tokens=False)
        svc.reasoning_wrap_up_mode = "bare"  # wrap_up_cost=0 -> budget=96

        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        self.assertFalse(ids.clip)
        self.assertEqual(svc.answer_budget({}, 192, None), 96)

        reasoning, content, _, done = self._collect(svc, ids, thinking, max_new)
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[0]["cap"], 192)
        self.assertEqual(eng.stop_fired_at, [96])
        self.assertEqual(reasoning, ("r" * 96) + "\n")
        self.assertEqual(content, answer_text)
        self.assertEqual(done["finish"], "stop")
        # Pass 2 prompt extends Pass 1 prompt + 96 thinking tokens + bare close (\n</think>\n\n).
        close_ids = tok.encode(svc.dialect.reasoning_close, parse_special=True)
        self.assertEqual(eng.calls[1]["prompt"], eng.calls[0]["prompt"] + continuous_thought[:96] + close_ids)
        self.assertEqual(eng.calls[1]["cap"], 192 - 96 - len(close_ids))

    def test_disabled_thinking_returns_none_answer_budget_across_dialects(self):
        # Qwen4, Qwen, Muse Glimmer, and Mistral 5 with thinking disabled or effort in ("none", "minimal")
        # must return None from answer_budget under answer_room="auto".
        q4_tok = ByteTokenizer()
        q4_svc = Service(MockEngine(q4_tok, "ok", max_context=4096), q4_tok, Qwen4().template(""), dialect=Qwen4())
        gl_tok = _GlimmerTok()
        gl_svc = Service(MockEngine(gl_tok, "ok", max_context=4096), gl_tok,
                         MuseGlimmer().template(GLIMMER_TEMPLATE), dialect=MuseGlimmer())
        m5_tok = _MistralThinkTok()
        m5_svc = Service(MockEngine(m5_tok, "ok", max_context=4096), m5_tok, Mistral5Template(), dialect=Mistral5())

        disabled_reqs = (
            {"enable_thinking": False},
            {"chat_template_kwargs": {"enable_thinking": False}},
            {"chat_template_kwargs": {"thinking": False}},
            {"reasoning_effort": "none"},
            {"reasoning_effort": "minimal"},
            {"reasoning_effort": "off"},
            {"chat_template_kwargs": {"reasoning_effort": "none"}},
            {"chat_template_kwargs": {"reasoning_effort": "minimal"}},
            {"reasoning": {"effort": "none"}},
            {"reasoning": {"effort": "minimal"}},
            {"reasoning": {"enabled": False}},
            {"thinking": {"type": "disabled"}},
            {"output_config": {"effort": "none"}},
            {"output_config": {"effort": "minimal"}},
        )
        for svc in (q4_svc, gl_svc, m5_svc):
            self.assertEqual(svc.answer_room, "auto")
            self.assertIsNone(svc.answer_budget({}, 192, None, thinking=False))
            for req in disabled_reqs:
                with self.subTest(dialect=svc.dialect.name, req=req):
                    self.assertIsNone(svc.answer_budget(req, 192, None))

        # Qwen4 chat_template_kwargs.thinking=True overrides chat_template_kwargs.enable_thinking=False.
        self.assertIsNotNone(q4_svc.answer_budget(
            {"chat_template_kwargs": {"thinking": True, "enable_thinking": False}}, 192, None))

        # Server default reasoning_effort in ("none", "minimal") also skips auto answer_room unless overridden.
        for default_eff in ("none", "minimal"):
            gl_svc.reasoning_effort = default_eff
            self.assertIsNone(gl_svc.answer_budget({}, 192, None))
            self.assertIsNotNone(gl_svc.answer_budget({"reasoning_effort": "high"}, 192, None))
            self.assertEqual(gl_svc.answer_budget({"reasoning_budget_tokens": 50}, 1024, 50), 50)
        gl_svc.reasoning_effort = None

        # Explicit integer --answer-room N still applies when configured.
        gl_svc.answer_room = 64
        self.assertIsNotNone(gl_svc.answer_budget({"enable_thinking": False}, 192, None))
        gl_svc.answer_room = "auto"

        # End-to-end on Muse Glimmer (none_effort=True -> prepare() keeps thinking=True):
        # with enable_thinking=False or reasoning_effort="minimal", no artificial thinking budget is synthesized.
        body_text = "x" * 150
        gl_seq = gl_tok.encode(" to=self" + MESSAGE + EOM + START + "assistant to=user" + MESSAGE + body_text + EOT,
                               parse_special=True)
        for req_fields in ({"enable_thinking": False}, {"reasoning_effort": "none"}, {"reasoning_effort": "minimal"}):
            with self.subTest(glimmer_run=req_fields):
                gl_eng = _SoftScriptEngine(gl_tok, gl_seq)
                svc_run = Service(gl_eng, gl_tok, MuseGlimmer().template(GLIMMER_TEMPLATE),
                                  dialect=MuseGlimmer(), fit_max_tokens=False)
                _, _, kw = svc_run.dialect.openai_to_messages(
                    {"messages": [{"role": "user", "content": "hi"}], **req_fields}
                )
                ids, thinking, max_new = svc_run.prepare(
                    [{"role": "user", "content": "hi"}], None, {"current_date": "2026-01-02", **kw}, 192
                )
                self.assertTrue(thinking)  # MuseGlimmer.none_effort keeps block parsing active
                reasoning, content, _, done = self._collect(svc_run, ids, thinking, max_new, sampling=req_fields)
                self.assertEqual(len(gl_eng.calls), 1)
                self.assertEqual(gl_eng.calls[0]["cap"], 192)
                self.assertEqual(reasoning, "")
                self.assertEqual(content, body_text)
                self.assertEqual(done["finish"], "stop")

    def test_soft_stops_false_engine_stub_still_caps_pass1_at_budget(self):
        tok = _QwenThinkTok()
        thought_text = "t" * 30
        answer_text = "c" * 120
        full_seq = tok.encode(thought_text + "</think>\n\n" + answer_text + "<|im_end|>", parse_special=True)
        # On a hard engine without `stop_soon`, Pass 1 is capped at budget=96 and Pass 2 resumes from token 96.
        eng = _HardScriptEngine(tok, full_seq, full_seq[96:])
        svc = Service(eng, tok, ChatTemplate.from_file(QWEN_TEMPLATE), dialect=Qwen(), fit_max_tokens=False)
        svc.reasoning_wrap_up_mode = "bare"  # budget = 96

        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        self.assertFalse(ids.clip)
        reasoning, content, _, done = self._collect(svc, ids, thinking, max_new)
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[0]["cap"], 96)
        self.assertEqual(eng.calls[1]["cap"], 96)
        self.assertEqual(reasoning, thought_text)
        self.assertEqual(content, answer_text)
        self.assertEqual(done["finish"], "stop")

    def test_burst_coalescing_under_auto_budget_and_exact_stop_soon_at_budget(self):
        # 1) Reasoning burst well below budget + content burst after </think> both coalesce under answer_room="auto".
        tok = _MistralThinkTok()
        thought_text = "Step one reasoning burst"  # 24 bytes (< budget 96)
        answer_text = "Fast coalesced final answer text!" * 3  # 99 bytes
        t_open = tok.encode("[THINK]", parse_special=True)
        t_thought = tok.encode(thought_text)
        t_close = tok.encode("[/THINK]", parse_special=True)
        t_answer = tok.encode(answer_text)
        t_eos = tok.encode("</s>", parse_special=True)
        full = t_open + t_thought + t_close + t_answer + t_eos

        burst_eng = _SoftScriptEngine(tok, full, bursts=[t_open + t_thought, t_close + t_answer + t_eos])
        burst_svc = Service(burst_eng, tok, Mistral5Template(), dialect=Mistral5(), fit_max_tokens=False)
        feeds: list[str] = []
        orig_parser = burst_svc.dialect.parser

        def tracked_parser(*a, **kw):
            p = orig_parser(*a, **kw)
            orig_feed = p.feed

            def feed(piece, *fa, **fkw):
                feeds.append(piece)
                return orig_feed(piece, *fa, **fkw)

            p.feed = feed
            return p

        burst_svc.dialect.parser = tracked_parser
        ids, thinking, max_new = burst_svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        r_burst, c_burst, evs_burst, done_burst = self._collect(burst_svc, ids, thinking, max_new)

        single_eng = _SoftScriptEngine(tok, full)
        single_svc = Service(single_eng, tok, Mistral5Template(), dialect=Mistral5(), fit_max_tokens=False)
        s_ids, s_thinking, s_max = single_svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        r_single, c_single, _, done_single = self._collect(single_svc, s_ids, s_thinking, s_max)

        self.assertEqual(len(burst_eng.calls), 1)
        self.assertEqual((r_burst, c_burst, done_burst["finish"]), (r_single, c_single, done_single["finish"]))
        self.assertEqual(r_burst, thought_text)
        self.assertEqual(c_burst, answer_text)
        # Coalesced: far fewer parser.feed calls than the 126 tokens in the reply, and 1 event per channel.
        self.assertLessEqual(len(feeds), 6)
        self.assertEqual([(e.kind, e.text) for e in evs_burst],
                         [("reasoning", thought_text), ("content", answer_text)])

        # 2) A reasoning burst that crosses budget=96 must NOT delay stop_soon past thought == 96.
        # [THINK] counts as thought=1, then 95 reasoning bytes reach thought=96 (96th emitted token).
        pre_burst = t_open + tok.encode("p" * 59)       # 60 tokens -> thought reaches 60
        crossing_burst = tok.encode("q" * 60)           # crosses thought=96 at index 35 (total emitted = 96)
        pass2_ans = tok.encode("Wrapped answer.</s>", parse_special=True)
        cross_eng = _SoftScriptEngine(tok, pre_burst + crossing_burst, pass2_ans,
                                      bursts=[pre_burst, crossing_burst])
        cross_svc = Service(cross_eng, tok, Mistral5Template(), dialect=Mistral5(), fit_max_tokens=False)
        c_ids, c_thinking, c_max = cross_svc.prepare([{"role": "user", "content": "hi"}], None, {}, 192)
        r_cross, c_cross, _, done_cross = self._collect(cross_svc, c_ids, c_thinking, c_max)

        self.assertEqual(cross_eng.stop_fired_at, [96])
        self.assertEqual(len(cross_eng.calls), 2)
        self.assertEqual(r_cross, ("p" * 59) + ("q" * 36))
        self.assertEqual(c_cross, "Wrapped answer.")
        self.assertEqual(done_cross["finish"], "stop")


if __name__ == "__main__":
    unittest.main()
