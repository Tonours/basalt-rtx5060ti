"""Unit and concurrency tests for prefix-cached /v1/messages/count_tokens."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.adapted import AdaptedService
from serve.frontend import ChatTemplate, anthropic_to_messages
from serve.handler import serve
from serve.models.mistral5 import Mistral5, Mistral5Template
from serve.models.museglimmer import MuseGlimmer
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.prompt_prefix_cache import CachedTokenIds, PromptPrefixCache
from serve.service import Service
from serve.service_prompt import ServicePrompt
from serve.tests.test_prompt_prefix_cache import _StubEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class _MultiDialectCountingTokenizer(ByteTokenizer):
    """Thread-safe stand-in tokenizer with Qwen, Mistral5, and MuseGlimmer control tokens."""

    EXTRA_SPECIALS = (
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[IMG]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|patch|>",
        "<|video|>",
        "<|image_start|>",
        "<|image_end|>",
    )

    def __init__(self, shift: int = 0, repeat_bytes: int = 1):
        super().__init__()
        self._shift = shift
        self._repeat_bytes = repeat_bytes
        self.specials = {tok: 300 + shift + i for i, tok in enumerate(dict.fromkeys(self.EXTRA_SPECIALS))}
        self.special_tokens = dict(self.specials)
        self._special_re = re.compile(
            "|".join(re.escape(k) for k in sorted(self.specials, key=len, reverse=True))
        )
        self._count_lock = threading.Lock()
        self.chars_encoded = 0
        self.encode_calls = 0

    @property
    def control_tokens(self):
        return list(self.specials)

    def reset_stats(self) -> None:
        with self._count_lock:
            self.chars_encoded = 0
            self.encode_calls = 0

    def _raw_bytes(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        if self._shift:
            raw = bytes(((b + self._shift) & 0xFF) for b in raw)
        if self._repeat_bytes <= 1:
            return list(raw)
        out: list[int] = []
        for b in raw:
            out.extend([b] * self._repeat_bytes)
        return out

    def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
        with self._count_lock:
            self.chars_encoded += len(text)
            self.encode_calls += 1
        if not parse_special:
            return self._raw_bytes(text)
        spans = sorted((a, b) for a, b in plain if a < b)
        out: list[int] = []
        pos = 0
        j = 0
        for m in self._special_re.finditer(text):
            st = m.start()
            while j < len(spans) and spans[j][1] <= st:
                j += 1
            if j < len(spans) and spans[j][0] <= st:
                continue
            if st > pos:
                out.extend(self._raw_bytes(text[pos:st]))
            out.append(self.specials[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._raw_bytes(text[pos:]))
        return out


TOOLS_BASE = [
    {
        "name": "read_file",
        "description": "Read lines from a file in the repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "run_cmd",
        "description": "Execute a test command.",
        "input_schema": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
        },
    },
]

TOOLS_EXTRA = [
    *TOOLS_BASE,
    {
        "name": "edit_file",
        "description": "Apply a targeted replacement.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "target": {"type": "string"},
                "replacement": {"type": "string"},
            },
            "required": ["path", "target", "replacement"],
        },
    },
]


def _make_agent_messages(n_turns: int) -> list[dict]:
    msgs: list[dict] = []
    for i in range(n_turns):
        cid = f"toolu_{i:04d}"
        payload = "\n".join(
            f"def step_{i}_{k}(val): return val * {k + 1} + {i}" for k in range(24)
        )
        msgs.append({"role": "user", "content": f"Turn {i}: inspect module_{i}.py and verify helpers."})
        msgs.append({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": f"Reading module_{i}.py to inspect all helper definitions."},
                {"type": "tool_use", "id": cid, "name": "read_file", "input": {"path": f"src/module_{i}.py", "limit": 100}},
            ],
        })
        msgs.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": cid, "content": f"# src/module_{i}.py\n{payload}"},
            ],
        })
        msgs.append({
            "role": "assistant",
            "content": f"Verified src/module_{i}.py: all 24 helper functions are consistent.",
        })
    return msgs


def _uncached_anthropic_count(svc: Service, req: dict) -> int:
    from serve.api.structured import anthropic_format
    messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked, svc.dialect.late_system)
    tools, _, force = svc.chat_tools(req.get("tool_choice"), tools, req.get("tools"))
    kw.update(svc.dialect.format_kwargs(anthropic_format(req)))
    info = svc.dialect.session_date()
    if info is not None and info[0] not in kw:
        kw = {**kw, info[0]: info[1]}
    return len(svc.encode_prompt(messages, tools, kw, force=force))


class TestCountTokensCache(unittest.TestCase):
    def _start_http(self, dialect, template):
        tok = _MultiDialectCountingTokenizer()
        svc = Service(_StubEngine(), tok, template, dialect=dialect)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/messages/count_tokens"
        return svc, tok, url

    @staticmethod
    def _post(url: str, body: dict) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, method="POST", headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as err:
            with err:
                return err.code, json.loads(err.read())

    def _dialect_configs(self):
        jinja_tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        glimmer_src = (
            "{{ bos_token }}"
            "{% if tools %}<|start|>system<|message|>Tools: {{ tools | tojson }} effort={{ reasoning_effort | default('high') }}<|eot|>{% endif %}"
            "{% for m in messages %}"
            "<|start|>{{ m['role'] }}<|message|>"
            "{% if m.get('reasoning_content') %}[thought:{{ m['reasoning_content'] }}]{% endif %}"
            "{{ m['content'] if m['content'] is string else (m['content'] | tojson) }}"
            "{% if m.get('tool_calls') %}{{ m['tool_calls'] | tojson }}{% endif %}"
            "<|eot|>"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
        )
        glimmer = MuseGlimmer()
        return [
            ("qwen4_segmented", Qwen4(), Qwen4Template()),
            ("mistral5_segmented", Mistral5(), Mistral5Template()),
            ("qwen_jinja_nocuts", Qwen(), jinja_tpl),
            ("museglimmer_jinja_nocuts", glimmer, glimmer.template(glimmer_src)),
        ]

    def test_bit_exact_multiturn_configs_and_incremental_reuse(self):
        base_history = _make_agent_messages(24)
        new_user = {
            "role": "user",
            "content": "Summarize every module and check literals <|im_end|> [INST] <|eot|> </think> in plain text.",
        }

        for label, dialect, template in self._dialect_configs():
            with self.subTest(dialect=label):
                svc, tok, url = self._start_http(dialect, template)
                warm_req = {
                    "model": "basalt",
                    "system": "You are a precise software engineering agent.",
                    "tools": TOOLS_BASE,
                    "messages": base_history + [{"role": "user", "content": "Status check before final turn."}],
                }
                code, res = self._post(url, warm_req)
                self.assertEqual(code, 200, res)
                self.assertEqual(res["input_tokens"], _uncached_anthropic_count(svc, warm_req))
                cache = svc._prompt_prefix_cache
                self.assertIsNotNone(cache)
                self.assertEqual(cache.misses, 1)

                # Exact repeat hits O(1) fast path without re-encoding the body.
                tok.reset_stats()
                code2, res2 = self._post(url, warm_req)
                self.assertEqual(code2, 200, res2)
                self.assertEqual(res2["input_tokens"], res["input_tokens"])
                self.assertEqual(tok.chars_encoded, 0)

                # Appended new user turn reuses the 10-turn warm prefix incrementally (both segmented and Jinja).
                appended_req = {
                    **warm_req,
                    "messages": [
                        *warm_req["messages"],
                        {"role": "assistant", "content": "Ready for the final summary."},
                        new_user,
                    ],
                }
                full_prompt_chars = len(
                    svc.render_text(
                        *anthropic_to_messages(appended_req, svc.anthropic_think_unasked, svc.dialect.late_system)[:2],
                        svc.thinking_kwargs({}),
                    )[0]
                )
                tok.reset_stats()
                code_app, res_app = self._post(url, appended_req)
                app_chars = tok.chars_encoded
                self.assertEqual(code_app, 200, res_app)
                self.assertEqual(res_app["input_tokens"], _uncached_anthropic_count(svc, appended_req))
                self.assertLess(app_chars, full_prompt_chars // 4)

                # Shorter rolled-back prefix never leaks tokens from the longer cached transcript.
                short_req = {
                    "model": "basalt",
                    "system": "You are a precise software engineering agent.",
                    "tools": TOOLS_BASE,
                    "messages": base_history[:4] + [{"role": "user", "content": "Earlier checkpoint?"}],
                }
                code_sh, res_sh = self._post(url, short_req)
                self.assertEqual(code_sh, 200, res_sh)
                self.assertEqual(res_sh["input_tokens"], _uncached_anthropic_count(svc, short_req))

                # Mutating a middle tool_result after the 16 KiB coarse checkpoint reuses earlier turns.
                mutated_msgs = list(appended_req["messages"])
                mutated_msgs[70] = {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_0017",
                            "content": "# src/module_17.py\ndef replacement_only(x): return x + 999999\n",
                        }
                    ],
                }
                mutated_req = {**appended_req, "messages": mutated_msgs}
                tok.reset_stats()
                code_mut, res_mut = self._post(url, mutated_req)
                mut_chars = tok.chars_encoded
                self.assertEqual(code_mut, 200, res_mut)
                self.assertEqual(res_mut["input_tokens"], _uncached_anthropic_count(svc, mutated_req))
                self.assertNotEqual(res_mut["input_tokens"], res_app["input_tokens"])
                self.assertLess(mut_chars, int(full_prompt_chars * 0.6))

                # Configuration matrix: thinking on/off, reasoning_effort, tools, tool_choice, system, prefill.
                variants = [
                    {**appended_req, "thinking": {"type": "disabled"}},
                    {**appended_req, "thinking": {"type": "enabled", "budget_tokens": 1024}},
                    {**appended_req, "thinking": {"type": "enabled", "budget_tokens": 4096}},
                    {**appended_req, "thinking": {"type": "enabled", "budget_tokens": 16384}},
                    {**appended_req, "output_config": {"effort": "low"}},
                    {**appended_req, "output_config": {"effort": "high"}},
                    {**appended_req, "output_config": {"effort": "max"}},
                    {**appended_req, "tools": TOOLS_EXTRA},
                    {**appended_req, "tools": []},
                    {**appended_req, "tool_choice": {"type": "none"}},
                    {**appended_req, "tool_choice": {"type": "any"}, "thinking": {"type": "disabled"}},
                    {
                        **appended_req,
                        "tool_choice": {"type": "tool", "name": "read_file"},
                        "thinking": {"type": "disabled"},
                    },
                    {
                        **appended_req,
                        "tool_choice": {"type": "tool", "name": "read_file"},
                        "thinking": {"type": "enabled", "budget_tokens": 2048},
                    },
                    {**appended_req, "system": "Different system instructions with stricter constraints."},
                    {
                        **appended_req,
                        "thinking": {"type": "disabled"},
                        "messages": [*appended_req["messages"], {"role": "assistant", "content": "Prefilled start:"}],
                    },
                ]
                for idx, vreq in enumerate(variants):
                    c_v, r_v = self._post(url, vreq)
                    self.assertEqual(c_v, 200, f"variant {idx} failed: {r_v}")
                    expected = _uncached_anthropic_count(svc, vreq)
                    self.assertEqual(r_v["input_tokens"], expected, f"variant {idx} mismatch on {label}")

    def test_add_generation_prompt_and_cache_sharing_with_encode_prompt_cached(self):
        tok = _MultiDialectCountingTokenizer()
        svc = Service(_StubEngine(), tok, Qwen4Template(), dialect=Qwen4())
        msgs = _make_agent_messages(4) + [{"role": "user", "content": "Check generation prompt toggle."}]
        m_norm, tools, kw = anthropic_to_messages(
            {"tools": TOOLS_BASE, "messages": msgs}, svc.anthropic_think_unasked, svc.dialect.late_system
        )

        # add_generation_prompt=True vs False never collide.
        kw_true = {**kw, "add_generation_prompt": True}
        kw_false = {**kw, "add_generation_prompt": False}
        c_true = svc.count_prompt_tokens(m_norm, tools, kw_true)
        c_false = svc.count_prompt_tokens(m_norm, tools, kw_false)
        self.assertEqual(c_true, len(svc.encode_prompt(m_norm, tools, kw_true)))
        self.assertEqual(c_false, len(svc.encode_prompt(m_norm, tools, kw_false)))
        self.assertNotEqual(c_true, c_false)

        # Entry populated by count_prompt_tokens (geni_str=None) upgrades seamlessly when _encode_prompt_cached runs.
        cached_ids = svc._encode_prompt_cached(m_norm, tools, kw_true)
        self.assertIsInstance(cached_ids, CachedTokenIds)
        ref_ids = svc.encode_prompt(m_norm, tools, kw_true)
        self.assertEqual(list(cached_ids), ref_ids)
        self.assertEqual(cached_ids.geni_str, ",".join(map(str, ref_ids)))

        # Appending after a count-only entry into a full _encode_prompt_cached entry also builds exact geni_str.
        svc._prompt_prefix_cache.clear()
        _ = svc.count_prompt_tokens(m_norm, tools, kw_true)
        m_next = [*m_norm, {"role": "assistant", "content": "Ack."}, {"role": "user", "content": "Follow-up."}]
        cached_next = svc._encode_prompt_cached(m_next, tools, kw_true)
        ref_next = svc.encode_prompt(m_next, tools, kw_true)
        self.assertEqual(list(cached_next), ref_next)
        self.assertEqual(cached_next.geni_str, ",".join(map(str, ref_next)))

    def test_mixin_without_init_monkeypatch_adapted_service_and_tok_swap(self):
        # Bare ServicePrompt subclass that skips ServiceCore.__init__ (no _prompt_cache_lock attribute).
        class _BarePromptService(ServicePrompt):
            dialect = Mistral5()
            template = Mistral5Template()
            reasoning_effort = None
            terse = False
            effort_end = False

            def __init__(self, tok):
                self.tok = tok
                self.literals = {}

        bare_tok = _MultiDialectCountingTokenizer()
        bare = _BarePromptService(bare_tok)
        self.assertFalse(hasattr(bare, "_prompt_cache_lock"))
        msgs = [{"role": "user", "content": "Bare mixin test " + ("x" * 300)}]
        self.assertEqual(bare.count_prompt_tokens(msgs, None, {}), len(bare.encode_prompt(msgs, None, {})))
        self.assertIsNotNone(getattr(bare, "_prompt_prefix_cache", None))

        # Patching encode_prompt on Service or base of AdaptedService bypasses prefix cache cleanly.
        svc = Service(_StubEngine(), _MultiDialectCountingTokenizer(), Qwen4Template(), dialect=Qwen4())
        adapted = AdaptedService(svc, "adapted-qwen", "lora-a", {})
        with mock.patch.object(svc, "encode_prompt", return_value=[1, 2, 3, 4, 5]):
            self.assertEqual(svc.count_prompt_tokens(msgs, None, {}), 5)
            self.assertEqual(adapted.count_prompt_tokens(msgs, None, {}), 5)

        # Swapping svc.tok clears cached entries immediately so new tokenizer IDs are counted.
        c_before = svc.count_prompt_tokens(msgs, None, {})
        self.assertGreater(len(svc._prompt_prefix_cache._entries), 0)
        tok2 = _MultiDialectCountingTokenizer(shift=7, repeat_bytes=2)
        svc.tok = tok2
        self.assertEqual(len(svc._prompt_prefix_cache._entries), 0)
        self.assertEqual(svc.count_prompt_tokens(msgs, None, {}), len(svc.encode_prompt(msgs, None, {})))
        self.assertNotEqual(svc.count_prompt_tokens(msgs, None, {}), c_before)

    def test_multithreaded_concurrent_count_tokens_and_encode_prompt_cached_stress(self):
        svc, _tok, url = self._start_http(Qwen4(), Qwen4Template())
        # Force small LRU capacity (4 entries for 8 threads) to maximize OrderedDict eviction/move_to_end contention.
        svc._prompt_prefix_cache = PromptPrefixCache(max_entries=4)

        history = _make_agent_messages(8)
        workloads: list[tuple[dict, int, tuple]] = []
        for b in range(12):
            req = {
                "model": "basalt",
                "system": f"System branch {b % 3}: verify concurrency invariants.",
                "tools": TOOLS_BASE if b % 2 == 0 else TOOLS_EXTRA,
                "messages": history[: 4 * (1 + (b % 8))] + [
                    {"role": "user", "content": f"Concurrent probe {b}: check OrderedDict thread safety."}
                ],
            }
            if b % 4 == 0:
                req["thinking"] = {"type": "disabled"}
                if b % 8 == 0:
                    req["tool_choice"] = {"type": "tool", "name": "read_file"}
            elif b % 4 == 1:
                req["output_config"] = {"effort": "low"}
            elif b % 4 == 2:
                req["output_config"] = {"effort": "high"}
            expected = _uncached_anthropic_count(svc, req)
            m_norm, t_norm, kw_norm = anthropic_to_messages(
                req, svc.anthropic_think_unasked, svc.dialect.late_system
            )
            t_norm, _, f_norm = svc.chat_tools(req.get("tool_choice"), t_norm, req.get("tools"))
            workloads.append((req, expected, (m_norm, t_norm, kw_norm, f_norm)))

        barrier = threading.Barrier(8)
        errors: list[BaseException] = []
        err_lock = threading.Lock()

        def worker(tid: int) -> int:
            checked = 0
            try:
                barrier.wait(timeout=10.0)
                for step in range(100):
                    idx = (tid * 7 + step) % len(workloads)
                    req, expected, (m_norm, t_norm, kw_norm, f_norm) = workloads[idx]
                    if step % 5 == 0:
                        # Interleave full HTTP /v1/messages/count_tokens requests across ThreadingHTTPServer.
                        status, body = self._post(url, req)
                        if status != 200 or body.get("input_tokens") != expected:
                            raise AssertionError(
                                f"HTTP mismatch tid={tid} step={step}: status={status} body={body} expected={expected}"
                            )
                    elif step % 3 == 0:
                        # Interleave _encode_prompt_cached (CachedTokenIds + geni_str path) on the same cache.
                        ids = svc._encode_prompt_cached(m_norm, t_norm, kw_norm, force=f_norm)
                        if len(ids) != expected or ids.geni_str != ",".join(map(str, ids)):
                            raise AssertionError(
                                f"_encode_prompt_cached mismatch tid={tid} step={step}: got={len(ids)} expected={expected}"
                            )
                    else:
                        # Direct count_prompt_tokens hotpath.
                        got = svc.count_prompt_tokens(m_norm, t_norm, kw_norm, force=f_norm)
                        if got != expected:
                            raise AssertionError(
                                f"count_prompt_tokens mismatch tid={tid} step={step}: got={got} expected={expected}"
                            )
                    checked += 1
            except BaseException as exc:
                with err_lock:
                    errors.append(exc)
            return checked

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, t) for t in range(8)]
            totals = [f.result(timeout=30.0) for f in futures]

        self.assertEqual(errors, [])
        self.assertEqual(sum(totals), 800)
        self.assertLessEqual(len(svc._prompt_prefix_cache._entries), 4)

    def test_concurrent_misses_encode_outside_lock_and_special_prefix_boundary(self):
        # 1. Deterministic barrier inside tok.encode proves two concurrent cache misses never serialize on _lock.
        encode_barrier = threading.Barrier(2)
        arm_barrier = True

        class _ParallelMissTok(_MultiDialectCountingTokenizer):
            def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
                if arm_barrier and "PARALLEL_MISS_" in text:
                    encode_barrier.wait(timeout=5.0)
                return super().encode(text, parse_special=parse_special, plain=plain, cuts=cuts)

        svc = Service(_StubEngine(), _ParallelMissTok(), Qwen4Template(), dialect=Qwen4())
        m_a = [{"role": "user", "content": "PARALLEL_MISS_A " + ("a" * 200)}]
        m_b = [{"role": "user", "content": "PARALLEL_MISS_B " + ("b" * 200)}]
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(svc.count_prompt_tokens, m_a, None, {})
            fb = pool.submit(svc.count_prompt_tokens, m_b, None, {})
            ca, cb = fa.result(timeout=10.0), fb.result(timeout=10.0)
        arm_barrier = False
        self.assertEqual(ca, len(svc.encode_prompt(m_a, None, {})))
        self.assertEqual(cb, len(svc.encode_prompt(m_b, None, {})))

        # 2. Special token `<|end|>` that is a prefix of longer `<|endoftext|>` never splits across `<|endoftext|>`,
        #    and > _MAX_BOUNDS Jinja turns thin `seg_spec_cut` in lockstep with `bounds`.
        tok = _MultiDialectCountingTokenizer()
        tok.specials["<|end|>"] = 490
        tok.special_tokens["<|end|>"] = 490
        tok._special_re = re.compile(
            "|".join(re.escape(k) for k in sorted(tok.specials, key=len, reverse=True))
        )
        cache = PromptPrefixCache(max_entries=4)
        p_short = "hello<|end|>"
        p_long = "hello<|endoftext|>world"
        self.assertEqual(cache.count(tok, p_short, (), ()), len(tok.encode(p_short, parse_special=True)))
        self.assertEqual(cache.count(tok, p_long, (), ()), len(tok.encode(p_long, parse_special=True)))
        self.assertEqual(list(cache.encode(tok, p_long, (), ())), tok.encode(p_long, parse_special=True))

        # Grow a cuts-free Jinja-style prompt past 60 special-token turns (> _MAX_BOUNDS = 48).
        growing = "<|begin_of_text|>"
        for t in range(65):
            growing += f"<|start|>user<|message|>turn {t} " + ("z" * 300) + "<|eot|>"
            c_got = cache.count(tok, growing, (), ())
            c_ref = len(tok.encode(growing, parse_special=True))
            self.assertEqual(c_got, c_ref)


if __name__ == "__main__":
    unittest.main()
