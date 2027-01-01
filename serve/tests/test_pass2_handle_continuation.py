"""Pass-2+ continuations of PromptText reuse the engine's held prompt handle without calling PromptText.ids()."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.prompt import CTX_SLACK, PromptContinuation, PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096

# Fake engine speaking the real PROMPT / PFREE / PMATCH / GEN / BGEN #<handle>[+<ids>] protocol in both
# batched (batch_slots=2 continuous=1) and solo (batch_slots=0) modes.
FAKE_HANDLE_ENGINE = r'''import os, queue, sys, threading

args = sys.argv[1:]
mode = args[0]          # "batch" or "solo"
cmd_log = args[1]
scenario = args[2]      # "budget" | "loop" | "multipass" | "markup" | "error_pass1" | "error_pass2" | "slow_pass1"
ctx = int(args[3])

_out_lock = threading.Lock()
def say(line):
    with _out_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

def log(line):
    with open(cmd_log, "a", encoding="utf-8") as f:
        f.write(line + "\n")

SPECIALS = [
    "<|im_start|>", "<|im_end|>", "<|endoftext|>",
    "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>",
]

def encode(text):
    out, i = [], 0
    while i < len(text):
        for k, sp in enumerate(SPECIALS):
            if text.startswith(sp, i):
                out.append(256 + k)
                i += len(sp)
                break
        else:
            out.extend(text[i].encode("utf-8"))
            i += 1
    return out

def decode(ids):
    parts = []
    for t in ids:
        if 256 <= t < 256 + len(SPECIALS):
            parts.append(SPECIALS[t - 256])
        else:
            parts.append(bytes([t & 0xFF]).decode("utf-8", "replace"))
    return "".join(parts)

prompts = {}
hseq = 0
lines = queue.Queue()
stop_ev = threading.Event()
held_slot = {}

def reader():
    global hseq
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        line = raw.decode("utf-8", "replace").strip()
        if line == "STOP":
            log("STOP")
            stop_ev.set()
            continue
        if line.startswith("PROMPT "):
            nbytes = int(line.split()[1])
            body = rd.read(nbytes).decode("utf-8", "replace")
            hseq += 1
            pids = encode(body)
            prompts[hseq] = pids
            log(f"PROMPT {hseq} {len(pids)}")
            say(f"PROMPT {hseq} {len(pids)}")
            continue
        if line.startswith("PROMPTI"):
            log(line)
            w = line.split()
            hseq += 1
            pids = [int(x) for x in w[-1].split(",")] if len(w) > 1 and w[-1] != "img" else []
            prompts[hseq] = pids
            say(f"PROMPT {hseq} {len(pids)}")
            continue
        if line.startswith("PFREE "):
            h = int(line.split()[1])
            prompts.pop(h, None)
            log(f"PFREE {h}")
            continue
        lines.put(line)
    lines.put(None)

threading.Thread(target=reader, daemon=True).start()

info = "INFO engine=fake text_prompt=1"
if mode == "batch":
    info += " batch_slots=2 continuous=1"
say(info)
say(f"READY {ctx} stop")

THOUGHT = "Let me carefully analyze every step of this problem. " * 6
LOOP_THOUGHT = "Checking: " + "0" * 300
ANSWER = "The final answer is 42."
QUOTED_PART1 = 'The marker is "'
QUOTED_PART2 = '" and the answer is 42.'
DEAD_MARKUP = ("the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n"
               "<tool_call>\n<function=search>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>")
VALID_CALL = "<tool_call>\n<function=search>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"

pass_no = 0

def script_for(full_ids, max_new):
    global pass_no
    pass_no += 1
    text = decode(full_ids)
    if scenario == "error_pass1":
        return None
    if scenario == "error_pass2" and pass_no >= 2:
        return None
    if scenario == "slow_pass1":
        return encode(THOUGHT + "</think>\n\n" + ANSWER) + [257]
    if scenario == "markup":
        if "tool call that was not run" in text:
            return encode(VALID_CALL) + [257]
        return encode(DEAD_MARKUP) + [257]
    if scenario == "loop":
        if text.endswith("</think>\n\n"):
            return encode(ANSWER) + [257]
        return encode(LOOP_THOUGHT + "</think>\n\n" + ANSWER) + [257]
    if scenario == "multipass":
        if text.endswith("</think>\n\n"):
            return encode(QUOTED_PART1) + [257]
        if text.endswith(QUOTED_PART1 + "<|im_end|>"):
            return encode(QUOTED_PART2) + [257]
        return encode(THOUGHT + "</think>\n\n" + ANSWER) + [257]
    # default: budget
    if text.endswith("</think>\n\n"):
        return encode(ANSWER) + [257]
    said = text.split("<think>\n")[-1] if "<think>\n" in text else ""
    full = THOUGHT + "</think>\n\n" + ANSWER
    rem = full[len(said):] if full.startswith(said) else full
    return encode(rem) + [257]

while True:
    line = lines.get()
    if line is None or line == "QUIT":
        break
    if line == "STATS" or line.startswith("BSTOP "):
        if line.startswith("BSTOP "):
            log(line)
        continue
    if line.startswith("PMATCH "):
        h = int(line.split()[1])
        pids = prompts.get(h, [])
        pairs = []
        for b in range(2):
            hs = held_slot.get(b, [])
            m = 0
            while m < min(len(pids), len(hs)) and pids[m] == hs[m]:
                m += 1
            if pids:
                m = min(m, len(pids) - 1)
            pairs.append(f"{m}:{len(hs)}")
        say(f"PMATCH {h} " + " ".join(pairs))
        continue
    if line.startswith(("GEN ", "BGEN ")):
        log(line)
        stop_ev.clear()
        f = line.split()
        is_batch = f[0] == "BGEN"
        slot = int(f[1]) if is_batch else None
        max_new = int(f[2] if is_batch else f[1])
        ref = f[-1]
        if ref.startswith("#"):
            hh, _, more = ref[1:].partition("+")
            h = int(hh)
            if h not in prompts:
                say("ERR bad request: the held prompt is gone")
                continue
            full_ids = list(prompts[h]) + ([int(x) for x in more.split(",") if x] if more else [])
        else:
            full_ids = [int(x) for x in ref.split(",") if x]
        toks = script_for(full_ids, max_new)
        if toks is None:
            say("ERR simulated engine failure")
            continue
        toks = toks[:max_new]
        if is_batch:
            say(f"DONE 0 {len(full_ids)} 1.0 0.0 length 0 0 0 0 0 0 0 0.0 {len(full_ids)} 0 0")
            say(f"BADM {slot} 2")
            produced = 0
            fin = "stop" if (toks and toks[-1] == 257) else "length"
            for t in toks:
                if scenario == "slow_pass1" and produced >= 5:
                    # Wait for BSTOP
                    bline = lines.get()
                    if bline and bline.startswith("BSTOP "):
                        log(bline)
                        fin = "cancel"
                        break
                say(f"BT {slot} {t}")
                produced += 1
            say(f"BDONE {slot} {produced} {fin} 1.0 0 0 1")
            held_slot[slot] = full_ids + toks[:produced][:-1] if produced else []
        else:
            produced = 0
            fin = "stop" if (toks and toks[-1] == 257) else "length"
            for t in toks:
                if scenario == "slow_pass1" and produced >= 5:
                    stop_ev.wait(timeout=5.0)
                    fin = "cancel"
                    break
                say(f"T {t}")
                produced += 1
            say(f"DONE {produced} {len(full_ids)} 1.0 1.0 {fin} 0 0 0")
'''

TOOLS = [
    {
        "name": "search",
        "description": "Search query",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
]


def _start_fake_engine(tmp: str, mode: str, scenario: str = "budget", ctx: int = CTX) -> tuple[ProcessEngine, Path]:
    script = Path(tmp) / "fake_handle_engine.py"
    script.write_text(FAKE_HANDLE_ENGINE, encoding="utf-8")
    cmd_log = Path(tmp) / "cmds.log"
    real_popen = subprocess.Popen
    with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real_popen(
            [sys.executable, str(script), mode, str(cmd_log), scenario, str(ctx)], **kw)):
        engine = ProcessEngine("basalt", [])
    return engine, cmd_log


def _read_cmds(cmd_log: Path) -> list[str]:
    if not cmd_log.exists():
        return []
    return [ln for ln in cmd_log.read_text(encoding="utf-8").splitlines() if ln]


def _wait_cmd(cmd_log: Path, needle: str, timeout: float = 2.0) -> list[str]:
    deadline = time.monotonic() + timeout
    while True:
        cmds = _read_cmds(cmd_log)
        if needle in cmds or time.monotonic() >= deadline:
            return cmds
        time.sleep(0.02)


class Pass2HandleContinuation(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

    def _run_chat(self, svc: Service, messages, *, tools=None, max_new=None, sampling=None, cancel=None,
                  thinking_kwargs=None):
        cancel = cancel or threading.Event()
        ids, thinking, settled_max = svc.prepare(messages, tools, thinking_kwargs or {"enable_thinking": True},
                                                 max_new=max_new)
        self.assertIsInstance(ids, PromptText)
        events = []
        done = None
        for kind, val in svc.run(ids, thinking, tools, settled_max, sampling or {}, cancel):
            if kind == "event":
                events.append(val)
            elif kind == "done":
                done = val
        return ids, events, done

    def test_budget_wrap_never_calls_prompt_text_ids_in_batch_and_solo(self):
        for mode in ("batch", "solo"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                engine, cmd_log = _start_fake_engine(tmp, mode, "budget")
                self.addCleanup(engine.close)
                svc = Service(engine, self.tok, self.tpl)
                messages = [{"role": "user", "content": "Explain 2+2 in detail. " * 20}]
                with mock.patch.object(PromptText, "ids", side_effect=AssertionError("PromptText.ids() must not run")):
                    prompt_text, events, done = self._run_chat(
                        svc, messages, max_new=600, sampling={"reasoning_budget_tokens": 25},
                    )
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(done["reasoning_wrap_up"], "budget")
                content = "".join(ev.text for ev in events if ev.kind == "content")
                self.assertEqual(content, "The final answer is 42.")
                cmds = _wait_cmd(cmd_log, "PFREE 1")
                # Only ONE PROMPT command (pass 1), ZERO PROMPTI, and ONE PFREE at the very end.
                prompts_sent = [c for c in cmds if c.startswith("PROMPT ")]
                self.assertEqual(len(prompts_sent), 1, cmds)
                self.assertFalse(any(c.startswith("PROMPTI") for c in cmds), cmds)
                gen_prefix = "BGEN " if mode == "batch" else "GEN "
                gens = [c for c in cmds if c.startswith(gen_prefix)]
                self.assertEqual(len(gens), 2, cmds)
                self.assertTrue(gens[0].endswith(" #1"), gens[0])
                self.assertIn(f" reply={prompt_text.n} ", gens[1])
                self.assertIn(" #1+", gens[1])
                # PFREE happened AFTER pass 2 (not between pass 1 and pass 2).
                pfree_idx = [i for i, c in enumerate(cmds) if c == "PFREE 1"]
                gen2_idx = cmds.index(gens[1])
                self.assertEqual(len(pfree_idx), 1, cmds)
                self.assertGreater(pfree_idx[0], gen2_idx, cmds)
                self.assertEqual(getattr(engine, "prompt_permits", {}), {})

    def test_thinking_loop_wrap_never_calls_prompt_text_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, cmd_log = _start_fake_engine(tmp, "batch", "loop")
            self.addCleanup(engine.close)
            svc = Service(engine, self.tok, self.tpl)
            svc.answer_room = 0
            with mock.patch.object(PromptText, "ids", side_effect=AssertionError("PromptText.ids() must not run")):
                _, events, done = self._run_chat(svc, [{"role": "user", "content": "think"}], max_new=1000)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(done["reasoning_wrap_up"], "loop")
            self.assertEqual("".join(ev.text for ev in events if ev.kind == "content"), "The final answer is 42.")
            cmds = _wait_cmd(cmd_log, "PFREE 1")
            self.assertEqual(sum(c.startswith("PROMPT ") for c in cmds), 1, cmds)
            self.assertEqual(cmds.count("PFREE 1"), 1, cmds)

    def test_multipass_three_passes_keep_handle_and_original_reply_at(self):
        """Pass 1 (budget wrap) -> Pass 2 (quoted EOS) -> Pass 3 (final answer), zero PromptText.ids() calls."""
        with tempfile.TemporaryDirectory() as tmp:
            engine, cmd_log = _start_fake_engine(tmp, "batch", "multipass")
            self.addCleanup(engine.close)
            svc = Service(engine, self.tok, self.tpl)
            with mock.patch.object(PromptText, "ids", side_effect=AssertionError("PromptText.ids() must not run")):
                prompt_text, events, done = self._run_chat(
                    svc, [{"role": "user", "content": "quote the marker"}], max_new=600,
                    sampling={"reasoning_budget_tokens": 20},
                )
            self.assertEqual(done["finish"], "stop")
            content = "".join(ev.text for ev in events if ev.kind == "content")
            self.assertEqual(content, 'The marker is "<|im_end|>" and the answer is 42.')
            cmds = _wait_cmd(cmd_log, "PFREE 1")
            bgens = [c for c in cmds if c.startswith("BGEN ")]
            self.assertEqual(len(bgens), 3, cmds)
            self.assertTrue(bgens[0].endswith(" #1"), bgens[0])
            self.assertIn(f" reply={prompt_text.n} ", bgens[1])
            self.assertIn(f" reply={prompt_text.n} ", bgens[2])
            self.assertIn(" #1+", bgens[1])
            self.assertIn(" #1+", bgens[2])
            self.assertEqual(cmds.count("PFREE 1"), 1, cmds)
            self.assertGreater(cmds.index("PFREE 1"), cmds.index(bgens[2]))

    def test_tool_markup_retry_never_calls_prompt_text_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, cmd_log = _start_fake_engine(tmp, "batch", "markup")
            self.addCleanup(engine.close)
            svc = Service(engine, self.tok, self.tpl)
            with mock.patch.object(PromptText, "ids", side_effect=AssertionError("PromptText.ids() must not run")):
                _, events, done = self._run_chat(
                    svc, [{"role": "user", "content": "search for hello"}],
                    tools=TOOLS, max_new=2000, thinking_kwargs={"enable_thinking": False},
                )
            self.assertEqual(done["finish"], "stop")
            self.assertIsNotNone(done.get("tool_markup_retry"))
            calls = [ev.call for ev in events if ev.kind == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].name, "search")
            cmds = _wait_cmd(cmd_log, "PFREE 1")
            bgens = [c for c in cmds if c.startswith("BGEN ")]
            self.assertEqual(len(bgens), 2, cmds)
            self.assertIn(" #1+", bgens[1])
            self.assertEqual(cmds.count("PFREE 1"), 1, cmds)

    def test_clipped_prompt_sets_single_clip_flag_and_never_calls_ids(self):
        """Unset max_tokens (clip=True): pass 1 and pass 2 both carry clip=1 once, no PromptText.ids()."""
        for mode in ("batch", "solo"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                engine, cmd_log = _start_fake_engine(tmp, mode, "budget", ctx=1024)
                self.addCleanup(engine.close)
                svc = Service(engine, self.tok, self.tpl)
                with mock.patch.object(PromptText, "ids", side_effect=AssertionError("PromptText.ids() must not run")):
                    _, events, done = self._run_chat(
                        svc, [{"role": "user", "content": "hi"}],
                        max_new=None, sampling={"reasoning_budget_tokens": 20},
                    )
                self.assertEqual(done["finish"], "stop")
                self.assertEqual("".join(ev.text for ev in events if ev.kind == "content"), "The final answer is 42.")
                cmds = _wait_cmd(cmd_log, "PFREE 1")
                gen_prefix = "BGEN " if mode == "batch" else "GEN "
                gens = [c for c in cmds if c.startswith(gen_prefix)]
                self.assertEqual(len(gens), 2, cmds)
                self.assertEqual(gens[0].split().count("clip=1"), 1, gens[0])
                self.assertEqual(gens[1].split().count("clip=1"), 1, gens[1])
                self.assertEqual(cmds.count("PFREE 1"), 1, cmds)

    def test_pfree_runs_on_overflow_error_cancel_and_disconnect(self):
        # 1) Overflow on pass 1 (ids.settle raises ContextOverflow)
        for mode in ("batch", "solo"):
            with self.subTest(case="overflow", mode=mode), tempfile.TemporaryDirectory() as tmp:
                engine, cmd_log = _start_fake_engine(tmp, mode, "budget", ctx=256)
                self.addCleanup(engine.close)
                svc = Service(engine, self.tok, self.tpl)
                with self.assertRaises(ValueError):
                    self._run_chat(svc, [{"role": "user", "content": "x" * 300}], max_new=64)
                cmds = _wait_cmd(cmd_log, "PFREE 1")
                self.assertEqual(cmds.count("PFREE 1"), 1, cmds)
                self.assertEqual(getattr(engine, "prompt_permits", {}), {})

        # 2) Engine ERR on pass 1 and pass 2
        for scenario in ("error_pass1", "error_pass2"):
            with self.subTest(case=scenario), tempfile.TemporaryDirectory() as tmp:
                engine, cmd_log = _start_fake_engine(tmp, "batch", scenario)
                self.addCleanup(engine.close)
                svc = Service(engine, self.tok, self.tpl)
                with self.assertRaises(Exception):
                    self._run_chat(svc, [{"role": "user", "content": "hi"}], max_new=400,
                                   sampling={"reasoning_budget_tokens": 15})
                cmds = _wait_cmd(cmd_log, "PFREE 1")
                self.assertEqual(cmds.count("PFREE 1"), 1, cmds)
                self.assertEqual(getattr(engine, "prompt_permits", {}), {})

        # 3) Cancel mid-pass 1 (batch & solo)
        for mode in ("batch", "solo"):
            with self.subTest(case="cancel", mode=mode), tempfile.TemporaryDirectory() as tmp:
                engine, cmd_log = _start_fake_engine(tmp, mode, "slow_pass1")
                self.addCleanup(engine.close)
                svc = Service(engine, self.tok, self.tpl)
                cancel = threading.Event()
                ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None,
                                                     {"enable_thinking": True}, max_new=400)
                for kind, _ in svc.run(ids, thinking, None, max_new, {}, cancel):
                    if kind == "event":
                        cancel.set()
                cmds = _wait_cmd(cmd_log, "PFREE 1")
                self.assertEqual(cmds.count("PFREE 1"), 1, cmds)
                self.assertEqual(getattr(engine, "prompt_permits", {}), {})

        # 4) Client disconnect (GeneratorExit via gen.close())
        with self.subTest(case="disconnect"), tempfile.TemporaryDirectory() as tmp:
            engine, cmd_log = _start_fake_engine(tmp, "batch", "slow_pass1")
            self.addCleanup(engine.close)
            svc = Service(engine, self.tok, self.tpl)
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None,
                                                 {"enable_thinking": True}, max_new=400)
            gen = svc.run(ids, thinking, None, max_new, {}, threading.Event())
            for kind, _ in gen:
                if kind == "event":
                    break
            gen.close()
            cmds = _wait_cmd(cmd_log, "PFREE 1")
            self.assertEqual(cmds.count("PFREE 1"), 1, cmds)
            self.assertEqual(getattr(engine, "prompt_permits", {}), {})

    def test_engine_restart_between_passes_reholds_without_calling_ids(self):
        """If engine.gen advances between pass 1 and pass 2, pass 2 re-sends PROMPT (still no PromptText.ids())."""
        for mode in ("batch", "solo"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                engine, cmd_log = _start_fake_engine(tmp, mode, "budget")
                self.addCleanup(engine.close)
                svc = Service(engine, self.tok, self.tpl)
                orig_gen = engine.generate
                calls = [0]

                def wrapped_generate(prompt, max_new, sampling, cancel, embeddings=None, session=None,
                                     stop_soon=None, pin_session=False, stamps=None):
                    calls[0] += 1
                    if calls[0] == 2:
                        # Simulate a generation bump between pass 1 and pass 2.
                        engine.gen += 1
                    yield from orig_gen(prompt, max_new, sampling, cancel, embeddings=embeddings,
                                        session=session, stop_soon=stop_soon, pin_session=pin_session,
                                        stamps=stamps)

                engine.generate = wrapped_generate
                with mock.patch.object(PromptText, "ids", side_effect=AssertionError("PromptText.ids() must not run")):
                    _, events, done = self._run_chat(
                        svc, [{"role": "user", "content": "hi"}], max_new=400,
                        sampling={"reasoning_budget_tokens": 20},
                    )
                self.assertEqual(done["finish"], "stop")
                self.assertEqual("".join(ev.text for ev in events if ev.kind == "content"), "The final answer is 42.")
                cmds = _wait_cmd(cmd_log, "PFREE 2")
                self.assertEqual(sum(c.startswith("PROMPT ") for c in cmds), 2, cmds)
                self.assertEqual(cmds.count("PFREE 2"), 1, cmds)
                self.assertEqual(getattr(engine, "prompt_permits", {}), {})

    def test_pass2_keeps_slot_affinity_when_peer_slot_shares_base_prompt(self):
        """Slot 0 holds pass 1's KV (base + thinking); slot 1 holds only base. Pass 2 must pick slot 0."""
        import queue
        from serve.engine.slots import AdmissionQueue

        e = ProcessEngine("unused", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.slot_ends = 0
        e.batch = 2
        e.max_context = 4096
        e.info = {"continuous": 1, "text_prompt": 1}
        e.gen = 1
        e.slot_busy = [False, False]
        # Slot 0 holds base (1000) + 199 thinking tokens = 1199; slot 1 holds only base (999).
        e.slot_held = [1199, 999]
        e.slot_epoch = [5, 2]
        e.slot_used = [10.0, 20.0]
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.waiting = 0
        e.admitting = 0
        e.wait_lens = []
        e.ctl_epoch = 0
        e._yielded = None
        e.alive = lambda: True
        e.eos_ids = lambda: {257}
        sent = []
        e._send = sent.append
        # PMATCH <base_handle> matches 999 on BOTH slots because base prompt has 1000 tokens.
        e._meet = lambda handle, born: ([999, 999], set())

        def fake_control(cancel, on_tok, **kw):
            e._ctl_result = ("badm", False)
            if False:
                yield None

        e._control = fake_control
        stamps = {"last_slot": (0, 1, 5)}  # pass 1 ended in slot 0 at epoch 5
        base = PromptText(self.tok, "x" * 1000)
        base.n = 1000
        list(e._generate_batched(base, {"handle": 7, "gen": 1}, 1000, 64, {}, threading.Event(),
                                 None, None, None, stamps=stamps, initial_extra=[65] * 215))
        bgens = [s for s in sent if s.startswith("BGEN ")]
        self.assertEqual(len(bgens), 1, sent)
        self.assertTrue(bgens[0].startswith("BGEN 0 "), f"expected pass 2 on slot 0, got {bgens[0]}")
        self.assertIn(" #7+", bgens[0])

    def test_mock_engine_without_handle_falls_back_cleanly(self):
        class TextMock(MockEngine):
            takes_text = True

            def __init__(self, tok):
                super().__init__(tok, "x", max_context=CTX)
                self.seen_prompts = []

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                if isinstance(ids, PromptText):
                    n = len(ids.ids())
                    ids.set_counted(n, max_new)
                    yield None
                    ids = ids.ids()
                self.seen_prompts.append(list(ids))
                text = self.tok.decode(ids)
                out = "Done." if text.endswith("</think>\n\n") else ("Thinking " * 20 + "</think>\n\nDone.")
                for t in (self.tok.encode(out) + [257])[:max_new]:
                    yield t

        eng = TextMock(self.tok)
        svc = Service(eng, self.tok, self.tpl)
        _, events, done = self._run_chat(
            svc, [{"role": "user", "content": "hi"}], max_new=400,
            sampling={"reasoning_budget_tokens": 20},
        )
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(len(eng.seen_prompts), 2)
        self.assertEqual("".join(ev.text for ev in events if ev.kind == "content"), "Done.")

    def test_prompt_continuation_length_and_addition(self):
        base = PromptText(self.tok, "hello world")
        base.n = 11
        with mock.patch.object(PromptText, "ids", side_effect=AssertionError("should not tokenize")):
            c1 = PromptContinuation(base, [1, 2, 3])
            self.assertEqual(len(c1), 14)
            self.assertEqual(c1.n, 14)
            c2 = c1 + [4, 5]
            self.assertIsInstance(c2, PromptContinuation)
            self.assertEqual(len(c2), 16)
            self.assertEqual(c2.tail, [1, 2, 3, 4, 5])
        # Explicit ids() fallback still matches full tokenization + tail.
        self.assertEqual(c2.ids(), base.ids() + [1, 2, 3, 4, 5])

    def test_64k_prompt_continuation_skips_python_bpe_and_full_csv(self):
        """Microbench regression: pass-2 handle continuation on a ~64K-token BPE prompt avoids PromptText.ids()."""
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from tokenizer import BYTE_TO_UNICODE, Tokenizer

        tokens = [BYTE_TO_UNICODE[b] for b in range(256)]
        token_types = [1] * 256
        seen = set(tokens)
        merges = []
        sp = BYTE_TO_UNICODE[ord(" ")]
        for w in ("the", "and", "for", "return", "function", "prompt", "token", "handle", "context", "server"):
            for pref in ("", sp):
                cur = pref + w[0]
                if pref and cur not in seen:
                    seen.add(cur)
                    tokens.append(cur)
                    token_types.append(1)
                    merges.append(f"{pref} {w[0]}")
                for ch in w[1:]:
                    nxt = cur + ch
                    if cur in seen and ch in seen and nxt not in seen:
                        seen.add(nxt)
                        tokens.append(nxt)
                        token_types.append(1)
                        merges.append(f"{cur} {ch}")
                    cur = nxt
        for sp_tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            tokens.append(sp_tok)
            token_types.append(3 if sp_tok.startswith("<|") else 4)

        bpe = Tokenizer(tokens, merges, token_types=token_types, pre="qwen35")
        line = "def handle_prompt(context, token_count): return prompt_handle_for(server, context)\n"
        per_line = len(bpe.encode(line, parse_special=True))
        prompt_str = "<|im_start|>user\n" + (line * max(1, 65536 // per_line)) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        tail = list(range(10, 325))

        pt_old = PromptText(bpe, prompt_str)
        t0 = time.perf_counter()
        full_ids = pt_old.ids() + tail
        old_wire = "PROMPTI " + ",".join(str(int(t)) for t in full_ids) + "\n"
        old_s = time.perf_counter() - t0
        n_tokens = len(pt_old)
        self.assertGreaterEqual(n_tokens, 60000)

        pt_new = PromptText(bpe, prompt_str)
        pt_new.n = n_tokens
        with mock.patch.object(bpe, "encode", side_effect=AssertionError("BPE encode must not run")):
            t0 = time.perf_counter()
            cont = PromptContinuation(pt_new, tail)
            new_wire = "#1+" + ",".join(str(int(t)) for t in cont.tail)
            new_s = time.perf_counter() - t0

        self.assertEqual(len(cont), n_tokens + len(tail))
        self.assertLess(len(new_wire) * 100, len(old_wire))
        self.assertLess(new_s * 10, old_s)


if __name__ == "__main__":
    unittest.main()
