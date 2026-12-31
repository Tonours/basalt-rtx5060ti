"""Slow/stalled SSE streaming clients must never freeze global admission (`ctl`) or starve batch slots after `BDONE`."""
from __future__ import annotations

import io
import os
import queue
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine import process_control  # noqa: E402
from serve.engine.process import ProcessEngine, WakeEvent  # noqa: E402
from serve.engine.process_run import SlotQueue  # noqa: E402
from serve.engine.slots import AdmissionQueue  # noqa: E402


class _FakeStdout:
    """Line-by-line blocking stdout fed by a test to drive the real EngineRun.read_output() thread."""

    def __init__(self) -> None:
        self._q: queue.Queue[str | None] = queue.Queue()

    def push(self, *lines: str) -> None:
        for line in lines:
            self._q.put(line)

    def close(self) -> None:
        self._q.put(None)

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item


def _make_batched_engine(slots: int = 2, *, continuous: bool = True, with_reader: bool = False):
    """Build a bare ProcessEngine configured for batched generation, optionally running real `read_output()`."""
    eng = ProcessEngine("unused", [], lazy=True)
    eng.batch = slots
    eng.max_context = 4096
    eng.info = {"batch_slots": slots, "slot_context": 4096, **({"continuous": 1} if continuous else {})}
    eng.gen = 1
    eng.starting = False
    eng.ended = False
    eng.silence_s = 0.0
    eng.eos_ids = lambda: {257}
    eng.slot_busy = [False] * slots
    eng.slot_held = [0] * slots
    eng.slot_epoch = [0] * slots
    eng.slot_used = [0.0] * slots
    eng.slot_order = list(range(slots))
    eng.slot_owner = {}
    eng.slot_thread = [None] * slots
    eng.slot_cancelled = [False] * slots
    eng.slot_drafts = {}
    eng.slot_q = [SlotQueue() for _ in range(slots)]
    eng.slot_ends = 0
    eng.waiting = 0
    eng.admitting = 0
    eng.ctl = threading.Lock()
    eng.ctl_epoch = 0
    eng.wait_lens = []
    eng.admission = AdmissionQueue()
    eng._yielded = None
    eng._ctl_erred = False
    eng.prompt_permits = {}
    eng.prompt_lock = threading.Lock()
    eng.wlock = threading.Lock()
    eng.batch_progress = 0.0
    eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, len(ids), eng.gen)
    eng._free_prompt = lambda held: None
    eng._may_go_solo = lambda *a, **k: False

    stdout = _FakeStdout()
    eng.proc = SimpleNamespace(stdin=io.StringIO(), stdout=stdout, poll=lambda: None)
    eng.alive = lambda: True
    if with_reader:
        eng.pump = eng._run.start_reader(eng._run.read_output, eng.proc, eng.slot_cv)
    return eng, stdout


class SlowClientIsolationTest(unittest.TestCase):
    """Verify slow/blocked consumers never hold `ctl` across yields or starve slots past `BDONE`."""

    # ── Test A: Slow/blocked yield consumer during PP/PL and token-0 does NOT block `self.ctl` ──

    def test_slow_consumer_during_pp_pl_does_not_block_ctl(self):
        eng, stdout = _make_batched_engine(slots=2, continuous=True, with_reader=True)
        eng.CONTROL_BEAT_S = 0.0  # trigger keep-alive on the first PP line
        sent: list[str] = []
        req1_bgen = threading.Event()
        req2_bgen = threading.Event()
        handle_seq = [0]

        def hold(ids, emb, expected_gen=None):
            handle_seq[0] += 1
            return handle_seq[0], len(ids), eng.gen

        def fake_send(cmd, target=None):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                h = cmd.split()[1]
                stdout.push(f"PMATCH {h} 0:0 0:0")
            elif cmd.startswith("BGEN "):
                f = cmd.split()
                slot = int(f[1])
                if "#1" in cmd:
                    req1_bgen.set()
                    stdout.push("PP 128 256 5 100.0")
                else:
                    req2_bgen.set()
                    stdout.push("T 70", "DONE 1 4 1.0 1.0 length 0 0 0", f"BADM {slot} 1")
                    stdout.push(f"BT {slot} 71 72", f"BDONE {slot} 3 stop 1.0 0 0 1")

        eng._hold_prompt = hold
        eng._send = fake_send

        req1_paused = threading.Event()
        release_req1 = threading.Event()
        req1_out: list = []

        def run_req1():
            for item in eng.generate_batched([1, 2, 3, 4], 16, {}, WakeEvent()):
                req1_out.append(item)
                if item is None:
                    req1_paused.set()
                    release_req1.wait(timeout=5.0)

        t1 = threading.Thread(target=run_req1, daemon=True)
        t1.start()
        try:
            self.assertTrue(req1_bgen.wait(timeout=2.0))
            self.assertTrue(req1_paused.wait(timeout=2.0), "req1 should pause on PP keep-alive yield")

            # C++ finishes req1's prefill and emits token-0 + DONE + BADM while req1 is STILL blocked in `yield None`.
            stdout.push("T 65", "DONE 1 4 2.0 1.0 length 0 0 0", "BADM 0 1")

            # Another thread MUST be able to acquire `self.ctl` and run req2 completely while req1 stays frozen!
            req2_out: list = []
            req2_done = threading.Event()

            def run_req2():
                req2_out.extend(eng.generate_batched([5, 6, 7, 8], 16, {}, WakeEvent()))
                req2_done.set()

            t2 = threading.Thread(target=run_req2, daemon=True)
            t2.start()
            self.assertTrue(req2_done.wait(timeout=2.0), f"req2 blocked on req1's stalled PP yield; sent={sent}")
            t2.join(timeout=2.0)
            self.assertEqual([x for x in req2_out if x is not None], [70, 71, 72])

            # Now finish req1 on C++ and unblock req1's consumer: zero token loss.
            stdout.push("BT 0 66 67", "BDONE 0 3 stop 1.0 0 0 1")
            release_req1.set()
            t1.join(timeout=2.0)
            self.assertEqual([x for x in req1_out if x is not None], [65, 66, 67])
        finally:
            release_req1.set()
            stdout.close()
            t1.join(timeout=2.0)

    def test_slow_consumer_on_token0_does_not_block_ctl_or_slot_on_badm0(self):
        for cont in (True, False):
            with self.subTest(cont=cont):
                # With cont=False (BADM 0 0, single-token reply), even a 1-slot engine frees BOTH ctl and slot 0!
                slots = 2 if cont else 1
                eng, stdout = _make_batched_engine(slots=slots, continuous=True, with_reader=True)
                handle_seq = [0]

                def hold(ids, emb, expected_gen=None):
                    handle_seq[0] += 1
                    return handle_seq[0], len(ids), eng.gen

                def fake_send(cmd, target=None):
                    if cmd.startswith("PMATCH "):
                        h = cmd.split()[1]
                        pairs = " ".join("0:0" for _ in range(slots))
                        stdout.push(f"PMATCH {h} {pairs}")
                    elif cmd.startswith("BGEN "):
                        slot = int(cmd.split()[1])
                        if "#1" in cmd:
                            stdout.push("T 65", "DONE 1 4 1.0 1.0 length 0 0 0", f"BADM {slot} {1 if cont else 0}")
                        else:
                            stdout.push("T 80", "DONE 1 4 1.0 1.0 stop 0 0 0", f"BADM {slot} 0")

                eng._hold_prompt = hold
                eng._send = fake_send

                req1_at_tok0 = threading.Event()
                release_req1 = threading.Event()
                req1_out: list = []

                def run_req1():
                    for item in eng.generate_batched([1, 2, 3, 4], 16 if cont else 1, {}, WakeEvent()):
                        req1_out.append(item)
                        if item == 65:
                            req1_at_tok0.set()
                            release_req1.wait(timeout=5.0)

                t1 = threading.Thread(target=run_req1, daemon=True)
                t1.start()
                try:
                    self.assertTrue(req1_at_tok0.wait(timeout=2.0))
                    # While req1 is completely blocked on token 0, req2 must acquire ctl (and slot 0 when cont=False)!
                    req2_out: list = []
                    req2_done = threading.Event()

                    def run_req2():
                        req2_out.extend(eng.generate_batched([5, 6, 7, 8], 1, {}, WakeEvent()))
                        req2_done.set()

                    t2 = threading.Thread(target=run_req2, daemon=True)
                    t2.start()
                    self.assertTrue(req2_done.wait(timeout=2.0), "req2 blocked on req1's stalled token-0 yield")
                    t2.join(timeout=2.0)
                    self.assertEqual([x for x in req2_out if x is not None], [80])

                    if cont:
                        stdout.push("BT 0 66", "BDONE 0 2 stop 1.0 0 0 1")
                    release_req1.set()
                    t1.join(timeout=2.0)
                    self.assertEqual([x for x in req1_out if x is not None], [65, 66] if cont else [65])
                finally:
                    release_req1.set()
                    stdout.close()
                    t1.join(timeout=2.0)

    def test_slow_consumer_on_solo_does_not_block_ctl(self):
        eng, stdout = _make_batched_engine(slots=2, continuous=False, with_reader=True)
        handle_seq = [0]
        stop_seen = threading.Event()

        def hold(ids, emb, expected_gen=None):
            handle_seq[0] += 1
            return handle_seq[0], len(ids), eng.gen

        def fake_send(cmd, target=None):
            if cmd.startswith("PMATCH "):
                h = cmd.split()[1]
                stdout.push(f"PMATCH {h} 0:0 0:0")
            elif cmd.startswith("GEN "):
                stdout.push("T 65", "T 66")
            elif cmd == "STOP":
                stop_seen.set()
                stdout.push("DONE 2 4 1.0 2.0 stop 0 0 0")
            elif cmd.startswith("BGEN "):
                slot = int(cmd.split()[1])
                stdout.push("T 90", "DONE 1 4 1.0 1.0 stop 0 0 0", f"BADM {slot} 0")

        eng._hold_prompt = hold
        eng._send = fake_send

        req1_at_tok0 = threading.Event()
        release_req1 = threading.Event()
        req1_out: list = []

        def run_req1():
            for item in eng.generate_batched([1, 2, 3, 4], 16, {}, WakeEvent()):
                req1_out.append(item)
                if item == 65:
                    req1_at_tok0.set()
                    release_req1.wait(timeout=5.0)

        t1 = threading.Thread(target=run_req1, daemon=True)
        t1.start()
        try:
            self.assertTrue(req1_at_tok0.wait(timeout=2.0))
            req2_out: list = []
            req2_done = threading.Event()

            def run_req2():
                req2_out.extend(eng.generate_batched([5, 6, 7, 8], 1, {}, WakeEvent()))
                req2_done.set()

            t2 = threading.Thread(target=run_req2, daemon=True)
            t2.start()
            # Trigger one more token so solo pump sees waiting > 0 and sends STOP, freeing ctl while req1 stays blocked.
            time.sleep(0.05)
            stdout.push("T 67")
            self.assertTrue(stop_seen.wait(timeout=2.0))
            self.assertTrue(req2_done.wait(timeout=2.0), "req2 blocked on req1's stalled solo yield")
            t2.join(timeout=2.0)
            self.assertEqual([x for x in req2_out if x is not None], [90])

            release_req1.set()
            t1.join(timeout=2.0)
            self.assertEqual([x for x in req1_out if x is not None], [65, 66, 67])
        finally:
            release_req1.set()
            stdout.close()
            t1.join(timeout=2.0)

    # ── Test B: Rapid PP/PL lines do NOT spam `None` keep-alives faster than `beat` ──

    def test_pp_pl_lines_throttled_to_heartbeat_interval(self):
        class FakeClock:
            def __init__(self, now=100.0):
                self.now = now

            def __call__(self):
                return self.now

        clock = FakeClock(100.0)
        eng = object.__new__(ProcessEngine)
        eng.lines = queue.Queue()
        eng._send = lambda text: None
        eng._ctl_mode, eng._ctl_result = "solo", None
        eng.progress = eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        eng.silence_s = 0.0
        eng.batch_progress = 0.0

        # 50 alternating PP/PL lines arriving every 0.5 s over 25.0 s, followed by DONE.
        script = []
        for i in range(1, 51):
            pos = i * 100
            if i % 2 == 1:
                script.append(f"PP {pos} 5000 {i * 500} 200.0")
            else:
                script.append(f"PL {pos} 5000 {i * 500} 200.0")
        script.append("DONE 0 5000 25000.0 0.0 stop 0 0 0")
        it = iter(script)

        def fake_get(timeout=None):
            clock.now += 0.5
            try:
                return next(it)
            except StopIteration:
                raise queue.Empty from None

        eng.lines.get = fake_get
        idle_calls = []
        yield_times = []
        with mock.patch.object(process_control.time, "monotonic", side_effect=clock):
            for x in eng._control(threading.Event(), lambda t: None, idle=lambda: idle_calls.append(clock.now)):
                if x is None:
                    yield_times.append(clock.now)

        # Over 25.0 s with default 10.0 s heartbeat, only 2 keep-alives (at +10 s and +20 s), NOT 50!
        self.assertEqual(len(yield_times), 2, f"expected 2 throttled heartbeats, got {yield_times}")
        self.assertAlmostEqual(yield_times[0], 110.0, places=5)
        self.assertAlmostEqual(yield_times[1], 120.0, places=5)
        # Progress and idle() (prefix_read / BYIELD) still ran on EVERY single PP/PL line!
        self.assertEqual(len(idle_calls), 50)
        self.assertEqual(eng.prompt_progress()["read"], 5000)

    def test_cancel_during_throttled_pp_still_sends_stop_immediately(self):
        eng = object.__new__(ProcessEngine)
        eng.lines = queue.Queue()
        eng.sent = []
        eng._send = eng.sent.append
        eng._ctl_mode, eng._ctl_result = "solo", None
        eng.progress = eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        eng.silence_s = 0.0
        eng.batch_progress = 0.0
        cancel = threading.Event()
        seen_idle = [0]

        for pos in (100, 200, 300):
            eng.lines.put(f"PP {pos} 1000 1 100.0")
        eng.lines.put("DONE 0")

        def on_idle():
            seen_idle[0] += 1
            if seen_idle[0] == 1:
                cancel.set()

        yielded = list(eng._control(cancel, lambda t: None, idle=on_idle))
        self.assertEqual(yielded, [])
        self.assertEqual(eng.sent, ["STOP"])

    # ── Test C: BDONE frees slot_busy immediately; Req2 reuses slot 0; late Req1 cancel never BSTOPs Req2 ──

    def test_bdone_frees_slot_for_req2_and_late_req1_cancel_never_bstops_req2(self):
        eng, stdout = _make_batched_engine(slots=1, continuous=True, with_reader=True)
        sent: list[str] = []
        req2_admitted = threading.Event()
        handle_seq = [0]

        def hold(ids, emb, expected_gen=None):
            handle_seq[0] += 1
            return handle_seq[0], len(ids), eng.gen

        def fake_send(cmd, target=None):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                h = cmd.split()[1]
                stdout.push(f"PMATCH {h} 0:0")
            elif cmd.startswith("BGEN "):
                if "#1" in cmd:
                    # Req 1: admitted with token 65, then C++ finishes slot 0 immediately with BT + BDONE!
                    stdout.push("T 65", "DONE 1 4 1.0 1.0 length 0 0 0", "BADM 0 1")
                else:
                    # Req 2: admitted to the SAME slot 0 while req1 is still stuck draining my_q!
                    stdout.push("T 80", "DONE 1 4 1.0 1.0 length 0 0 0", "BADM 0 1")
                    req2_admitted.set()

        eng._hold_prompt = hold
        eng._send = fake_send

        cancel1 = WakeEvent()
        gen1 = eng.generate_batched([1, 2, 3, 4], 16, {}, cancel1)
        try:
            # Consume ONLY token 0 (65) of Req 1; do NOT drain my_q yet!
            self.assertEqual(next(gen1), 65)

            # C++ emits BT + BDONE for Req 1 on slot 0 while Req 1's slow consumer has not drained my_q.
            stdout.push("BT 0 66 67 68", "BDONE 0 4 stop 2.0 0 0 1")

            # Wait briefly for read_output() to process BDONE 0 and release slot_busy[0] immediately!
            deadline = time.monotonic() + 2.0
            while eng.slot_busy[0] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(eng.slot_busy[0], "slot_busy[0] must be released immediately on C++ BDONE")

            # Req 2 immediately claims slot 0 and starts running on C++ while Req 1 still hasn't drained my_q!
            req2_out: list = []
            req2_done = threading.Event()

            def run_req2():
                req2_out.extend(eng.generate_batched([5, 6, 7, 8], 16, {}, WakeEvent()))
                req2_done.set()

            t2 = threading.Thread(target=run_req2, daemon=True)
            t2.start()
            self.assertTrue(req2_admitted.wait(timeout=2.0), "req2 must immediately reuse slot 0")
            # Wait until req2 has entered its slot loop (slot_busy[0] is True for req2).
            deadline = time.monotonic() + 2.0
            while not eng.slot_busy[0] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertTrue(eng.slot_busy[0])

            # NOW Req 1 cancels late and closes its generator while Req 2 is actively decoding on slot 0!
            cancel1.set()
            gen1.close()

            # Req 1 MUST NOT have sent BSTOP 0 and MUST NOT have cleared Req 2's slot_busy[0]!
            self.assertNotIn("BSTOP 0", sent, f"late req1 cancel sent BSTOP 0 to req2! sent={sent}")
            self.assertTrue(eng.slot_busy[0], "late req1 close must not clear req2's slot_busy[0]")

            # Now C++ finishes Req 2 cleanly on slot 0 with zero cross-talk.
            stdout.push("BT 0 81 82", "BDONE 0 3 stop 1.5 0 0 1")
            self.assertTrue(req2_done.wait(timeout=2.0), "req2 should complete cleanly")
            t2.join(timeout=2.0)
            self.assertEqual([x for x in req2_out if x is not None], [80, 81, 82])
            self.assertNotIn("BSTOP 0", sent)
            self.assertFalse(eng.slot_busy[0])
        finally:
            stdout.close()

    def test_slow_req1_drains_all_buffered_tokens_after_req2_reuses_slot(self):
        eng, stdout = _make_batched_engine(slots=1, continuous=True, with_reader=True)
        sent: list[str] = []
        handle_seq = [0]

        def hold(ids, emb, expected_gen=None):
            handle_seq[0] += 1
            return handle_seq[0], len(ids), eng.gen

        def fake_send(cmd, target=None):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                h = cmd.split()[1]
                stdout.push(f"PMATCH {h} 0:0")
            elif cmd.startswith("BGEN "):
                if "#1" in cmd:
                    stdout.push("T 65", "DONE 1 4 1.0 1.0 length 0 0 0", "BADM 0 1")
                else:
                    stdout.push("T 90", "DONE 1 4 1.0 1.0 length 0 0 0", "BADM 0 1")
                    stdout.push("BT 0 91 92", "BDONE 0 3 stop 1.0 0 0 1")

        eng._hold_prompt = hold
        eng._send = fake_send

        gen1 = eng.generate_batched([1, 2, 3, 4], 16, {}, WakeEvent())
        try:
            self.assertEqual(next(gen1), 65)
            # C++ finishes Req 1 on slot 0 while Req 1's slow client has not drained my_q.
            stdout.push("BT 0 66 67 68", "BDONE 0 4 stop 2.0 0 0 1")

            deadline = time.monotonic() + 2.0
            while eng.slot_busy[0] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(eng.slot_busy[0])

            # Req 2 acquires slot 0, runs to completion, and releases slot 0 — all while Req 1 hasn't drained my_q.
            req2_out = list(eng.generate_batched([5, 6, 7, 8], 16, {}, WakeEvent()))
            self.assertEqual([x for x in req2_out if x is not None], [90, 91, 92])
            self.assertFalse(eng.slot_busy[0])

            # Req 1 now wakes up and drains its private my_q at its own pace with ZERO data loss or cross-talk!
            req1_rest = list(gen1)
            self.assertEqual([x for x in req1_rest if x is not None], [66, 67, 68])
            self.assertEqual(eng.last["generated"], 4)
            self.assertEqual(eng.last["finish"], "stop")
            self.assertNotIn("BSTOP 0", sent)
            self.assertFalse(eng.slot_busy[0])
        finally:
            stdout.close()

    def test_late_cancel_mid_bt_window_after_bdone_never_bstops_req2(self):
        eng, stdout = _make_batched_engine(slots=1, continuous=True, with_reader=True)
        sent: list[str] = []
        req2_admitted = threading.Event()
        handle_seq = [0]

        def hold(ids, emb, expected_gen=None):
            handle_seq[0] += 1
            return handle_seq[0], len(ids), eng.gen

        def fake_send(cmd, target=None):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                h = cmd.split()[1]
                stdout.push(f"PMATCH {h} 0:0")
            elif cmd.startswith("BGEN "):
                if "#1" in cmd:
                    stdout.push("T 65", "DONE 1 4 1.0 1.0 length 0 0 0", "BADM 0 1")
                else:
                    stdout.push("T 80", "DONE 1 4 1.0 1.0 length 0 0 0", "BADM 0 1")
                    req2_admitted.set()

        eng._hold_prompt = hold
        eng._send = fake_send

        cancel1 = WakeEvent()
        gen1 = eng.generate_batched([1, 2, 3, 4], 16, {}, cancel1)
        try:
            self.assertEqual(next(gen1), 65)
            # Push a multi-token BT window and BDONE together, then consume only the first token of the BT window.
            stdout.push("BT 0 66 67 68", "BDONE 0 4 stop 2.0 0 0 1")
            self.assertEqual(next(gen1), 66)

            deadline = time.monotonic() + 2.0
            while eng.slot_busy[0] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(eng.slot_busy[0])

            # Req 2 takes slot 0 while Req 1 is paused mid-BT window (between tokens 66 and 67).
            req2_out: list = []
            req2_done = threading.Event()

            def run_req2():
                req2_out.extend(eng.generate_batched([5, 6, 7, 8], 16, {}, WakeEvent()))
                req2_done.set()

            t2 = threading.Thread(target=run_req2, daemon=True)
            t2.start()
            self.assertTrue(req2_admitted.wait(timeout=2.0))
            deadline = time.monotonic() + 2.0
            while not eng.slot_busy[0] and time.monotonic() < deadline:
                time.sleep(0.005)

            # Cancel Req 1 mid-BT window and step gen1 so it hits the mid-window `if cancel.is_set(): send_bstop()`.
            cancel1.set()
            self.assertEqual(list(gen1), [])
            self.assertNotIn("BSTOP 0", sent, f"mid-window late cancel sent BSTOP 0 to req2! sent={sent}")
            self.assertTrue(eng.slot_busy[0])

            stdout.push("BT 0 81", "BDONE 0 2 stop 1.0 0 0 1")
            self.assertTrue(req2_done.wait(timeout=2.0))
            t2.join(timeout=2.0)
            self.assertEqual([x for x in req2_out if x is not None], [80, 81])
            self.assertNotIn("BSTOP 0", sent)
        finally:
            stdout.close()

    def test_release_slot_when_done_skips_bstop_when_slot_q_already_done(self):
        eng, _ = _make_batched_engine(slots=1, continuous=True, with_reader=False)
        sent: list[str] = []
        eng._send = lambda cmd, target=None: sent.append(cmd)
        old_q = SlotQueue()
        old_q.done = True
        old_q.bdone_fields = ["BDONE", "0", "4", "stop", "2.0"]
        # Simulate Req 2 now owning slot 0 with a fresh SlotQueue.
        eng.slot_q[0] = SlotQueue()
        eng.slot_busy[0] = True
        fields = eng._release_slot_when_done(0, prompt_size=4, cancel=WakeEvent(), born=eng.gen,
                                             received=4, owner=eng._run, slot_q=old_q)
        self.assertEqual(fields, ["BDONE", "0", "4", "stop", "2.0"])
        self.assertEqual(sent, [])
        self.assertTrue(eng.slot_busy[0], "must not clobber Req 2's slot_busy[0]")


if __name__ == "__main__":
    unittest.main()
