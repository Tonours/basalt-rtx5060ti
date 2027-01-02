"""A saved or reset totals file has its own clock, separate from a running service."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from serve.engine.errors import ServerStarting
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.totals import totals_write_file
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class UnloadableEngine(MockEngine):
    def __init__(self, tokenizer):
        super().__init__(tokenizer, "Hello.")
        self.unloads = 0

    def alive(self):
        return not self.unloads

    def unload(self):
        self.unloads += 1


class TotalsUptime(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.started = int(time.time()) - 30
        self.saved_since = self.started - 7200
        self.saved_path = Path(temp.name) / "totals.json"
        totals_write_file(self.saved_path, {"since": self.saved_since, "requests": 12, "written": 500})
        tok = ByteTokenizer()
        self.engine = UnloadableEngine(tok)
        with patch("serve.service_core.time.time", return_value=self.started):
            self.service = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.service.totals_path = str(self.saved_path)
        self.service.load_totals()
        httpd = serve(self.service, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    def test_dialog_targets_its_model_even_after_a_swap(self):
        tok = ByteTokenizer()
        other = Service(UnloadableEngine(tok), tok, ChatTemplate.from_file(TEMPLATE), "other")
        other.totals_path = str(self.saved_path.with_name("other.json"))
        other.requests_done = 45
        router = Router([self.service, other])
        self.addCleanup(router.stop)
        router.current = other
        httpd = serve(router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.request("/api/pricing", {"model": "basalt", "cost_input_per_million": 17})
        self.assertEqual(self.service.cost_input_per_million, 17)
        self.assertNotEqual(other.cost_input_per_million, 17)
        self.request("/api/totals-reset", {"model": "basalt"})
        self.assertEqual(self.service.requests_done, 0)
        self.assertEqual(other.requests_done, 45)
        for path in ("/api/pricing", "/api/totals-reset"):
            with patch.object(router, "await_model", side_effect=ServerStarting("still starting")) as wait:
                with self.assertRaises(HTTPError) as starting:
                    self.request(path, {"model": "loading"})
                self.assertEqual(starting.exception.code, 503)
                wait.assert_called_once_with("loading")
            with self.assertRaises(HTTPError) as error:
                self.request(path, {"model": "gone"})
            self.assertEqual(error.exception.code, 404)
            for name in (None, "", 0):
                with self.assertRaises(HTTPError) as invalid:
                    self.request(path, {"model": name})
                self.assertEqual(invalid.exception.code, 400)
        self.assertEqual(other.requests_done, 45)

    def test_totals_recover_after_access_denied(self):
        service = self.service
        with service.status_lock:
            with patch("serve.totals.os.replace", side_effect=PermissionError("file in use")) as replace, \
                    patch("serve.service_core.print") as warning:
                for count in (13, 14):
                    service.requests_done = count
                    service._save_totals()
                self.assertEqual(replace.call_count, 2)
                warning.assert_called_once()
            self.assertEqual(json.loads(self.saved_path.read_text())["requests"], 12)
            self.assertEqual(list(self.saved_path.parent.glob("*.tmp")), [])
            service.requests_done = 15
            service._save_totals()
            self.assertEqual(json.loads(self.saved_path.read_text())["requests"], 15)

    def test_totals_still_stop_on_disk_error(self):
        with self.service.status_lock, patch("serve.totals.os.replace", side_effect=OSError("disk full")) as replace:
            self.service._save_totals()
            self.service._save_totals()
            replace.assert_called_once()

    def test_loaded_totals_keep_the_counts_and_their_earlier_date(self):
        status = self.request("/v1/status")
        self.assertEqual(status["started"], self.started)
        self.assertGreaterEqual(status["uptime_s"], 30)
        self.assertLess(status["uptime_s"], 7200)
        self.assertEqual(self.request("/v1/models")["data"][0]["created"], self.started)
        metrics = self.request("/metrics")
        self.assertEqual(metrics["started"], self.started)
        self.assertEqual(metrics["totals"]["since"], self.saved_since)
        self.assertEqual(metrics["totals"]["requests"], 12)
        self.assertEqual(metrics["totals"]["written"], 500)
        priced = self.request("/api/pricing", {"cost_input_per_million": 2})["totals"]
        self.assertEqual(priced["since"], self.saved_since)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["since"], self.saved_since)

    def test_large_finite_rate_keeps_pricing_and_metrics_valid(self):
        # The saved 500 tokens cost a representable amount even if their count times the rate overflows.
        priced = self.request("/api/pricing", {"cost_output_per_million": 1e308})["totals"]
        self.assertEqual(priced["cost_usd"], 5e304)
        self.assertEqual(self.request("/metrics")["totals"]["cost_usd"], priced["cost_usd"])
        with self.service.status_lock:
            self.service.totals["written"] = 2_000_000
        # Once the cost itself overflows, the rate and counts are still usable.
        priced = self.request("/api/pricing", {})["totals"]
        self.assertIsNone(priced["cost_usd"])
        self.assertEqual(priced["cost_output_per_million"], 1e308)
        self.assertEqual(self.request("/metrics")["totals"], priced)
        self.assertIsNone(json.loads(self.saved_path.read_text())["cost_usd"])

    def test_reset_moves_only_the_totals_clock(self):
        reset_start = int(time.time())
        self.assertEqual(self.request("/api/totals-reset", {})["status"], "reset")
        metrics = self.request("/metrics")
        self.assertEqual(metrics["totals"]["requests"], 0)
        self.assertGreaterEqual(metrics["totals"]["since"], reset_start)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["since"], metrics["totals"]["since"])
        self.assertEqual(self.request("/v1/status")["started"], self.started)
        self.assertEqual(metrics["started"], self.started)

    def test_saved_totals_do_not_make_a_new_engine_idle(self):
        self.assertEqual(self.service.unload(idle_for=720), "busy")
        self.assertEqual(self.engine.unloads, 0)

    def test_totals_write_runs_outside_status_lock_and_skips_stale_snapshots(self):
        import threading
        lock_states = []
        orig_write = totals_write_file

        def spy_write(path, data):
            lock_states.append(self.service.status_lock.locked())
            return orig_write(path, data)

        with patch("serve.totals.totals_write_file", side_effect=spy_write):
            st = {"busy": True, "started": time.time(), "pass_counts": {}}
            self.service._settle_request(
                st, False, "/v1/chat/completions", ids=[1, 2, 3], n=4, finish="stop",
                cancel=threading.Event(), before=None, reused0=None, prompt_ms0=None,
                arrived=time.time(), admitted=time.time(), kv_refused=None,
                cut_thinking=False, raw_ids=None,
            )
        self.assertEqual(lock_states, [False])
        saved = json.loads(self.saved_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["requests"], 13)

        # Out-of-order delayed write with an older sequence number must not overwrite newer totals.
        with self.service.status_lock:
            self.service.requests_done = 20
            older = self.service._snapshot_totals()
            self.service.requests_done = 25
            newer = self.service._snapshot_totals()
        self.service._write_totals(newer)
        self.service._write_totals(older)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 25)

    def test_totals_reset_flushes_pending_request_before_archiving(self):
        # Disk has 12 requests; request 13 has updated memory and taken a snapshot not yet persisted.
        with self.service.status_lock:
            self.service.requests_done = 13
            self.service.totals["written"] = 999
            pending13 = self.service._snapshot_totals()
        prev = self.service.reset_totals()
        self.assertIsNotNone(prev)
        archived = json.loads(prev.read_text(encoding="utf-8"))
        self.assertEqual(archived["requests"], 13)
        self.assertEqual(archived["written"], 999)
        # Late write of request 13 must be ignored so the reset window remains at 0.
        self.service._write_totals(pending13)
        fresh = json.loads(self.saved_path.read_text(encoding="utf-8"))
        self.assertEqual(fresh["requests"], 0)
        self.assertEqual(fresh["written"], 0)

    def test_totals_reset_aborts_on_transient_flush_failure_and_recovers(self):
        with self.service.status_lock:
            self.service.requests_done = 13
            self.service.totals["written"] = 999
            pending13 = self.service._snapshot_totals()
        with patch("serve.totals.totals_write_file", side_effect=PermissionError("busy")):
            with self.assertRaises(OSError):
                self.service.reset_totals()
        # Counters and active file remain intact (nothing archived or zeroed) after failed flush.
        self.assertEqual(self.service.requests_done, 13)
        self.assertEqual(self.service.totals["written"], 999)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 12)
        # Once the transient error clears, reset flushes request 13, archives it, and zeroes live totals.
        prev = self.service.reset_totals()
        self.assertIsNotNone(prev)
        self.assertEqual(json.loads(prev.read_text(encoding="utf-8"))["requests"], 13)
        self.service._write_totals(pending13)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 0)

    def test_totals_reset_rolls_back_when_fresh_write_fails(self):
        orig_write = totals_write_file
        calls = [0]

        def fail_second(path, data):
            calls[0] += 1
            if calls[0] == 2:
                raise PermissionError("locked")
            return orig_write(path, data)

        # Pre-existing .prev.json archive must also survive a failed reset intact.
        prev_path = self.saved_path.with_suffix(".prev.json")
        prev_path.write_text(json.dumps({"requests": 4, "since": 1000}), encoding="utf-8")
        with self.service.status_lock:
            self.service.requests_done = 13
            self.service._snapshot_totals()
        with patch("serve.totals.totals_write_file", side_effect=fail_second), \
             patch("builtins.print", side_effect=BrokenPipeError("pipe closed")):
            with self.assertRaises(OSError):
                self.service.reset_totals()
        # Live counters, active file (request 13), and existing .prev.json (request 4) all remain intact.
        self.assertEqual(self.service.requests_done, 13)
        self.assertTrue(self.saved_path.exists())
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 13)
        self.assertEqual(json.loads(prev_path.read_text(encoding="utf-8"))["requests"], 4)

    def test_totals_reset_aborts_when_archive_replace_fails(self):
        prev_path = self.saved_path.with_suffix(".prev.json")
        prev_path.write_text(json.dumps({"requests": 4, "since": 1000}), encoding="utf-8")
        with self.service.status_lock:
            self.service.requests_done = 13
            self.service._snapshot_totals()
        with patch("serve.totals.totals_reset_file", side_effect=PermissionError("archive locked")):
            with self.assertRaises(OSError):
                self.service.reset_totals()
        self.assertEqual(self.service.requests_done, 13)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 13)
        self.assertEqual(json.loads(prev_path.read_text(encoding="utf-8"))["requests"], 4)

    def test_totals_reset_recovers_after_enospc_and_preserves_archive_on_double_failure(self):
        import errno, os
        prev_path = self.saved_path.with_suffix(".prev.json")
        prev_path.write_text(json.dumps({"requests": 4, "since": 1000}), encoding="utf-8")
        # 1. Transient ENOSPC during background write sets _totals_broken; explicit reset still retries and recovers.
        with self.service.status_lock:
            self.service.requests_done = 13
            snap13 = self.service._snapshot_totals()
        with patch("serve.totals.totals_write_file", side_effect=OSError(errno.ENOSPC, "no space")):
            self.service._write_totals(snap13)
            self.assertTrue(self.service._totals_broken)
            with self.assertRaises(OSError):
                self.service.reset_totals()
        self.assertEqual(self.service.requests_done, 13)
        # 2. Double failure: fresh write fails AND restoring active fails -> .prev.json keeps request 13 (not overwritten by 4).
        orig_write = totals_write_file
        orig_replace = os.replace
        writes = [0]

        def fail_second_write(path, data):
            writes[0] += 1
            if writes[0] == 2:
                raise PermissionError("active write denied")
            return orig_write(path, data)

        def fail_active_restore(src, dst):
            if str(src) == str(prev_path) and str(dst) == str(self.saved_path):
                raise PermissionError("active restore denied")
            return orig_replace(src, dst)

        with patch("serve.totals.totals_write_file", side_effect=fail_second_write), \
             patch("os.replace", side_effect=fail_active_restore):
            with self.assertRaises(OSError):
                self.service.reset_totals()
        self.assertEqual(self.service.requests_done, 13)
        self.assertEqual(json.loads(prev_path.read_text(encoding="utf-8"))["requests"], 13)
        # 3. Once disk clears, explicit reset succeeds and clears _totals_broken.
        prev = self.service.reset_totals()
        self.assertIsNotNone(prev)
        self.assertFalse(self.service._totals_broken)
        self.assertEqual(json.loads(prev.read_text(encoding="utf-8"))["requests"], 13)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 0)

    def test_settle_request_flushes_totals_even_when_logging_raises(self):
        import threading
        with patch("builtins.print", side_effect=BrokenPipeError("pipe closed")):
            st = {"busy": True, "started": time.time(), "pass_counts": {}, "tail": "x", "tool": "y"}
            self.service.live_reqs[id(st)] = (st, threading.Event())
            self.service.status.update(busy=True, tail="x", tool="y")
            with self.assertRaises(BrokenPipeError):
                self.service._settle_request(
                    st, True, "/v1/chat/completions", ids=[1, 2, 3], n=4, finish="stop",
                    cancel=threading.Event(), before=None, reused0=None, prompt_ms0=None,
                    arrived=time.time(), admitted=time.time(), kv_refused=None,
                    cut_thinking=False, raw_ids=None,
                )
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["requests"], 13)
        self.assertFalse(st["busy"])
        self.assertNotIn("tail", st)
        self.assertNotIn("tool", st)
        self.assertNotIn(id(st), self.service.live_reqs)
        self.assertFalse(self.service.status["busy"])
