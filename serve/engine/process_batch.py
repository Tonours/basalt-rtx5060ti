"""A batched run: several requests decoded together in the engine's slots."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied
from serve.engine.process_control import (DeadlinePassed, ProgressDeadline, ProgressPump, WakeEvent,
                                          _CombinedEvent, _CtlOutcome, _NO_LINE, _WAKE, _attach_wake)
from serve.engine.process_run import SlotQueue
from serve.prompt import ADAPTER_KEY, PromptContinuation, PromptText, room_error


SLOT_MARGIN = 8       # tokens the engine keeps free in a slot's context beyond prompt and answer
SLOT_BEAT_S = 10.0    # heartbeat while waiting for admission to a busy batch


@dataclass
class BatchStats:
    """The request owns its DONE figures, even when another thread closes its stream."""
    last: dict = field(default_factory=dict)
    request_passes: list | None = None
    read_ms: float = 0.0
    read_tokens: int | None = None
    net_read: tuple[float, int] | None = None


@dataclass
class BatchRuns:
    """Request counters that survive a handover from solo to a slot or back."""
    last0: dict | None
    state: object
    carry: list[int] = field(default_factory=lambda: [0, 0, 0])  # accepted drafts, offered drafts, windows
    first: list[int] = field(default_factory=list)              # initial cached prefix, furthest prompt position
    totals: dict = field(default_factory=lambda: {
        "prompt_tokens": None, "generated": 0, "decode_ms": 0.0, "carried_last": None,
    })

    def has_result(self) -> bool:
        return isinstance(self.state.last, dict) and self.state.last is not self.last0


@dataclass(frozen=True)
class SlotDrain:
    """Only this child can finish the interrupted slot, including the whole last BT window."""
    slot: int
    owner: object
    generation: int
    prompt_size: int
    received: int
    slot_q: object = None


class EngineBatch:
    """ProcessEngine's batched generation."""

    @property
    def _batch_stats(self) -> BatchStats:
        tl = self._tl
        if not hasattr(tl, "stats"):
            tl.stats = BatchStats()
        return tl.stats

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                         pin_session=False, stamps=None):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one (BYIELD). An early-leaving consumer is STOPped/BSTOPped and drained. The prompt
        goes to the engine once, as a text it tokenizes or as ids, and every run of the request names it by handle."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self._reset_read()
        self._reset_windows()
        scope = stamps.get("_prompt_scope") if isinstance(stamps, dict) else None
        cont = ids if isinstance(ids, PromptContinuation) else None
        base_ids = cont.base if cont is not None else ids
        initial_extra = cont.tail if cont is not None else ()
        keep_handle = scope is not None and isinstance(base_ids, PromptText) and not embeddings
        reused = (cont is not None and keep_handle and scope.get("base") is base_ids
                  and scope.get("held") is not None and scope.get("permit") is not None
                  and base_ids.n is not None
                  and scope["held"]["gen"] == self.gen and not getattr(self, "starting", False))
        if reused:
            held, permit, n = scope["held"], scope["permit"], base_ids.n
            owned_by_scope = True
        else:
            if cont is not None and scope is not None and (scope.get("held") is not None or scope.get("permit") is not None):
                # Engine restarted between passes: release the stale handle/permit before re-holding base text.
                old_held = scope.pop("held", None)
                old_permit = scope.pop("permit", None)
                scope.pop("base", None)
                stamps.pop("_prompt_held", None)
                try:
                    if old_held is not None:
                        self._prefix_release(old_held)
                        self._free_prompt(old_held)
                finally:
                    if old_permit is not None:
                        self._release_prompt(old_permit)
            permit = yield from self._reserve_prompt(cancel)
            if permit is None:
                return
            held = None
            owned_by_scope = False
        try:
            if not reused:
                held, n = self._begin_prefix(base_ids, embeddings, sampling, session, pin_session,
                                             expected_gen=self.prompt_permits[permit])
                held["permit"] = permit
                if keep_handle:
                    scope.update(held=held, permit=permit, base=base_ids)
                    stamps["_prompt_held"] = held
                    owned_by_scope = True
                if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                    max_new = ids.settle(n, int(max_new), self.max_context)
                    yield None
                if not (yield from self._wait_prefix(held.get("flight"), cancel)):
                    return
            yield from self._generate_batched(base_ids, held, n, max_new, sampling, cancel, embeddings, session,
                                              stop_soon, pin_session=pin_session, stamps=stamps,
                                              initial_extra=initial_extra)
        finally:
            try:
                if held is not None:
                    self._prefix_release(held)
                    held.pop("flight", None)
                    if not owned_by_scope:
                        self._free_prompt(held)
            finally:
                if not owned_by_scope:
                    self._release_prompt(permit)

    def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                          pin_session=False, stamps=None, initial_extra=()):
        keys = self.sampling_keys(sampling or {})
        if isinstance(ids, PromptText) and ids.clip and " clip=1" not in keys:
            keys += " clip=1"
        out: list[int] = []
        cap_limit = left = int(max_new)
        eff_prompt: int | None = None
        eff_cap_seen = False
        resume_synced = False
        base_extra: list[int] = list(initial_extra)
        extra: list[int] = list(base_extra)   # continuation tail plus tokens generated by earlier runs of this pass
        meet, epoch = [], []          # per slot: the tokens of the prompt it covers, and the slot's epoch when it said so
        turns = set()                 # a match of the latest turn belongs to this prompt and epoch only
        adapter = (sampling or {}).get(ADAPTER_KEY) or ""
        handle = held["handle"]

        def attach(match: bool = True) -> None:       # the control lines are held: the prompt on this engine, and what its slots cover of it
            nonlocal handle, meet, epoch, turns
            if held["gen"] != self.gen or getattr(self, "starting", False):
                raise EngineDied("the engine restarted before this request reached its slot")
            if handle != held["handle"]:
                handle, meet, epoch, turns = held["handle"], [], [], set()
            if match and (not meet or epoch != self.slot_epoch):
                snap = list(self.slot_epoch)
                meet, turns = self._meet(handle, self.gen, adapter) if adapter else self._meet(handle, self.gen)
                epoch = snap

        def gen_keys() -> str:      # a run that continues after tokens were generated tells the grammar where the prompt ends
            return keys + (f" gprompt={n + len(base_extra)}" if out and " grammar=" in keys and " gprompt=" not in keys else "")

        def can_yield() -> bool:
            return not embeddings or self.info.get("prefill_yield_media") == 1

        def size() -> int:
            return n + len(extra)

        def ref() -> str:           # where a GEN line has its ids
            return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")

        def meets() -> list[int]:   # what each slot still covers of the prompt: nothing once the slot changed
            if held["gen"] != self.gen:
                return []
            out_m = [m if b < len(self.slot_epoch) and e == self.slot_epoch[b] else 0
                     for b, (m, e) in enumerate(zip(meet, epoch))]
            if base_extra:
                hint = self.slot_hint(stamps)
                if (hint is not None and hint < len(out_m) and hint < len(self.slot_held)
                        and epoch[hint] == self.slot_epoch[hint] and out_m[hint] >= max(0, n - 1)
                        and self.slot_held[hint] > out_m[hint]):
                    out_m[hint] = min(self.slot_held[hint], size() - 1)
            return out_m

        def note(slot: int) -> None:     # the slot now holds a start of the prompt: its own run's tokens
            meet[slot], epoch[slot] = self.slot_held[slot], self.slot_epoch[slot]

        def to_read() -> int:
            return max(1, size() - (max(meets(), default=0) or self._held_of(held)))

        def behind_read() -> bool:
            # LEFT can arrive or a slot can change while this request waits in the slot line.
            return held["gen"] != self.gen or self._behind_read(to_read())

        def wake_slot():
            with self.slot_cv:
                self.slot_cv.notify_all()

        def pass_room() -> int | None:       # what may still pass this read (None: nothing has)
            return whole - passed if passed else None

        def sync_resume(base_out: int) -> None:
            nonlocal cap_limit, eff_prompt, eff_cap_seen, resume_synced
            if resume_synced:
                return
            pp = self.prompt_progress()
            if not pp.get("cap") and not pp.get("prompt"):
                return
            resume_synced = True
            if pp.get("prompt"):
                eff_prompt = max(1, int(pp["prompt"]) - base_out)
                runs.totals["prompt_tokens"] = eff_prompt
            if pp.get("cap"):
                cap_limit = min(cap_limit, base_out + int(pp["cap"]))
                eff_cap_seen = True
            self._set_resume_effective(eff_prompt, cap_limit if eff_cap_seen else None)
            stamp_eff()

        def stamp_eff() -> None:
            if runs.has_result():
                last = runs.state.last
                if eff_cap_seen:
                    last["effective_cap"] = cap_limit
                if eff_prompt is not None:
                    last["effective_prompt"] = eff_prompt

        holding, born = False, self.gen
        # A failed start can replace the queues without advancing gen. Pin the child when we claim
        # the slot, including a solo reservation that can turn into a batch slot.
        run = None
        slot, slot_gen, reserved, reserved_gen = None, None, None, None
        my_q = None               # this request's private SlotQueue while decoding on `slot`
        active_pump = None        # (thread, abort_ev, outcome_list) while a decoupled control pump owns `self.ctl`
        solo_slot, run0, admit0, run_size = None, 0, 0, 0
        phase = "none"            # solo -> admit -> slot; "none" once the engine is done with it
        ticket, place = None, None
        callbacks = hasattr(cancel, "add_callback")

        def same_child(child_run, generation) -> bool:
            return self._run is child_run and self.gen == generation and not getattr(self, "starting", False)

        def owns(index, generation):    # caller holds slot_cv through the slot update
            return index is not None and same_child(run, generation)

        def restarted():
            nonlocal slot, slot_gen, reserved, reserved_gen, my_q, ticket, meet, epoch, turns, phase
            with self.slot_cv:
                slot_freed = my_q is not None and getattr(my_q, "done", False)
                for owned, generation in ((slot, slot_gen), (reserved, reserved_gen)):
                    if owns(owned, generation) and not (owned == slot and slot_freed):
                        self.slot_busy[owned] = False
                slot, slot_gen, reserved, reserved_gen, my_q = None, None, None, None, None
                if ticket is not None:
                    self.admission.leave(ticket)
                    ticket = None
                if place is not None:
                    self.admission.room_leave(place)
                meet, epoch, turns, phase = [], [], set(), "none"
                self._yielded = None
                self.slot_cv.notify_all()

        def take_control(after_epoch=None):
            covered = max(meets(), default=0)       # what the slots said last, else the engine's answer to LEFT, when it comes
            return (yield from self._take_prefix_control(cancel, max(1, size() - covered), covered == 0, held, ids, embeddings, sampling,
                                                         session, pin_session, after_epoch=after_epoch,
                                                         on_restart=restarted))

        ok = yield from take_control()
        if not ok:
            return
        holding, born = True, self.gen                  # born: engine generation holding the control lines
        stop_sent = False
        place = self.admission.arrive()   # this request's place in the line for KV room
        solo_again = 0
        whole, passed, passing = 0, 0, 0   # tokens this request had to read, of the reads that passed it, of the one passing now
        # _start clears batch while loading. Keep the request's counters through a restart or a
        # close on another thread, without looking them up again on the thread doing the cleanup.
        last0 = self.last
        state = self
        if self.batch:
            state = self._tl.stats = BatchStats(last0, getattr(self._tl, "request_passes", None))
        runs = BatchRuns(last0, state)
        self.read_ms = 0.0             # the prompt-read time of every run this request makes
        self.read_tokens = None        # ... and the prompt tokens read across every run
        self.net_read = None           # ... and the time and tokens of the runs that report a net read
        read_box = SimpleNamespace(state=getattr(self._tl, "state", None),
                                   reading=getattr(self._tl, "reading", False))
        self._tl.read_box = read_box
        ctl_delivered = 0

        def _yielded_snapshot(yielded_pos: int, local_passing: int) -> tuple[tuple, int]:
            pp = self.prompt_progress()
            reached = max(yielded_pos, pp.get("read", 0))
            elapsed = max(runs.state.read_ms, pp.get("ms", 0))
            return (runs.first[0] if runs.first else pp.get("cache", 0), reached, elapsed), max(local_passing, self.PASS_MIN)

        def _drain_pump(target_fn, ctl_q: queue.Queue, abort_ev: WakeEvent, outcome: list[_CtlOutcome]):
            nonlocal holding, active_pump
            pump_thread = threading.Thread(target=target_fn, daemon=True)
            holding = False
            active_pump = (pump_thread, abort_ev, outcome)
            try:
                pump_thread.start()
            except BaseException:
                active_pump = None
                self._release_control()
                raise
            while True:
                tag, payload = ctl_q.get()
                if tag == "ping":
                    yield None
                elif tag == "tok":
                    out.append(payload)
                    yield payload
                else:
                    res = payload
                    break
            pump_thread.join()
            active_pump = None
            return res

        try:
            attach()
            while True:   # loops when a request alone in a slot returns to solo
                if not holding:
                    ok = yield from take_control()
                    if not ok:
                        return
                    holding, born = True, self.gen
                    attach()
                solo_slot = None
                yielded_after_epoch = None
                yielded_read = None
                with self.slot_cv:
                    # With slot 0 as the solo session, a solo run on another slot's state is only possible when the
                    # engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run
                    # would copy its conversation into slot 0 over the one that slot holds) and a lone request is a
                    # batch of one.
                    any_slot = bool(self.info.get("solo_any_slot"))
                    # a continuous engine runs every request in a slot (a lone one's window is the solo window)
                    alone = not any(self.slot_busy) and self.waiting == 0 and getattr(self, "prefix_waiting", 0) == 0 \
                        and getattr(self, "prompt_waiting", 0) == 0 \
                        and (any_slot or not self.info.get("slot0_solo")) \
                        and not self.info.get("continuous")
                    if alone and left > 1 and any_slot:
                        solo_meets = meets()
                        solo_slot = self.pick_slot(solo_meets, size(), session, pin_session, turns,
                                                   self.slot_hint(stamps))
                        if solo_slot is None:
                            alone = False
                        else:
                            self.note_slot_choice(solo_slot, solo_meets, size(), session, turns)
                            self.slot_busy[solo_slot] = True
                            self.claim_slot(solo_slot, session)
                            reserved, reserved_gen, run = solo_slot, self.gen, self._run
                if alone and left > 1:
                    if solo_slot is not None:
                        head = f"SGENI {solo_slot} {left}{gen_keys()} {embeddings}" if embeddings else \
                            f"SGEN {solo_slot} {left}{gen_keys()}"
                    else:
                        head = f"GENI {left}{gen_keys()} {embeddings}" if embeddings else f"GEN {left}{gen_keys()}"
                    self._start_read()
                    resume_synced = False
                    self._send(f"{head} {ref()}")
                    if stamps is not None:                  # a solo run reads the prompt at once
                        stamps.setdefault("admitted", time.time())
                    run0, run_size, reading = len(out), size(), to_read()
                    whole = max(whole, reading)
                    if solo_slot is not None:
                        self._hold(solo_slot, 0)                # the run overwrites what the slot held
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False

                    def others():       # a request waiting moves this one into a slot, if one can ever hold it
                        with self.slot_cv:
                            return (self.waiting > 0 or getattr(self, "prefix_waiting", 0) > 0
                                    or getattr(self, "prompt_waiting", 0) > 0)

                    ctl_q: queue.Queue = queue.Queue()
                    abort_ev = WakeEvent()
                    outcome: list[_CtlOutcome] = []
                    # Snapshot mutable state for the decoupled solo pump; ownership of self.ctl moves to the pump so
                    # a slow client blocked inside `yield` never stalls global admission.
                    pump_reserved, pump_reserved_gen, pump_run = reserved, reserved_gen, run
                    pump_passing = passing

                    def run_solo_pump(_res=pump_reserved, _rgen=pump_reserved_gen, _run=pump_run,
                                      _passing=pump_passing, _solo_slot=solo_slot, _reading=reading,
                                      _run0=run0, _run_size=run_size):
                        self._tl.stats = runs.state
                        self._tl.read_box = read_box
                        solo_toks: list[int] = []
                        yield_sent = False
                        local_res, local_rgen, local_run = _res, _rgen, _run
                        local_passing = _passing
                        res_out: _CtlOutcome | None = None

                        def on_tok(t):
                            self._prefix_ready(held)
                            if not solo_toks:
                                sync_resume(_run0)
                            solo_toks.append(t)
                            ctl_q.put(("tok", t))

                        def ask_solo_yield():
                            nonlocal yield_sent, local_res, local_rgen, local_run, local_passing
                            if (not yield_sent and not solo_toks and can_yield() and
                                    (p := self._shorter_waiting(self._unread(_reading), pass_room(),
                                                                2 if _solo_slot is None else 1))):
                                local_passing = p
                                if _solo_slot is None:
                                    with self.slot_cv:      # slot the partial read will wait in
                                        yield_meets = meets()
                                        local_res = self.pick_slot(yield_meets, _run_size, session, pin_session, turns)
                                        if local_res is not None:
                                            self.note_slot_choice(local_res, yield_meets, _run_size, session, turns)
                                            self.slot_busy[local_res] = True
                                            self.claim_slot(local_res, session)
                                            local_rgen, local_run = self.gen, self._run
                                if local_res is not None:   # (a solo run in a slot parks its read in that slot)
                                    self._send(f"BYIELD {local_res}")
                                    yield_sent = True

                        try:
                            for x in self._control(_CombinedEvent(cancel, abort_ev), on_tok, stop_when=others,
                                                   idle=ask_solo_yield, stop_soon=stop_soon, prompt_len=_run_size,
                                                   born=born):
                                if x is None:
                                    ctl_q.put(("ping", None))
                            if self.gen != born or not self.alive():
                                res_out = _CtlOutcome("gone", received=len(solo_toks))
                            else:
                                yielded, self._yielded = self._yielded, None
                                if yielded is None:
                                    sync_resume(_run0)
                                self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)
                                if yielded is not None and local_res is not None and yielded[0] == local_res:
                                    with self.slot_cv:
                                        if not same_child(local_run, local_rgen):
                                            raise EngineDied("the engine restarted during the request")
                                        self._hold(local_res, yielded[1])
                                        if local_res < len(meet):
                                            note(local_res)
                                        ep = self.ctl_epoch
                                    yread, pdelta = _yielded_snapshot(yielded[1], local_passing)
                                    res_out = _CtlOutcome("solo_yielded", yielded_read=yread, ctl_epoch=ep,
                                                          passed_delta=pdelta, reserved=local_res,
                                                          reserved_gen=local_rgen, run=local_run)
                                else:
                                    if local_res is not None:
                                        with self.slot_cv:
                                            if same_child(local_run, local_rgen):
                                                self._solo_kept(_solo_slot, _run_size, solo_toks,
                                                                cancelled=cancel.is_set())
                                                if _solo_slot is not None:
                                                    if _solo_slot < len(meet):
                                                        note(_solo_slot)
                                                    self.stamp_slot(stamps, _solo_slot)
                                                self.slot_busy[local_res] = False
                                                self.slot_cv.notify_all()
                                    res_out = _CtlOutcome("solo", received=len(solo_toks))
                        except BaseException as exc:
                            self._end_read()
                            if local_res is not None:
                                with self.slot_cv:
                                    if same_child(local_run, local_rgen):
                                        if local_res == _solo_slot:
                                            self._solo_kept(_solo_slot, _run_size, solo_toks,
                                                            cancelled=cancel.is_set())
                                        self.slot_busy[local_res] = False
                                        self.slot_cv.notify_all()
                            res_out = _CtlOutcome("error", exc=exc)
                        finally:
                            if res_out is None:
                                res_out = _CtlOutcome("solo", received=len(solo_toks))
                            outcome.append(res_out)
                            ctl_q.put(("done", res_out))
                            self._release_control()

                    reserved, reserved_gen = None, None
                    res = yield from _drain_pump(run_solo_pump, ctl_q, abort_ev, outcome)
                    if res.kind == "error":
                        ctl_delivered = len(out) - run0
                        phase = "none"
                        raise res.exc
                    if res.kind == "gone":
                        ctl_delivered = len(out) - run0
                        phase = "none"
                        raise EngineDied("the engine restarted during the request")
                    phase = "none"
                    if res.kind == "solo_yielded":
                        if not same_child(res.run, res.reserved_gen):
                            raise EngineDied("the engine restarted during the request")
                        slot, slot_gen, run = res.reserved, res.reserved_gen, res.run
                        yielded_read = res.yielded_read
                        passed += res.passed_delta
                        yielded_after_epoch = res.ctl_epoch
                    if slot is None:
                        finish = runs.state.last.get("finish") if runs.has_result() else None
                        left = cap_limit - len(out)
                        soft = stop_soon is not None and stop_soon.is_set()
                        if cancel.is_set() or soft or left <= 0 or finish in ("stop", "length", "error") or (out and out[-1] in self.eos_ids()):
                            return
                        self._carry_run(runs.carry, runs.first, runs.last0, False, totals=runs.totals, state=runs.state)
                        extra = [*base_extra, *out]         # continues in a batch slot
                ticket = None
                watching = False
                slot_beat = time.monotonic() + SLOT_BEAT_S
                try:
                    while True:
                        if slot is None:
                            # prefer the slot holding this prompt's start, else the longest unused
                            refresh = False
                            while True:
                                with self.slot_cv:
                                    if cancel.is_set():
                                        return
                                    if held["gen"] != self.gen or getattr(self, "starting", False):
                                        if ticket is not None:
                                            self.admission.leave(ticket)
                                            ticket = None
                                        self.admission.room_leave(place)
                                        refresh = True
                                        self.slot_cv.notify_all()
                                        break
                                    if any(not self.slot_busy[b] and self.slot_held[b] > 0
                                           and (b >= len(epoch) or epoch[b] != self.slot_epoch[b])
                                           for b in self.slot_order):
                                        refresh = True
                                        break
                                    # a request not yet entitled to ask for room holds no place in the slot line
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        if ticket is None:
                                            ticket = self.admission.join(session if pin_session else None, behind_read)
                                    elif ticket is not None:
                                        self.admission.leave(ticket)
                                        ticket = None
                                    cur_meets = meets()
                                    slot = self.pick_slot(cur_meets, size(), session, pin_session, turns,
                                                          self.slot_hint(stamps))
                                    if ticket is not None and slot is not None:
                                        busy_sessions = {self.slot_owner[b] for b in self.slot_order
                                                         if self.slot_busy[b] and b in self.slot_owner}
                                        if self.admission.may_go(ticket, busy_sessions):
                                            self.note_slot_choice(slot, cur_meets, size(), session, turns)
                                            self.slot_busy[slot] = True
                                            self.claim_slot(slot, session)
                                            slot_gen, run = self.gen, self._run
                                            self.admission.leave(ticket)
                                            ticket = None
                                            self.slot_cv.notify_all()
                                            break
                                    slot = None
                                    if holding:
                                        # never wait for a slot holding the control lines: a read that gave way
                                        # waits in its slot for them, and only its end frees that slot
                                        self.admitting = max(0, getattr(self, "admitting", 0) - 1)
                                        self.ctl.release()
                                        holding = False
                                        self.slot_cv.notify_all()
                                    if watching or not callbacks:
                                        left_s = slot_beat - time.monotonic()
                                        if left_s > 0:
                                            self.slot_cv.wait(timeout=left_s if watching else min(0.5, left_s))
                                            continue
                                # Neither registration (which may wake immediately) nor a
                                # heartbeat holds a lock. Recheck eligibility with the same ticket.
                                if callbacks and not watching:
                                    cancel.add_callback(wake_slot)
                                    watching = True
                                    continue
                                yield None
                                slot_beat = time.monotonic() + SLOT_BEAT_S
                            if refresh:
                                if holding and (held["gen"] != self.gen or getattr(self, "starting", False)):
                                    self._release_control()
                                    holding = False
                                if not holding:
                                    ok = yield from take_control()
                                    if not ok:
                                        return
                                    holding, born = True, self.gen
                                attach()
                                continue
                        if not holding:                         # waited for the slot or gave way: take ctl again
                            ok = yield from take_control(after_epoch=yielded_after_epoch)
                            yielded_after_epoch = None
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen, my_q = None, None, None
                                self._yielded = None
                                continue
                        slot_ctx = int((self.info or {}).get("slot_context") or 0) or self.max_context
                        room = slot_ctx - size() - SLOT_MARGIN
                        left = cap_limit - len(out)
                        if left < 1 or room < 1:
                            if out or left < 1:
                                return
                            raise room_error(size(), slot_ctx)
                        left = min(left, room)                  # the slot's room
                        prompt_size = size()

                        def on_bdone(b, f, _slot=slot, _gen=slot_gen, _run=run, _psize=prompt_size):
                            if not same_child(_run, _gen):
                                return
                            self._note_bdone(_slot, f)
                            generated = int(f[2]) if len(f) >= 3 and f[2].isdigit() else 0
                            self._hold(_slot, _psize + generated - 1 if generated else 0, cancelled=cancel.is_set())
                            if _slot < len(meet):
                                note(_slot)
                            self.stamp_slot(stamps, _slot)
                            self.slot_used[_slot] = time.time()
                            self.slot_busy[_slot] = False

                        with self.slot_cv:
                            if not owns(slot, slot_gen):
                                raise EngineDied("the engine restarted during the request")
                            existing = run.slot_q[slot]
                            if type(existing) in (SlotQueue, queue.Queue):
                                my_q = SlotQueue()
                                my_q.on_bdone = on_bdone
                                run.slot_q[slot] = my_q
                            else:
                                while not existing.empty():
                                    existing.get_nowait()
                                my_q = existing
                            # A peer handing its prompt to the engine has not joined _take_control yet.
                            # Include it in the first admission without delaying a lone request.
                            incoming = (not out and self.info.get("continuous") and self.batch > 1
                                        and self.prompt_lock.locked() and sum(self.slot_busy) == 1)
                            more = " more=1" if self.waiting or incoming else ""
                        head = (f"BGENI {slot} {left}{gen_keys()}{more} {embeddings}" if embeddings
                                else f"BGEN {slot} {left}{gen_keys()}{more}")
                        self._start_read(yielded_read if not out else None)
                        resume_synced = False
                        admit0 = len(out)
                        self._send(f"{head} {ref()}")
                        # admitted from here, unless the KV pool sends it back to wait (below)
                        stamped = stamps is not None and "admitted" not in stamps
                        if stamped:
                            stamps["admitted"] = time.time()
                        reading = to_read()
                        whole = max(whole, reading)
                        self._hold(slot, 0)                     # admission overwrites the slot
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False

                        ctl_q = queue.Queue()
                        abort_ev = WakeEvent()
                        outcome = []

                        def run_admit_pump(_slot=slot, _gen=slot_gen, _run=run, _my_q=my_q,
                                           _reading=reading, _admit0=admit0, _psize=prompt_size,
                                           _passing=passing):
                            self._tl.stats = runs.state
                            self._tl.read_box = read_box
                            admit_toks: list[int] = []
                            asked = False
                            local_passing = _passing
                            res_out: _CtlOutcome | None = None

                            def on_tok(t):
                                self._prefix_ready(held)
                                if not admit_toks:
                                    sync_resume(_admit0)
                                admit_toks.append(t)
                                ctl_q.put(("tok", t))

                            def ask_yield():    # a shorter request waits: the read gives way at its next chunk boundary
                                nonlocal asked, local_passing
                                # A resumed request can have displayed more than the current engine has read.
                                progress = self.progress
                                if progress:
                                    self._prefix_read(held, progress[0])
                                if (not asked and can_yield() and not self._ends_soon(_reading) and
                                        (p := self._shorter_waiting(self._unread(_reading), pass_room()))):
                                    local_passing = p
                                    self._send(f"BYIELD {_slot}")
                                    asked = True

                            try:
                                for x in self._control(_CombinedEvent(cancel, abort_ev), on_tok,
                                                       idle=ask_yield, prompt_len=_psize, born=born):
                                    if x is None:
                                        ctl_q.put(("ping", None))
                                if self.gen != born or not self.alive():
                                    res_out = _CtlOutcome("gone", received=len(admit_toks))
                                else:
                                    ctl_res = self._ctl_result
                                    yielded, self._yielded = self._yielded, None
                                    if ctl_res and ctl_res[0] == "wait":
                                        self._prefix_release(held)
                                        self._reset_read()
                                        with self.slot_cv:
                                            if not same_child(_run, _gen):
                                                raise EngineDied("the engine restarted during the request")
                                            self.admission.room_refused(place, self.slot_ends)
                                            self.slot_busy[_slot] = False
                                            self.slot_cv.notify_all()
                                        res_out = _CtlOutcome("wait")
                                    else:
                                        cont_flag = bool(ctl_res and ctl_res[1])
                                        yielded_here = (not cont_flag and yielded is not None and yielded[0] == _slot
                                                        and not cancel.is_set() and not abort_ev.is_set())
                                        if not yielded_here:
                                            sync_resume(_admit0)
                                        self._note_first_reused(runs.first, runs.last0, runs.totals,
                                                                base=runs.state.last)
                                        if yielded_here:
                                            with self.slot_cv:
                                                if not same_child(_run, _gen):
                                                    raise EngineDied("the engine restarted during the request")
                                                self._hold(_slot, yielded[1])
                                                if _slot < len(meet):
                                                    note(_slot)
                                                ep = self.ctl_epoch
                                            yread, pdelta = _yielded_snapshot(yielded[1], local_passing)
                                            res_out = _CtlOutcome("yielded", yielded_read=yread, ctl_epoch=ep,
                                                                  passed_delta=pdelta)
                                        else:
                                            if not cont_flag:
                                                # C++ finished on token 0 (BADM <slot> 0): free the slot before the
                                                # slow consumer finishes receiving token 0.
                                                with self.slot_cv:
                                                    if same_child(_run, _gen) and not getattr(_my_q, "done", False):
                                                        self.slot_used[_slot] = time.time()
                                                        self.slot_busy[_slot] = False
                                                        self.slot_cv.notify_all()
                                            res_out = _CtlOutcome("badm", cont=cont_flag, received=len(admit_toks))
                            except BaseException as exc:
                                self._end_read()
                                res_out = _CtlOutcome("error", exc=exc)
                            finally:
                                if res_out is None:
                                    res_out = _CtlOutcome("badm", cont=False, received=len(admit_toks))
                                outcome.append(res_out)
                                ctl_q.put(("done", res_out))
                                self._release_control()

                        res = yield from _drain_pump(run_admit_pump, ctl_q, abort_ev, outcome)
                        if res.kind == "error":
                            ctl_delivered = len(out) - admit0
                            phase = "none"
                            raise res.exc
                        if res.kind == "gone":
                            ctl_delivered = len(out) - admit0
                            phase = "none"
                            raise EngineDied("the engine restarted during the request")
                        if res.kind == "wait":
                            phase = "none"
                            if stamped:                         # it waits again: not admitted yet
                                stamps.pop("admitted", None)
                            slot, slot_gen, my_q = None, None, None
                            if self.gen != born:
                                raise EngineDied("the engine restarted during the request")
                            beat = time.monotonic()
                            while not cancel.is_set():
                                with self.slot_cv:
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        break
                                    self.slot_cv.wait(timeout=1.0)
                                if time.monotonic() - beat >= 10.0:
                                    beat = time.monotonic()
                                    yield None
                            if cancel.is_set():
                                return
                            if held["gen"] == self.gen:
                                # the engine holds a bounded number of prompts and newer requests' may have pushed this
                                # one out while it waited: it is held again before the request asks again, and before
                                # the old handle goes, so a read of it that gave way waits for the new one
                                old_held = dict(held)
                                handle, _, generation = self._hold_prompt(ids, embeddings, expected_gen=held["gen"])
                                held.update(handle=handle, gen=generation)
                                self._free_prompt(old_held)
                            continue
                        if res.kind == "yielded":
                            phase = "none"
                            yielded_read = res.yielded_read
                            passed += res.passed_delta
                            yielded_after_epoch = res.ctl_epoch
                            continue                            # gave way: retry after the shorter request
                        cont = res.cont
                        received = res.received
                        phase = "slot" if cont else "none"
                        if not cont:
                            slot, slot_gen, my_q = None, None, None
                        break
                finally:
                    if watching:
                        cancel.remove_callback(wake_slot)
                    with self.slot_cv:
                        if ticket is not None:
                            self.admission.leave(ticket)
                        self.admission.room_leave(place)
                        self.slot_cv.notify_all()
                if holding:
                    self._release_control()
                    holding = False
                if not cont:
                    return
                going_solo = False
                slot_lp: list = []                       # BP lines waiting for their BT line
                # Slot numbers are reused after a restart. Keep the queue and every BSTOP on the same child.
                if not owns(slot, slot_gen):
                    raise EngineDied("the engine restarted during the request")
                target = run.proc, run.wlock
                slot_q = my_q
                clock = ProgressDeadline(self.silence_s)
                pump = ProgressPump(slot_q, clock, lambda: run.batch_progress)
                beat = time.monotonic()
                detach_cancel = _attach_wake(cancel, slot_q)
                detach_stop = _attach_wake(stop_soon, slot_q)

                def send_bstop(mark_solo: bool = False) -> bool:
                    """Send BSTOP for `slot` only while this request still owns the live C++ slot."""
                    nonlocal stop_sent, going_solo
                    if stop_sent or going_solo:
                        return False
                    with self.slot_cv:
                        if getattr(slot_q, "done", False) or not owns(slot, slot_gen) or run.slot_q[slot] is not slot_q:
                            return False
                        self._send(f"BSTOP {slot}", target=target)
                        if mark_solo:
                            going_solo = True
                        else:
                            stop_sent = True
                        return True

                try:
                    while True:
                        if stop_soon is not None and stop_soon.is_set():
                            send_bstop()                        # the windows under way still come, then BDONE
                        if cancel.is_set():
                            send_bstop()
                        try:
                            line = pump.next()
                        except DeadlinePassed:
                            raise self._batch_timeout(target[0], f"the engine stopped answering batch slot {slot}")
                        if self._run is not run:
                            raise EngineDied("the engine restarted during the request")
                        if line is _NO_LINE:               # no line within the wait: heartbeat/cancel only
                            if cancel.is_set():
                                send_bstop()
                            if time.monotonic() - beat >= 10.0:
                                beat = time.monotonic()
                                yield None
                            continue
                        if line is _WAKE:
                            continue
                        beat = time.monotonic()
                        pump.note_line()
                        if line is None:
                            raise self._died()
                        if line.startswith("BP "):                  # a kept pick's logprobs, ahead of its BT line
                            slot_lp.append(logprob_line(line.split()[2:]))
                            continue
                        if line.startswith("BT "):
                            self._prefix_ready(held)
                            f = line.split()
                            tokens = f[2:]
                            received += len(tokens)   # the consumer can close partway through this window
                            clock.window(len(tokens))           # a window with tokens: genuine progress
                            self._count_window(len(tokens))
                            lps, slot_lp[:] = list(slot_lp), []
                            tok_ids = [int(x) for x in tokens]
                            burst_state = self._burst_state()
                            n_tok = len(tok_ids)
                            try:
                                for k, t in enumerate(tok_ids):   # a window's tokens for this slot, in order
                                    t = logprob_token(t, lps[k] if k < len(lps) else None)
                                    out.append(t)
                                    if cancel.is_set():
                                        send_bstop()
                                        continue
                                    burst_state.more = (k + 1 < n_tok)
                                    yield t
                                    if self._run is not run:      # a client may pause partway through a window
                                        raise EngineDied("the engine restarted during the request")
                            finally:
                                burst_state.more = False
                            if not going_solo and not stop_sent and not cancel.is_set() and \
                                    self._may_go_solo(cap_limit - len(out), solo_again, embeddings):
                                send_bstop(mark_solo=True)         # alone now: continue solo
                        elif line.startswith("BDONE "):
                            f = line.split()
                            with self.slot_cv:
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                phase = "none"
                                slot_done = getattr(slot_q, "done", False)
                                if not slot_done:
                                    self._note_bdone(slot, f)
                                    # the slot holds the prompt and every token fed (all but the last)
                                    self._hold(slot, size() + received - 1 if received else 0, cancelled=cancel.is_set())
                                    if slot < len(meet):
                                        note(slot)
                                    self.stamp_slot(stamps, slot)   # this request's next pass looks for its conversation here
                                self._bdone_last(f)
                                self._check_bdone(slot, f, received, cancel.is_set(), stop_sent or going_solo)
                            again = (going_solo and f[3] == "cancel" and not cancel.is_set() and len(out) < cap_limit
                                     and not (out and out[-1] in self.eos_ids())
                                     and not (stop_soon is not None and stop_soon.is_set()))
                            if again:
                                self._carry_run(runs.carry, runs.first, runs.last0, False, totals=runs.totals, state=runs.state)
                                # continue on the solo path
                                with self.slot_cv:
                                    if owns(slot, slot_gen) and not slot_done:
                                        self.slot_used[slot] = time.time()
                                        self.slot_busy[slot] = False
                                        self.slot_cv.notify_all()
                                slot, slot_gen, my_q = None, None, None
                                extra, left = [*base_extra, *out], cap_limit - len(out)
                                solo_again += 1
                                break
                            if slot_done:
                                slot, slot_gen, my_q = None, None, None
                            return
                finally:
                    detach_cancel()
                    detach_stop()
        except EngineDied:
            if phase == "slot":                   # the admission DONE predates every BT window
                phase = "none"
                if runs.has_result():
                    runs.state.last = self._slot_result(runs.state.last, received, "error")
            raise
        finally:
            drain = None
            delivered = ctl_delivered or (len(out) - run0 if phase == "solo" else len(out) - admit0 if phase == "admit" else 0)
            try:
                if active_pump is not None:
                    pump_thread, abort_ev, outcome = active_pump
                    abort_ev.set()
                    pump_thread.join()
                    active_pump = None
                    res = outcome[0] if outcome else None
                    if res is not None and res.kind == "badm" and res.cont:
                        received = res.received
                        phase = "slot"
                    else:
                        phase = "none"
                        if res is not None and res.kind in ("badm", "wait"):
                            slot, slot_gen, my_q = None, None, None
                        elif res is not None and res.kind == "solo_yielded":
                            slot, slot_gen, run = res.reserved, res.reserved_gen, res.run
            finally:
                if holding:
                    self._release_control()
                    holding = False
                with self.slot_cv:
                    if owns(reserved, reserved_gen):
                        if reserved == solo_slot:
                            self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                        self.slot_busy[reserved] = False
                        self.slot_cv.notify_all()
                    slot_freed = my_q is not None and getattr(my_q, "done", False)
                    if owns(slot, slot_gen) and not slot_freed:
                        self.slot_used[slot] = time.time()
                        if phase == "slot":
                            self._hold(slot, 0)
                            drain = SlotDrain(slot, run, slot_gen, size(), received, my_q)
                        else:
                            self.slot_busy[slot] = False
                            self.slot_cv.notify_all()
                    elif slot_freed and phase == "slot":
                        # C++ already emitted BDONE and read_output released slot_busy[slot]; settle our own
                        # counters without touching the slot or sending BSTOP to a newer request on `slot`.
                        phase = "none"
                        bdone_f = getattr(my_q, "bdone_fields", None)
                        if bdone_f is not None and runs.has_result():
                            runs.state.last = self._bdone_last(bdone_f, base=runs.state.last)
                    elif phase == "slot" and runs.has_result():
                        # A restart while suspended at yield leaves only the old child's admission and BT windows.
                        runs.state.last = self._slot_result(runs.state.last, received, "cancel")
            # A restarted child cannot send DONE for a continuation. Count the tokens
            # already delivered only if the last record still belongs to the previous pass.
            if delivered and runs.state.last is runs.totals["carried_last"]:
                runs.totals["generated"] += delivered
                runs.state.last["finish"] = "cancel" if cancel.is_set() else "error"
            # Wait outside slot_cv. The reader needs it to deliver BDONE.
            try:
                self._finish_batch(runs, drain, cancel, stamp_eff)
            finally:
                self._tl.state = read_box.state
                self._tl.reading = read_box.reading
                self._tl.read_box = None

    def _finish_batch(self, runs: BatchRuns, drain: SlotDrain | None, cancel, stamp_eff) -> None:
        """Settle the request once. A late BDONE owns only the final log, never the caller's next request."""
        if drain is not None:
            self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)

            def incomplete(count, deferred):
                if not runs.has_result():
                    return None
                runs.state.last = self._slot_result(runs.state.last, count, "cancel")
                if deferred:
                    stamp_eff()
                    return self._defer_batch_log(runs)

            fields = self._release_slot_when_done(
                drain.slot, drain.prompt_size, wait_s=self.BDONE_WAIT_S, cancel=cancel,
                born=drain.generation, received=drain.received, owner=drain.owner, on_incomplete=incomplete,
                slot_q=drain.slot_q,
            )
            if fields is not None:
                runs.state.last = self._bdone_last(fields, base=runs.state.last)
        if not runs.totals.get("echoed") and runs.has_result():
            self._carry_run(runs.carry, runs.first, runs.last0, True, totals=runs.totals, state=runs.state)
            stamp_eff()

    def _defer_batch_log(self, runs: BatchRuns):
        """Snapshot the admission before adding earlier runs to the caller's known counts."""
        admission = dict(runs.state.last)
        read_ms, net_read, read_tokens = runs.state.read_ms, runs.state.net_read, runs.state.read_tokens
        passes = getattr(runs.state, "request_passes", None)
        prior_passes = list(passes or ())
        if passes is not None:
            passes.clear()
        self._merge_final(runs.state.last, runs.first, runs.totals, read_ms, net_read)
        runs.totals["echoed"] = True

        def finish(fields, drained):
            last = self._bdone_last(fields, base=admission) if fields else dict(admission, generated=drained)
            self._merge_final(last, runs.first, runs.totals, read_ms, net_read)
            self._carry_drafts(runs.carry, True, base=last)
            self._echo_request(last, prompt_read=read_tokens, prior_passes=prior_passes)

        return finish
