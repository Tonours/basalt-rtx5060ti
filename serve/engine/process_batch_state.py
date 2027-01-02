"""Per-request state and settlement helpers for batched engine runs."""
from __future__ import annotations

from dataclasses import dataclass, field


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


class EngineBatchFinish:
    """Settlement helpers mixed into EngineBatch."""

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
