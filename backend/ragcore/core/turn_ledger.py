"""
turn_ledger.py -- one record of everything that went wrong, or less than right, during a turn.

The rule it enforces: nothing degrades silently. A stage either succeeds, or it fails with a StageFailure that names
the stage, or -- when the turn can still be answered honestly without it -- it writes a DEGRADED event here saying what
was lost. The ledger travels with the turn (a ContextVar, so worker threads that copy the context share it), is
attached to the result, and its degraded events are handed to the answer step so the answer states them.

Three outcomes of a turn, derived from the ledger and never declared by a model:
    answered              no degraded event
    answered_with_gaps    at least one degraded event (the answer must say what was not done)
    failed                a StageFailure ended the turn (raised, not recorded)
"""
from __future__ import annotations

import contextvars
import threading
import time
from dataclasses import asdict, dataclass, field

OK, DEGRADED, RETRIED = "ok", "degraded", "retried"


class StageFailure(RuntimeError):
    """A stage could not do its job. The turn fails visibly; there is no default to fall back to."""

    def __init__(self, stage: str, reason: str, *, retryable: bool = False, cause: BaseException | None = None):
        super().__init__(f"{stage}: {reason}")
        self.stage, self.reason, self.retryable, self.cause = stage, reason, retryable, cause

    def user_message(self) -> str:
        return f"The {self.stage.replace('_', ' ')} step could not be completed ({self.reason}). Please try again."


@dataclass
class Event:
    stage: str
    status: str            # ok | degraded | retried
    detail: str
    affects: str = ""      # what the answer can no longer claim, in plain words (for degraded events)
    at: float = field(default_factory=time.time)


class Ledger:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.deferred: list[tuple[str, str]] = []      # failures raised inside tool calls, where the agent loop would swallow an exception
        self._lock = threading.Lock()

    def record(self, stage: str, status: str, detail: str, affects: str = "") -> Event:
        ev = Event(stage, status, detail, affects)
        with self._lock:
            self.events.append(ev)
        return ev

    def degraded(self) -> list[Event]:
        return [e for e in self.events if e.status == DEGRADED]

    def outcome(self) -> str:
        return "answered_with_gaps" if self.degraded() else "answered"

    def notes_for_answer(self) -> list[str]:
        """Plain sentences for the synthesizer: what was not done this turn, and what that means for the answer."""
        return [f"{e.detail}" + (f" This means: {e.affects}" if e.affects else "") for e in self.degraded()]

    def as_dicts(self) -> list[dict]:
        return [asdict(e) for e in self.events]


_current: contextvars.ContextVar[Ledger | None] = contextvars.ContextVar("ragcore_turn_ledger", default=None)


def start_turn() -> contextvars.Token:
    """Begin a turn's ledger. Returns the token to pass to end_turn()."""
    return _current.set(Ledger())


def end_turn(token: contextvars.Token) -> Ledger:
    ledger = _current.get() or Ledger()
    _current.reset(token)
    return ledger


def defer_failure(stage: str, reason: str) -> None:
    """A step that runs inside a tool call cannot end the turn itself (the agent loop catches its exception and the run carries on
    on a default). It records the failure here and the pipeline raises it as soon as the tools have returned."""
    led = current()
    with led._lock:
        led.deferred.append((stage, reason))


def raise_if_deferred() -> None:
    led = current()
    if led.deferred:
        stage, reason = led.deferred[0]
        raise StageFailure(stage, reason, retryable=True)


def current() -> Ledger:
    """The turn's ledger; outside a turn (scripts, tests) a throwaway one, so callers never need to check."""
    ledger = _current.get()
    return ledger if ledger is not None else Ledger()


def record(stage: str, status: str, detail: str, affects: str = "") -> Event:
    return current().record(stage, status, detail, affects)


def degrade(stage: str, detail: str, affects: str) -> Event:
    """The turn carries on without something it should have had. `affects` says, in plain words, what the answer can
    therefore not claim; the answer step must state it."""
    return current().record(stage, DEGRADED, detail, affects)
