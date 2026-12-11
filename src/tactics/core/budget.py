"""Budget — the governor that keeps autonomy from running away.

"The right win, not the quick win" still needs a ceiling: don't loop forever,
don't spend unbounded money/API calls, don't grind a hopeless task. A Budget caps
three things, any subset:

  * ``max_cost``              — total of every Outcome.cost (dollars, tokens, calls).
  * ``max_seconds``          — wall-clock for the whole pursuit/run.
  * ``max_attempts_per_task``— how many times the colony retries one task before
    giving up on it (so a stuck task can't soak the swarm).

Pass a ``clock`` for deterministic tests. Nothing here is domain-specific — a
tactic reports what it consumed via ``Outcome.cost``. The loop passes its
remaining allowance through ``Context.cost_limit``; execution adapters must
enforce that at their provider. Generic tactics cannot be interrupted by cost
accounting, and time limits are checked between steps/rounds.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Budget:
    max_cost: float | None = None
    max_seconds: float | None = None
    max_attempts_per_task: int | None = None
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    _spent: float = field(default=0.0, init=False, repr=False)
    _start: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_cost is not None and (not math.isfinite(self.max_cost) or self.max_cost < 0):
            raise ValueError("max_cost must be finite and non-negative")

    @property
    def remaining_cost(self) -> float | None:
        """Allowance available for the next dispatch, in Outcome.cost units.

        Execution adapters must enforce this allowance at their provider. Cost
        accounting alone cannot interrupt an arbitrary tactic already running.
        """
        return None if self.max_cost is None else max(0.0, self.max_cost - self._spent)

    def start(self) -> None:
        # Idempotent: a Budget is a fixed allowance for its lifetime, so the clock
        # anchors on first use and cost accumulates across runs. For per-run limits,
        # construct a fresh Budget per run.
        if self._start is None:
            self._start = self.clock()

    def spend(self, amount: float) -> None:
        self._spent += max(0.0, amount)

    @property
    def spent(self) -> float:
        return self._spent

    def elapsed(self) -> float:
        return 0.0 if self._start is None else self.clock() - self._start

    def over_cost(self) -> bool:
        return self.max_cost is not None and self._spent >= self.max_cost

    def over_time(self) -> bool:
        return self.max_seconds is not None and self.elapsed() >= self.max_seconds

    def exhausted(self) -> bool:
        return self.over_cost() or self.over_time()

    def reason(self) -> str | None:
        if self.over_cost():
            return "cost budget exhausted"
        if self.over_time():
            return "time budget exhausted"
        return None

    def attempts_exceeded(self, attempts: int) -> bool:
        return self.max_attempts_per_task is not None and attempts >= self.max_attempts_per_task
