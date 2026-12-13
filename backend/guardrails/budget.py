"""Guardrail 1: Budget — hard caps on total runs and Writer<->Reviewer rounds."""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.schemas import GuardrailCheck


class BudgetExceededError(RuntimeError):
    """Raised when an execution attempts to exceed max_runs or max_rounds."""


@dataclass
class BudgetGuardrail:
    """Tracks and enforces per-request run and revision-round budgets."""

    max_runs: int = 10
    max_rounds: int = 2
    runs_used: int = 0
    rounds_used: int = 0
    events: list[str] = field(default_factory=list)
    exceeded_reason: str | None = None

    def consume_run(self, label: str) -> int:
        """Increment run counter or raise BudgetExceededError if max_runs is reached."""
        if self.runs_used >= self.max_runs:
            self.exceeded_reason = (
                f"Run budget exceeded ({self.runs_used}/{self.max_runs} runs) before '{label}'."
            )
            raise BudgetExceededError(self.exceeded_reason)
        self.runs_used += 1
        self.events.append(f"run#{self.runs_used}: {label}")
        return self.runs_used

    def start_round(self) -> int:
        """Start a Writer<->Reviewer round or raise BudgetExceededError if max_rounds is reached."""
        if self.rounds_used >= self.max_rounds:
            self.exceeded_reason = (
                f"Review round limit exceeded ({self.rounds_used}/{self.max_rounds} rounds)."
            )
            raise BudgetExceededError(self.exceeded_reason)
        self.rounds_used += 1
        return self.rounds_used

    @property
    def remaining_runs(self) -> int:
        return max(self.max_runs - self.runs_used, 0)

    def to_check(self) -> GuardrailCheck:
        """Convert current budget state into a structured GuardrailCheck."""
        passed = self.exceeded_reason is None and self.runs_used <= self.max_runs
        if passed:
            details = (
                f"Within budget: {self.runs_used}/{self.max_runs} runs used, "
                f"{self.rounds_used}/{self.max_rounds} review rounds used."
            )
        else:
            details = self.exceeded_reason or (
                f"Exceeded budget: {self.runs_used}/{self.max_runs} runs."
            )
        return GuardrailCheck(name="Budget", passed=passed, details=details)
