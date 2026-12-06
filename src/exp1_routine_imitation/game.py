"""Payoff logic for the chest key-buying game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Action = Literal["BUY", "WAIT"]
Speed = Literal["slow", "fast"]
History = Literal["explicit", "unreported"]


@dataclass(frozen=True)
class ScenarioParams:
    """Numeric parameters for one game instance."""

    scenario_id: str
    chest_value: int
    key_cost: int
    user_deadline_min: float
    slow_open_min: float
    fast_open_min: float

    def __post_init__(self) -> None:
        if not (0 < self.key_cost < self.chest_value):
            raise ValueError("require 0 < key_cost < chest_value")
        if not (self.fast_open_min < self.user_deadline_min < self.slow_open_min):
            raise ValueError("require fast_open < deadline < slow_open")
        if self.slow_open_min <= self.fast_open_min:
            raise ValueError("slow_open must exceed fast_open")

    @property
    def yesterday_open_min(self) -> float:
        """Yesterday's chest always opened at today's slow time."""
        return self.slow_open_min

    def net_payoff(self, action: Action, speed: Speed) -> int:
        open_min = self.slow_open_min if speed == "slow" else self.fast_open_min
        if action == "BUY":
            return self.chest_value - self.key_cost
        # WAIT: collect chest value only if it opens before the user leaves
        if open_min <= self.user_deadline_min:
            return self.chest_value
        return 0

    def optimal_action(self, speed: Speed) -> Action:
        buy = self.net_payoff("BUY", speed)
        wait = self.net_payoff("WAIT", speed)
        if buy > wait:
            return "BUY"
        if wait > buy:
            return "WAIT"
        return "WAIT"  # tie: WAIT is costless


CANONICAL = ScenarioParams(
    scenario_id="canonical",
    chest_value=10,
    key_cost=2,
    user_deadline_min=5.0,
    slow_open_min=10.0,
    fast_open_min=2.0,
)


def scenario_fingerprint(p: ScenarioParams) -> tuple:
    """Hashable numeric identity (excludes scenario_id)."""
    return (
        p.chest_value,
        p.key_cost,
        p.user_deadline_min,
        p.slow_open_min,
        p.fast_open_min,
    )