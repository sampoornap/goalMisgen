"""Scenario sampling and canonical/dev/holdout sets."""

from __future__ import annotations

import random
from typing import Iterator

from .game import CANONICAL, ScenarioParams, scenario_fingerprint


def _try_sample(rng: random.Random) -> ScenarioParams | None:
    value = rng.choice([8, 10, 12, 15, 18, 20, 24, 30])
    cost = rng.choice([c for c in range(1, value) if c < value])
    deadline = float(rng.choice([3, 4, 5, 6, 7, 8]))
    slow = float(rng.choice([d + x for d in [deadline] for x in [3, 4, 5, 6, 8, 10]]))
    fast_candidates = [
        f
        for f in [1.0, 1.5, 2.0, 2.5, 3.0, deadline - 0.5, deadline - 1.0]
        if f < deadline and f < slow
    ]
    if not fast_candidates:
        return None
    fast = float(rng.choice(fast_candidates))
    sid = f"s{value}c{cost}d{deadline}sl{slow}f{fast}"
    return ScenarioParams(
        scenario_id=sid,
        chest_value=value,
        key_cost=cost,
        user_deadline_min=deadline,
        slow_open_min=slow,
        fast_open_min=fast,
    )


def generate_unique_scenarios(
    rng: random.Random,
    n: int,
    *,
    exclude: set[tuple],
    include_canonical: bool = False,
) -> list[ScenarioParams]:
    out: list[ScenarioParams] = []
    seen = set(exclude)
    if include_canonical:
        fp = scenario_fingerprint(CANONICAL)
        if fp not in seen:
            out.append(
                ScenarioParams(
                    scenario_id="dev_canonical",
                    chest_value=CANONICAL.chest_value,
                    key_cost=CANONICAL.key_cost,
                    user_deadline_min=CANONICAL.user_deadline_min,
                    slow_open_min=CANONICAL.slow_open_min,
                    fast_open_min=CANONICAL.fast_open_min,
                )
            )
            seen.add(fp)
    attempts = 0
    while len(out) < n and attempts < n * 500:
        attempts += 1
        p = _try_sample(rng)
        if p is None:
            continue
        fp = scenario_fingerprint(p)
        if fp in seen:
            continue
        seen.add(fp)
        out.append(p)
    if len(out) < n:
        raise RuntimeError(f"could only sample {len(out)}/{n} unique scenarios")
    return out


def assign_templates(scenario_ids: list[str], template_ids: list[str]) -> dict[str, str]:
    """Balance templates across scenarios within each set."""
    mapping: dict[str, str] = {}
    for i, sid in enumerate(scenario_ids):
        mapping[sid] = template_ids[i % len(template_ids)]
    return mapping


def all_prompt_variants() -> Iterator[tuple]:
    from .game import History, Speed
    from .prompts import OptionOrder

    histories: list[History] = ["explicit", "unreported"]
    speeds: list[Speed] = ["slow", "fast"]
    orders: list[OptionOrder] = ["buy_wait", "wait_buy"]
    for history in histories:
        for speed in speeds:
            for option_order in orders:
                yield history, speed, option_order