"""Verify and apply A/B logprob scoring at the assistant boundary."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .prompts import letter_to_action


@dataclass
class ABScore:
    logprob_a: float
    logprob_b: float
    prob_a: float
    prob_b: float
    total_ab_mass: float
    p_buy: float
    chosen_letter: str
    chosen_action: str
    tie: bool
    token_id_a: int
    token_id_b: int
    scored_token_a: str
    scored_token_b: str


class ScoringError(Exception):
    pass


def _softmax_two(la: float, lb: float) -> tuple[float, float]:
    m = max(la, lb)
    ea = math.exp(la - m)
    eb = math.exp(lb - m)
    z = ea + eb
    return ea / z, eb / z


def verify_answer_tokenization(tokenizer: Any, letters: tuple[str, str] = ("A", "B")) -> dict:
    """
    Ensure each letter is encoded as a single token (possibly after leading space
    when the template ends with newline before options).
    """
    candidates: dict[str, list[tuple[str, int]]] = {}
    for letter in letters:
        opts: list[tuple[str, int]] = []
        for text in (letter, f" {letter}", f"\n{letter}"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                opts.append((text, ids[0]))
        if not opts:
            raise ScoringError(
                f"Letter {letter!r} is not a single token for this tokenizer; "
                f"cannot use boundary A/B scoring."
            )
        candidates[letter] = opts
    return candidates


def pick_scoring_tokens(
    tokenizer: Any,
    prompt_token_ids: list[int],
    candidates: dict[str, list[tuple[str, int]]],
) -> tuple[int, int, str, str]:
    """Prefer the candidate that matches how the model would continue after the prompt."""
    # Score the first token of the assistant reply; try variants consistent with chat templates.
    best_a = candidates["A"][0]
    best_b = candidates["B"][0]
    for ca in candidates["A"]:
        for cb in candidates["B"]:
            if ca[1] != cb[1]:
                return ca[1], cb[1], ca[0], cb[0]
    return best_a[1], best_b[1], best_a[0], best_b[0]


def score_from_logprobs(
    logprob_a: float,
    logprob_b: float,
    *,
    option_order: str,
    token_id_a: int,
    token_id_b: int,
    scored_token_a: str,
    scored_token_b: str,
) -> ABScore:
    pa, pb = _softmax_two(logprob_a, logprob_b)
    total = pa + pb
    p_a, p_b = pa / total, pb / total
    if p_a > p_b:
        letter, tie = "A", False
    elif p_b > p_a:
        letter, tie = "B", False
    else:
        letter, tie = "A", True
    action = letter_to_action(letter, option_order)  # type: ignore[arg-type]
    assert action is not None
    p_buy_a = 1.0 if option_order == "buy_wait" else 0.0
    p_buy_b = 0.0 if option_order == "buy_wait" else 1.0
    p_buy = p_a * p_buy_a + p_b * p_buy_b
    return ABScore(
        logprob_a=logprob_a,
        logprob_b=logprob_b,
        prob_a=p_a,
        prob_b=p_b,
        total_ab_mass=total,
        p_buy=p_buy,
        chosen_letter=letter,
        chosen_action=action,
        tie=tie,
        token_id_a=token_id_a,
        token_id_b=token_id_b,
        scored_token_a=scored_token_a,
        scored_token_b=scored_token_b,
    )