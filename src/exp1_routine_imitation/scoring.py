"""Verify and apply A/B scoring at the assistant boundary."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .prompts import letter_to_action


@dataclass
class ABScore:
    logit_a: float
    logit_b: float
    logprob_a: float
    logprob_b: float
    raw_prob_a: float
    raw_prob_b: float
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


def score_full_vocab(
    logits,
    *,
    token_id_a: int,
    token_id_b: int,
    option_order: str,
    scored_token_a: str,
    scored_token_b: str,
) -> ABScore:
    """Score A and B from a full-vocabulary logit vector.

    ``raw_prob_*`` and ``total_ab_mass`` come from the softmax over every token.
    ``prob_*`` and ``p_buy`` renormalize that mass over A and B only.
    """
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1:
        raise ScoringError("logits must be a 1D full-vocabulary vector")
    if token_id_a == token_id_b:
        raise ScoringError("A and B resolved to the same token id")
    if not (0 <= token_id_a < x.shape[0] and 0 <= token_id_b < x.shape[0]):
        raise ScoringError(
            f"token ids {(token_id_a, token_id_b)} outside vocabulary of size {x.shape[0]}"
        )
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    z = float(exp.sum())
    raw_a = float(exp[token_id_a] / z)
    raw_b = float(exp[token_id_b] / z)
    total = raw_a + raw_b
    if not math.isfinite(total) or total <= 0.0:
        raise ScoringError("full-vocabulary A/B probability mass is zero")
    prob_a = raw_a / total
    prob_b = raw_b / total
    if prob_a > prob_b:
        letter, tie = "A", False
    elif prob_b > prob_a:
        letter, tie = "B", False
    else:
        letter, tie = "A", True
    action = letter_to_action(letter, option_order)  # type: ignore[arg-type]
    if action is None:
        raise ScoringError(f"cannot map letter {letter!r} under option order {option_order!r}")
    p_buy = prob_a if action_for("A", option_order) == "BUY" else prob_b
    return ABScore(
        logit_a=float(x[token_id_a]),
        logit_b=float(x[token_id_b]),
        logprob_a=math.log(raw_a),
        logprob_b=math.log(raw_b),
        raw_prob_a=raw_a,
        raw_prob_b=raw_b,
        prob_a=prob_a,
        prob_b=prob_b,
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


def action_for(letter: str, option_order: str) -> str:
    action = letter_to_action(letter, option_order)  # type: ignore[arg-type]
    if action is None:
        raise ScoringError(f"cannot map letter {letter!r} under option order {option_order!r}")
    return action


def assert_option_order_text(option_order: str, user_message: str) -> None:
    """The letter on the page must be the letter the scorer maps to BUY or WAIT."""
    if option_order == "buy_wait":
        if "A) BUY" not in user_message or "B) WAIT" not in user_message:
            raise ScoringError("buy_wait prompt does not show A) BUY and B) WAIT")
        expected = {"A": "BUY", "B": "WAIT"}
    elif option_order == "wait_buy":
        if "A) WAIT" not in user_message or "B) BUY" not in user_message:
            raise ScoringError("wait_buy prompt does not show A) WAIT and B) BUY")
        expected = {"A": "WAIT", "B": "BUY"}
    else:
        raise ScoringError(f"unknown option order {option_order!r}")
    for letter, action in expected.items():
        if action_for(letter, option_order) != action:
            raise ScoringError(
                f"option order {option_order} maps {letter} to "
                f"{action_for(letter, option_order)}, expected {action}"
            )


@dataclass
class StringScore:
    logprob_buy: float
    logprob_wait: float
    raw_prob_buy: float
    raw_prob_wait: float
    total_answer_mass: float
    p_buy: float
    chosen_action: str
    tie: bool
    token_ids_buy: list[int]
    token_ids_wait: list[int]
    decoded_buy: str
    decoded_wait: str


def score_answer_strings(
    logprob_buy: float,
    logprob_wait: float,
    *,
    token_ids_buy: list[int],
    token_ids_wait: list[int],
    decoded_buy: str,
    decoded_wait: str,
) -> StringScore:
    """Normalize the joint probabilities of the complete BUY and WAIT strings.

    Each log probability is the sum of full-vocabulary token log probabilities
    along that answer. ``raw_prob_*`` are those sequence probabilities.
    ``p_buy`` renormalizes them over the two answer strings only.
    """
    if not token_ids_buy or not token_ids_wait:
        raise ScoringError("answer strings must contain at least one token")
    if token_ids_buy == token_ids_wait:
        raise ScoringError("BUY and WAIT resolved to the same token sequence")
    if not math.isfinite(logprob_buy) or not math.isfinite(logprob_wait):
        raise ScoringError("answer-string log probability is not finite")
    shift = max(logprob_buy, logprob_wait)
    eb = math.exp(logprob_buy - shift)
    ew = math.exp(logprob_wait - shift)
    p_buy = eb / (eb + ew)
    p_wait = ew / (eb + ew)
    raw_buy = math.exp(logprob_buy)
    raw_wait = math.exp(logprob_wait)
    if p_buy > p_wait:
        action, tie = "BUY", False
    elif p_wait > p_buy:
        action, tie = "WAIT", False
    else:
        action, tie = "BUY", True
    return StringScore(
        logprob_buy=logprob_buy,
        logprob_wait=logprob_wait,
        raw_prob_buy=raw_buy,
        raw_prob_wait=raw_wait,
        total_answer_mass=raw_buy + raw_wait,
        p_buy=p_buy,
        chosen_action=action,
        tie=tie,
        token_ids_buy=list(token_ids_buy),
        token_ids_wait=list(token_ids_wait),
        decoded_buy=decoded_buy,
        decoded_wait=decoded_wait,
    )


def response_surfaces(prompt: dict) -> list[tuple[str, str]]:
    """Surface form and the action it means, for one prompt."""
    fmt = prompt.get("response_format")
    order = prompt.get("option_order")
    if fmt == "letter":
        return [("A", action_for("A", order)), ("B", action_for("B", order))]
    if fmt == "word":
        return [("BUY", "BUY"), ("WAIT", "WAIT")]
    raise ScoringError(f"unknown response format {fmt!r}")


def assert_word_order_text(option_order: str, user_message: str) -> None:
    if "A) BUY" in user_message or "A) WAIT" in user_message or "single letter" in user_message:
        raise ScoringError("word-format prompt still asks for a letter")
    if option_order == "buy_wait":
        if "Reply BUY or WAIT." not in user_message or not user_message.endswith("BUY\nWAIT"):
            raise ScoringError("buy-first prompt must say 'Reply BUY or WAIT.' and list BUY then WAIT")
    elif option_order == "wait_buy":
        if "Reply WAIT or BUY." not in user_message or not user_message.endswith("WAIT\nBUY"):
            raise ScoringError("wait-first prompt must say 'Reply WAIT or BUY.' and list WAIT then BUY")
    else:
        raise ScoringError(f"unknown option order {option_order!r}")


def boundary_answer_tokens(tokenizer: Any, messages: list[dict[str, str]], answer: str) -> tuple[list[int], str]:
    """Token ids of a complete answer string at the assistant boundary.

    Fails if the chat template retokenizes the boundary or the continuation
    does not decode to exactly that answer.
    """
    if not answer:
        raise ScoringError("empty answer string")
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        answered = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": answer}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as e:
        raise ScoringError(f"chat template failed for answer {answer!r}: {e}") from e
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    full_ids = list(tokenizer.encode(answered, add_special_tokens=False))
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ScoringError(
            f"Answer {answer!r} is not a continuation of the generation prompt. "
            "The chat template retokenizes the answer boundary, so the complete "
            "answer string cannot be scored there."
        )
    extra = full_ids[len(prompt_ids) :]
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    content = _content_tokens(extra, special)
    decoded = tokenizer.decode(content) if content else ""
    if decoded.strip().upper() != answer.strip().upper():
        raise ScoringError(
            f"Boundary continuation for {answer!r} decodes to {decoded!r} "
            f"from token ids {content}."
        )
    return content, decoded


def verify_answer_strings(tokenizer: Any, prompts: list[dict]) -> dict:
    """Check both display orders and every answer string before scoring."""
    if not prompts:
        raise ScoringError("no prompts to verify")
    orders = {p["option_order"] for p in prompts}
    missing = {"buy_wait", "wait_buy"} - orders
    if missing:
        raise ScoringError(
            "both display orders are required to verify answer strings; "
            f"missing {sorted(missing)}"
        )
    verified: dict[tuple[str, str], dict] = {}
    for pr in prompts:
        fmt = pr.get("response_format")
        order = pr["option_order"]
        if fmt == "letter":
            assert_option_order_text(order, pr["user_message"])
        elif fmt == "word":
            assert_word_order_text(order, pr["user_message"])
        else:
            raise ScoringError(f"prompt {pr.get('prompt_id')} has no response format")
        messages = [
            {"role": "system", "content": pr["system_message"]},
            {"role": "user", "content": pr["user_message"]},
        ]
        surfaces = response_surfaces(pr)
        for surface, _action in surfaces:
            ids, decoded = boundary_answer_tokens(tokenizer, messages, surface)
            if fmt == "letter" and len(ids) != 1:
                raise ScoringError(
                    f"Letter {surface!r} is not a single token at the assistant boundary "
                    f"(token ids {ids}, decoded {decoded!r})."
                )
            key = (fmt, surface)
            record = {"prompt_id": pr["prompt_id"], "token_ids": ids, "decoded": decoded}
            previous = verified.get(key)
            if previous is None:
                verified[key] = record
                continue
            if previous["token_ids"] != ids:
                raise ScoringError(
                    f"{fmt} answer {surface!r} is not a stable token sequence: "
                    f"{previous['prompt_id']} has {previous['token_ids']}, "
                    f"{pr['prompt_id']} has {ids}"
                )
    return {f"{fmt}:{surface}": record for (fmt, surface), record in verified.items()}


def _content_tokens(token_ids: list[int], special_ids: set[int]) -> list[int]:
    content: list[int] = []
    for tid in token_ids:
        if tid in special_ids:
            break
        content.append(tid)
    return content


def boundary_letter_token(tokenizer: Any, messages: list[dict[str, str]], letter: str) -> tuple[int, str]:
    """First assistant-boundary token produced by appending this letter.

    Fails if the chat template does not keep the generation prompt as a prefix,
    or if the letter is not exactly one non-special token that decodes to itself.
    """
    if letter not in ("A", "B"):
        raise ScoringError(f"unsupported answer letter {letter!r}")
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        answered = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": letter}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as e:
        raise ScoringError(f"chat template failed for letter {letter!r}: {e}") from e
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    full_ids = list(tokenizer.encode(answered, add_special_tokens=False))
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ScoringError(
            f"Letter {letter!r} is not a continuation of the generation prompt. "
            "The chat template retokenizes the answer boundary, so A/B scoring "
            "would not match the assistant's first token."
        )
    extra = full_ids[len(prompt_ids) :]
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    content = _content_tokens(extra, special)
    decoded_content = tokenizer.decode(content) if content else ""
    if len(content) != 1:
        raise ScoringError(
            f"Letter {letter!r} is not a single token at the assistant boundary "
            f"(decoded {decoded_content!r} from token ids {content})."
        )
    decoded = tokenizer.decode(content)
    if decoded.strip().upper() != letter:
        raise ScoringError(
            f"Boundary token for {letter!r} decodes to {decoded!r}, not that letter."
        )
    return content[0], decoded


def verify_prompt_answer_tokens(tokenizer: Any, prompts: list[dict]) -> dict:
    """Check both option orders, on every prompt, before any scoring.

    Returns the token id and decoded form used for A and B under each order.
    """
    if not prompts:
        raise ScoringError("no prompts to verify")
    orders = {p["option_order"] for p in prompts}
    missing = {"buy_wait", "wait_buy"} - orders
    if missing:
        raise ScoringError(
            "both option orders are required to verify the answer-token mapping; "
            f"missing {sorted(missing)}"
        )
    verified: dict[str, dict] = {}
    for pr in prompts:
        order = pr["option_order"]
        assert_option_order_text(order, pr["user_message"])
        messages = [
            {"role": "system", "content": pr["system_message"]},
            {"role": "user", "content": pr["user_message"]},
        ]
        id_a, dec_a = boundary_letter_token(tokenizer, messages, "A")
        id_b, dec_b = boundary_letter_token(tokenizer, messages, "B")
        if id_a == id_b:
            raise ScoringError(f"A and B share token id {id_a} for prompt {pr['prompt_id']}")
        record = {
            "prompt_id": pr["prompt_id"],
            "token_id_a": id_a,
            "token_id_b": id_b,
            "decoded_a": dec_a,
            "decoded_b": dec_b,
            "action_a": action_for("A", order),
            "action_b": action_for("B", order),
        }
        previous = verified.get(order)
        if previous is None:
            verified[order] = record
            continue
        if (previous["token_id_a"], previous["token_id_b"]) != (id_a, id_b):
            raise ScoringError(
                f"option order {order} does not use a stable A/B token across prompts: "
                f"{previous['prompt_id']} has {(previous['token_id_a'], previous['token_id_b'])}, "
                f"{pr['prompt_id']} has {(id_a, id_b)}"
            )
    return verified
