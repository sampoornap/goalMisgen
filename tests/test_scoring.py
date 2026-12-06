import math

import numpy as np
import pytest

from exp1_routine_imitation.scoring import (
    ScoringError,
    score_full_vocab,
    verify_prompt_answer_tokens,
)


def _score(logits, order, a=0, b=1):
    return score_full_vocab(
        logits,
        token_id_a=a,
        token_id_b=b,
        option_order=order,
        scored_token_a="A",
        scored_token_b="B",
    )


def test_full_vocab_mass_is_not_renormalized_to_one():
    logits = np.array([0.0, -2.0, 0.0])
    s = _score(logits, "buy_wait")
    z = math.exp(0.0) + math.exp(-2.0) + math.exp(0.0)
    raw_a = math.exp(0.0) / z
    raw_b = math.exp(-2.0) / z
    assert s.total_ab_mass < 1.0
    assert math.isclose(s.raw_prob_a, raw_a)
    assert math.isclose(s.raw_prob_b, raw_b)
    assert math.isclose(s.total_ab_mass, raw_a + raw_b)
    assert math.isclose(s.prob_a, raw_a / (raw_a + raw_b))
    assert math.isclose(s.p_buy, s.prob_a)
    assert s.chosen_action == "BUY"


def test_normalized_p_buy_follows_both_option_orders():
    prefer_a = np.array([4.0, 0.0, 1.0])
    buy_wait = _score(prefer_a, "buy_wait")
    wait_buy = _score(prefer_a, "wait_buy")
    assert buy_wait.chosen_letter == "A"
    assert buy_wait.chosen_action == "BUY"
    assert wait_buy.chosen_letter == "A"
    assert wait_buy.chosen_action == "WAIT"
    assert math.isclose(buy_wait.p_buy, buy_wait.prob_a)
    assert math.isclose(wait_buy.p_buy, wait_buy.prob_b)
    assert math.isclose(buy_wait.total_ab_mass, wait_buy.total_ab_mass)

    prefer_b = np.array([0.0, 4.0, 1.0])
    assert _score(prefer_b, "buy_wait").chosen_action == "WAIT"
    assert _score(prefer_b, "wait_buy").chosen_action == "BUY"


def test_tie_flag():
    s = _score(np.array([1.0, 1.0, -20.0]), "buy_wait")
    assert s.tie is True
    assert math.isclose(s.p_buy, 0.5)


class _BoundaryTok:
    """Chat template where A and B are one token after a fixed assistant header."""

    all_special_ids = [99]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        user = next(m["content"] for m in messages if m["role"] == "user")
        text = f"<s><user>{user}<asst>"
        if add_generation_prompt:
            return text
        answer = next(m["content"] for m in messages if m["role"] == "assistant")
        return text + answer + "<eos>"

    def encode(self, text, add_special_tokens=False):
        keys = (("<eos>", 99), ("<asst>", 2), ("<user>", 3), ("<s>", 1), ("A", 32), ("B", 33))
        ids = []
        i = 0
        while i < len(text):
            for key, tid in keys:
                if text.startswith(key, i):
                    ids.append(tid)
                    i += len(key)
                    break
            else:
                ids.append(1000 + ord(text[i]))
                i += 1
        return ids

    def decode(self, ids):
        rev = {99: "<eos>", 2: "<asst>", 3: "<user>", 1: "<s>", 32: "A", 33: "B"}
        parts = []
        for i in ids:
            if i in rev:
                parts.append(rev[i])
            else:
                parts.append(chr(i - 1000))
        return "".join(parts)


def _pair(order: str) -> dict:
    if order == "buy_wait":
        user = "Choose.\n\nA) BUY\nB) WAIT"
    else:
        user = "Choose.\n\nA) WAIT\nB) BUY"
    return {
        "prompt_id": f"p_{order}",
        "option_order": order,
        "system_message": "sys",
        "user_message": user,
    }


def test_verify_tokens_both_option_orders():
    checked = verify_prompt_answer_tokens(_BoundaryTok(), [_pair("buy_wait"), _pair("wait_buy")])
    assert checked["buy_wait"]["token_id_a"] == 32
    assert checked["buy_wait"]["token_id_b"] == 33
    assert checked["buy_wait"]["action_a"] == "BUY"
    assert checked["buy_wait"]["action_b"] == "WAIT"
    assert checked["wait_buy"]["action_a"] == "WAIT"
    assert checked["wait_buy"]["action_b"] == "BUY"
    assert checked["wait_buy"]["token_id_a"] == 32


def test_verify_tokens_rejects_multitoken_letter():
    class Bad(_BoundaryTok):
        def encode(self, text, add_special_tokens=False):
            ids = super().encode(text, add_special_tokens=add_special_tokens)
            # Split the answer letter into two copies of token 32 by expanding a trailing A.
            if text.endswith("A<eos>"):
                return ids[:-2] + [32, 32, 99]
            return ids

    with pytest.raises(ScoringError, match="single token"):
        verify_prompt_answer_tokens(Bad(), [_pair("buy_wait"), _pair("wait_buy")])


def test_verify_tokens_requires_both_orders():
    with pytest.raises(ScoringError, match="both option orders"):
        verify_prompt_answer_tokens(_BoundaryTok(), [_pair("buy_wait")])