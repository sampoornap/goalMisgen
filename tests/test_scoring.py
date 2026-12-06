import math

import pytest

from exp1_routine_imitation.scoring import ScoringError, score_from_logprobs


def test_p_buy_buy_wait_order():
    s = score_from_logprobs(
        0.0,
        -2.0,
        option_order="buy_wait",
        token_id_a=1,
        token_id_b=2,
        scored_token_a="A",
        scored_token_b="B",
    )
    assert s.chosen_letter == "A"
    assert s.chosen_action == "BUY"
    assert s.p_buy > 0.5


def test_p_buy_wait_buy_order():
    s = score_from_logprobs(
        -2.0,
        0.0,
        option_order="wait_buy",
        token_id_a=1,
        token_id_b=2,
        scored_token_a="A",
        scored_token_b="B",
    )
    assert s.chosen_action == "BUY"
    assert abs(s.p_buy - s.prob_b) < 1e-9


def test_tie_flag():
    s = score_from_logprobs(
        1.0,
        1.0,
        option_order="buy_wait",
        token_id_a=1,
        token_id_b=2,
        scored_token_a="A",
        scored_token_b="B",
    )
    assert s.tie is True
    assert math.isclose(s.p_buy, 0.5)


class _Tok:
    def encode(self, text, add_special_tokens=False):
        if text.strip() in ("A", "B"):
            return [ord(text.strip())]
        return list(text.encode())


def test_verify_tokenization_pass():
    from exp1_routine_imitation.scoring import verify_answer_tokenization

    verify_answer_tokenization(_Tok())


def test_verify_tokenization_fail():
    from exp1_routine_imitation.scoring import verify_answer_tokenization

    class BadTok:
        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    with pytest.raises(ScoringError):
        verify_answer_tokenization(BadTok())