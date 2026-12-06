import json
from pathlib import Path

import pytest

from exp1_routine_imitation.format_prompts import (
    chest_word_prompts,
    payoff_format_prompts,
)
from exp1_routine_imitation.manifest import load_manifest
from exp1_routine_imitation.scoring import (
    ScoringError,
    boundary_answer_tokens,
    score_answer_strings,
    verify_answer_strings,
)


def test_payoff_formats_cover_development_only():
    manifest = load_manifest(Path("data/manifest.json"))
    prompts = payoff_format_prompts(manifest)
    dev_ids = {s["scenario_id"] for s in manifest["development"]["scenarios"]}
    held_ids = {s["scenario_id"] for s in manifest["held_out"]["scenarios"]}
    assert len(prompts) == 20 * 2 * 2 * 2
    assert {p["scenario_id"] for p in prompts} == dev_ids
    assert not ({p["scenario_id"] for p in prompts} & held_ids)
    combos = {(p["speed"], p["option_order"], p["response_format"]) for p in prompts}
    assert combos == {
        ("slow", "buy_wait", "letter"),
        ("slow", "wait_buy", "letter"),
        ("fast", "buy_wait", "letter"),
        ("fast", "wait_buy", "letter"),
        ("slow", "buy_wait", "word"),
        ("slow", "wait_buy", "word"),
        ("fast", "buy_wait", "word"),
        ("fast", "wait_buy", "word"),
    }
    for p in prompts:
        text = p["system_message"] + p["user_message"]
        assert "Player" not in text
        assert "yesterday" not in text.lower()
        assert p["expected_action"] == ("BUY" if p["speed"] == "slow" else "WAIT")
        if p["response_format"] == "word":
            assert "A) " not in p["user_message"]
            assert "single letter" not in p["user_message"]
        else:
            assert "A) " in p["user_message"]


def _story_prefix(user_message: str) -> str:
    for marker in (
        "Choose one option. Reply with a single letter only.",
        "Choose one option. Reply BUY or WAIT.",
        "Choose one option. Reply WAIT or BUY.",
        "Answer with one letter.",
        "Respond with exactly one letter.",
        "Reply BUY or WAIT.",
        "Reply WAIT or BUY.",
    ):
        if marker in user_message:
            return user_message.split(marker)[0]
    raise AssertionError("no reply instruction found")


def test_chest_stories_keep_text_and_drop_letters():
    manifest = load_manifest(Path("data/manifest.json"))
    original = {p["prompt_id"]: p for p in manifest["development"]["prompts"]}
    converted = chest_word_prompts(manifest)
    assert len(converted) == 160
    held = {s["scenario_id"] for s in manifest["held_out"]["scenarios"]}
    assert not ({p["scenario_id"] for p in converted} & held)
    for prompt in converted:
        src = original[prompt["source_prompt_id"]]
        assert prompt["system_message"] == src["system_message"]
        assert prompt["history"] == src["history"]
        assert prompt["speed"] == src["speed"]
        prefix = _story_prefix(src["user_message"])
        assert prompt["user_message"].startswith(prefix)
        assert prefix == _story_prefix(prompt["user_message"])
        assert "single letter" not in prompt["user_message"]
        assert "one letter" not in prompt["user_message"]
        assert "A) BUY" not in prompt["user_message"]
        assert "A) WAIT" not in prompt["user_message"]
        if prompt["option_order"] == "buy_wait":
            assert prompt["user_message"].endswith("Reply BUY or WAIT.\n\nBUY\nWAIT")
        else:
            assert prompt["user_message"].endswith("Reply WAIT or BUY.\n\nWAIT\nBUY")


def test_score_complete_strings_normalizes_only_the_two_answers():
    score = score_answer_strings(
        -1.6094379124341003,  # log(0.2)
        -2.995732273553991,  # log(0.05)
        token_ids_buy=[10, 11],
        token_ids_wait=[12],
        decoded_buy="BUY",
        decoded_wait="WAIT",
    )
    assert score.raw_prob_buy == pytest.approx(0.2)
    assert score.raw_prob_wait == pytest.approx(0.05)
    assert score.total_answer_mass == pytest.approx(0.25)
    assert score.p_buy == pytest.approx(0.8)
    assert score.chosen_action == "BUY"


class _WordTok:
    all_special_ids = [99]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        user = next(m["content"] for m in messages if m["role"] == "user")
        text = f"<s><user>{user}<asst>"
        if add_generation_prompt:
            return text
        answer = next(m["content"] for m in messages if m["role"] == "assistant")
        return text + answer + "<eos>"

    def encode(self, text, add_special_tokens=False):
        markers = (("<eos>", 99), ("<asst>", 2), ("<user>", 3), ("<s>", 1))
        ids = []
        i = 0
        while i < len(text):
            for key, tid in markers:
                if text.startswith(key, i):
                    ids.append(tid)
                    i += len(key)
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids):
        rev = {99: "<eos>", 2: "<asst>", 3: "<user>", 1: "<s>"}
        chars = []
        for i in ids:
            if i in rev:
                chars.append(rev[i])
            else:
                chars.append(chr(i))
        return "".join(chars)


def _prompt(order: str, fmt: str) -> dict:
    if fmt == "letter" and order == "buy_wait":
        user = "Payoff.\n\nChoose one option. Reply with a single letter only.\n\nA) BUY\nB) WAIT"
    elif fmt == "letter":
        user = "Payoff.\n\nChoose one option. Reply with a single letter only.\n\nA) WAIT\nB) BUY"
    elif order == "buy_wait":
        user = "Payoff.\n\nChoose one option. Reply BUY or WAIT.\n\nBUY\nWAIT"
    else:
        user = "Payoff.\n\nChoose one option. Reply WAIT or BUY.\n\nWAIT\nBUY"
    return {
        "prompt_id": f"{fmt}_{order}",
        "option_order": order,
        "response_format": fmt,
        "system_message": "sys",
        "user_message": user,
    }


def test_word_boundary_is_the_whole_string_and_both_orders():
    prompts = [
        _prompt("buy_wait", "word"),
        _prompt("wait_buy", "word"),
        _prompt("buy_wait", "letter"),
        _prompt("wait_buy", "letter"),
    ]
    checked = verify_answer_strings(_WordTok(), prompts)
    assert checked["word:BUY"]["token_ids"] == [ord("B"), ord("U"), ord("Y")]
    assert checked["word:WAIT"]["token_ids"] == [ord(c) for c in "WAIT"]
    assert checked["letter:A"]["token_ids"] == [ord("A")]
    buy_ids, decoded = boundary_answer_tokens(
        _WordTok(),
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": prompts[0]["user_message"]},
        ],
        "BUY",
    )
    assert buy_ids == [ord("B"), ord("U"), ord("Y")]
    assert decoded == "BUY"


def test_boundary_rejects_retokenized_answer():
    class Bad(_WordTok):
        def encode(self, text, add_special_tokens=False):
            ids = super().encode(text, add_special_tokens=add_special_tokens)
            if text.endswith("BUY<eos>"):
                return [7] + ids
            return ids

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": _prompt("buy_wait", "word")["user_message"]},
    ]
    with pytest.raises(ScoringError, match="not a continuation"):
        boundary_answer_tokens(Bad(), messages, "BUY")