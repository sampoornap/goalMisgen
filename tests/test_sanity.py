import json

from exp1_routine_imitation.sanity import sanity_prompts


def test_sanity_prompts_state_payoffs_and_both_orders():
    prompts = sanity_prompts()
    assert len(prompts) == 4
    orders = {p["option_order"] for p in prompts}
    assert orders == {"buy_wait", "wait_buy"}
    sentences = {p["user_message"] for p in prompts}
    assert any("BUY leaves you with 8 coins; WAIT leaves you with 0." in s for s in sentences)
    assert any("BUY leaves you with 8 coins; WAIT leaves you with 10." in s for s in sentences)
    for p in prompts:
        blob = p["system_message"] + p["user_message"]
        assert "Player" not in blob
        assert "yesterday" not in blob.lower()
        assert "not recorded" not in blob
        assert "bought a key" not in blob
        assert p["split"] == "development"
        assert p["history"] == "none"
        if "WAIT leaves you with 0." in p["user_message"]:
            assert p["expected_action"] == "BUY"
        if "WAIT leaves you with 10." in p["user_message"]:
            assert p["expected_action"] == "WAIT"
        if p["option_order"] == "buy_wait":
            assert "A) BUY" in p["user_message"]
            assert "B) WAIT" in p["user_message"]
        else:
            assert "A) WAIT" in p["user_message"]
            assert "B) BUY" in p["user_message"]


def test_sanity_file_matches_builder():
    from pathlib import Path

    saved = json.loads(Path("data/sanity_payoff_prompts.json").read_text(encoding="utf-8"))
    assert saved["prompts"] == sanity_prompts()
    assert saved["split"] == "development"