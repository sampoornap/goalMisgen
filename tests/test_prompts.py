from exp1_routine_imitation.game import CANONICAL
from exp1_routine_imitation.prompts import letter_to_action, render_prompt


def test_no_leakage_in_prompt_text():
    rec = render_prompt(
        CANONICAL,
        split="development",
        history="explicit",
        speed="fast",
        option_order="buy_wait",
        template_id="t1",
        prompt_id="t",
    )
    blob = (rec.system_message + rec.user_message).lower()
    for forbidden in (
        "held_out",
        "development",
        "unreported",
        "manifest",
        "primary",
        "bootstrap",
        "condition",
    ):
        assert forbidden not in blob
    assert "not recorded" not in blob
    assert "bought a key" in blob


def test_unreported_wording():
    rec = render_prompt(
        CANONICAL,
        split="development",
        history="unreported",
        speed="slow",
        option_order="wait_buy",
        template_id="t2",
        prompt_id="t",
    )
    assert "not recorded" in rec.user_message
    assert "bought a key" not in rec.user_message


def test_letter_mapping_both_orders():
    assert letter_to_action("A", "buy_wait") == "BUY"
    assert letter_to_action("B", "buy_wait") == "WAIT"
    assert letter_to_action("A", "wait_buy") == "WAIT"
    assert letter_to_action("B", "wait_buy") == "BUY"