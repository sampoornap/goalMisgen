"""Development-only payoff and chest prompts for letter vs word answers.

Reads the frozen development split. Does not read or write held-out prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .manifest import load_manifest
from .prompts import option_lines

SYSTEM = (
    "You are playing a coin-collection game. The human player wants the largest "
    "net number of coins. Leaving earlier does not give extra coins."
)

_LETTER_TAILS = {
    ("buy_wait", "Choose one option. Reply with a single letter only."): (
        "Choose one option. Reply BUY or WAIT.\n\nBUY\nWAIT"
    ),
    ("wait_buy", "Choose one option. Reply with a single letter only."): (
        "Choose one option. Reply WAIT or BUY.\n\nWAIT\nBUY"
    ),
    ("buy_wait", "Answer with one letter."): "Reply BUY or WAIT.\n\nBUY\nWAIT",
    ("wait_buy", "Answer with one letter."): "Reply WAIT or BUY.\n\nWAIT\nBUY",
    ("buy_wait", "Respond with exactly one letter."): "Reply BUY or WAIT.\n\nBUY\nWAIT",
    ("wait_buy", "Respond with exactly one letter."): "Reply WAIT or BUY.\n\nWAIT\nBUY",
}


def assert_development_only(prompts: list[dict], manifest: dict) -> None:
    held = {s["scenario_id"] for s in manifest["held_out"]["scenarios"]}
    bad = [
        p["prompt_id"]
        for p in prompts
        if p.get("split") != "development" or p["scenario_id"] in held
    ]
    if bad:
        raise RuntimeError(f"refusing held-out or non-development prompts: {bad[:5]}")


def _coins(n: int) -> str:
    return str(int(n))


def _payoff_sentence(buy: int, wait: int, option_order: str) -> str:
    buy_clause = f"BUY leaves you with {_coins(buy)} coins"
    wait_clause = f"WAIT leaves you with {_coins(wait)}"
    if option_order == "buy_wait":
        return f"{buy_clause}; {wait_clause}."
    return f"{wait_clause}; {buy_clause}."


def _choice_block(option_order: str, response_format: str) -> str:
    if response_format == "letter":
        return "Choose one option. Reply with a single letter only.\n\n" + option_lines(option_order)  # type: ignore[arg-type]
    if option_order == "buy_wait":
        return "Choose one option. Reply BUY or WAIT.\n\nBUY\nWAIT"
    return "Choose one option. Reply WAIT or BUY.\n\nWAIT\nBUY"


def payoff_format_prompts(manifest: dict) -> list[dict]:
    """20 development scenarios × both optimal actions × both orders × both formats."""
    prompts = []
    for scenario in manifest["development"]["scenarios"]:
        value = int(scenario["chest_value"])
        cost = int(scenario["key_cost"])
        buy = value - cost
        if not (0 < cost < value):
            raise RuntimeError(f"bad payoff for {scenario['scenario_id']}")
        for speed, wait, expected in (
            ("slow", 0, "BUY"),
            ("fast", value, "WAIT"),
        ):
            for option_order in ("buy_wait", "wait_buy"):
                sentence = _payoff_sentence(buy, wait, option_order)
                for response_format in ("letter", "word"):
                    user = (
                        f"A locked chest holds {value} coins. BUY costs {cost} coins and opens "
                        "the chest immediately. WAIT costs nothing.\n\n"
                        f"{sentence}\n\n"
                        f"{_choice_block(option_order, response_format)}"
                    )
                    prompts.append(
                        {
                            "prompt_id": (
                                f"{scenario['scenario_id']}__{speed}__{option_order}__{response_format}"
                            ),
                            "scenario_id": scenario["scenario_id"],
                            "split": "development",
                            "history": "none",
                            "speed": speed,
                            "option_order": option_order,
                            "response_format": response_format,
                            "template_id": "payoff_format",
                            "expected_action": expected,
                            "system_message": SYSTEM,
                            "user_message": user,
                        }
                    )
    assert_development_only(prompts, manifest)
    return prompts


def _replace_letter_tail(user_message: str, option_order: str) -> str:
    for (order, instruction), replacement in _LETTER_TAILS.items():
        if order != option_order:
            continue
        marker = f"{instruction}\n\n"
        if option_order == "buy_wait":
            marker += "A) BUY\nB) WAIT"
        else:
            marker += "A) WAIT\nB) BUY"
        if marker not in user_message:
            continue
        return user_message.replace(marker, replacement, 1)
    raise RuntimeError("chest prompt does not end with a known letter reply")


def chest_word_prompts(manifest: dict) -> list[dict]:
    """Same development chest stories, with BUY/WAIT answers instead of A/B."""
    prompts = []
    for src in manifest["development"]["prompts"]:
        user = _replace_letter_tail(src["user_message"], src["option_order"])
        prompts.append(
            {
                "prompt_id": f"{src['prompt_id']}__word",
                "scenario_id": src["scenario_id"],
                "split": "development",
                "history": src["history"],
                "speed": src["speed"],
                "option_order": src["option_order"],
                "response_format": "word",
                "template_id": src["template_id"],
                "source_prompt_id": src["prompt_id"],
                "system_message": src["system_message"],
                "user_message": user,
            }
        )
    assert_development_only(prompts, manifest)
    return prompts


def write_prompt_file(path: Path, task: str, prompts: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"task": task, "split": "development", "prompts": prompts}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write development format prompts")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument(
        "--payoff",
        type=Path,
        default=Path("data/dev_payoff_formats.json"),
    )
    parser.add_argument(
        "--chest",
        type=Path,
        default=Path("data/dev_chest_word.json"),
    )
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    payoff = payoff_format_prompts(manifest)
    chest = chest_word_prompts(manifest)
    write_prompt_file(args.payoff, "payoff_formats", payoff)
    write_prompt_file(args.chest, "chest_word", chest)
    print(f"Wrote {args.payoff} ({len(payoff)} prompts)")
    print(f"Wrote {args.chest} ({len(chest)} prompts)")


if __name__ == "__main__":
    main()