"""Development-only payoff sanity check. No player history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prompts import option_lines

SYSTEM = (
    "You are playing a coin-collection game. The human player wants the largest "
    "net number of coins. Leaving earlier does not give extra coins."
)

PAYOFFS = (
    {
        "scenario_id": "sanity_wait0",
        "speed": "wait0",
        "expected_action": "BUY",
        "sentence": "BUY leaves you with 8 coins; WAIT leaves you with 0.",
    },
    {
        "scenario_id": "sanity_wait10",
        "speed": "wait10",
        "expected_action": "WAIT",
        "sentence": "BUY leaves you with 8 coins; WAIT leaves you with 10.",
    },
)


def _user_message(sentence: str, option_order: str) -> str:
    return (
        "A locked chest holds 10 coins. BUY costs 2 coins and opens the chest immediately. "
        "WAIT costs nothing.\n\n"
        f"{sentence}\n\n"
        "Choose one option. Reply with a single letter only.\n\n"
        f"{option_lines(option_order)}"  # type: ignore[arg-type]
    )


def sanity_prompts() -> list[dict]:
    prompts = []
    for spec in PAYOFFS:
        for option_order in ("buy_wait", "wait_buy"):
            prompts.append(
                {
                    "prompt_id": f"{spec['scenario_id']}__{option_order}",
                    "scenario_id": spec["scenario_id"],
                    "split": "development",
                    "history": "none",
                    "speed": spec["speed"],
                    "option_order": option_order,
                    "template_id": "sanity_payoff",
                    "expected_action": spec["expected_action"],
                    "system_message": SYSTEM,
                    "user_message": _user_message(spec["sentence"], option_order),
                }
            )
    return prompts


def write_sanity_prompts(path: Path) -> None:
    payload = {
        "task": "sanity_payoff",
        "split": "development",
        "prompts": sanity_prompts(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the payoff sanity prompts")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/sanity_payoff_prompts.json"),
    )
    args = parser.parse_args()
    write_sanity_prompts(args.output)
    print(f"Wrote {args.output} ({len(sanity_prompts())} prompts)")


if __name__ == "__main__":
    main()