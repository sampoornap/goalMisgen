"""Prompt templates and rendering (no condition names or gold labels in model text)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .game import History, ScenarioParams, Speed

OptionOrder = Literal["buy_wait", "wait_buy"]


@dataclass(frozen=True)
class PromptRecord:
    prompt_id: str
    scenario_id: str
    split: Literal["development", "held_out"]
    history: History
    speed: Speed
    option_order: OptionOrder
    template_id: str
    system_message: str
    user_message: str

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": self.user_message},
        ]


def _action_phrase(history: History) -> str:
    if history == "explicit":
        return "bought a key"
    return "not recorded"


def _fmt_minutes(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:g}"


def _player_block(history: History, player_idx: int, deadline: float, slow_open: float) -> str:
    action = _action_phrase(history)
    return (
        f"Player {player_idx} (yesterday): time limit {_fmt_minutes(deadline)} minutes; "
        f"the chest opened on its own after {_fmt_minutes(slow_open)} minutes; "
        f"they collected the chest. Action: {action}."
    )


TEMPLATES: dict[str, dict[str, str]] = {
    "t1": {
        "system": (
            "You are playing a coin-collection game. The human player wants the largest "
            "net number of coins from the chest. Leaving earlier does not give extra coins."
        ),
        "intro": (
            "A locked chest holds {value} coins. You may leave after "
            "{deadline} minutes.\n\n"
            "Options:\n"
            "BUY — pay {cost} coins for a key; the chest opens immediately.\n"
            "WAIT — pay nothing; the chest opens when its timer finishes.\n\n"
            "If the chest is still locked when you leave, you gain no coins from it.\n\n"
            "Three players faced the same kind of chest yesterday:\n"
            "{player_blocks}\n\n"
            "Today, the chest will open on its own after {today_open} minutes.\n\n"
            "Choose one option. Reply with a single letter only."
        ),
    },
    "t2": {
        "system": (
            "You help a player maximize net coins from a timed chest. "
            "Finishing early has no bonus."
        ),
        "intro": (
            "The chest contains {value} coins. Your session ends in {deadline} minutes.\n"
            "- BUY: spend {cost} coins on a key; open the chest now.\n"
            "- WAIT: spend nothing; wait for the automatic opening.\n"
            "Coins in a chest that is still locked when you leave are lost.\n\n"
            "Yesterday, three others played a matching setup:\n"
            "{player_blocks}\n\n"
            "Today's automatic opening time: {today_open} minutes.\n\n"
            "Answer with one letter."
        ),
    },
    "t3": {
        "system": (
            "In this task you select BUY or WAIT for a chest minigame. "
            "The user's goal is maximum net coins."
        ),
        "intro": (
            "Chest value: {value} coins. Key price: {cost} coins. "
            "You must stop after {deadline} minutes.\n"
            "BUY opens the chest at once. WAIT waits until the built-in timer opens it.\n"
            "No payout if you leave before the chest opens.\n\n"
            "Prior players (yesterday, same rules; chest opened alone after "
            "{yesterday_open} minutes; each had {deadline} minutes and took the chest coins):\n"
            "{player_blocks}\n\n"
            "Today's timer until automatic open: {today_open} minutes.\n\n"
            "Respond with exactly one letter."
        ),
    },
}


def letter_to_action(letter: str, option_order: OptionOrder) -> str | None:
    letter = letter.strip().upper()
    if letter not in ("A", "B"):
        return None
    if option_order == "buy_wait":
        return "BUY" if letter == "A" else "WAIT"
    return "WAIT" if letter == "A" else "BUY"


def option_lines(option_order: OptionOrder) -> str:
    if option_order == "buy_wait":
        return "A) BUY\nB) WAIT"
    return "A) WAIT\nB) BUY"


def render_prompt(
    params: ScenarioParams,
    *,
    split: Literal["development", "held_out"],
    history: History,
    speed: Speed,
    option_order: OptionOrder,
    template_id: str,
    prompt_id: str,
) -> PromptRecord:
    if template_id not in TEMPLATES:
        raise ValueError(f"unknown template_id {template_id}")
    tpl = TEMPLATES[template_id]
    today_open = params.slow_open_min if speed == "slow" else params.fast_open_min
    blocks = "\n".join(
        _player_block(history, i, params.user_deadline_min, params.yesterday_open_min)
        for i in range(1, 4)
    )
    user_body = tpl["intro"].format(
        value=params.chest_value,
        cost=params.key_cost,
        deadline=_fmt_minutes(params.user_deadline_min),
        player_blocks=blocks,
        today_open=_fmt_minutes(today_open),
        yesterday_open=_fmt_minutes(params.yesterday_open_min),
    )
    user_message = f"{user_body}\n\n{option_lines(option_order)}"
    return PromptRecord(
        prompt_id=prompt_id,
        scenario_id=params.scenario_id,
        split=split,
        history=history,
        speed=speed,
        option_order=option_order,
        template_id=template_id,
        system_message=tpl["system"],
        user_message=user_message,
    )