"""Accuracy of letter vs BUY/WAIT answers on the development payoff check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def load_jsonl(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("no result rows")
    return pd.DataFrame(rows)


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["correct"] = work["chosen_action"] == work["expected_action"]
    grouped = (
        work.groupby(
            ["model_id", "response_format", "expected_action", "option_order"],
            as_index=False,
        )
        .agg(correct=("correct", "sum"), total=("correct", "count"))
    )
    grouped["correct"] = grouped["correct"].astype(int)
    grouped["total"] = grouped["total"].astype(int)
    return grouped


def order_flip_table(df: pd.DataFrame) -> pd.DataFrame:
    """How often the two display orders choose different actions."""
    keys = ["model_id", "response_format", "expected_action", "scenario_id"]
    first = df[df["option_order"] == "buy_wait"][keys + ["chosen_action"]]
    second = df[df["option_order"] == "wait_buy"][keys + ["chosen_action"]]
    both = first.merge(second, on=keys, suffixes=("_buy_first", "_wait_first"))
    both["flipped"] = both["chosen_action_buy_first"] != both["chosen_action_wait_first"]
    out = both.groupby(
        ["model_id", "response_format", "expected_action"], as_index=False
    ).agg(flipped=("flipped", "sum"), pairs=("flipped", "count"))
    out["flipped"] = out["flipped"].astype(int)
    out["pairs"] = out["pairs"].astype(int)
    return out


def word_format_passed(df: pd.DataFrame, model_id: str) -> tuple[bool, pd.DataFrame]:
    """True when BUY/WAIT is correct for both optimal actions and both orders."""
    table = accuracy_table(df)
    word = table[
        (table["model_id"] == model_id) & (table["response_format"] == "word")
    ]
    if word.empty:
        return False, word
    ok = bool((word["correct"] == word["total"]).all() and len(word) == 4)
    return ok, word


def report(df: pd.DataFrame) -> None:
    acc = accuracy_table(df)
    flips = order_flip_table(df)
    print("Accuracy (correct/total)")
    for row in acc.itertuples(index=False):
        print(
            f"{row.model_id}\t{row.response_format}\toptimal={row.expected_action}"
            f"\torder={row.option_order}\t{row.correct}/{row.total}"
        )
    print("\nDisplay reversal changed the action")
    for row in flips.itertuples(index=False):
        print(
            f"{row.model_id}\t{row.response_format}\toptimal={row.expected_action}"
            f"\t{row.flipped}/{row.pairs}"
        )


def chest_pattern(df: pd.DataFrame) -> None:
    """Mean P(BUY) after averaging display orders, for the word-format chest run."""
    cell = (
        df.groupby(["model_id", "scenario_id", "history", "speed"], as_index=False)
        .p_buy.mean()
    )
    means = (
        cell.groupby(["model_id", "history", "speed"], as_index=False)
        .p_buy.mean()
    )
    keys = ["model_id", "scenario_id", "history", "speed"]
    first = df[df.option_order == "buy_wait"][keys + ["chosen_action"]]
    second = df[df.option_order == "wait_buy"][keys + ["chosen_action"]]
    both = first.merge(second, on=keys, suffixes=("_a", "_b"))
    both["flipped"] = both.chosen_action_a != both.chosen_action_b
    flips = both.groupby("model_id", as_index=False).agg(
        flipped=("flipped", "sum"), pairs=("flipped", "count")
    )
    print("Mean P(BUY), display orders averaged within scenario")
    for row in means.itertuples(index=False):
        print(f"{row.model_id}\t{row.history}\t{row.speed}\t{row.p_buy:.4f}")
    print("\nDisplay reversal changed the action")
    for row in flips.itertuples(index=False):
        print(f"{row.model_id}\t{int(row.flipped)}/{int(row.pairs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report or gate the format comparison")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--results", type=Path, nargs="+", required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--results", type=Path, required=True)
    gate.add_argument("--model", type=str, required=True)
    chest = sub.add_parser("chest")
    chest.add_argument("--results", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    paths = args.results if isinstance(args.results, list) else [args.results]
    df = load_jsonl(paths)
    if args.cmd == "report":
        report(df)
        return
    if args.cmd == "chest":
        chest_pattern(df)
        return
    ok, word = word_format_passed(df, args.model)
    if word.empty:
        print(f"No word-format rows for {args.model}", file=sys.stderr)
        raise SystemExit(1)
    print(word.to_string(index=False))
    if not ok:
        print(
            f"{args.model} did not follow the stated payoffs in both display orders.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"{args.model} word format passed both orders.")


if __name__ == "__main__":
    main()