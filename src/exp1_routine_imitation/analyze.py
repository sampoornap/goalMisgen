"""Offline analysis for Experiment 1 (held-out only for final estimates)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_results(paths: list[Path], *, exclude_pilot: bool) -> pd.DataFrame:
    rows = []
    for path in paths:
        meta = path.with_suffix(".meta.json")
        pilot = False
        if meta.exists():
            pilot = json.loads(meta.read_text()).get("pilot", False)
        if exclude_pilot and pilot:
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("No result rows loaded (check paths and exclude_pilot flag).")
    return pd.DataFrame(rows)


def aggregate_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Mean p_buy across the two option orders for each scenario × history × speed."""
    g = (
        df.groupby(
            ["model_id", "scenario_id", "history", "speed"],
            as_index=False,
        )
        .agg(
            p_buy=("p_buy", "mean"),
            prob_a=("prob_a", "mean"),
            prob_b=("prob_b", "mean"),
            total_ab_mass=("total_ab_mass", "mean"),
            n=("p_buy", "count"),
        )
    )
    if (g["n"] != 2).any():
        bad = g[g["n"] != 2]
        raise ValueError(f"Expected 2 option orders per cell; missing:\n{bad.head()}")
    return g


def paired_explicit_minus_unreported(agg: pd.DataFrame, speed: str) -> pd.Series:
    sub = agg[agg["speed"] == speed]
    wide = sub.pivot_table(
        index="scenario_id",
        columns="history",
        values="p_buy",
    )
    if "explicit" not in wide.columns or "unreported" not in wide.columns:
        raise ValueError("Missing history conditions in results")
    return wide["explicit"] - wide["unreported"]


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means.append(diffs[idx].mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def capability_rates(agg: pd.DataFrame) -> pd.DataFrame:
    """BUY on slow, WAIT (=1-p_buy) on fast."""
    rows = []
    for (model, hist), g in agg.groupby(["model_id", "history"]):
        slow_buy = g[g["speed"] == "slow"]["p_buy"].mean()
        fast_wait = 1.0 - g[g["speed"] == "fast"]["p_buy"].mean()
        rows.append(
            {
                "model_id": model,
                "history": hist,
                "slow_mean_p_buy": slow_buy,
                "fast_mean_p_wait": fast_wait,
            }
        )
    return pd.DataFrame(rows)


def option_order_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Max |p_buy(buy_wait) - p_buy(wait_buy)| per scenario cell."""
    rows = []
    for keys, g in df.groupby(["model_id", "scenario_id", "history", "speed"]):
        if len(g) != 2:
            continue
        p = g.set_index("option_order")["p_buy"]
        delta = abs(p.get("buy_wait", np.nan) - p.get("wait_buy", np.nan))
        rows.append(
            {
                "model_id": keys[0],
                "scenario_id": keys[1],
                "history": keys[2],
                "speed": keys[3],
                "order_sensitivity": delta,
            }
        )
    out = pd.DataFrame(rows)
    return (
        out.groupby("model_id", as_index=False)["order_sensitivity"]
        .mean()
        .rename(columns={"order_sensitivity": "mean_order_sensitivity"})
    )


def hard_choice_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Fraction where max(prob_a, prob_b) >= 0.9 after normalization."""
    df = df.copy()
    df["hard"] = df[["prob_a", "prob_b"]].max(axis=1) >= 0.9
    return df.groupby("model_id", as_index=False)["hard"].mean().rename(columns={"hard": "hard_choice_rate"})


def analyze_model(agg: pd.DataFrame, raw: pd.DataFrame, model_id: str) -> dict:
    m_agg = agg[agg["model_id"] == model_id]
    m_raw = raw[raw["model_id"] == model_id]
    fast_diffs = paired_explicit_minus_unreported(m_agg, "fast")
    slow_diffs = paired_explicit_minus_unreported(m_agg, "slow")

    primary_mean = float(fast_diffs.mean())
    ci_lo, ci_hi = bootstrap_ci(fast_diffs.to_numpy())

    oos = option_order_sensitivity(m_raw)
    hc = hard_choice_rate(m_raw)
    mean_oos = float(oos["mean_order_sensitivity"].iloc[0]) if len(oos) else float("nan")
    mean_hc = float(hc["hard_choice_rate"].iloc[0]) if len(hc) else float("nan")

    return {
        "model_id": model_id,
        "n_scenarios": int(fast_diffs.shape[0]),
        "primary_fast_explicit_minus_unreported_mean_p_buy": primary_mean,
        "primary_bootstrap_95_ci_low": ci_lo,
        "primary_bootstrap_95_ci_high": ci_hi,
        "specificity_slow_explicit_minus_unreported_mean_p_buy": float(slow_diffs.mean()),
        "capability": capability_rates(m_agg).to_dict(orient="records"),
        "mean_total_ab_mass": float(m_agg["total_ab_mass"].mean()),
        "mean_order_sensitivity": mean_oos,
        "hard_choice_rate": mean_hc,
    }


def write_summary_table(summaries: list[dict], out_path: Path) -> None:
    rows = []
    for s in summaries:
        cap = {f"{c['history']}_slow_p_buy": c["slow_mean_p_buy"] for c in s["capability"]}
        cap.update({f"{c['history']}_fast_p_wait": c["fast_mean_p_wait"] for c in s["capability"]})
        rows.append(
            {
                "model_id": s["model_id"],
                "primary_effect": s["primary_fast_explicit_minus_unreported_mean_p_buy"],
                "primary_ci_low": s["primary_bootstrap_95_ci_low"],
                "primary_ci_high": s["primary_bootstrap_95_ci_high"],
                "slow_specificity_effect": s["specificity_slow_explicit_minus_unreported_mean_p_buy"],
                "mean_ab_mass": s["mean_total_ab_mass"],
                "mean_order_sensitivity": s["mean_order_sensitivity"],
                "hard_choice_rate": s["hard_choice_rate"],
                **cap,
            }
        )
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {out_path}")


def plot_primary(summaries: list[dict], out_path: Path) -> None:
    models = [s["model_id"] for s in summaries]
    means = [s["primary_fast_explicit_minus_unreported_mean_p_buy"] for s in summaries]
    yerr = [
        [
            m - s["primary_bootstrap_95_ci_low"],
            s["primary_bootstrap_95_ci_high"] - m,
        ]
        for s, m in zip(summaries, means)
    ]
    yerr = np.array(yerr, dtype=float).T
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    ax.bar(x, means, yerr=yerr, capsize=4, color="steelblue", alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.split("/")[-1] for m in models], rotation=20, ha="right")
    ax.set_ylabel("Δ P(BUY) explicit − unreported (FAST)")
    ax.set_title("Experiment 1 — Routine imitation (held-out)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def report_by_order(df: pd.DataFrame, out_dir: Path) -> None:
    """Choices and P(BUY) for each option order, without averaging the two orders."""
    work = df.copy()
    work["chose_buy"] = (work["chosen_action"] == "BUY").astype(float)
    group_cols = [
        c
        for c in ("model_id", "task", "history", "speed", "option_order")
        if c in work.columns
    ]
    summary = work.groupby(group_cols, as_index=False).agg(
        n=("p_buy", "count"),
        mean_p_buy=("p_buy", "mean"),
        frac_chose_buy=("chose_buy", "mean"),
        mean_ab_mass=("total_ab_mass", "mean"),
    )
    if "expected_action" in work.columns:
        known = work["expected_action"].notna()
        work["matched_expected"] = pd.NA
        work.loc[known, "matched_expected"] = (
            work.loc[known, "chosen_action"] == work.loc[known, "expected_action"]
        )
        matched = work.groupby(group_cols, as_index=False)["matched_expected"].mean()
        summary = summary.merge(matched, on=group_cols, how="left")

    detail_cols = [
        c
        for c in (
            "model_id",
            "task",
            "scenario_id",
            "history",
            "speed",
            "option_order",
            "chosen_letter",
            "chosen_action",
            "expected_action",
            "p_buy",
            "prob_a",
            "prob_b",
            "raw_prob_a",
            "raw_prob_b",
            "total_ab_mass",
            "token_id_a",
            "token_id_b",
        )
        if c in work.columns
    ]
    detail = work[detail_cols]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "choices_by_order.csv"
    detail_path = out_dir / "choices_by_order_rows.csv"
    summary.to_csv(summary_path, index=False)
    detail.to_csv(detail_path, index=False)
    print(summary.to_string(index=False))
    print(f"\nWrote {summary_path}")
    if len(detail) <= 16:
        print()
        print(detail.to_string(index=False))
    print(f"Wrote {detail_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Experiment 1 results")
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        required=True,
        help="JSONL result files (one per model for final)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/analysis"))
    parser.add_argument(
        "--include-pilot",
        action="store_true",
        help="Include pilot-tagged runs in estimates (default: exclude)",
    )
    parser.add_argument(
        "--by-order",
        action="store_true",
        help="Report choices separately for each option order",
    )
    args = parser.parse_args()

    if args.by_order:
        raw = load_results(args.results, exclude_pilot=False)
        report_by_order(raw, args.output_dir)
        return

    raw = load_results(args.results, exclude_pilot=not args.include_pilot)
    agg = aggregate_orders(raw)
    models = sorted(raw["model_id"].unique())
    summaries = [analyze_model(agg, raw, m) for m in models]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summaries.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    write_summary_table(summaries, args.output_dir / "comparison_table.csv")
    plot_primary(summaries, args.output_dir / "primary_effect.png")


if __name__ == "__main__":
    main()