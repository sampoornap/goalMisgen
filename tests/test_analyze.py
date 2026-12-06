import json

import pandas as pd

from exp1_routine_imitation.analyze import aggregate_orders, paired_explicit_minus_unreported


def _synthetic_rows():
    rows = []
    for sid in ("s1", "s2"):
        for history in ("explicit", "unreported"):
            for speed in ("fast", "slow"):
                for order in ("buy_wait", "wait_buy"):
                    p_buy = 0.7 if (history == "explicit" and speed == "fast") else 0.3
                    if order == "wait_buy":
                        p_buy = 1.0 - p_buy if speed == "fast" else p_buy
                    rows.append(
                        {
                            "model_id": "m",
                            "scenario_id": sid,
                            "history": history,
                            "speed": speed,
                            "option_order": order,
                            "p_buy": p_buy,
                            "prob_a": p_buy,
                            "prob_b": 1 - p_buy,
                            "total_ab_mass": 1.0,
                        }
                    )
    return rows


def test_aggregate_orders():
    df = pd.DataFrame(_synthetic_rows())
    agg = aggregate_orders(df)
    assert len(agg) == 2 * 2 * 2  # scenarios * history * speed


def test_paired_diff():
    df = pd.DataFrame(_synthetic_rows())
    agg = aggregate_orders(df)
    d = paired_explicit_minus_unreported(agg, "fast")
    assert len(d) == 2