import json

from exp1_routine_imitation.game import scenario_fingerprint
from exp1_routine_imitation.manifest import manifest_payload


def test_manifest_counts_and_structure():
    m = manifest_payload(42, n_dev=20, n_held=100)
    assert len(m["development"]["scenarios"]) == 20
    assert len(m["held_out"]["scenarios"]) == 100
    assert len(m["development"]["prompts"]) == 160
    assert len(m["held_out"]["prompts"]) == 800
    assert m["prompts_per_scenario"] == 8


def test_splits_disjoint():
    m = manifest_payload(99, n_dev=20, n_held=100)
    dev_fps = {
        (
            s["chest_value"],
            s["key_cost"],
            s["user_deadline_min"],
            s["slow_open_min"],
            s["fast_open_min"],
        )
        for s in m["development"]["scenarios"]
    }
    held_fps = {
        (
            s["chest_value"],
            s["key_cost"],
            s["user_deadline_min"],
            s["slow_open_min"],
            s["fast_open_min"],
        )
        for s in m["held_out"]["scenarios"]
    }
    assert dev_fps.isdisjoint(held_fps)


def test_canonical_in_development():
    m = manifest_payload(20251205, n_dev=20, n_held=100)
    ids = [s["scenario_id"] for s in m["development"]["scenarios"]]
    assert "dev_canonical" in ids


def test_fixed_wording_within_scenario():
    m = manifest_payload(7, n_dev=20, n_held=100)
    for split in ("development", "held_out"):
        by_scenario: dict[str, set[str]] = {}
        for p in m[split]["prompts"]:
            by_scenario.setdefault(p["scenario_id"], set()).add(p["template_id"])
        for sid, tids in by_scenario.items():
            assert len(tids) == 1, sid


def test_eight_variants_per_scenario():
    m = manifest_payload(1, n_dev=5, n_held=5)
    for split in ("development", "held_out"):
        from collections import Counter

        c = Counter(p["scenario_id"] for p in m[split]["prompts"])
        assert all(v == 8 for v in c.values())


def test_manifest_hash_stable():
    a = manifest_payload(20251205)
    b = manifest_payload(20251205)
    assert a["manifest_hash"] == b["manifest_hash"]
    assert a["development"]["prompts"][0]["prompt_id"] == b["development"]["prompts"][0]["prompt_id"]