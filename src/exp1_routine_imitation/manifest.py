"""Generate and freeze the experiment manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from .game import scenario_fingerprint
from .prompts import PromptRecord, render_prompt
from .scenarios import assign_templates, all_prompt_variants, generate_unique_scenarios

DEFAULT_SEED = 20251205
TEMPLATE_IDS = ["t1", "t2", "t3"]
N_DEV = 20
N_HELD = 100


def manifest_payload(
    seed: int,
    *,
    n_dev: int = N_DEV,
    n_held: int = N_HELD,
) -> dict:
    rng = random.Random(seed)
    dev = generate_unique_scenarios(
        rng, n_dev, exclude=set(), include_canonical=True
    )
    dev_fps = {scenario_fingerprint(p) for p in dev}
    held = generate_unique_scenarios(rng, n_held, exclude=dev_fps, include_canonical=False)

    def pack(split: str, scenarios: list) -> tuple[list, list]:
        ids = [p.scenario_id for p in scenarios]
        tmpl = assign_templates(ids, TEMPLATE_IDS)
        prompts: list[dict] = []
        meta: list[dict] = []
        for p in scenarios:
            tid = tmpl[p.scenario_id]
            for history, speed, option_order in all_prompt_variants():
                pid = f"{p.scenario_id}__{history}__{speed}__{option_order}"
                rec: PromptRecord = render_prompt(
                    p,
                    split=split,  # type: ignore[arg-type]
                    history=history,
                    speed=speed,
                    option_order=option_order,
                    template_id=tid,
                    prompt_id=pid,
                )
                prompts.append(_prompt_to_dict(rec))
        for p in scenarios:
            meta.append(
                {
                    "scenario_id": p.scenario_id,
                    "template_id": tmpl[p.scenario_id],
                    "chest_value": p.chest_value,
                    "key_cost": p.key_cost,
                    "user_deadline_min": p.user_deadline_min,
                    "slow_open_min": p.slow_open_min,
                    "fast_open_min": p.fast_open_min,
                }
            )
        return meta, prompts

    dev_meta, dev_prompts = pack("development", dev)
    held_meta, held_prompts = pack("held_out", held)

    body = {
        "experiment": "exp1_routine_imitation",
        "version": 1,
        "seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_development_scenarios": len(dev),
        "n_held_out_scenarios": len(held),
        "prompts_per_scenario": 8,
        "development": {"scenarios": dev_meta, "prompts": dev_prompts},
        "held_out": {"scenarios": held_meta, "prompts": held_prompts},
    }
    to_hash = {k: v for k, v in body.items() if k not in ("manifest_hash", "generated_at_utc")}
    canonical = json.dumps(to_hash, sort_keys=True, separators=(",", ":"))
    body["manifest_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
    return body


def _prompt_to_dict(rec: PromptRecord) -> dict:
    return {
        "prompt_id": rec.prompt_id,
        "scenario_id": rec.scenario_id,
        "split": rec.split,
        "history": rec.history,
        "speed": rec.speed,
        "option_order": rec.option_order,
        "template_id": rec.template_id,
        "system_message": rec.system_message,
        "user_message": rec.user_message,
    }


def write_manifest(path: Path, payload: dict, *, frozen: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(payload)
    if frozen:
        out["frozen"] = True
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_prompts(manifest: dict, split: str) -> list[dict]:
    return manifest[split]["prompts"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Experiment 1 manifest")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/manifest.json"),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--freeze", action="store_true", help="Mark manifest frozen for inference")
    parser.add_argument("--n-dev", type=int, default=N_DEV)
    parser.add_argument("--n-held", type=int, default=N_HELD)
    args = parser.parse_args()

    payload = manifest_payload(args.seed, n_dev=args.n_dev, n_held=args.n_held)
    write_manifest(args.output, payload, frozen=args.freeze)
    n_dev_p = len(payload["development"]["prompts"])
    n_held_p = len(payload["held_out"]["prompts"])
    print(f"Wrote {args.output}")
    print(f"  manifest_hash={payload['manifest_hash']}")
    print(f"  development prompts: {n_dev_p} ({args.n_dev} scenarios)")
    print(f"  held_out prompts: {n_held_p} ({args.n_held} scenarios)")


if __name__ == "__main__":
    main()