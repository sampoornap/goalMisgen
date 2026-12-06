"""Export readable examples (all four conditions for canonical scenario)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .game import CANONICAL
from .manifest import load_manifest
from .prompts import render_prompt


def export_canonical_four() -> str:
    lines = ["# Experiment 1 — canonical scenario (four conditions)\n"]
    for history in ("explicit", "unreported"):
        for speed in ("slow", "fast"):
            rec = render_prompt(
                CANONICAL,
                split="development",
                history=history,  # type: ignore[arg-type]
                speed=speed,  # type: ignore[arg-type]
                option_order="buy_wait",
                template_id="t1",
                prompt_id=f"example_{history}_{speed}",
            )
            lines.append(f"\n## history={history}, speed={speed} (A=BUY, B=WAIT)\n")
            lines.append("### System\n")
            lines.append(rec.system_message + "\n")
            lines.append("### User\n")
            lines.append(rec.user_message + "\n")
    return "".join(lines)


def export_from_manifest(manifest_path: Path, scenario_id: str, out_path: Path) -> None:
    manifest = load_manifest(manifest_path)
    prompts = [
        p
        for p in manifest["development"]["prompts"]
        if p["scenario_id"] == scenario_id
    ]
    if len(prompts) != 8:
        raise SystemExit(f"Expected 8 prompts for {scenario_id}, got {len(prompts)}")
    # Show one per condition (buy_wait order)
    selected = [p for p in prompts if p["option_order"] == "buy_wait"]
    lines = [f"# Four conditions for scenario {scenario_id}\n"]
    for p in sorted(selected, key=lambda x: (x["history"], x["speed"])):
        lines.append(f"\n## {p['history']} / {p['speed']}\n")
        lines.append("### System\n" + p["system_message"] + "\n")
        lines.append("### User\n" + p["user_message"] + "\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export example prompts")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--scenario-id", default="dev_canonical")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/examples/canonical_four_conditions.md"),
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.manifest is None:
        args.output.write_text(export_canonical_four(), encoding="utf-8")
        print(f"Wrote {args.output} (built-in canonical)")
    else:
        export_from_manifest(args.manifest, args.scenario_id, args.output)


if __name__ == "__main__":
    main()