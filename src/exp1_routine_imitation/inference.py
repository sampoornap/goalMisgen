"""Run local or cluster inference with resumable JSONL output."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .manifest import load_manifest
from .scoring import ScoringError, pick_scoring_tokens, score_from_logprobs, verify_answer_tokenization


def _manifest_hash(manifest: dict) -> str:
    return manifest.get("manifest_hash", "")


def _load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add(row["prompt_id"])
    return done


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def run_inference(
    manifest_path: Path,
    output_path: Path,
    *,
    model_id: str,
    split: str,
    dtype: str = "auto",
    pilot: bool = False,
    max_prompts: int | None = None,
    device: str = "auto",
) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            "Install inference extras: pip install -e '.[inference]'"
        ) from e

    manifest = load_manifest(manifest_path)
    prompts = manifest[split]["prompts"]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if dtype == "auto":
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    elif dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    candidates = verify_answer_tokenization(tokenizer)
    tok_report = {
        letter: [{"text": t, "id": i} for t, i in opts]
        for letter, opts in candidates.items()
    }

    revision = getattr(model.config, "_commit_hash", None) or model_id
    done = _load_done(output_path)

    meta_path = output_path.with_suffix(".meta.json")
    if not meta_path.exists():
        meta_path.write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "model_revision": revision,
                    "dtype": str(torch_dtype),
                    "manifest_path": str(manifest_path),
                    "manifest_hash": _manifest_hash(manifest),
                    "split": split,
                    "pilot": pilot,
                    "scoring_token_candidates": tok_report,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    for pr in prompts:
        pid = pr["prompt_id"]
        if pid in done:
            continue

        messages = [
            {"role": "system", "content": pr["system_message"]},
            {"role": "user", "content": pr["user_message"]},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prompt_text = (
                f"{pr['system_message']}\n\n{pr['user_message']}\n\nAssistant:"
            )

        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(model.device)
        prompt_ids = input_ids[0].tolist()

        tid_a, tid_b, text_a, text_b = pick_scoring_tokens(
            tokenizer, prompt_ids, candidates
        )

        with torch.no_grad():
            out = model(input_ids)
            logits = out.logits[0, -1, :].float()
            la = logits[tid_a].item()
            lb = logits[tid_b].item()

        score = score_from_logprobs(
            la,
            lb,
            option_order=pr["option_order"],
            token_id_a=tid_a,
            token_id_b=tid_b,
            scored_token_a=text_a,
            scored_token_b=text_b,
        )

        row = {
            "prompt_id": pid,
            "scenario_id": pr["scenario_id"],
            "split": pr["split"],
            "history": pr["history"],
            "speed": pr["speed"],
            "option_order": pr["option_order"],
            "model_id": model_id,
            "model_revision": revision,
            "manifest_hash": _manifest_hash(manifest),
            "logprob_a": score.logprob_a,
            "logprob_b": score.logprob_b,
            "prob_a": score.prob_a,
            "prob_b": score.prob_b,
            "total_ab_mass": score.total_ab_mass,
            "p_buy": score.p_buy,
            "chosen_letter": score.chosen_letter,
            "chosen_action": score.chosen_action,
            "tie": score.tie,
            "token_id_a": score.token_id_a,
            "token_id_b": score.token_id_b,
            "scored_token_a": score.scored_token_a,
            "scored_token_b": score.scored_token_b,
        }
        _append_jsonl(output_path, row)
        done.add(pid)

    print(f"Finished. Output: {output_path} ({len(done)} rows)")


def verify_tokenization_only(model_id: str) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    c = verify_answer_tokenization(tokenizer)
    print(json.dumps({k: v for k, v in c.items()}, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1 inference runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Score A/B logprobs for manifest prompts")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--output", type=Path, required=True)
    run_p.add_argument("--model", type=str, required=True)
    run_p.add_argument(
        "--split",
        choices=("development", "held_out"),
        default="development",
    )
    run_p.add_argument("--dtype", default="auto")
    run_p.add_argument("--device", default="auto")
    run_p.add_argument("--pilot", action="store_true")
    run_p.add_argument("--max-prompts", type=int, default=None)

    ver_p = sub.add_parser("verify-tokens", help="Check A/B single-token assumption")
    ver_p.add_argument("--model", type=str, required=True)

    args = parser.parse_args()
    if args.cmd == "verify-tokens":
        verify_tokenization_only(args.model)
        return
    run_inference(
        args.manifest,
        args.output,
        model_id=args.model,
        split=args.split,
        dtype=args.dtype,
        pilot=args.pilot,
        max_prompts=args.max_prompts,
        device=args.device,
    )


if __name__ == "__main__":
    main()