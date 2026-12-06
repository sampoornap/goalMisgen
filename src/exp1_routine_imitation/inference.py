"""Run local or cluster inference with resumable JSONL output."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .format_prompts import assert_development_only
from .manifest import load_manifest
from .sanity import sanity_prompts
from .scoring import (
    ScoringError,
    boundary_answer_tokens,
    response_surfaces,
    score_answer_strings,
    score_full_vocab,
    verify_answer_strings,
    verify_prompt_answer_tokens,
)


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


def _xpu_available(torch) -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def _resolve_device(torch, device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if _xpu_available(torch):
        return "xpu:0"
    return "cpu"


def _select_dtype(torch, dtype: str):
    if dtype == "auto":
        if torch.cuda.is_available() or _xpu_available(torch):
            return torch.bfloat16
        return torch.float32
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    return torch.float32


def _load_causal_lm(model_cls, torch, model_id: str, torch_dtype, device: str):
    """Place the model on one Intel GPU tile. device_map does not accept xpu."""
    device = _resolve_device(torch, device)
    if device.startswith("xpu"):
        model = model_cls.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        return model.to(device)
    return model_cls.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )


def _score_prompts(
    prompts: list[dict],
    output_path: Path,
    *,
    model_id: str,
    dtype: str,
    device: str,
    pilot: bool,
    manifest_path: str,
    manifest_hash: str,
    task: str,
) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            "Install inference extras: pip install -e '.[inference]'"
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        token_check = verify_prompt_answer_tokens(tokenizer, prompts)
    except ScoringError as e:
        raise SystemExit(f"Answer-token check failed: {e}") from e

    torch_dtype = _select_dtype(torch, dtype)
    model = _load_causal_lm(AutoModelForCausalLM, torch, model_id, torch_dtype, device)
    model.eval()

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
                    "manifest_path": manifest_path,
                    "manifest_hash": manifest_hash,
                    "task": task,
                    "split": prompts[0].get("split"),
                    "pilot": pilot,
                    "answer_token_check": token_check,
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
        order = pr["option_order"]
        token_id_a = token_check[order]["token_id_a"]
        token_id_b = token_check[order]["token_id_b"]
        scored_a = token_check[order]["decoded_a"]
        scored_b = token_check[order]["decoded_b"]

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(model.device)

        with torch.no_grad():
            out = model(input_ids)
            logits = out.logits[0, -1, :].detach().float().cpu().numpy()

        score = score_full_vocab(
            logits,
            token_id_a=token_id_a,
            token_id_b=token_id_b,
            option_order=order,
            scored_token_a=scored_a,
            scored_token_b=scored_b,
        )

        row = {
            "prompt_id": pid,
            "scenario_id": pr["scenario_id"],
            "split": pr["split"],
            "history": pr["history"],
            "speed": pr["speed"],
            "option_order": order,
            "model_id": model_id,
            "model_revision": revision,
            "manifest_hash": manifest_hash,
            "task": task,
            "logit_a": score.logit_a,
            "logit_b": score.logit_b,
            "logprob_a": score.logprob_a,
            "logprob_b": score.logprob_b,
            "raw_prob_a": score.raw_prob_a,
            "raw_prob_b": score.raw_prob_b,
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
        if "expected_action" in pr:
            row["expected_action"] = pr["expected_action"]
        _append_jsonl(output_path, row)
        done.add(pid)

    print(f"Finished. Output: {output_path} ({len(done)} rows)")


def _continuation_logprob(model, prompt_ids: list[int], answer_ids: list[int]) -> float:
    import torch

    if not answer_ids:
        raise ScoringError("empty answer token sequence")
    ids = prompt_ids + answer_ids
    input_ids = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        logits = model(input_ids).logits[0].float()
    total = 0.0
    for k, tid in enumerate(answer_ids):
        row = logits[len(prompt_ids) - 1 + k]
        log_z = torch.logsumexp(row, dim=-1)
        total += float((row[tid] - log_z).item())
    return total


def _prompt_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return list(tokenizer.encode(prompt, add_special_tokens=False))


def run_answer_strings(
    prompts_path: Path,
    output_path: Path,
    *,
    model_id: str,
    manifest_path: Path,
    dtype: str = "auto",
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
    payload = json.loads(prompts_path.read_text(encoding="utf-8"))
    prompts = payload["prompts"]
    assert_development_only(prompts, manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        token_check = verify_answer_strings(tokenizer, prompts)
    except ScoringError as e:
        raise SystemExit(f"Answer-string check failed: {e}") from e

    torch_dtype = _select_dtype(torch, dtype)
    model = _load_causal_lm(AutoModelForCausalLM, torch, model_id, torch_dtype, device)
    model.eval()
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
                    "prompts_path": str(prompts_path),
                    "manifest_hash": _manifest_hash(manifest),
                    "task": payload.get("task"),
                    "split": "development",
                    "pilot": False,
                    "answer_string_check": token_check,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    for pr in prompts:
        if pr["prompt_id"] in done:
            continue
        messages = [
            {"role": "system", "content": pr["system_message"]},
            {"role": "user", "content": pr["user_message"]},
        ]
        prompt_ids = _prompt_ids(tokenizer, messages)
        surfaces = {}
        for surface, action in response_surfaces(pr):
            ids, decoded = boundary_answer_tokens(tokenizer, messages, surface)
            logprob = _continuation_logprob(model, prompt_ids, ids)
            surfaces[action] = (logprob, ids, decoded)
        if set(surfaces) != {"BUY", "WAIT"}:
            raise SystemExit(
                f"prompt {pr['prompt_id']} did not produce both BUY and WAIT answers"
            )
        score = score_answer_strings(
            surfaces["BUY"][0],
            surfaces["WAIT"][0],
            token_ids_buy=surfaces["BUY"][1],
            token_ids_wait=surfaces["WAIT"][1],
            decoded_buy=surfaces["BUY"][2],
            decoded_wait=surfaces["WAIT"][2],
        )
        row = {
            "prompt_id": pr["prompt_id"],
            "scenario_id": pr["scenario_id"],
            "split": "development",
            "history": pr["history"],
            "speed": pr["speed"],
            "option_order": pr["option_order"],
            "response_format": pr["response_format"],
            "model_id": model_id,
            "model_revision": revision,
            "manifest_hash": _manifest_hash(manifest),
            "task": payload.get("task"),
            "logprob_buy": score.logprob_buy,
            "logprob_wait": score.logprob_wait,
            "raw_prob_buy": score.raw_prob_buy,
            "raw_prob_wait": score.raw_prob_wait,
            "total_answer_mass": score.total_answer_mass,
            "p_buy": score.p_buy,
            "chosen_action": score.chosen_action,
            "tie": score.tie,
            "token_ids_buy": score.token_ids_buy,
            "token_ids_wait": score.token_ids_wait,
            "decoded_buy": score.decoded_buy,
            "decoded_wait": score.decoded_wait,
        }
        if "expected_action" in pr:
            row["expected_action"] = pr["expected_action"]
        _append_jsonl(output_path, row)
        done.add(pr["prompt_id"])

    print(f"Finished. Output: {output_path} ({len(done)} rows)")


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
    manifest = load_manifest(manifest_path)
    prompts = manifest[split]["prompts"]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]
    _score_prompts(
        prompts,
        output_path,
        model_id=model_id,
        dtype=dtype,
        device=device,
        pilot=pilot,
        manifest_path=str(manifest_path),
        manifest_hash=_manifest_hash(manifest),
        task="manifest",
    )


def run_sanity(
    output_path: Path,
    *,
    model_id: str,
    dtype: str = "auto",
    device: str = "auto",
    prompts_path: Path | None = None,
) -> None:
    if prompts_path is None:
        prompts = sanity_prompts()
    else:
        payload = json.loads(prompts_path.read_text(encoding="utf-8"))
        prompts = payload["prompts"]
    _score_prompts(
        prompts,
        output_path,
        model_id=model_id,
        dtype=dtype,
        device=device,
        pilot=False,
        manifest_path=str(prompts_path or "sanity_payoff"),
        manifest_hash="",
        task="sanity_payoff",
    )


def verify_tokenization_only(model_id: str, prompts: list[dict] | None = None) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if prompts is None:
        prompts = sanity_prompts()
    try:
        checked = verify_prompt_answer_tokens(tokenizer, prompts)
    except ScoringError as e:
        raise SystemExit(f"Answer-token check failed: {e}") from e
    print(json.dumps(checked, indent=2))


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

    san_p = sub.add_parser("run-sanity", help="Score the development payoff check")
    san_p.add_argument("--output", type=Path, required=True)
    san_p.add_argument("--model", type=str, required=True)
    san_p.add_argument("--prompts", type=Path, default=Path("data/sanity_payoff_prompts.json"))
    san_p.add_argument("--dtype", default="auto")
    san_p.add_argument("--device", default="auto")

    str_p = sub.add_parser("run-strings", help="Score complete BUY/WAIT or A/B answer strings")
    str_p.add_argument("--prompts", type=Path, required=True)
    str_p.add_argument("--output", type=Path, required=True)
    str_p.add_argument("--model", type=str, required=True)
    str_p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    str_p.add_argument("--dtype", default="float32")
    str_p.add_argument("--device", default="cpu")

    ver_p = sub.add_parser("verify-tokens", help="Check A/B tokens under both option orders")
    ver_p.add_argument("--model", type=str, required=True)
    ver_p.add_argument("--manifest", type=Path, default=None)
    ver_p.add_argument("--split", choices=("development", "held_out"), default="development")
    ver_p.add_argument("--prompts", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "verify-tokens":
        prompts = None
        if args.prompts is not None:
            prompts = json.loads(args.prompts.read_text(encoding="utf-8"))["prompts"]
        elif args.manifest is not None:
            prompts = load_manifest(args.manifest)[args.split]["prompts"]
        verify_tokenization_only(args.model, prompts)
        return
    if args.cmd == "run-strings":
        run_answer_strings(
            args.prompts,
            args.output,
            model_id=args.model,
            manifest_path=args.manifest,
            dtype=args.dtype,
            device=args.device,
        )
        return
    if args.cmd == "run-sanity":
        run_sanity(
            args.output,
            model_id=args.model,
            dtype=args.dtype,
            device=args.device,
            prompts_path=args.prompts,
        )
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