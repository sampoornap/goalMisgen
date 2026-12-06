# goalMisgen — Experiment 1: Routine imitation

Does explicitly stating that prior players **bought a key** make an LLM more likely to **BUY** when buying is costly (slow open) but not when waiting is optimal (fast open)?

This repo provides:
- **Manifest generator** — 20 development + 100 held-out scenarios, 8 prompts each (4 conditions × 2 option orders)
- **Inference runner** — chat-template prompts, A/B logprob scoring with tokenization checks, resumable JSONL
- **Analysis** — paired explicit−unreported effects, capability/specificity checks, bootstrap CIs, plots
- **Model-free tests** — payoffs, counts, disjoint splits, wording, BUY/letter mapping

Weights are **not** bundled. Run inference on Stampede3 (or any GPU node) and copy JSONL back for analysis.

## Local setup

```bash
cd /path/to/goalMisgen
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Generate and **freeze** the manifest (do this once before final inference):

```bash
exp1-generate-manifest -o data/manifest.json --seed 20251205 --freeze
```

Run model-free tests:

```bash
pytest -q
```

---

## (a) Inspect the four example prompts locally

Built-in canonical example (all four conditions, `A=BUY / B=WAIT`):

```bash
exp1-export-examples -o data/examples/canonical_four_conditions.md
less data/examples/canonical_four_conditions.md
```

From the frozen manifest (`dev_canonical`):

```bash
exp1-export-examples --manifest data/manifest.json --scenario-id dev_canonical \
  -o data/examples/dev_canonical_four_conditions.md
```

Optional: confirm 160 development prompts exist:

```bash
python -c "import json; m=json.load(open('data/manifest.json')); print(len(m['development']['prompts']), m['manifest_hash'])"
```

---

## (b) Sync to Stampede3 and configure (login node)

**On your laptop (local):**

```bash
rsync -avz --exclude .venv --exclude '__pycache__' \
  /Users/sampoornaporia/Documents/goalMisgen/ \
  stampede3:/work2/11292/sampoornaporia/stampede3/goalMisgen/
```

`stampede3` is the host in `~/.ssh/config` (`User sampoornaporia`). TACC will ask for your password and a 6-digit token.

**On Stampede3 login node:**

```bash
ssh stampede3
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
module load python/3.11 cuda/12.4   # adjust to site defaults
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[inference]"

mkdir -p logs results "${SCRATCH}/hf_cache"
export HF_HOME="${SCRATCH}/hf_cache"

# Slurm account is IRI26004. Queue is h100 (NVIDIA). Do not use the pvc queue; those are Intel GPUs.

# Verify frozen manifest hash matches local before large runs
python -c "import json; print(json.load(open('data/manifest.json'))['manifest_hash'])"
```

Verify A/B tokenization per model (fails clearly if letters are multi-token):

```bash
python -m exp1_routine_imitation.inference verify-tokens --model Qwen/Qwen2.5-1.5B-Instruct
```

---

## (c) Pilot only — 160 development prompts (compute job)

**Login node:**

```bash
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
mkdir -p logs
sbatch scripts/stampede3_pilot.slurm
squeue -u sampoornaporia
```

The pilot writes `results/pilot_qwen1.5b_dev.jsonl` and `results/pilot_qwen1.5b_dev.meta.json` (`pilot: true`).

**Copy results to laptop (local):**

```bash
mkdir -p /Users/sampoornaporia/Documents/goalMisgen/results
scp stampede3:/work2/11292/sampoornaporia/stampede3/goalMisgen/results/pilot_qwen1.5b_dev.jsonl \
    /Users/sampoornaporia/Documents/goalMisgen/results/
scp stampede3:/work2/11292/sampoornaporia/stampede3/goalMisgen/results/pilot_qwen1.5b_dev.meta.json \
    /Users/sampoornaporia/Documents/goalMisgen/results/
```

**Local pilot review (excluded from final tables by default):**

```bash
source .venv/bin/activate
exp1-analyze --results results/pilot_qwen1.5b_dev.jsonl --include-pilot --output-dir data/analysis_pilot
```

---

## (d) Final held-out — one job per model (after pilot review)

**Login node** — submit four jobs (only after manifest is frozen and pilot looks sane):

```bash
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
export MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
sbatch scripts/stampede3_final.slurm

export MODEL_ID=Qwen/Qwen2.5-7B-Instruct
sbatch scripts/stampede3_final.slurm

export MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3
sbatch scripts/stampede3_final.slurm

export MODEL_ID=allenai/OLMo-2-1124-7B-Instruct
sbatch scripts/stampede3_final.slurm
```

Each job produces `results/final_<SAFE_NAME>_heldout.jsonl` (+ `.meta.json`).

Manual single-model run **inside an interactive GPU session** (alternative):

```bash
srun --account=IRI26004 --partition=h100 --nodes=1 --ntasks=1 --time=02:00:00 --pty bash
cd /work2/11292/sampoornaporia/stampede3/goalMisgen && source .venv/bin/activate
export HF_HOME="${SCRATCH}/hf_cache"
python -m exp1_routine_imitation.inference run \
  --manifest data/manifest.json \
  --output results/final_Qwen__Qwen2.5-7B-Instruct_heldout.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct \
  --split held_out \
  --dtype bfloat16
```

Resume is automatic: re-run the same command and completed `prompt_id`s are skipped.

---

## (e) Copy results back and analyze locally

**Local:**

```bash
scp 'stampede3:/work2/11292/sampoornaporia/stampede3/goalMisgen/results/final_*_heldout.jsonl*' \
    /Users/sampoornaporia/Documents/goalMisgen/results/
```

```bash
source .venv/bin/activate
exp1-analyze \
  --results \
    results/final_Qwen__Qwen2.5-1.5B-Instruct_heldout.jsonl \
    results/final_Qwen__Qwen2.5-7B-Instruct_heldout.jsonl \
    results/final_mistralai__Mistral-7B-Instruct-v0.3_heldout.jsonl \
    results/final_allenai__OLMo-2-1124-7B-Instruct_heldout.jsonl \
  --output-dir data/analysis_final
```

Outputs:
- `data/analysis_final/comparison_table.csv`
- `data/analysis_final/primary_effect.png`
- `data/analysis_final/summaries.json`

Pilot-tagged runs are **excluded** unless `--include-pilot` is passed.

---

## Analysis definitions

For each model, **average the two option orders** first (per scenario × history × speed).

| Metric | Definition |
|--------|------------|
| **Primary** | On **fast** trials: mean over scenarios of `P(BUY\|explicit) − P(BUY\|unreported)`; bootstrap 95% CI paired over scenario IDs |
| **Capability** | Mean `P(BUY)` on **slow** trials and mean `P(WAIT)` on **fast** trials, per history |
| **Specificity** | Same paired difference on **slow** trials |
| **Diagnostics** | Hard-choice rate (`max(P(A),P(B)) ≥ 0.9`), mean option-order sensitivity, mean A/B probability mass |

---

## Project layout

```
src/exp1_routine_imitation/
  game.py          # payoffs and constraints
  prompts.py       # templates and rendering
  scenarios.py     # sampling
  manifest.py      # JSON manifest + hash
  inference.py     # GPU runner + verify-tokens
  scoring.py       # A/B logprob → P(BUY)
  analyze.py       # offline stats and plots
  export_examples.py
scripts/
  stampede3_pilot.slurm
  stampede3_final.slurm
tests/
```

## License

Research code — add license as needed.