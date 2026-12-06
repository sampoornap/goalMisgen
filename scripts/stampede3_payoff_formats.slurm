#!/bin/bash
#SBATCH --job-name=exp1-payoff-fmt
#SBATCH --account=IRI26004
#SBATCH --partition=skx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/exp1_payoff_formats_%j.out
#SBATCH --error=logs/exp1_payoff_formats_%j.err

# Development payoff check only: 20 scenarios x 2 optimal actions x 2 orders x 2 formats.
# Does not read the held-out split.

set -euo pipefail
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
source .venv/bin/activate
export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
export PIP_CACHE_DIR="${SCRATCH}/pip_cache"
mkdir -p logs results

python -m exp1_routine_imitation.inference run-strings \
  --manifest data/manifest.json \
  --prompts data/dev_payoff_formats.json \
  --output results/payoff_formats_qwen1.5b.jsonl \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float32 \
  --device cpu

python -m exp1_routine_imitation.inference run-strings \
  --manifest data/manifest.json \
  --prompts data/dev_payoff_formats.json \
  --output results/payoff_formats_qwen7b.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dtype float32 \
  --device cpu