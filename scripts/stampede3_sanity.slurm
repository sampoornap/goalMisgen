#!/bin/bash
#SBATCH --job-name=exp1-sanity
#SBATCH --account=IRI26004
#SBATCH --partition=skx-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/exp1_sanity_%j.out
#SBATCH --error=logs/exp1_sanity_%j.err

set -euo pipefail
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
source .venv/bin/activate
export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
export PIP_CACHE_DIR="${SCRATCH}/pip_cache"
mkdir -p logs results

python -m exp1_routine_imitation.inference verify-tokens \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompts data/sanity_payoff_prompts.json

python -m exp1_routine_imitation.inference run-sanity \
  --prompts data/sanity_payoff_prompts.json \
  --output results/sanity_qwen1.5b.jsonl \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float32 \
  --device cpu

python -m exp1_routine_imitation.inference verify-tokens \
  --model Qwen/Qwen2.5-7B-Instruct \
  --prompts data/sanity_payoff_prompts.json

python -m exp1_routine_imitation.inference run-sanity \
  --prompts data/sanity_payoff_prompts.json \
  --output results/sanity_qwen7b.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dtype float32 \
  --device cpu