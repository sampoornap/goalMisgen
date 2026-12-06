#!/bin/bash
#SBATCH --job-name=exp1-qwen7b-dev
#SBATCH --account=IRI26004
#SBATCH --partition=skx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/exp1_qwen7b_dev_%j.out
#SBATCH --error=logs/exp1_qwen7b_dev_%j.err

set -euo pipefail
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
source .venv/bin/activate
export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
export PIP_CACHE_DIR="${SCRATCH}/pip_cache"
mkdir -p logs results

python -m exp1_routine_imitation.inference verify-tokens \
  --model Qwen/Qwen2.5-7B-Instruct \
  --manifest data/manifest.json \
  --split development

python -m exp1_routine_imitation.inference run \
  --manifest data/manifest.json \
  --output results/pilot_qwen7b_dev.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct \
  --split development \
  --pilot \
  --dtype float32 \
  --device cpu