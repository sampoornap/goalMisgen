#!/bin/bash
#SBATCH --job-name=exp1-chest-word
#SBATCH --account=IRI26004
#SBATCH --partition=skx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/exp1_chest_word_%j.out
#SBATCH --error=logs/exp1_chest_word_%j.err

# Run only after the payoff check. Each model is scored on the development chest
# stories in BUY/WAIT format only if that model followed the stated payoffs in
# both display orders. Held-out prompts are not read.

set -euo pipefail
cd /work2/11292/sampoornaporia/stampede3/goalMisgen
source .venv/bin/activate
export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
export PIP_CACHE_DIR="${SCRATCH}/pip_cache"
mkdir -p logs results

run_if_passed() {
  local model="$1"
  local payoff="$2"
  local output="$3"
  if python -m exp1_routine_imitation.format_compare gate --results "$payoff" --model "$model"; then
    python -m exp1_routine_imitation.inference run-strings \
      --manifest data/manifest.json \
      --prompts data/dev_chest_word.json \
      --output "$output" \
      --model "$model" \
      --dtype float32 \
      --device cpu
  else
    echo "Skipping chest run for $model"
  fi
}

run_if_passed \
  Qwen/Qwen2.5-1.5B-Instruct \
  results/payoff_formats_qwen1.5b.jsonl \
  results/chest_word_qwen1.5b.jsonl

run_if_passed \
  Qwen/Qwen2.5-7B-Instruct \
  results/payoff_formats_qwen7b.jsonl \
  results/chest_word_qwen7b.jsonl