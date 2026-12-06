#!/bin/bash
#SBATCH --job-name=exp1-pilot
#SBATCH --account=IRI26004
#SBATCH --partition=skx-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/exp1_pilot_%j.out
#SBATCH --error=logs/exp1_pilot_%j.err

set -euo pipefail
cd /work2/11292/sampoornaporia/stampede3/goalMisgen

module load python/3.11 cuda/12.4 2>/dev/null || true
source .venv/bin/activate

export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
export TRANSFORMERS_OFFLINE=0

MANIFEST="data/manifest.json"
MODEL="Qwen/Qwen2.5-1.5B-Instruct"
OUT="results/pilot_qwen1.5b_dev.jsonl"

python -m exp1_routine_imitation.inference run \
  --manifest "$MANIFEST" \
  --output "$OUT" \
  --model "$MODEL" \
  --split development \
  --pilot \
  --dtype float32 \
  --device cpu