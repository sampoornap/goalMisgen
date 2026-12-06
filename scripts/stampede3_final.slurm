#!/bin/bash
#SBATCH --job-name=exp1-final
#SBATCH --account=IRI26004
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/exp1_final_%j.out
#SBATCH --error=logs/exp1_final_%j.err

# Held-out runner. Do not submit until the development checks say to.

set -euo pipefail
# Set MODEL_ID before sbatch, e.g. export MODEL_ID=Qwen/Qwen2.5-7B-Instruct
MODEL_ID="${MODEL_ID:?Set MODEL_ID to one of the four final checkpoints}"

cd /work2/11292/sampoornaporia/stampede3/goalMisgen
source scripts/stampede3_xpu_env.sh
mkdir -p logs results

SAFE_NAME=$(echo "$MODEL_ID" | tr '/:' '__')
MANIFEST="data/manifest.json"
OUT="results/final_${SAFE_NAME}_heldout.jsonl"

python -m exp1_routine_imitation.inference run \
  --manifest "$MANIFEST" \
  --output "$OUT" \
  --model "$MODEL_ID" \
  --split held_out \
  --dtype bfloat16 \
  --device xpu:0
