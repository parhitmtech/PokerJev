#!/bin/bash
# Phase 4b on one A100: post-train Qwen3-8B with LoRA on solver-graded river spots (after phase4b_spots.sbatch).
# The training settings come from the Phase 4a round that avoided collapse; pass them in ARGS, e.g.
#     ARGS="--estimator exact --entropy-bonus 0.01" NAME=exact_entropy sbatch scripts/slurm/phase4b_train.sbatch
# Log: phase4b-<job id>.out. Send over:  grep -E "reference|eval @" phase4b-*.out
#SBATCH --job-name=pokerjev-phase4b
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=phase4b-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
"$VENV/bin/python" scripts/train_llm_river.py --spots runs/phase4/river_spots --model Qwen/Qwen3-8B \
    ${ARGS:---estimator grpo} --steps "${STEPS:-600}" --eval-every 200 --out "runs/phase4/river_${NAME:-run}"
