#!/bin/bash
# Phase 4a, round 2: the same training as phase4_leduc.sbatch, with three ways to stop the early collapse seen in
# round 1 (every arm went near-deterministic; the exact and no-std arms within 50 steps). One A100 per task:
#   0: exact gradient, learning rate 1e-5 (10x lower): was it only the step size?
#   1: exact gradient + entropy bonus 0.01 chips per nat: does explicit pressure to explore fix it?
#   2: standard GRPO + KL to the base model 0.05: the textbook setup; does the anchor keep it learning?
# Setup as in phase4_leduc.sbatch (model in $HF_HOME, no `kernels` package).
#
#     cd ~/PokerJev && git pull && sbatch scripts/slurm/phase4_leduc_round2.sbatch
# Logs: phase4r2-<job id>_<task>.out. When done, send over:
#     grep -H "eval @" phase4r2-*.out
#     grep -H "'step': \(1\|50\|100\|200\|300\|400\|500\|600\)," phase4r2-*.out
#SBATCH --job-name=pokerjev-phase4r2
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --array=0-2
#SBATCH --output=phase4r2-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p runs/phase4

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) ARGS=(--estimator exact --lr 1e-5); NAME=exact_lr1e-5 ;;
    1) ARGS=(--estimator exact --entropy-bonus 0.01); NAME=exact_entropy0.01 ;;
    2) ARGS=(--estimator grpo --kl 0.05); NAME=grpo_kl0.05 ;;
esac
"$PY" scripts/train_llm_leduc.py --model Qwen/Qwen3-8B "${ARGS[@]}" --steps "${STEPS:-600}" \
    --eval-every 200 --out "runs/phase4/leduc_$NAME"
