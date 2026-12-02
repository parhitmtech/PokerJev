#!/bin/bash
# Phase 3 on A100s: train the in-context opponent model at four safety weights (an array job, one task each),
# with exact evaluation every 2,500 steps.
#
# On SOL:
#     cd ~/PokerJev && git fetch && git checkout phase3/opponent-modelling && git pull
#     sbatch scripts/slurm/phase3_train.sbatch
# Logs: phase3-<job id>_<task>.out. Results: runs/phase3/safety_<weight>/ (final_eval.json is what to send over).
#SBATCH --job-name=pokerjev-phase3
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --array=0-3
#SBATCH --output=phase3-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv-sol}"
if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
fi
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
PY="$VENV/bin/python"

SAFETY=(0.0 0.25 0.5 0.75)
S="${SAFETY[${SLURM_ARRAY_TASK_ID:-0}]}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "safety weight $S"
"$PY" scripts/train_opponent_model.py --device cuda --steps "${STEPS:-20000}" --safety "$S" --out "runs/phase3/safety_$S"
