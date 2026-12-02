#!/bin/bash
# The safety trade-off for the value objective: train it with a KL penalty toward the (smoothed) equilibrium at four
# weights, one A100 per task. Submit together with the comparison, which waits for all four:
#
#     cd ~/PokerJev && git fetch && git checkout phase3d/value-safety && git pull
#     JOB=$(sbatch --parsable scripts/slurm/phase3_value_kl.sbatch)
#     sbatch --dependency=afterok:$JOB scripts/slurm/phase3_value_safety_compare.sbatch
# Logs: phase3-kl-<job id>_<task>.out. Models: runs/phase3/value_kl_<weight>/.
#SBATCH --job-name=pokerjev-phase3-kl
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --array=0-3
#SBATCH --output=phase3-kl-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
# Every task installs into the same venv; stagger them so the installs do not overlap.
sleep $(( ${SLURM_ARRAY_TASK_ID:-0} * 45 ))
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
PY="$VENV/bin/python"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Chips per nat. An oracle check (the opponent known) put these across the whole frontier: 0.01 keeps 95% of the
# best response's value, 0.3 keeps 24%.
WEIGHTS=(0.01 0.03 0.1 0.3)
KL=${WEIGHTS[${SLURM_ARRAY_TASK_ID:-0}]}
"$PY" scripts/train_opponent_model.py --device cuda --steps "${STEPS:-20000}" --objective value --queries 64 \
    --kl "$KL" --out "runs/phase3/value_kl_$KL"
