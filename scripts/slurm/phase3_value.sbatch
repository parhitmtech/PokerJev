#!/bin/bash
# The value-objective experiment on one A100: train the opponent model to maximize its exact expected value
# (instead of imitating each opponent's best response), then score it on the same histories as
# results/phase3/comparison.json.
#
#     cd ~/PokerJev && git fetch && git checkout phase3b/value-objective && git pull
#     sbatch scripts/slurm/phase3_value.sbatch
# Log: phase3-value-<job id>.out. Send over the compact lines at its end:
#     sed -n '/=== compact/,$p' phase3-value-*.out
#SBATCH --job-name=pokerjev-phase3-value
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --output=phase3-value-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
PY="$VENV/bin/python"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" scripts/train_opponent_model.py --device cuda --steps "${STEPS:-20000}" --objective value --queries 64 \
    --out runs/phase3/value_safety_0.0
mkdir -p results/phase3
"$PY" scripts/compare_opponent_models.py --runs runs/phase3/value_safety_0.0 --no-baselines --device cuda \
    --out results/phase3/comparison_value.json
