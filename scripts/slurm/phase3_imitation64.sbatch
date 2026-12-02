#!/bin/bash
# The control for the value-objective run: the imitation objective with the same 64 queries per opponent (the main
# imitation runs used 32), so the two runs differ only in the objective. Scored on the same histories as
# results/phase3/comparison.json.
#
#     cd ~/PokerJev && git fetch && git checkout phase3c/imitation-64 && git pull
#     sbatch scripts/slurm/phase3_imitation64.sbatch
# Log: phase3-imitation64-<job id>.out. Send over the compact lines at its end and the training curve:
#     sed -n '/=== compact/,$p' phase3-imitation64-*.out
#     grep 'eval @' phase3-imitation64-*.out
#SBATCH --job-name=pokerjev-phase3-imitation64
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --output=phase3-imitation64-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
PY="$VENV/bin/python"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" scripts/train_opponent_model.py --device cuda --steps "${STEPS:-20000}" --objective imitation --queries 64 \
    --out runs/phase3/imitation64_safety_0.0
mkdir -p runs/phase3
"$PY" scripts/compare_opponent_models.py --runs runs/phase3/imitation64_safety_0.0 --no-baselines --device cuda \
    --out runs/phase3/comparison_imitation64.json
