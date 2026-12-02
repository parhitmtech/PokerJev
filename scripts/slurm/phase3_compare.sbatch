#!/bin/bash
# Phase 3 comparison on one A100, after scripts/slurm/phase3_train.sbatch has finished: every trained transformer,
# the Bayesian baseline, its MAP variant and the equilibrium, scored exactly on identical histories.
#
#     cd ~/PokerJev && git pull && sbatch scripts/slurm/phase3_compare.sbatch
# Log: phase3-compare-<job id>.out. Result: runs/phase3/comparison.json (send it over; runs/ is not tracked).
#SBATCH --job-name=pokerjev-phase3-compare
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00
#SBATCH --output=phase3-compare-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
mkdir -p runs/phase3
"$VENV/bin/python" scripts/compare_opponent_models.py --runs "runs/phase3/safety_*" --device cuda \
    --out runs/phase3/comparison.json
