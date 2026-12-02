#!/bin/bash
# The safety frontier, scored exactly on the Phase 3 histories, after scripts/slurm/phase3_value_kl.sbatch:
# * the value objective trained with a KL penalty toward the equilibrium (runs/phase3/value_kl_*);
# * the value-trained, imitation-trained (λ = 0) and Bayes strategies with the equilibrium mixed in afterwards at
#   0.25 / 0.5 / 0.75. For imitation that is the optimum of training with safety weight λ, so its mixed rows should
#   land near the trained λ runs: a check.
# Needs runs/phase3/value_safety_0.0 and runs/phase3/safety_0.0 from the earlier jobs.
#
# Log: phase3-safety-compare-<job id>.out. Send over the held-out block:
#     sed -n '/=== held-out/,/=== compact/p' phase3-safety-compare-*.out
#SBATCH --job-name=pokerjev-phase3-safety-compare
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --output=phase3-safety-compare-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
mkdir -p runs/phase3
"$VENV/bin/python" scripts/compare_opponent_models.py \
    --runs "runs/phase3/value_kl_*" runs/phase3/value_safety_0.0 runs/phase3/safety_0.0 \
    --mix 0.25 0.5 0.75 --device cuda --out runs/phase3/comparison_value_safety.json
