#!/bin/bash
# Phase 4a on A100s: post-train Qwen3-8B with LoRA to play Leduc against unknown opponents, graded by the solver.
# Three tasks, one A100 each:
#   0: GRPO (8 answers sampled per decision)
#   1: the exact expected-value gradient (the same objective without sampling)
#   2: the Phase 3 methods (value-trained and imitation transformers, Bayes, MAP, equilibrium) on the same opponents
#      and histories as the language model's evaluation
# Each training task first evaluates the base model zero-shot (eval_0.json).
#
# Once, on a login node (the model is about 16 GB; it goes to scratch, not home):
#     cd ~/PokerJev && git fetch && git checkout phase4/llm-leduc && git pull
#     .venv-sol/bin/pip install -q -e ".[dev,gpu,llm]"
#     HF_HOME=/scratch/$USER/hf .venv-sol/bin/hf download Qwen/Qwen3-8B
# Then:
#     sbatch scripts/slurm/phase4_leduc.sbatch
# Logs: phase4-<job id>_<task>.out. Progress: tail -1 phase4-*_0.out. When done, send over:
#     grep -h 'eval @' phase4-*_0.out phase4-*_1.out
#     sed -n '/=== held-out/,/=== compact/p' phase4-*_2.out
#SBATCH --job-name=pokerjev-phase4
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-05:00:00
#SBATCH --array=0-2
#SBATCH --output=phase4-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1  # the model was downloaded on the login node
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p runs/phase4

TASK=${SLURM_ARRAY_TASK_ID:-0}
if [ "$TASK" = 2 ]; then
    "$PY" scripts/compare_opponent_models.py --runs runs/phase3/value_safety_0.0 runs/phase3/safety_0.0 \
        --max-hands 20 --repeats 1 --sampled 32 --device cuda --out runs/phase4/comparison_phase3_methods.json
    exit 0
fi
ESTIMATORS=(grpo exact)
EST=${ESTIMATORS[$TASK]}
"$PY" scripts/train_llm_leduc.py --model Qwen/Qwen3-8B --estimator "$EST" --steps "${STEPS:-600}" \
    --eval-every 100 --out "runs/phase4/leduc_$EST"
