#!/bin/bash
# Phase 4c on one A100: the river decision model's latency, throughput and memory, and the solver on the same budget.
#   0: bfloat16 (as published, then with the adapter merged)   1: 4-bit NF4 base model   2: CFR+ cut off after k iterations
# Task 1 needs bitsandbytes:  .venv-sol/bin/pip install bitsandbytes   (on a login node)
# Logs: phase4c-<job id>_<task>.out; results in results/phase4/bench_*.json. Send over:  cat results/phase4/bench_*.json
#SBATCH --job-name=pokerjev-phase4c
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-01:30:00
#SBATCH --array=0-2
#SBATCH --output=phase4c-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODE=(gpu gpu4bit solver)
mode="${MODE[${SLURM_ARRAY_TASK_ID:-0}]}"
"$VENV/bin/python" scripts/bench_decide.py --mode "$mode" --spots runs/phase4/river_spots \
    --adapter runs/phase4/river_norm_ent0.3/adapter --out "results/phase4/bench_$mode.json"
