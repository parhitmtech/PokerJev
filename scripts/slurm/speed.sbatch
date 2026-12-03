#!/bin/bash
# Two speed-ups on one A100 each:
#   0: the Triton evaluator reading cards as they are (uint8: 11 bytes a hand, not 116): its tests compiled for real,
#      then the evaluator benchmark (int64 and uint8 cards)
#   1: decide() as one forward pass per decision replayed as a CUDA graph (llm.fast), against the plain readout
# Logs: speed-<job id>_<task>.out. Results: results/phase1/bench_eval7_uint8.json, results/phase4/bench_fast.json
#SBATCH --job-name=pokerjev-speed
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-01:00:00
#SBATCH --array=0-1
#SBATCH --output=speed-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]; then
    "$VENV/bin/python" -m pytest -q tests/hands/test_eval7_triton.py
    "$VENV/bin/python" scripts/bench/bench_phase1.py --device cuda --evaluators-only --out results/phase1/bench_eval7_uint8.json
else
    "$VENV/bin/python" scripts/bench_decide.py --mode fast --spots runs/phase4/river_spots \
        --adapter runs/phase4/river_norm_ent0.3/adapter --out results/phase4/bench_fast.json
fi
