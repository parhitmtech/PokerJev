#!/bin/bash
# Phase 4c with no GPU: the river decision model in bfloat16 on CPU cores only (decide() latency on 20 decisions,
# throughput and EV loss on 2 boards, peak RAM). Log: phase4c-cpu-<job id>.out; results in results/phase4/bench_cpu.json
#SBATCH --job-name=pokerjev-phase4c-cpu
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-02:00:00
#SBATCH --output=phase4c-cpu-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO
lscpu | grep -E "Model name|^CPU\(s\)" || true
"$VENV/bin/python" scripts/bench_decide.py --mode cpu --threads "${SLURM_CPUS_PER_TASK:-16}" \
    --spots runs/phase4/river_spots --adapter runs/phase4/river_norm_ent0.3/adapter --out results/phase4/bench_cpu.json
