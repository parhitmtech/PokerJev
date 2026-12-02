#!/bin/bash
# Phase 1 on one A100: the test suite (Triton kernels compiled for real, not interpreted), the exhaustive
# 133,784,560-hand check through eval7 (torch) and the Triton kernel, and the benchmarks.
#
# On SOL, from a clone of the repository:
#     git clone https://github.com/parhitmtech/PokerJev && cd PokerJev && git checkout phase1/gpu-engine
#     sbatch scripts/slurm/phase1_gpu.sbatch
# The log lands in phase1-<job id>.out; results in results/phase1/*.json (commit them, or send them over).
#SBATCH --job-name=pokerjev-phase1
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-00:45:00
#SBATCH --output=phase1-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# A Python 3.10+: PYTHON names one, or a module is tried (see `module avail python`).
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
PYTHON="${PYTHON:-python3}"
"$PYTHON" --version

# A virtual environment kept between runs; PyPI's torch wheels for Linux bundle CUDA and Triton.
VENV="${VENV:-.venv-sol}"
if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
fi
"$VENV/bin/pip" install -q -e ".[dev,gpu]"
PY="$VENV/bin/python"
export TRITON_DEFAULT_FP_FUSION=1  # the kernels are integer-only; this only silences a Triton 3.9 notice

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)"
mkdir -p results/phase1

echo "== tests (Triton kernels compiled on the GPU) =="
"$PY" -m pytest -q

echo "== every 7-card hand: eval7 (torch) and the Triton kernel =="
"$PY" scripts/bench/enumerate_7card.py --device cuda --backend torch --json results/phase1/enumerate_a100_torch.json
"$PY" scripts/bench/enumerate_7card.py --device cuda --backend triton --json results/phase1/enumerate_a100_triton.json

echo "== benchmarks =="
"$PY" scripts/bench/bench_phase1.py --device cuda --out results/phase1/bench_a100.json
