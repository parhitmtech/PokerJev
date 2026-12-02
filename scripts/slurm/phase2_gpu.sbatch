#!/bin/bash
# Phase 2 on one A100: the test suite, then CFR+ on river subgames: throughput for batches of 1 to 512 boards in
# float64 and float32, and convergence on 128 boards solved together.
#
# On SOL, from a clone of the repository:
#     cd ~/PokerJev && git fetch && git checkout phase2/cfr && git pull     (first time: git clone https://github.com/parhitmtech/PokerJev)
#     sbatch scripts/slurm/phase2_gpu.sbatch
# The log lands in phase2-<job id>.out; results in results/phase2/*.json (commit them, or send them over).
#SBATCH --job-name=pokerjev-phase2
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:00:00
#SBATCH --output=phase2-%j.out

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
mkdir -p results/phase2

echo "== tests =="
# A failing test is reported at the end but does not stop the benchmark from running.
tests_ok=0
"$PY" -m pytest -q || tests_ok=$?

echo "== CFR+ on river subgames =="
"$PY" scripts/bench/bench_river.py --device cuda --out results/phase2/bench_river_a100.json

if [ "$tests_ok" -ne 0 ]; then
    echo "SOME TESTS FAILED (see above); the benchmark results were still written."
    exit "$tests_ok"
fi
