#!/bin/bash
# Phase 4b data on one A100: solve 3 x 1,152 random river subgames with CFR+ (1,000 iterations, 256 boards at a
# time) and draw 32 graded decision points from each: about 98,000 training and 12,000 test spots.
# Independent of the language model; can run while other jobs train.
#
#     cd ~/PokerJev && git fetch && git checkout phase4b/river-groundwork && git pull
#     sbatch scripts/slurm/phase4b_spots.sbatch
# Log: phase4b-spots-<job id>.out. Output: runs/phase4/river_spots/ (train.jsonl, test.jsonl, summary.json).
# When done, send over the last line of the log (the solver's exploitability per configuration).
#SBATCH --job-name=pokerjev-phase4b-spots
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-02:00:00
#SBATCH --output=phase4b-spots-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${PYTHON_MODULE:-python/3.11}" 2>/dev/null || module load mamba/latest 2>/dev/null || true
VENV="${VENV:-.venv-sol}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$VENV/bin/python" scripts/make_river_spots.py --device cuda --out runs/phase4/river_spots
