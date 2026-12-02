"""Phase 2 benchmarks: CFR+ on river subgames, one board on the CPU vs batches of boards on a GPU.

    python scripts/bench/bench_river.py --device cpu  --out results/phase2/bench_river_cpu.json
    python scripts/bench/bench_river.py --device cuda --out results/phase2/bench_river_a100.json

Every subgame: pot 100, 400 behind, bets of half pot, pot and all-in, at most two bets and raises, both players
holding every hand. Throughput is subgame-iterations per second (one CFR+ iteration updates both players). The
convergence study solves a batch of random boards and reports exploitability as a percentage of the pot.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time

import torch

from pokerjev.solvers.cfr import CFRPlus, exploitability
from pokerjev.solvers.river import RANKS, SUITS, RiverGame
from pokerjev.solvers.river_batch import RiverBatch

POT, STACK = 100, 400


def random_boards(n, seed=0):
    rng = random.Random(seed)
    deck = [r + s for r in RANKS for s in SUITS]
    return [rng.sample(deck, 5) for _ in range(n)]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_iterations(solver, device, iters):
    solver.iterate(2)  # warm-up
    sync(device)
    t = time.perf_counter()
    solver.iterate(iters)
    sync(device)
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    args = ap.parse_args()
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    rows = []

    # One board on the CPU with NumPy: the reference point.
    game = RiverGame(random_boards(1)[0], pot=POT, stack=STACK)
    s = time_iterations(CFRPlus(game), torch.device("cpu"), 20)
    rows.append({"solver": "RiverGame (numpy, cpu)", "dtype": "float64", "batch": 1, "s_per_iter": s,
                 "subgame_iters_per_s": 1 / s})
    print(f"  {'RiverGame numpy cpu':28s} batch {1:>4}: {s * 1e3:9.2f} ms/iter  {1 / s:10.1f} subgame-iters/s", flush=True)

    batches = [1, 8, 32, 128, 256, 512] if gpu else [1, 8]
    for dtype in (torch.float64, torch.float32):
        for b in batches:
            if dtype == torch.float64 and b > 256:
                continue
            batch = RiverBatch(random_boards(b), pot=POT, stack=STACK, device=device, dtype=dtype, use_triton=gpu)
            s = time_iterations(CFRPlus(batch), device, 10 if gpu else 3)
            name = f"RiverBatch ({device.type})"
            dt = str(dtype).replace("torch.", "")
            rows.append({"solver": name, "dtype": dt, "batch": b, "s_per_iter": s, "subgame_iters_per_s": b / s})
            print(f"  {name + ' ' + dt:28s} batch {b:>4}: {s * 1e3:9.2f} ms/iter  {b / s:10.1f} subgame-iters/s", flush=True)
            del batch
            if gpu:
                torch.cuda.empty_cache()

    # Convergence on many boards at once.
    n_boards = 128 if gpu else 4
    checkpoints = [10, 50, 100, 250, 500, 1000] if gpu else [10, 50]
    batch = RiverBatch(random_boards(n_boards, seed=1), pot=POT, stack=STACK, device=device, dtype=torch.float32,
                       use_triton=gpu)
    solver = CFRPlus(batch)
    curve = []
    sync(device)
    start = time.perf_counter()
    for c in checkpoints:
        solver.iterate(c - solver.t)
        sync(device)
        elapsed = time.perf_counter() - start
        pct = 100 * exploitability(batch, solver.average()).double() / POT
        curve.append({"iterations": c, "seconds_solving": elapsed, "mean_pct_pot": float(pct.mean()),
                      "max_pct_pot": float(pct.max())})
        print(f"  {n_boards} boards, iteration {c:5d}: exploitability mean {float(pct.mean()):.4f}% "
              f"max {float(pct.max()):.4f}% of the pot  ({elapsed:.1f} s solving)", flush=True)
        start += time.perf_counter() - start - elapsed  # do not count the exploitability measurement

    env = {"device": torch.cuda.get_device_name(device) if gpu else platform.processor() or platform.machine(),
           "torch": torch.__version__, "python": platform.python_version()}
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"environment": env, "pot": POT, "stack": STACK, "throughput": rows,
                       "convergence": {"boards": n_boards, "dtype": "float32", "curve": curve}}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
