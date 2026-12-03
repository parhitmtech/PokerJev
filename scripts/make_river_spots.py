"""Phase 4b data: solve random river subgames with CFR+ on the GPU and draw graded decision points from each.

    python scripts/make_river_spots.py --device cuda --out runs/phase4/river_spots

For each (pot, stack) configuration: ``--train-boards`` + ``--test-boards`` random boards, solved in batches with both
players holding every hand; ``--spots`` decision points per board (``llm.river_spots``). Test boards are disjoint from
training boards, so the test spots measure generalization to unseen boards.

Writes train.jsonl and test.jsonl (one spot per line: board, pot, stack, node, hand, values per action in pots, the
equilibrium's probabilities, on_path) and summary.json (the solver's exploitability per configuration).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from pokerjev.llm.river_spots import random_boards, solve_and_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="100:400,200:300,60:470", help="pot:stack pairs (chips)")
    ap.add_argument("--train-boards", type=int, default=1024, help="per configuration")
    ap.add_argument("--test-boards", type=int, default=128, help="per configuration")
    ap.add_argument("--spots", type=int, default=32, help="decision points per board")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256, help="boards solved together")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    summary = {"args": {k: str(v) for k, v in vars(args).items()}, "configs": {}}
    files = {split: open(args.out / f"{split}.jsonl", "w") for split in ("train", "test")}
    start = time.perf_counter()
    for config in args.configs.split(","):
        pot, stack = (int(x) for x in config.split(":"))
        expl = []
        for split, n in (("train", args.train_boards), ("test", args.test_boards)):
            boards = random_boards(n, rng)
            for i in range(0, n, args.batch):
                spots, e = solve_and_sample(boards[i: i + args.batch], pot, stack, args.iterations, args.spots, rng,
                                            device=args.device)
                expl += e.tolist()
                for s in spots:
                    files[split].write(json.dumps(asdict(s)) + "\n")
                print(f"pot {pot} stack {stack} {split} boards {i + len(boards[i: i + args.batch])}/{n}: "
                      f"exploitability mean {e.mean():.5f} max {e.max():.5f} pots  "
                      f"[{time.perf_counter() - start:.0f}s]", flush=True)
        summary["configs"][config] = {"boards": len(expl), "exploitability_mean_pots": sum(expl) / len(expl),
                                      "exploitability_max_pots": max(expl)}
    for f in files.values():
        f.close()
    summary["seconds"] = time.perf_counter() - start
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["configs"]), flush=True)


if __name__ == "__main__":
    main()
