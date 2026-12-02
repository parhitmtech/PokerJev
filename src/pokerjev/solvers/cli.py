"""``pokerjev-solve``: solve Kuhn or Leduc with CFR+ (or vanilla CFR) and save the convergence and strategy.

    pokerjev-solve leduc --iterations 2000 --out results/phase2/leduc_cfr+.json
    pokerjev-solve leduc --vanilla --iterations 2000 --out results/phase2/leduc_cfr.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pokerjev.solvers.cfr import CFRPlus, strategy_table
from pokerjev.solvers.limit_games import GAMES


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pokerjev-solve", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("game", choices=sorted(GAMES))
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=0, help="measure exploitability this often (default: 20 points)")
    ap.add_argument("--vanilla", action="store_true", help="vanilla CFR instead of CFR+")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    game = GAMES[args.game]()
    solver = CFRPlus(game, plus=not args.vanilla)
    every = args.log_every or max(1, args.iterations // 20)
    start = time.perf_counter()
    log = solver.solve(args.iterations, log_every=every)
    seconds = time.perf_counter() - start
    for i, e, v in zip(log.iterations, log.exploitability, log.game_value):
        print(f"iter {i:6d}  exploitability {e * 1000:10.4f} mchips/game  value(P0) {v:+.6f}")
    print(f"{seconds:.1f}s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "game": game.name,
            "algorithm": "cfr" if args.vanilla else "cfr+",
            "iterations": args.iterations,
            "seconds": seconds,
            "convergence": {"iterations": log.iterations, "exploitability": log.exploitability, "value_p0": log.game_value},
            "average_strategy": strategy_table(game, solver.average()),
        }
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
