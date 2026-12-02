"""Solve Leduc hold'em with CFR+ and save the average strategy as the reference equilibrium for Phase 3.

    python scripts/make_leduc_equilibrium.py      # writes src/pokerjev/opponents/data/leduc_equilibrium.npz

The file holds one ``[6 cards, actions]`` table per decision node, in ``leduc().decision_nodes`` order, plus the
iteration count and the strategy's exploitability.
"""

from pathlib import Path

import numpy as np

from pokerjev.solvers.cfr import CFRPlus, exploitability
from pokerjev.solvers.limit_games import leduc

OUT = Path(__file__).resolve().parents[1] / "src" / "pokerjev" / "opponents" / "data" / "leduc_equilibrium.npz"
ITERATIONS = 4000


def main():
    game = leduc()
    solver = CFRPlus(game)
    solver.iterate(ITERATIONS)
    avg = solver.average()
    e = exploitability(game, avg)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, iterations=ITERATIONS, exploitability=e, **{f"node{i}": s for i, s in enumerate(avg)})
    print(f"{ITERATIONS} iterations, exploitability {e * 1000:.4f} milli-chips per game -> {OUT}")


if __name__ == "__main__":
    main()
