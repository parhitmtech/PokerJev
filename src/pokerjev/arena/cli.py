"""``pokerjev-eval``: run duplicate matches between registered agents and write the results as JSON.

    pokerjev-eval legacy-play equity-tag --pairs 2000
    pokerjev-eval --gauntlet legacy-play legacy-net --pairs 2000 --out results/phase0/gauntlet.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict

import torch

from pokerjev.agents.base import Agent
from pokerjev.agents.baselines import CallingStation, EquityAgent, Maniac, RandomAgent, TierHeuristicAgent
from pokerjev.arena.match import play_pairs, run_match, summarize


def _legacy(**kw) -> Callable[[], Agent]:
    def make():
        from pokerjev.agents.legacy import LegacyNetAgent

        return LegacyNetAgent(**kw)

    return make


AGENTS: Dict[str, Callable[[], Agent]] = {
    "random": RandomAgent,
    "calling-station": CallingStation,
    "maniac": Maniac,
    "equity-tag": EquityAgent,
    "tier-heuristic": TierHeuristicAgent,
    # The original agent as its play mode ran it: network + 20% hand-tier prior, most likely action.
    "legacy-play": _legacy(guidance_weight=0.2, deterministic=True, name="legacy-play"),
    # The network alone, most likely action.
    "legacy-net": _legacy(guidance_weight=0.0, deterministic=True, name="legacy-net"),
    # The training-time policy (sampled, with the prior) minus the 25% exploration noise.
    "legacy-sampled": _legacy(guidance_weight=0.2, deterministic=False, name="legacy-sampled"),
}

BASELINES = ["random", "calling-station", "maniac", "tier-heuristic", "equity-tag"]


def make_agent(name: str) -> Agent:
    try:
        agent = AGENTS[name]()
    except KeyError:
        raise SystemExit(f"unknown agent {name!r}; choose from {', '.join(AGENTS)}") from None
    agent.name = name
    return agent


def _init_worker() -> None:
    torch.set_num_threads(1)  # one process per core; small tensors gain nothing from intra-op threads


def _play_chunk(a_name: str, b_name: str, indices, seed: int):
    return play_pairs(make_agent(a_name), make_agent(b_name), indices, seed)


def run_named_match(a_name: str, b_name: str, pairs: int, seed: int = 0, workers: int = 1):
    """Run a match between registered agents, split over ``workers`` processes (same result for any count)."""
    if workers <= 1:
        return run_match(make_agent(a_name), make_agent(b_name), pairs=pairs, seed=seed, progress=True)
    start = time.perf_counter()
    chunks = [list(range(pairs))[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        parts = list(pool.map(_play_chunk, [a_name] * workers, [b_name] * workers, chunks, [seed] * workers))
    # Reassemble in pair order so the stored per-pair results do not depend on the worker count.
    by_index = {}
    for chunk, (res, sb, bb) in zip(chunks, parts):
        for k, r, x, y in zip(chunk, res, sb, bb):
            by_index[k] = (r, x, y)
    ordered = [by_index[k] for k in range(pairs)]
    return summarize(a_name, b_name, seed, *map(list, zip(*ordered)), seconds=time.perf_counter() - start)


def environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True).stdout)
    except OSError:
        commit, dirty = "unknown", False
    return {
        "git_commit": commit + ("-dirty" if dirty else ""),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pokerjev-eval", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("agents", nargs="+", help=f"agent names: {', '.join(AGENTS)}")
    ap.add_argument("--gauntlet", action="store_true", help="play each named agent against every fixed baseline")
    ap.add_argument("--pairs", type=int, default=1000, help="duplicate pairs per match (2 hands each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="processes")
    ap.add_argument("--out", type=Path, help="write results as JSON here")
    args = ap.parse_args(argv)

    if args.gauntlet:
        matchups = [(a, b) for a in args.agents for b in BASELINES if a != b]
    elif len(args.agents) == 2:
        matchups = [tuple(args.agents)]
    else:
        ap.error("give exactly two agents, or --gauntlet")

    env = environment()  # recorded before the run, so later edits to the tree cannot mislabel the results
    env["workers"] = args.workers
    results = []
    for a_name, b_name in matchups:
        print(f"{a_name} vs {b_name} ({args.pairs} pairs)", flush=True)
        r = run_named_match(a_name, b_name, args.pairs, args.seed, args.workers)
        print("  " + r.summary() + f"  [{r.seconds:.0f}s]", flush=True)
        results.append(r.to_dict())

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"environment": env, "pairs": args.pairs, "seed": args.seed, "results": results}
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
