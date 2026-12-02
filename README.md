# PokerJev

Heads-up no-limit Texas hold'em as a testbed for decision-making under imperfect information: a game engine,
hand evaluators checked against a reference, learned and rule-based agents, and an evaluation arena that reports
win rates with confidence intervals.

The project started as the EEE 598 final project, which trained an actor-critic agent by self-play REINFORCE.
**Phase 0** (this release) turned it into a measurable codebase. It audited the original code, fixed the bugs that
made it play a different game from hold'em, and re-measured the trained agent against fixed opponents.
The headline result: the shipped network calls with every hand pre-flop, bets after the flop
regardless of its cards, and never folds, so it loses 973 ± 94 BB/100 to a simple equity bot.
[docs/PHASE0_REPORT.md](docs/PHASE0_REPORT.md) has the findings and numbers;
**Phase 1** made the game GPU-native: a Triton hand evaluator at 12.5 billion hands/s and a batched engine at
24.6 million complete hands/s on an A100, both checked for exact agreement with the reference implementations
([docs/PHASE1_REPORT.md](docs/PHASE1_REPORT.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); [docs/ROADMAP.md](docs/ROADMAP.md) has
what comes next: a batched GPU engine with a Triton hand evaluator, CFR+ ground truth, opponent modelling, and LLM
post-training.

## Install

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
pytest -q
```

## Evaluate agents

```bash
# One match: 2000 duplicate pairs = 4000 hands, split across CPU cores (the result does not depend on the count).
pokerjev-eval legacy-play equity-tag --pairs 2000

# Every named agent against every fixed baseline, saved as JSON.
pokerjev-eval --gauntlet legacy-play legacy-net --pairs 2000 --out results/my_run.json
```

Registered agents:

| Name | What it is |
|---|---|
| `random` | Uniform over legal actions. |
| `calling-station` | Always checks or calls. |
| `maniac` | Raises the pot whenever it can. |
| `tier-heuristic` | The original project's hand-tier prior, played on its own. |
| `equity-tag` | Raises above 68% equity, calls when equity beats pot odds, else folds. Equity is Monte Carlo against a random hand. |
| `legacy-play` | The shipped checkpoint as its play mode ran it: network blended with 20% tier prior, most likely action. |
| `legacy-net` | The shipped network alone, most likely action. |
| `legacy-sampled` | The training-time policy (sampled, with the prior), without exploration noise. |

**How a match is scored.** Every deal is played twice, with the seats swapped and the same cards: in the second
hand each agent holds exactly what its opponent held in the first. Card luck cancels within a pair. Results are
big blinds per 100 hands (BB/100) for the first agent, with a 95% confidence interval over pairs. Every deck and
agent seed derives from `(seed, pair index)`, so a run is reproducible exactly.

## The game

- Heads-up, blinds 5/10, 1000-chip stacks (100 big blinds) reset every hand.
- The dealer posts the small blind and acts first pre-flop; the big blind acts first on later streets.
- At most two raises per betting round; a raise adds any amount on top of the call (no minimum raise).
- All-in hands run the board out; pots are split by contribution, so unmatched chips are returned.

## Repository layout

```
src/pokerjev/
  engine/      the game rules: PokerGame (one hand, step() drives it) and BatchedHoldem (N hands as tensors)
  hands/       reference.py (the test oracle); eval7 (bitmask evaluator) and its Triton kernel; the legacy
               evaluators, equity and hand-tier heuristics
  models/      the 4096-wide networks of the distributed branch; legacy_v1.py, the architecture of the shipped checkpoints
  training/    the original REINFORCE trainers: single GPU with a worker pool, and 2-GPU DistributedDataParallel
  agents/      the Agent interface, fixed baselines, the legacy-network agent
  arena/       duplicate matches with confidence intervals; the pokerjev-eval command
scripts/       bench/ (benchmarks, all-hands check), slurm/ (SOL jobs), play_and_train.py, train_ddp.py
checkpoints/   legacy/: the original trained strategy and value networks
results/       raw JSON from every reported measurement
tests/         engine rules, evaluator agreement with the reference, equity, the arena, the legacy agent
docs/          roadmap and phase reports
```

## Testing

`pytest -q` runs the engine-rule tests, the agreement of every evaluator with the reference on thousands of random
showdowns, statistical checks against exact hand-category frequencies and known equities, and arena determinism.
Tests named `..._regression` failed on the original code. CI runs lint and the tests on Linux and Windows.

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
