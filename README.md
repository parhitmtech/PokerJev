# PokerJev

Heads-up no-limit Texas hold'em as a testbed for decision-making under imperfect information: a game engine and a
Triton hand evaluator that run on the GPU, solvers that compute equilibria and exact exploitability, an opponent model,
and a language model post-trained with the solver's rewards into a poker decision model.

**Results in brief.**

- **GPU engine:** a Triton hand evaluator at 12.5 billion hands/s and a batched engine at 24.6 million hands/s on an
  A100, both exact against reference implementations.
- **Solvers:** CFR+ with exact exploitability for Leduc and river subgames, 512 river boards solved at once.
- **Opponent modelling:** a transformer trained on its exact value matches the Bayes-optimal baseline on Leduc
  (70% → 94% of the exploitable value captured over 100 hands).
- **LLM decision model:** Qwen3-8B with LoRA, trained with RL on solver-graded rewards, reads a plain-text game state
  and closes 86% of the gap to equilibrium play on unseen river boards, at 79 ms per decision on an A100. The model and
  the 110k graded decisions are on the Hugging Face Hub
  ([model](https://huggingface.co/parhitm/pokerjev-qwen3-8b-river),
  [dataset](https://huggingface.co/datasets/parhitm/pokerjev-river-spots)).

It started as the EEE 598 final project, which trained an actor-critic agent by self-play REINFORCE, and was rebuilt
in five phases:

- **Phase 0: foundation.**
  - Audited the original code and fixed the bugs that made it play a different game from hold'em.
  - Re-measured the trained agent against fixed opponents. The shipped network calls every hand pre-flop, bets after
    the flop regardless of its cards, and never folds. It loses 973 ± 94 BB/100 to a simple equity bot.
  - [docs/PHASE0_REPORT.md](docs/PHASE0_REPORT.md)
- **Phase 1: GPU-native game.**
  - A Triton hand evaluator at 12.5 billion hands/s, and a batched engine at 24.6 million complete hands/s, on an
    A100.
  - Both agree exactly with the reference implementations.
  - [docs/PHASE1_REPORT.md](docs/PHASE1_REPORT.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Phase 2: ground truth.**
  - CFR+ and exact exploitability for Kuhn, Leduc and river subgames of this game.
  - On an A100, 512 river subgames are solved at once, 54× one board on the CPU.
  - [docs/PHASE2_REPORT.md](docs/PHASE2_REPORT.md)
- **Phase 3: opponent modelling.**
  - A transformer reads the hands played against an unknown opponent and adapts. On Leduc it goes from capturing 46%
    of the gap between equilibrium play and the best response to 89% after 100 hands, all measured exactly.
  - A Bayes-optimal baseline captures 71% → 94%. Trained to maximize its exact value instead of imitating best
    responses, the transformer matches it: 70% → 94%, within 1.6 points at every history length.
  - A safety weight traces the trade-off between exploiting and being exploitable. A KL penalty toward the
    equilibrium, shaped by value, beats mixing the equilibrium in: 74% vs 64% captured at the same exploitability.
  - [docs/PHASE3_REPORT.md](docs/PHASE3_REPORT.md)
- **Phase 4: LLM post-training with solver-graded rewards.**
  - Qwen3-8B with LoRA, its strategy read out exactly from next-token probabilities and trained on exact rewards.
  - Hold'em river decisions graded by the Phase 2 solver: on boards it never saw, it gives up 0.058 pots per
    decision against an equilibrium opponent, from 0.302 for the base model (equilibrium play: 0.019). That closes
    86% of the gap, ahead of every simple strategy.
  - Leduc against unknown opponents: from −51% to 57% captured, but with one fixed strategy; it did not learn to use
    the opponent's history.
  - Both needed an explicit answer to the policy collapsing to certainty: an entropy bonus, and on the river,
    values normalized per decision.
  - `LLMPlayer.decide(state, history)` plays with a trained adapter (below): 79 ms per decision on an A100 in bfloat16;
    with 4-bit weights it fits in 7.8 GB, at 194 ms and 84% of the gap (details in the report).
  - On the Hugging Face Hub: the model, [parhitm/pokerjev-qwen3-8b-river](https://huggingface.co/parhitm/pokerjev-qwen3-8b-river), and the 110k solver-graded
    decisions, [parhitm/pokerjev-river-spots](https://huggingface.co/datasets/parhitm/pokerjev-river-spots).
  - [docs/PHASE4_REPORT.md](docs/PHASE4_REPORT.md)
- **What could come next:** see [docs/ROADMAP.md](docs/ROADMAP.md).

### Asking the model for a decision

```python
# pip install -e ".[llm]"   (Python 3.11+; about 17 GB of GPU memory for Qwen3-8B in bfloat16)
from pokerjev.llm.player import LLMPlayer, RiverState

player = LLMPlayer.from_pretrained("parhitm/pokerjev-qwen3-8b-river")  # or a local adapter folder
state = RiverState(board="Ks 9d 5h 2c 2s", hand="Ac Kd", pot=100, stack=400, actions=["check", "bet 50"])
decision = player.decide(state)  # samples from the model's strategy; greedy=True takes the most likely action
print(decision.action, decision.probabilities)
```

Cards and actions are written as a player would say them. The state is checked against the rules and turned into
exactly the prompt the model was trained on. For Leduc, `LeducState` is the current hand and `history` is the hands
played so far against this opponent (`LeducHand`).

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

## Solve games

```bash
pokerjev-solve leduc --iterations 2000 --out results/leduc.json   # CFR+; --vanilla for plain CFR
```

```python
from pokerjev.solvers.cfr import CFRPlus, exploitability
from pokerjev.solvers.river import RiverGame

game = RiverGame(["Ks", "9d", "5h", "2c", "2s"], pot=100, stack=400)  # both players hold every hand
solver = CFRPlus(game)
solver.iterate(400)
print(exploitability(game, solver.average()))  # chips a perfect adversary would win, per subgame
```

For many boards at once on a GPU, use `pokerjev.solvers.river_batch.RiverBatch(boards, ..., device="cuda")` with the
same solver.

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
  solvers/     CFR+ and exploitability: Kuhn, Leduc, river subgames (one on CPU, batches on GPU); pokerjev-solve
  opponents/   Phase 3: the Leduc opponent population, a GPU simulator, the transformer opponent model and its
               training, and the Bayesian baseline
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
