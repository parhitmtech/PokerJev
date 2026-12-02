# Roadmap

The project grows in phases. Each phase ends with tests, measured results, and a written report, and the next
phase starts only after that.

| Phase | Goal | Deliverable | Status |
|---|---|---|---|
| 0 | **Foundation.** Make the existing project measurable. | Package layout, engine tests, fixed baseline opponents, a duplicate-match arena, an audit of the original code, and an honest re-measurement of the trained agent. | Done: [PHASE0_REPORT.md](PHASE0_REPORT.md) |
| 1 | **GPU-native engine.** | The heads-up engine as batched tensor operations (millions of hands per second); a Triton 7-card hand evaluator, benchmarked against the batched-torch and CPU evaluators. | In progress |
| 2 | **Ground truth.** | CFR+ on Kuhn and Leduc hold'em and on river subgames of this game; exact exploitability (mbb/hand) for any policy on those games. | Planned |
| 3 | **Opponent modelling.** | A population of agents with distinct styles (equilibrium, loose-passive, maniac, nit, over-bluffer); a transformer pre-trained on their play that infers the opponent in context and best-responds. Measured: exploitation gained after N hands vs. exploitability added. | Planned |
| 4 | **LLM post-training and release.** | GRPO fine-tuning of a small open LLM with solver-graded rewards (EV loss against equilibrium); a `decide(state, history)` API; models and datasets on the Hugging Face Hub; a playable Space. | Planned |

## Before claiming novelty

Check prior work before stating that anything is new: DeepStack, Libratus, Pluribus, ReBeL and Student of Games
(poker solving and search); SPIRAL (self-play on games for LLM reasoning); PokerBench (LLMs evaluated on poker).

## Phase 1: the first steps

1. Freeze the game definition in `engine/` as the spec: the batched engine must reproduce its outcomes hand for hand
   on the same decks. A differential test against `PokerGame` comes first.
2. A batched evaluator: evaluate seven cards directly from rank and suit bitmasks, with no loop over the 21
   five-card subsets. That loop is why `evaluator_torch` takes about 26 ms per call.
3. A Triton kernel for the same evaluator, checked against `hands/reference.py` on every 7-card hand class.
4. Benchmarks in `docs/BENCHMARKS.md`: hands per second for CPU reference, batched torch and Triton, on the SOL
   A100s.
