# Roadmap

The project grows in phases. Each phase ends with tests, measured results, and a written report, and the next
phase starts only after that.

| Phase | Goal | Deliverable | Status |
|---|---|---|---|
| 0 | **Foundation.** Make the existing project measurable. | Package layout, engine tests, fixed baseline opponents, a duplicate-match arena, an audit of the original code, and an honest re-measurement of the trained agent. | Done: [PHASE0_REPORT.md](PHASE0_REPORT.md) |
| 1 | **GPU-native engine.** | The heads-up engine as batched tensor operations (millions of hands per second); a Triton 7-card hand evaluator, benchmarked against the batched-torch and CPU evaluators. | Done: [PHASE1_REPORT.md](PHASE1_REPORT.md) |
| 2 | **Ground truth.** | CFR+ on Kuhn and Leduc hold'em and on river subgames of this game; exact exploitability (mbb/hand) for any policy on those games. | Done: [PHASE2_REPORT.md](PHASE2_REPORT.md) |
| 3 | **Opponent modelling.** | A population of agents with distinct styles (equilibrium, loose-passive, maniac, nit, over-bluffer); a transformer pre-trained on their play that infers the opponent in context and best-responds. Measured: exploitation gained after N hands vs. exploitability added. | Done: [PHASE3_REPORT.md](PHASE3_REPORT.md) |
| 4 | **LLM post-training and release.** | GRPO fine-tuning of an open LLM (Qwen3-8B, LoRA) with solver-graded rewards: 4a on Leduc against unknown opponents, scored exactly against the Phase 3 methods; 4b on hold'em river spots graded by the Phase 2 solver; then a `decide(state, history)` API, models and datasets on the Hugging Face Hub, and a playable Space. | Done: 4a, 4b, the `decide` API and the Hub release ([model](https://huggingface.co/parhitm/pokerjev-qwen3-8b-river), [dataset](https://huggingface.co/datasets/parhitm/pokerjev-river-spots)); [PHASE4_REPORT.md](PHASE4_REPORT.md). A Space is deferred |

## Before claiming novelty

Check prior work before stating that anything is new: DeepStack, Libratus, Pluribus, ReBeL and Student of Games
(poker solving and search); SPIRAL (self-play on games for LLM reasoning); PokerBench (LLMs evaluated on poker).
