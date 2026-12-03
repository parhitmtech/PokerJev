---
license: apache-2.0
pretty_name: PokerJev river spots
tags:
  - poker
  - texas-holdem
  - game-theory
  - reinforcement-learning
size_categories:
  - 100K<n<1M
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: test
        path: data/test.jsonl
---

# PokerJev river spots

Heads-up no-limit hold'em river decisions, each graded exactly by a solver: for every legal action, its expected value
when both players play the equilibrium afterwards. Use it to train a model to make poker decisions, or to measure one
without running a solver.

{train_spots:,} training decisions from {train_boards:,} boards and {test_spots:,} test decisions from {test_boards:,} other boards.
No board appears in both splits. Made for [PokerJev](https://github.com/parhitmtech/PokerJev)'s Phase 4b, which trained
[{namespace}/{model_repo}](https://huggingface.co/{namespace}/{model_repo}) on it.

## The game

The river only: five board cards out, a pot both players put in equally, the stacks behind. The big blind acts first.
Bets and raises come from a menu (half the pot after calling, the pot, all-in), with at most two bets or raises. There
are three pot and stack sizes, a third of the boards each: pot 100 with 400 behind, 200 with 300, and 60 with 470 chips.

## How it was made

Each board was solved with CFR+ (1,000 iterations) with both players holding every one of the 1,081 possible hands.
The mean exploitability per size is in `summary.json`. From each board 32 decisions were drawn:

- three quarters where equilibrium play goes, in proportion to how often it goes there (`on_path: true`);
- a quarter uniformly over hands at every decision the opponent can reach (`on_path: false`), so that decisions
  equilibrium play avoids are covered too.

Decisions where every action is worth the same were skipped.

## Fields

| Field | Meaning |
|---|---|
| `board` | The five board cards, like `["Ks", "9d", "5h", "2c", "2s"]` |
| `pot`, `stack` | Chips in the pot at the start of the river (half from each player) and behind each player |
| `hand_text` | The acting player's two cards, like `"Ac Kd"` |
| `player` | `"big blind"` (first to act) or `"dealer"` |
| `river_actions` | The river betting before this decision, in order, both players |
| `options` | The legal actions, as the prompt lists them (`"fold"`, `"call 50"`, `"raise to 150"`, ...) |
| `values` | Per option: its expected value given the hand, in pots, with equilibrium play afterwards |
| `equilibrium` | Per option: the solver's probability of playing it |
| `on_path` | Whether the decision was drawn from equilibrium play |
| `prompt` | The full user message the model was trained on (rules, board, pot, hand, betting, lettered options) |
| `node`, `hand` | PokerJev's decision-node index and card ids (`pokerjev.solvers.river`) |

**A policy's EV loss** at a decision is `max(values) − Σ π(option) · values[option]`: what it gives up there against
an equilibrium opponent. Averaged over the test split:

| Policy | EV loss (pots) | On path |
|---|---:|---:|
| Equilibrium | 0.019 | 0.0002 |
| Always check or call | 0.257 | 0.061 |
| Uniform over the options | 0.220 | 0.115 |

Off path, the equilibrium is not a best response (it never expects to be there), which is why it gives up 0.019
overall.

## License

Apache-2.0.
