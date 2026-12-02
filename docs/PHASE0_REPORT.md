# Phase 0 report: re-measuring the original agent

**Question.** The original project reported a win rate rising from 3.53 to 13.14 BB/100. How strong is the
trained agent when measured against fixed opponents, on a correct engine, with confidence intervals?

**Answer.** The shipped network does not use its cards.

- **Pre-flop** it calls with probability 1.000 for every hand.
- **After the flop**, when first to act, it bets about 63% of the time regardless of hand strength (high card 0.62,
  full house 0.65). Played as an argmax policy, that means it always bets 40 chips.
- **It never folds.**

Against a simple equity-and-pot-odds bot it loses **973 ± 94 BB/100**. That is about twice what a calling station
loses (478 ± 41) and more than random play loses (458 ± 51). It beats random play only because any strategy that
never folds does.

Neither branch has code that computes BB/100, so the 13.14 figure cannot be reproduced from the repository. The
"Avg Reward P0 / P1" lines the trainers print come from self-play, where the original engine always gave player 0
the better position. Such a number measures the seat, not skill. That is the most likely source of the figure, but
it cannot be confirmed.

## How it was measured

**Duplicate matches.**

- Each deal is played twice with the seats swapped and the same deck order, so in the second hand each agent holds
  exactly the cards and position its opponent held in the first.
- Card luck cancels within a pair.
- Every result is 2,000 pairs, or 4,000 hands.

**Units.** Big blinds won per 100 hands by the row agent, with a 95% confidence interval (1.96 standard errors over
pairs).

**Reproducible by construction.** Every deck and every agent's random seed derives from `(seed, pair index)`, so
splitting a match across processes gives identical results. A test checks this.

**Opponents.** All fixed; none of them learns.

| Opponent | Strategy |
|---|---|
| `random` | Uniform over legal actions. |
| `calling-station` | Always checks or calls. |
| `maniac` | Raises the size of the pot whenever it can. |
| `tier-heuristic` | The original project's hand-tier prior, on its own (the 20% blended into the network's output). |
| `equity-tag` | Monte Carlo equity against a random hand (256 samples): raise above 68%, call when equity beats the pot odds by 3 points, otherwise check or fold. Deliberately simple: it ignores what the opponent's betting says about its hand. |

**The legacy agent, three ways.**

| Agent | How it plays |
|---|---|
| `legacy-play` | As the original play mode ran it: network plus 20% tier prior, most likely action. |
| `legacy-net` | The network alone, most likely action. |
| `legacy-sampled` | The training-time policy, sampled, with the prior and without the 25% exploration noise. |

All three feed the network its equity input computed exactly as in training. That computation had a bug (below),
and the network learned on it.

## Results

BB/100 for the row agent against the column opponent, ± 95% interval. An asterisk means not significantly different
from zero.

| Agent \ opponent | `random` | `calling-station` | `maniac` | `tier-heuristic` | `equity-tag` |
|---|---:|---:|---:|---:|---:|
| `legacy-play` | +473 ± 38 | +3 ± 33* | +5 ± 41* | +186 ± 26 | **−973 ± 94** |
| `legacy-net` | +472 ± 38 | +5 ± 34* | +5 ± 41* | +186 ± 26 | **−981 ± 95** |
| `legacy-sampled` | +297 ± 39 | −55 ± 35 | −261 ± 145 | +104 ± 26 | **−669 ± 75** |
| `equity-tag` | +476 ± 51 | +489 ± 41 | +1617 ± 116 | +170 ± 34 | — |
| `tier-heuristic` | −1 ± 22* | −136 ± 18 | −232 ± 89 | — | −179 ± 34 |
| `calling-station` | +365 ± 31 | — | −4 ± 29* | +120 ± 17 | −478 ± 41 |
| `maniac` | +1010 ± 98 | +4 ± 29* | — | +136 ± 86 | −1636 ± 115 |
| `random` | — | −347 ± 30 | −936 ± 100 | +0 ± 21* | −458 ± 51 |

How to read it:

- **The tier prior has no effect.** `legacy-play` and `legacy-net` agree within noise everywhere: 20% of a fixed
  prior never changes the network's argmax.
- **Against non-folding opponents it breaks even.** It scores zero against `calling-station` and `maniac`, which
  never fold either. With no folds every hand goes to showdown, and duplicate dealing makes showdowns a wash. Two
  never-folding baselines against each other score zero as well, a useful sanity check on the arena.
- **It is the worst never-folding strategy against `equity-tag`.** Against the one opponent that plays its cards, it
  loses more than `calling-station`, which also never folds. Betting every street with any hand builds bigger pots
  for `equity-tag` to win.
- **Position matters.** By seat, `legacy-play` loses 467 BB/100 as the small blind and 1,480 as the big blind. As
  big blind it bets first on every street after the flop, so it builds the pots it then loses.
- **The prior alone is no better than random.** `tier-heuristic` scores −1 ± 22 against `random`.

## What the network actually does

Measured on 300 pre-flop states and 400 post-flop states from random deals, with the network fed the features it
was trained on:

| | P(fold) | P(call) | P(raise) | Most likely action |
|---|---:|---:|---:|---|
| Pre-flop, every hand | 0.000 | 1.000 | 0.000 | call (every state) |
| After the flop, first to act | 0.000 | 0.37 | 0.63 | raise 40 chips (every state) |

On the flop, turn and river, P(raise) is 0.62 with high card, 0.63 with a pair, 0.66 with two pair and 0.65 with a
full house: flat across hand strength. In play, the deterministic agents checked or called 60–66% of the time, raised the rest, and never folded. The
sampled policy folds 8% of the time, and 64 of its 123 folds in that sample came when checking was free.

## The 13.14 BB/100 claim

1. **No code computes it.** Neither `main` nor `distributed_computing` has a win-rate or BB/100 calculation.
2. **The only reported numbers are self-play training logs.** The trainers print each player's average reward in
   self-play. In the original engine the dealer never rotated, so player 0 was always the big blind and acted last
   on every street. An edge in that log is positional, and it is measured against an identical copy of the agent.
3. **The sample needed to resolve it.** Even with duplicate dealing, the 95% interval at 4,000 hands is ±33 BB/100
   against a calling station and ±94 against `equity-tag`. To resolve a 13 BB/100 effect (an interval of ±13), you
   need about 26,000 hands against the first and 210,000 against the second. Without duplicate dealing you need
   several times more.

## Audit: bugs found in the original code

Every engine and evaluator fix has a regression test (named `..._regression` in `tests/`).

| Area | Bug | Effect |
|---|---|---|
| Engine | The small blind acted first on every street, and the dealer never rotated. | Player 0 always had position: a different game from hold'em, and a seat bias in every self-play number. |
| Engine | After the river, betting reopened a fifth time with no new card. | Every hand that reached the river had an extra betting round. |
| Trainers | When the player to act was all-in, the hand stopped and was scored on the board so far. Missing cards were zeros (2♣). | Wrong winners in all-in hands; the 2♣ could duplicate a real card. |
| Evaluators | Both ranked A-2-3-4-5 above 2-3-4-5-6; the CPU one also called a suited A-2-3-4-5 a royal flush. | Wrong showdowns. |
| Equity feature | Sampled with replacement. | 13% of simulations dealt some card twice. |
| Equity feature | Counted a win only when the hand category was higher; winning on kicker or pair rank counted as a loss. | KhQh on 2h7hJc read 43% instead of 68%. Equity was understated whenever both players held the same category. |
| Trainer (`distributed_computing`) | Workers built a 512-wide network and loaded the 4096-wide trained weights into it; the load failed and the error was swallowed. | Every training game was played by a freshly initialized network, so the network learned from a random policy's games, not its own. This branch's code did not produce the shipped checkpoint, so this bug does not explain its collapse. |
| DDP trainer | `NameError` on its first progress print, caught by the outer `try`. | Rank 0 stopped before training began. |
| Checkpoints | The shipped `.pth` files are `main`'s 64/128-wide architecture (568K parameters), not this branch's 4096-wide networks (55M each). | `main.py` on this branch could not load them. `models/legacy_v1.py` now reproduces the right architecture, and they load strictly. |

The equity feature is fixed in the library. The kicker-blind version stays behind a flag
(`EquityCalculatorGPU(kicker_aware=False)`) because the legacy network was trained on it.

## What Phase 1 starts from

- **The game is pinned down and tested.** The batched GPU engine must match `PokerGame` hand for hand on the same
  decks.
- **Evaluation speed is the bottleneck.** The batched-torch evaluator loops in Python over 21 five-card subsets: one
  call (50–256 hands) takes about 26 ms on CPU, so a 4,000-hand match against `equity-tag` takes 2–4 minutes on 20
  cores. That is the baseline the Triton evaluator will be benchmarked against.
- **The bar a learned agent must clear** is a significant win against all five baselines, `equity-tag` included,
  measured with this arena.

## Reproduce

```bash
pip install -e ".[dev]"
pokerjev-eval --gauntlet legacy-play legacy-net legacy-sampled tier-heuristic equity-tag --pairs 2000 --out results/phase0/gauntlet.json
pokerjev-eval --gauntlet calling-station maniac random --pairs 2000 --out results/phase0/baselines.json
```

The raw results are in [results/phase0/](../results/phase0/). They were produced on Windows 11 with Python 3.13 and
torch 2.15 (CPU), using 20 worker processes; the code was then named `pokerlab`, now `pokerjev`. Both files record
the commit as `adf928f-dirty`. The uncommitted changes in `src/` during those runs were lint fixes and recording the
environment at the start of a run, which do not change play. Pairs are seeded independently, so a rerun reproduces
every number exactly.
