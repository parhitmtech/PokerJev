# Phase 4 report: post-training a language model with solver-graded rewards

**Question.** Can reinforcement learning with exact, solver-computed rewards teach an open language model to play
poker well: on Leduc, to exploit an unknown opponent from the hands it has seen (Phase 4a); on hold'em, to play river
decisions close to equilibrium (Phase 4b)?

**In short.** On hold'em river decisions the trained model beats every simple strategy and closes 86% of the gap
between the base model and equilibrium play, on boards it never saw. On Leduc it learned a good fixed strategy but not
to read the opponent from the hands played. In both, the obstacle was the policy collapsing to certainty, and the fix
was to act on the policy's spread directly.

## Phase 4a: Leduc against unknown opponents

**Results.**

| | |
|---|---|
| **The base model starts below zero** | Qwen3-8B, asked zero-shot, captures −41% of the gap between equilibrium play and the best response: it does worse than playing the equilibrium. |
| **Policy collapse is the main obstacle** | Five of six training setups drove the policy near-deterministic (entropy under 0.01 nats), most within 50–100 steps, after which they stopped learning. Standard GRPO, GRPO without std normalization, the exact gradient, a 10x lower learning rate and a KL penalty to the base model all collapsed. |
| **An entropy bonus prevents it** | The exact expected-value gradient with an entropy bonus kept entropy at 0.09–0.19 throughout and reached **57%** captured on held-out opponents (from −51%), at an exploitability of 2.04 chips per hand. |
| **But the model does not use the history** | That 57% is the same at 0, 5 and 20 hands of history: one good fixed strategy, about 85% of what the best fixed strategy (Bayes with no history, 67%) achieves. The Phase 3 transformer reaches 83% at 20 hands by reading the history; the LLM saw about 10,000 times fewer graded decisions. |

Raw data: [results/phase4/](../results/phase4/).

### Setup

**The model.** Qwen3-8B (Apache-2.0), with LoRA of rank 16 on every linear layer (43.6M trainable parameters), in
bfloat16 on one A100 80GB per run.

**The prompt.** The rules of Leduc, then the hands played so far against this opponent, from the learner's point of
view (the opponent's card only at a showdown), then the current decision:

```
Current hand: you act second. Your card: K.
Round 1: opponent checks, you bet, opponent calls.
Board: J.
Round 2: opponent checks.
Your move. Legal actions: check, bet. Answer with one word.
```

**Reading the policy exactly.** Each of the five action words (fold, call, check, raise, bet) is a single token for
Qwen3's tokenizer. The policy at a decision is the next-token distribution over the legal words, at a temperature,
renormalized. No text is generated or parsed. So the model's whole strategy (186 decision nodes x 3 card ranks, for
each history) is read out and scored by the same exact evaluation as the Phase 3 methods. The rules and history are
a shared prefix: its keys and values are computed once per history and reused for all 558 decision queries.

**The temperature.** At temperature 1 the base model is nearly certain of every answer (entropy 0.01 nats over the
legal words), so every sampled answer is the same and a policy gradient has nothing to compare. The temperature is
calibrated once, before training, so the base model's mean entropy is half the maximum (it came out at 6.31); it is
fixed for training and evaluation. The base model at that temperature captures −51% (−41% at temperature 1).

**The reward.** Phase 3's exact counterfactual action values against the hidden opponent, so the optimum given the
history is the Bayes-optimal reply, as for the Phase 3 value objective.

**Training.** 600 steps; each step 8 opponents from the training distribution, each with a history of 0–20 hands and
16 decisions: 76,800 graded decisions per run. AdamW, learning rate 1e-4 with warmup and cosine decay, gradient
clipping at 1.0. The estimators:

- **GRPO:** 8 answers sampled per decision, each scored by its action's value, advantages normalized within the group
  (`(r − mean) / std`).
- **GRPO without the std division** (as in Dr. GRPO): advantages `r − mean`, so a decision's push is proportional to
  what is at stake.
- **Exact:** the expectation GRPO estimates, `−Σₐ π(a)(Q(a) − mean Q)`, computed outright since every action's value
  is known.

**Evaluation.** 32 held-out styles plus the named archetypes, one history each of up to 20 hands, at 0, 5 and 20
hands, before training and every 200 steps. The Phase 3 methods were rescored on exactly these opponents and
histories.

### Results

Held-out captured at 0 / 5 / 20 hands of history, at step 600, and exploitability at 20 hands (chips per hand):

| Method | 0 | 5 | 20 | Exploitability |
|---|---:|---:|---:|---:|
| Transformer, value objective (Phase 3) | 65% | 73% | **83%** | 2.46 |
| Bayes (Phase 3) | **67%** | **74%** | 83% | 2.65 |
| Transformer, imitation (Phase 3) | 44% | 58% | 71% | 2.01 |
| **Qwen3-8B, exact + entropy bonus 0.01** | **57%** | **57%** | **57%** | 2.03 |
| Qwen3-8B, GRPO (best checkpoint, step 400: 37 / 40 / 42%) | 34% | 42% | 42% | 2.68 |
| Qwen3-8B, GRPO + KL 0.05 | 27% | 33% | 34% | 1.85 |
| Qwen3-8B, exact, learning rate 1e-5 | 10% | 11% | 10% | 2.65 |
| Qwen3-8B, exact | −29% | −29% | −29% | 2.93 |
| Qwen3-8B, GRPO without std | −29% | −29% | −29% | 2.93 |
| Qwen3-8B, zero-shot (temperature 6.31) | −51% | −52% | −61% | 2.08 |
| Equilibrium | 0% | 0% | 0% | 0.00 |

Policy entropy (nats, over the legal actions; 0.41 at the start for every run):

| Method | Step 50 | 100 | 200 | 400 | 600 |
|---|---:|---:|---:|---:|---:|
| Exact + entropy bonus | 0.150 | 0.092 | 0.135 | 0.151 | 0.188 |
| GRPO | 0.259 | 0.034 | 0.019 | 0.0037 | 0.0005 |
| GRPO + KL | 0.0088 | 0.0062 | 0.0021 | 0.032 | 0.032 |
| Exact, lr 1e-5 | 0.033 | 0.0095 | 0.200 | 0.024 | 0.0067 |
| Exact | 0.0002 | 0.0001 | 0.00005 | 0.00004 | 0.00003 |
| GRPO without std | 0.0005 | 0.00009 | 0.0001 | 0.00002 | 0.00002 |

## What the results show

1. **Collapse decides the outcome.**
   - The exact gradient and GRPO without std normalization both use the raw chip values, and both went
     near-deterministic within 50 steps. Once the policy is deterministic, the exact gradient (which scales with
     π(a)) vanishes, and every GRPO group samples the same action, so every advantage is zero and the loss is exactly
     0. Both arms ended on the *same* history-blind strategy (−28.5% at every length, exploitability 2.933): a strong
     attractor, and a poor one.
   - Standard GRPO lasted longer: dividing by the group's spread bounds each update. It learned for about 400 steps
     and began to use history (37% → 42% from 0 to 20 hands) before collapsing in turn.
   - A 10x lower learning rate only slowed the collapse. A KL penalty of 0.05 to the base model did not hold the
     policy: the KL grew to 1.5 nats while the entropy fell to 0.002.
   - An entropy bonus of 0.01 chips per nat held the entropy steady, and that run kept improving: its per-decision
     regret fell to 0.009 chips by step 600, less than half of any other run's (0.021 or more).

2. **The best model learned a strategy, not opponent modelling.**
   - At 57% for every history length, the entropy-bonus model plays one fixed strategy that does well against the
     population on average. The best possible fixed strategy (Bayes with no history) captures 67%, so the LLM is at
     about 85% of that ceiling, and it is less exploitable than the transformer or Bayes (2.03 against 2.46 and 2.65).
   - Gains from history are the part it did not learn. The value-objective transformer was trained on 20,000 steps of
     512 opponents x 64 decisions, about 655 million graded decisions; the LLM on 76,800, about 10,000 times fewer.
     Reading an opponent's tendencies from a text history is the harder skill, and within this budget the model
     learned the easier one.

3. **A language model needs an explicit answer to exploration.** With one-token answers, an instruction-tuned model
   starts almost deterministic, and every standard choice tried here (sampling GRPO, its exact expectation, a lower
   learning rate, a KL anchor) let it stay or become so. The two fixes that worked act directly on the policy's
   spread: a calibrated temperature at the start, and an entropy bonus during training.

**Cost.** About 9.5 A100-hours: two short test runs, six training runs (about 1.4 hours each, 1.7 with the KL
penalty), and the rescoring of the Phase 3 methods.

## Phase 4b: hold'em river decisions against equilibrium

**Results.**

| | |
|---|---|
| **The trained model beats every simple strategy** | On 12,288 decisions from 384 unseen boards it gives up 0.058 pots per decision against an equilibrium opponent (0.036 on the decisions equilibrium play reaches), against 0.302 (0.121) for the base model, 0.147 for always choosing the first option and 0.061 on path for always checking or calling. Equilibrium play gives up 0.019 (0.0002). |
| **That is 86% of the gap** | between the base model and equilibrium, over all decisions, and 70% on path. |
| **Raw values collapsed again** | Trained on values in pots, both first runs froze by step 200 at the same strategy, with entropy bonuses of 0.003 and 0.01 too small to matter. |
| **Normalizing each decision's values fixed it** | Dividing the action values by their spread at each decision makes every decision push equally hard, and the entropy bonus is then in units that do not depend on the pot. With a bonus of 0.3 the entropy stayed at 0.38–0.54 nats; at 0.1 it nearly collapsed (0.004 at step 100) before recovering, and that run finished worse. |

Raw data: [results/phase4/river_llm.json](../results/phase4/river_llm.json).

### Setup

**The spots.** Random boards at three pot and stack sizes (pot 100 with 400 behind, 200 with 300, 60 with 470), 1,024
training and 128 test boards each, solved with both players holding every hand (CFR+, 1,000 iterations, the Phase 2
batch solver on the GPU). Each action's value at a decision is its expected value given the hand when both players play
the equilibrium afterwards, in pots. 32 decisions are drawn per board: three quarters where equilibrium play goes, in
proportion to how often it goes there, and a quarter uniformly over hands at every node, so the model also sees
decisions equilibrium play avoids. Test boards share no board with the training boards.

**The prompt.** The rules, the board, the pot and the stacks (one shared prefix per board, its keys and values computed
once), then the decision:

```
Your hand: Ac Kd. You are the big blind, first to act.
River so far: you check, opponent bets 50.
Options:
A) fold
B) call 50
C) raise to 150
D) raise to 250
E) raise to 400 (all-in)
Answer with the letter only.
```

Each letter is a single token, so as on Leduc the policy is read exactly from the next-token distribution over the
legal letters. No temperature calibration was needed: the base model's entropy over the letters was already 0.69
nats, so the temperature stayed at 1.

**Measures.** *EV loss* at a decision is `max Q(a) − Σ π(a) Q(a)`: what the policy gives up, against an opponent
playing the equilibrium, by deciding differently there. It is reported over all test decisions and over the on-path
ones (those equilibrium play reaches); off path, the solver's own strategy is not a best response, which is why
equilibrium play gives up 0.019 there. *Agreement* is the probability the policy puts on the equilibrium's actions.

**Training.** The exact gradient, which worked best on Leduc; 600 steps of 8 boards x 16 decisions (76,800 graded
decisions), with the other settings as in 4a.

### Results

On the 12,288 test decisions, at step 600 (EV loss in pots per decision):

| Policy | EV loss | On path | Agreement |
|---|---:|---:|---:|
| Equilibrium (CFR+) | 0.019 | 0.0002 | 0.99 |
| **Qwen3-8B, normalized values, entropy bonus 0.3** | **0.058** | **0.036** | 0.80 |
| Qwen3-8B, normalized values, entropy bonus 0.1 | 0.072 | 0.044 | 0.82 |
| Qwen3-8B, raw values, entropy bonus 0.003 or 0.01 | 0.117 | 0.095 | 0.36 |
| Always the first option (A) | 0.147 | 0.113 | 0.74 |
| Uniform over the options | 0.220 | 0.115 | 0.43 |
| Always check or call | 0.257 | 0.061 | 0.68 |
| Qwen3-8B, zero-shot | 0.302 | 0.121 | 0.36 |

The best run during training (test EV loss, all decisions / on path):

| Step | 0 | 200 | 400 | 600 |
|---|---:|---:|---:|---:|
| Bonus 0.3 | 0.302 / 0.121 | 0.066 / 0.041 | 0.060 / 0.038 | 0.058 / 0.036 |
| Bonus 0.1 | 0.302 / 0.121 | 0.078 / 0.046 | 0.072 / 0.044 | 0.072 / 0.044 |

Policy entropy during training (nats, over the legal options):

| Run | Step 100 | 200 | 300 | 400 | 500 |
|---|---:|---:|---:|---:|---:|
| Bonus 0.3 | 0.40 | 0.38 | 0.51 | 0.44 | 0.54 |
| Bonus 0.1 | 0.004 | 0.011 | 0.039 | 0.074 | 0.114 |

## What 4b shows

1. **Raw values let a few decisions decide everything.** River values range over the whole pot: a decision to call
   an all-in is worth up to a pot either way, a small bet's decision a few hundredths. With raw values the largest
   decisions pushed the policy to certainty within 200 steps, and the entropy bonuses that fit the small values were
   negligible against the large ones. Both runs froze on the same strategy (identical scores at steps 200, 400 and
   600), as the raw-value runs did on Leduc.
2. **Normalizing per decision is the fix that carries over.** Divided by their spread, every decision's values are
   on one scale, so no single decision dominates, and the entropy bonus means the same thing everywhere. This is the
   exact counterpart of GRPO's division by the group's standard deviation, which was what made GRPO last longest on
   Leduc.
3. **The bonus still has to be large enough.** At 0.1 the policy nearly collapsed early and recovered slowly; it
   spent its first 200 steps nearly deterministic and ended 25% worse than at 0.3.
4. **Most of the remaining loss is off path.** On path the model gives up 0.036 pots per decision, where the
   equilibrium gives up almost nothing; the improvement was still continuing at step 600, with the learning rate
   already decayed.

**Cost.** About 6.5 A100-hours: rendering and solving the spots, a short test, two raw-value runs and two normalized
runs (about 1 hour each). Phase 4 in all: about 16 A100-hours of the 20 budgeted.

## Phase 4c: release

**`LLMPlayer.decide(state, history)`** ([src/pokerjev/llm/player.py](../src/pokerjev/llm/player.py)) plays with a
trained adapter. A state is written as a player would say it: cards ("Ac Kd", or "K" in Leduc) and actions ("check",
"bet 50", "raise to 150"). It is checked against the rules, so an illegal action, a card dealt twice or a decision that
is the opponent's names the problem. It is then turned into the exact prompt of training, by the same functions. The
tests check that every decision node is reached from its actions, and that past Leduc hands described this way give
the training text word for word. The answer is the model's probability for each legal action, read exactly as in
evaluation; `decide` samples from it or, with `greedy=True`, takes the most likely action.

**What it costs to run** ([scripts/bench_decide.py](../scripts/bench_decide.py),
[results/phase4/bench_decide.json](../results/phase4/bench_decide.json)). One decision per call, on random test
boards:

| Setup | Latency p50 (p99) | Batched, per decision | EV loss (on path) | Memory |
|---|---:|---:|---:|---:|
| A100, bfloat16, adapter as trained | 140 ms (141) | 13.1 ms | 0.058 (0.036) | 17.1 GB |
| **A100, bfloat16, adapter merged** (the default) | **79 ms (80)** | **8.8 ms** | 0.058 (0.036) | 16.8 GB |
| A100, 4-bit NF4 base model | 194 ms (197) | 14.2 ms | 0.063 (0.040) | **7.8 GB** |
| CPU only, 16 cores, bfloat16 | 10.9 s (12.7) | 10.2 s | — | 15.7 GB RAM |

- **Merging the adapter into the weights is 1.8x faster** at the same strategy (to bfloat16 rounding), so
  `from_pretrained` merges by default.
- **4-bit weights fit an 8 GB GPU** at about 10% more EV loss.
- **Without a GPU it is not real-time:** 11 s per decision.
- **The latency is per-call overhead, not prompt length.** Keeping the rules' keys and values across calls saved
  about 4 ms of 79, so it was not kept. At batch 1, each of a call's two forward passes costs about 35–40 ms of
  per-layer launch overhead in eager PyTorch. CUDA graphs or a serving engine is the fix, not a shorter prompt.

**The solver on the same budget.** CFR+ on one board takes 18 ms per iteration on the A100 (26 ms on 8 CPU cores).
Stopped after k iterations, its current strategy scores on the same test spots:

| CFR+ iterations | 1 | 2 | 4 | 8 | 16 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Time on the A100 | 18 ms | 37 ms | 74 ms | 148 ms | 295 ms | 18 s |
| EV loss | 0.162 | 0.103 | 0.051 | 0.031 | 0.016 | 0.002 |
| On path | 0.119 | 0.050 | 0.033 | 0.021 | 0.010 | 0.0001 |

In the 79 ms the model takes, the solver runs 4 iterations and is as good: 0.051 against 0.058. On a CPU the solver
is far ahead. So on river subgames, which are small enough to solve in real time, the model is not a faster
substitute for solving. What Phase 4 shows is a training result: a general language model, reading a plain-text
state, learned near-equilibrium decisions from exact rewards that transfer to unseen boards. Where a solver cannot
keep up (earlier streets, whose trees are far larger) or a GPU is not available (a much smaller model distilled
from this one) are the open questions.

**The Hub.** [scripts/publish_hf.py](../scripts/publish_hf.py) stages and uploads the river adapter (with its model
card, [release/river_model_card.md](../release/river_model_card.md)) and the river spots (with readable fields added:
the hand, the betting so far, the options and the full prompt;
[release/river_dataset_card.md](../release/river_dataset_card.md)). Published:
[parhitm/pokerjev-qwen3-8b-river](https://huggingface.co/parhitm/pokerjev-qwen3-8b-river) and [parhitm/pokerjev-river-spots](https://huggingface.co/datasets/parhitm/pokerjev-river-spots). The Leduc adapter is not published: it plays one fixed strategy, which the Phase 3
methods do better.

## Next

- **Longer river training**, if the budget allows: the bonus-0.3 run was still improving at step 600.
- **A playable Space** for the river model, which needs GPU hosting.
- **Faster decisions:** CUDA graphs or a serving engine for the batch-1 overhead, and distilling into a 0.6–1.7B
  model for CPUs.
- **Opponent modelling with more data**, if the budget allows: far more training steps, or distilling the Phase 3
  transformer's policy into the LLM first and then fine-tuning with the solver's rewards.
