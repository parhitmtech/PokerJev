# Phase 4 report: post-training a language model with solver-graded rewards

**Question.** Can reinforcement learning with exact, solver-computed rewards teach an open language model to play
poker well: on Leduc, to exploit an unknown opponent from the hands it has seen (Phase 4a); on hold'em, to play river
decisions close to equilibrium (Phase 4b)?

This report covers Phase 4a. Phase 4b (river spots) is in progress.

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

## Next

- **Phase 4b:** river decisions of PokerJev's hold'em, graded by the Phase 2 solver (expected value of each action with
  equilibrium play afterwards, exact to within 0.06% of the pot on every board), trained with the setup that avoided
  collapse here.
- **Opponent modelling with more data**, if the budget allows: far more training steps, or distilling the Phase 3
  transformer's policy into the LLM first and then fine-tuning with the solver's rewards.
