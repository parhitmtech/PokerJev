# Phase 3 report: in-context opponent modelling, measured exactly

**Question.** Can a model learn to exploit an unknown opponent from the hands it has played against them, and what
does that cost in exploitability?

Phase 3 answers this on Leduc hold'em, where every quantity is exact rather than estimated:

- what the model wins per hand against a given opponent;
- the most any strategy could win against them (the best response);
- what the equilibrium wins against them;
- how much a perfect adversary could win against the model.

**Results.**

| | |
|---|---|
| **In-context learning** | A transformer trained across a population of opponent styles learns to read the opponent from history. On held-out opponents it captures **46%** of the gap between equilibrium play (0%) and the oracle best response (100%) with no history, and **89%** after 100 hands. |
| **A Bayes-optimal reference** | Exact Bayesian inference over the style space, followed by the best reply to the posterior, captures 71% with no history and 94% after 100 hands. The transformer trained by imitation approaches it as history grows: 25 points behind at 0 hands, 11 at 20, 5 at 100. |
| **The objective was the gap** | Trained instead to maximize its exact expected value against the hidden opponent, the same transformer captures **70%** with no history and **94%** after 100 hands, within 1.6 points of Bayes at every length. One forward pass replaces inference over 2,916 styles. A control run of imitation with the same number of training queries is unchanged at 46% → 89%. |
| **The safety trade-off** | Mixing the equilibrium into the training target with weight λ trades exploitation for robustness. At 100 hands: 89% captured at an exploitability of 2.38 chips per hand (λ = 0), down to 15% at 0.44 (λ = 0.75). |
| **A better trade-off** | Training the value objective with a KL penalty toward the equilibrium moves the frontier out where exploitation is strongest: 74% captured at an exploitability of 1.83, against 62% for the value model mixed with the equilibrium at 1.78. At low exploitability every method gives about the same. |
| **Adapting has a cost** | Against an opponent that cannot be exploited (the equilibrium), the adaptive methods lose a little, and every model becomes *more* exploitable as it adapts. |

Raw data: [results/phase3/](../results/phase3/): `comparison.json`, `comparison_value.json` (the value-objective
run), `comparison_imitation64.json` (the 64-query imitation control), `comparison_value_safety.json` (the safety
trade-off: KL runs and mixing) and `training_curves.json`.

## Setup

### Opponents

Every opponent starts from Leduc's CFR+ equilibrium (Phase 2) and is distorted by four style numbers:

| Style number | What it changes |
|---|---|
| **Aggression** | How often it raises. |
| **Looseness** | How rarely it folds. |
| **Bluffing** | How often weak hands raise. |
| **Noise** | A mix of uniformly random play. |

- **Training:** styles are drawn uniformly from a box: aggression, looseness and bluffing in [−2, 2], noise in
  [0, 0.3].
- **Evaluation:** 64 held-out styles from the same box, plus named archetypes: calling station, maniac, nit,
  over-bluffer, random, and the equilibrium itself. Every archetype except the equilibrium lies *outside* the
  training box.

Against these opponents the equilibrium wins almost nothing, under 0.001 chips per hand for every archetype but
random, while a best response wins 0.5–2.7. Closing that gap is the task.

### The model

- **Encoder.** It reads the history: one token per past hand, holding what the learner saw. The opponent's card
  appears only if there was a showdown.
- **Decoder.** It answers decision queries by cross-attention to that encoding. Queries are independent, so one pass
  reads out the model's *whole* strategy: 186 decision nodes × 6 cards. That is what makes exact evaluation possible.
- **Size.** 1.2M parameters: d = 128, 4 encoder layers, 2 decoder layers.

### Training

- **Batches:** 512 opponents, each with a random-length history of 0–100 hands.
- **Imitation objective** (the main runs):
  - Target: the exact best response to the hidden opponent at each queried decision, optionally mixed with the
    equilibrium, `(1 − λ) · BR + λ · equilibrium`. Loss: cross-entropy.
  - Where the queries come from: half from hands where the learner plays the equilibrium, half where it plays the
    best response. Without the second half, decisions that only best-response play reaches would never be trained.
  - 32 queries per opponent, plus one control run at λ = 0 with 64.
- **Value objective** (the follow-ups):
  - Loss: `−Σₐ π(a) · (Q(a) − mean Q)`, where `Q(a)` is the exact counterfactual value of action `a` against the
    hidden opponent at that information set. Subtracting the mean over legal actions is a baseline; it does not
    change the optimum.
  - Averaged over the opponents consistent with the history, this is maximized by the action with the highest
    posterior-weighted value: the Bayes-optimal reply, not a blend of best responses.
  - Queries are drawn uniformly over decisions where the action values differ, since only those carry a gradient.
    64 per opponent.
  - **Safety, by a KL penalty:** add `β · KL(π ‖ reference)`, with β in chips per nat. The reference is the
    equilibrium mixed with 5% uniform play over legal actions, so that the penalty stays finite when the model plays
    an action the equilibrium never does. The minimizer is `π ∝ reference · exp(Q / β)`: the model leaves the
    equilibrium most where leaving it is worth most. With the penalty, queries are drawn over *all* decisions, so it
    also reaches decisions whose values are equal, where an adversary could otherwise exploit untrained play.
  - β ∈ {0.01, 0.03, 0.1, 0.3}. A check with the opponent known placed these across the whole frontier.
- **Run:** 20,000 steps on one A100 per run, about 70 minutes each.

### The baselines

- **Bayes:**
  - A uniform prior over a 2,916-point grid covering the training box.
  - Each past hand's likelihood, averaged over the opponent's card when it was not shown.
  - The best reply to the posterior *mixture*: at each information set, the action with the highest
    posterior-weighted counterfactual value. Those values carry each style's reach, so the posterior keeps updating
    within the current hand.
  - Its only approximations are the grid and ignoring the last 0.01% of posterior mass. Against opponents drawn
    from the training distribution, it is close to the best use of the history any method can make.
- **MAP:** the best response to the single most likely style.
- **Equilibrium:** ignores the history.

### The evaluation

- Every method is scored on **identical histories**: 4 independent histories per opponent, played with the learner
  on the equilibrium.
- Lengths 0–100.
- *Captured* on the held-out set is the total value gained over the equilibrium divided by the total available,
  which stops opponents with tiny gaps from dominating.
- *Exploitability* is the model's own, from both seats.

## Results

### Held-out opponents

Captured, by hands of history, and exploitability at 100 hands (chips per hand). Transformers labelled with λ were
trained by imitation. Every method is scored on the same opponents and histories.

| Method | 0 | 1 | 2 | 5 | 10 | 20 | 50 | 100 | Exploitability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Transformer, value objective** | **70%** | **72%** | **74%** | **78%** | **82%** | **86%** | **90%** | **94%** | 2.63 |
| Transformer, λ = 0 | 46% | 50% | 53% | 61% | 67% | 75% | 84% | 89% | 2.38 |
| Transformer, λ = 0, 64 queries | 46% | 50% | 54% | 61% | 67% | 75% | 84% | 89% | 2.37 |
| Transformer, λ = 0.25 | 32% | 34% | 36% | 40% | 45% | 50% | 55% | 59% | 1.59 |
| Transformer, λ = 0.5 | 19% | 21% | 22% | 24% | 26% | 29% | 32% | 35% | 0.97 |
| Transformer, λ = 0.75 | 9% | 9% | 10% | 11% | 12% | 13% | 14% | 15% | 0.44 |
| **Bayes** | **71%** | **73%** | **75%** | **79%** | **82%** | **86%** | **91%** | **94%** | 2.76 |
| MAP | 59% | 36% | 45% | 58% | 68% | 78% | 88% | 93% | 2.83 |
| Equilibrium | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0.00002 |

### The safety trade-off

Every strategy below is scored at 100 hands on the held-out opponents. Two ways to trade exploitation for safety:

- **Mixing:** play `(1 − m) · strategy + m · equilibrium` at every decision, with no retraining. For the imitation
  objective this is exactly the optimum of training with safety weight λ = m, and it lands on the trained λ runs:
  59.0% at 1.61 against 59.1% at 1.60 (λ = 0.25), 34.5% at 0.98 against 34.5% at 0.97 (λ = 0.5), and 15.0% at 0.45
  against 14.9% at 0.44 (λ = 0.75).
- **The KL penalty** (value objective only), trained at four strengths.

Captured / exploitability (chips per hand):

| Method | Unmixed | Mixed 0.25 | Mixed 0.5 | Mixed 0.75 |
|---|---|---|---|---|
| Value objective | 93.7% / 2.63 | 62.2% / 1.78 | 36.4% / 1.08 | 15.8% / 0.50 |
| Value + KL, β = 0.01 | **88.1% / 2.22** | 58.1% / 1.51 | 33.8% / 0.92 | 14.5% / 0.42 |
| Value + KL, β = 0.03 | **73.5% / 1.83** | **48.1% / 1.24** | 27.8% / 0.74 | 11.9% / 0.34 |
| Value + KL, β = 0.1 | 46.2% / 1.28 | 30.3% / 0.88 | 17.5% / 0.53 | 7.5% / 0.25 |
| Value + KL, β = 0.3 | 14.4% / 0.72 | 9.9% / 0.52 | 6.0% / 0.33 | 2.7% / 0.16 |
| Imitation (λ = 0) | 89.1% / 2.38 | 59.0% / 1.61 | 34.5% / 0.98 | 15.0% / 0.45 |
| Bayes | 94.4% / 2.76 | 62.6% / 1.89 | 36.6% / 1.17 | 15.9% / 0.54 |

At matched exploitability: each method's best captured share, interpolating linearly between its points (the KL column
uses every KL run, mixed or not; the equilibrium is the point at the origin):

| Exploitability | Value + KL (best) | Imitation, λ | Value, mixed | Bayes, mixed |
|---:|---:|---:|---:|---:|
| 2.22 | **88%** (β = 0.01) | 83% | 79% | 75% |
| 1.83 | **74%** (β = 0.03) | 68% | 64% | 60% |
| 1.24 | **48%** (β = 0.03, mixed 0.25) | 45% | 42% | 39% |
| 0.92 | 34% (β = 0.01, mixed 0.5) | 33% | 31% | 28% |
| 0.50 | 17% | 17% | 16% | 15% |

### Named archetypes

Captured at 0 / 5 / 20 / 100 hands:

| Opponent | Transformer, value | Transformer, λ = 0 | Bayes | MAP |
|---|---|---|---|---|
| Maniac (outside the box) | 90 / 96 / 94 / 96% | 44 / 87 / 94 / 97% | 79 / 98 / 98 / 98% | 34 / 98 / 98 / 98% |
| Over-bluffer (outside) | 92 / 90 / 91 / 93% | 51 / 61 / 85 / 93% | 88 / 84 / 91 / 96% | 54 / 64 / 94 / 96% |
| Calling station (outside) | −93 / 20 / 73 / 93% | −101 / −43 / 35 / 89% | −112 / 18 / 85 / 98% | −124 / 88 / 96 / 97% |
| Nit (outside) | −40 / 33 / 72 / 93% | −6 / 22 / 57 / 89% | −9 / 56 / 82 / 95% | 2 / 90 / 91 / 98% |
| Random (outside) | 74 / 73 / 79 / 82% | 57 / 63 / 71 / 78% | 74 / 73 / 80 / 77% | 76 / 58 / 74 / 75% |

**What a method wins against the equilibrium**, where a best response wins nothing, in chips per hand at
0 / 5 / 20 / 100 hands:

| Method | 0 | 5 | 20 | 100 |
|---|---:|---:|---:|---:|
| Transformer, value | −0.060 | −0.045 | −0.029 | −0.015 |
| Transformer, λ = 0 | −0.069 | −0.059 | −0.042 | −0.021 |
| Bayes | −0.060 | −0.039 | −0.019 | −0.013 |
| MAP | −0.003 | −0.031 | −0.028 | −0.017 |

### Training

Imitation plateaus by about 10,000 of the 20,000 steps. At λ = 0, captured at 100 hands goes 0.852 → 0.884 by step
10,000, then 0.884 → 0.891 by step 20,000. The other weights are flat after about 10,000 steps too.

The value objective is ahead from the first evaluation: at step 2,500 it captures 68% with no history (imitation
never passed 48%) and 90% at 100 hands. Captured with no history is flat at about 70% from step 5,000. At 100 hands
it creeps up to 93.7% by step 15,000 and is flat after that.

## What the results show

1. **The transformer learns opponent modelling in context.** Its strategy improves with every hand of history: the
   captured share roughly doubles from 0 to 100 hands. That includes opponents outside the training box, where it
   reaches 78–97% after 100 hands.

2. **Exploitation and safety trade off along a smooth frontier.**
   - The four transformers capture roughly 0.35 of the gap per chip of exploitability (0.34–0.37) at 100 hands, so
     their points lie close to a line through the origin.
   - The safety weight therefore sets where a model sits on the trade-off, and the equilibrium sits at the origin.
   - Bayes and MAP are at the aggressive end, 0.94 and 0.93 at about 2.8 chips. They are more exploitable than any
     transformer, because they reply to the opponent with a pure best response.

3. **Adapting has a measurable cost.**
   - Exploitability *rises* with history for every transformer (λ = 0: 1.75 → 2.38). Exploiting an opponent means
     leaving equilibrium, and a perfect adversary could use exactly that.
   - Against the equilibrium, which cannot be exploited, the transformer and Bayes lose 0.06–0.07 chips per hand
     with no history and less as they recognize the opponent.

4. **Committing to one estimate too early is costly.** MAP is far behind Bayes with little history (36% vs 73% after
   one hand) and catches up only once the posterior concentrates. Keeping the uncertainty is what makes Bayes
   strong early.

5. **The gap between the imitation transformer and Bayes came from the training objective.**
   - With little history, many opponent styles fit the evidence. Minimizing cross-entropy against each opponent's own
     best response drives the model toward the *posterior average of best responses*, a blend of strategies.
   - The Bayes-optimal policy is the *best response to the posterior-weighted opponent*. The two coincide only when
     the posterior is concentrated.
   - This explains why the gap shrinks with history: 25 points at 0 hands, 11 at 20, 5 at 100.
   - It also explains why the transformer is less exploitable than Bayes with no history (1.75 vs 2.42): a blend is
     less extreme than one best response.
   - It is also consistent with the plateau: more training cannot close a gap built into the objective.
   - **The test:** the same model, trained to maximize its exact value instead (whose optimum is the Bayes-optimal
     reply), closes the gap: from 25 points behind Bayes to 0.7 with no history, and from 5 points to 0.7 at 100
     hands. Its exploitability with no history rises to the level of Bayes (2.45, against 1.75 for imitation and
     2.42 for Bayes), as expected once it replies to the posterior with a near-pure best response.
   - **The control:** the value run drew 64 queries per opponent, against 32 for imitation. Imitation rerun with 64
     queries, so the two runs differ only in the objective, lands on the 32-query result to within 0.2 points at
     every length (46% → 89%), with the same exploitability (1.76 → 2.37). Doubling the training signal does nothing
     for imitation; changing what it optimizes closes the gap.

6. **Shaping the safety penalty by value beats mixing where exploitation is strong.**
   - Mixing gives up the same share of every deviation from the equilibrium. The KL penalty keeps the deviations
     that are worth most: at exploitability 1.83 it captures 74% of the gap, against 68% for imitation's λ and 64%
     for the value model mixed. The KL models, with or without some mixing, make up most of the frontier between
     exploitability 0.7 and 2.3.
   - The gain shrinks toward the safe end. Below an exploitability of about 1, every method captures about a third
     of the gap per chip, and β = 0.3 alone (14% at 0.72) is worse than mixing (16% at 0.50). Two reasons:
     - At large β the model must learn a strategy close to the reference with small, exact deviations, and its
       errors cost exploitability without earning anything: with no history it captures nothing (−0.5%) at an
       exploitability of 0.56.
     - The 5% uniform smoothing alone makes the reference exploitable by 0.17.
   - The check with the opponent known predicted a larger gain from the penalty in the middle of the frontier (56%
     against 39% for mixing, at 1.27) than the learned models show (48% against 42%, at 1.24). Learning the right deviations
     from a short history is harder than computing them for a known opponent.
   - Mixed with the equilibrium, Bayes is slightly *more* exploitable than the value-trained transformer at the same
     captured share (62.6% at 1.89 against 62.2% at 1.78). Its pure best reply to the posterior is more extreme than
     the transformer's nearly identical, slightly smoother strategy.

7. **A learned model can match exact inference.** On this population the value-trained transformer is within 1.6
   points of Bayes at every history length, from one forward pass. Bayes needs the likelihood of every past hand
   under 2,916 styles and a best response to their mixture. The transformer does not need the opponent space to be
   small enough to enumerate, which is what will matter beyond Leduc.

## A correction during the work

The first comparison run under-rated the Bayesian baseline with little history.

- **Bayes:** to save time it kept only the 256 most likely of 2,916 styles. With no history the posterior is flat, so
  those 256 were an arbitrary corner of the grid, not the prior.
- **MAP:** its "most likely style" was the first grid point.

That run reported Bayes at 35% and MAP at −26% with no history, which made the transformer look better than Bayes
there. The fix:

- Bayes keeps the fewest styles that hold 99.99% of the posterior mass: all 2,916 when it is flat.
- MAP breaks ties toward the centre of the box.
- A regression test covers both.

The numbers above are from the corrected run. The transformer's numbers were identical in both runs.

## Next steps

- **A safer reference for the KL penalty.** Smaller smoothing (1% makes the reference exploitable by 0.03 instead of
  0.17), or a penalty on the model's exact exploitability, which the solver can differentiate through on Leduc.
- **Adaptive histories.** In these histories the learner always played the equilibrium. The next step is histories
  generated by the model's own adaptive play.
- **Beyond Leduc.** The method carries to river subgames of PokerJev's hold'em (Phase 2's solver), where the Bayesian
  baseline becomes too expensive and a learned model is the only way to adapt.
