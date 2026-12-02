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
| **Adapting has a cost** | Against an opponent that cannot be exploited (the equilibrium), the adaptive methods lose a little, and every model becomes *more* exploitable as it adapts. |

Raw data: [results/phase3/](../results/phase3/): `comparison.json`, `comparison_value.json` (the value-objective
run), `comparison_imitation64.json` (the 64-query imitation control) and `training_curves.json`.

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
- **Value objective** (the follow-up):
  - Loss: `−Σₐ π(a) · (Q(a) − mean Q)`, where `Q(a)` is the exact counterfactual value of action `a` against the
    hidden opponent at that information set. Subtracting the mean over legal actions is a baseline; it does not
    change the optimum.
  - Averaged over the opponents consistent with the history, this is maximized by the action with the highest
    posterior-weighted value: the Bayes-optimal reply, not a blend of best responses.
  - Queries are drawn uniformly over decisions where the action values differ, since only those carry a gradient.
    64 per opponent.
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

6. **A learned model can match exact inference.** On this population the value-trained transformer is within 1.6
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

- **The value objective with a safety weight.** Penalize distance from the equilibrium to trace the
  exploitation-safety frontier for the value-trained model, as λ did for imitation.
- **Bayes with a safety weight.** Mixing the equilibrium into the Bayes reply would put Bayes on the same frontier as
  the transformers, which would make the comparison complete.
- **Adaptive histories.** In these histories the learner always played the equilibrium. The next step is histories
  generated by the model's own adaptive play.
- **Beyond Leduc.** The method carries to river subgames of PokerJev's hold'em (Phase 2's solver), where the Bayesian
  baseline becomes too expensive and a learned model is the only way to adapt.
