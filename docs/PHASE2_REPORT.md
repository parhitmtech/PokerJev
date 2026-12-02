# Phase 2 report: ground truth with CFR+ and exact exploitability

**Goal.** Give the project a ground truth. A win rate against fixed opponents (Phase 0's measure) says how an
agent does against those opponents; **exploitability** says how much a perfect adversary could win against it. It is
zero exactly at a Nash equilibrium and needs no opponent to be chosen. Phase 2 computes it exactly for the
benchmark games (Kuhn, Leduc) and for river subgames of PokerJev's own hold'em, and solves those games with CFR+.

**Result.**

| Game | Result |
|---|---|
| **Kuhn** | CFR+ converges to the analytic equilibrium. |
| **Leduc** | CFR+ converges to the published game value, −0.0856. After 2,000 iterations it is 83× less exploitable than vanilla CFR. |
| **River subgames** | The solver covers all 1,081 hands of a board. On an A100 it solves **512 subgames at once at 1,590 subgame-iterations per second, 54× one board on the CPU**. 128 random boards reach a mean of **0.018% of the pot** from equilibrium in 84 s. |

## What was built

| Module | What it does |
|---|---|
| `solvers/limit_games.py` | Kuhn and Leduc as one parameterized limit-poker game (ranks, suits, bet sizes per round, raise cap), built as an explicit public tree. |
| `solvers/cfr.py` | CFR+ (regret-matching+, alternating updates, linear averaging) or vanilla CFR. It computes exact best responses, exploitability and expected value. |
| `solvers/river.py` | `RiverGame`: one river subgame on the CPU, from a board, the pot, the stacks behind and both ranges. `RiverTree`: the betting tree from a bet menu (half pot, pot, all-in; at most two bets and raises, the game's own cap). |
| `solvers/river_batch.py` | `RiverBatch`: many river subgames as batched torch tensors on a GPU. |
| `pokerjev-solve` | Solves Kuhn or Leduc and writes the convergence curve and strategy to JSON. |

### Three design decisions

**1. Public tree, vectorized over private hands.**
- A node is what both players can see: the betting and the board.
- A player's information set is (node, own cards), so a node holds a `[hands, actions]` table, one row per
  information set.
- Each traversal carries both players' reach probabilities as vectors over hands and returns counterfactual values
  as vectors.
- At a terminal the values are a matrix-vector product with a payoff matrix that also zeroes impossible deals,
  where both players would hold the same card.
- One visit to a node updates every information set there. That is the same "one row per hand" design as Phase 1's
  batched engine.

**2. One CFR+ implementation for every backend.**
- Vectors may carry leading batch dimensions: `[..., hands]` and `[..., hands, actions]`.
- The same code runs on NumPy arrays (Kuhn, Leduc, one river subgame) and on torch tensors (a batch of subgames on
  a GPU).
- The only backend-specific code is four small helpers.

**3. Fixed shapes for batching.**
- A river subgame has 1,081 possible hands, but which 1,081 depends on the board.
- `RiverBatch` keeps all 1,326 two-card hands in one order and masks out those that use a board card: zero range
  weight, and zero rows and columns in the matrices.
- So every subgame in a batch has the same shape, and every terminal is one batched matrix multiply,
  `[B, 1326, 1326] @ [B, 1326]`.
- Showdown strengths come from eval7, Phase 1's Triton kernel on the GPU.

## How correctness is established

- **Known answers.**
  - Kuhn converges to −1/18 and to the analytic equilibrium family. The second player bluffs J and calls with Q
    exactly 1/3 of the time. The first player bets K exactly 3× as often as it bluffs J, and calls with Q at
    1/3 + its bluff rate.
  - Leduc has the standard 936 information sets and converges to its published value, −0.0856.
  - A polarized river subgame has a closed-form solution, and the solver matches it. The subgame: a bluff-catcher
    against nuts-or-air, with a pot-sized bet. The solution: value −25, air bluffs half the time, and the
    bluff-catcher calls half the time and checks first.
- **An independent best response.** For Kuhn, a brute-force search writes the rules out separately and enumerates
  all 64 pure strategies. On random strategy pairs it gives the same best-response values as the solver, exactly.
- **Backends agree.** The batched GPU solver reproduces the single-board CPU solver board by board: exploitability
  and value agree to 1e-9 relative. float32 stays within 0.05 chips of float64.

## Results

### Leduc: CFR+ vs vanilla CFR (CPU)

Exploitability in milli-chips per game:

| Iterations | CFR+ | CFR | CFR / CFR+ |
|---:|---:|---:|---:|
| 100 | 13.4 | 95.7 | 7× |
| 400 | 1.21 | 26.4 | 22× |
| 1,000 | 0.247 | 11.8 | 48× |
| 2,000 | 0.081 | 6.73 | 83× |

From 100 to 2,000 iterations (20× more), CFR+'s exploitability fell 165× and vanilla CFR's 14×. 2,000
iterations take 35 s on a laptop CPU. Raw data:
[results/phase2/](../results/phase2/).

### River subgames (A100 vs CPU)

The subgame: pot 100, 400 behind, bets of half pot, pot and all-in, at most two bets and raises, both players
holding every hand. The tree has 18 decision nodes and 33 terminals.

| Solver | Batch | ms / iteration | Subgame-iterations / s |
|---|---:|---:|---:|
| `RiverGame`, NumPy, SOL CPU | 1 | 34.0 | 29 |
| `RiverBatch`, A100, float64 | 1 | 17.8 | 56 |
| | 8 | 18.1 | 443 |
| | 128 | 153 | 838 |
| | 256 | 299 | 857 |
| `RiverBatch`, A100, float32 | 1 | 18.7 | 53 |
| | 8 | 18.2 | 440 |
| | 32 | 24.8 | 1,292 |
| | 128 | 84.3 | 1,519 |
| | 512 | 322 | **1,590** |

**Convergence**, 128 random boards solved together in float32. Exploitability as a percentage of the pot:

| Iterations | Mean | Worst board | Seconds (all 128 boards) |
|---:|---:|---:|---:|
| 10 | 9.35% | 11.8% | 0.9 |
| 100 | 0.43% | 0.50% | 8.5 |
| 500 | 0.050% | 0.072% | 42 |
| 1,000 | **0.018%** | 0.022% | 84 |

### What limits the GPU solver

- **Up to about 8 boards, launches.** An iteration is a few hundred small operations, and one board costs the same
  ~18 ms as eight.
- **At large batches, memory bandwidth.**
  - Per iteration and per board, the solver does 132 matrix-vector products: 33 terminals × 2 values × 2
    alternating updates. Each reads a 1,326 × 1,326 matrix, 7 MB in float32.
  - At 512 boards that is about 475 GB per iteration in 0.322 s: about 1.5 TB/s, roughly 72% of the A100's peak.
  - float64 moves twice the bytes per matrix and runs at about half the speed (857 vs 1,590), which fits.
- **A matrix-vector product does about one multiply-add per matrix element read**, so it cannot use the GPU's
  arithmetic. The fixes all reduce bytes per board:
  1. **Read each matrix once per traversal, not once per terminal.** Compute every node's reach in a top-down pass,
     then all 33 terminals' values in one matrix-matrix product per matrix type, `[1326, 1326] @ [1326, 33]`, then
     the values bottom-up. That turns a bandwidth-bound workload into a compute-bound one, up to 33× fewer bytes.
  2. **Store the matrices compactly.** Every entry is 0, +w or −w for a single scale w, so int8 storage with one
     scale per board is 4× smaller than float32.
  3. **No matrices at all.** Sort hands by strength and compute showdown values with prefix sums, subtracting
     card-removal terms. That is O(hands) per terminal instead of O(hands²), the method dedicated poker solvers use.

## What Phase 3 builds on

- **Exploitability is a measure that needs no opponent.** Any policy can now be scored by how much a perfect
  adversary would win: exactly on Kuhn and Leduc, and on river subgames of PokerJev.
- **Equilibrium strategies are reference opponents.** The opponent-modelling work in Phase 3 needs one known-strong
  style in its population, and this provides it.
- **The question Phase 3 can now measure.** How much does exploiting an opponent's mistakes cost in exploitability?
  This tool measures that trade-off exactly.
