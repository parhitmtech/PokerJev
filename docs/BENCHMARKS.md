# Benchmarks

Throughput of the hand evaluators and game engines, in hands per second. The raw numbers are in
[results/phase1/](../results/phase1/); `scripts/bench/bench_phase1.py` produces them and
`scripts/slurm/phase1_gpu.sbatch` runs the GPU set on SOL.

| Machine | Details |
|---|---|
| **A100** | NVIDIA A100-SXM4-80GB on ASU's SOL cluster; PyTorch 2.15 (CUDA 13.2), Triton 3.9, Python 3.14. |
| **CPU** | The development laptop: Intel Core Ultra (family 6, model 170), 16 PyTorch threads; PyTorch 2.15 (CPU), Python 3.13. |

**Method.**

- **Evaluators** score random 7-card hands, best-of-5 after a warm-up; generating the hands is not timed. The pure
  Python reference and the legacy evaluator run once at their slowest sizes.
- **Engines** play complete hands, from dealing to payouts, under a uniformly random legal policy with raise
  sizes from a fixed list, so some hands go all-in.
- **GPU timings** synchronize before reading the clock.

## Hand evaluators

Millions of 7-card hands per second.

| Batch | Reference (Python) | Legacy torch (21 subsets) | eval7, torch | **eval7, Triton** |
|---:|---:|---:|---:|---:|
| **A100** | | | | |
| 256 | 0.014 | 0.007 | 0.19 | **3.3** |
| 4,096 | 0.014 | 0.10 | 2.9 | **55** |
| 65,536 | — | 1.6 | 47 | **879** |
| 1,048,576 | — | 6.9 | 194 | **9,115** |
| 8,388,608 | — | — | 196 | **12,458** |
| **CPU** | | | | |
| 4,096 | 0.012 | 0.048 | 1.4 | — |
| 65,536 | — | 0.17 | 3.9 | — |
| 1,048,576 | — | 0.15 | 2.2 | — |

All four evaluators agree with the reference on every hand tested, and both eval7 backends evaluate all
133,784,560 seven-card hands with exactly the published category counts and 4,824 distinct values: in 2.4 s
(torch) and 1.9 s (Triton) on the A100, and 57 s on the CPU. Those enumeration times are dominated by generating the
hands in a Python loop, not by evaluation.

### What limits each one

- **The legacy evaluator is bound by kernel launches.** It loops in Python over the 21 five-card subsets, about
  20 small operations each, so a call costs about 40 ms on the A100 at any batch up to 65,536. That is thousands of
  launches, each nearly empty.
- **eval7 in torch is bound by memory traffic from its intermediates.**
  - Each step materializes a full tensor: a `[batch, 7, 13]` one-hot, the rank counts, four masks, and every table
    lookup.
  - It plateaus at about 195 M hands/s once the batch fills the GPU.
  - Below that, a call has a floor of about 1.4 ms: its roughly 60 operations, each a launch.
- **eval7 in Triton keeps all of that in registers.**
  - Per hand the kernel reads 7 card ids and writes 1 score, 32 bytes, and computes everything else in registers.
  - Up to 65,536 hands a call costs about 75 µs regardless of size: launch and wrapper overhead.
  - At 8.4M hands it reaches 12.5 B hands/s, which is 64x eval7 in torch and 1,300x the legacy evaluator
    (measured at 1M).
- **At large batches the measured Triton number is bound by memory bandwidth, mostly outside the kernel.**
  - The benchmark passes cards as int64. The wrapper converts them to int32, a copy that reads 56 bytes and writes
    28 per hand, before the kernel's 32.
  - That is about 116 bytes per hand. At 12.46 B hands/s that is about 1.45 TB/s, roughly 70% of the A100's
    memory bandwidth.
  - The conversion accounts for about three quarters of that traffic.

**Next optimizations.**

1. Accept cards as uint8 (7 bytes per hand) and skip the conversion. That cuts the traffic per hand from 116 to
   11 bytes.
2. Fuse evaluation into the engine's showdown and into equity sampling, so hands are scored where they are
   generated, without a round trip through memory.
3. Profile the kernel alone with Nsight Compute to see whether, once the traffic is gone, the table lookups or the
   integer instruction count become the limit.

## Game engines

Complete hands per second under a random policy.

| Engine | Batch | A100 | CPU |
|---|---:|---:|---:|
| `PokerGame` (Python, one hand at a time) | 1 | 22,123 | 8,699 |
| `BatchedHoldem` | 1,024 | 43,319 | 42,374 |
| `BatchedHoldem` | 16,384 | 643,427 | 124,279 |
| `BatchedHoldem` | 262,144 | 9,073,780 | 256,190 |
| `BatchedHoldem` | 1,048,576 | 21,309,446 | — |
| `BatchedHoldem` | 4,194,304 | **24,613,760** | — |

(`PokerGame` runs on the host CPU in both columns: SOL's node CPU for the A100 column and the laptop's for the
CPU column.)

- **The speedup needs big batches.** At 4M hands the batched engine plays 24.6 M hands/s, 1,100x `PokerGame`.
- **Below about 262,144 hands, a rollout costs about 25 ms whatever the batch.** A hand takes up to about 20
  steps, each about 60 small operations, so the cost is launches rather than work.
- **That suits training.** Self-play rollouts run millions of hands at once, which is the regime where the GPU
  pays off.
- **What would lower the floor:** capturing a step as a CUDA graph, compiling it with `torch.compile`, or writing
  the step itself as a Triton kernel.

## River subgame solving (Phase 2)

CFR+ iterations on river subgames: pot 100, 400 behind, bets of half pot, pot and all-in, every hand in both ranges.
Full analysis: [PHASE2_REPORT.md](PHASE2_REPORT.md). Raw data: `results/phase2/bench_river_*.json`.

| Solver | Batch | ms / iteration | Subgame-iterations / s |
|---|---:|---:|---:|
| `RiverGame`, NumPy, SOL CPU | 1 | 34.0 | 29 |
| `RiverBatch`, A100, float32 | 1 | 18.7 | 53 |
| `RiverBatch`, A100, float32 | 32 | 24.8 | 1,292 |
| `RiverBatch`, A100, float32 | 512 | 322 | **1,590** |
| `RiverBatch`, A100, float64 | 256 | 299 | 857 |

- **Large batches are memory-bound.** Each iteration does 132 products of a 1,326 × 1,326 matrix with a vector per
  board, which comes to about 1.5 TB/s at 512 boards, roughly 72% of the A100's peak.
- **The fix is to read each matrix once per traversal instead of once per terminal.** Computing all 33 terminals
  in one matrix-matrix product per matrix type would make the solver compute-bound.
