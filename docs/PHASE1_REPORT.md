# Phase 1 report: a GPU-native engine and hand evaluator

**Goal.** Make the game fast enough for the methods in later phases: self-play with millions of hands per batch,
equity sampling, and solving over whole ranges. Every speedup must come with evidence that the faster code computes
exactly the same thing.

**Result.**

| | Speed (A100) | Speedup | Check |
|---|---:|---:|---|
| **eval7**: a 7-card evaluator built from rank bitmasks and lookup tables | 196 M hands/s in torch | — | Equals the reference evaluator's score exactly. |
| **eval7 as a Triton kernel** | **12.5 billion** hands/s | 1,300x the legacy evaluator (both at 1M hands); 64x eval7 in torch | Equals the reference evaluator's score exactly. |
| **BatchedHoldem**: the heads-up engine as tensor operations | **24.6 million** hands/s | 1,100x the Python engine | Matches the Python engine action for action. |

Both evaluators also reproduce the exact category counts over all 133,784,560 seven-card hands. Full numbers and
analysis: [BENCHMARKS.md](BENCHMARKS.md).

## The evaluator

The legacy evaluators found the best 5-card hand by trying all 21 subsets of 7 cards. eval7 never forms a 5-card
hand:

1. **Masks.** For each hand it builds 13-bit masks of the ranks held at least once, twice, three and four times,
   plus one mask per suit.
2. **Tables.** Three tables of 8,192 entries, indexed by a 13-bit mask, give the highest rank, the top five ranks,
   and the top card of the best straight (the wheel A-2-3-4-5 counts as 5-high).
3. **Categories.** Every category is a few lookups. Two pair, for example, is the highest paired rank, then the
   highest remaining paired rank, then the highest remaining rank as the kicker.
4. **Score.** One integer, `category << 20 | five 4-bit tiebreak ranks`, so comparing two hands is comparing two
   integers.

Every hand runs the same instructions with no branches, which is what a GPU needs. The Triton kernel goes further
than the torch version:

- **No count tensor.** Each card's rank bit `b` updates four registers, `m4 |= m3 & b; m3 |= m2 & b; m2 |= m1 & b;
  m1 |= b`, so the masks come out directly.
- **No popcount.** A suit has five or more cards if its mask is non-zero after clearing the lowest bit four times.
- **One pass through memory.** Per hand it reads seven card ids and writes one score; all intermediates stay in
  registers.

## How correctness is established

- **Exact equality, not just ordering.**
  - eval7's score must equal the reference evaluator's score packed the same way. The reference is a deliberately
    simple Python evaluator that tries all 21 subsets.
  - This is checked on 15,000 random 5-, 6- and 7-card hands and 13 constructed edge cases: the wheel,
    seven-card flushes, three pairs, two trips, quads with trips.
  - The Triton kernel must equal both. In CI it runs in Triton's interpreter on Linux, so the kernel's logic is
    checked on every push without a GPU; the A100 job runs the same tests compiled.
- **Every possible hand.** `scripts/bench/enumerate_7card.py` evaluates all C(52,7) = 133,784,560 hands. The
  count in each category must equal the published figure, and the number of distinct scores must be 4,824, the
  number of distinct 7-card hand values. Both eval7 backends pass on the A100; the torch backend also passes on
  the CPU.
- **The engine, against the Python engine.** `tests/engine/test_batched.py`:
  - plays 4,000 hands with random legal actions on both engines from the same decks, including raises far larger
    than any stack and, in half of the hands, unequal stacks;
  - requires the whole state to agree after every action: street, player to act, legal actions, stacks, bets,
    folds, all-ins, raise count and visible board;
  - requires the final profits to agree.

## A bug the differential test found

With unequal stacks, the differential test stopped on its first hand with a small blind of 3 chips. Posting the
blind put that player all-in, yet `PokerGame` still had them to act, with no legal actions, so the hand could never
finish. A related bug: the bet to match stayed at the full big blind even when the big blind could post only part
of it, so a small blind of 5 was told it owed 5 more.

Both engines now follow the rule: after the blinds, nobody acts unless the one player who can still act owes chips,
and otherwise the board runs out. Three regression tests cover the short small blind, the short big blind, and a
big blind short but above the small blind, where the small blind must call or fold.

## Limits and next steps

- **Fixed per-call overhead.** Small batches pay a constant cost: about 75 µs per Triton call, about 25 ms per
  engine rollout below 262,144 hands. That cost is launches, not work. CUDA graphs or a fused Triton step would cut
  it; large self-play batches mostly don't notice.
- **The measured Triton peak is limited by an int64-to-int32 copy outside the kernel.** Taking uint8 cards would
  remove that copy and the memory traffic it costs.
- **The engine plays a random policy only.** Agents that read observations from the batched engine come with the
  learning work in Phases 3 and 4.
- **Phase 2 is next.** It moves the river-subgame solver onto the GPU, with eval7 scoring the showdown matrices.
