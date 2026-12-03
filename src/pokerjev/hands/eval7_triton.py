"""eval7 as one Triton kernel: one program evaluates BLOCK hands, one hand per lane, no branches.

The algorithm and the score format are exactly those of ``pokerjev.hands.eval7`` (the tests require equal scores).
What changes on the GPU:

* **Rank multiplicities without counting.** Each card's rank bit ``b`` goes through
  ``m4 |= m3 & b; m3 |= m2 & b; m2 |= m1 & b; m1 |= b``, so after the cards ``m1..m4`` hold the ranks seen at least
  1..4 times. No ``[hands, 13]`` count tensor and no ``one_hot``, just four registers per hand.
* **Flush test without popcount.** A suit mask has five or more bits if it is still non-zero after clearing its
  lowest set bit four times (``x & (x - 1)``).
* **Tables in global memory.** HIGH, TOP5 and STRAIGHT are 8192 int32 each (96 KB together); every lookup is a
  gather that the GPU's caches absorb, since all programs read the same small tables.

Cards are ids ``suit * 13 + rank``, row-major ``[batch, N]`` with 5 <= N <= 7, of any integer type. The kernel loads
them as they are and widens them in registers, so the narrowest type is the cheapest: as uint8 a hand costs 7 bytes
read and 4 written. (Converting to int32 first, as this wrapper once did, cost a separate pass that read and wrote
every hand again: 116 bytes per hand from int64 cards.)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from pokerjev.hands import eval7


@triton.jit
def _at_least_five(x):
    for _ in tl.static_range(4):
        x = x & (x - 1)
    return x != 0


@triton.jit
def _eval7_kernel(cards_ptr, out_ptr, high_ptr, top5_ptr, straight_ptr, n_hands, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n_hands

    zero = tl.zeros([BLOCK], dtype=tl.int32)
    m1 = zero
    m2 = zero
    m3 = zero
    m4 = zero
    s0 = zero
    s1 = zero
    s2 = zero
    s3 = zero
    for k in tl.static_range(N):
        c = tl.load(cards_ptr + offs * N + k, mask=live, other=0).to(tl.int32)
        rank = c % 13
        suit = c // 13
        b = (zero + 1) << rank
        m4 = m4 | (m3 & b)
        m3 = m3 | (m2 & b)
        m2 = m2 | (m1 & b)
        m1 = m1 | b
        s0 = s0 | tl.where(suit == 0, b, 0)
        s1 = s1 | tl.where(suit == 1, b, 0)
        s2 = s2 | tl.where(suit == 2, b, 0)
        s3 = s3 | tl.where(suit == 3, b, 0)

    # At most one suit can hold five of seven cards.
    fmask = tl.where(_at_least_five(s0), s0, zero)
    fmask = tl.where(_at_least_five(s1), s1, fmask)
    fmask = tl.where(_at_least_five(s2), s2, fmask)
    fmask = tl.where(_at_least_five(s3), s3, fmask)
    has_flush = fmask != 0

    one = zero + 1
    sf_high = tl.load(straight_ptr + fmask)
    st_high = tl.load(straight_ptr + m1)

    q = tl.load(high_ptr + m4)
    quads = (7 << 20) | (q << 16) | (tl.load(high_ptr + (m1 & ~(one << q))) << 12)

    t = tl.load(high_ptr + m3)
    rest_pairs = m2 & ~(one << t)
    full_house = (6 << 20) | (t << 16) | (tl.load(high_ptr + rest_pairs) << 12)
    trips = (3 << 20) | (t << 16) | ((tl.load(top5_ptr + (m1 & ~(one << t))) >> 12) << 8)

    p1 = tl.load(high_ptr + m2)
    p2 = tl.load(high_ptr + (m2 & ~(one << p1)))
    kick = tl.load(high_ptr + (m1 & ~(one << p1) & ~(one << p2)))
    two_pair = (2 << 20) | (p1 << 16) | (p2 << 12) | (kick << 8)
    pair = (1 << 20) | (p1 << 16) | ((tl.load(top5_ptr + (m1 & ~(one << p1))) >> 8) << 4)

    score = tl.load(top5_ptr + m1)
    score = tl.where(m2 != 0, pair, score)
    score = tl.where((m2 & (m2 - 1)) != 0, two_pair, score)  # two or more ranks paired
    score = tl.where(m3 != 0, trips, score)
    score = tl.where(st_high >= 0, (4 << 20) | (st_high << 16), score)
    score = tl.where(has_flush, (5 << 20) | tl.load(top5_ptr + fmask), score)
    score = tl.where((m3 != 0) & (rest_pairs != 0), full_house, score)
    score = tl.where(m4 != 0, quads, score)
    score = tl.where(sf_high >= 0, (8 << 20) | (sf_high << 16), score)
    tl.store(out_ptr + offs, score, mask=live)


def evaluate(cards: torch.Tensor, block: int = 256) -> torch.Tensor:
    """Same contract as ``eval7.evaluate``: ``[batch, 5..7]`` card ids -> int32 scores ``[batch]``. Pass uint8 ids for
    the least memory traffic; any integer type works, read as it is."""
    if cards.dim() != 2 or not 5 <= cards.shape[1] <= 7:
        raise ValueError(f"expected [batch, 5..7] card ids, got {tuple(cards.shape)}")
    if cards.dtype.is_floating_point or cards.dtype == torch.bool:
        raise TypeError(f"card ids must be integers, not {cards.dtype}")
    cards = cards.contiguous()
    n = cards.shape[0]
    out = torch.empty(n, dtype=torch.int32, device=cards.device)
    high_t, top5_t, straight_t = eval7.tables(str(cards.device))
    grid = (triton.cdiv(n, block),)
    _eval7_kernel[grid](cards, out, high_t, top5_t, straight_t, n, N=cards.shape[1], BLOCK=block)
    return out
