"""Batched 5-to-7-card hand evaluation from rank bitmasks and lookup tables, with no loop over 5-card subsets.

Cards are integer ids ``suit * 13 + rank`` (rank 0..12 = 2..A), the index ``Card.to_vector`` uses.

**Score.** One int32 per hand: ``category << 20 | k1 << 16 | k2 << 12 | k3 << 8 | k4 << 4 | k5``, where the
category is 0 (high card) .. 8 (straight flush) and k1..k5 are the ranks that decide ties, most significant first,
zero-padded. A higher score is a better hand and equal scores split. ``reference_score`` packs
``pokerjev.hands.reference.score`` the same way, and the tests require the two to be identical, not only
consistently ordered.

**Method.** For each hand, 13-bit masks of the ranks held at least once, twice, three and four times, and one mask
per suit. Every category then reduces to a few lookups in three 8192-entry tables indexed by a 13-bit mask:

* ``HIGH[m]``: the highest rank in ``m``;
* ``TOP5[m]``: the five highest ranks in ``m``, packed four bits each;
* ``STRAIGHT[m]``: the top card of the best straight in ``m`` (the wheel A-2-3-4-5 counts as 5-high), or -1.

A two-pair hand, for example, is ``p1 = HIGH[pairs]``, ``p2 = HIGH[pairs without p1]``, ``kicker = HIGH[all ranks
without p1, p2]``. Every hand is evaluated the same fixed way, with no branches, which is what makes it fit a GPU
and, in ``eval7_triton``, a single kernel.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence, Tuple

import torch

HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_SHIFT = 20


def card_id(suit: int, rank: int) -> int:
    return suit * 13 + rank


def ids_from_pairs(cards: Sequence[Tuple[int, int]]) -> list:
    return [card_id(s, r) for s, r in cards]


# ---------------------------------------------------------------------------------------------- tables


def _tables_py():
    high, top5, straight = [], [], []
    for m in range(1 << 13):
        ranks = [r for r in range(12, -1, -1) if m >> r & 1]
        high.append(ranks[0] if ranks else 0)
        packed = 0
        for r in (ranks + [0] * 5)[:5]:
            packed = packed << 4 | r
        top5.append(packed)
        best = -1
        for hi in range(12, 3, -1):  # 6-high (rank 4) .. ace-high (rank 12)
            if all(m >> (hi - k) & 1 for k in range(5)):
                best = hi
                break
        if best < 0 and all(m >> r & 1 for r in (12, 0, 1, 2, 3)):
            best = 3  # the wheel is 5-high
        straight.append(best)
    return high, top5, straight


@lru_cache(maxsize=None)
def tables(device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(HIGH, TOP5, STRAIGHT) as int32 tensors of 8192 entries on ``device``."""
    high, top5, straight = _tables_py()
    dev = torch.device(device)
    return tuple(torch.tensor(t, dtype=torch.int32, device=dev) for t in (high, top5, straight))


# ---------------------------------------------------------------------------------------------- evaluation


def evaluate(cards: torch.Tensor) -> torch.Tensor:
    """Scores of ``cards``: an integer tensor ``[batch, n]`` of distinct card ids per row, 5 <= n <= 7."""
    if cards.dim() != 2 or not 5 <= cards.shape[1] <= 7:
        raise ValueError(f"expected [batch, 5..7] card ids, got {tuple(cards.shape)}")
    device = cards.device
    high_t, top5_t, straight_t = tables(str(device))
    cards = cards.long()
    rank = cards % 13
    suit = cards // 13

    pow2 = torch.ones(13, dtype=torch.long, device=device) << torch.arange(13, device=device)
    rank_count = torch.nn.functional.one_hot(rank, 13).sum(1)  # [B, 13]
    m1 = ((rank_count >= 1) * pow2).sum(1)
    m2 = ((rank_count >= 2) * pow2).sum(1)
    m3 = ((rank_count >= 3) * pow2).sum(1)
    m4 = ((rank_count == 4) * pow2).sum(1)
    pairs = (rank_count >= 2).sum(1)

    suit_hot = torch.nn.functional.one_hot(suit, 4)  # [B, n, 4]
    suit_count = suit_hot.sum(1)  # [B, 4]
    suit_mask = (suit_hot * (1 << rank).unsqueeze(-1)).sum(1)  # [B, 4]; cards are distinct, so sum == OR
    flush_count, flush_suit = suit_count.max(1)
    has_flush = flush_count >= 5
    fmask = torch.where(has_flush, suit_mask.gather(1, flush_suit.unsqueeze(1)).squeeze(1), 0)

    def hi(m):
        return high_t[m].long()

    def bit(r):
        return torch.ones_like(r) << r

    sf_high = straight_t[fmask].long()
    st_high = straight_t[m1].long()

    q = hi(m4)
    quads = QUADS << 20 | q << 16 | hi(m1 & ~bit(q)) << 12

    t = hi(m3)
    rest_pairs = m2 & ~bit(t)
    full_house = FULL_HOUSE << 20 | t << 16 | hi(rest_pairs) << 12
    trips = TRIPS << 20 | t << 16 | (top5_t[m1 & ~bit(t)].long() >> 12) << 8

    p1 = hi(m2)
    p2 = hi(m2 & ~bit(p1))
    two_pair = TWO_PAIR << 20 | p1 << 16 | p2 << 12 | hi(m1 & ~bit(p1) & ~bit(p2)) << 8
    pair = PAIR << 20 | p1 << 16 | (top5_t[m1 & ~bit(p1)].long() >> 8) << 4

    score = top5_t[m1].long()  # high card (category 0)
    score = torch.where(pairs >= 1, pair, score)
    score = torch.where(pairs >= 2, two_pair, score)
    score = torch.where(m3 != 0, trips, score)
    score = torch.where(st_high >= 0, STRAIGHT << 20 | st_high << 16, score)
    score = torch.where(has_flush, FLUSH << 20 | top5_t[fmask].long(), score)
    score = torch.where((m3 != 0) & (rest_pairs != 0), full_house, score)
    score = torch.where(m4 != 0, quads, score)
    score = torch.where(sf_high >= 0, STRAIGHT_FLUSH << 20 | sf_high << 16, score)
    return score.int()


def category(score: torch.Tensor) -> torch.Tensor:
    return score >> CATEGORY_SHIFT


def evaluate_holdem(hole: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    """Scores for hole cards ``[batch, 2]`` on boards ``[batch, 5]`` (card ids)."""
    return evaluate(torch.cat([hole, board], dim=1))


def reference_score(cards: Sequence[Tuple[int, int]]) -> int:
    """``pokerjev.hands.reference.score`` packed like ``evaluate``, for exact comparison in tests."""
    from pokerjev.hands import reference

    t = reference.score(cards)
    packed = 0
    for r in (list(t[1:]) + [0] * 5)[:5]:
        packed = packed << 4 | r
    return t[0] << CATEGORY_SHIFT | packed
