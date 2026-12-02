"""A small, obviously-correct hand evaluator used as the test oracle.

It is deliberately written for clarity, not speed: every other evaluator in the project (the legacy CPU one, the
batched torch one, and later the Triton kernel) is checked against it.

Cards are (suit, rank) pairs with suit in 0..3 and rank in 0..12 (2..A), the same encoding as
``pokerjev.engine.cards.Card``.

A hand's strength is a tuple ``(category, kickers...)``; Python's tuple ordering then gives the poker ordering, so
``score(a) > score(b)`` means hand ``a`` wins.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable, Sequence, Tuple

HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)

CATEGORY_NAMES = (
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
)

Card = Tuple[int, int]
Score = Tuple[int, ...]


def _straight_high(ranks: Iterable[int]) -> int:
    """Highest card of a straight made by these five distinct ranks, or -1. The wheel (A-2-3-4-5) is 5-high (3)."""
    r = sorted(set(ranks))
    if len(r) != 5:
        return -1
    if r[4] - r[0] == 4:
        return r[4]
    if r == [0, 1, 2, 3, 12]:
        return 3
    return -1


def score5(cards: Sequence[Card]) -> Score:
    """Score exactly five cards."""
    assert len(cards) == 5
    ranks = [r for _, r in cards]
    flush = len({s for s, _ in cards}) == 1
    high = _straight_high(ranks)
    counts = Counter(ranks)
    # Ranks ordered by (count, rank), largest first: e.g. a full house KKK22 -> [K, 2].
    groups = sorted(counts, key=lambda r: (counts[r], r), reverse=True)
    shape = sorted(counts.values(), reverse=True)

    if flush and high >= 0:
        return (STRAIGHT_FLUSH, high)
    if shape == [4, 1]:
        return (QUADS, *groups)
    if shape == [3, 2]:
        return (FULL_HOUSE, *groups)
    if flush:
        return (FLUSH, *sorted(ranks, reverse=True))
    if high >= 0:
        return (STRAIGHT, high)
    if shape == [3, 1, 1]:
        return (TRIPS, *groups)
    if shape == [2, 2, 1]:
        return (TWO_PAIR, *groups)
    if shape == [2, 1, 1, 1]:
        return (PAIR, *groups)
    return (HIGH_CARD, *sorted(ranks, reverse=True))


def score(cards: Sequence[Card]) -> Score:
    """Score the best five-card hand among five to seven cards."""
    assert 5 <= len(cards) <= 7, len(cards)
    assert len(set(cards)) == len(cards), f"duplicate cards: {cards}"
    return max(score5(c) for c in combinations(cards, 5))


def category(cards: Sequence[Card]) -> int:
    return score(cards)[0]


def compare(a: Sequence[Card], b: Sequence[Card]) -> int:
    """+1 if hand a beats hand b, -1 if it loses, 0 for a split."""
    sa, sb = score(a), score(b)
    return (sa > sb) - (sa < sb)
