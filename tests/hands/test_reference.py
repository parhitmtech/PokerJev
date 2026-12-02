"""The reference evaluator is the oracle for every other evaluator, so it is checked against known facts."""

import random

from pokerlab.hands import reference as ref
from tests.conftest import cards

# Increasing strength; every adjacent pair is a strict win for the later hand.
LADDER = [
    "7c 5d 4h 3s 2c",  # 7-high
    "Ac Kd Qh Js 9c",  # A-high
    "2c 2d 5h 4s 3c",  # pair of 2s
    "Ac Ad Kh Qs Jc",  # pair of aces, best kickers
    "3c 3d 2h 2s 4c",  # two pair
    "Ac Ad Kh Ks Qc",  # aces up
    "2c 2d 2h 3s 4c",  # trips
    "5c 4d 3h 2s Ac",  # wheel: the LOWEST straight
    "6c 5d 4h 3s 2c",  # six-high straight beats the wheel
    "Ac Kd Qh Js Tc",  # broadway
    "7h 5h 4h 3h 2h",  # worst flush
    "2c 2d 2h 3s 3c",  # worst full house
    "Ac Ad Ah Ks Kc",  # aces full
    "2c 2d 2h 2s 3c",  # quads
    "5s 4s 3s 2s As",  # steel wheel: the lowest straight flush
    "6s 5s 4s 3s 2s",
    "As Ks Qs Js Ts",  # royal
]


def test_ladder_is_strictly_increasing():
    scores = [ref.score(cards(h)) for h in LADDER]
    for lo, hi, a, b in zip(LADDER, LADDER[1:], scores, scores[1:]):
        assert a < b, f"{lo} should lose to {hi}"


def test_best_five_of_seven_and_board_plays():
    board = cards("Ac Kd Qh Js Tc")
    # Both players play the broadway straight on the board: a split.
    assert ref.compare(cards("2c 3d") + board, cards("4h 5s") + board) == 0
    # A kicker matters only while it is in the best five.
    board = cards("Ah Ad 9c 8d 4s")
    assert ref.compare(cards("Kc 2d") + board, cards("Qc 3d") + board) == 1
    board = cards("Ah Ad Kc Kd Qs")
    assert ref.compare(cards("Jc 2d") + board, cards("Tc 3d") + board) == 0


def test_category_frequencies_match_exact_seven_card_odds():
    """Exact 7-card category counts out of C(52,7) = 133,784,560; a sample must be within 5 standard errors."""
    exact = {
        ref.HIGH_CARD: 23_294_460,
        ref.PAIR: 58_627_800,
        ref.TWO_PAIR: 31_433_400,
        ref.TRIPS: 6_461_620,
        ref.STRAIGHT: 6_180_020,
        ref.FLUSH: 4_047_644,
        ref.FULL_HOUSE: 3_473_184,
        ref.QUADS: 224_848,
        ref.STRAIGHT_FLUSH: 41_584,
    }
    total = 133_784_560
    deck = [(s, r) for s in range(4) for r in range(13)]
    rng = random.Random(7)
    n = 20_000
    counts = dict.fromkeys(exact, 0)
    for _ in range(n):
        counts[ref.category(rng.sample(deck, 7))] += 1
    for cat, k in exact.items():
        p = k / total
        se = (p * (1 - p) / n) ** 0.5
        assert abs(counts[cat] / n - p) < 5 * se + 1e-4, (ref.CATEGORY_NAMES[cat], counts[cat] / n, p)
