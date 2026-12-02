"""eval7 must give exactly the reference score (category and every kicker), not only the same ordering."""

import random

import pytest
import torch

from pokerjev.hands import eval7
from pokerjev.hands import reference as ref
from tests.conftest import cards

DECK = [(s, r) for s in range(4) for r in range(13)]


def ev(hands):
    return eval7.evaluate(torch.tensor([eval7.ids_from_pairs(h) for h in hands])).tolist()


@pytest.mark.parametrize("n", [5, 6, 7])
def test_matches_reference_exactly_on_random_hands(n):
    rng = random.Random(n)
    hands = [rng.sample(DECK, n) for _ in range(5000)]
    for got, h in zip(ev(hands), hands):
        assert got == eval7.reference_score(h), h


EDGE_CASES = [
    "Ah 2c 3d 4s 5h Kd Qc",  # wheel
    "Ah 2c 3d 4s 5h 6d Kc",  # six-high straight, not the wheel
    "As 2s 3s 4s 5s Kd Qc",  # steel wheel
    "Ts Js Qs Ks As 9s 8s",  # seven suited: royal flush
    "9s Ts Js Qs Ks 8d 7c",  # straight flush with a longer plain straight under it
    "2s 7s 9s Js Ks Qd Tc",  # flush and a straight: the flush wins
    "Ac Ad Kc Kd Qc Qd 2s",  # three pairs: kicker is the third pair's rank
    "Ac Ad Ah Kc Kd Kh 2s",  # two sets of trips: full house aces over kings
    "Ac Ad Ah As Kc Kd Kh",  # quads with trips: the kicker is a king
    "2c 2d 2h 2s 3c 4d 5h",  # quads of 2s with a straight on board
    "Ac Ad Ah Kc Kd Qc Qd",  # trips and two pairs: aces full of kings
    "7c 7d 7h Ac Kd 2s 3s",  # trips with two kickers
    "Ac Kc 9d 7h 5s 3c 2d",  # high card, best five
]


@pytest.mark.parametrize("hand", EDGE_CASES)
def test_edge_cases(hand):
    h = cards(hand)
    assert ev([h])[0] == eval7.reference_score(h)


def test_category_frequencies_on_a_large_sample():
    """Exact 7-card category probabilities; 200k hands, every category within 5 standard errors."""
    exact = [23_294_460, 58_627_800, 31_433_400, 6_461_620, 6_180_020, 4_047_644, 3_473_184, 224_848, 41_584]
    total = 133_784_560
    g = torch.Generator().manual_seed(0)
    n = 200_000
    hands = torch.rand(n, 52, generator=g).argsort(dim=1)[:, :7]
    counts = torch.bincount(eval7.category(eval7.evaluate(hands)), minlength=9).tolist()
    for cat, k in enumerate(exact):
        p = k / total
        se = (p * (1 - p) / n) ** 0.5
        assert abs(counts[cat] / n - p) < 5 * se + 1e-5, (ref.CATEGORY_NAMES[cat], counts[cat] / n, p)


def test_holdem_wrapper_and_shapes():
    hole = torch.tensor([eval7.ids_from_pairs(cards("As Ks"))])
    board = torch.tensor([eval7.ids_from_pairs(cards("Qs Js Ts 2d 3c"))])
    assert eval7.category(eval7.evaluate_holdem(hole, board)).item() == eval7.STRAIGHT_FLUSH
    with pytest.raises(ValueError):
        eval7.evaluate(torch.zeros(3, 4, dtype=torch.long))
