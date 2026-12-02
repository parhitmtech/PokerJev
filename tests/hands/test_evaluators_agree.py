"""The legacy CPU evaluator and the batched torch evaluator must order hands exactly as the reference does."""

import random

import torch

from pokerlab.engine.cards import Card
from pokerlab.hands import reference as ref
from pokerlab.hands.evaluator import HandEvaluator
from pokerlab.hands.evaluator_torch import HandEvaluatorGPU
from pokerlab.hands.montecarlo import strength_key
from tests.conftest import cards

DECK = [(s, r) for s in range(4) for r in range(13)]


def random_showdowns(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        c = rng.sample(DECK, 9)
        out.append((c[:2], c[2:4], c[4:]))
    return out


def torch_keys(holes, boards):
    ev = HandEvaluatorGPU(device=torch.device("cpu"))
    return strength_key(*ev.evaluate_hands_batch(torch.tensor(holes), torch.tensor(boards)))


def legacy(hole, board):
    return HandEvaluator.evaluate_hand([Card(*x) for x in hole], [Card(*x) for x in board])


def sign(x):
    return (x > 0) - (x < 0)


def test_torch_evaluator_matches_reference_on_random_showdowns():
    games = random_showdowns(4000, seed=11)
    ka = torch_keys([g[0] for g in games], [g[2] for g in games])
    kb = torch_keys([g[1] for g in games], [g[2] for g in games])
    for i, (a, b, board) in enumerate(games):
        assert sign(int(ka[i]) - int(kb[i])) == ref.compare(a + board, b + board), (a, b, board)


def test_torch_category_matches_reference():
    games = random_showdowns(2000, seed=12)
    ev = HandEvaluatorGPU(device=torch.device("cpu"))
    ranks, _ = ev.evaluate_hands_batch(torch.tensor([g[0] for g in games]), torch.tensor([g[2] for g in games]))
    for r, (a, _, board) in zip(ranks.tolist(), games):
        # The torch evaluator splits royal flush (9) out of straight flush (8).
        assert min(r, 8) == ref.category(a + board)


def test_legacy_cpu_evaluator_matches_reference():
    for a, b, board in random_showdowns(1500, seed=13):
        ea, eb = legacy(a, board), legacy(b, board)
        assert sign((ea > eb) - (ea < eb)) == ref.compare(a + board, b + board), (a, b, board)


def test_wheel_loses_to_six_high_straight_regression():
    """Both original evaluators ranked A-2-3-4-5 above 2-3-4-5-6 (they compared the ace)."""
    board = cards("2c 3d 4h 5s Jc")
    wheel, six = cards("Ad 9h"), cards("6d 9s")
    assert ref.compare(wheel + board, six + board) == -1
    k = torch_keys([wheel, six], [board, board])
    assert int(k[0]) < int(k[1])
    assert legacy(wheel, board) < legacy(six, board)


def test_steel_wheel_is_not_a_royal_flush_regression():
    """The legacy CPU evaluator called A-2-3-4-5 suited a royal flush."""
    assert legacy(cards("As 2s"), cards("3s 4s 5s Kd Qc"))[0] == HandEvaluator.STRAIGHT_FLUSH
