import torch

from pokerjev.engine.cards import Card
from pokerjev.hands.equity import EquityCalculatorGPU
from pokerjev.hands.montecarlo import equity_vs_random
from tests.conftest import cards


def test_known_preflop_equities():
    g = torch.Generator().manual_seed(0)
    # Against a random hand: AA 85.2%, 72o 34.6%. 4000 samples -> standard error under 0.8%.
    assert abs(equity_vs_random(cards("Ac Ad"), [], 4000, g) - 0.852) < 0.03
    assert abs(equity_vs_random(cards("7c 2d"), [], 4000, g) - 0.346) < 0.03


def test_nuts_on_the_river_never_lose():
    board = cards("Ts Js Qs 2d 3c")
    assert equity_vs_random(cards("As Ks"), board, 500, torch.Generator().manual_seed(1)) == 1.0


def test_monte_carlo_is_reproducible_with_a_seed():
    h, b = cards("Kh Qh"), cards("2h 7h Jc")
    assert equity_vs_random(h, b, 300, torch.Generator().manual_seed(5)) == equity_vs_random(
        h, b, 300, torch.Generator().manual_seed(5)
    )


def test_legacy_equity_feature_never_deals_a_card_twice():
    """The legacy feature sampled with replacement: ~13% of its simulations dealt some card twice."""
    calc = EquityCalculatorGPU(device=torch.device("cpu"))
    seen = []
    original = calc.gpu_evaluator.evaluate_hands_batch

    def spy(hole, board):
        seen.append(torch.cat([hole, board], dim=1))
        return original(hole, board)

    calc.gpu_evaluator.evaluate_hands_batch = spy
    torch.manual_seed(0)
    calc.calculate_postflop_equity_gpu([Card(*x) for x in cards("Kh Qh")], [Card(*x) for x in cards("2h 7h Jc")], 2000)
    mine, opp = seen  # [n, 7, 2] each: hole + full board
    every = torch.cat([mine, opp[:, :2]], dim=1)  # my 2 + board 5 + opponent 2 = 9 cards
    ids = every[..., 0] * 13 + every[..., 1]
    distinct = torch.tensor([len(set(row.tolist())) for row in ids])
    assert (distinct == 9).all()


def _feature(kicker_aware):
    calc = EquityCalculatorGPU(device=torch.device("cpu"), kicker_aware=kicker_aware)
    torch.manual_seed(0)
    return calc.calculate_postflop_equity_gpu(
        [Card(*x) for x in cards("Kh Qh")], [Card(*x) for x in cards("2h 7h Jc")], num_simulations=4000
    )


def test_equity_feature_agrees_with_monte_carlo_regression():
    """The original feature counted a win only on a higher hand category: KhQh on 2h7hJc read 43%, not 68%."""
    exact = equity_vs_random(cards("Kh Qh"), cards("2h 7h Jc"), 4000, torch.Generator().manual_seed(3))
    assert abs(_feature(kicker_aware=True) - exact) < 0.03
    assert _feature(kicker_aware=False) < exact - 0.15  # the original, kept for the legacy network
