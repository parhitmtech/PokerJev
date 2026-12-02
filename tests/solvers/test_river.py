"""River subgames: the bet abstraction, the matrices, a game with a known closed-form solution, and convergence."""

import numpy as np
import pytest

from pokerjev.solvers.cfr import CFRPlus, best_response_value, expected_value, exploitability, strategy_table
from pokerjev.solvers.river import RiverGame

BOARD = ["Qh", "Jh", "Th", "2c", "3d"]


def polarized_toy(**kw):
    """Big blind holds a bluff-catcher (a pair of queens); the button holds the nuts (a royal flush) or air, equally
    likely. One bet size (pot), no raises."""
    return RiverGame(BOARD, pot=100, stack=100, ranges=({"Qc7d": 1.0}, {"AhKh": 1.0, "4c5c": 1.0}),
                     bet_fractions=(1.0,), allin=False, max_raises=1, **kw)


def test_polarized_river_matches_the_closed_form_solution():
    """With pot P and bet B, the bettor bluffs so that bluffs are B / (P + 2B) of its bets, and the caller calls
    P / (P + B) of the time. Here P = B = 100: bluff with air half the time, call half the time. Checking is the
    bluff-catcher's best opening, worth -25 chips (half the pot it put in, on average)."""
    game = polarized_toy()
    solver = CFRPlus(game)
    solver.iterate(500)
    avg = solver.average()
    t = strategy_table(game, avg)
    assert expected_value(game, avg) == pytest.approx(-25, abs=0.5)
    assert t["P0:(root)"]["Qc7d"]["c"] > 0.99
    assert t["P1:c"]["AhKh"]["b100"] > 0.99
    assert t["P1:c"]["5c4c"]["b100"] == pytest.approx(0.5, abs=0.02)
    assert t["P0:c-b100"]["Qc7d"]["c"] == pytest.approx(0.5, abs=0.02)
    assert 0 <= exploitability(game, avg) < 0.5


def test_bet_menu_and_raise_cap():
    game = RiverGame(BOARD, pot=100, stack=400)
    assert game.root.actions == ["c", "b50", "b100", "b400"]  # half pot, pot, all-in
    shove = game.root.children["b400"]
    assert shove.actions == ["f", "c"]  # nothing left to raise with
    raised = game.root.children["b50"].children["b100"]  # bet, raise: the cap of two is reached
    assert raised.actions == ["f", "c"]
    # Facing 50 into 100, the pot after calling is 200: raises add half of it, all of it, or the remaining 350.
    assert game.root.children["b50"].actions == ["f", "c", "b100", "b200", "b350"]


def test_hands_and_matrices():
    game = RiverGame(BOARD, pot=100, stack=400)
    assert game.n_cards == 1081  # C(47, 2)
    assert np.allclose(game.showdown, -game.showdown.T)
    i, j = game.index["AhKh"], game.index["AhKs"]  # share the ace of hearts
    assert game.weight[i, j] == 0
    assert game.weighted_showdown[i, game.index["Qc7d"]] > 0  # the royal flush beats a pair
    with pytest.raises(ValueError):
        RiverGame(BOARD, pot=100, stack=100, ranges=({"QhQc": 1.0}, None))  # Qh is on the board


def test_full_range_subgame_converges():
    game = RiverGame(["Ks", "9d", "5h", "2c", "2s"], pot=100, stack=400)
    solver = CFRPlus(game)
    solver.iterate(60)
    avg = solver.average()
    e = exploitability(game, avg)
    assert 0 <= e < 1.5  # chips, on a 100-chip pot: within 1.5% of the pot after 60 iterations
    # Values are zero-sum: what the best responders win can never be less than zero in total.
    assert best_response_value(game, avg, 0) + best_response_value(game, avg, 1) >= 0
