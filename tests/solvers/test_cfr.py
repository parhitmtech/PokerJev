"""CFR+ and exploitability, checked against known game values and an independent brute-force best response."""

import itertools

import numpy as np
import pytest

from pokerjev.solvers.cfr import (
    CFRPlus,
    best_response_value,
    expected_value,
    exploitability,
    strategy_table,
    uniform_strategy,
)
from pokerjev.solvers.limit_games import kuhn, leduc

# ---------------------------------------------------------------------------------------------- Kuhn, by hand


def kuhn_ev_by_hand(p0, p1):
    """Player 0's expected value, written directly from Kuhn's rules (independent of the public tree).

    p0[card] = (P(bet at the start), P(call after check-bet)); p1[card] = (P(bet after a check), P(call a bet)).
    Cards 0 < 1 < 2.
    """
    ev = 0.0
    for c0, c1 in itertools.permutations(range(3), 2):
        win = 1 if c0 > c1 else -1
        bet0, call0 = p0[c0]
        bet1, call1 = p1[c1]
        after_check = (1 - bet1) * win + bet1 * (call0 * 2 * win + (1 - call0) * -1)
        after_bet = call1 * 2 * win + (1 - call1) * 1
        ev += ((1 - bet0) * after_check + bet0 * after_bet) / 6
    return ev


def to_tree(game, p0, p1):
    """The same strategies in the solver's per-node format."""
    s = uniform_strategy(game)
    for node in game.decision_nodes:
        table = s[node.index]
        for c in range(3):
            prob = {"": p0[c][0], "c": p1[c][0], "cr": p0[c][1], "r": p1[c][1]}[node.history]
            positive = "r" if node.history in ("", "c") else "c"
            for k, a in enumerate(node.actions):
                table[c, k] = prob if a == positive else 1 - prob
    return s


def brute_force_best_response(player, fixed):
    """Best pure response by enumerating all 2^6 pure strategies of ``player``."""
    best = -np.inf
    for bits in itertools.product([0.0, 1.0], repeat=6):
        mine = [(bits[2 * c], bits[2 * c + 1]) for c in range(3)]
        ev = kuhn_ev_by_hand(mine, fixed) if player == 0 else -kuhn_ev_by_hand(fixed, mine)
        best = max(best, ev)
    return best


@pytest.mark.parametrize("seed", range(5))
def test_best_response_matches_brute_force_on_random_kuhn_strategies(seed):
    rng = np.random.default_rng(seed)
    p0 = [tuple(rng.random(2)) for _ in range(3)]
    p1 = [tuple(rng.random(2)) for _ in range(3)]
    game = kuhn()
    s = to_tree(game, p0, p1)
    assert expected_value(game, s) == pytest.approx(kuhn_ev_by_hand(p0, p1))
    assert best_response_value(game, s, 0) == pytest.approx(brute_force_best_response(0, p1))
    assert best_response_value(game, s, 1) == pytest.approx(brute_force_best_response(1, p0))


def test_kuhn_converges_to_the_known_equilibrium():
    game = kuhn()
    solver = CFRPlus(game)
    solver.iterate(1000)
    avg = solver.average()
    assert expected_value(game, avg) == pytest.approx(-1 / 18, abs=1e-3)
    assert 0 <= exploitability(game, avg) < 2e-4

    t = strategy_table(game, avg)
    # The second player's strategy is unique: bluff J and call with Q one third of the time, never bluff with Q.
    assert t["P1:c"]["J"]["r"] == pytest.approx(1 / 3, abs=0.01)
    assert t["P1:r"]["Q"]["c"] == pytest.approx(1 / 3, abs=0.01)
    assert t["P1:c"]["Q"]["r"] < 0.01
    # The first player's equilibria are a one-parameter family: bet J with alpha in [0, 1/3], bet K with 3 alpha,
    # call with Q after check-bet with alpha + 1/3.
    alpha = t["P0:(root)"]["J"]["r"]
    assert 0 <= alpha <= 1 / 3 + 0.01
    assert t["P0:(root)"]["K"]["r"] == pytest.approx(3 * alpha, abs=0.02)
    assert t["P0:cr"]["Q"]["c"] == pytest.approx(alpha + 1 / 3, abs=0.02)


def test_exploitability_is_positive_away_from_equilibrium():
    for game in (kuhn(), leduc()):
        assert exploitability(game, uniform_strategy(game)) > 0.1


# ---------------------------------------------------------------------------------------------- Leduc


def test_leduc_tree_has_the_standard_936_information_sets():
    game = leduc()
    # Every (decision node, own card), minus those where the board card is the player's own card.
    possible = sum(game.n_cards - (node.board is not None) for node in game.decision_nodes)
    assert possible == 936


def test_leduc_showdown_rules():
    game = leduc()
    j, k = 0, 4  # a jack and a king (cards are rank * 2 + suit)
    sign = game.showdown_sign(board=1)  # the other jack is on the board
    assert sign[j, k] == 1  # the jack pairs the board
    assert sign[k, j] == -1
    assert game.showdown_sign(None)[j, k] == -1  # without a board, high card
    assert game.showdown_sign(None)[0, 1] == 0  # two jacks split


def test_leduc_converges_to_the_known_game_value():
    game = leduc()
    solver = CFRPlus(game)
    solver.iterate(500)
    avg = solver.average()
    assert expected_value(game, avg) == pytest.approx(-0.0856, abs=1e-3)  # published value of Leduc
    assert 0 <= exploitability(game, avg) < 2e-3
