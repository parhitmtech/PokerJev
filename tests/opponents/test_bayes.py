"""The Bayesian baseline: the mixture best response, the likelihood of a hand, and posterior recovery."""

import math

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.bayes import BayesOpponentModel, bayes_policy_fn
from pokerjev.opponents.train import evaluate_policies, evaluation_histories
from pokerjev.solvers.cfr import best_response_to_mixture, best_response_value, expected_value


def _mixture_value(game, choice, profiles, weights, player):
    """``player``'s expected value against the weighted mixture when it plays ``choice`` at its nodes."""
    t = weights.shape[0]
    mixed = [choice[i].unsqueeze(0).expand(t, -1, -1) if node.player == player else profiles[i]
             for i, node in enumerate(game.decision_nodes)]
    v = expected_value(game.batched(t), mixed)
    return float((weights * (v if player == 0 else -v)).sum())


def test_mixture_best_response_with_one_type_is_the_best_response():
    game = pop.game()
    prof = pop.profiles(pop.archetype_styles(["maniac", "nit"]))
    for player in (0, 1):
        for t in range(2):
            w = torch.tensor([1.0, 0.0], dtype=torch.float64)
            w = w if t == 0 else w.flip(0)
            choice = best_response_to_mixture(game.batched(2), prof, w, player)
            single = [p[t: t + 1] for p in prof]
            assert abs(_mixture_value(game, choice, prof, w, player) -
                       float(best_response_value(game.batched(1), single, player)[0])) < 1e-9


def test_mixture_best_response_beats_responding_to_either_type_alone():
    game = pop.game()
    prof = pop.profiles(pop.archetype_styles(["maniac", "calling-station"]))
    w = torch.tensor([0.5, 0.5], dtype=torch.float64)
    for player in (0, 1):
        mixture = _mixture_value(game, best_response_to_mixture(game.batched(2), prof, w, player), prof, w, player)
        for t in range(2):
            one_hot = torch.zeros(2, dtype=torch.float64)
            one_hot[t] = 1
            only_t = best_response_to_mixture(game.batched(2), prof, one_hot, player)
            assert mixture >= _mixture_value(game, only_t, prof, w, player) - 1e-12


def test_hand_likelihood_matches_a_direct_calculation():
    styles = pop.archetype_styles(["maniac", "nit", "equilibrium"])
    model = BayesOpponentModel(styles=styles)
    _, hands = evaluation_histories(pop.archetype_styles(["maniac"]), 60, "cpu", repeats=1, seed=4)
    ll = model.hand_log_likelihood(hands)
    game = pop.game()
    for g in range(60):
        seat = int(hands.learner_seat[g])
        opp = 1 - seat
        if bool(hands.showdown[g]):
            cards = [int(hands.cards[g, opp])]
        else:
            excluded = {int(hands.cards[g, seat])} | ({int(hands.board[g])} if bool(hands.board_dealt[g]) else set())
            cards = [c for c in range(game.n_cards) if c not in excluded]
        for t in range(3):
            total = 0.0
            for c in cards:
                p = 1.0
                for j in range(8):
                    if int(hands.actors[g, j]) == opp:
                        node = game.decision_nodes[int(hands.decisions[g, j])]
                        code = int(hands.actions[g, j])
                        slot = [{"f": 0, "c": 1, "r": 2}[a] for a in node.actions].index(code)
                        p *= float(model.profiles[node.index][t, c, slot])
                total += p / len(cards)
            assert math.isclose(float(ll[g, t]), math.log(max(total, 1e-300)), rel_tol=1e-9, abs_tol=1e-12)


def test_posterior_finds_a_grid_style_and_the_baseline_exploits_it():
    model = BayesOpponentModel()
    true = torch.tensor([[1.0, -1.5, 0.5, 0.1]], dtype=torch.float64)  # on the grid
    _, hands = evaluation_histories(true, 400, "cpu", repeats=1, seed=7)
    w = model.posterior(model.hand_log_likelihood(hands).sum(0))
    mean = (w[:, None] * model.styles).sum(0)
    assert abs(float(mean[0]) - 1.0) < 0.5 and abs(float(mean[1]) + 1.5) < 0.5  # aggression and looseness
    r = evaluate_policies(bayes_policy_fn(model, 20), true, [0, 20], "cpu", repeats=1)
    assert r["captured"][1][0] > 0.6


def test_a_flat_posterior_keeps_every_style_and_map_picks_the_centre_regression():
    """Keeping a fixed top-256 of a flat posterior (before any history) kept an arbitrary corner of the grid, and
    MAP's argmax picked the first grid point; both made the baseline look far weaker with little history."""
    model = BayesOpponentModel()
    flat = torch.full((model.styles.shape[0],), 1.0 / model.styles.shape[0], dtype=torch.float64)
    assert model.kept_styles(flat).shape[0] == model.styles.shape[0]
    centre = model.styles[model.map_index(flat)]
    assert torch.allclose(centre[:3], torch.zeros(3, dtype=torch.float64))
    peaked = torch.zeros_like(flat)
    peaked[[5, 9]] = torch.tensor([0.99995, 0.00005], dtype=torch.float64)
    assert model.kept_styles(peaked).tolist() == [5]  # 99.99% of the mass is in one style
