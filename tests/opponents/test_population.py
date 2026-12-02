"""The opponent population: valid strategies, the right archetype behaviour, and batched best responses."""

import torch

from pokerjev.opponents import population as pop
from pokerjev.solvers.cfr import best_response_policy, best_response_value, expected_value, exploitability
from pokerjev.solvers.limit_games import FOLD, RAISE


def test_saved_equilibrium_is_an_equilibrium():
    g = pop.game()
    assert exploitability(g, pop.equilibrium()) < 1e-4  # chips per game
    assert abs(expected_value(g, pop.equilibrium()) - (-0.0856)) < 1e-3


def test_profiles_are_strategies_and_zero_style_is_the_equilibrium():
    styles = torch.cat([pop.archetype_styles(["equilibrium"]), pop.sample_styles(16, torch.Generator().manual_seed(0))])
    prof = pop.profiles(styles)
    for table in prof:
        assert torch.all(table >= 0)
        assert torch.allclose(table.sum(-1), torch.ones(()).double())
    for table, eq in zip(prof, pop.equilibrium()):
        assert torch.allclose(table[0], torch.as_tensor(eq), atol=1e-12)


def _mean_prob(styles, action):
    """Average probability of ``action`` over every node where it is legal, every card, per style."""
    prof = pop.profiles(styles)
    total, count = 0, 0
    for node, table in zip(pop.game().decision_nodes, prof):
        if action in node.actions:
            total = total + table[..., node.actions.index(action)].mean(-1)
            count += 1
    return total / count


def test_archetypes_behave_as_named():
    names = ["equilibrium", "calling-station", "maniac", "nit"]
    raise_p = dict(zip(names, _mean_prob(pop.archetype_styles(names), RAISE).tolist()))
    fold_p = dict(zip(names, _mean_prob(pop.archetype_styles(names), FOLD).tolist()))
    assert raise_p["maniac"] > raise_p["equilibrium"] > raise_p["calling-station"]
    assert fold_p["nit"] > fold_p["equilibrium"] > fold_p["calling-station"]


def test_every_archetype_but_the_equilibrium_is_exploitable():
    names = list(pop.ARCHETYPES)
    ex = exploitability(pop.game().batched(len(names)), pop.profiles(pop.archetype_styles(names)))
    by_name = dict(zip(names, ex.tolist()))
    assert by_name["equilibrium"] < 1e-4
    for name in names[1:]:
        assert by_name[name] > 0.3, name


def test_batched_best_response_matches_one_at_a_time():
    styles = pop.sample_styles(5, torch.Generator().manual_seed(3))
    prof = pop.profiles(styles)
    bg = pop.game().batched(5)
    for player in (0, 1):
        batched = best_response_value(bg, prof, player)
        policy, _ = best_response_policy(bg, prof, player)
        played = expected_value(bg, policy)
        for k in range(5):
            single = [t[k].numpy() for t in prof]
            assert abs(float(batched[k]) - best_response_value(pop.game(), single, player)) < 1e-9
            # Playing the best-response policy earns the best-response value.
            assert abs(float(played[k] if player == 0 else -played[k]) - float(batched[k])) < 1e-9
