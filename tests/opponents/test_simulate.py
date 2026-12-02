"""The batched Leduc simulator must play the game exactly: its average payoffs match exact expected values."""

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.simulate import MAX_ACTIONS, pack, play
from pokerjev.solvers.cfr import expected_value


def mixed_profile(learner, opponent, learner_seat):
    """The learner's tables at its seat's nodes and the opponent's elsewhere."""
    return [
        torch.where(torch.tensor(node.player == learner_seat), l_t, o_t)
        for node, l_t, o_t in zip(pop.game().decision_nodes, learner, opponent)
    ]


def test_average_payoff_matches_exact_expected_value():
    g = pop.game()
    styles = pop.archetype_styles(["calling-station", "maniac", "nit"])
    opp = pop.profiles(styles)
    eq = [torch.as_tensor(t).unsqueeze(0).expand(3, -1, -1) for t in pop.equilibrium()]
    exact = {seat: expected_value(g.batched(3), mixed_profile(eq, opp, seat)) for seat in (0, 1)}

    n = 60_000
    gen = torch.Generator().manual_seed(0)
    episode = torch.arange(3).repeat_interleave(2 * n)
    seat = torch.tensor([0, 1]).repeat_interleave(n).repeat(3)
    hands = play(g, pack([t[:1] for t in eq]), pack(opp), seat, episode, gen)

    for e in range(3):
        for s in (0, 1):
            mask = (hands.episode == e) & (hands.learner_seat == s)
            x = hands.payoff0[mask].double()
            mean, se = x.mean(), x.std() / mask.sum() ** 0.5
            assert abs(mean - exact[s][e]) < 4 * se, (e, s, float(mean), float(exact[s][e]), float(se))


def test_hand_records_are_consistent():
    g = pop.game()
    opp = pop.profiles(pop.sample_styles(4, torch.Generator().manual_seed(1)))
    episode = torch.arange(4).repeat_interleave(500)
    hands = play(g, pack(opp), pack(opp), torch.randint(0, 2, (2000,)), episode, torch.Generator().manual_seed(2))
    n_actions = (hands.actions >= 0).sum(1)
    assert torch.all(n_actions >= 2) and torch.all(n_actions <= MAX_ACTIONS)
    assert torch.all(hands.cards[:, 0] != hands.cards[:, 1])
    assert torch.all((hands.cards != hands.board.unsqueeze(1)).all(1))
    # A fold ends the hand, so folded hands never reach a showdown, and every showdown had no fold.
    folded = (hands.actions == 0).any(1)
    assert torch.all(folded == ~hands.showdown)
    # Zero-sum chips, at most the 13-chip maximum contribution.
    assert torch.all(hands.payoff0.abs() <= 13)
