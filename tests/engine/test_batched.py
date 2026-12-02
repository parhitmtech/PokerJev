"""Differential test: the batched engine must reproduce PokerGame exactly, action by action.

Thousands of hands are played with random legal actions (including raises far larger than the stacks) on both
engines from the same decks; after every action the whole observable state must agree, and so must the profits.
"""

import random

import pytest
import torch

from pokerjev.engine.batched import CALL, FOLD, RAISE, BatchedHoldem
from pokerjev.engine.cards import Action, Card, Deck
from pokerjev.engine.game import PokerGame

AMOUNTS = [0, 5, 10, 37, 100, 300, 995, 5000]


def deck_from_ids(order):
    d = Deck(random.Random(0))
    d.cards = [Card(i // 13, i % 13) for i in reversed(order)]  # deal_card pops from the end
    return d


def scalar_state(g: PokerGame):
    return {
        "street": g.betting_round,
        "to_act": g.current_player if not g.is_hand_complete() else None,
        "stack": [p.stack for p in g.players],
        "bet": [p.current_bet for p in g.players],
        "contrib": [p.total_bet_this_hand for p in g.players],
        "folded": [p.is_folded for p in g.players],
        "allin": [p.is_all_in for p in g.players],
        "raises": g.raises_this_round if not g.is_hand_complete() else None,
        "legal": [a in g.get_legal_actions(g.current_player) for a in (Action.FOLD, Action.CALL, Action.RAISE)]
        if not g.is_hand_complete() else [False, False, False],
        "board": len(g.community_cards) if not g.is_hand_complete() else None,
    }


def batched_state(b: BatchedHoldem, i: int):
    done = bool(b.done[i])
    return {
        "street": int(b.street[i]),
        "to_act": None if done else int(b.to_act[i]),
        "stack": b.stack[i].tolist(),
        "bet": b.bet[i].tolist(),
        "contrib": b.contrib[i].tolist(),
        "folded": b.folded[i].tolist(),
        "allin": b.allin[i].tolist(),
        "raises": None if done else int(b.raises[i]),
        "legal": b.legal()[i].tolist(),
        "board": None if done else int(b.board_cards_visible()[i]),
    }


@pytest.mark.parametrize("seed,unequal_stacks", [(0, False), (1, False), (2, True), (3, True)])
def test_batched_engine_matches_pokergame_action_by_action(seed, unequal_stacks):
    n = 1000
    g = torch.Generator().manual_seed(seed)
    decks = torch.rand(n, 52, generator=g).argsort(dim=1)
    dealer = torch.randint(0, 2, (n,), generator=g)
    # Skew some hands toward short pots and others toward all-ins.
    fold_bias = torch.rand(n, generator=g)
    # Unequal stacks (some shorter than the big blind) exercise returned chips and all-in blinds.
    stacks = torch.randint(3, 1500, (n, 2), generator=g) if unequal_stacks else torch.full((n, 2), 1000)

    batch = BatchedHoldem(n).reset(decks, dealer, stacks)
    games = []
    for i in range(n):
        pg = PokerGame(num_players=2, device="cpu")
        for seat in (0, 1):
            pg.players[seat].starting_stack = int(stacks[i, seat])
        pg.start_new_hand(dealer=int(dealer[i]), deck=deck_from_ids(decks[i].tolist()))
        games.append(pg)

    rng = random.Random(seed)
    for step in range(60):
        for i in range(n):
            assert scalar_state(games[i]) == batched_state(batch, i), f"hand {i}, before action {step}"
        if bool(batch.done.all()):
            break
        legal = batch.legal()
        actions, amounts = [], []
        for i in range(n):
            choices = [a for a in (FOLD, CALL, RAISE) if legal[i, a]]
            if not choices:
                actions.append(CALL)
                amounts.append(0)
                continue
            if FOLD in choices and rng.random() > fold_bias[i] * 0.5 + 0.1:
                choices = [c for c in choices if c != FOLD] or choices
            a = rng.choice(choices)
            amt = rng.choice(AMOUNTS)
            actions.append(a)
            amounts.append(amt)
            games[i].step(Action(a), amt)
        batch.step(torch.tensor(actions), torch.tensor(amounts))
    else:
        pytest.fail("hands did not finish")

    profits = batch.profits()
    for i in range(n):
        result = games[i].determine_winner()
        expected = [p.stack - p.starting_stack for p in games[i].players]
        assert profits[i].tolist() == pytest.approx(expected), (i, result)
        assert profits[i].sum().item() == pytest.approx(0)


def test_illegal_action_is_rejected():
    b = BatchedHoldem(2).reset(torch.stack([torch.arange(52)] * 2))
    b.step(torch.tensor([RAISE, RAISE]), torch.tensor([10, 10]))
    b.step(torch.tensor([RAISE, RAISE]), torch.tensor([10, 10]))
    with pytest.raises(ValueError):
        b.step(torch.tensor([RAISE, CALL]), torch.tensor([10, 0]))


def test_payouts_require_finished_hands():
    b = BatchedHoldem(1).reset(torch.arange(52).unsqueeze(0))
    with pytest.raises(RuntimeError):
        b.payouts()
