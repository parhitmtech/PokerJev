"""Rules of the heads-up engine. Tests marked 'regression' failed on the original engine."""

import random

import pytest

from pokerjev.agents.baselines import RandomAgent
from pokerjev.engine.cards import Action, Deck
from pokerjev.engine.game import PokerGame
from tests.conftest import stacked_deck


def new_game(**kw):
    return PokerGame(num_players=2, device="cpu", **kw)


def check_down(game):
    """Both players check or call until the hand ends. Returns (street, actor) for every action."""
    log = []
    while not game.is_hand_complete():
        log.append((game.betting_round, game.current_player))
        game.step(Action.CALL)
    return log


@pytest.mark.parametrize("dealer", [0, 1])
def test_heads_up_blinds_and_action_order_regression(dealer):
    """Dealer posts the small blind and acts first pre-flop; the big blind acts first on every later street.
    The original engine had the small blind act first on every street."""
    g = new_game()
    g.start_new_hand(dealer=dealer)
    sb, bb = dealer, 1 - dealer
    assert (g.sb_pos, g.bb_pos) == (sb, bb)
    assert g.players[sb].total_bet_this_hand == 5 and g.players[bb].total_bet_this_hand == 10
    log = check_down(g)
    assert log == [(0, sb), (0, bb), (1, bb), (1, sb), (2, bb), (2, sb), (3, bb), (3, sb)]


def test_no_betting_round_after_the_river_regression():
    """The original engine reopened betting a fifth time after the river (betting_round 4)."""
    g = new_game()
    g.start_new_hand(dealer=0)
    streets = {street for street, _ in check_down(g)}
    assert streets == {0, 1, 2, 3}
    assert len(g.community_cards) == 5


def test_fold_awards_pot_without_showdown():
    g = new_game()
    g.start_new_hand(dealer=0)
    g.step(Action.FOLD)  # small blind folds
    assert g.is_hand_complete()
    result = g.determine_winner()
    assert result["winners"] == [1] and result["hand_type"] == "Fold out"
    assert [p.stack for p in g.players] == [995, 1005]


def test_big_blind_may_check_its_option():
    g = new_game()
    g.start_new_hand(dealer=0)
    g.step(Action.CALL)  # SB completes
    assert g.current_player == 1 and not g.is_betting_round_complete()
    g.step(Action.CALL)  # BB checks
    assert g.betting_round == 1 and len(g.community_cards) == 3


def test_raise_cap_two_per_round():
    g = new_game()
    g.start_new_hand(dealer=0)
    g.step(Action.RAISE, 20)
    g.step(Action.RAISE, 20)
    assert Action.RAISE not in g.get_legal_actions(g.current_player)
    with pytest.raises(ValueError):
        g.step(Action.RAISE, 20)


def test_all_in_runs_out_the_board_regression():
    """Hands must never be compared on an incomplete board. The original trainers stopped the hand as soon as the
    player to act was all-in and evaluated the board as it was."""
    g = new_game()
    g.start_new_hand(dealer=0, deck=stacked_deck("As Ad", "Kc Kd", "2c 7h 9s 3d 4c"))
    g.step(Action.RAISE, 2000)  # SB shoves
    g.step(Action.CALL)  # BB calls all-in
    assert g.is_hand_complete() and len(g.community_cards) == 5
    result = g.determine_winner()
    assert result["winners"] == [0]
    assert [p.stack for p in g.players] == [2000, 0]


def test_wheel_loses_to_six_high_straight_at_showdown_regression():
    g = new_game()
    g.start_new_hand(dealer=0, deck=stacked_deck("Ad 9h", "6d 9s", "2c 3d 4h 5s Jc"))
    check_down(g)
    assert g.determine_winner()["winners"] == [1]


def test_split_pot_returns_each_contribution():
    g = new_game()
    g.start_new_hand(dealer=0, deck=stacked_deck("2c 3d", "4h 5s", "Ac Kd Qh Js Tc"))
    check_down(g)
    result = g.determine_winner()
    assert result["split"] and sorted(result["winners"]) == [0, 1]
    assert [p.stack for p in g.players] == [1000, 1000]


def test_unmatched_chips_go_back_to_the_bigger_stack():
    g = new_game()
    g.players[0].starting_stack = 300
    g.start_new_hand(dealer=0, deck=stacked_deck("As Ad", "Kc Kd", "2c 7h 9s 3d 4c"))
    g.step(Action.RAISE, 295)  # SB all-in for 300
    g.step(Action.RAISE, 600)  # BB re-raises beyond what SB can match
    assert g.is_hand_complete()
    g.determine_winner()
    # SB wins the 600 it could contest; BB's unmatched 600 comes back.
    assert [p.stack for p in g.players] == [600, 700]


def test_chips_are_conserved_over_many_random_hands():
    g = new_game()
    agents = [RandomAgent(), RandomAgent()]
    rng = random.Random(3)
    for hand in range(1500):
        for i, a in enumerate(agents):
            a.reset(hand * 2 + i)
        g.start_new_hand(dealer=hand % 2, deck=Deck(random.Random(rng.random())))
        steps = 0
        while not g.is_hand_complete():
            action, amount = agents[g.current_player].act(g, g.current_player)
            g.step(action, amount)
            steps += 1
            assert steps < 40
        g.determine_winner()
        assert sum(p.stack for p in g.players) == pytest.approx(2000)
        assert g.pot == 0
        if not any(p.is_folded for p in g.players):
            assert len(g.community_cards) == 5


def test_legacy_role_feature_is_one_for_the_small_blind():
    g = new_game()
    for dealer in (0, 1):
        g.start_new_hand(dealer=dealer)
        assert g.role(dealer) == 1 and g.role(1 - dealer) == 0


def test_small_blind_all_in_on_the_blind_runs_out_regression():
    """A small blind with 3 chips is all-in when it posts; the big blind owes nothing, so the board runs out.
    The original engine left the all-in small blind 'to act' with no legal actions, so the hand never ended."""
    g = new_game()
    g.players[0].starting_stack = 3
    g.start_new_hand(dealer=0, deck=stacked_deck("As Ad", "Kc Kd", "2c 7h 9s 3d 4c"))
    assert g.is_hand_complete() and len(g.community_cards) == 5
    g.determine_winner()
    assert [p.stack for p in g.players] == [6, 997]  # wins 3 from the big blind; the other 7 come back


def test_big_blind_all_in_for_less_than_the_small_blind():
    g = new_game()
    g.players[1].starting_stack = 3
    g.start_new_hand(dealer=0, deck=stacked_deck("Kc Kd", "As Ad", "2c 7h 9s 3d 4c"))
    assert g.current_bet == 5 and g.is_hand_complete()  # the small blind already covers the big blind's 3
    g.determine_winner()
    assert [p.stack for p in g.players] == [997, 6]


def test_short_big_blind_lets_the_small_blind_call_or_fold():
    g = new_game()
    g.players[1].starting_stack = 8
    g.start_new_hand(dealer=0, deck=stacked_deck("Kc Kd", "As Ad", "2c 7h 9s 3d 4c"))
    assert g.current_player == 0 and g.get_legal_actions(0) == [Action.FOLD, Action.CALL, Action.RAISE]
    g.step(Action.CALL)
    assert g.is_hand_complete() and len(g.community_cards) == 5
