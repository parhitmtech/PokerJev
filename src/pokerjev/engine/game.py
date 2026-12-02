"""No-limit hold'em game engine (heads-up is the supported and tested case).

Game variant, as in the original project: blinds 5/10, 1000-chip stacks reset every hand, at most two raises per
betting round, and a raise of ``raise_amount`` chips on top of the call (no minimum-raise rule).

Changes from the original engine (each one has a regression test in ``tests/engine``):

* Heads-up seating follows the rules: the dealer posts the small blind and acts first pre-flop; the big blind acts
  first on every later street. The original had the small blind act first on every street.
* No phantom betting round after the river. The original dealt no card but reopened betting a fifth time.
* When betting is closed (all-in), the remaining board is dealt before showdown, so hands are never compared on an
  incomplete board.
* The pot is split by contribution layers, so a stack that cannot be matched is returned (side pots).
* Showdowns use ``pokerjev.hands.reference``, which ranks the wheel (A-2-3-4-5) correctly.

``step()`` drives a hand: it applies the current player's action, then moves to the next player, the next street,
or the showdown. The lower-level methods (``apply_action``, ``advance_to_next_betting_round``, ...) are kept for the
legacy trainers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from pokerjev.engine.cards import Action, Deck, Player
from pokerjev.hands import reference
from pokerjev.hands.strength import HandStrengthEvaluator


class PokerGame:
    def __init__(
        self,
        num_players: int = 2,
        small_blind: int = 5,
        big_blind: int = 10,
        device=None,
        starting_stack: int = 1000,
        max_raises_per_round: int = 2,
    ):
        self.num_players = num_players
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.starting_stack = starting_stack
        self.max_raises_per_round = max_raises_per_round
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.players = [Player(i, stack=starting_stack) for i in range(num_players)]

        self.deck = Deck()
        self.community_cards = []
        self.pot = 0
        self.current_player = 0
        self.dealer_position = 0
        self.betting_round = 0  # 0 pre-flop, 1 flop, 2 turn, 3 river, 4 showdown / hand over
        self.current_bet = 0
        self.last_raise_amount = 0

        self.betting_history = []
        self.players_acted = set()
        self.raises_this_round = 0

        self.strength_evaluator = HandStrengthEvaluator()
        self._equity_calculator = None  # created on first use: it allocates tensors on self.device

    # ------------------------------------------------------------------ seating

    @property
    def sb_pos(self) -> int:
        if self.num_players == 2:
            return self.dealer_position
        return (self.dealer_position + 1) % self.num_players

    @property
    def bb_pos(self) -> int:
        if self.num_players == 2:
            return (self.dealer_position + 1) % 2
        return (self.dealer_position + 2) % self.num_players

    def role(self, player_id: int) -> int:
        """Seat role as the legacy networks saw it: 1 for the small blind, 0 for the big blind.

        The original engine never rotated the dealer, so player 1 was always the small blind and the networks were
        trained with ``position = player_id``. Encoding the role keeps that meaning when seats rotate.
        """
        return 1 if player_id == self.sb_pos else 0

    # ------------------------------------------------------------------ hand setup

    def start_new_hand(self, dealer: Optional[int] = None, deck: Optional[Deck] = None):
        """Reset stacks and state and deal a new hand. ``dealer`` and ``deck`` make a hand reproducible."""
        if dealer is not None:
            self.dealer_position = dealer % self.num_players
        for player in self.players:
            player.reset_for_new_hand()
            player.stack = player.starting_stack

        self.deck = deck if deck is not None else Deck()
        self.community_cards = []
        self.pot = 0
        self.betting_round = 0
        self.current_bet = self.big_blind
        self.last_raise_amount = self.big_blind
        self.betting_history = []
        self.players_acted = set()
        self.raises_this_round = 0

        self.post_blinds()
        # The bet to match is what was actually posted: a big blind all-in for less than the blind sets a lower bar.
        self.current_bet = max(p.current_bet for p in self.players)
        self.deal_hole_cards()
        if self.num_players == 2:
            self.current_player = self.sb_pos
        else:
            self.current_player = (self.dealer_position + 3) % self.num_players

        # A blind can put a short stack all-in. Then nobody acts unless the one player left who can act still owes
        # chips (calls or folds); otherwise the board runs out. (Before, an all-in small blind was left "to act"
        # with no legal actions, and the hand could never finish.)
        can_act = self._can_act()
        if len(can_act) < self.num_players:
            if len(can_act) == 1 and self.current_bet > can_act[0].current_bet:
                self.current_player = can_act[0].player_id
            elif len(can_act) <= 1:
                self.run_out_board()

    def post_blinds(self):
        for pos, amount, name in ((self.sb_pos, self.small_blind, "Small Blind"), (self.bb_pos, self.big_blind, "Big Blind")):
            player = self.players[pos]
            paid = min(amount, player.stack)
            player.current_bet = paid
            player.total_bet_this_hand += paid
            player.stack -= paid
            self.pot += paid
            if player.stack == 0:
                player.is_all_in = True
            self.betting_history.append({"player": pos, "action": name, "amount": paid, "betting_round": 0})

    def deal_hole_cards(self):
        for _ in range(2):
            for i in range(self.num_players):
                player = self.players[(self.dealer_position + 1 + i) % self.num_players]
                player.hole_cards.append(self.deck.deal_card())

    # ------------------------------------------------------------------ actions

    def get_legal_actions(self, player_id: int) -> List[Action]:
        player = self.players[player_id]
        if player.is_folded or player.is_all_in or self.is_hand_complete():
            return []
        legal = [Action.FOLD, Action.CALL]
        call_amount = self.current_bet - player.current_bet
        if self.raises_this_round < self.max_raises_per_round and player.stack > call_amount:
            legal.append(Action.RAISE)
        return legal

    def apply_action(self, player_id: int, action: Action, raise_amount: int = 0) -> str:
        """Apply an action without moving the turn. Prefer ``step()``, which also advances the hand."""
        player = self.players[player_id]

        if action == Action.FOLD:
            player.is_folded = True
            action_name = "Fold"
        else:
            call_amount = min(self.current_bet - player.current_bet, player.stack)
            self._put_in(player, call_amount)
            if action == Action.CALL:
                action_name = "Check" if call_amount == 0 else f"Call ${call_amount}"
            elif action == Action.RAISE:
                actual_raise = min(max(int(raise_amount), 0), player.stack)
                self._put_in(player, actual_raise)
                self.last_raise_amount = actual_raise
                self.current_bet = max(self.current_bet, player.current_bet)
                self.raises_this_round += 1
                action_name = (
                    f"Raise ${actual_raise}" if call_amount == 0
                    else f"Raise ${actual_raise} (total bet ${player.current_bet})"
                )
            else:
                raise ValueError(f"unknown action {action!r}")
            if player.stack == 0:
                player.is_all_in = True

        self.betting_history.append(
            {"player": player_id, "action": action_name, "amount": player.current_bet, "betting_round": self.betting_round}
        )
        self.players_acted.add(player_id)
        return action_name

    def _put_in(self, player: Player, amount: int):
        player.stack -= amount
        player.current_bet += amount
        player.total_bet_this_hand += amount
        self.pot += amount

    def step(self, action: Action, raise_amount: int = 0) -> str:
        """The current player takes ``action``; the hand then moves to whoever acts next (or ends)."""
        player_id = self.current_player
        if action not in self.get_legal_actions(player_id):
            raise ValueError(f"{action} is not legal for player {player_id}: {self.get_legal_actions(player_id)}")
        name = self.apply_action(player_id, action, raise_amount)
        self._progress(after=player_id)
        return name

    def _active(self) -> List[Player]:
        return [p for p in self.players if not p.is_folded]

    def _can_act(self) -> List[Player]:
        return [p for p in self._active() if not p.is_all_in]

    def _progress(self, after: int):
        if len(self._active()) <= 1:
            self.betting_round = 4
            return
        if not self.is_betting_round_complete():
            self.current_player = self._next_to_act(after)
            return
        if len(self._can_act()) <= 1:
            self.run_out_board()
            return
        self.advance_to_next_betting_round()

    def _next_to_act(self, after: int) -> int:
        for i in range(1, self.num_players + 1):
            p = self.players[(after + i) % self.num_players]
            if not p.is_folded and not p.is_all_in:
                return p.player_id
        return after

    # ------------------------------------------------------------------ streets

    def is_betting_round_complete(self) -> bool:
        active = self._active()
        if len(active) <= 1:
            return True
        for player in active:
            if player.is_all_in:
                continue
            if player.player_id not in self.players_acted or player.current_bet != self.current_bet:
                return False
        return True

    def advance_to_next_betting_round(self, verbose: bool = False):
        """Deal the next street and reset betting. After the river this ends the hand (no fifth betting round)."""
        for player in self.players:
            player.current_bet = 0
        self.current_bet = 0
        self.last_raise_amount = self.big_blind
        self.players_acted = set()
        self.raises_this_round = 0

        if self.betting_round >= 3:
            self.betting_round = 4
            return

        self._deal_street()
        if verbose:
            print(f"\n {['FLOP', 'TURN', 'RIVER'][self.betting_round - 1]}: {self.community_cards}")

        # Post-flop the first active player after the dealer acts first (heads-up: the big blind).
        self.current_player = self._next_to_act(self.dealer_position)
        if len(self._can_act()) <= 1:
            self.run_out_board()

    def _deal_street(self):
        if self.betting_round == 0:
            self.community_cards.extend(self.deck.deal_card() for _ in range(3))
        elif self.betting_round in (1, 2):
            self.community_cards.append(self.deck.deal_card())
        self.betting_round += 1

    def run_out_board(self):
        """Betting is closed: deal the remaining streets and go to showdown."""
        while len(self.community_cards) < 5:
            if len(self.community_cards) == 0:
                self.community_cards.extend(self.deck.deal_card() for _ in range(3))
            else:
                self.community_cards.append(self.deck.deal_card())
        self.betting_round = 4

    def is_hand_complete(self) -> bool:
        return len(self._active()) <= 1 or self.betting_round >= 4

    # ------------------------------------------------------------------ showdown

    def determine_winner(self) -> Dict:
        """Award the pot. Returns winners, pot, the winning hand's name, whether it was split, and each payout."""
        active = self._active()
        pot = self.pot
        payouts = {p.player_id: 0.0 for p in self.players}

        if len(active) == 1:
            winner = active[0]
            payouts[winner.player_id] = float(pot)
            winner.stack += pot
            self.pot = 0
            return {"winners": [winner.player_id], "pot": pot, "hand_type": "Fold out", "split": False, "payouts": payouts}

        self.run_out_board()
        board = [(c.suit, c.rank) for c in self.community_cards]
        scores = {p.player_id: reference.score([(c.suit, c.rank) for c in p.hole_cards] + board) for p in active}

        # Split the pot in layers of contribution; each layer goes to the best hand among those who paid into it.
        # A layer only one player paid into (an unmatched bet) goes back to that player.
        contrib = {p.player_id: p.total_bet_this_hand for p in self.players}
        levels = sorted({contrib[p.player_id] for p in active})
        prev = 0
        main_winners: List[int] = []
        for level in levels:
            layer = sum(min(c, level) - min(c, prev) for c in contrib.values())
            eligible = [p.player_id for p in active if contrib[p.player_id] >= level]
            best = max(scores[i] for i in eligible)
            layer_winners = [i for i in eligible if scores[i] == best]
            for i in layer_winners:
                payouts[i] += layer / len(layer_winners)
            if prev == 0:
                main_winners = layer_winners
            prev = level
        # Chips folded players put in above every active player's level are dead money for the last layer's winners.
        dead = sum(max(c - prev, 0) for c in contrib.values())
        if dead:
            for i in layer_winners:
                payouts[i] += dead / len(layer_winners)

        for i, amount in payouts.items():
            self.players[i].stack += amount
        self.pot = 0
        best_score = scores[main_winners[0]]
        return {
            "winners": main_winners,
            "pot": pot,
            "hand_type": reference.CATEGORY_NAMES[best_score[0]],
            "split": len(main_winners) > 1,
            "payouts": payouts,
        }

    # ------------------------------------------------------------------ features (legacy network inputs)

    def get_hand_tier(self, player_id: int) -> Tuple[str, Dict]:
        player = self.players[player_id]
        return self.strength_evaluator.get_combined_tier(player.hole_cards, self.community_cards)

    @property
    def equity_calculator(self):
        if self._equity_calculator is None:
            from pokerjev.hands.equity import EquityCalculatorGPU

            self._equity_calculator = EquityCalculatorGPU(device=self.device)
        return self._equity_calculator

    def get_equity(self, player_id: int) -> float:
        player = self.players[player_id]
        return self.equity_calculator.calculate_equity(player.hole_cards, self.community_cards)

    def get_game_state(self, player_id: int) -> Dict:
        """The legacy networks' inputs, from ``player_id``'s point of view."""
        player = self.players[player_id]

        hole = np.zeros(52)
        for card in player.hole_cards:
            hole += card.to_vector()
        board = np.zeros(52)
        for card in self.community_cards:
            board += card.to_vector()

        pot_features = np.array(
            [
                self.pot / 1000.0,
                player.stack / 1000.0,
                self.current_bet / 100.0,
                len(self.community_cards) / 5.0,
                self.get_equity(player_id),
            ]
        )
        return {
            "hole_cards": torch.FloatTensor(hole),
            "community_cards": torch.FloatTensor(board),
            "betting_history": torch.FloatTensor(self.get_betting_features()),
            "position": torch.LongTensor([self.role(player_id)]),
            "pot_stack_info": torch.FloatTensor(pot_features),
            "legal_actions": self.get_legal_actions(player_id),
        }

    def get_betting_features(self) -> np.ndarray:
        """Last 20 actions, 5 numbers each: (seat role, action code, amount/100, street, 1). As in the original."""
        features = np.zeros(100)
        for i, a in enumerate(self.betting_history[-20:]):
            name = str(a["action"])
            code = 0 if "Fold" in name else (1 if ("Call" in name or "Check" in name) else 2)
            features[i * 5: i * 5 + 5] = (self.role(a["player"]), code, a["amount"] / 100.0, a["betting_round"], 1.0)
        return features
