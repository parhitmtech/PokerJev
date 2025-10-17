import torch
from Game_data_structures import Action, Card, Deck, Player
from Hand_Evaluator import HandEvaluator
from Hand_Strength_Evaluator import HandStrengthEvaluator
from Equity_Calculator import EquityCalculator
from typing import List, Dict, Tuple
import numpy as np

class PokerGame:
    def __init__(self, num_players: int = 2, small_blind: int = 5, big_blind: int = 10):
        self.num_players = num_players
        self.small_blind = small_blind
        self.big_blind = big_blind

        # Initialize players
        self.players = [Player(i, stack=1000) for i in range(num_players)]

        # Game state
        self.deck = Deck()
        self.community_cards = []
        self.pot = 0
        self.current_player = 0
        self.dealer_position = 0
        self.betting_round = 0  # 0=preflop, 1=flop, 2=turn, 3=river
        self.current_bet = 0
        self.last_raise_amount = 0

        # Track betting action
        self.betting_history = []
        self.players_acted = set()
        self.raises_this_round = 0  # Track raises per betting round
        self.hand_evaluator = HandEvaluator()
        self.strength_evaluator = HandStrengthEvaluator()
        self.equity_calculator = EquityCalculator()

    def start_new_hand(self):
        """Initialize a new hand"""
        # Reset players
        for player in self.players:
            player.reset_for_new_hand()

        # Reset game state
        self.deck = Deck()
        self.community_cards = []
        self.pot = 0
        self.betting_round = 0
        self.current_bet = self.big_blind
        self.betting_history = []
        self.players_acted = set()
        self.raises_this_round = 0

        # Post blinds
        self.post_blinds()

        # Deal hole cards
        self.deal_hole_cards()

        # Set first player to act (after big blind)
        self.current_player = (self.dealer_position + 3) % self.num_players

    def post_blinds(self):
        """Post small and big blinds"""
        sb_pos = (self.dealer_position + 1) % self.num_players
        bb_pos = (self.dealer_position + 2) % self.num_players

        # Small blind
        sb_amount = min(self.small_blind, self.players[sb_pos].stack)
        self.players[sb_pos].current_bet = sb_amount
        self.players[sb_pos].total_bet_this_hand += sb_amount
        self.players[sb_pos].stack -= sb_amount
        self.pot += sb_amount

        # Big blind
        bb_amount = min(self.big_blind, self.players[bb_pos].stack)
        self.players[bb_pos].current_bet = bb_amount
        self.players[bb_pos].total_bet_this_hand += bb_amount
        self.players[bb_pos].stack -= bb_amount
        self.pot += bb_amount

        # Record blinds in betting history
        self.betting_history.append({
            'player': sb_pos,
            'action': 'Small Blind',
            'amount': sb_amount,
            'betting_round': 0
        })
        self.betting_history.append({
            'player': bb_pos,
            'action': 'Big Blind',
            'amount': bb_amount,
            'betting_round': 0
        })

    def deal_hole_cards(self):
        """Deal 2 hole cards to each player"""
        for _ in range(2):
            for player in self.players:
                if not player.is_folded:
                    player.hole_cards.append(self.deck.deal_card())

    def get_legal_actions(self, player_id: int) -> List[Action]:
        """Get legal actions for a player"""
        player = self.players[player_id]
        legal_actions = []

        if player.is_folded or player.is_all_in:
            return []

        # Can always fold
        legal_actions.append(Action.FOLD)

        # Can call/check
        call_amount = self.current_bet - player.current_bet
        if call_amount == 0:
            legal_actions.append(Action.CALL)  # Check
        elif player.stack > 0:
            legal_actions.append(Action.CALL)

        # Can raise ONLY if less than 2 raises this round and has enough chips
        if self.raises_this_round < 2 and player.stack > call_amount:
            legal_actions.append(Action.RAISE)

        return legal_actions

    def apply_action(self, player_id: int, action: Action, raise_amount: int = 0):
        """Apply player's action to the game state"""
        player = self.players[player_id]
        action_name = ""

        if action == Action.FOLD:
            player.is_folded = True
            action_name = "Fold"

        elif action == Action.CALL:
            call_amount = min(self.current_bet - player.current_bet, player.stack)
            player.stack -= call_amount
            player.current_bet += call_amount
            player.total_bet_this_hand += call_amount
            self.pot += call_amount

            if player.stack == 0:
                player.is_all_in = True
            
            action_name = "Check" if call_amount == 0 else f"Call ${call_amount}"

        elif action == Action.RAISE:
            # First match current bet
            call_amount = min(self.current_bet - player.current_bet, player.stack)
            player.stack -= call_amount
            player.current_bet += call_amount
            player.total_bet_this_hand += call_amount
            self.pot += call_amount

            # Then raise
            actual_raise = min(raise_amount, player.stack)
            player.stack -= actual_raise
            player.current_bet += actual_raise
            player.total_bet_this_hand += actual_raise
            self.pot += actual_raise

            # Update game state
            self.last_raise_amount = actual_raise
            self.current_bet = player.current_bet
            self.raises_this_round += 1  # Increment raise counter

            if player.stack == 0:
                player.is_all_in = True

            action_name = f"Raise ${actual_raise}" if call_amount == 0 else f"Raise ${actual_raise} (total bet ${player.current_bet})"

        # Record action
        self.betting_history.append({
            'player': player_id,
            'action': action_name,
            'amount': player.current_bet,
            'betting_round': self.betting_round,
        })

        self.players_acted.add(player_id)
        
        return action_name

    def is_betting_round_complete(self) -> bool:
        """Check if current betting round is complete"""
        active_players = [p for p in self.players if not p.is_folded]

        if len(active_players) <= 1:
            return True

        for player in active_players:
            if player.player_id not in self.players_acted:
                return False
            if player.current_bet != self.current_bet and not player.is_all_in:
                return False

        return True

    def advance_to_next_betting_round(self, verbose=False):
        """Move to next betting round (flop, turn, river)"""
        # Reset betting state
        for player in self.players:
            player.current_bet = 0
        self.current_bet = 0
        self.last_raise_amount = self.big_blind
        self.players_acted = set()
        self.raises_this_round = 0  # Reset raise counter for new round

        # Deal community cards
        if self.betting_round == 0:  # Deal flop
            for _ in range(3):
                self.community_cards.append(self.deck.deal_card())
            if verbose:
                print(f"\n FLOP: {self.community_cards}")
        elif self.betting_round == 1:  # Deal turn
            self.community_cards.append(self.deck.deal_card())
            if verbose:
                print(f"\n TURN: {self.community_cards}")
        elif self.betting_round == 2:  # Deal river
            self.community_cards.append(self.deck.deal_card())
            if verbose:
                print(f"\n RIVER: {self.community_cards}")

        self.betting_round += 1

        # Set first player to act
        for i in range(1, self.num_players + 1):
            player_pos = (self.dealer_position + i) % self.num_players
            if not self.players[player_pos].is_folded:
                self.current_player = player_pos
                break

    def is_hand_complete(self) -> bool:
        """Check if the hand is complete"""
        active_players = [p for p in self.players if not p.is_folded]
        return len(active_players) <= 1 or (self.betting_round >= 4 and self.is_betting_round_complete())

    def determine_winner(self) -> Dict:
        """Determine winner(s) and distribute pot"""
        active_players = [p for p in self.players if not p.is_folded]

        if len(active_players) == 1:
            # Only one player remaining
            winner = active_players[0]
            winner.stack += self.pot
            return {
                'winners': [winner.player_id],
                'pot': self.pot,
                'hand_type': 'Fold out',
                'split': False
            }
        else:
            # Evaluate hands
            players_data = [(p.player_id, p.hole_cards, self.community_cards) for p in active_players]
            winners = self.hand_evaluator.determine_winners(players_data)
            
            # Get hand strength for display
            winner_hand_rank, _ = self.hand_evaluator.evaluate_hand(
                self.players[winners[0]].hole_cards,
                self.community_cards
            )
            hand_name = self.hand_evaluator.get_hand_name(winner_hand_rank)
            
            # Distribute pot
            pot_share = self.pot / len(winners)
            for winner_id in winners:
                self.players[winner_id].stack += pot_share

            return {
                'winners': winners,
                'pot': self.pot,
                'hand_type': hand_name,
                'split': len(winners) > 1
            }

    def get_hand_tier(self, player_id: int) -> Tuple[str, Dict]:
        """Get hand tier and details for a player"""
        player = self.players[player_id]
        return self.strength_evaluator.get_combined_tier(player.hole_cards, self.community_cards)
    
    def get_equity(self, player_id: int) -> float:
        """Get win probability (equity) for a player"""
        player = self.players[player_id]
        return self.equity_calculator.calculate_equity(player.hole_cards, self.community_cards)

    def get_game_state(self, player_id: int) -> Dict:
        """Get the game state from a specific player's perspective"""
        player = self.players[player_id]

        # Convert hole cards to vectors
        hole_cards_vector = np.zeros(52)
        for card in player.hole_cards:
            hole_cards_vector += card.to_vector()

        # Convert community cards to vectors
        community_cards_vector = np.zeros(52)
        for card in self.community_cards:
            community_cards_vector += card.to_vector()

        # Betting history features
        betting_features = self.get_betting_features()

        # Calculate equity
        equity = self.get_equity(player_id)

        # Position and pot features (now includes equity)
        pot_features = np.array([
            self.pot / 1000.0,
            player.stack / 1000.0,
            self.current_bet / 100.0,
            len(self.community_cards) / 5.0,
            equity  # Add equity as a feature
        ])

        return {
            'hole_cards': torch.FloatTensor(hole_cards_vector),
            'community_cards': torch.FloatTensor(community_cards_vector),
            'betting_history': torch.FloatTensor(betting_features),
            'position': torch.LongTensor([player_id]),
            'pot_stack_info': torch.FloatTensor(pot_features),
            'legal_actions': self.get_legal_actions(player_id)
        }

    def get_betting_features(self) -> np.ndarray:
        """Extract features from betting history"""
        features = np.zeros(100)

        for i, action_data in enumerate(self.betting_history[-20:]):
            if i < 20:
                base_idx = i * 5
                features[base_idx] = action_data['player']
                # Convert action string to numeric
                features[base_idx + 1] = 0 if 'Fold' in str(action_data['action']) else (1 if 'Call' in str(action_data['action']) or 'Check' in str(action_data['action']) else 2)
                features[base_idx + 2] = action_data['amount'] / 100.0
                features[base_idx + 3] = action_data['betting_round']
                features[base_idx + 4] = 1.0

        return features