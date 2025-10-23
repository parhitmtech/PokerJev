import torch
from Game_data_structures import Action, Card, Deck, Player
from Hand_Evaluator import HandEvaluator  # Only for get_hand_name() lookup
from Hand_Evaluator_GPU import HandEvaluatorGPU  # GPU version for all evaluations
from Hand_Strength_Evaluator import HandStrengthEvaluator
from Equity_Calculator_GPU import EquityCalculatorGPU
from typing import List, Dict, Tuple
import numpy as np

class PokerGame:
    def __init__(self, num_players: int = 2, small_blind: int = 5, big_blind: int = 10, device=None):
        self.num_players = num_players
        self.small_blind = small_blind
        self.big_blind = big_blind
        
        # Store device (A100 GPU!)
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize players
        self.players = [Player(i, stack=1000) for i in range(num_players)]

        # Game state
        self.deck = Deck()
        self.community_cards = []
        self.pot = 0
        self.current_player = 0
        self.dealer_position = 0
        self.betting_round = 0
        self.current_bet = 0
        self.last_raise_amount = 0

        # Track betting action
        self.betting_history = []
        self.players_acted = set()
        self.raises_this_round = 0
        
        # GPU hand evaluator for ALL hand evaluations
        self.gpu_hand_evaluator = HandEvaluatorGPU(device=self.device)
        
        # CPU hand evaluator ONLY for get_hand_name() - just a string lookup, not compute-intensive
        self.cpu_hand_evaluator = HandEvaluator()
        
        self.strength_evaluator = HandStrengthEvaluator()
        
        # GPU equity calculator
        self.equity_calculator = EquityCalculatorGPU(device=self.device)

    def start_new_hand(self):
        """Initialize a new hand"""
        for player in self.players:
            player.reset_for_new_hand()

        self.deck = Deck()
        self.community_cards = []
        self.pot = 0
        self.betting_round = 0
        self.current_bet = self.big_blind
        self.betting_history = []
        self.players_acted = set()
        self.raises_this_round = 0

        self.post_blinds()
        self.deal_hole_cards()
        self.current_player = (self.dealer_position + 3) % self.num_players

    def post_blinds(self):
        """Post small and big blinds"""
        sb_pos = (self.dealer_position + 1) % self.num_players
        bb_pos = (self.dealer_position + 2) % self.num_players

        sb_amount = min(self.small_blind, self.players[sb_pos].stack)
        self.players[sb_pos].current_bet = sb_amount
        self.players[sb_pos].total_bet_this_hand += sb_amount
        self.players[sb_pos].stack -= sb_amount
        self.pot += sb_amount

        bb_amount = min(self.big_blind, self.players[bb_pos].stack)
        self.players[bb_pos].current_bet = bb_amount
        self.players[bb_pos].total_bet_this_hand += bb_amount
        self.players[bb_pos].stack -= bb_amount
        self.pot += bb_amount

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

        legal_actions.append(Action.FOLD)

        call_amount = self.current_bet - player.current_bet
        if call_amount == 0:
            legal_actions.append(Action.CALL)
        elif player.stack > 0:
            legal_actions.append(Action.CALL)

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
            call_amount = min(self.current_bet - player.current_bet, player.stack)
            player.stack -= call_amount
            player.current_bet += call_amount
            player.total_bet_this_hand += call_amount
            self.pot += call_amount

            actual_raise = min(raise_amount, player.stack)
            player.stack -= actual_raise
            player.current_bet += actual_raise
            player.total_bet_this_hand += actual_raise
            self.pot += actual_raise

            self.last_raise_amount = actual_raise
            self.current_bet = player.current_bet
            self.raises_this_round += 1

            if player.stack == 0:
                player.is_all_in = True

            action_name = f"Raise ${actual_raise}" if call_amount == 0 else f"Raise ${actual_raise} (total bet ${player.current_bet})"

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
        for player in self.players:
            player.current_bet = 0
        self.current_bet = 0
        self.last_raise_amount = self.big_blind
        self.players_acted = set()
        self.raises_this_round = 0

        if self.betting_round == 0:
            for _ in range(3):
                self.community_cards.append(self.deck.deal_card())
            if verbose:
                print(f"\n FLOP: {self.community_cards}")
        elif self.betting_round == 1:
            self.community_cards.append(self.deck.deal_card())
            if verbose:
                print(f"\n TURN: {self.community_cards}")
        elif self.betting_round == 2:
            self.community_cards.append(self.deck.deal_card())
            if verbose:
                print(f"\n RIVER: {self.community_cards}")

        self.betting_round += 1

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
        """Determine winner(s) and distribute pot - FULLY GPU ACCELERATED!"""
        active_players = [p for p in self.players if not p.is_folded]

        if len(active_players) == 1:
            winner = active_players[0]
            winner.stack += self.pot
            return {
                'winners': [winner.player_id],
                'pot': self.pot,
                'hand_type': 'Fold out',
                'split': False
            }
        else:
            # GPU-ACCELERATED WINNER DETERMINATION
            num_active = len(active_players)
            
            # Prepare hole cards batch [num_active, 2, 2]
            hole_cards_batch = torch.zeros(num_active, 2, 2, dtype=torch.long, device=self.device)
            for i, player in enumerate(active_players):
                for j, card in enumerate(player.hole_cards):
                    hole_cards_batch[i, j, 0] = card.suit
                    hole_cards_batch[i, j, 1] = card.rank
            
            # Prepare community cards batch [num_active, 5, 2] (same for all players)
            community_cards_batch = torch.zeros(num_active, 5, 2, dtype=torch.long, device=self.device)
            for i in range(num_active):
                for j, card in enumerate(self.community_cards):
                    community_cards_batch[i, j, 0] = card.suit
                    community_cards_batch[i, j, 1] = card.rank
            
            # Evaluate all hands on GPU at once!
            hand_ranks, tiebreakers = self.gpu_hand_evaluator.evaluate_hands_batch(
                hole_cards_batch, community_cards_batch
            )
            
            # Find best hand rank
            best_rank = hand_ranks.max().item()
            
            # Find all players with best rank
            best_rank_mask = (hand_ranks == best_rank)
            best_rank_indices = best_rank_mask.nonzero(as_tuple=True)[0]
            
            # If multiple players have same rank, compare tiebreakers
            if len(best_rank_indices) > 1:
                # Compare tiebreakers for players with best rank
                best_tiebreakers = tiebreakers[best_rank_indices]
                
                # Find the best tiebreaker (lexicographic comparison)
                # For simplicity, compare first tiebreaker card, then second, etc.
                winners_mask = torch.ones(len(best_rank_indices), dtype=torch.bool, device=self.device)
                
                for tie_idx in range(5):  # Compare up to 5 tiebreaker cards
                    if winners_mask.sum() == 1:
                        break
                    
                    current_best = best_tiebreakers[winners_mask, tie_idx].max()
                    winners_mask = winners_mask & (best_tiebreakers[:, tie_idx] >= current_best)
                
                final_winner_indices = best_rank_indices[winners_mask]
            else:
                final_winner_indices = best_rank_indices
            
            # Convert to player IDs
            winners = [active_players[idx.item()].player_id for idx in final_winner_indices]
            
            # Get hand name (use CPU for simple string lookup)
            hand_name = self.cpu_hand_evaluator.get_hand_name(best_rank)
            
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
        """Get win probability (equity) for a player - GPU ACCELERATED!"""
        player = self.players[player_id]
        return self.equity_calculator.calculate_equity(player.hole_cards, self.community_cards)

    def get_game_state(self, player_id: int) -> Dict:
        """Get the game state from a specific player's perspective"""
        player = self.players[player_id]

        hole_cards_vector = np.zeros(52)
        for card in player.hole_cards:
            hole_cards_vector += card.to_vector()

        community_cards_vector = np.zeros(52)
        for card in self.community_cards:
            community_cards_vector += card.to_vector()

        betting_features = self.get_betting_features()
        equity = self.get_equity(player_id)  # GPU-accelerated!

        pot_features = np.array([
            self.pot / 1000.0,
            player.stack / 1000.0,
            self.current_bet / 100.0,
            len(self.community_cards) / 5.0,
            equity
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
                features[base_idx + 1] = 0 if 'Fold' in str(action_data['action']) else (1 if 'Call' in str(action_data['action']) or 'Check' in str(action_data['action']) else 2)
                features[base_idx + 2] = action_data['amount'] / 100.0
                features[base_idx + 3] = action_data['betting_round']
                features[base_idx + 4] = 1.0

        return features