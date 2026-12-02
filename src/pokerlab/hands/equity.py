import torch
import random
from typing import List
from pokerlab.engine.cards import Card
from pokerlab.hands.evaluator_torch import HandEvaluatorGPU

class EquityCalculatorGPU:
    """Fully GPU-accelerated equity calculator with vectorized hand evaluation"""
    
    def __init__(self, device=None, kicker_aware: bool = True):
        """kicker_aware=False reproduces the original feature, which counted same-category hands with a better
        kicker as losses (KhQh on 2h7hJc: 43% instead of 68%). The legacy network was trained on that feature."""
        self.kicker_aware = kicker_aware
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.gpu_evaluator = HandEvaluatorGPU(device=self.device)
        
        # Same pre-flop equity lookup table as original
        self.PREFLOP_EQUITY = {
            # Pairs
            ('A', 'A'): 0.85, ('K', 'K'): 0.82, ('Q', 'Q'): 0.80, ('J', 'J'): 0.77,
            ('10', '10'): 0.75, ('9', '9'): 0.72, ('8', '8'): 0.69, ('7', '7'): 0.66,
            ('6', '6'): 0.63, ('5', '5'): 0.60, ('4', '4'): 0.57, ('3', '3'): 0.54,
            ('2', '2'): 0.51,
            
            # High cards (suited)
            ('A', 'K', True): 0.67, ('A', 'Q', True): 0.66, ('A', 'J', True): 0.65,
            ('A', '10', True): 0.64, ('K', 'Q', True): 0.63, ('K', 'J', True): 0.62,
            ('K', '10', True): 0.61, ('Q', 'J', True): 0.60, ('Q', '10', True): 0.59,
            ('J', '10', True): 0.58,
            
            # High cards (unsuited)
            ('A', 'K', False): 0.65, ('A', 'Q', False): 0.64, ('A', 'J', False): 0.63,
            ('A', '10', False): 0.62, ('K', 'Q', False): 0.61, ('K', 'J', False): 0.60,
            ('K', '10', False): 0.59, ('Q', 'J', False): 0.57, ('Q', '10', False): 0.56,
            ('J', '10', False): 0.55,
            
            # Medium cards (suited)
            ('9', '8', True): 0.56, ('8', '7', True): 0.55, ('7', '6', True): 0.54,
            ('6', '5', True): 0.53, ('5', '4', True): 0.52,
            
            # Ace-rag suited
            ('A', '9', True): 0.60, ('A', '8', True): 0.59, ('A', '7', True): 0.58,
            ('A', '6', True): 0.57, ('A', '5', True): 0.56, ('A', '4', True): 0.55,
            ('A', '3', True): 0.54, ('A', '2', True): 0.53,
        }
    
    def calculate_preflop_equity(self, hole_cards: List[Card]) -> float:
        """EXACT same pre-flop logic as original"""
        if len(hole_cards) != 2:
            return 0.5
        
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        
        card1_rank = ranks[hole_cards[0].rank]
        card2_rank = ranks[hole_cards[1].rank]
        is_suited = hole_cards[0].suit == hole_cards[1].suit
        
        if hole_cards[0].rank > hole_cards[1].rank:
            high, low = card1_rank, card2_rank
        else:
            high, low = card2_rank, card1_rank
        
        if high == low:
            equity = self.PREFLOP_EQUITY.get((high, low), 0.50)
        else:
            equity = self.PREFLOP_EQUITY.get((high, low, is_suited), None)
            if equity is None:
                high_card_value = ranks.index(high) / 12.0
                equity = 0.35 + (high_card_value * 0.20)
        
        return equity
    
    def calculate_postflop_equity_gpu(self, hole_cards: List[Card], 
                                      community_cards: List[Card], 
                                      num_simulations: int = 1000) -> float:
        """
        Fully GPU-accelerated Monte Carlo with vectorized hand evaluation
        """
        if len(community_cards) == 0:
            return self.calculate_preflop_equity(hole_cards)
        
        # Cards already in play
        used_cards = set()
        for card in hole_cards + community_cards:
            used_cards.add((card.suit, card.rank))
        
        # Create list of available cards
        all_available_cards = []
        for suit in range(4):
            for rank in range(13):
                if (suit, rank) not in used_cards:
                    all_available_cards.append((suit, rank))
        
        num_available = len(all_available_cards)
        cards_needed = 5 - len(community_cards)
        
        if num_available < 2 + cards_needed:
            return 0.5
        
        # GPU OPTIMIZATION: Generate ALL random samples at once
        available_cards_tensor = torch.tensor(
            all_available_cards, 
            dtype=torch.long,
            device=self.device
        )
        
        total_cards_per_sim = 2 + cards_needed
        # Sample without replacement: a random permutation of the unseen cards per simulation.
        # (torch.randint sampled with replacement, so ~13% of simulations dealt the same card twice.)
        random_indices = torch.rand(num_simulations, num_available, device=self.device).argsort(dim=1)[:, :total_cards_per_sim]
        
        sampled_cards = available_cards_tensor[random_indices]  # [num_simulations, total_cards, 2]
        
        # Split into opponent cards and board completion
        opponent_cards_batch = sampled_cards[:, :2, :]  # [num_simulations, 2, 2]
        board_completion_batch = sampled_cards[:, 2:, :]  # [num_simulations, cards_needed, 2]
        
        # Prepare my hole cards (repeated for all simulations)
        my_hole_tensor = torch.tensor(
            [[c.suit, c.rank] for c in hole_cards],
            dtype=torch.long,
            device=self.device
        ).unsqueeze(0).expand(num_simulations, -1, -1)  # [num_simulations, 2, 2]
        
        # Prepare community cards (repeated for all simulations)
        community_tensor = torch.tensor(
            [[c.suit, c.rank] for c in community_cards],
            dtype=torch.long,
            device=self.device
        ).unsqueeze(0).expand(num_simulations, -1, -1)  # [num_simulations, len(community), 2]
        
        # Complete boards
        if cards_needed > 0:
            complete_boards = torch.cat([community_tensor, board_completion_batch], dim=1)
        else:
            complete_boards = community_tensor
        
        # VECTORIZED EVALUATION - ALL HANDS AT ONCE ON GPU!
        my_hand_ranks, my_tiebreakers = self.gpu_evaluator.evaluate_hands_batch(
            my_hole_tensor, complete_boards
        )
        
        opponent_hand_ranks, opponent_tiebreakers = self.gpu_evaluator.evaluate_hands_batch(
            opponent_cards_batch, complete_boards
        )
        
        if self.kicker_aware:
            from pokerlab.hands.montecarlo import strength_key

            k_me = strength_key(my_hand_ranks, my_tiebreakers)
            k_op = strength_key(opponent_hand_ranks, opponent_tiebreakers)
            wins = (k_me > k_op).sum().item()
            ties = (k_me == k_op).sum().item()
        else:
            # The original comparison: a win only when the hand CATEGORY is higher, so beating the opponent on
            # kicker or pair rank counted as a loss. Kept because the legacy network was trained on it.
            wins = (my_hand_ranks > opponent_hand_ranks).sum().item()
            same_rank = my_hand_ranks == opponent_hand_ranks
            all_tiebreakers_equal = (my_tiebreakers == opponent_tiebreakers).all(dim=1)
            ties = (same_rank & all_tiebreakers_equal).sum().item()
        
        # Calculate equity
        equity = (wins + ties * 0.5) / num_simulations
        return equity
    
    def calculate_equity(self, hole_cards: List[Card], community_cards: List[Card]) -> float:
        """
        Main equity calculation - SAME interface as original
        """
        if len(community_cards) == 0:
            return self.calculate_preflop_equity(hole_cards)
        else:
            # Use GPU-accelerated version (same 50 simulations as original for consistency)
            return self.calculate_postflop_equity_gpu(
                hole_cards, 
                community_cards, 
                num_simulations=50
            )
    
    # SAME helper methods as original
    @staticmethod
    def count_outs(hole_cards: List[Card], community_cards: List[Card]) -> int:
        """EXACT same logic as original Equity_Calculator"""
        if len(community_cards) < 3:
            return 0
        
        all_cards = hole_cards + community_cards
        
        suit_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for card in all_cards:
            suit_counts[card.suit] += 1
        
        outs = 0
        
        max_suit_count = max(suit_counts.values())
        if max_suit_count == 4:
            outs += 9
        
        ranks = sorted(set([c.rank for c in all_cards]))
        if len(ranks) >= 4:
            for i in range(len(ranks) - 3):
                span = ranks[i + 3] - ranks[i]
                if span == 3:
                    outs += 8
                    break
                elif span == 4:
                    outs += 4
                    break
        
        hole_ranks = [c.rank for c in hole_cards]
        if hole_ranks[0] == hole_ranks[1]:
            outs += 2
        
        return min(outs, 20)
    
    @staticmethod
    def outs_to_equity(outs: int, streets_remaining: int = 1) -> float:
        """EXACT same logic as original Equity_Calculator"""
        if streets_remaining == 2:
            equity = min(outs * 4, 100) / 100.0
        else:
            equity = min(outs * 2, 100) / 100.0
        
        return equity