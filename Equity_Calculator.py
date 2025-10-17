import random
from typing import List, Tuple
from Game_data_structures import Card, Deck
from Hand_Evaluator import HandEvaluator

class EquityCalculator:
    """Calculate win probability (equity) for poker hands"""
    
    # Pre-flop equity lookup table (vs random hand, heads-up)
    # Format: (high_rank, low_rank, suited) -> equity
    PREFLOP_EQUITY = {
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
    
    @staticmethod
    def calculate_preflop_equity(hole_cards: List[Card]) -> float:
        """Get pre-flop equity from lookup table"""
        if len(hole_cards) != 2:
            return 0.5
        
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        
        card1_rank = ranks[hole_cards[0].rank]
        card2_rank = ranks[hole_cards[1].rank]
        is_suited = hole_cards[0].suit == hole_cards[1].suit
        
        # Order by rank (higher first)
        if hole_cards[0].rank > hole_cards[1].rank:
            high, low = card1_rank, card2_rank
        else:
            high, low = card2_rank, card1_rank
        
        # Check for pair
        if high == low:
            equity = EquityCalculator.PREFLOP_EQUITY.get((high, low), 0.50)
        else:
            # Try suited/unsuited lookup
            equity = EquityCalculator.PREFLOP_EQUITY.get((high, low, is_suited), None)
            if equity is None:
                # Not in table, estimate based on high card
                high_card_value = ranks.index(high) / 12.0  # 0.0 to 1.0
                equity = 0.35 + (high_card_value * 0.20)  # 35-55% range
        
        return equity
    
    @staticmethod
    def calculate_postflop_equity(hole_cards: List[Card], community_cards: List[Card], 
                                   num_simulations: int = 1000) -> float:
        """
        Calculate equity using Monte Carlo simulation
        Simulates completing the hand many times with random opponent cards
        """
        if len(community_cards) == 0:
            return EquityCalculator.calculate_preflop_equity(hole_cards)
        
        wins = 0
        ties = 0
        
        # Get evaluator
        evaluator = HandEvaluator()
        
        # Cards already in play
        used_cards = set()
        for card in hole_cards + community_cards:
            used_cards.add((card.suit, card.rank))
        
        for _ in range(num_simulations):
            # Create a fresh deck without used cards
            available_cards = []
            for suit in range(4):
                for rank in range(13):
                    if (suit, rank) not in used_cards:
                        available_cards.append(Card(suit, rank))
            
            random.shuffle(available_cards)
            
            # Deal random opponent cards
            opponent_cards = [available_cards.pop(), available_cards.pop()]
            
            # Complete the board if needed
            simulated_community = community_cards.copy()
            cards_needed = 5 - len(simulated_community)
            for _ in range(cards_needed):
                simulated_community.append(available_cards.pop())
            
            # Evaluate both hands
            my_hand_rank, my_tiebreakers = evaluator.evaluate_hand(hole_cards, simulated_community)
            opp_hand_rank, opp_tiebreakers = evaluator.evaluate_hand(opponent_cards, simulated_community)
            
            # Compare
            if my_hand_rank > opp_hand_rank:
                wins += 1
            elif my_hand_rank == opp_hand_rank:
                if my_tiebreakers > opp_tiebreakers:
                    wins += 1
                elif my_tiebreakers == opp_tiebreakers:
                    ties += 1
        
        # Calculate equity (wins + half of ties)
        equity = (wins + ties * 0.5) / num_simulations
        return equity
    
    @staticmethod
    def calculate_equity(hole_cards: List[Card], community_cards: List[Card]) -> float:
        """
        Main equity calculation function
        Uses lookup table pre-flop, Monte Carlo post-flop
        """
        if len(community_cards) == 0:
            return EquityCalculator.calculate_preflop_equity(hole_cards)
        else:
            # Use very few simulations for fast training (50 simulations)
            return EquityCalculator.calculate_postflop_equity(hole_cards, community_cards, 
                                                              num_simulations=50)
    
    @staticmethod
    def count_outs(hole_cards: List[Card], community_cards: List[Card]) -> int:
        """
        Count approximate number of outs (cards that improve your hand)
        Useful for quick equity estimation
        """
        if len(community_cards) < 3:
            return 0
        
        all_cards = hole_cards + community_cards
        
        # Count suits
        suit_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for card in all_cards:
            suit_counts[card.suit] += 1
        
        outs = 0
        
        # Flush draw (4 of same suit = 9 outs to flush)
        max_suit_count = max(suit_counts.values())
        if max_suit_count == 4:
            outs += 9
        
        # Straight draw estimation (simplified)
        ranks = sorted(set([c.rank for c in all_cards]))
        if len(ranks) >= 4:
            # Check for potential straights
            for i in range(len(ranks) - 3):
                span = ranks[i + 3] - ranks[i]
                if span == 3:  # Open-ended straight draw
                    outs += 8
                    break
                elif span == 4:  # Gutshot
                    outs += 4
                    break
        
        # Pair to trips (if you have a pair, 2 outs to trips)
        hole_ranks = [c.rank for c in hole_cards]
        if hole_ranks[0] == hole_ranks[1]:
            outs += 2
        
        return min(outs, 20)  # Cap at 20 outs
    
    @staticmethod
    def outs_to_equity(outs: int, streets_remaining: int = 1) -> float:
        """
        Convert outs to approximate equity using Rule of 2 and 4
        - Rule of 4: multiply outs by 4 for flop (2 cards to come)
        - Rule of 2: multiply outs by 2 for turn (1 card to come)
        """
        if streets_remaining == 2:
            # On the flop, 2 cards to come
            equity = min(outs * 4, 100) / 100.0
        else:
            # On turn or river, 1 card to come
            equity = min(outs * 2, 100) / 100.0
        
        return equity