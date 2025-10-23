import numpy as np
from Game_data_structures import Card, Action
from Hand_Evaluator import HandEvaluator
from typing import List, Tuple, Dict

class HandStrengthEvaluator:
    """Evaluates hand strength and provides strategic guidance"""
    
    # Tier-based action probabilities (soft guidance)
    # Adjusted for limited raises (max 2 per round) and better balance
    TIER_PROBABILITIES = {
        'A': {'fold': 0.02, 'call': 0.48, 'raise': 0.50},  # Premium - balanced aggression
        'B': {'fold': 0.05, 'call': 0.60, 'raise': 0.35},  # Strong - more aggressive
        'C': {'fold': 0.20, 'call': 0.60, 'raise': 0.20},  # Decent - balanced
        'D': {'fold': 0.40, 'call': 0.50, 'raise': 0.10},  # Marginal - cautious
        'F': {'fold': 0.60, 'call': 0.35, 'raise': 0.05},  # Weak - defensive but not auto-fold
    }
    
    @staticmethod
    def get_preflop_tier(hole_cards: List[Card]) -> str:
        """Get pre-flop tier for starting hand using comprehensive rankings"""
        if len(hole_cards) != 2:
            return 'F'
        
        rank1_val = hole_cards[0].rank
        rank2_val = hole_cards[1].rank
        is_suited = hole_cards[0].suit == hole_cards[1].suit
        
        # Order: high rank first
        high_rank = max(rank1_val, rank2_val)
        low_rank = min(rank1_val, rank2_val)
        
        # Create hand notation (0=2, 1=3, ..., 12=A)
        # Pairs
        if high_rank == low_rank:
            pair_rank = high_rank
            # A-TIER PAIRS (premium pairs)
            if pair_rank >= 8:  # AA, KK, QQ, JJ, TT
                return 'A'
            # B-TIER PAIRS (99 down to 77)
            elif pair_rank >= 5:  # 99, 88, 77
                return 'B'
            # C-TIER PAIRS (66 down to 22)
            else:  # 66, 55, 44, 33, 22
                return 'C'
        
        # Non-pairs - check suited vs unsuited
        s = 's' if is_suited else 'o'
        
        # A-TIER (Premium hands)
        a_tier_hands = [
            (12, 11, 's'), (12, 11, 'o'),  # AKs, AKo
            (12, 10, 's'), (12, 10, 'o'),  # AQs, AQo
            (12, 9, 's'), (12, 9, 'o'),    # AJs, AJo
            (12, 8, 's'), (12, 8, 'o'),    # ATs, ATo
            (11, 10, 's'), (11, 10, 'o'),  # KQs, KQo
            (11, 9, 's'), (11, 9, 'o'),    # KJs, KJo
            (11, 8, 's'),                  # KTs
            (10, 9, 's'), (10, 9, 'o'),    # QJs, QJo
            (10, 8, 's'),                  # QTs
            (9, 8, 's'),                   # JTs
        ]
        
        # B-TIER (Very strong hands)
        b_tier_hands = [
            (11, 8, 'o'),                  # KTo
            (10, 8, 'o'),                  # QTo
            (9, 8, 'o'),                   # JTo
            (12, 7, 's'),                  # A9s
            (12, 6, 's'),                  # A8s
            (12, 5, 's'),                  # A7s
            (8, 7, 's'),                   # T9s
            (7, 6, 's'),                   # 98s
        ]
        
        # C-TIER (Good playable hands)
        c_tier_hands = [
            (12, 7, 'o'),                  # A9o
            (12, 6, 'o'),                  # A8o
            (12, 5, 'o'),                  # A7o
            (12, 4, 's'),                  # A6s
            (12, 3, 's'),                  # A5s
            (12, 2, 's'),                  # A4s
            (11, 7, 's'),                  # K9s
            (11, 6, 's'),                  # K8s
            (10, 7, 's'),                  # Q9s
            (9, 7, 's'),                   # J9s
            (9, 6, 's'),                   # J8s
            (8, 6, 's'),                   # T8s
            (7, 6, 'o'),                   # 98o
            (7, 5, 's'),                   # 87s
            (6, 5, 's'),                   # 76s
            (6, 4, 's'),                   # 75s
            (5, 4, 's'),                   # 65s
            (5, 3, 's'),                   # 54s
        ]
        
        # D-TIER (Marginal/speculative hands)
        d_tier_hands = [
            (12, 4, 'o'),                  # A6o
            (12, 3, 'o'),                  # A5o
            (12, 2, 'o'),                  # A4o
            (12, 1, 's'),                  # A3s
            (12, 0, 's'),                  # A2s
            (11, 7, 'o'),                  # K9o
            (11, 6, 'o'),                  # K8o
            (11, 5, 's'),                  # K7s
            (10, 7, 'o'),                  # Q9o
            (10, 6, 's'),                  # Q8s
            (9, 7, 'o'),                   # J9o
            (8, 7, 'o'),                   # T9o
            (8, 5, 's'),                   # T7s
            (7, 5, 'o'),                   # 87o
            (6, 5, 'o'),                   # 76o
            (5, 3, 'o'),                   # 54o
            (4, 3, 's'),                   # 43s
        ]
        
        # Check which tier this hand belongs to
        hand_tuple = (high_rank, low_rank, s)
        
        if hand_tuple in a_tier_hands:
            return 'A'
        elif hand_tuple in b_tier_hands:
            return 'B'
        elif hand_tuple in c_tier_hands:
            return 'C'
        elif hand_tuple in d_tier_hands:
            return 'D'
        else:
            # F-TIER (Everything else - weak hands)
            return 'F'
    
    @staticmethod
    def evaluate_current_hand_strength(hole_cards: List[Card], community_cards: List[Card]) -> Tuple[str, int]:
        """
        Evaluate current hand strength (what you have NOW)
        Returns (tier, hand_rank)
        """
        if len(community_cards) == 0:
            # Pre-flop
            return HandStrengthEvaluator.get_preflop_tier(hole_cards), 0
        
        # Post-flop: use hand evaluator
        hand_rank, _ = HandEvaluator.evaluate_hand(hole_cards, community_cards)
        
        # Map hand rank to tier
        if hand_rank >= HandEvaluator.STRAIGHT_FLUSH:  # Straight flush, Royal flush
            tier = 'A'
        elif hand_rank >= HandEvaluator.FULL_HOUSE:  # Four of a kind, Full house
            tier = 'A'
        elif hand_rank >= HandEvaluator.STRAIGHT:  # Flush, Straight
            tier = 'B'
        elif hand_rank >= HandEvaluator.THREE_OF_A_KIND:  # Three of a kind
            tier = 'B'
        elif hand_rank >= HandEvaluator.TWO_PAIR:  # Two pair
            tier = 'C'
        elif hand_rank >= HandEvaluator.PAIR:  # Pair
            tier = 'D'
        else:  # High card
            tier = 'F'
        
        return tier, hand_rank
    
    @staticmethod
    def evaluate_draw_potential(hole_cards: List[Card], community_cards: List[Card]) -> Tuple[str, float]:
        """
        Evaluate potential draws (what you COULD have)
        Returns (tier, equity_estimate)
        """
        if len(community_cards) < 3:
            # Can't evaluate draws pre-flop or without flop
            return 'F', 0.0
        
        all_cards = hole_cards + community_cards
        
        # Count suits and ranks
        suit_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        rank_counts = {}
        
        for card in all_cards:
            suit_counts[card.suit] += 1
            rank_counts[card.rank] = rank_counts.get(card.rank, 0) + 1
        
        equity = 0.0
        
        # Flush draw (4 of same suit)
        max_suit_count = max(suit_counts.values())
        if max_suit_count == 4:
            equity += 0.35  # ~35% to hit flush
        
        # Straight draw (check for open-ended or gutshot)
        sorted_ranks = sorted(set([c.rank for c in all_cards]))
        straight_potential = HandStrengthEvaluator._check_straight_draw(sorted_ranks)
        equity += straight_potential
        
        # Pair to trips/quads potential
        if 2 in rank_counts.values():
            equity += 0.10  # Small chance to improve
        
        # Map equity to tier
        if equity >= 0.50:  # Monster draw
            tier = 'A'
        elif equity >= 0.35:  # Strong draw
            tier = 'B'
        elif equity >= 0.20:  # Decent draw
            tier = 'C'
        elif equity >= 0.10:  # Weak draw
            tier = 'D'
        else:  # No draws
            tier = 'F'
        
        return tier, equity
    
    @staticmethod
    def _check_straight_draw(sorted_ranks: List[int]) -> float:
        """Check for straight draw potential"""
        if len(sorted_ranks) < 4:
            return 0.0
        
        # Check for 4-card sequences (open-ended)
        for i in range(len(sorted_ranks) - 3):
            if sorted_ranks[i+3] - sorted_ranks[i] == 3:
                return 0.32  # Open-ended straight draw
        
        # Check for 4-card with gap (gutshot)
        for i in range(len(sorted_ranks) - 3):
            if sorted_ranks[i+3] - sorted_ranks[i] == 4:
                return 0.17  # Gutshot straight draw
        
        return 0.0
    
    @staticmethod
    def get_combined_tier(hole_cards: List[Card], community_cards: List[Card]) -> Tuple[str, Dict]:
        """
        Get combined tier using: Current (60%) + Potential (40%)
        Returns (final_tier, details_dict)
        """
        # PRE-FLOP: Just use pre-flop tier, no combining needed
        if len(community_cards) == 0:
            tier = HandStrengthEvaluator.get_preflop_tier(hole_cards)
            details = {
                'current_tier': tier,
                'potential_tier': tier,
                'hand_rank': 0,
                'equity': 0,
                'combined_score': 5
            }
            return tier, details
        
        # POST-FLOP: Use combined system (current hand + draw potential)
        current_tier, hand_rank = HandStrengthEvaluator.evaluate_current_hand_strength(hole_cards, community_cards)
        potential_tier, equity = HandStrengthEvaluator.evaluate_draw_potential(hole_cards, community_cards)
        
        # Convert tiers to numeric scores
        tier_scores = {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'F': 1}
        
        current_score = tier_scores[current_tier]
        potential_score = tier_scores[potential_tier]
        
        # Weighted combination (60% current, 40% potential)
        combined_score = (current_score * 0.6) + (potential_score * 0.4)
        
        # Map back to tier
        if combined_score >= 4.5:
            final_tier = 'A'
        elif combined_score >= 3.5:
            final_tier = 'B'
        elif combined_score >= 2.5:
            final_tier = 'C'
        elif combined_score >= 1.5:
            final_tier = 'D'
        else:
            final_tier = 'F'
        
        details = {
            'current_tier': current_tier,
            'potential_tier': potential_tier,
            'hand_rank': hand_rank,
            'equity': equity,
            'combined_score': combined_score
        }
        
        return final_tier, details
    
    @staticmethod
    def get_tier_guidance(tier: str, legal_actions: List[Action], equity: float = None) -> Dict[Action, float]:
        """
        Get probability distribution for actions based on tier and equity
        This is SOFT GUIDANCE - neural network can override
        """
        base_probs = HandStrengthEvaluator.TIER_PROBABILITIES.get(tier, 
                                                                   HandStrengthEvaluator.TIER_PROBABILITIES['F'])
        
        # Adjust probabilities based on equity if provided
        if equity is not None:
            # High equity (>70%) = more aggressive
            if equity > 0.70:
                base_probs = {
                    'fold': max(0.01, base_probs['fold'] * 0.3),
                    'call': base_probs['call'] * 0.7,
                    'raise': base_probs['raise'] * 1.5
                }
            # Good equity (50-70%) = balanced
            elif equity > 0.50:
                base_probs = {
                    'fold': base_probs['fold'] * 0.7,
                    'call': base_probs['call'] * 1.1,
                    'raise': base_probs['raise'] * 1.2
                }
            # Bad equity (<30%) = more defensive
            elif equity < 0.30:
                base_probs = {
                    'fold': min(0.95, base_probs['fold'] * 1.5),
                    'call': base_probs['call'] * 0.5,
                    'raise': max(0.02, base_probs['raise'] * 0.3)
                }
            
            # Normalize to sum to 1.0
            total = sum(base_probs.values())
            base_probs = {k: v/total for k, v in base_probs.items()}
        
        # Map to actual legal actions
        action_probs = {}
        
        for action in legal_actions:
            if action == Action.FOLD:
                action_probs[action] = base_probs['fold']
            elif action == Action.CALL:
                action_probs[action] = base_probs['call']
            elif action == Action.RAISE:
                action_probs[action] = base_probs['raise']
        
        # Normalize to ensure legal actions sum to 1.0
        total = sum(action_probs.values())
        if total > 0:
            action_probs = {k: v/total for k, v in action_probs.items()}
        
        return action_probs