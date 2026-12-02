from typing import List, Tuple
from pokerjev.engine.cards import Card
from collections import Counter

class HandEvaluator:
    """
    CPU-based hand evaluator
    NOW ONLY USED FOR: get_hand_name() - simple string lookup
    All heavy computation moved to Hand_Evaluator_GPU
    """
    
    # Hand rankings (higher is better)
    HIGH_CARD = 0
    PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8
    ROYAL_FLUSH = 9

    @staticmethod
    def get_hand_name(hand_rank: int) -> str:
        """Get readable name for hand rank - ONLY METHOD USED IN PRODUCTION"""
        names = {
            HandEvaluator.HIGH_CARD: "High Card",
            HandEvaluator.PAIR: "Pair",
            HandEvaluator.TWO_PAIR: "Two Pair",
            HandEvaluator.THREE_OF_A_KIND: "Three of a Kind",
            HandEvaluator.STRAIGHT: "Straight",
            HandEvaluator.FLUSH: "Flush",
            HandEvaluator.FULL_HOUSE: "Full House",
            HandEvaluator.FOUR_OF_A_KIND: "Four of a Kind",
            HandEvaluator.STRAIGHT_FLUSH: "Straight Flush",
            HandEvaluator.ROYAL_FLUSH: "Royal Flush"
        }
        return names.get(hand_rank, "Unknown")

    # ========================================================================
    # LEGACY METHODS BELOW - KEPT FOR BACKWARDS COMPATIBILITY
    # These are NOT used in GPU-optimized code, but kept in case needed
    # ========================================================================

    @staticmethod
    def evaluate_hand(hole_cards: List[Card], community_cards: List[Card]) -> Tuple[int, List[int]]:
        """
        LEGACY METHOD - Not used in GPU-optimized code
        Evaluate a poker hand and return (hand_rank, tiebreakers)
        """
        all_cards = hole_cards + community_cards
        
        from itertools import combinations
        best_hand_rank = -1
        best_tiebreakers = []
        
        for five_cards in combinations(all_cards, 5):
            hand_rank, tiebreakers = HandEvaluator._evaluate_five_cards(list(five_cards))
            if hand_rank > best_hand_rank or (hand_rank == best_hand_rank and tiebreakers > best_tiebreakers):
                best_hand_rank = hand_rank
                best_tiebreakers = tiebreakers
        
        return best_hand_rank, best_tiebreakers

    @staticmethod
    def _evaluate_five_cards(cards: List[Card]) -> Tuple[int, List[int]]:
        """LEGACY METHOD - Evaluate exactly 5 cards"""
        ranks = sorted([c.rank for c in cards], reverse=True)
        suits = [c.suit for c in cards]
        
        is_flush = len(set(suits)) == 1
        is_straight = HandEvaluator._is_straight(ranks)
        
        rank_counts = Counter(ranks)
        counts = sorted(rank_counts.values(), reverse=True)
        unique_ranks = sorted(rank_counts.keys(), key=lambda r: (rank_counts[r], r), reverse=True)
        
        # A straight is ranked by its top card; the wheel (A-2-3-4-5) is 5-high, not ace-high.
        straight_tb = [3] if sorted(ranks) == [0, 1, 2, 3, 12] else [ranks[0]]

        if is_flush and is_straight and straight_tb[0] == 12:
            return HandEvaluator.ROYAL_FLUSH, straight_tb
        
        if is_flush and is_straight:
            return HandEvaluator.STRAIGHT_FLUSH, straight_tb
        
        if counts == [4, 1]:
            return HandEvaluator.FOUR_OF_A_KIND, unique_ranks
        
        if counts == [3, 2]:
            return HandEvaluator.FULL_HOUSE, unique_ranks
        
        if is_flush:
            return HandEvaluator.FLUSH, ranks
        
        if is_straight:
            return HandEvaluator.STRAIGHT, straight_tb
        
        if counts == [3, 1, 1]:
            return HandEvaluator.THREE_OF_A_KIND, unique_ranks
        
        if counts == [2, 2, 1]:
            return HandEvaluator.TWO_PAIR, unique_ranks
        
        if counts == [2, 1, 1, 1]:
            return HandEvaluator.PAIR, unique_ranks
        
        return HandEvaluator.HIGH_CARD, ranks

    @staticmethod
    def _is_straight(ranks: List[int]) -> bool:
        """LEGACY METHOD - Check if ranks form a straight"""
        sorted_ranks = sorted(ranks)
        
        if sorted_ranks[-1] - sorted_ranks[0] == 4 and len(set(ranks)) == 5:
            return True
        
        if sorted_ranks == [0, 1, 2, 3, 12]:
            return True
        
        return False

    @staticmethod
    def determine_winners(players_data: List[Tuple[int, List[Card], List[Card]]]) -> List[int]:
        """
        LEGACY METHOD - Not used in GPU-optimized code
        Determine winners from active players
        """
        evaluations = []
        for player_id, hole_cards, community_cards in players_data:
            hand_rank, tiebreakers = HandEvaluator.evaluate_hand(hole_cards, community_cards)
            evaluations.append((player_id, hand_rank, tiebreakers))
        
        best_rank = max(e[1] for e in evaluations)
        best_hands = [(e[0], e[2]) for e in evaluations if e[1] == best_rank]
        
        best_tiebreaker = max(h[1] for h in best_hands)
        winners = [h[0] for h in best_hands if h[1] == best_tiebreaker]
        
        return winners