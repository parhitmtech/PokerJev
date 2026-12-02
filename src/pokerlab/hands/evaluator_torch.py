import torch
from typing import Tuple

class HandEvaluatorGPU:
    """
    Fully GPU-accelerated hand evaluator using vectorized PyTorch operations
    Evaluates hundreds of poker hands in parallel on GPU
    
    Optimized for NVIDIA A100 - handles massive batch sizes efficiently
    """
    
    # Hand rankings (higher is better) - same as CPU version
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
    
    def __init__(self, device=None):
        """
        Initialize GPU hand evaluator
        
        Args:
            device: torch device (cuda/cpu) - defaults to cuda if available
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Pre-compute all 21 combinations of 5 cards from 7 (for best hand selection)
        self.combinations = torch.tensor([
            [0, 1, 2, 3, 4], [0, 1, 2, 3, 5], [0, 1, 2, 3, 6],
            [0, 1, 2, 4, 5], [0, 1, 2, 4, 6], [0, 1, 2, 5, 6],
            [0, 1, 3, 4, 5], [0, 1, 3, 4, 6], [0, 1, 3, 5, 6],
            [0, 1, 4, 5, 6], [0, 2, 3, 4, 5], [0, 2, 3, 4, 6],
            [0, 2, 3, 5, 6], [0, 2, 4, 5, 6], [0, 3, 4, 5, 6],
            [1, 2, 3, 4, 5], [1, 2, 3, 4, 6], [1, 2, 3, 5, 6],
            [1, 2, 4, 5, 6], [1, 3, 4, 5, 6], [2, 3, 4, 5, 6]
        ], dtype=torch.long, device=self.device)
        
        # Pre-compute wheel pattern for straight detection (A-2-3-4-5)
        self.wheel_pattern = torch.tensor([0, 1, 2, 3, 12], dtype=torch.long, device=self.device)
        
        # Pre-compute arange for straight detection
        self.straight_arange = torch.arange(5, device=self.device)
    
    def evaluate_hands_batch(self, hole_cards_batch: torch.Tensor, 
                             community_cards_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate multiple poker hands in parallel on GPU
        
        Args:
            hole_cards_batch: [batch_size, 2, 2] - (batch, 2 hole cards, [suit, rank])
            community_cards_batch: [batch_size, 5, 2] - (batch, 5 community cards, [suit, rank])
        
        Returns:
            hand_ranks: [batch_size] - hand strength (0-9, higher is better)
            tiebreakers: [batch_size, 5] - sorted ranks for tiebreaking
        """
        # Combine hole cards and community cards
        all_cards = torch.cat([hole_cards_batch, community_cards_batch], dim=1)  # [batch_size, 7, 2]
        
        # Find best 5-card hand from 7 cards
        hand_ranks, tiebreakers = self._evaluate_best_five_cards_batch(all_cards)
        
        return hand_ranks, tiebreakers
    
    def _evaluate_best_five_cards_batch(self, all_cards: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        For each hand, evaluate all 21 possible 5-card combinations and pick best
        
        Args:
            all_cards: [batch_size, 7, 2] - 7 cards per hand [suit, rank]
        
        Returns:
            best_hand_ranks: [batch_size] - best hand rank for each hand
            best_tiebreakers: [batch_size, 5] - tiebreakers for best hand
        """
        batch_size = all_cards.shape[0]
        
        # Initialize best hands
        best_hand_ranks = torch.full((batch_size,), -1, dtype=torch.long, device=self.device)
        best_tiebreakers = torch.zeros((batch_size, 5), dtype=torch.long, device=self.device)
        
        # Evaluate all 21 combinations for each hand
        for combo_idx in range(21):
            combo = self.combinations[combo_idx]  # [5] - indices of 5 cards from 7
            
            # Select 5 cards for all hands in batch
            five_cards = all_cards[:, combo, :]  # [batch_size, 5, 2]
            
            # Evaluate these 5-card hands
            hand_ranks, tiebreakers = self._evaluate_five_cards_batch(five_cards)
            
            # Update best hands (vectorized comparison)
            is_better = hand_ranks > best_hand_ranks
            best_hand_ranks = torch.where(is_better, hand_ranks, best_hand_ranks)
            
            # Update tiebreakers where hand rank improved
            for i in range(5):
                best_tiebreakers[:, i] = torch.where(is_better, tiebreakers[:, i], best_tiebreakers[:, i])
            
            # For same rank, compare tiebreakers lexicographically
            same_rank = (hand_ranks == best_hand_ranks) & ~is_better
            if same_rank.any():
                # Compare tiebreakers element by element
                better_tiebreak = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                for i in range(5):
                    current_better = (tiebreakers[:, i] > best_tiebreakers[:, i]) & same_rank
                    current_same = (tiebreakers[:, i] == best_tiebreakers[:, i]) & same_rank
                    better_tiebreak = better_tiebreak | current_better
                    same_rank = current_same
                    if not same_rank.any():
                        break
                
                # Update if tiebreakers are better
                for i in range(5):
                    best_tiebreakers[:, i] = torch.where(better_tiebreak, tiebreakers[:, i], best_tiebreakers[:, i])
        
        return best_hand_ranks, best_tiebreakers
    
    def _evaluate_five_cards_batch(self, cards: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate exactly 5 cards for each hand in batch (vectorized)
        
        Args:
            cards: [batch_size, 5, 2] - 5 cards per hand [suit, rank]
        
        Returns:
            hand_ranks: [batch_size] - hand type (0-9)
            tiebreakers: [batch_size, 5] - ranks sorted by frequency then value
        """
        batch_size = cards.shape[0]
        
        suits = cards[:, :, 0]  # [batch_size, 5]
        ranks = cards[:, :, 1]  # [batch_size, 5]
        
        # Check for flush (all same suit)
        is_flush = self._check_flush_batch(suits)  # [batch_size]
        
        # Check for straight
        is_straight, straight_high = self._check_straight_batch(ranks)  # [batch_size], [batch_size]
        
        # Count rank frequencies and get sorted ranks
        rank_counts, sorted_ranks = self._count_ranks_batch(ranks)  # [batch_size, 13], [batch_size, 5]
        
        # Initialize hand ranks (all start as high card = 0)
        hand_ranks = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        tiebreakers = sorted_ranks.clone()
        
        # Determine hand types (check from highest to lowest)
        
        # Royal Flush: Flush + Straight + Ace high (rank 12)
        royal_flush = is_flush & is_straight & (straight_high == 12)
        hand_ranks = torch.where(royal_flush, torch.tensor(self.ROYAL_FLUSH, device=self.device), hand_ranks)
        
        # Straight Flush: Flush + Straight (but not royal)
        straight_flush = is_flush & is_straight & ~royal_flush
        hand_ranks = torch.where(straight_flush, torch.tensor(self.STRAIGHT_FLUSH, device=self.device), hand_ranks)
        
        # Four of a Kind: 4 cards same rank
        has_four = (rank_counts == 4).any(dim=1)
        hand_ranks = torch.where(has_four & (hand_ranks == 0), torch.tensor(self.FOUR_OF_A_KIND, device=self.device), hand_ranks)
        
        # Full House: 3 of one rank + 2 of another
        has_three = (rank_counts == 3).any(dim=1)
        has_two = (rank_counts == 2).any(dim=1)
        full_house = has_three & has_two
        hand_ranks = torch.where(full_house & (hand_ranks == 0), torch.tensor(self.FULL_HOUSE, device=self.device), hand_ranks)
        
        # Flush: All same suit (but not straight)
        hand_ranks = torch.where(is_flush & ~is_straight & (hand_ranks == 0), torch.tensor(self.FLUSH, device=self.device), hand_ranks)
        
        # Straight: Sequential ranks (but not flush)
        hand_ranks = torch.where(is_straight & ~is_flush & (hand_ranks == 0), torch.tensor(self.STRAIGHT, device=self.device), hand_ranks)
        
        # Three of a Kind: 3 same rank (but not full house)
        hand_ranks = torch.where(has_three & ~has_two & (hand_ranks == 0), torch.tensor(self.THREE_OF_A_KIND, device=self.device), hand_ranks)
        
        # Two Pair: 2 pairs
        num_pairs = (rank_counts == 2).sum(dim=1)
        two_pair = num_pairs >= 2
        hand_ranks = torch.where(two_pair & (hand_ranks == 0), torch.tensor(self.TWO_PAIR, device=self.device), hand_ranks)
        
        # Pair: Exactly 1 pair
        one_pair = num_pairs == 1
        hand_ranks = torch.where(one_pair & (hand_ranks == 0), torch.tensor(self.PAIR, device=self.device), hand_ranks)
        
        # High Card: Default (hand_ranks already 0)

        # Straights (and straight flushes) are ranked by their top card only; the wheel's top card is the 5.
        straight_tb = torch.zeros_like(tiebreakers)
        straight_tb[:, 0] = straight_high
        tiebreakers = torch.where(is_straight.unsqueeze(1), straight_tb, tiebreakers)

        return hand_ranks, tiebreakers
    
    def _check_flush_batch(self, suits: torch.Tensor) -> torch.Tensor:
        """
        Check for flush in batch (all 5 cards same suit)
        
        Args:
            suits: [batch_size, 5] - suit for each card
        
        Returns:
            is_flush: [batch_size] - boolean tensor
        """
        first_suit = suits[:, 0:1]  # [batch_size, 1]
        all_same = (suits == first_suit).all(dim=1)  # [batch_size]
        return all_same
    
    def _check_straight_batch(self, ranks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Check for straight in batch (5 sequential ranks)
        
        Args:
            ranks: [batch_size, 5] - rank for each card
        
        Returns:
            is_straight: [batch_size] - boolean tensor
            high_card: [batch_size] - highest card in straight
        """
        batch_size = ranks.shape[0]
        
        # Sort ranks for each hand
        sorted_ranks, _ = torch.sort(ranks, dim=1)  # [batch_size, 5]
        
        # Check if ranks are consecutive: sorted_ranks[i] = sorted_ranks[0] + i
        expected = sorted_ranks[:, 0:1] + self.straight_arange.unsqueeze(0)  # [batch_size, 5]
        is_consecutive = (sorted_ranks == expected).all(dim=1)  # [batch_size]
        
        # Check for wheel (A-2-3-4-5): sorted ranks = [0, 1, 2, 3, 12]
        wheel_pattern_expanded = self.wheel_pattern.unsqueeze(0).expand(batch_size, -1)  # [batch_size, 5]
        is_wheel = (sorted_ranks == wheel_pattern_expanded).all(dim=1)  # [batch_size]
        
        # Combine: straight if consecutive OR wheel
        is_straight = is_consecutive | is_wheel
        
        # High card: for wheel it's 5 (rank 3), otherwise highest rank
        high_card = torch.where(is_wheel, torch.tensor(3, device=self.device), sorted_ranks[:, -1])
        
        return is_straight, high_card
    
    def _count_ranks_batch(self, ranks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Count rank frequencies and sort ranks by frequency then value
        
        Args:
            ranks: [batch_size, 5] - rank for each card (0-12)
        
        Returns:
            rank_counts: [batch_size, 13] - count of each rank (0-12)
            sorted_ranks: [batch_size, 5] - ranks sorted by frequency (desc) then value (desc)
        """
        batch_size = ranks.shape[0]
        
        # Count occurrences of each rank (0-12)
        rank_counts = torch.zeros(batch_size, 13, dtype=torch.float32, device=self.device)
        rank_counts.scatter_add_(1, ranks, torch.ones_like(ranks, dtype=torch.float32))
        
        # Create sorting key: frequency * 100 + rank value
        # This ensures we sort by frequency first, then by rank value
        rank_values = torch.arange(13, device=self.device).unsqueeze(0).expand(batch_size, -1)
        sorting_key = rank_counts * 100 + rank_values  # [batch_size, 13]
        
        # Sort in descending order
        _, sorted_indices = torch.sort(sorting_key, dim=1, descending=True)  # [batch_size, 13]
        
        # Take top 5 as tiebreakers
        sorted_ranks = sorted_indices[:, :5]  # [batch_size, 5]
        
        return rank_counts, sorted_ranks