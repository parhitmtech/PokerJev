import torch
import torch.nn as nn
import torch.nn.functional as F
from Game_data_structures import Action, Card, Deck, Player
from typing import Dict, List, Optional

class PokerStrategyNetwork(nn.Module):
    def __init__(self, hidden_size=4096, num_players=2, enable_cfr=False):  
        super().__init__()

        # Input dimensions 
        self.hole_cards_dim = 52
        self.community_cards_dim = 52
        self.betting_history_dim = 100
        self.position_dim = num_players
        self.pot_stack_dim = 5

        # MUCH LARGER encoders
        self.hole_cards_encoder = nn.Sequential(
            nn.Linear(self.hole_cards_dim, 512),  # ← 512 instead of 64
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 512),  # ← Added layer
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.community_cards_encoder = nn.Sequential(
            nn.Linear(self.community_cards_dim, 512),  # ← 512 instead of 64
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 512),  # ← Added layer
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.betting_history_encoder = nn.Sequential(
            nn.Linear(self.betting_history_dim, 1024),  # ← 1024 instead of 128
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),  # ← Added layer
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.position_encoder = nn.Embedding(num_players, 256)  # ← 256 instead of 32

        # MASSIVE main network
        total_input_dim = 512 + 512 + 1024 + 256 + self.pot_stack_dim

        self.main_network = nn.Sequential(
            nn.Linear(total_input_dim, hidden_size),  # 4096
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),  # 4096
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),  # 4096 ← Added layer
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),  # 2048
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, hidden_size // 4),  # 1024 ← Added layer
            nn.ReLU()
        )

        # Larger output heads
        self.action_head = nn.Linear(hidden_size // 4, 3)
        self.bet_size_head = nn.Linear(hidden_size // 4, 10)

        # CFR-specific outputs
        self.enable_cfr = enable_cfr
        if (enable_cfr):
            self.regret_head = nn.Linear(hidden_size // 4, 3)
            self.cumulative_strategy_head = nn.Linear(hidden_size // 4, 3)

    def forward(self, game_state):
        # Process each input component
        hole_features = self.hole_cards_encoder(game_state['hole_cards'])
        community_features = self.community_cards_encoder(game_state['community_cards'])
        betting_features = self.betting_history_encoder(game_state['betting_history'])
        position_features = self.position_encoder(game_state['position']).squeeze(1)
        pot_features = game_state['pot_stack_info']

        # Concatenate all features
        combined_features = torch.cat([
            hole_features, community_features, betting_features, 
            position_features, pot_features
        ], dim=-1)

        # Main network forward pass
        main_output = self.main_network(combined_features)

        # Get action probabilities and bet sizes
        action_logits = self.action_head(main_output)
        bet_size_logits = self.bet_size_head(main_output)

        # Apply softmax 
        action_probs = F.softmax(action_logits, dim=-1)
        bet_size_probs = F.softmax(bet_size_logits, dim=-1)

        return action_probs, bet_size_probs
    
    def get_action(self, game_state, legal_actions, deterministic=False, exploration_rate=0.0, 
                   tier_guidance: Optional[Dict[Action, float]] = None, guidance_weight=0.3):
        """
        Get action from the network, respecting legal actions
        
        Args:
            tier_guidance: Optional probability distribution from hand tier (soft guidance)
            guidance_weight: How much to weight tier guidance (0.0 = ignore, 1.0 = follow strictly)
        """
        action_probs, bet_size_probs = self.forward(game_state)

        # mask illegal actions
        action_mask = torch.zeros_like(action_probs) 
        for action in legal_actions:
            action_mask[:, action.value] = 1

        # Apply mask and normalize
        masked_probs = action_probs * action_mask 
        masked_probs = masked_probs / (masked_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Apply tier guidance (soft guidance, not hard rules)
        if tier_guidance is not None and guidance_weight > 0:
            # Convert tier guidance to tensor
            guidance_tensor = torch.zeros_like(action_probs)
            for action, prob in tier_guidance.items():
                guidance_tensor[:, action.value] = prob
            
            # Blend neural network output with tier guidance
            masked_probs = (1 - guidance_weight) * masked_probs + guidance_weight * guidance_tensor
            masked_probs = masked_probs / (masked_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Add exploration noise during training
        if not deterministic and exploration_rate > 0:
            uniform_probs = action_mask / action_mask.sum(dim=-1, keepdim=True)
            masked_probs = (1 - exploration_rate) * masked_probs + exploration_rate * uniform_probs

        if deterministic:
            action_idx = torch.argmax(masked_probs, dim=-1)
        else:
            action_idx = torch.multinomial(masked_probs, 1).squeeze(-1)

        # Convert back to Action enum
        action = Action(action_idx.item())

        # Get bet size if raising 
        if action == Action.RAISE:
            if deterministic:
                bet_size_idx = torch.argmax(bet_size_probs, dim=-1)
            else:
                bet_size_idx = torch.multinomial(bet_size_probs, 1).squeeze(-1)

            # Convert bet size index to actual amount
            # Smaller, more reasonable bet sizes
            bet_sizes = [10, 15, 20, 30, 40, 50, 75, 100, 150, 200]
            bet_amount = bet_sizes[bet_size_idx.item()]
        else:
            bet_amount = 0

        return action, bet_amount, {
            'action_probs': masked_probs,
            'bet_size_probs': bet_size_probs
        }