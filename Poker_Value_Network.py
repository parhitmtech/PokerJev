import torch
import torch.nn as nn
import torch.nn.functional as F
from Game_data_structures import Action, Card, Deck, Player

class PokerValueNetwork(nn.Module):
    import torch
import torch.nn as nn
import torch.nn.functional as F
from Game_data_structures import Action, Card, Deck, Player

class PokerValueNetwork(nn.Module):
    def __init__(self, hidden_size=4096, num_players=2):  # ← MASSIVE: 4096 instead of 512!
        super().__init__()

        # Input dimensions 
        self.hole_cards_dim = 52
        self.community_cards_dim = 52
        self.betting_history_dim = 100
        self.position_dim = num_players
        self.pot_stack_dim = 5

        # MUCH LARGER hole cards encoder (2 layers, 512 units each)
        self.hole_cards_encoder = nn.Sequential(
            nn.Linear(self.hole_cards_dim, 512),  # ← 512 instead of 64
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 512),  # ← Added second layer
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # MUCH LARGER community cards encoder (2 layers, 512 units each)
        self.community_cards_encoder = nn.Sequential(
            nn.Linear(self.community_cards_dim, 512),  # ← 512 instead of 64
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 512),  # ← Added second layer
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # MUCH LARGER betting history encoder (2 layers, 1024 units each)
        self.betting_history_encoder = nn.Sequential(
            nn.Linear(self.betting_history_dim, 1024),  # ← 1024 instead of 128
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),  # ← Added second layer
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # MUCH LARGER position embedding
        self.position_encoder = nn.Embedding(num_players, 256)  # ← 256 instead of 32

        # Value network - MASSIVE AND DEEP
        total_input_dim = 512 + 512 + 1024 + 256 + self.pot_stack_dim  # = 2309

        self.value_network = nn.Sequential(
            # Layer 1: 2309 → 4096
            nn.Linear(total_input_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 2: 4096 → 4096
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 3: 4096 → 4096 (ADDED LAYER)
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 4: 4096 → 2048
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 5: 2048 → 1024 (ADDED LAYER)
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 6: 1024 → 512 (ADDED LAYER)
            nn.Linear(hidden_size // 4, hidden_size // 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Final layer: 512 → 1 (value estimate)
            nn.Linear(hidden_size // 8, 1)
        )

    def forward(self, game_state):
        # Process inputs through larger encoders
        hole_features = self.hole_cards_encoder(game_state['hole_cards'])  # [batch, 512]
        community_features = self.community_cards_encoder(game_state['community_cards'])  # [batch, 512]
        betting_features = self.betting_history_encoder(game_state['betting_history'])  # [batch, 1024]
        position_features = self.position_encoder(game_state['position']).squeeze(1)  # [batch, 256]
        pot_features = game_state['pot_stack_info']  # [batch, 5]

        # Concatenate all features
        combined_features = torch.cat([
            hole_features, 
            community_features, 
            betting_features, 
            position_features, 
            pot_features
        ], dim=-1)  # [batch, 2309]

        # Pass through massive value network
        value = self.value_network(combined_features)  # [batch, 1]

        return value.squeeze(-1)  # [batch] - Remove last dimension
