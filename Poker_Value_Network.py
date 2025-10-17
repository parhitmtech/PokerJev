import torch
import torch.nn as nn
import torch.nn.functional as F
from Game_data_structures import Action, Card, Deck, Player

class PokerValueNetwork(nn.Module):
    def __init__(self, hidden_size=512, num_players=512):
        super().__init__()

        # Input dimensions 
        self.hole_cards_dim = 52
        self.community_cards_dim = 52
        self.betting_history_dim = 100
        self.position_dim = num_players
        self.pot_stack_dim = 5

        # Input processing layers
        self.hole_cards_encoder = nn.Sequential(
            nn.Linear(self.hole_cards_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.community_cards_encoder = nn.Sequential(
            nn.Linear(self.community_cards_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.betting_history_encoder = nn.Sequential(
            nn.Linear(self.betting_history_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.position_encoder = nn.Embedding(num_players, 32)

        # Value network
        total_input_dim = 64 + 64 + 128 + 32 + self.pot_stack_dim

        self.value_network = nn.Sequential(
            nn.Linear(total_input_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1) # Single value output
        )

    def forward(self, game_state):
        # Process inputs (same as strategy network)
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

        # Get value estimate
        value = self.value_network(combined_features)

        return value.squeeze(-1) # Remove last dimension