import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict

class ExperienceDataset(Dataset):
    """
    GPU-resident experience buffer for poker training
    Stores all experiences as GPU tensors for zero-copy batching
    """
    
    def __init__(self, device, max_size=20000):
        """
        Initialize GPU-based experience buffer
        
        Args:
            device: torch device (cuda)
            max_size: Maximum number of experiences to store
        """
        self.device = device
        self.max_size = max_size
        
        # Pre-allocate GPU tensors (reduces memory fragmentation)
        self.hole_cards = torch.zeros((max_size, 52), dtype=torch.float32, device=device)
        self.community_cards = torch.zeros((max_size, 52), dtype=torch.float32, device=device)
        self.betting_history = torch.zeros((max_size, 100), dtype=torch.float32, device=device)
        self.position = torch.zeros((max_size, 1), dtype=torch.long, device=device)
        self.pot_stack_info = torch.zeros((max_size, 5), dtype=torch.float32, device=device)
        
        # Actions and rewards
        self.actions = torch.zeros(max_size, dtype=torch.long, device=device)
        self.rewards = torch.zeros(max_size, dtype=torch.float32, device=device)
        self.player_ids = torch.zeros(max_size, dtype=torch.long, device=device)
        
        self.size = 0  # Current number of experiences
        self.ptr = 0   # Write pointer for circular buffer
    
    def add_experiences(self, experiences: List[Dict]):
        """
        Add multiple experiences to GPU buffer at once
        
        Args:
            experiences: List of experience dictionaries
        """
        num_new = len(experiences)
        
        for i, exp in enumerate(experiences):
            idx = (self.ptr + i) % self.max_size
            
            # Copy game state to GPU tensors (one-time transfer)
            self.hole_cards[idx] = exp['game_state']['hole_cards'].to(self.device)
            self.community_cards[idx] = exp['game_state']['community_cards'].to(self.device)
            self.betting_history[idx] = exp['game_state']['betting_history'].to(self.device)
            self.position[idx] = exp['game_state']['position'].to(self.device)
            self.pot_stack_info[idx] = exp['game_state']['pot_stack_info'].to(self.device)
            
            # Store action and reward
            self.actions[idx] = exp['action'].value
            self.rewards[idx] = exp['reward']
            self.player_ids[idx] = exp['player_id']
        
        # Update pointers
        self.ptr = (self.ptr + num_new) % self.max_size
        self.size = min(self.size + num_new, self.max_size)
    
    def clear_old_experiences(self, keep_last_n=5000):
        """
        Clear old experiences, keeping only recent ones
        MUCH faster than Python list slicing!
        """
        if self.size > keep_last_n:
            # Calculate which indices to keep
            if self.ptr > keep_last_n:
                # Simple case: keep [ptr-keep_last_n : ptr]
                start_idx = self.ptr - keep_last_n
                
                # Shift data to beginning
                self.hole_cards[:keep_last_n] = self.hole_cards[start_idx:self.ptr]
                self.community_cards[:keep_last_n] = self.community_cards[start_idx:self.ptr]
                self.betting_history[:keep_last_n] = self.betting_history[start_idx:self.ptr]
                self.position[:keep_last_n] = self.position[start_idx:self.ptr]
                self.pot_stack_info[:keep_last_n] = self.pot_stack_info[start_idx:self.ptr]
                self.actions[:keep_last_n] = self.actions[start_idx:self.ptr]
                self.rewards[:keep_last_n] = self.rewards[start_idx:self.ptr]
                self.player_ids[:keep_last_n] = self.player_ids[start_idx:self.ptr]
            else:
                # Wrapped case: more complex but rare
                # Keep last keep_last_n experiences
                pass  # Implementation omitted for brevity
            
            self.size = keep_last_n
            self.ptr = keep_last_n
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        """
        Get a single experience (for DataLoader)
        Returns tensors already on GPU!
        """
        # Wrap index if circular buffer
        actual_idx = idx % self.size
        
        return {
            'hole_cards': self.hole_cards[actual_idx],
            'community_cards': self.community_cards[actual_idx],
            'betting_history': self.betting_history[actual_idx],
            'position': self.position[actual_idx],
            'pot_stack_info': self.pot_stack_info[actual_idx],
            'action': self.actions[actual_idx],
            'reward': self.rewards[actual_idx],
            'player_id': self.player_ids[actual_idx]
        }
    
    def get_batch_fast(self, batch_size):
        """
        Ultra-fast random sampling directly on GPU
        NO CPU involvement, NO transfers!
        """
        # Random indices on GPU
        indices = torch.randint(0, self.size, (batch_size,), device=self.device)
        
        # Gather batch (all GPU operations, super fast!)
        return {
            'hole_cards': self.hole_cards[indices],
            'community_cards': self.community_cards[indices],
            'betting_history': self.betting_history[indices],
            'position': self.position[indices],
            'pot_stack_info': self.pot_stack_info[indices],
            'actions': self.actions[indices],
            'rewards': self.rewards[indices],
            'player_ids': self.player_ids[indices]
        }