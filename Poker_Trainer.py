import torch
import torch.nn as nn
import torch.nn.functional as F
from Poker_Game import PokerGame
from Hand_Strength_Evaluator import HandStrengthEvaluator
import random
import numpy as np

class PokerTrainer:
    def __init__(self, strategy_net, value_net, learning_rate=1e-4):
        self.strategy_net = strategy_net
        self.value_net = value_net

        self.strategy_optimizer = torch.optim.Adam(
            strategy_net.parameters(), lr=learning_rate
        )

        self.value_optimizer = torch.optim.Adam(
            value_net.parameters(), lr=learning_rate
        )

        self.experience_buffer = []
        self.strength_evaluator = HandStrengthEvaluator()

    def collect_experience(self, num_games=100):
        """Collect experience by playing games"""
        for _ in range(num_games):
            game = PokerGame(num_players=2)
            game_experience = self.play_single_game(game)
            self.experience_buffer.extend(game_experience)

    def play_single_game(self, game):
        """Play a single game and collect experience"""
        game.start_new_hand()
        experience = []

        while not game.is_hand_complete():
            current_player_id = game.current_player
            game_state = game.get_game_state(current_player_id)
            legal_actions = game.get_legal_actions(current_player_id)

            if not legal_actions:
                break

            # Get hand tier and guidance
            tier, tier_details = game.get_hand_tier(current_player_id)
            equity = game.get_equity(current_player_id)
            tier_guidance = self.strength_evaluator.get_tier_guidance(tier, legal_actions, equity)

            # Get action from network (with tier guidance and exploration)
            action, bet_amount, action_info = self.strategy_net.get_action(
                {key: value.unsqueeze(0) for key, value in game_state.items() if key != 'legal_actions'},
                legal_actions,
                deterministic=False,
                exploration_rate=0.25,  # Increased to 25% random exploration
                tier_guidance=tier_guidance,
                guidance_weight=0.2  # Reduced to 20% guidance weight
            )

            # Store experience
            experience.append({
                'game_state': game_state,
                'action': action,
                'bet_amount': bet_amount,
                'player_id': current_player_id,
                'action_probs': action_info['action_probs'],
                'legal_actions': legal_actions
            })

            # Apply action to game
            game.apply_action(current_player_id, action, bet_amount)

            # Move to next player or next betting round
            if game.is_betting_round_complete():
                if game.betting_round < 4:
                    game.advance_to_next_betting_round()
                else:
                    break
            else:
                game.current_player = self.get_next_active_player(game)

        # Calculate final rewards
        result = game.determine_winner()
        final_rewards = self.calculate_final_rewards(game, result)

        # Add rewards to experience
        for exp in experience:
            exp['reward'] = final_rewards[exp['player_id']]

        return experience

    def get_next_active_player(self, game):
        """Get next active player in turn order"""
        for i in range(1, game.num_players + 1):
            next_player = (game.current_player + i) % game.num_players
            if not game.players[next_player].is_folded:
                return next_player
        return game.current_player

    def calculate_final_rewards(self, game, result):
        """Calculate final rewards for all players"""
        rewards = {}
        
        # Calculate profit/loss for each player
        for player in game.players:
            # Reward is current stack minus starting stack
            profit = player.stack - player.starting_stack
            rewards[player.player_id] = profit

        return rewards

    def train_networks(self, batch_size=32, num_epochs=10):
        """Train both strategy and value networks"""
        if len(self.experience_buffer) < batch_size:
            return

        for epoch in range(num_epochs):
            # Sample batch
            batch = random.sample(self.experience_buffer, batch_size)

            # Train strategy network
            self.train_strategy_network(batch)

            # Train value network
            self.train_value_network(batch)

    def train_strategy_network(self, batch):
        """Train strategy network using policy gradient"""
        self.strategy_optimizer.zero_grad()
        total_loss = 0

        for experience in batch:
            # Prepare game state
            game_state = {}
            for key, value in experience['game_state'].items():
                if key != 'legal_actions':
                    game_state[key] = value.unsqueeze(0)

            # Get network output
            action_probs, bet_size_probs = self.strategy_net(game_state)

            # Calculate policy gradient loss
            action_idx = experience['action'].value
            action_prob = action_probs[0, action_idx]

            # Normalize reward to prevent one player from dominating
            reward = experience['reward']
            normalized_reward = reward / (abs(reward) + 10.0)  # Soften extreme rewards
            
            loss = -torch.log(action_prob + 1e-8) * normalized_reward

            total_loss += loss

        # Average loss and backpropagate
        avg_loss = total_loss / len(batch)
        avg_loss.backward()
        self.strategy_optimizer.step()

    def train_value_network(self, batch):
        """Train value network"""
        self.value_optimizer.zero_grad()
        total_loss = 0

        for experience in batch:
            # Prepare game state
            game_state = {}
            for key, value in experience['game_state'].items():
                if key != 'legal_actions':
                    game_state[key] = value.unsqueeze(0)

            # Get value prediction
            predicted_value = self.value_net(game_state)

            # Calculate MSE loss with actual reward
            target_value = torch.tensor([experience['reward']], dtype=torch.float32)
            loss = F.mse_loss(predicted_value, target_value)

            total_loss += loss

        # Average loss and backpropagate
        avg_loss = total_loss / len(batch)
        avg_loss.backward()
        self.value_optimizer.step()

    def train(self, num_iterations=100):
        """Main training loop"""
        print(f"🎰 Starting poker training for {num_iterations} iterations...\n")
        
        for iteration in range(num_iterations):
            # Collect experience
            self.collect_experience(num_games=20)

            # Train networks
            self.train_networks()

            # Clear old experience (to prevent overfitting)
            if len(self.experience_buffer) > 10000:
                self.experience_buffer = self.experience_buffer[-5000:]

            # Print progress
            if (iteration + 1) % 100 == 0:
                # Calculate metrics from recent experience
                recent_exp = self.experience_buffer[-1000:]
                
                # Separate by player
                p0_rewards = [exp['reward'] for exp in recent_exp if exp['player_id'] == 0]
                p1_rewards = [exp['reward'] for exp in recent_exp if exp['player_id'] == 1]
                
                # Calculate fold rate
                fold_actions = [exp for exp in recent_exp if exp['action'].value == 0]
                fold_rate = len(fold_actions) / len(recent_exp) * 100
                
                # Calculate average absolute reward (shows activity level)
                avg_abs_reward = np.mean([abs(exp['reward']) for exp in recent_exp])
                
                print(f"✓ Iteration {iteration + 1}/{num_iterations}")
                print(f"   Avg Reward P0: {np.mean(p0_rewards):.2f} | P1: {np.mean(p1_rewards):.2f}")
                print(f"   Fold Rate: {fold_rate:.1f}% | Avg Pot Size: ${avg_abs_reward:.2f}")
        
        print(f"\n✅ Training complete! Models ready to use.\n")

    def save_models(self, strategy_path='strategy_model.pth', value_path='value_model.pth'):
        """Save trained models"""
        torch.save(self.strategy_net.state_dict(), strategy_path)
        torch.save(self.value_net.state_dict(), value_path)
        print(f"💾 Models saved: {strategy_path}, {value_path}")

    def load_models(self, strategy_path='strategy_model.pth', value_path='value_model.pth'):
        """Load trained models"""
        self.strategy_net.load_state_dict(torch.load(strategy_path))
        self.value_net.load_state_dict(torch.load(value_path))
        print(f"📂 Models loaded: {strategy_path}, {value_path}")