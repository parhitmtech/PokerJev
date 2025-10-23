import torch
import torch.nn as nn
import torch.nn.functional as F
from Poker_Game import PokerGame
from Hand_Strength_Evaluator import HandStrengthEvaluator
from Experience_Dataset import ExperienceDataset
import torch.multiprocessing as mp
import random
import numpy as np

class PokerTrainer:
    def __init__(self, strategy_net, value_net, learning_rate=1e-4, enable_cfr=False):
        # GPU Setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"🎮 GPU Device: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # Move networks to GPU
        self.strategy_net = strategy_net.to(self.device)
        self.value_net = value_net.to(self.device)

        # # Share networks across processes for multiprocessing
        # self.strategy_net.share_memory()
        # self.value_net.share_memory()

        self.strategy_optimizer = torch.optim.Adam(
            strategy_net.parameters(), lr=learning_rate
        )
        self.value_optimizer = torch.optim.Adam(
            value_net.parameters(), lr=learning_rate
        )

        # GPU-resident experience buffer
        self.experience_buffer = ExperienceDataset(device=self.device, max_size=20000)
        
        self.strength_evaluator = HandStrengthEvaluator()
        
        # CFR components (if needed for future)
        self.enable_cfr = enable_cfr
        if enable_cfr:
            self.cfr_buffer = []
            self.cfr_iterations = 0

    def collect_experience(self, num_games=100, num_workers=8, use_parallel=True):
        """
        Collect experience by playing games
        
        Args:
            num_games: Total number of games to simulate
            num_workers: Number of parallel workers (CPU cores)
            use_parallel: If True, use multiprocessing; if False, use sequential
        """
        if use_parallel and num_workers > 1:
            self._collect_experience_parallel(num_games, num_workers)
        else:
            self._collect_experience_sequential(num_games)
    
    def _collect_experience_sequential(self, num_games):
        """Original sequential collection (for comparison/debugging)"""
        all_experiences = []
        for _ in range(num_games):
            game = PokerGame(num_players=2, device=self.device)
            game_experience = self.play_single_game(game)
            all_experiences.extend(game_experience)
        
        self.experience_buffer.add_experiences(all_experiences)
    
    def _collect_experience_parallel(self, num_games, num_workers):
        """Parallel game collection using multiprocessing"""
        # Calculate games per worker
        games_per_worker = num_games // num_workers
        remainder = num_games % num_workers
        
        # Get network state dict - CONVERT TO CPU AND CLONE!
        # This ensures it's a plain dict, not a shared memory object
        strategy_state = {k: v.cpu().clone() for k, v in self.strategy_net.state_dict().items()}
        
        # Create arguments for each worker
        worker_args = []
        for i in range(num_workers):
            worker_games = games_per_worker + (1 if i < remainder else 0)
            worker_args.append((
                i,  # worker_id
                worker_games,  # num_games for this worker
                self.device,  # device
                strategy_state,  # network state dict (now a proper dict!)
            ))
        
        # Run workers in parallel
        try:
            ctx = mp.get_context('spawn')
            with ctx.Pool(num_workers) as pool:
                results = pool.starmap(
                    self._worker_simulate_games,
                    worker_args
                )
            
            # Combine all experiences
            all_experiences = []
            for worker_experiences in results:
                all_experiences.extend(worker_experiences)
            
            # Add to GPU buffer
            self.experience_buffer.add_experiences(all_experiences)
            
        except Exception as e:
            print(f"⚠️  Parallel collection failed: {e}")
            print("   Falling back to sequential collection...")
            self._collect_experience_sequential(num_games)
    
    @staticmethod
    def _worker_simulate_games(worker_id, num_games, device, strategy_state):
        """
        Static method: Worker function that runs in separate process
        
        Args:
            worker_id: ID of this worker
            num_games: Number of games this worker should simulate
            device: PyTorch device (cuda/cpu)
            strategy_state: State dict from main network (trained weights)
        
        Returns:
            List of experience dictionaries
        """
        # Import here to avoid pickling issues
        from Poker_Strategy_Network import PokerStrategyNetwork
        from Poker_Game import PokerGame
        from Hand_Strength_Evaluator import HandStrengthEvaluator
        import torch
        
        # Create SMALLER network (512 instead of 4096) to save memory!
        # Workers don't need huge networks for inference
        strategy_net = PokerStrategyNetwork(hidden_size=512, num_players=2)
        
        # Load the trained weights from main network
        # strict=False allows loading even if sizes don't match perfectly
        try:
            strategy_net.load_state_dict(strategy_state, strict=False)
        except Exception as e:
            # If loading fails, just use untrained network
            print(f"Worker {worker_id}: Warning - couldn't load weights: {e}")
        
        strategy_net = strategy_net.to(device)
        strategy_net.eval()  # Inference mode only
        
        strength_evaluator = HandStrengthEvaluator()
        
        all_experiences = []
        
        for game_idx in range(num_games):
            game = PokerGame(num_players=2, device=device)
            game.start_new_hand()
            
            game_experiences = []
            
            while not game.is_hand_complete():
                current_player_id = game.current_player
                game_state = game.get_game_state(current_player_id)
                legal_actions = game.get_legal_actions(current_player_id)

                if not legal_actions:
                    break

                # Get hand tier and guidance
                tier, tier_details = game.get_hand_tier(current_player_id)
                equity = game.get_equity(current_player_id)
                tier_guidance = strength_evaluator.get_tier_guidance(tier, legal_actions, equity)

                # Move tensors to GPU for inference
                game_state_gpu = {
                    key: value.unsqueeze(0).to(device) 
                    for key, value in game_state.items() 
                    if key != 'legal_actions'
                }

                # Get action from network
                with torch.no_grad():
                    action, bet_amount, action_info = strategy_net.get_action(
                        game_state_gpu,
                        legal_actions,
                        deterministic=False,
                        exploration_rate=0.25,
                        tier_guidance=tier_guidance,
                        guidance_weight=0.2
                    )

                # Store experience (CPU tensors)
                game_experiences.append({
                    'game_state': game_state,
                    'action': action,
                    'bet_amount': bet_amount,
                    'player_id': current_player_id,
                    'action_probs': action_info['action_probs'].cpu(),
                    'legal_actions': legal_actions
                })

                # Apply action
                game.apply_action(current_player_id, action, bet_amount)

                # Move to next player or next betting round
                if game.is_betting_round_complete():
                    if game.betting_round < 4:
                        game.advance_to_next_betting_round()
                    else:
                        break
                else:
                    # Get next active player
                    for i in range(1, game.num_players + 1):
                        next_player = (game.current_player + i) % game.num_players
                        if not game.players[next_player].is_folded:
                            game.current_player = next_player
                            break

            # Calculate final rewards
            result = game.determine_winner()
            final_rewards = {}
            for player in game.players:
                profit = player.stack - player.starting_stack
                final_rewards[player.player_id] = profit

            # Add rewards to experiences
            for exp in game_experiences:
                exp['reward'] = final_rewards[exp['player_id']]
            
            all_experiences.extend(game_experiences)
        
        return all_experiences

    def play_single_game(self, game):
        """Play a single game and collect experience (sequential version for compatibility)"""
        game.start_new_hand()
        experience = []

        while not game.is_hand_complete():
            current_player_id = game.current_player
            game_state = game.get_game_state(current_player_id)
            legal_actions = game.get_legal_actions(current_player_id)

            if not legal_actions:
                break

            tier, tier_details = game.get_hand_tier(current_player_id)
            equity = game.get_equity(current_player_id)
            tier_guidance = self.strength_evaluator.get_tier_guidance(tier, legal_actions, equity)

            game_state_gpu = {
                key: value.unsqueeze(0).to(self.device) 
                for key, value in game_state.items() 
                if key != 'legal_actions'
            }

            with torch.no_grad():
                action, bet_amount, action_info = self.strategy_net.get_action(
                    game_state_gpu,
                    legal_actions,
                    deterministic=False,
                    exploration_rate=0.25,
                    tier_guidance=tier_guidance,
                    guidance_weight=0.2
                )

            experience.append({
                'game_state': game_state,
                'action': action,
                'bet_amount': bet_amount,
                'player_id': current_player_id,
                'action_probs': action_info['action_probs'].cpu(),
                'legal_actions': legal_actions
            })

            game.apply_action(current_player_id, action, bet_amount)

            if game.is_betting_round_complete():
                if game.betting_round < 4:
                    game.advance_to_next_betting_round()
                else:
                    break
            else:
                game.current_player = self.get_next_active_player(game)

        result = game.determine_winner()
        final_rewards = self.calculate_final_rewards(game, result)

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
        for player in game.players:
            profit = player.stack - player.starting_stack
            rewards[player.player_id] = profit
        return rewards

    def train_networks(self, batch_size=2048, num_updates=20):
        """Train both strategy and value networks"""
        if len(self.experience_buffer) < batch_size:
            return

        for update in range(num_updates):
            # Sample batch (GPU operation, very fast!)
            batch = self.experience_buffer.get_batch_fast(batch_size)

            # Train both networks
            self.train_strategy_network_fast(batch)
            self.train_value_network_fast(batch)

    def train_strategy_network_fast(self, batch):
        """Train strategy network - OPTIMIZED for GPU tensor batches"""
        self.strategy_optimizer.zero_grad()
        
        # Batch is already a dict of GPU tensors!
        game_state_batch = {
            'hole_cards': batch['hole_cards'],
            'community_cards': batch['community_cards'],
            'betting_history': batch['betting_history'],
            'position': batch['position'],
            'pot_stack_info': batch['pot_stack_info']
        }
        
        # Forward pass
        action_probs, bet_size_probs = self.strategy_net(game_state_batch)
        
        # Get actions and rewards (already on GPU!)
        action_indices = batch['actions']
        rewards = batch['rewards']
        
        # Normalize rewards
        normalized_rewards = rewards / (torch.abs(rewards) + 10.0)
        
        # Gather action probabilities
        selected_action_probs = action_probs.gather(1, action_indices.unsqueeze(1)).squeeze(1)
        
        # Calculate loss
        loss = -torch.log(selected_action_probs + 1e-8) * normalized_rewards
        avg_loss = loss.mean()
        
        # Backpropagate
        avg_loss.backward()
        self.strategy_optimizer.step()

    def train_value_network_fast(self, batch):
        """Train value network - OPTIMIZED for GPU tensor batches"""
        self.value_optimizer.zero_grad()
        
        # Batch is already a dict of GPU tensors!
        game_state_batch = {
            'hole_cards': batch['hole_cards'],
            'community_cards': batch['community_cards'],
            'betting_history': batch['betting_history'],
            'position': batch['position'],
            'pot_stack_info': batch['pot_stack_info']
        }
        
        # Forward pass
        predicted_values = self.value_net(game_state_batch)
        
        # Get target values (already on GPU!)
        target_values = batch['rewards']
        
        # Calculate MSE loss
        loss = F.mse_loss(predicted_values, target_values)
        
        # Backpropagate
        loss.backward()
        self.value_optimizer.step()

    def train(self, num_iterations=100, num_workers=8):
        """Main training loop with parallel game collection"""
        print(f"\n🎰 Starting poker training for {num_iterations} iterations...")
        print(f"📊 Training on: {self.device}")
        print(f"👷 Using {num_workers} parallel workers for game collection\n")
        
        for iteration in range(num_iterations):
            # Parallel game collection (MUCH FASTER!)
            self.collect_experience(num_games=100, num_workers=num_workers, use_parallel=True)

            # Train networks (GPU-accelerated)
            self.train_networks(batch_size=2048, num_updates=20)

            # Clear old experience
            if len(self.experience_buffer) > 10000:
                self.experience_buffer.clear_old_experiences(keep_last_n=5000)

            # GPU memory management
            if torch.cuda.is_available() and (iteration + 1) % 50 == 0:
                torch.cuda.empty_cache()

            # Print progress every 10 iterations
            if (iteration + 1) % 10 == 0:
                metrics_batch_size = min(1000, len(self.experience_buffer))
                if metrics_batch_size > 0:
                    metrics_batch = self.experience_buffer.get_batch_fast(metrics_batch_size)
                    
                    p0_mask = metrics_batch['player_ids'] == 0
                    p1_mask = metrics_batch['player_ids'] == 1
                    
                    p0_rewards = metrics_batch['rewards'][p0_mask].cpu().numpy()
                    p1_rewards = metrics_batch['rewards'][p1_mask].cpu().numpy()
                    
                    fold_mask = metrics_batch['actions'] == 0
                    fold_rate = fold_mask.sum().item() / metrics_batch_size * 100
                    
                    avg_abs_reward = torch.abs(metrics_batch['rewards']).mean().item()
                    
                    print(f"✓ Iteration {iteration + 1}/{num_iterations}")
                    print(f"   Avg Reward P0: {np.mean(p0_rewards):.2f} | P1: {np.mean(p1_rewards):.2f}")
                    print(f"   Fold Rate: {fold_rate:.1f}% | Avg Pot Size: ${avg_abs_reward:.2f}")
                    print(f"   Buffer size: {len(self.experience_buffer)}")
                    
                    if torch.cuda.is_available():
                        allocated = torch.cuda.memory_allocated(self.device) / 1e9
                        reserved = torch.cuda.memory_reserved(self.device) / 1e9
                        print(f"   GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
                    print()
        
        print(f"\n✅ Training complete! Models ready to use.\n")

    def save_models(self, strategy_path='strategy_model.pth', value_path='value_model.pth'):
        """Save trained models (move to CPU first for compatibility)"""
        # Save models on CPU for portability
        torch.save(self.strategy_net.cpu().state_dict(), strategy_path)
        torch.save(self.value_net.cpu().state_dict(), value_path)
        
        # Move back to GPU for continued use
        self.strategy_net.to(self.device)
        self.value_net.to(self.device)
        
        print(f"💾 Models saved to CPU format: {strategy_path}, {value_path}")

    def load_models(self, strategy_path='strategy_model.pth', value_path='value_model.pth'):
        """Load trained models and move to GPU"""
        # Load state dicts
        self.strategy_net.load_state_dict(
            torch.load(strategy_path, map_location=self.device)
        )
        self.value_net.load_state_dict(
            torch.load(value_path, map_location=self.device)
        )
        
        # Ensure models are on correct device
        self.strategy_net.to(self.device)
        self.value_net.to(self.device)
        
        print(f"📂 Models loaded and moved to {self.device}: {strategy_path}, {value_path}")