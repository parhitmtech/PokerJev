import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import timedelta
from pokerlab.engine.game import PokerGame
from pokerlab.hands.strength import HandStrengthEvaluator
from pokerlab.training.experience import ExperienceDataset
import os
import numpy as np

class PokerTrainerDDP:
    def __init__(self, strategy_net, value_net, learning_rate=1e-4, rank=0, world_size=2):
        """
        Initialize trainer with DDP support
        
        Args:
            strategy_net: Strategy network
            value_net: Value network
            learning_rate: Learning rate
            rank: GPU rank (0 or 1)
            world_size: Number of GPUs (2)
        """
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f'cuda:{rank}')
        
        if rank == 0:
            print(f"🖥️  Using {world_size} GPUs: cuda:0 and cuda:1")
            for i in range(world_size):
                print(f"🎮 GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"💾 GPU {i} Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        
        # Move networks to this GPU
        self.strategy_net = strategy_net.to(self.device)
        self.value_net = value_net.to(self.device)
        
        # Wrap with DDP for synchronized training
        self.strategy_net = DDP(self.strategy_net, device_ids=[rank], find_unused_parameters=False)
        self.value_net = DDP(self.value_net, device_ids=[rank], find_unused_parameters=False)
        
        self.strategy_optimizer = torch.optim.Adam(
            self.strategy_net.parameters(), lr=learning_rate
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_net.parameters(), lr=learning_rate
        )
        
        # Each GPU has its own experience buffer
        self.experience_buffer = ExperienceDataset(device=self.device, max_size=20000)
        
        self.strength_evaluator = HandStrengthEvaluator()

    def collect_experience_distributed(self, num_games=100, workers_per_gpu=4):
        """
        Simplified: Each rank collects sequentially on its own GPU
        No worker pools - avoids CUDA context issues
        
        Args:
            num_games: Total games per rank
            workers_per_gpu: Ignored (kept for compatibility)
        """
        all_experiences = []
        
        for game_idx in range(num_games):
            try:
                # Create game on THIS rank's GPU
                game = PokerGame(num_players=2, device=self.device)
                game_experience = self.play_single_game(game)
                all_experiences.extend(game_experience)
                
            except Exception as e:
                if game_idx == 0:
                    print(f"[Rank {self.rank}] Game error: {e}")
                continue
        
        # Add to buffer
        if all_experiences:
            self.experience_buffer.add_experiences(all_experiences)
            if self.rank == 0:
                print(f"[Rank {self.rank}] Collected {len(all_experiences)} experiences")
        
        # Synchronize
        try:
            dist.barrier()
        except Exception as e:
            print(f"[Rank {self.rank}] Barrier warning: {e}")

    @staticmethod
    def _worker_simulate_games_distributed(worker_id, num_games, gpu_id, strategy_state):
        """
        Worker function for distributed simulation
        
        Args:
            worker_id: Worker ID
            num_games: Games to simulate
            gpu_id: GPU device (0 or 1)
            strategy_state: Network state dict
        """
        from pokerlab.models.strategy_net import PokerStrategyNetwork
        from pokerlab.engine.game import PokerGame
        from pokerlab.hands.strength import HandStrengthEvaluator
        import torch
        
        device = torch.device(f'cuda:{gpu_id}')
        
        # Build the worker's network at the trained network's size. (It used to be built at 512 while the trained
        # network is 4096 wide; loading then failed, the error was swallowed, and every game was played by an
        # untrained network.)
        strategy_net = PokerStrategyNetwork(hidden_size=strategy_state['main_network.0.weight'].shape[0], num_players=2)
        
        strategy_net.load_state_dict(strategy_state)
        
        strategy_net = strategy_net.to(device)
        strategy_net.eval()
        
        strength_evaluator = HandStrengthEvaluator()
        all_experiences = []
        
        for game_idx in range(num_games):
            try:
                # Create game on CPU to avoid CUDA initialization issues
                game = PokerGame(num_players=2, device=torch.device('cpu'))
                game.start_new_hand()
                
                game_experiences = []
                
                while not game.is_hand_complete():
                    current_player_id = game.current_player
                    game_state = game.get_game_state(current_player_id)
                    legal_actions = game.get_legal_actions(current_player_id)

                    if not legal_actions:
                        break

                    tier, tier_details = game.get_hand_tier(current_player_id)
                    equity = game.get_equity(current_player_id)
                    tier_guidance = strength_evaluator.get_tier_guidance(tier, legal_actions, equity)

                    # Move ONLY network input tensors to GPU for inference
                    game_state_gpu = {
                        key: value.unsqueeze(0).to(device) 
                        for key, value in game_state.items() 
                        if key != 'legal_actions'
                    }

                    with torch.no_grad():
                        action, bet_amount, action_info = strategy_net.get_action(
                            game_state_gpu,
                            legal_actions,
                            deterministic=False,
                            exploration_rate=0.25,
                            tier_guidance=tier_guidance,
                            guidance_weight=0.2
                        )

                    # Store experience (keep on CPU)
                    game_experiences.append({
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
                        for i in range(1, game.num_players + 1):
                            next_player = (game.current_player + i) % game.num_players
                            if not game.players[next_player].is_folded:
                                game.current_player = next_player
                                break

                result = game.determine_winner()
                final_rewards = {}
                for player in game.players:
                    profit = player.stack - player.starting_stack
                    final_rewards[player.player_id] = profit

                for exp in game_experiences:
                    exp['reward'] = final_rewards[exp['player_id']]
                
                all_experiences.extend(game_experiences)
                
            except Exception as e:
                # Log error but continue with other games
                if game_idx == 0:  # Only print first error to avoid spam
                    print(f"[Worker {worker_id}] Game {game_idx} failed: {e}")
                continue
        
        return all_experiences

    def play_single_game(self, game):
        """Sequential game simulation (fallback)"""
        game.start_new_hand()
        experience = []

        while not game.is_hand_complete():
            current_player_id = game.current_player
            game_state = game.get_game_state(current_player_id)
            legal_actions = game.get_legal_actions(current_player_id)

            if not legal_actions:
                break

            tier, _ = game.get_hand_tier(current_player_id)
            equity = game.get_equity(current_player_id)
            tier_guidance = self.strength_evaluator.get_tier_guidance(tier, legal_actions, equity)

            game_state_gpu = {
                key: value.unsqueeze(0).to(self.device) 
                for key, value in game_state.items() 
                if key != 'legal_actions'
            }

            with torch.no_grad():
                action, bet_amount, action_info = self.strategy_net.module.get_action(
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
                for i in range(1, game.num_players + 1):
                    next_player = (game.current_player + i) % game.num_players
                    if not game.players[next_player].is_folded:
                        game.current_player = next_player
                        break

        result = game.determine_winner()
        final_rewards = {}
        for player in game.players:
            profit = player.stack - player.starting_stack
            final_rewards[player.player_id] = profit

        for exp in experience:
            exp['reward'] = final_rewards[exp['player_id']]

        return experience

    def train_networks(self, batch_size=2048, num_updates=20):
        """Train networks with DDP synchronization"""
        if len(self.experience_buffer) < batch_size:
            return

        for update in range(num_updates):
            batch = self.experience_buffer.get_batch_fast(batch_size)
            self.train_strategy_network_fast(batch)
            self.train_value_network_fast(batch)

    def train_strategy_network_fast(self, batch):
        """Train strategy network with DDP"""
        self.strategy_optimizer.zero_grad()
        
        game_state_batch = {
            'hole_cards': batch['hole_cards'],
            'community_cards': batch['community_cards'],
            'betting_history': batch['betting_history'],
            'position': batch['position'],
            'pot_stack_info': batch['pot_stack_info']
        }
        
        action_probs, bet_size_probs = self.strategy_net(game_state_batch)
        action_indices = batch['actions']
        rewards = batch['rewards']
        normalized_rewards = rewards / (torch.abs(rewards) + 10.0)
        selected_action_probs = action_probs.gather(1, action_indices.unsqueeze(1)).squeeze(1)
        loss = -torch.log(selected_action_probs + 1e-8) * normalized_rewards
        avg_loss = loss.mean()
        
        avg_loss.backward()
        self.strategy_optimizer.step()

    def train_value_network_fast(self, batch):
        """Train value network with DDP"""
        self.value_optimizer.zero_grad()
        
        game_state_batch = {
            'hole_cards': batch['hole_cards'],
            'community_cards': batch['community_cards'],
            'betting_history': batch['betting_history'],
            'position': batch['position'],
            'pot_stack_info': batch['pot_stack_info']
        }
        
        predicted_values = self.value_net(game_state_batch)
        target_values = batch['rewards']
        loss = F.mse_loss(predicted_values, target_values)
        
        loss.backward()
        self.value_optimizer.step()

    def train(self, num_iterations=100, workers_per_gpu=4):
        """Main training loop with DDP"""
        if self.rank == 0:
            print(f"\n🎰 Starting DDP poker training for {num_iterations} iterations...")
            print(f"📊 Each of {self.world_size} GPUs collecting 100 games per iteration independently\n")
        
        for iteration in range(num_iterations):
            # Collect experience (distributed across GPUs)
            self.collect_experience_distributed(num_games=100, workers_per_gpu=workers_per_gpu)

            # Train networks (DDP synchronized)
            self.train_networks(batch_size=2048, num_updates=20)

            # Clear old experience
            if len(self.experience_buffer) > 10000:
                self.experience_buffer.clear_old_experiences(keep_last_n=5000)

            # GPU memory management
            if (iteration + 1) % 50 == 0:
                torch.cuda.empty_cache()

            # Print progress (only rank 0)
            if self.rank == 0 and (iteration + 1) % 10 == 0:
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
                    
                    for gpu_id in range(self.world_size):
                        allocated = torch.cuda.memory_allocated(gpu_id) / 1e9
                        reserved = torch.cuda.memory_reserved(gpu_id) / 1e9
                        print(f"   GPU {gpu_id} Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
                    print()
        
        if self.rank == 0:
            print(f"\n✅ DDP Training complete!\n")

    def save_models(self, strategy_path='strategy_model.pth', value_path='value_model.pth'):
        """Save models (only rank 0)"""
        if self.rank == 0:
            torch.save(self.strategy_net.module.cpu().state_dict(), strategy_path)
            torch.save(self.value_net.module.cpu().state_dict(), value_path)
            self.strategy_net.module.to(self.device)
            self.value_net.module.to(self.device)
            print(f"💾 Models saved: {strategy_path}, {value_path}")

def setup_ddp(rank, world_size):
    """Setup DDP environment with timeout"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # Initialize with timeout
    dist.init_process_group(
        "nccl", 
        rank=rank, 
        world_size=world_size,
        timeout=timedelta(seconds=300)  # 5 minute timeout
    )

def cleanup_ddp():
    """Cleanup DDP"""
    dist.destroy_process_group()

def train_worker(rank, world_size):
    """DDP training worker with proper cleanup"""
    try:
        setup_ddp(rank, world_size)
        
        from pokerlab.models.strategy_net import PokerStrategyNetwork
        from pokerlab.models.value_net import PokerValueNetwork
        
        # Create networks
        strategy_net = PokerStrategyNetwork(hidden_size=4096, num_players=2)
        value_net = PokerValueNetwork(hidden_size=4096, num_players=2)
        
        # Create trainer
        trainer = PokerTrainerDDP(
            strategy_net, 
            value_net, 
            learning_rate=1e-4, 
            rank=rank, 
            world_size=world_size
        )
        
        # Train
        trainer.train(num_iterations=100, workers_per_gpu=4)
        
        # Synchronize before saving
        dist.barrier()
        
        # Save (only rank 0)
        trainer.save_models()
        
    except Exception as e:
        print(f"[Rank {rank}] Fatal error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Always cleanup
        try:
            cleanup_ddp()
        except:
            pass