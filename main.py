import torch
import torch.multiprocessing as mp

# CRITICAL: Set multiprocessing start method BEFORE any other imports
# This must be at the very top to avoid CUDA fork issues
def setup_multiprocessing():
    """Setup multiprocessing for CUDA compatibility"""
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

# Call setup before any other imports
setup_multiprocessing()

# Now import everything else
from Poker_Strategy_Network import PokerStrategyNetwork
from Poker_Value_Network import PokerValueNetwork
from Poker_Trainer import PokerTrainer
from Poker_Game import PokerGame
from Hand_Strength_Evaluator import HandStrengthEvaluator
import os

def train_models():
    """Train the poker AI models with parallel game collection"""
    print("\n" + "="*60)
    print("POKER AI TRAINING")
    print("="*60)
    
    # Initialize MASSIVE networks for A100
    strategy_net = PokerStrategyNetwork(hidden_size=4096, num_players=2)
    value_net = PokerValueNetwork(hidden_size=4096, num_players=2)

    # Initialize trainer
    trainer = PokerTrainer(strategy_net, value_net, learning_rate=1e-4)

    # Start training with 8 parallel workers
    # Adjust num_workers based on your CPU cores (you have 12, so 8-10 is good)
    trainer.train(num_iterations=100, num_workers=8)

    # Save trained models
    trainer.save_models()
    
    print("="*60 + "\n")

def play_game():
    """Play a single game with trained models"""
    print("\n" + "="*60)
    print("POKER GAME - TRAINED AI vs TRAINED AI")
    print("="*60 + "\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Initialize networks
    strategy_net = PokerStrategyNetwork(hidden_size=4096, num_players=2)
    value_net = PokerValueNetwork(hidden_size=4096, num_players=2)

    # Move to GPU
    strategy_net = strategy_net.to(device)
    value_net = value_net.to(device)

    strength_evaluator = HandStrengthEvaluator()
    
    # Load trained models if they exist
    if os.path.exists('strategy_model.pth') and os.path.exists('value_model.pth'):
        trainer = PokerTrainer(strategy_net, value_net)
        trainer.load_models()
    else:
        print("WARNING: No trained models found. Using untrained networks.")
        print("         Run training first for better gameplay!\n")
    
    # Create game
    game = PokerGame(num_players=2, device=device)
    game.start_new_hand()
    
    # Display initial state
    print("STARTING HANDS:")
    for player in game.players:
        tier, _ = game.get_hand_tier(player.player_id)
        equity = game.get_equity(player.player_id)
        print(f"   Player {player.player_id}: {player.hole_cards} [Tier: {tier}] [Equity: {equity*100:.1f}%] | Bankroll: ${player.stack}")
    
    print(f"\nStarting Pot: ${game.pot}")
    print(f"Small Blind (Player {(game.dealer_position + 1) % 2}): ${game.small_blind}")
    print(f"Big Blind (Player {(game.dealer_position + 2) % 2}): ${game.big_blind}")
    
    # Track stages and actions
    stages = ["PRE-FLOP", "FLOP", "TURN", "RIVER"]
    stage_actions = {0: [], 1: [], 2: [], 3: []}
    
    print("\n" + "="*60)
    print(f"{stages[0]}")
    print("="*60)
    print(f"Pot: ${game.pot}")
    for player in game.players:
        tier, _ = game.get_hand_tier(player.player_id)
        print(f"Player {player.player_id} Hand: {player.hole_cards} [Tier: {tier}]")
    print("\nBetting Actions during Pre-Flop:")
    
    # Play the hand
    while not game.is_hand_complete():
        current_player_id = game.current_player
        player = game.players[current_player_id]
        game_state = game.get_game_state(current_player_id)
        legal_actions = game.get_legal_actions(current_player_id)

        if not legal_actions:
            break

        # Get hand tier and guidance
        tier, tier_details = game.get_hand_tier(current_player_id)
        tier_guidance = strength_evaluator.get_tier_guidance(tier, legal_actions)

        # Move tensors to GPU
        game_state_gpu = {
            key: value.unsqueeze(0).to(device)
            for key, value in game_state.items() 
            if key != 'legal_actions'
        }

        # Get action from trained network
        action, bet_amount, _ = strategy_net.get_action(
            game_state_gpu,
            legal_actions,
            deterministic=True,
            tier_guidance=tier_guidance,
            guidance_weight=0.2
        )

        # Apply and display action
        action_name = game.apply_action(current_player_id, action, bet_amount)
        action_text = f"   Player {current_player_id}: {action_name} | Stack: ${player.stack}"
        print(action_text)
        
        # Store action for this stage
        if game.betting_round in stage_actions:
            stage_actions[game.betting_round].append(action_text)

        # Check if betting round is complete
        if game.is_betting_round_complete():
            if game.betting_round < 4:
                # Show pot at end of round
                print(f"\nPot: ${game.pot}")
                
                # Advance to next stage
                old_round = game.betting_round
                game.advance_to_next_betting_round(verbose=False)
                
                # Only show new stage if we haven't gone past river
                if game.betting_round < 4:
                    # Display new stage header
                    print("\n" + "="*60)
                    print(f"{stages[game.betting_round]}")
                    print("="*60)
                    
                    # Show community cards
                    print(f"Community Cards: {game.community_cards}")
                    print(f"Pot: ${game.pot}")
                    
                    # Show both players' hands
                    for player in game.players:
                        if not player.is_folded:
                            tier, _ = game.get_hand_tier(player.player_id)
                            print(f"Player {player.player_id} Hand: {player.hole_cards} [Tier: {tier}]")
                    
                    print(f"\nBetting Actions during {stages[game.betting_round]}:")
            else:
                break
        else:
            # Move to next active player
            trainer = PokerTrainer(strategy_net, value_net)
            game.current_player = trainer.get_next_active_player(game)
    
    # Force show remaining cards if hand ended early
    while len(game.community_cards) < 5 and len([p for p in game.players if not p.is_folded]) > 1:
        if len(game.community_cards) == 3:
            game.community_cards.append(game.deck.deal_card())
            print("\n" + "="*60)
            print("TURN (No betting - hand ended)")
            print("="*60)
            print(f"Community Cards: {game.community_cards}")
        elif len(game.community_cards) == 4:
            game.community_cards.append(game.deck.deal_card())
            print("\n" + "="*60)
            print("RIVER (No betting - hand ended)")
            print("="*60)
            print(f"Community Cards: {game.community_cards}")
            break
    
    # Final pot
    print(f"\nFinal Pot: ${game.pot}")
    
    # Determine winner and show results
    result = game.determine_winner()
    
    print("\n" + "="*60)
    print("SHOWDOWN")
    print("="*60)
    
    # Show all player cards and community cards
    for player in game.players:
        if not player.is_folded:
            tier, _ = game.get_hand_tier(player.player_id)
            print(f"Player {player.player_id}: {player.hole_cards} [Tier: {tier}]")
    
    if game.community_cards:
        print(f"Community Cards: {game.community_cards}")
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    
    if result['split']:
        print(f"TIE! Pot split between players: {result['winners']}")
        print(f"   Winning Hand: {result['hand_type']}")
    else:
        winner_id = result['winners'][0]
        if result['hand_type'] == 'Fold out':
            print(f"Player {winner_id} WINS (All opponents folded)")
        else:
            print(f"Player {winner_id} WINS with {result['hand_type']}")
    
    print("\n" + "="*60)
    print("INVESTMENTS & PROFITS")
    print("="*60)
    
    for player in game.players:
        investment = player.total_bet_this_hand
        profit = player.stack - player.starting_stack
        profit_str = f"+${profit}" if profit > 0 else f"${profit}"
        
        outcome = "WIN" if player.player_id in result['winners'] else "LOSS"
        if result['split'] and player.player_id in result['winners']:
            outcome = "TIE"
        
        print(f"Player {player.player_id}:")
        print(f"   Investment: ${investment}")
        print(f"   Final Stack: ${player.stack}")
        print(f"   Profit/Loss: {profit_str}")
        print(f"   Outcome: {outcome}")
    
    print("\n" + "="*60 + "\n")

def main():
    """Main entry point"""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        # Training mode
        train_models()
    else:
        # Play mode (default)
        play_game()

if __name__ == "__main__":
    main()