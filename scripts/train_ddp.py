import torch
import torch.multiprocessing as mp

def setup_multiprocessing():
    """Setup multiprocessing for CUDA compatibility"""
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

setup_multiprocessing()

from pokerjev.training.trainer_ddp import train_worker

def train_models_ddp():
    """Train with 2 GPUs using DDP"""
    print("\n" + "="*60)
    print("POKER AI TRAINING - DDP MODE (2 GPUs)")
    print("="*60)
    
    world_size = 2  # Number of GPUs
    
    # Spawn 2 processes (one per GPU)
    mp.spawn(
        train_worker,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )
    
    print("="*60 + "\n")

def main():
    """Main entry point"""
    train_models_ddp()

if __name__ == "__main__":
    main()