#!/bin/bash
#SBATCH --job-name=poker_ddp           # Job name
#SBATCH --output=logs/poker_%j.out     # Output file (%j = job ID)
#SBATCH --error=logs/poker_%j.err      # Error file
#SBATCH --account=grp_xzhou202
#SBATCH --partition=general            # Partition (adjust for your cluster)
#SBATCH --nodes=1                      # Single node with 2 GPUs
#SBATCH --ntasks=1                     # One main task
#SBATCH --cpus-per-task=16             # 16 CPUs (8 workers × 2 threads each)
#SBATCH --gres=gpu:a100:2                   # 2 GPUs
#SBATCH --mem=40G                      # 40GB RAM
#SBATCH --time=4:00:00                 # 4 hours max

echo "=========================================="
echo "POKER AI DDP TRAINING"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# Change to submission directory
cd $SLURM_SUBMIT_DIR
echo "Working Directory: $(pwd)"
echo ""

#========================================
# ENVIRONMENT VARIABLES
#========================================

# PyTorch/CUDA settings
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# DDP settings
export MASTER_ADDR=localhost
export MASTER_PORT=12355
export NCCL_DEBUG=INFO                    # Verbose NCCL output
export NCCL_IB_DISABLE=1                  # Disable InfiniBand if not available
export NCCL_SOCKET_IFNAME=^lo,docker      # Network interface

# Multiprocessing settings
export TORCH_DISTRIBUTED_DEBUG=DETAIL     # Detailed distributed debugging

#========================================
# VERIFY SETUP
#========================================

echo "Python Information:"
python3.10 --version
echo ""

echo "PyTorch Information:"
python3.10 -c "
import torch
print(f'PyTorch Version: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
print(f'CUDA Version: {torch.version.cuda}')
print(f'Number of GPUs: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
"
echo ""

echo "GPU Information:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
echo ""

#========================================
# VERIFY REQUIRED FILES
#========================================

echo "Checking required files..."
REQUIRED_FILES=(
    "main_ddp.py"
    "Poker_Trainer_DDP.py"
    "Poker_Strategy_Network.py"
    "Poker_Value_Network.py"
    "Poker_Game.py"
    "Experience_Dataset.py"
    "Equity_Calculator_GPU.py"
    "Hand_Evaluator_GPU.py"
    "Hand_Strength_Evaluator.py"
    "Game_data_structures.py"
)

ALL_FILES_PRESENT=true
for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "❌ ERROR: Missing required file: $file"
        ALL_FILES_PRESENT=false
    else
        echo "✓ Found: $file"
    fi
done
echo ""

if [ "$ALL_FILES_PRESENT" = false ]; then
    echo "ERROR: Missing required files. Exiting."
    exit 1
fi

#========================================
# RUN TRAINING
#========================================

echo "=========================================="
echo "Starting DDP Training with 2 GPUs..."
echo "=========================================="
echo ""

# Run with proper error handling
python3.10 main_ddp.py 2>&1 | tee -a logs/training_${SLURM_JOB_ID}.log

# Capture exit code
EXIT_CODE=${PIPESTATUS[0]}

#========================================
# COMPLETION
#========================================

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Training completed successfully!"
    
    # List saved models
    echo ""
    echo "Saved models:"
    ls -lh *.pth 2>/dev/null || echo "No model files found"
    
else
    echo "❌ Training failed with exit code: $EXIT_CODE"
    
    # Show last 50 lines of error log
    echo ""
    echo "Last 50 lines of error log:"
    tail -50 logs/poker_${SLURM_JOB_ID}.err
fi

echo ""
echo "End Time: $(date)"
echo "=========================================="
echo ""

# Final GPU status
echo "Final GPU Status:"
nvidia-smi
echo ""

# Show job statistics
echo "Job Statistics:"
sacct -j $SLURM_JOB_ID --format=JobID,JobName,Partition,AllocCPUS,State,ExitCode,Elapsed,MaxRSS,MaxVMSize

exit $EXIT_CODE