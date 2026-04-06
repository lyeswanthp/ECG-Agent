#!/bin/bash
#SBATCH --job-name=ecg_agent_index
#SBATCH --partition=h200-8-gm1128-c192-m2048
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=10:00:00
#SBATCH --output=logs/build_index_%j.out
#SBATCH --error=logs/build_index_%j.err

echo "Starting FAISS Index Build Job on Host: $(hostname)"
echo "Date: $(date)"

# Initialize correct Conda environment
source ~/.bashrc
eval "$(conda shell.bash hook)"
conda activate pytorch-cuda12

# Ensure the log folder for SLURM exists
mkdir -p logs

echo "Running build_index.py for 483K records..."
python scripts/build_index.py

echo "Job indexing successfully finished at $(date)"
