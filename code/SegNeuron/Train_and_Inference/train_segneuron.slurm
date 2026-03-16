#!/bin/bash
#SBATCH --job-name=segneuron_train
#SBATCH --partition=gpu
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/segneuron_%j.out
#SBATCH --error=logs/segneuron_%j.err

# Load modules if your cluster uses them
module purge
module load cuda

# Activate your conda environment
source ~/.bashrc
conda activate segneuron_cpu

# Move to project directory
cd /gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference

# Run training
python supervised_train.py

