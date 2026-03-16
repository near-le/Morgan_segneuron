#!/bin/bash
#SBATCH --job-name=segneuron_postprocess
#SBATCH --output=/gpfs/radev/project/kuan/ntl5/segneuron/slurm_logs/segneuron_%j.out
#SBATCH --error=/gpfs/radev/project/kuan/ntl5/segneuron/slurm_logs/segneuron_%j.err
#SBATCH --partition=day          # choose GPU partition      # match an available GPU type from sinfo
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Load necessary modules
module purge
source ~/.bashrc
conda activate segneuron_cpu
# Path to the Python binary in the Connect environment
python FRMC_post.py
