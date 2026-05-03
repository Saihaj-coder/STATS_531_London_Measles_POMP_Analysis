#!/bin/bash
#SBATCH --job-name=stats531_final
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=final_%j.out
# Optional: enable notifications after replacing with your email
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=your.email@example.edu

module purge
source ~/.bashrc
conda activate pypomp_env

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORM_NAME=gpu

echo "Job started: $(date)"
nvidia-smi | head -10

cd "$(dirname "$0")/../code" || exit 1
python final_targeted.py

echo "Job finished: $(date)"
