#!/bin/bash
# Per-run step of check_k_background.py: one SLURM task per run of the notebook-4 transfer cache (111).
#SBATCH --job-name=k_bkg
#SBATCH --partition=short
#SBATCH --array=0-110%40
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/slurm_logs/k_bkg_%A_%a.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /fefs/aswg/workspace/juan.jimenez/lstreco/cherenkov-corrections
/fefs/aswg/workspace/juan.jimenez/softs/conda/envs/baseenv/bin/python3 check_k_background.py --task-index "$SLURM_ARRAY_TASK_ID"
