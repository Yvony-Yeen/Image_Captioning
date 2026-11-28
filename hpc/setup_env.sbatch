#!/bin/bash
#SBATCH --job-name=m3_setup
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x_%j.out
# Builds a clean venv in ~/venvs/m3 and pre-downloads all weights.
set -euo pipefail
cd /scratch/$USER/Image_Captioning_Project
rm -rf $HOME/venvs/m3          # start clean (an earlier login-node attempt left a partial venv)
bash -l hpc/setup_env.sh
