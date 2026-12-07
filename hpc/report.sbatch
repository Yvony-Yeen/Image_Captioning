#!/bin/bash -l
#SBATCH --job-name=m3_report
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/logs/%x_%j.out
set -euo pipefail
cd /scratch/$USER/Image_Captioning_Project
module load python/3.13.5
export HF_HOME=$HOME/.cache/huggingface
source $HOME/venvs/m3/bin/activate
python src/milestone3_evaluation.py report
echo "ALL DONE"
