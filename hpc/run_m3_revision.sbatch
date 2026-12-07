#!/bin/bash -l
#SBATCH --job-name=m3_revision
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/logs/%x_%j.out
# Milestone 3 revision experiments, after run_m3.sbatch has finished (needs its images + LoRA weights).
# Submit from the project root:  sbatch hpc/run_m3_revision.sbatch
#   schedule   3 noise schedules x {10, 20, 30} steps x 400 captions = 3,600 images  (~55 min on a V100)
#   diversity  7 configurations x 40 captions x 4 seeds           = 1,120 images  (~17 min)
#   bias       CLIP zero-shot audit + manual annotation sheet, no generation (~2 min)
# If compute nodes have no internet, cache the LPIPS weights once on the login node first:
#   python -c "import lpips; lpips.LPIPS(net='alex')"
# Every step is resumable: resubmitting skips images that already exist.
set -euo pipefail
cd /scratch/$USER/Image_Captioning_Project
module load python/3.13.5
export HF_HOME=$HOME/.cache/huggingface
export TORCH_HOME=$HOME/.cache/torch          # LPIPS downloads the AlexNet weights here once
source $HOME/venvs/m3/bin/activate
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
python -c "import lpips" 2>/dev/null || pip install -q --retries 10 --timeout 60 --no-deps lpips

echo "== schedule";   python src/milestone3_evaluation.py schedule --batch 8
echo "== diversity";  python src/milestone3_evaluation.py diversity --batch 8
echo "== bias";       python src/milestone3_evaluation.py bias
echo "ALL DONE"
