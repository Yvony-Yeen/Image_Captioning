#!/bin/bash -l
#SBATCH --job-name=m3_revision_h200
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x_%j.out
# H200 copy of run_m3_revision.sbatch. Usage: sbatch --export=ALL,OLD_JOB=<running V100 job id> hpc/run_m3_revision_h200.sbatch
# On start it cancels OLD_JOB and moves its partial schedule/diversity outputs to a backup folder, so that
# every revision image comes from the same GPU (no mixing of V100 and H200 fp16 numerics).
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
if [ -n "${OLD_JOB:-}" ]; then
    scancel "$OLD_JOB" || true
    while squeue -h -j "$OLD_JOB" 2>/dev/null | grep -q .; do sleep 5; done
fi
bak=outputs/milestone3/v100_partial_$(date +%Y%m%d%H%M)
for d in schedule diversity ethics; do
    if [ -d outputs/milestone3/$d ]; then mkdir -p $bak && mv outputs/milestone3/$d $bak/; fi
done
[ -d "$bak" ] && echo "moved partial V100 outputs to $bak"
python -c "import lpips" 2>/dev/null || pip install -q --retries 10 --timeout 60 --no-deps lpips

echo "== schedule";   python src/milestone3_evaluation.py schedule --batch 8
echo "== diversity";  python src/milestone3_evaluation.py diversity --batch 8
echo "== bias";       python src/milestone3_evaluation.py bias
echo "ALL DONE"
