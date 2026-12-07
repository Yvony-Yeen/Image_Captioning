#!/bin/bash -l
#SBATCH --job-name=m3_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=hpc/logs/%x_%j.out
# Submit from the project root:  sbatch hpc/run_m3.sbatch
set -euo pipefail
cd /scratch/$USER/Image_Captioning_Project
module load python/3.13.5
export HF_HOME=$HOME/.cache/huggingface
source $HOME/venvs/m3/bin/activate
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    # Explorer GPU nodes run driver 545 (CUDA <= 12.3) and include V100s (sm_70), which recent
    # PyPI wheels no longer support: pin torch 2.6.0 + torchvision 0.21.0 built for CUDA 12.4 (runs on
    # 12.x drivers via minor-version compatibility; sm_70 ... sm_90; the only cp313 pair with torchvision)
    echo "CUDA not usable with $(python -c 'import torch; print(torch.__version__)'), installing torch 2.6.0+cu124"
    pip install -q --retries 10 --timeout 60 "torch==2.6.0" "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124
fi
# torchvision (pulled in by torch-fidelity) must match the torch build
if ! python -c "import torchvision.ops; import transformers; from transformers import CLIPTextModel" 2>/dev/null; then
    pip install -q --retries 10 --timeout 60 "torch==2.6.0" "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124
fi
python -c "import torch, torchvision; from transformers import CLIPTextModel; import diffusers, peft, torch_fidelity; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'diffusers', diffusers.__version__)"
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"

# 1. LoRA weights for the model comparison: retrain with the unchanged Milestone 2 script if absent
if [ ! -f outputs/milestone2/finetune/lora/unet_lora.safetensors ]; then
    echo "== LoRA fine-tuning (Milestone 2 script, default hyper-parameters)"
    python src/milestone2_finetune.py
fi
# 2. Milestone 3: generation (resumable), features, metrics/report
echo "== Milestone 3 generate";  python src/milestone3_evaluation.py generate --batch 8
echo "== Milestone 3 features";  python src/milestone3_evaluation.py features
echo "== Milestone 3 report";    python src/milestone3_evaluation.py report
echo "ALL DONE"
