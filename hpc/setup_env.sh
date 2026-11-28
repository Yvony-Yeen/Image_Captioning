#!/bin/bash
# Run once on the Explorer login node:  bash hpc/setup_env.sh
set -euo pipefail
cd /scratch/$USER/Image_Captioning_Project
module load python/3.13.5
export HF_HOME=$HOME/.cache/huggingface
[ -d $HOME/venvs/m3 ] || python -m venv $HOME/venvs/m3
source $HOME/venvs/m3/bin/activate
pip install -q --retries 10 --timeout 60 --upgrade pip
for i in 1 2 3 4 5; do   # the cluster's outbound connection sometimes drops mid-download
    pip install -q --retries 10 --timeout 60 -r requirements.txt scipy torch-fidelity && break
    echo "pip attempt $i failed, retrying"; sleep 10
done
python -c "import torch, diffusers, transformers, peft, scipy, torch_fidelity"
python - <<'PY'
# pre-download weights so the compute node does not depend on internet access
from diffusers import StableDiffusionPipeline
from transformers import CLIPModel, CLIPProcessor
StableDiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', variant='fp16')
CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
FeatureExtractorInceptionV3('inception-v3-compat', ['2048', 'logits_unbiased'])
import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)
PY
echo SETUP DONE
