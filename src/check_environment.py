"""Environment check: PyTorch + Hugging Face Transformers + Diffusers + CLIP."""
import sys

import accelerate
import datasets
import diffusers
import torch
import transformers
from diffusers import StableDiffusionPipeline  # noqa: F401
from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer  # noqa: F401

print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('Transformers:', transformers.__version__, '| Diffusers:', diffusers.__version__,
      '| Accelerate:', accelerate.__version__, '| Datasets:', datasets.__version__)
print('MPS available:', torch.backends.mps.is_available(), '| CUDA available:', torch.cuda.is_available())
print('Imports OK. Pretrained weights (CLIP, Stable Diffusion v1.5) download on first use.')
