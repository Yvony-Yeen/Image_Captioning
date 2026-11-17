import sys
import torch, transformers, datasets
from transformers import CLIPModel, CLIPProcessor, GPT2TokenizerFast

print('Python:', sys.version.split()[0]); print('PyTorch:',torch.__version__)
print('Transformers:',transformers.__version__,'Datasets:',datasets.__version__)
print('MPS available:', torch.backends.mps.is_available())
print('CUDA available:', torch.cuda.is_available())
print('Imports OK. Models download on first use.')
