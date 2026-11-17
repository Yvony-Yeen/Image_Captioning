"""Encode every unique image with pretrained CLIP ViT-B/32.

Outputs (outputs/):
  clip_image_embeddings.npy   float32 [n_images, 512], L2-normalized
  clip_image_ids.csv          row i of the .npy <-> image_id / image_path
These are image vectors, NOT captions. A later decoder (e.g. GPT-2 with a
prefix-mapping network) will consume them.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'openai/clip-vit-base-patch32'


def get_device():
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_clip(device=None):
    device = device or get_device()
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor, device


def _as_tensor(out):
    # Some transformers versions return a ModelOutput instead of a tensor.
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def encode_images(paths, model, processor, device, batch_size=32, normalize=True):
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc='CLIP images'):
        imgs = []
        for p in paths[i:i + batch_size]:
            with Image.open(ROOT / p) as im:
                imgs.append(im.convert('RGB'))
        px = processor(images=imgs, return_tensors='pt')['pixel_values'].to(device)
        f = _as_tensor(model.get_image_features(pixel_values=px))
        if normalize:
            f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.float().cpu())
    return torch.cat(feats).numpy()


@torch.no_grad()
def encode_texts(texts, model, processor, device, normalize=True):
    tok = processor(text=list(texts), return_tensors='pt', padding=True, truncation=True).to(device)
    f = _as_tensor(model.get_text_features(**tok))
    if normalize:
        f = f / f.norm(dim=-1, keepdim=True)
    return f.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None, help='only encode the first N images (debug)')
    ap.add_argument('--batch-size', type=int, default=32)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    imgs = df.drop_duplicates('image_id')[['image_id', 'image_path', 'split']]
    if args.limit:
        imgs = imgs.head(args.limit)

    model, processor, device = load_clip()
    print('Device:', device, '| images:', len(imgs))
    arr = encode_images(imgs.image_path.tolist(), model, processor, device, args.batch_size)

    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    np.save(out / 'clip_image_embeddings.npy', arr)
    imgs.to_csv(out / 'clip_image_ids.csv', index=False)
    print('Embedding shape:', arr.shape, '| saved outputs/clip_image_embeddings.npy')


if __name__ == '__main__':
    main()
