"""Normalize and resize images to the diffusion model's input format.

Stable Diffusion v1.5 works at 512x512 and its VAE expects pixels in [-1, 1].
Each image is center-cropped to a square (keeps the aspect ratio of the
content, no stretching), resized with Lanczos, and saved as a JPEG under
data/processed/images_{size}/. `to_model_tensor` turns any of them into the
[3, H, W] float tensor in [-1, 1] that the VAE encoder takes (used in
Milestone 2 fine-tuning and for FID reference images in Milestone 3).

Adds column `image_{size}_path` to data/processed/clean_pairs.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIZE = 512


def center_crop_resize(img: Image.Image, size: int = DEFAULT_SIZE) -> Image.Image:
    img = img.convert('RGB')
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def to_model_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> float32 tensor [3, H, W] scaled to [-1, 1] (Stable Diffusion VAE convention)."""
    arr = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def from_model_tensor(x: torch.Tensor) -> Image.Image:
    """Inverse of to_model_tensor (for checking / visualizing)."""
    arr = ((x.clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def preprocess_images(df: pd.DataFrame, size: int = DEFAULT_SIZE) -> pd.DataFrame:
    out_dir = ROOT / f'data/processed/images_{size}'
    out_dir.mkdir(parents=True, exist_ok=True)
    col = f'image_{size}_path'
    mapping, upscaled = {}, 0
    for rel in tqdm(df.image_path.unique(), desc=f'resize -> {size}px'):
        dst = f'data/processed/images_{size}/{Path(rel).name}'
        with Image.open(ROOT / rel) as im:
            upscaled += min(im.size) < size
            center_crop_resize(im, size).save(ROOT / dst, quality=95)
        mapping[rel] = dst
    df = df.copy()
    df[col] = df.image_path.map(mapping)
    print(f'Resized {len(mapping)} images to {size}x{size} '
          f'({upscaled} had a short side < {size}px and were upscaled)')
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=DEFAULT_SIZE)
    args = ap.parse_args()
    path = ROOT / 'data/processed/clean_pairs.csv'
    df = preprocess_images(pd.read_csv(path), args.size)
    df.to_csv(path, index=False)
    x = to_model_tensor(Image.open(ROOT / df[f'image_{args.size}_path'].iloc[0]))
    print(f'Model tensor: shape {tuple(x.shape)}, range [{x.min():.2f}, {x.max():.2f}]')
    print('Updated:', path)


if __name__ == '__main__':
    main()
