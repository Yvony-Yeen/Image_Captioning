"""Download a 1k–5k image-caption subset of Flickr30k (default) or Flickr8k.

Streams rows so only the needed images are downloaded, never the full dataset,
and writes data/raw/manifest.csv with columns: image_id, image_path, caption,
source_split.

Flickr30k source: Hugging Face's Parquet export of `nlphuji/flickr30k`
(Young et al., 2014). Each row has one image, its 5 human captions, the
original Flickr filename, and its standard Karpathy split (train/val/test).
By default we only take images from the official *train* split, so the
standard val/test images stay unseen for later evaluation.

5 captions per image -> --pairs 2000 gives 400 unique images.
"""
import argparse
import csv
import io
import os
import sys
from pathlib import Path

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'flickr30k': {
        'parquet': [f'https://huggingface.co/datasets/nlphuji/flickr30k/resolve/refs%2Fconvert%2Fparquet/'
                    f'TEST/test/{i:04d}.parquet' for i in range(9)],
        'label': 'nlphuji/flickr30k (Parquet export)',
    },
    'flickr8k': {'hub_id': 'jxie/flickr8k', 'hub_split': 'train', 'label': 'jxie/flickr8k'},
}


def extract_captions(entry):
    """Support a list column ('caption'/'captions') and caption_0..caption_N columns."""
    for key in ('caption', 'captions', 'text', 'sentences'):
        if key in entry:
            val = entry[key]
            return [val] if isinstance(val, str) else list(val or [])
    numbered = sorted(k for k in entry if k.startswith('caption_'))
    if numbered:
        return [entry[k] for k in numbered]
    raise RuntimeError(f'No caption field found. Available fields: {list(entry)}')


def to_pil(img):
    if hasattr(img, 'convert'):
        return img
    if isinstance(img, dict) and img.get('bytes'):          # raw Parquet image struct
        return Image.open(io.BytesIO(img['bytes']))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=sorted(SOURCES), default='flickr30k')
    ap.add_argument('--pairs', type=int, default=2000)
    ap.add_argument('--captions-per-image', type=int, default=5)
    ap.add_argument('--source-split', default='train',
                    help="Flickr30k only: official split to sample from ('train', 'val', 'test', or 'any')")
    args = ap.parse_args()
    if not 1000 <= args.pairs <= 5000:
        raise ValueError('Choose 1000–5000 pairs')

    src = SOURCES[args.dataset]
    print(f'Streaming {src["label"]} ...')
    if 'parquet' in src:
        ds = load_dataset('parquet', data_files={'train': src['parquet']}, split='train', streaming=True)
    else:
        ds = load_dataset(src['hub_id'], split=src['hub_split'], streaming=True)

    out = ROOT / 'data/raw'
    img_dir = out / 'images'
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob('*.jpg'):      # never mix images from a previous dataset
        old.unlink()

    rows, skipped_split = [], 0
    bar = tqdm(total=args.pairs, unit='pair')
    for idx, entry in enumerate(ds):
        source_split = entry.get('split', 'train')
        if args.dataset == 'flickr30k' and args.source_split != 'any' and source_split != args.source_split:
            skipped_split += 1
            continue
        image = to_pil(entry.get('image'))
        if image is None:
            continue
        caps = [c.strip() for c in extract_captions(entry)
                if isinstance(c, str) and c.strip()][:args.captions_per_image]
        if not caps:
            continue
        stem = Path(entry['filename']).stem if entry.get('filename') else f'{idx:05d}'
        image_id = f'{args.dataset}_{stem}'
        rel = f'data/raw/images/{image_id}.jpg'
        image.convert('RGB').save(ROOT / rel, quality=90)
        for cap in caps:
            if len(rows) >= args.pairs:
                break
            rows.append({'image_id': image_id, 'image_path': rel, 'caption': cap, 'source_split': source_split})
            bar.update(1)
        if len(rows) >= args.pairs:
            break
    bar.close()

    if len(rows) < args.pairs:
        print(f'Warning: only {len(rows)} usable pairs found')
    manifest = out / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['image_id', 'image_path', 'caption', 'source_split'])
        w.writeheader()
        w.writerows(rows)
    n_img = len({r['image_id'] for r in rows})
    print(f'Saved {len(rows)} pairs ({n_img} images) from {args.dataset} to {manifest}'
          + (f' | skipped {skipped_split} rows outside the official {args.source_split} split' if skipped_split else ''))


if __name__ == '__main__':
    main()
    # datasets' streaming iterator can leave background threads alive and hang
    # the interpreter after we break early; all files are already closed here.
    sys.stdout.flush()
    os._exit(0)
