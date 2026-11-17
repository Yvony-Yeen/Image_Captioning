"""Clean the raw manifest and split by image ID (no train/test leakage).

Cleaning steps:
  1. Drop rows with missing fields.
  2. Normalize captions: unicode NFKC, lowercase, collapse whitespace,
     strip stray spaces before punctuation, drop trailing period.
  3. Filter captions by word length (default 3–40 words).
  4. Drop duplicate (image, caption) pairs after normalization.
  5. Drop unreadable / tiny images.
  6. 80/10/10 split grouped by image_id.
Writes data/processed/clean_pairs.csv and data/processed/cleaning_report.txt.
"""
import argparse
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def normalize_caption(text: str) -> str:
    text = unicodedata.normalize('NFKC', str(text)).lower()
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)   # "dog ." -> "dog."
    text = text.rstrip(' .')
    return text


def image_ok(rel: str, min_side: int) -> bool:
    try:
        with Image.open(ROOT / rel) as im:
            im.verify()
        with Image.open(ROOT / rel) as im:   # verify() invalidates the handle
            return min(im.size) >= min_side
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-words', type=int, default=3)
    ap.add_argument('--max-words', type=int, default=40)
    ap.add_argument('--min-side', type=int, default=64)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    path = ROOT / 'data/raw/manifest.csv'
    if not path.exists():
        raise FileNotFoundError('Run python src/download_dataset.py --pairs 2000 first')
    df = pd.read_csv(path)
    report = [f'Raw pairs: {len(df)}']

    df = df.dropna(subset=['image_id', 'image_path', 'caption'])
    report.append(f'After dropping missing: {len(df)}')

    df['caption_raw'] = df['caption']
    df['caption'] = df['caption'].map(normalize_caption)
    n_words = df.caption.str.split().str.len()
    df = df[(n_words >= args.min_words) & (n_words <= args.max_words)]
    report.append(f'After length filter ({args.min_words}-{args.max_words} words): {len(df)}')

    df = df.drop_duplicates(subset=['image_id', 'caption'])
    report.append(f'After de-duplication: {len(df)}')

    ok = {p: image_ok(p, args.min_side) for p in df.image_path.unique()}
    df = df[df.image_path.map(ok)].copy()
    report.append(f'After image validation: {len(df)} ({sum(not v for v in ok.values())} bad images)')

    ids = sorted(df.image_id.unique())
    random.Random(args.seed).shuffle(ids)
    n = len(ids)
    train, val = set(ids[:int(.8 * n)]), set(ids[int(.8 * n):int(.9 * n)])
    df['split'] = df.image_id.map(lambda x: 'train' if x in train else 'val' if x in val else 'test')

    out = ROOT / 'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    cols = ['image_id', 'image_path', 'caption', 'caption_raw', 'split']
    if 'source_split' in df.columns:
        cols.append('source_split')    # official dataset split the image came from
    df[cols].to_csv(out / 'clean_pairs.csv', index=False)

    words = df.caption.str.split().str.len()
    report += [
        f'Unique images: {n}',
        f'Caption words: mean {words.mean():.1f}, min {words.min()}, max {words.max()}',
        'Split (pairs): ' + ', '.join(f'{k}={v}' for k, v in df.split.value_counts().items()),
        'Split (images): ' + ', '.join(f'{k}={v}' for k, v in df.drop_duplicates("image_id").split.value_counts().items()),
    ]
    (out / 'cleaning_report.txt').write_text('\n'.join(report) + '\n')
    print('\n'.join(report))
    if not 1000 <= len(df) <= 5000:
        print(f'WARNING: {len(df)} clean pairs is outside the 1,000–5,000 target')
    print('Saved:', out / 'clean_pairs.csv')


if __name__ == '__main__':
    main()
