"""Integrity check for the Milestone 1 subset (no downloads).

Checks raw manifest + processed CSV: expected counts, missing fields,
missing/corrupted image files, per-image caption counts, split leakage.
Exits non-zero if any hard check fails.
"""
import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def check_image(rel):
    p = ROOT / rel
    if not p.exists():
        return 'missing'
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.convert('RGB').load()          # full decode catches truncated JPEGs
    except Exception as e:                   # noqa: BLE001
        return f'corrupt ({type(e).__name__})'
    return 'ok'


def main(expected_pairs=2000, expected_images=400):
    fails = []
    raw = pd.read_csv(ROOT / 'data/raw/manifest.csv')
    print(f'[raw] pairs={len(raw)}  unique images={raw.image_id.nunique()}')
    if len(raw) != expected_pairs:
        fails.append(f'raw pairs {len(raw)} != {expected_pairs}')
    if raw.image_id.nunique() != expected_images:
        fails.append(f'raw images {raw.image_id.nunique()} != {expected_images}')
    n_missing = int(raw[['image_id', 'image_path', 'caption']].isna().sum().sum())
    n_blank = int((raw.caption.astype(str).str.strip() == '').sum())
    print(f'[raw] missing fields={n_missing}  blank captions={n_blank}')
    if n_missing or n_blank:
        fails.append('raw manifest has missing/blank fields')
    if (raw.groupby('image_id').image_path.nunique() > 1).any():
        fails.append('an image_id maps to more than one file')

    status = {p: check_image(p) for p in raw.image_path.unique()}
    bad = {p: s for p, s in status.items() if s != 'ok'}
    print(f'[images] checked={len(status)}  ok={len(status) - len(bad)}  bad={len(bad)}')
    for p, s in bad.items():
        print('   ', s, p)
    if bad:
        fails.append(f'{len(bad)} missing/corrupted images')
    on_disk = len(list((ROOT / 'data/raw/images').glob('*.jpg')))
    print(f'[images] .jpg files on disk={on_disk}')

    if 'source_split' in raw.columns:
        src = raw.drop_duplicates('image_id').source_split.value_counts().to_dict()
        print(f'[raw] official source split of images: {src}')
        if set(src) != {'train'}:
            fails.append('images taken from outside the official train split')
    caps = raw.groupby('image_id').size()
    print(f'[raw] captions per image: min={caps.min()} max={caps.max()}')

    clean = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    print(f'[clean] pairs={len(clean)}  unique images={clean.image_id.nunique()}')
    dropped = raw.merge(clean[['image_id', 'caption_raw']], how='left',
                        left_on=['image_id', 'caption'], right_on=['image_id', 'caption_raw'],
                        indicator=True)
    dropped = dropped[dropped._merge == 'left_only']
    dupes = raw[raw.duplicated(['image_id', 'caption'])]
    print(f'[clean] removed by cleaning rules: {len(raw) - len(clean)} '
          f'({len(dropped)} too short, {len(dupes)} exact duplicate)')
    for _, r in pd.concat([dropped, dupes]).iterrows():
        print(f'    {r.image_id}: {r.caption!r}')
    leak = clean.groupby('image_id').split.nunique().gt(1).sum()
    print(f'[clean] images appearing in >1 split: {leak}')
    if leak:
        fails.append('split leakage')
    if not 1000 <= len(clean) <= 5000:
        fails.append('clean pairs outside 1k-5k')

    sized = [c for c in clean.columns if re.fullmatch(r'image_\d+_path', c)]
    for col in sized:                      # written by image_preprocess.py
        size = int(col.split('_')[1])
        paths = clean[col].dropna().unique()
        wrong = []
        for p in paths:
            if check_image(p) != 'ok':
                wrong.append(p)
                continue
            with Image.open(ROOT / p) as im:
                if im.size != (size, size) or im.mode != 'RGB':
                    wrong.append(p)
        print(f'[resized] {col}: {len(paths)} files, {len(wrong)} missing/corrupt/wrong size')
        if wrong or clean[col].isna().any() or len(paths) != clean.image_id.nunique():
            fails.append(f'resized images ({col}) incomplete')
    if not sized:
        print('[resized] no resized images yet (run python src/image_preprocess.py)')

    print('\nRESULT:', 'PASS' if not fails else 'FAIL -> ' + '; '.join(fails))
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
