"""Text-image alignment with an independent CLIP model (ViT-B/32).

Two uses:
  1. Embedding sanity check on the real data: zero-shot text->image retrieval.
     Each caption is a query; the 400 images are the gallery; a hit at k means
     the caption's own image is in the top k. Frozen pretrained CLIP, nothing is
     trained, so this checks the text->embedding pipeline, not a model we built.
  2. CLIPScore = 100 * max(cos(image, text), 0) for generated images vs their
     prompts (the alignment metric planned for Milestone 3).

ViT-B/32 is deliberately a different model from the ViT-L/14 text encoder that
conditions Stable Diffusion, so the evaluator is not the generator's own encoder.

Outputs: outputs/retrieval_metrics.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
EVAL_MODEL_ID = 'openai/clip-vit-base-patch32'
KS = (1, 5, 10)


def get_device():
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_clip(device=None):
    device = device or get_device()
    model = CLIPModel.from_pretrained(EVAL_MODEL_ID).to(device).eval()
    return model, CLIPProcessor.from_pretrained(EVAL_MODEL_ID), device


def _features(out):
    # some transformers versions return a ModelOutput instead of a tensor
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def encode_images(images, model, processor, device, batch_size=32):
    """images: list of PIL images or paths relative to the repo root. Returns L2-normalized [n, 512]."""
    feats = []
    for i in range(0, len(images), batch_size):
        batch = [im if isinstance(im, Image.Image) else Image.open(ROOT / im) for im in images[i:i + batch_size]]
        px = processor(images=[im.convert('RGB') for im in batch], return_tensors='pt')['pixel_values']
        f = _features(model.get_image_features(pixel_values=px.to(device)))
        feats.append((f / f.norm(dim=-1, keepdim=True)).float().cpu())
    return torch.cat(feats).numpy()


@torch.no_grad()
def encode_texts(texts, model, processor, device, batch_size=256):
    feats = []
    for i in range(0, len(texts), batch_size):
        tok = processor(text=list(texts[i:i + batch_size]), return_tensors='pt', padding=True, truncation=True)
        f = _features(model.get_text_features(**tok.to(device)))
        feats.append((f / f.norm(dim=-1, keepdim=True)).float().cpu())
    return torch.cat(feats).numpy()


def cosine_sim(a, b):
    # NumPy 2.x + Apple Accelerate BLAS can emit spurious divide/overflow warnings on
    # matmul even for small finite inputs; silence them and verify the result instead.
    with np.errstate(all='ignore'):
        sim = np.asarray(a, np.float64) @ np.asarray(b, np.float64).T
    assert np.isfinite(sim).all(), 'non-finite similarity'
    return sim


def clip_score(img_emb, txt_emb):
    """Row-wise CLIPScore for aligned (image_i, text_i) pairs: 100 * max(cos, 0)."""
    cos = np.einsum('ij,ij->i', np.asarray(img_emb, np.float64), np.asarray(txt_emb, np.float64))
    return 100 * np.clip(cos, 0, None)


def target_rank(sim, target):
    """0-based rank of the correct gallery item for every query.

    sim:    [n_queries, n_gallery]
    target: [n_queries] index of each query's correct gallery item
    """
    target = np.asarray(target)
    # rank = number of gallery items scored strictly higher than the target (ties favour the target)
    return (sim > sim[np.arange(len(target)), target][:, None]).sum(axis=1)


def recall_at_k(ranks, ks=KS):
    return {f'R@{k}': float(np.mean(np.asarray(ranks) < k)) for k in ks}


def recall_bruteforce(sim, target, ks=KS):
    """Second, loop + sort based implementation used to cross-check target_rank."""
    out = {}
    for k in ks:
        hits = sum(int(target[q] in np.argsort(-sim[q], kind='stable')[:k]) for q in range(sim.shape[0]))
        out[f'R@{k}'] = hits / sim.shape[0]
    return out


def self_test():
    rng = np.random.default_rng(0)
    target = np.repeat(np.arange(50), 5)                    # 250 captions, 5 per image
    perfect = (target[:, None] == np.arange(50)[None, :]).astype(float)
    assert recall_at_k(target_rank(perfect, target)) == {'R@1': 1.0, 'R@5': 1.0, 'R@10': 1.0}
    assert recall_at_k(target_rank(1 - perfect, target))['R@10'] == 0.0   # target ranked last
    rand = rng.standard_normal((250, 50))
    a, b = recall_at_k(target_rank(rand, target)), recall_bruteforce(rand, target)
    assert all(abs(a[k] - b[k]) < 1e-12 for k in a), (a, b)
    r1 = np.mean([recall_at_k(target_rank(rng.standard_normal((250, 50)), target))['R@1'] for _ in range(200)])
    assert abs(r1 - 1 / 50) < 0.01, r1                     # random R@1 ≈ 1/gallery
    print('metric self-test: PASS (perfect=1.0, worst=0.0, random≈chance, two implementations agree)')


def evaluate_retrieval(img_emb, img_ids, img_split, txt_emb, cap_img_ids, cap_split):
    """Text->image retrieval on the full set and on per-split (held-out) galleries."""
    img_ids, img_split = np.asarray(img_ids), np.asarray(img_split)
    cap_img_ids, cap_split = np.asarray(cap_img_ids), np.asarray(cap_split)
    rows = []
    for name, img_mask, cap_mask in [
        ('full (all splits)', np.ones(len(img_ids), bool), np.ones(len(cap_img_ids), bool)),
        ('test (held-out gallery)', img_split == 'test', cap_split == 'test'),
        ('val (held-out gallery)', img_split == 'val', cap_split == 'val'),
    ]:
        index = {iid: i for i, iid in enumerate(img_ids[img_mask])}
        target = np.array([index[c] for c in cap_img_ids[cap_mask]])
        sim = cosine_sim(txt_emb[cap_mask], img_emb[img_mask])
        ranks = target_rank(sim, target)
        r, r2 = recall_at_k(ranks), recall_bruteforce(sim, target)
        assert all(abs(r[k] - r2[k]) < 1e-12 for k in r), (name, r, r2)
        rows.append({'protocol': name, 'n_captions': int(cap_mask.sum()), 'n_images': int(img_mask.sum()),
                     **{k: round(v, 3) for k, v in r.items()},
                     'median_rank': float(np.median(ranks) + 1),
                     'chance_R@1': round(1 / img_mask.sum(), 4)})
    return pd.DataFrame(rows)


def main():
    self_test()
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    images = df.drop_duplicates('image_id').reset_index(drop=True)
    model, processor, device = load_clip()
    img_emb = encode_images(images.image_path.tolist(), model, processor, device)
    txt_emb = encode_texts(df.caption.tolist(), model, processor, device)
    res = evaluate_retrieval(img_emb, images.image_id, images.split, txt_emb, df.image_id, df.split)
    res.to_csv(ROOT / 'outputs/retrieval_metrics.csv', index=False)
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
