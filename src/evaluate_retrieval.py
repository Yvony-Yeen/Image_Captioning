"""Zero-shot CLIP image->caption retrieval: an embedding sanity check, NOT caption generation.

For each image, all captions in the gallery are ranked by cosine similarity.
A query counts as a hit at k if ANY of the image's own reference captions
(Flickr30k/Flickr8k have 5 per image) is in the top k. This is the standard
multi-reference protocol for Flickr8k/30k and COCO retrieval.

Protocols reported:
  full     : 400 images vs all 1,996 captions (all splits)
  test     : 40 test images vs only the 199 test captions (held-out gallery)
  val      : 40 val images vs only the 200 val captions

CLIP is used frozen and pretrained (no training on this data), so the split is
not "held out from training" in our pipeline. CLIP's own pretraining data is not
public, so overlap with Flickr images cannot be ruled out.

Outputs: outputs/retrieval_metrics.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10)


def cosine_sim(a, b):
    # NumPy 2.x + Apple Accelerate BLAS emits spurious divide/overflow warnings on
    # matmul even for small finite inputs; we silence them and verify the result instead.
    with np.errstate(all='ignore'):
        sim = np.asarray(a, np.float64) @ np.asarray(b, np.float64).T
    assert np.isfinite(sim).all(), 'non-finite similarity'
    return sim


def first_hit_rank(sim, owner):
    """Rank (0-based) of the best-ranked correct caption for each image.

    sim:   [n_images, n_captions] similarity matrix
    owner: [n_captions] index of the image each caption belongs to
    """
    order = np.argsort(-sim, axis=1, kind='stable')
    correct = owner[order] == np.arange(sim.shape[0])[:, None]
    if not correct.any(axis=1).all():
        raise ValueError('some image has no caption in the gallery')
    return correct.argmax(axis=1)


def recall_from_ranks(ranks, ks=KS):
    return {f'R@{k}': float(np.mean(ranks < k)) for k in ks}


def recall_bruteforce(sim, owner, ks=KS):
    """Second, loop-based implementation used to cross-check first_hit_rank."""
    out = {}
    for k in ks:
        hits = 0
        for i in range(sim.shape[0]):
            topk = np.argpartition(-sim[i], kth=min(k, sim.shape[1] - 1))[:k]
            topk = topk[np.argsort(-sim[i, topk])][:k]
            hits += int(np.any(owner[topk] == i))
        out[f'R@{k}'] = hits / sim.shape[0]
    return out


def self_test():
    rng = np.random.default_rng(0)
    owner = np.repeat(np.arange(50), 5)                    # 50 images x 5 captions
    perfect = (owner[None, :] == np.arange(50)[:, None]).astype(float)
    assert recall_from_ranks(first_hit_rank(perfect, owner)) == {'R@1': 1.0, 'R@5': 1.0, 'R@10': 1.0}
    worst = 1 - perfect                                    # own captions ranked last
    assert recall_from_ranks(first_hit_rank(worst, owner))['R@10'] == 0.0
    rand = rng.standard_normal((50, 250))
    a, b = recall_from_ranks(first_hit_rank(rand, owner)), recall_bruteforce(rand, owner)
    assert all(abs(a[k] - b[k]) < 1e-12 for k in a), (a, b)
    # expected random R@1 = 5/250 = 0.02 over many trials
    r1 = np.mean([recall_from_ranks(first_hit_rank(rng.standard_normal((50, 250)), owner))['R@1']
                  for _ in range(200)])
    assert abs(r1 - 0.02) < 0.01, r1
    print('metric self-test: PASS (perfect=1.0, worst=0.0, random≈chance, two implementations agree)')


def evaluate(img_emb, img_ids, img_split, txt_emb, cap_img_ids, cap_split):
    img_ids, img_split = np.asarray(img_ids), np.asarray(img_split)
    cap_img_ids, cap_split = np.asarray(cap_img_ids), np.asarray(cap_split)
    rows = []
    for name, img_mask, cap_mask in [
        ('full (all splits)', np.ones(len(img_ids), bool), np.ones(len(cap_img_ids), bool)),
        ('test (held-out gallery)', img_split == 'test', cap_split == 'test'),
        ('val (held-out gallery)', img_split == 'val', cap_split == 'val'),
    ]:
        ids = img_ids[img_mask]
        index = {iid: i for i, iid in enumerate(ids)}
        owner = np.array([index[c] for c in cap_img_ids[cap_mask]])
        sim = cosine_sim(img_emb[img_mask], txt_emb[cap_mask])
        ranks = first_hit_rank(sim, owner)
        r, r2 = recall_from_ranks(ranks), recall_bruteforce(sim, owner)
        assert all(abs(r[k] - r2[k]) < 1e-12 for k in r), (name, r, r2)
        caps_per_img = cap_mask.sum() / img_mask.sum()
        rows.append({'protocol': name, 'n_images': int(img_mask.sum()), 'n_captions': int(cap_mask.sum()),
                     **{k: round(v, 3) for k, v in r.items()},
                     'median_rank': float(np.median(ranks) + 1),
                     'chance_R@1': round(caps_per_img / cap_mask.sum(), 4)})
    return pd.DataFrame(rows)


def main():
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from image_encoder import encode_texts, load_clip

    self_test()
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    ids = pd.read_csv(ROOT / 'outputs/clip_image_ids.csv')
    img_emb = np.load(ROOT / 'outputs/clip_image_embeddings.npy')
    assert len(ids) == len(img_emb)
    model, processor, device = load_clip()
    txt_emb = encode_texts(df.caption.tolist(), model, processor, device)
    res = evaluate(img_emb, ids.image_id, ids.split, txt_emb, df.image_id, df.split)
    res.to_csv(ROOT / 'outputs/retrieval_metrics.csv', index=False)
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
