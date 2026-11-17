# Image Captioning with CLIP + GPT-2 (Milestone 1)

Milestone 1 builds a reproducible data and feature pipeline: a Flickr30k subset (400 images from the official train split, 1,999 clean image–caption pairs), CLIP ViT-B/32 image embeddings, GPT-2 caption tokenization, and a zero-shot retrieval sanity check.

> **Milestone 1 does not generate captions.** The "five sample tests" show CLIP *retrieval*, which ranks existing human-written captions. Caption generation (CLIP → mapping network → GPT-2) is Milestone 2.

## Results at a glance
| | |
|---|---|
| Data | Flickr30k: 2,000 raw → **1,999 clean pairs**, **400 images**; split 320 / 40 / 40 images (grouped by image, no leakage) |
| CLIP embeddings | 400 × 512, L2-normalized |
| GPT-2 tokens | 1,999 × 24 (`input_ids`, `attention_mask`, `labels`); 1,999/1,999 round-trip exactly |
| Zero-shot retrieval (full subset, 1,999-caption gallery) | R@1 0.890 · R@5 0.985 · R@10 0.993 (chance R@1 0.0025) |

The retrieval numbers come from **frozen, pretrained CLIP**. They check that the embeddings carry meaning and are not the performance of a trained model. See `docs/project_proposal.pdf` §5.4 for held-out-gallery numbers and caveats.

## Reproduce (macOS / Linux)
```bash
python3 -m venv .venv && source .venv/bin/activate     # tested with Python 3.9.6
pip install -r requirements.txt
python src/check_environment.py                         # versions + imports
python src/download_dataset.py --pairs 2000             # Flickr30k, streams only 400 images (~25 MB)
python src/preprocess.py                                # clean + split -> data/processed/
python src/verify_data.py                               # must print RESULT: PASS
jupyter lab notebooks/baseline.ipynb                    # full Milestone 1 pipeline
```
Optional standalone scripts (the notebook already runs all of these): `src/image_encoder.py`, `src/caption_tokenizer.py`, `src/evaluate_retrieval.py`, `src/sample_tests.py`.

## Repository layout
```
src/
  check_environment.py   environment + version check
  download_dataset.py    stream Flickr30k subset (or --dataset flickr8k) -> data/raw/manifest.csv + images
  preprocess.py          normalize, filter, dedupe, validate, 80/10/10 split by image
  verify_data.py         integrity checks (counts, missing/corrupt files, leakage)
  image_encoder.py       CLIP ViT-B/32 image (and text) embeddings
  caption_tokenizer.py   GPT-2 tokenization with EOS, padding, loss mask
  evaluate_retrieval.py  zero-shot Recall@K (self-tested, two implementations)
  sample_tests.py        five-image retrieval figure + table
notebooks/baseline.ipynb end-to-end baseline (saved with outputs)
docs/                    project_proposal.md / .pdf, figures/, proposal.css
outputs/                 sample_tests.png, sample_results.csv, retrieval_metrics.csv, token_stats.txt
                         (+ regenerable, git-ignored: clip_image_embeddings.npy, clip_image_ids.csv, caption_tokens.pt)
data/                    git-ignored except cleaning_report.txt
```

## Rebuilding the PDF
```bash
cd docs && pandoc project_proposal.md -s --self-contained --css proposal.css -o proposal.html
# then print proposal.html to PDF (e.g. Chrome: --headless --print-to-pdf=project_proposal.pdf)
```

## Notes
* Dataset: Flickr30k (Young et al., 2014) via the Parquet export of `nlphuji/flickr30k`; only images from the official Karpathy train split are used. No license is stated on the dataset card, so verify the terms of use before sharing images publicly.
* On macOS, NumPy 2.x with Apple Accelerate can emit spurious `RuntimeWarning`s on matmul. `evaluate_retrieval.cosine_sim` silences them and asserts that the result is finite.
