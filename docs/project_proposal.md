---
title: "Image Captioning with CLIP and GPT-2"
subtitle: "Project Proposal and Milestone 1 Report"
---

| | |
|---|---|
| **Course** | Deep Learning for AI / [course number] |
| **Team** | Group 6 |
| **Members** | Yuhui Yin, Hanyue Zhu |
| **Date** | November 16, 2026 |
| **Repository** | [GitHub URL] |

## 1. Objective

Build a system that generates a natural-language caption for an input image. The approach pairs a pretrained vision–language encoder (**CLIP**) with a pretrained language model (**GPT-2**). A learned mapping network will translate the CLIP image embedding into a form GPT-2 can condition on.

**Milestone 1 goal:** a reproducible data and feature pipeline. That means a cleaned image–caption dataset (1,000–5,000 pairs), a working PyTorch / Hugging Face Transformers / CLIP environment, CLIP image embeddings, and GPT-2 caption tokenization, all checked by automated tests.

**Scope note.** Milestone 1 does **not** generate captions. Section 5.4 reports zero-shot CLIP *retrieval*, which ranks existing human-written captions, as a sanity check on the embeddings. It is not caption generation and not the performance of a model we trained.

## 2. Dataset

### 2.1 Choice

| | |
|---|---|
| Source | **Flickr30k** (Young, Lai, Hodosh & Hockenmaier, 2014), via Hugging Face's Parquet export of `nlphuji/flickr30k` |
| Option | **Flickr30k** (one of the assignment's listed options: COCO Captions, Flickr30k, or a curated subset) |
| Subset | The first 400 images, in dataset order, from the official Karpathy **train** split, each with its 5 human captions |
| Raw pairs | 2,000 (400 images × 5 captions) |
| Clean pairs | **1,999** |
| Unique images | **400** |
| Download | Streamed. Only the 400 needed images were downloaded (~25 MB), not the full dataset. |
| License | Not stated on the Hugging Face dataset card. **[To verify: Flickr30k terms of use]** |

**Why Flickr30k.** It is one of the assignment's listed datasets. Every image has five independent human captions, which supports multi-reference evaluation. Its captions are everyday descriptions of people and scenes that suit a GPT-2 decoder. A 400-image subset keeps local iteration fast on Apple Silicon (MPS) while staying within the 1,000–5,000-pair requirement.

**Official splits.** The source's `split` column has 29,000 / 1,014 / 1,000 train / val / test images, matching the standard Karpathy split. All 400 of our images come from the official *train* split (43 earlier rows from val/test were skipped), so the standard Flickr30k val and test images stay unseen and available for later evaluation.

### 2.2 Preprocessing (`src/preprocess.py`)

| Step | Rule | Pairs remaining |
|---|---|---|
| Raw manifest | Image path + caption for each pair | 2,000 |
| Missing fields | Drop rows missing an image ID, path, or caption | 2,000 |
| Normalization | Unicode NFKC, lowercase, collapse whitespace, remove space before punctuation, strip trailing period | 2,000 |
| Length filter | Keep captions of 3–40 words | 1,999 (removed: "two skateboarders") |
| De-duplication | Drop repeated (image, caption) pairs | 1,999 (no duplicates found) |
| Image validation | Decode every image fully; minimum side 64 px | 1,999 (0 corrupted or missing) |

The original casing and punctuation are kept in a `caption_raw` column.

**Caption statistics (clean):** mean 12.2 words (min 4, max 38). Mean 14.0 GPT-2 tokens including EOS (median 13, max 45).

### 2.3 Train / validation / test split

The split is 80 / 10 / 10 **grouped by image** (seed 42). All captions of an image fall in the same split, so no image appears in more than one split. `src/verify_data.py` checks this automatically.

| Split | Images | Caption pairs |
|---|---|---|
| Train | 320 | 1,599 |
| Validation | 40 | 200 |
| Test | 40 | 200 |
| **Total** | **400** | **1,999** |

These are our own splits *within* the 400-image subset. They are separate from Flickr30k's official splits; all 400 images come from the official train split.

### 2.4 Data integrity verification (`src/verify_data.py`)

| Check | Result |
|---|---|
| Raw pairs / unique images | 2,000 / 400 ✓ |
| Captions per image | exactly 5 for every image ✓ |
| Official source split of every image | train (400 / 400) ✓ |
| Missing fields / blank captions | 0 / 0 ✓ |
| Image files present on disk | 400 / 400 ✓ |
| Corrupted images (full decode) | 0 ✓ |
| Images appearing in more than one split | 0 ✓ |
| **Overall** | **PASS** |

## 3. Environment

| Component | Version |
|---|---|
| Python | 3.9.6 (virtual environment `.venv`) |
| PyTorch | 2.8.0 |
| Transformers | 4.57.6 |
| Datasets | 4.5.0 |
| Accelerator | Apple MPS (CUDA not available, CPU fallback supported) |
| Image encoder | `openai/clip-vit-base-patch32` |
| Tokenizer | `gpt2` (GPT2TokenizerFast) |

`src/check_environment.py` prints these versions and confirms all imports. Pinned requirements are in `requirements.txt`.

## 4. Proposed Architecture

```
image ──► CLIP ViT-B/32 image encoder (frozen) ──► 512-d embedding (L2-normalized)
                                                       │
                                            mapping network (to be trained)
                                                       │
                                                       ▼
                                  k prefix vectors in GPT-2 embedding space (768-d each)
                                                       │
caption tokens (teacher forcing) ──► GPT-2 decoder ──► next-token prediction ──► caption
```

* **Image encoder:** CLIP ViT-B/32, frozen. Implemented in Milestone 1.
* **Text side:** GPT-2 tokenizer (vocabulary 50,257). EOS `<|endoftext|>` is appended to each caption and also used as the padding token, padding positions get label −100 so the loss ignores them, and `max_len` is 24 (the 95th-percentile length, rounded up; 85 of 1,999 captions (4.3%) are truncated). Implemented in Milestone 1.
* **Mapping network + decoder:** planned. The design follows the prefix-conditioning idea of ClipCap (Mokady et al., 2021): map the CLIP vector to *k* prefix embeddings and train with cross-entropy on the caption tokens. **[To decide in Milestone 2: MLP vs. transformer mapper, prefix length *k*, whether GPT-2 is frozen or fine-tuned, decoding strategy.]**

## 5. Milestone 1 Results

### 5.1 CLIP image embeddings

| | |
|---|---|
| Output | `outputs/clip_image_embeddings.npy`, shape **400 × 512**, float32 |
| Row mapping | `outputs/clip_image_ids.csv` (image ID, path, split) |
| Checks | all values finite. Every vector has unit L2 norm (min = max = 1.000). |

### 5.2 GPT-2 caption tokenization

| | |
|---|---|
| Output | `outputs/caption_tokens.pt`: `input_ids`, `attention_mask`, `labels`, each **1,999 × 24**, plus aligned image IDs and splits |
| Round-trip test | `decode(encode(caption)) == caption` for **1,999 / 1,999** captions |
| Example | "two young guys with shaggy hair look at their hands while hanging out in the yard" → 18 tokens + EOS ("shaggy" becomes 3 sub-word tokens) |

### 5.3 Five sample image–caption tests

The first five test-split images were each checked for three things:

1. The image encodes to a valid 512-d unit vector.
2. Its reference caption round-trips through the GPT-2 tokenizer.
3. **Retrieval:** which existing captions CLIP ranks highest for the image.

All five pass checks 1 and 2.

![Five sample tests. The retrieved captions are existing human-written captions from the dataset, **not generated**. Green means the caption belongs to this image, red means it belongs to a different image.](figures/sample_tests.png)

| Image | Ground-truth caption (human) | CLIP top-1 retrieved caption (existing, not generated) | Cosine | Own caption? |
|---|---|---|---|---|
| flickr30k_1000344755 | someone in a blue shirt and hat is standing on stair and leaning against a window | man in blue shirt and jeans on ladder cleaning windows | 0.347 | ✓ |
| flickr30k_1001773457 | a black dog and a white dog with brown spots are staring at each other in the street | a black dog and a tri-colored dog playing with each other on the road | 0.354 | ✓ |
| flickr30k_1001896054 | a man with reflective safety clothes and ear protection drives a john deere tractor on a road | a man driving a john deere tractor on a main road in the country | 0.373 | ✓ |
| flickr30k_100207720 | a young woman with dark hair and wearing glasses is putting white powder on a cake using a sifter | (same caption) | 0.329 | ✓ |
| flickr30k_1002674143 | a small girl in the grass plays with fingerpaints in front of a white canvas with a rainbow on it | a little girl covered in paint sits in front of a painted rainbow with her hands in a bowl | 0.378 | ✓ |

**Generated caption:** N/A. Milestone 1 contains no caption decoder.

For all 5 images, the top-1 retrieved caption is one of the image's own references. It is often a *different* reference than the one listed first, since each image has five. Across the top-3 lists, 14 of 15 retrieved captions belong to the right image. The one miss is rank 2 for `flickr30k_1001773457` (two dogs), which belongs to another image of two dogs interacting. With only 5 samples, this shows the pipeline works but is not a performance estimate.

### 5.4 Embedding sanity check: zero-shot image→caption retrieval

For each image, every caption in the gallery is ranked by CLIP cosine similarity. A hit at *k* means **any** of the image's (~5) reference captions is in the top *k*. This is the standard multi-reference protocol, so having several valid captions per image is handled correctly.

| Protocol | Images | Gallery captions | R@1 | R@5 | R@10 | Chance R@1 |
|---|---|---|---|---|---|---|
| Full subset (all splits) | 400 | 1,999 | 0.890 | 0.985 | 0.993 | 0.0025 |
| Test images vs. test captions only | 40 | 200 | 1.000 | 1.000 | 1.000 | 0.025 |
| Val images vs. val captions only | 40 | 200 | 1.000 | 1.000 | 1.000 | 0.025 |

**How to interpret these numbers.**

* **This is not model performance.** CLIP is frozen and pretrained, and nothing was trained on this data. The numbers show that the image-embedding pipeline is wired correctly and that the embeddings carry meaning (R@1 is 356× chance on the full subset).
* **This is not caption generation.** Retrieval can only return captions that already exist in the dataset.
* **The held-out rows have tiny samples and hit the ceiling.** Each covers 40 images, so one image equals 2.5 percentage points, and 40 / 40 correct does not mean retrieval is perfect in general. Their smaller galleries (200 captions) also make the task easier, so they are **not comparable** to the full-subset row.
* **Possible pretraining overlap.** CLIP's pretraining data is not public, so we cannot rule out that some Flickr30k images or captions were seen during CLIP pretraining.
* **Metric verification.** The recall code (`src/evaluate_retrieval.py`) passes self-tests: a perfect ranking gives 1.0, a worst-case ranking gives 0.0, and random rankings give chance level. It is computed by two independent implementations that must agree. On the full subset, R@1 / R@5 / R@10 are 356 / 394 / 397 of 400 images.
* **Leakage.** No image crosses splits (verified). In the held-out rows, each image is ranked only against captions from its own split.

### 5.5 Milestone 1 checklist

| Requirement | Status |
|---|---|
| Choose dataset; clean and preprocess 1k–5k pairs | **Done.** Flickr30k: 1,999 clean pairs / 400 images. (Pending: license verification.) |
| Environment: PyTorch + Transformers + CLIP | **Done** |
| Baseline notebook: image → embedding; GPT-2 caption tokenization | **Done** (`notebooks/baseline.ipynb`, runs end to end) |
| Five image–caption tests | **Done** as retrieval and pipeline tests. **No generated captions** (decoder not yet built). |

## 6. Future Milestones

**[Dates to be agreed]**

1. **Milestone 2: caption generation.** Implement and train the mapping network + GPT-2 decoder on the train split, and use the validation split for model selection. Produce the first **generated** captions for the five sample images, alongside their references.
2. **Milestone 3: evaluation.** Report captioning metrics on the held-out test split only. Candidate metrics are BLEU-4, METEOR, ROUGE-L, CIDEr, and possibly CLIPScore **[final choice to be agreed]**. Include a qualitative error analysis.
3. **Possible extensions [to be agreed]:** scale to more Flickr30k images (up to the 5,000-pair limit) or to COCO Captions, compare decoding strategies, compare a frozen vs. fine-tuned GPT-2.

**Known limitations of the current data:** 400 images is small for training a decoder. The 40-image test split gives high-variance metrics. A larger subset (within the 5,000-pair limit) or the official Flickr30k (Karpathy) test split may be needed for reliable evaluation.

## 7. Team Roles

| Member | Milestone 1 | Future milestones |
|---|---|---|
| Yuhui Yin | All Milestone 1 implementation: dataset download and cleaning, data verification, environment setup, CLIP embedding pipeline, GPT-2 tokenization, retrieval evaluation, baseline notebook, five sample tests | [To be agreed] |
| Hanyue Zhu | [To be filled in] | [To be agreed] |

## 8. Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/check_environment.py
python src/download_dataset.py --pairs 2000   # Flickr30k; streams only the 400 needed images
python src/preprocess.py
python src/verify_data.py                     # must print RESULT: PASS
jupyter lab notebooks/baseline.ipynb          # runs the full Milestone 1 pipeline
```

## References

* Young, P., Lai, A., Hodosh, M., & Hockenmaier, J. (2014). From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions (Flickr30k). *Transactions of the Association for Computational Linguistics*, 2, 67–78.
* Karpathy, A., & Fei-Fei, L. (2015). Deep Visual-Semantic Alignments for Generating Image Descriptions (standard train/val/test split). *CVPR*.
* Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). *ICML*.
* Radford, A., et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI.
* Mokady, R., Hertz, A., & Bermano, A. H. (2021). ClipCap: CLIP Prefix for Image Captioning. *arXiv:2111.09734*.
