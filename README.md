# From Words to Worlds — Text-to-Image Generation with CLIP + Stable Diffusion

IE 7615 Deep Learning for AI, generative project. A Transformer text encoder (CLIP) conditions a diffusion model (Stable Diffusion v1.5) to generate images from captions.

**Milestone 1 (project setup & dataset preparation)** covers the following:
- A verified Flickr30k subset of 400 images from the official train split and 1,999 clean caption–image pairs.
- Images normalized and resized to 512×512.
- A text→embedding pipeline that uses Stable Diffusion's own CLIP text encoder.
- An embedding sanity check.
- Five prompt→image test runs with pretrained Stable Diffusion.

Nothing is trained or fine-tuned in Milestone 1. For the LoRA fine-tuning, see Milestone 2 below.

## Milestone status
| Requirement (Milestone 1) | Where |
|---|---|
| Choose dataset; clean & preprocess 1k–5k pairs | `src/download_dataset.py`, `src/preprocess.py`, `src/verify_data.py` |
| Normalize & resize images | `src/image_preprocess.py` (512×512 center crop, [-1, 1]) |
| Environment: PyTorch + Diffusers + CLIP | `requirements.txt`, `src/check_environment.py` |
| Baseline notebook: text → embedding | `notebooks/baseline.ipynb`, `src/text_encoder.py` |
| 5 sample prompt→image test runs | `src/generate_samples.py` → `outputs/prompt_to_image_samples.png`, `outputs/generated/`, `outputs/generation_log.csv` |
| GitHub repo initialized | this repository |

## Results at a glance
| | |
|---|---|
| Data | Flickr30k: 2,000 raw → **1,999 clean pairs**, **400 images**. Split 320 / 40 / 40 images, grouped by image (no leakage) |
| Images | 400 × 3 × 512 × 512 in [-1, 1] (center crop + Lanczos; originals are ≤ 500 px, so this is a mild upscale) |
| Text conditioning | CLIP ViT-L/14 text encoder from SD v1.5: `[77, 768]` per caption. No caption exceeds 77 tokens |
| Sanity check (CLIP ViT-B/32, text→image, 1,999 captions vs 400 images) | R@1 0.716 · R@5 0.930 · R@10 0.964 (chance R@1 0.0025) |
| Prompt→image | 5 test-split captions → SD v1.5: 30 steps, guidance 7.5, 512×512, fixed seeds. CLIPScore logged |

The retrieval numbers come from a **frozen, pretrained CLIP**. They check that the text embeddings carry meaning; they are not the performance of a model we trained.

## Milestone 2: model integration & baseline results
`src/milestone2_experiments.py` connects the text encoder to the pretrained diffusion model and runs the parameter sweeps. Each of the 5 test prompts is encoded once with SD's CLIP ViT-L/14. The resulting `[77, 768]` `prompt_embeds` condition SD v1.5, with fixed seeds per prompt. Three sweeps, 205 images in total:
* **Classifier-free guidance** w ∈ {1, 3, 5, 7.5, 10, 15, 20}, with 2 seeds per prompt to measure diversity
* **Noise schedule / sampler × steps:** PNDM, DDIM, Euler, DPM++ 2M, DPM++ 2M Karras × {10, 20, 30, 50}
* **Conditioning strength** c′ = u + a(c − u), a ∈ {0 … 1.5}

| Deliverable | Where (`outputs/milestone2/`) |
|---|---|
| Training log (LoRA fine-tuning) | `finetune/training_log.txt`, `finetune/training_log.csv`, `finetune/training_loss.png` |
| Generation-run log (sweeps) | `run_log.txt` (timestamped), `generation_log.csv` (one row per image: config, seed, time, CLIPScore) |
| Early samples (10 images) | `finetune/early_samples/`: pretrained vs LoRA fine-tuned, DPM++ 2M 20 steps, w 7.5 (sweep comparison: `early_samples/`) |
| 1-page summary of observations | `milestone2_summary.md` |
| Tables / plots / grids | `summary_*.csv`, `plots_guidance_sampler.png`, `plot_conditioning.png`, `grid_*.jpg` |

Headline: no guidance (w=1) gives a CLIPScore of 27.3, while w ≥ 5 gives about 33.5–34, on par with real photos at 33.6. Diversity falls from 0.32 to 0.19 as w goes from 1 to 10. At 20 steps, DPM++ 2M matches the 30-step baseline (34.0 vs 33.8) and is 1.5× faster.

**Fine-tuning (training log).** `src/milestone2_finetune.py` trains rank-8 LoRA adapters on the UNet attention layers. That is 1.59 M parameters (0.19% of the UNet); the CLIP text encoder and the VAE stay frozen. Training uses the standard noise-prediction loss on the train split (320 images, 1,599 captions): 1,000 steps at batch 4 took 19.7 min. Validation loss goes from 0.16998 to 0.16970. On 40 test prompts, CLIPScore rises from 32.60 (pretrained) to 33.46 (fine-tuned), better on 26 of 40. Outputs are in `outputs/milestone2/finetune/`: `training_log.txt`/`.csv`, `training_loss.png`, `samples_log.csv`, and `early_samples/` (10 images, pretrained vs fine-tuned). The LoRA weights are git-ignored and regenerable.

```bash
python src/milestone2_experiments.py run       # ~13 min on an RTX 4060 Laptop GPU (fp16)
python src/milestone2_experiments.py report    # tables, plots, grids, early samples
python src/milestone2_finetune.py              # LoRA fine-tuning + pretrained vs fine-tuned samples, ~26 min (CUDA)
```
**Windows + NVIDIA:** `pip install -r requirements.txt` can install a CPU-only torch. Install the CUDA build that matches your driver, e.g. `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126` (driver ≥ 560). Tested with Python 3.13.7.

## Milestone 3: evaluation & analysis
`src/milestone3_evaluation.py` evaluates the pipeline on all 400 captions of the 80 held-out (validation + test) images, none of which the LoRA saw. Default setting: DPM++ 2M, 20 steps, 512×512, seed = caption index, so every comparison is paired.
* **Experiments:** guidance scale w ∈ {1, 3, 5, 7.5, 10, 15}; text embedding (last layer, penultimate layer, pooled vector only, shuffled words); pretrained vs the Milestone 2 LoRA; noise schedule (uniform, leading, Karras) × {10, 20, 30} steps; seed diversity (40 captions × 4 seeds); a safety-filter and demographic-bias audit.
* **Metrics:** FID, KID, Inception Score and precision/recall on Inception-v3 features (torch-fidelity); CLIPScore and CLIP R@1/R@5 from an independent CLIP ViT-B/32; LPIPS and CLIP distance between seeds; paired bootstrap CIs and Wilcoxon tests.
* **Results:** `notebooks/milestone3_evaluation.ipynb` (saved with outputs) recomputes every table and plot from the cached features.

```bash
pip install scipy torch-fidelity lpips                  # included in requirements.txt
python src/milestone3_evaluation.py generate            # ~4,000 images, resumable (GPU)
python src/milestone3_evaluation.py features            # Inception-v3 + CLIP features, cached
python src/milestone3_evaluation.py report              # metrics tables, plots, grids
python src/milestone3_evaluation.py schedule            # noise schedule x steps
python src/milestone3_evaluation.py diversity           # seed diversity
python src/milestone3_evaluation.py bias                # safety-filter + demographic audit
# quick end-to-end smoke test (tiny images, separate output folder):
python src/milestone3_evaluation.py all --n 12 --steps 4 --size 256 --out outputs/milestone3_smoke
```
The full run needs the LoRA weights from `python src/milestone2_finetune.py` (otherwise the fine-tuned model is skipped with a warning). Outputs go to `outputs/milestone3/` (git-ignored, about 1.6 GB of images). The main runs used one V100 and the schedule / diversity runs one H200; the SLURM job scripts are in `hpc/`.

## Full pipeline, in order
`check_environment.py` → `download_dataset.py` → `preprocess.py` → `image_preprocess.py` → `verify_data.py` → `generate_samples.py` → `milestone2_experiments.py run` / `report` → `milestone2_finetune.py` → `milestone3_evaluation.py all` (+ `schedule`, `diversity`, `bias`). All scripts are in `src/` and run from the repository root.

## Reproduce (macOS / Linux)
```bash
python3 -m venv .venv && source .venv/bin/activate     # tested with Python 3.9.6, Apple M4 (MPS)
pip install -r requirements.txt
python src/check_environment.py                         # versions + imports
python src/download_dataset.py --pairs 2000             # Flickr30k, streams only 400 images (~25 MB)
python src/preprocess.py                                # clean captions + image-grouped split
python src/image_preprocess.py                          # 512x512 center-crop resize
python src/verify_data.py                               # must print RESULT: PASS
jupyter lab notebooks/baseline.ipynb                    # full Milestone 1 pipeline
```
The standalone scripts `src/text_encoder.py`, `src/clip_alignment.py` and `src/generate_samples.py` do the same work as the notebook. The first run downloads the pretrained weights: Stable Diffusion v1.5 fp16 (about 2.6 GB) and CLIP ViT-B/32 (about 0.6 GB).

## Repository layout
```
src/
  check_environment.py   environment + version check
  download_dataset.py    stream Flickr30k subset (or --dataset flickr8k) -> data/raw/
  preprocess.py          caption normalization, filtering, dedupe, image validation, 80/10/10 split by image
  image_preprocess.py    center-crop + resize to 512x512, [-1, 1] tensor conversion
  verify_data.py         integrity checks (counts, missing/corrupt files, leakage, resized images)
  text_encoder.py        caption -> CLIP tokens -> SD v1.5 text-encoder embeddings [77, 768]
  clip_alignment.py      independent CLIP ViT-B/32: text->image Recall@K (self-tested) + CLIPScore
  generate_samples.py    5 prompt->image runs with pretrained Stable Diffusion v1.5
  milestone2_experiments.py  M2: guidance / sampler x steps / conditioning-strength sweeps + report
  milestone2_finetune.py     M2: LoRA fine-tuning of the SD UNet on the train split + training log + samples
  milestone3_evaluation.py   M3: FID/KID/IS/precision-recall, CLIPScore/R@k, guidance/embedding/LoRA/schedule
                             comparisons, seed diversity, safety-filter and bias audit
notebooks/baseline.ipynb end-to-end Milestone 1 baseline (saved with outputs)
notebooks/milestone3_evaluation.ipynb  Milestone 3 evaluation: tables, plots, image grids (saved with outputs)
hpc/                     SLURM scripts for the university GPU cluster (environment setup, M3 runs)
outputs/                 retrieval_metrics.csv, text_token_stats.txt, generation_log.csv,
                         prompt_to_image_samples.png, generated/*.png
                         (+ regenerable, git-ignored: text_tokens.pt, text_embeddings_pooled.npy)
data/                    git-ignored except cleaning_report.txt
docs/                    reports / proposal, kept locally (git-ignored)
```

## Notes
* **Dataset:** Flickr30k (Young et al., 2014), from the Parquet export of `nlphuji/flickr30k`. Only images from the official Karpathy train split are used. The dataset card states no license, so verify the terms of use before sharing images publicly.
* **Model:** `stable-diffusion-v1-5/stable-diffusion-v1-5` (CreativeML OpenRAIL-M license), loaded with its safety checker enabled.
* **Apple Silicon:** on MPS, generation runs in float32 with attention slicing, because float16 produces NaN latents there (black images). On CUDA it runs in float16; if an image comes out black, run `python src/generate_samples.py --fp32`.
* **NumPy warnings:** on macOS, NumPy 2.x with Apple Accelerate can emit spurious matmul `RuntimeWarning`s. `clip_alignment.cosine_sim` silences them and asserts that the result is finite.
