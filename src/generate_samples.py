"""Five sample prompt -> image test runs with pretrained Stable Diffusion v1.5.

Baseline by default (--lora adds our Milestone 2 LoRA, for the live demo). The
prompts are human captions of 5 images from our test split. They are encoded by
text_encoder.encode_text (CLIP ViT-L/14, the Milestone 1 text->embedding
pipeline) and passed to the UNet as `prompt_embeds`, with the empty-prompt
embedding as the classifier-free-guidance negative.

The real Flickr30k photo is shown only as a reference for the prompt. It is
NOT an input to generation. Alignment is scored with an independent CLIP
ViT-B/32 (CLIPScore = 100 * max(cos, 0)) for both the generated and the real
image, so the real photo's score gives a reference point.

Outputs (outputs/):
  generated/sample_{k}_{image_id}.png   the 5 generated images (512x512)
  prompt_to_image_samples.png           prompt | real reference | generated
  generation_log.csv                    prompt, seed, steps, guidance, scheduler, time, CLIPScores
"""
import argparse
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from text_encoder import SD_MODEL_ID, SD_VARIANT, encode_text, get_device  # noqa: E402

DEFAULTS = dict(steps=30, guidance=7.5, seed=0, size=512)


def load_pipeline(device=None, dtype=None):
    from diffusers import StableDiffusionPipeline
    device = device or get_device()
    # float16 on MPS produces NaN latents (-> black images that the safety checker flags),
    # so Apple Silicon computes in float32; the fp16 weights are upcast on load.
    dtype = dtype or (torch.float16 if device == 'cuda' else torch.float32)
    pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL_ID, variant=SD_VARIANT, torch_dtype=dtype).to(device)
    if device == 'mps':
        pipe.enable_attention_slicing()      # recommended on Apple Silicon with < 64 GB RAM
    pipe.set_progress_bar_config(disable=True)
    return pipe


def select_prompts(df, n=5, split='test'):
    """First caption of the first n images of a split (deterministic)."""
    first = df[df.split == split].drop_duplicates('image_id').head(n)
    return first.reset_index(drop=True)


@torch.no_grad()
def generate(pipe, prompts, steps, guidance, seed, size):
    """One image per prompt; seed + k for prompt k so every run is reproducible."""
    cond, _ = encode_text(list(prompts), pipe.tokenizer, pipe.text_encoder, pipe.device)
    uncond, _ = encode_text([''], pipe.tokenizer, pipe.text_encoder, pipe.device)
    images, flags, seconds = [], [], []
    for k in range(len(prompts)):
        g = torch.Generator('cpu').manual_seed(seed + k)
        t0 = time.time()
        out = pipe(prompt_embeds=cond[k:k + 1].to(pipe.device, pipe.dtype),
                   negative_prompt_embeds=uncond.to(pipe.device, pipe.dtype),
                   num_inference_steps=steps, guidance_scale=guidance,
                   height=size, width=size, generator=g)
        seconds.append(time.time() - t0)
        img = out.images[0]
        flagged = bool((out.nsfw_content_detected or [False])[0])
        if np.asarray(img).max() == 0:
            # an all-black image is either a safety-checker block or NaNs from half precision
            print(f'WARNING sample {k + 1}: all-black image (safety_flagged={flagged}); '
                  f'if dtype is float16, retry with --fp32')
        images.append(img)
        flags.append(flagged)
    return images, flags, seconds, tuple(cond.shape[1:])


def run_prompt_tests(df, pipe, n=5, steps=DEFAULTS['steps'], guidance=DEFAULTS['guidance'],
                     seed=DEFAULTS['seed'], size=DEFAULTS['size'], out_dir=None, lora=False):
    import matplotlib.pyplot as plt
    from PIL import Image
    from clip_alignment import clip_score, encode_images, encode_texts, load_clip

    picks = select_prompts(df, n)
    prompts = picks.caption.tolist()
    gen, flags, secs, cond_shape = generate(pipe, prompts, steps, guidance, seed, size)

    clip, proc, dev = load_clip()
    t = encode_texts(prompts, clip, proc, dev)
    real = [Image.open(ROOT / p).convert('RGB') for p in picks.image_path]
    cs_gen = clip_score(encode_images(gen, clip, proc, dev), t)
    cs_real = clip_score(encode_images(real, clip, proc, dev), t)

    log = pd.DataFrame({
        'sample': range(1, n + 1), 'prompt': prompts, 'prompt_source_image_id': picks.image_id,
        'seed': [seed + k for k in range(n)], 'steps': steps, 'guidance_scale': guidance,
        'scheduler': type(pipe.scheduler).__name__, 'height': size, 'width': size,
        'conditioning_shape': str(cond_shape), 'model': SD_MODEL_ID + (' + LoRA' if lora else ''),
        'dtype': str(pipe.dtype).replace('torch.', ''), 'device': str(pipe.device),
        'seconds': np.round(secs, 1), 'safety_flagged': flags,
        'clipscore_generated': np.round(cs_gen, 2), 'clipscore_real_reference': np.round(cs_real, 2),
    })

    fig, axes = plt.subplots(n, 3, figsize=(12, 3.6 * n), gridspec_kw={'width_ratios': [1.05, 1, 1]})
    fig.suptitle(f'{n} prompt→image test runs: {"Stable Diffusion v1.5 + our LoRA (fine-tuned on Flickr30k)" if lora else "pretrained Stable Diffusion v1.5 (no fine-tuning)"}\n'
                 f'{steps} steps · guidance {guidance} · {log.scheduler[0]} · {size}×{size}', fontsize=13,
                 fontweight='bold')
    for k in range(n):
        a_txt, a_real, a_gen = axes[k]
        a_txt.axis('off')
        a_txt.text(0, 0.95, f'Prompt {k + 1}  (seed {seed + k})', fontsize=10, fontweight='bold', va='top')
        a_txt.text(0, 0.80, textwrap.fill(f'"{prompts[k]}"', 34), fontsize=10, va='top')
        a_txt.text(0, 0.18, f'CLIPScore generated: {cs_gen[k]:.1f}\nCLIPScore real photo: {cs_real[k]:.1f}',
                   fontsize=9, color='#57606a', va='top')
        a_real.imshow(real[k]); a_real.axis('off')
        a_real.set_title('Real Flickr30k photo (reference only)', fontsize=9)
        a_gen.imshow(gen[k]); a_gen.axis('off')
        a_gen.set_title('GENERATED by SD + LoRA' if lora else 'GENERATED by Stable Diffusion', fontsize=9, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if out_dir is not None:
        out_dir = Path(out_dir)
        (out_dir / 'generated').mkdir(parents=True, exist_ok=True)
        for k, img in enumerate(gen):
            img.save(out_dir / 'generated' / f'sample_{k + 1}_{picks.image_id[k]}.png')
        fig.savefig(out_dir / 'prompt_to_image_samples.png', dpi=110, bbox_inches='tight')
        log.to_csv(out_dir / 'generation_log.csv', index=False)
    return fig, log, gen


def main():
    import matplotlib
    matplotlib.use('Agg')
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    ap.add_argument('--guidance', type=float, default=DEFAULTS['guidance'])
    ap.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    ap.add_argument('--fp32', action='store_true', help='force float32 (default on MPS/CPU; fp16 on CUDA)')
    ap.add_argument('--lora', action='store_true',
                    help='attach the Milestone 2 LoRA (outputs/milestone2/finetune/lora/unet_lora.safetensors); '
                         'results go to outputs/demo_lora/ so the committed baseline outputs are not overwritten')
    args = ap.parse_args()
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    pipe = load_pipeline(dtype=torch.float32 if args.fp32 else None)
    out_dir = ROOT / 'outputs'
    if args.lora:
        from milestone3_evaluation import LORA_PATH, load_lora
        if not LORA_PATH.exists():
            raise SystemExit(f'{LORA_PATH.relative_to(ROOT)} not found: run python src/milestone2_finetune.py first')
        print(f'loaded LoRA adapter (rank {load_lora(pipe)}) from {LORA_PATH.relative_to(ROOT)}')
        out_dir = ROOT / 'outputs/demo_lora'
    _, log, _ = run_prompt_tests(df, pipe, args.n, args.steps, args.guidance, args.seed, out_dir=out_dir, lora=args.lora)
    print(log[['sample', 'prompt', 'seconds', 'clipscore_generated', 'clipscore_real_reference']].to_string(index=False))


if __name__ == '__main__':
    main()
