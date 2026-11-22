"""Milestone 2: fine-tune Stable Diffusion v1.5 on our Flickr30k train split (LoRA)
and record the training log + early samples.

What is trained: low-rank adapters (LoRA) on the UNet attention projections
(to_q, to_k, to_v, to_out). The CLIP ViT-L/14 text encoder, the VAE, and the
original UNet weights stay frozen. Each step uses the standard diffusion
objective: encode an image with the VAE, add noise at a random timestep t, and
train the UNet (conditioned on the caption's [77, 768] CLIP embedding through
cross-attention) to predict that noise (MSE). Captions are replaced by the empty
prompt 10% of the time, so classifier-free guidance still works after training.

Data: train split = 320 images / 1,599 captions. Validation loss is measured on
the 200 val captions, with fixed noise and timesteps so the points are
comparable. Step 0 is the pretrained model before any update.

Afterwards, the test prompts are generated twice from the same seeds, once with
the LoRA disabled (pretrained) and once with it enabled (fine-tuned), and scored
with the independent CLIP ViT-B/32.

Usage
  python src/milestone2_finetune.py            # RTX 4060 laptop: ~15-20 min

Outputs (outputs/milestone2/finetune/)
  training_log.txt / training_log.csv   timestamped log; per-step train loss, lr, val loss
  training_loss.png                     loss curves
  samples_log.csv                       pretrained vs fine-tuned: prompt, seed, CLIPScore
  early_samples_finetune.png            5 prompts: real | pretrained | fine-tuned (10 generated images)
  early_samples/                        those 10 images
  lora/unet_lora.safetensors            trained LoRA weights (git-ignored)
  images/                               all generated test images (git-ignored)
"""
import argparse
import math
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from generate_samples import load_pipeline  # noqa: E402
from image_preprocess import to_model_tensor  # noqa: E402
from milestone2_experiments import RunLog, make_scheduler, sync  # noqa: E402
from text_encoder import SD_MODEL_ID, encode_text  # noqa: E402

OUT = ROOT / 'outputs/milestone2/finetune'


@torch.no_grad()
def encode_latents(paths, vae, device, seed):
    """512x512 images -> scaled VAE latents [n, 4, 64, 64] (fp16, on device)."""
    g = torch.Generator(device).manual_seed(seed)
    lats = []
    for p in tqdm(paths, desc='VAE encode'):
        x = to_model_tensor(Image.open(ROOT / p))[None].to(device, vae.dtype)
        lats.append(vae.encode(x).latent_dist.sample(generator=g) * vae.config.scaling_factor)
    return torch.cat(lats)


def caption_data(df, split, pipe, img_index, latents_by_path):
    d = df[df.split == split].reset_index(drop=True)
    hidden, _ = encode_text(d.caption.tolist(), pipe.tokenizer, pipe.text_encoder, pipe.device)
    lat_idx = torch.tensor([img_index[p] for p in d.image_512_path], device=pipe.device)
    return d, hidden.to(pipe.device, pipe.dtype), lat_idx


@torch.no_grad()
def val_loss(unet, sched, latents, lat_idx, hidden, noise, t, bs=8):
    unet.eval()
    losses = []
    for i in range(0, len(lat_idx), bs):
        lat = latents[lat_idx[i:i + bs]].float()
        noisy = sched.add_noise(lat, noise[i:i + bs], t[i:i + bs])
        with torch.autocast('cuda', dtype=torch.float16):
            pred = unet(noisy.half(), t[i:i + bs], encoder_hidden_states=hidden[i:i + bs]).sample
        losses.append(F.mse_loss(pred.float(), noise[i:i + bs], reduction='none').mean(dim=(1, 2, 3)))
    unet.train()
    return torch.cat(losses).mean().item()


def train(args, pipe, df, log):
    from diffusers import DDPMScheduler
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    dev = pipe.device
    unet, vae = pipe.unet, pipe.vae
    for m in (unet, vae, pipe.text_encoder):
        m.requires_grad_(False)

    # latents for every train/val image, computed once (the VAE is frozen)
    paths = sorted(df[df.split.isin(['train', 'val'])].image_512_path.unique())
    latents = encode_latents(paths, vae, dev, args.seed)
    img_index = {p: i for i, p in enumerate(paths)}
    tr, tr_hidden, tr_lat = caption_data(df, 'train', pipe, img_index, latents)
    va, va_hidden, va_lat = caption_data(df, 'val', pipe, img_index, latents)
    uncond, _ = encode_text([''], pipe.tokenizer, pipe.text_encoder, dev)
    uncond = uncond.to(dev, pipe.dtype)
    log(f'data: train {len(tr)} captions / {tr.image_id.nunique()} images, '
        f'val {len(va)} captions / {va.image_id.nunique()} images, latents {tuple(latents.shape)}')

    sched = DDPMScheduler.from_pretrained(SD_MODEL_ID, subfolder='scheduler')
    gen = torch.Generator(dev).manual_seed(args.seed + 1)
    va_noise = torch.randn(len(va), 4, 64, 64, generator=gen, device=dev)
    va_t = torch.randint(0, sched.config.num_train_timesteps, (len(va),), generator=gen, device=dev)

    unet.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights='gaussian',
                                target_modules=['to_q', 'to_k', 'to_v', 'to_out.0']))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()            # trainable LoRA weights in fp32, frozen UNet in fp16
    unet.enable_gradient_checkpointing()
    unet.train()
    n_train = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in unet.parameters())
    log(f'LoRA rank {args.rank} on UNet attention: {n_train:,} trainable / {n_total:,} UNet parameters '
        f'({100 * n_train / n_total:.2f}%)')
    log(f'steps {args.steps} | batch {args.batch} | lr {args.lr} (warm-up {args.warmup}, cosine) | AdamW | '
        f'caption dropout {args.cond_dropout} | fp16 autocast + grad scaling | timesteps U[0, 1000)')

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    lr_at = lambda s: args.lr * (s / args.warmup if s < args.warmup
                                 else 0.5 * (1 + math.cos(math.pi * (s - args.warmup) / (args.steps - args.warmup))))
    scaler = torch.amp.GradScaler('cuda')
    torch.manual_seed(args.seed)

    rows = []
    v0 = val_loss(unet, sched, latents, va_lat, va_hidden, va_noise, va_t)
    rows.append({'step': 0, 'train_loss': np.nan, 'lr': 0.0, 'val_loss': round(v0, 5), 'elapsed_s': 0.0})
    log(f'step     0 | val loss {v0:.5f}  (pretrained, before fine-tuning)')
    window, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(tr), (args.batch,), device=dev)
        lat = latents[tr_lat[idx]].float()
        hid = tr_hidden[idx].clone()
        drop = torch.rand(args.batch, device=dev) < args.cond_dropout
        hid[drop] = uncond[0]
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (args.batch,), device=dev)
        noisy = sched.add_noise(lat, noise, t)
        for gparam in opt.param_groups:
            gparam['lr'] = lr_at(step)
        with torch.autocast('cuda', dtype=torch.float16):
            pred = unet(noisy.half(), t, encoder_hidden_states=hid).sample
        loss = F.mse_loss(pred.float(), noise)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        window.append(loss.item())

        if step % args.log_every == 0:
            row = {'step': step, 'train_loss': round(float(np.mean(window)), 5), 'lr': lr_at(step),
                   'val_loss': np.nan, 'elapsed_s': round(time.time() - t0, 1)}
            window = []
            if step % args.eval_every == 0 or step == args.steps:
                row['val_loss'] = round(val_loss(unet, sched, latents, va_lat, va_hidden, va_noise, va_t), 5)
            rows.append(row)
            if step % args.eval_every == 0 or step == args.steps:
                log(f'step {step:5d} | train loss {row["train_loss"]:.5f} | val loss {row["val_loss"]:.5f} | '
                    f'lr {row["lr"]:.2e} | {row["elapsed_s"]:6.1f} s | '
                    f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB peak')
    log(f'training done: {args.steps} steps in {(time.time() - t0) / 60:.1f} min '
        f'({args.steps * args.batch / tr.image_id.nunique():.1f} passes over the train images)')

    hist = pd.DataFrame(rows)
    hist.to_csv(OUT / 'training_log.csv', index=False)
    (OUT / 'lora').mkdir(exist_ok=True)
    save_file({k: v.detach().half().contiguous().cpu() for k, v in get_peft_model_state_dict(unet).items()},
              OUT / 'lora/unet_lora.safetensors')
    for p in params:
        p.data = p.data.half()             # back to the pipeline dtype for inference
    unet.eval()
    log(f'saved LoRA weights to {(OUT / "lora/unet_lora.safetensors").relative_to(ROOT)}')
    return hist


def plot_loss(hist):
    import matplotlib.pyplot as plt
    tr = hist.dropna(subset=['train_loss'])
    va = hist.dropna(subset=['val_loss'])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(tr.step, tr.train_loss, color='#9aa4b1', lw=1, label='train loss (mean of 10 steps)')
    ax.plot(tr.step, tr.train_loss.ewm(span=10).mean(), color='#1f6feb', lw=2, label='train loss (smoothed)')
    ax.plot(va.step, va.val_loss, 'o-', color='#d1242f', lw=2, label='val loss (fixed noise / t)')
    ax.set(xlabel='training step', ylabel='noise-prediction MSE',
           title='LoRA fine-tuning of SD v1.5 UNet on Flickr30k train split')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'training_loss.png', dpi=110)
    plt.close(fig)


@torch.no_grad()
def compare_samples(args, pipe, df, log):
    import matplotlib.pyplot as plt
    from clip_alignment import clip_score, encode_images, encode_texts, load_clip

    test = df[df.split == 'test'].drop_duplicates('image_id').reset_index(drop=True).head(args.n_test)
    prompts = test.caption.tolist()
    (OUT / 'images').mkdir(exist_ok=True)
    pipe.scheduler = make_scheduler(args.sampler, dict(pipe.scheduler.config))
    cond, _ = encode_text(prompts, pipe.tokenizer, pipe.text_encoder, pipe.device)
    uncond, _ = encode_text([''], pipe.tokenizer, pipe.text_encoder, pipe.device)
    cond, uncond = cond.to(pipe.device, pipe.dtype), uncond.to(pipe.device, pipe.dtype)

    rows = []
    for model in ('pretrained', 'finetuned'):
        pipe.unet.disable_adapters() if model == 'pretrained' else pipe.unet.enable_adapters()
        for i in range(0, len(prompts), 5):
            k = list(range(i, min(i + 5, len(prompts))))
            gens = [torch.Generator('cpu').manual_seed(args.seed + j) for j in k]
            sync(pipe.device)
            t0 = time.time()
            out = pipe(prompt_embeds=cond[k], negative_prompt_embeds=uncond.expand(len(k), -1, -1),
                       num_inference_steps=args.sample_steps, guidance_scale=args.guidance, generator=gens)
            sync(pipe.device)
            dt = (time.time() - t0) / len(k)
            for j, img in zip(k, out.images):
                rel = f'outputs/milestone2/finetune/images/{model}_p{j + 1}_s{args.seed + j}.png'
                img.save(ROOT / rel)
                rows.append({'model': model, 'prompt_idx': j + 1, 'prompt': prompts[j],
                             'prompt_source_image_id': test.image_id[j], 'seed': args.seed + j,
                             'sampler': args.sampler, 'steps': args.sample_steps, 'guidance_scale': args.guidance,
                             'seconds_per_image': round(dt, 2),
                             'safety_flagged': bool((out.nsfw_content_detected or [False] * 5)[k.index(j)]),
                             'path': rel})
        log(f'generated {len(prompts)} test images with the {model} UNet')

    res = pd.DataFrame(rows)
    clip, proc, dev = load_clip()
    txt = encode_texts(prompts, clip, proc, dev)
    res['clipscore'] = np.round(clip_score(encode_images(res.path.tolist(), clip, proc, dev),
                                           txt[res.prompt_idx - 1]), 2)
    real = clip_score(encode_images(test.image_path.tolist(), clip, proc, dev), txt)
    res['clipscore_real_reference'] = np.round(real[res.prompt_idx - 1], 2)
    res.to_csv(OUT / 'samples_log.csv', index=False)
    m = res.groupby('model').clipscore.agg(['mean', 'std'])
    log(f'CLIPScore on {len(prompts)} test prompts ({args.sampler}, {args.sample_steps} steps, w {args.guidance:g}): '
        f'pretrained {m.loc["pretrained", "mean"]:.2f} ± {m.loc["pretrained", "std"]:.2f} | '
        f'fine-tuned {m.loc["finetuned", "mean"]:.2f} ± {m.loc["finetuned", "std"]:.2f} | '
        f'real photos {real.mean():.2f}')

    # early samples: first 5 test prompts, pretrained vs fine-tuned (10 generated images)
    early = OUT / 'early_samples'
    early.mkdir(exist_ok=True)
    n = 5
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.6 * n), gridspec_kw={'width_ratios': [1.1, 1, 1, 1]})
    fig.suptitle(f'Early samples — pretrained vs LoRA fine-tuned SD v1.5 ({args.steps} steps on Flickr30k train)\n'
                 f'{args.sampler}, {args.sample_steps} sampling steps, guidance {args.guidance:g}, same seed per row',
                 fontsize=12, fontweight='bold')
    for r in range(n):
        p = res[(res.prompt_idx == r + 1) & (res.model == 'pretrained')].iloc[0]
        f = res[(res.prompt_idx == r + 1) & (res.model == 'finetuned')].iloc[0]
        for row in (p, f):
            Image.open(ROOT / row.path).save(early / f'p{r + 1}_{row.model}.png')
        a_txt, a_real, a_p, a_f = axes[r]
        a_txt.axis('off')
        a_txt.text(0, .95, f'Prompt {r + 1} (seed {p.seed})', fontweight='bold', va='top')
        a_txt.text(0, .8, textwrap.fill(f'"{p.prompt}"', 32), va='top')
        a_txt.text(0, .15, f'CLIPScore pretrained: {p.clipscore:.1f}\nCLIPScore fine-tuned: {f.clipscore:.1f}\n'
                           f'CLIPScore real photo: {p.clipscore_real_reference:.1f}', fontsize=9, color='#57606a',
                   va='top')
        a_real.imshow(Image.open(ROOT / test.image_path[r]).convert('RGB'))
        a_real.set_title('real photo (reference only)', fontsize=9)
        a_p.imshow(Image.open(ROOT / p.path)); a_p.set_title('pretrained SD v1.5', fontsize=9)
        a_f.imshow(Image.open(ROOT / f.path)); a_f.set_title('LoRA fine-tuned (ours)', fontsize=9, fontweight='bold')
        for a in (a_real, a_p, a_f):
            a.axis('off')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(early / 'early_samples_finetune.png', dpi=90)
    plt.close(fig)
    return res


def main():
    import matplotlib
    matplotlib.use('Agg')
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--cond-dropout', type=float, default=0.1)
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-test', type=int, default=40, help='test prompts for the pretrained vs fine-tuned comparison')
    ap.add_argument('--sampler', default='dpmpp_2m')
    ap.add_argument('--sample-steps', type=int, default=20)
    ap.add_argument('--guidance', type=float, default=7.5)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('Fine-tuning needs a CUDA GPU (install the CUDA build of torch, see README)')

    OUT.mkdir(parents=True, exist_ok=True)
    log = RunLog(OUT / 'training_log.txt')
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    pipe = load_pipeline()
    pipe.set_progress_bar_config(disable=True)
    log(f'torch {torch.__version__} | {torch.cuda.get_device_name(0)} | base model {SD_MODEL_ID} (fp16)')
    hist = train(args, pipe, df, log)
    plot_loss(hist)
    compare_samples(args, pipe, df, log)
    log(f'saved to {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
