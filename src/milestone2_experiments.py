"""Milestone 2: text-encoder + Stable Diffusion integration, baseline conditional
generation, and sweeps over guidance, noise schedule / sampler, steps and
conditioning strength.

Pretrained Stable Diffusion v1.5, no fine-tuning. The prompts are the same 5
test-split captions as Milestone 1. Each one is encoded once with SD's CLIP
ViT-L/14 text encoder (text_encoder.encode_text), and the result goes to the
UNet as `prompt_embeds`. Prompt k always uses seed k (+100 for the second
replicate), so every setting starts from the same initial noise and only the
swept parameter changes. The baseline cell (PNDM, 30 steps, w = 7.5,
replicate 0) is the Milestone 1 configuration.

Experiments
  guidance      classifier-free guidance scale w in {1, 3, 5, 7.5, 10, 15, 20}. With w = 1,
                diffusers skips the unconditional pass (pure conditional sampling).
                Two seeds per prompt: diversity = 1 - cos(CLIP image embeddings of the two seeds).
  sampler       noise schedule / sampler x steps: PNDM, DDIM, Euler, DPM++ 2M,
                DPM++ 2M with Karras sigmas, x {10, 20, 30, 50} steps, w = 7.5.
  conditioning  conditioning strength a: c' = u + a (c - u), a in {0, .25, .5, .75, 1, 1.25, 1.5},
                where u is the empty-prompt embedding. a = 0 is unconditional. w = 7.5.

Usage
  python src/milestone2_experiments.py run      # generate + score (RTX 4060 laptop: ~10 min)
  python src/milestone2_experiments.py report   # tables, plots, grids, early samples

Outputs (outputs/milestone2/)
  generation_log.csv     one row per generated image (config, seed, seconds, CLIPScore)
  run_log.txt            timestamped run log (environment, per-batch time, per-config CLIPScore)
  summary_*.csv, *.png   aggregated tables, plots, comparison grids
  early_samples/         the 10 early samples (baseline vs tuned config) + early_samples.png
  images/                every generated image (git-ignored, regenerable)
"""
import argparse
import platform
import shutil
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from generate_samples import load_pipeline, select_prompts  # noqa: E402
from text_encoder import SD_MODEL_ID, encode_text  # noqa: E402

OUT = ROOT / 'outputs/milestone2'
BASE = dict(scheduler='pndm', steps=30, guidance=7.5, alpha=1.0)
GUIDANCE = [1.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0]
SCHEDULER_NAMES = ['pndm', 'ddim', 'euler', 'dpmpp_2m', 'dpmpp_2m_karras']
STEPS = [10, 20, 30, 50]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
LABELS = {'pndm': 'PNDM (SD default)', 'ddim': 'DDIM', 'euler': 'Euler',
          'dpmpp_2m': 'DPM++ 2M', 'dpmpp_2m_karras': 'DPM++ 2M Karras'}


def make_scheduler(name, base_config):
    from diffusers import (DDIMScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler,
                           PNDMScheduler)
    cls, kw = {
        'pndm': (PNDMScheduler, {}),
        'ddim': (DDIMScheduler, {}),
        'euler': (EulerDiscreteScheduler, {}),
        'dpmpp_2m': (DPMSolverMultistepScheduler, {}),
        'dpmpp_2m_karras': (DPMSolverMultistepScheduler, {'use_karras_sigmas': True}),
    }[name]
    return cls.from_config(base_config, **kw)


def configs():
    """Every (experiment, setting) to run. Settings shared between experiments are run once per experiment."""
    rows = [dict(experiment='guidance', **{**BASE, 'guidance': g}, replicates=2) for g in GUIDANCE]
    rows += [dict(experiment='sampler', **{**BASE, 'scheduler': s, 'steps': n}, replicates=1)
             for s in SCHEDULER_NAMES for n in STEPS]
    rows += [dict(experiment='conditioning', **{**BASE, 'alpha': a}, replicates=1) for a in ALPHAS]
    return rows


def tag(cfg):
    return f"{cfg['scheduler']}_n{cfg['steps']}_w{cfg['guidance']:g}_a{cfg['alpha']:g}"


class RunLog:
    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8')

    def __call__(self, msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


@torch.no_grad()
def run(args):
    import diffusers
    from clip_alignment import clip_score, encode_images, encode_texts, load_clip

    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    log = RunLog(OUT / 'run_log.txt')
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    picks = select_prompts(df, args.n)
    prompts = picks.caption.tolist()

    pipe = load_pipeline()
    pipe.vae.enable_slicing()
    base_config = dict(pipe.scheduler.config)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    log(f'python {platform.python_version()} | torch {torch.__version__} | diffusers {diffusers.__version__} '
        f'| device {pipe.device} ({gpu}) | dtype {pipe.dtype} | model {SD_MODEL_ID}')
    log(f'{len(prompts)} prompts from the test split; batch = all prompts of one setting')

    # text encoder -> conditioning, computed once
    cond, _ = encode_text(prompts, pipe.tokenizer, pipe.text_encoder, pipe.device)
    uncond, _ = encode_text([''], pipe.tokenizer, pipe.text_encoder, pipe.device)
    cond, uncond = cond.to(pipe.device, pipe.dtype), uncond.to(pipe.device, pipe.dtype)
    uncond = uncond.expand(len(prompts), -1, -1)
    log(f'conditioning: prompt_embeds {tuple(cond.shape)}, negative (empty prompt) {tuple(uncond.shape)}')

    pipe.scheduler = make_scheduler('pndm', base_config)
    pipe(prompt_embeds=cond, negative_prompt_embeds=uncond, num_inference_steps=2)   # warm-up, not logged

    rows, cfgs = [], configs()
    t_start = time.time()
    for i, cfg in enumerate(cfgs, 1):
        pipe.scheduler = make_scheduler(cfg['scheduler'], base_config)
        emb = uncond + cfg['alpha'] * (cond - uncond)
        for rep in range(cfg['replicates']):
            seeds = [args.seed + k + 100 * rep for k in range(len(prompts))]
            gens = [torch.Generator('cpu').manual_seed(s) for s in seeds]
            sync(pipe.device)
            t0 = time.time()
            out = pipe(prompt_embeds=emb, negative_prompt_embeds=uncond, num_inference_steps=cfg['steps'],
                       guidance_scale=cfg['guidance'], height=512, width=512, generator=gens)
            sync(pipe.device)
            dt = time.time() - t0
            flags = out.nsfw_content_detected or [False] * len(prompts)
            for k, img in enumerate(out.images):
                rel = f'outputs/milestone2/images/{cfg["experiment"]}_{tag(cfg)}_p{k + 1}_s{seeds[k]}.png'
                img.save(ROOT / rel)
                rows.append({'experiment': cfg['experiment'], 'scheduler': cfg['scheduler'],
                             'scheduler_class': type(pipe.scheduler).__name__, 'steps': cfg['steps'],
                             'guidance_scale': cfg['guidance'], 'cond_strength': cfg['alpha'],
                             'prompt_idx': k + 1, 'prompt': prompts[k],
                             'prompt_source_image_id': picks.image_id[k], 'replicate': rep, 'seed': seeds[k],
                             'seconds_per_image': round(dt / len(prompts), 3), 'safety_flagged': bool(flags[k]),
                             'black_image': bool(np.asarray(img).max() == 0), 'path': rel})
            log(f'[{i:2d}/{len(cfgs)}] {cfg["experiment"]:12s} {tag(cfg):32s} rep {rep}  '
                f'{dt:6.1f} s/batch  {dt / len(prompts):5.2f} s/img  flagged {sum(map(bool, flags))}')
    log(f'generation done: {len(rows)} images in {(time.time() - t_start) / 60:.1f} min')

    # alignment scoring with the independent CLIP ViT-B/32
    del pipe
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    res = pd.DataFrame(rows)
    clip, proc, dev = load_clip()
    txt = encode_texts(prompts, clip, proc, dev)
    img_emb = encode_images(res.path.tolist(), clip, proc, dev)
    res['clipscore'] = np.round(clip_score(img_emb, txt[res.prompt_idx - 1]), 2)
    real = clip_score(encode_images(picks.image_path.tolist(), clip, proc, dev), txt)
    res['clipscore_real_reference'] = np.round(real[res.prompt_idx - 1], 2)

    # diversity for the guidance sweep: cosine between the two seeds of the same prompt
    res['pair_cos'] = np.nan
    g = res[res.experiment == 'guidance']
    for _, grp in g.groupby(['guidance_scale', 'prompt_idx']):
        a, b = grp.index[grp.replicate == 0][0], grp.index[grp.replicate == 1][0]
        res.loc[[a, b], 'pair_cos'] = round(float(img_emb[a] @ img_emb[b]), 4)

    res.to_csv(OUT / 'generation_log.csv', index=False)
    keys = ['experiment', 'scheduler', 'steps', 'guidance_scale', 'cond_strength']
    for (exp, s, n, w, a), grp in res.groupby(keys, sort=False):
        cfg_tag = tag(dict(scheduler=s, steps=n, guidance=w, alpha=a))
        log(f'{exp:12s} {cfg_tag:32s} mean CLIPScore {grp.clipscore.mean():5.2f}  '
            f'{grp.seconds_per_image.mean():5.2f} s/img')
    log(f'real-photo reference mean CLIPScore {real.mean():.2f}')
    log(f'saved {(OUT / "generation_log.csv").relative_to(ROOT)}')


def _grid(paths, row_labels, col_labels, title, dst, cell=2.0):
    import matplotlib.pyplot as plt
    from PIL import Image
    nr, nc = len(row_labels), len(col_labels)
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc + 1.6, cell * nr + 0.6), squeeze=False)
    for r in range(nr):
        for c in range(nc):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if paths[r][c] is not None:
                ax.imshow(Image.open(ROOT / paths[r][c]).resize((256, 256)))
            if r == 0:
                ax.set_title(col_labels[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=8, rotation=0, ha='right', va='center')
    fig.suptitle(title, fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig(dst, dpi=90, pil_kwargs={'quality': 85})
    plt.close(fig)


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    res = pd.read_csv(OUT / 'generation_log.csv')
    short = {k: textwrap.shorten(p, 34, placeholder='…') for k, p in zip(res.prompt_idx, res.prompt)}
    real_ref = res.drop_duplicates('prompt_idx').clipscore_real_reference.mean()

    # --- guidance: alignment vs diversity
    g = res[res.experiment == 'guidance']
    sg = g.groupby('guidance_scale').agg(clipscore_mean=('clipscore', 'mean'), clipscore_std=('clipscore', 'std'),
                                         pair_cos=('pair_cos', 'mean'),
                                         sec_per_img=('seconds_per_image', 'mean')).reset_index()
    sg['diversity'] = 1 - sg.pair_cos
    sg.round(3).to_csv(OUT / 'summary_guidance.csv', index=False)

    # --- sampler x steps
    s = res[res.experiment == 'sampler']
    ss = s.groupby(['scheduler', 'steps']).agg(clipscore_mean=('clipscore', 'mean'),
                                                sec_per_img=('seconds_per_image', 'mean')).reset_index()
    ss.round(3).to_csv(OUT / 'summary_sampler.csv', index=False)

    # --- conditioning strength
    c = res[res.experiment == 'conditioning']
    sc = c.groupby('cond_strength').agg(clipscore_mean=('clipscore', 'mean'),
                                        clipscore_std=('clipscore', 'std')).reset_index()
    sc.round(3).to_csv(OUT / 'summary_conditioning.csv', index=False)

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    ax[0].errorbar(sg.guidance_scale, sg.clipscore_mean, yerr=sg.clipscore_std, marker='o', capsize=3,
                   label='generated')
    ax[0].axhline(real_ref, ls='--', c='gray', label='real photos')
    ax[0].set(xlabel='guidance scale w', ylabel='CLIPScore (ViT-B/32)', title='Alignment vs guidance')
    ax[0].legend()
    ax[1].plot(sg.guidance_scale, sg.diversity, marker='o', c='tab:orange')
    ax[1].set(xlabel='guidance scale w', ylabel='1 - cos(seed A, seed B)', title='Diversity vs guidance')
    for name in SCHEDULER_NAMES:
        d = ss[ss.scheduler == name]
        ax[2].plot(d.steps, d.clipscore_mean, marker='o', label=LABELS[name])
        ax[3].plot(d.steps, d.sec_per_img, marker='o', label=LABELS[name])
    ax[2].set(xlabel='sampling steps', ylabel='CLIPScore', title='Alignment vs sampler / steps (w = 7.5)')
    ax[3].set(xlabel='sampling steps', ylabel='seconds / image', title='Speed vs sampler / steps')
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'plots_guidance_sampler.png', dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.errorbar(sc.cond_strength, sc.clipscore_mean, yerr=sc.clipscore_std, marker='o', capsize=3)
    ax.axhline(real_ref, ls='--', c='gray', label='real photos')
    ax.set(xlabel="conditioning strength a  (c' = u + a(c - u))", ylabel='CLIPScore',
           title='Alignment vs conditioning strength (w = 7.5)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'plot_conditioning.png', dpi=100)
    plt.close(fig)

    # --- comparison grids
    prompts = sorted(res.prompt_idx.unique())
    rows = [f'P{k}: {short[k]}' for k in prompts]
    g0 = g[g.replicate == 0]
    _grid([[g0[(g0.prompt_idx == k) & (g0.guidance_scale == w)].path.iloc[0] for w in GUIDANCE] for k in prompts],
          rows, [f'w = {w:g}' for w in GUIDANCE], 'Classifier-free guidance scale (PNDM, 30 steps, seed = prompt)',
          OUT / 'grid_guidance.jpg')
    _grid([[c[(c.prompt_idx == k) & (c.cond_strength == a)].path.iloc[0] for a in ALPHAS] for k in prompts],
          rows, [f'a = {a:g}' for a in ALPHAS], "Conditioning strength c' = u + a(c - u)  (PNDM, 30 steps, w = 7.5)",
          OUT / 'grid_conditioning.jpg')
    for k in prompts:
        _grid([[s[(s.prompt_idx == k) & (s.scheduler == n) & (s.steps == st)].path.iloc[0] for st in STEPS]
               for n in SCHEDULER_NAMES], [LABELS[n] for n in SCHEDULER_NAMES], [f'{st} steps' for st in STEPS],
              f'Sampler x steps (w = 7.5) — P{k}: {short[k]}', OUT / f'grid_sampler_p{k}.jpg')

    # --- early samples: Milestone 1 baseline config vs tuned config, 5 prompts -> 10 images
    sched, steps, w = args.early.split(',')
    steps, w = int(steps), float(w)
    pool = res[(res.replicate == 0) & (res.cond_strength == 1.0)]
    base = pool[(pool.scheduler == 'pndm') & (pool.steps == 30) & (pool.guidance_scale == 7.5)]
    tuned = pool[(pool.scheduler == sched) & (pool.steps == steps) & (pool.guidance_scale == w)]
    base, tuned = base.drop_duplicates('prompt_idx'), tuned.drop_duplicates('prompt_idx')
    early = OUT / 'early_samples'
    early.mkdir(exist_ok=True)
    for f in early.glob('*.png'):
        f.unlink()
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv').drop_duplicates('image_id').set_index('image_id')
    fig, axes = plt.subplots(len(prompts), 4, figsize=(15, 3.6 * len(prompts)),
                             gridspec_kw={'width_ratios': [1.1, 1, 1, 1]})
    fig.suptitle(f'Early samples — baseline (PNDM, 30 steps, w 7.5) vs tuned ({LABELS[sched]}, {steps} steps, '
                 f'w {w:g})\nPretrained Stable Diffusion v1.5 conditioned on CLIP ViT-L/14 prompt embeddings',
                 fontsize=12, fontweight='bold')
    for r, k in enumerate(prompts):
        b, t = base[base.prompt_idx == k].iloc[0], tuned[tuned.prompt_idx == k].iloc[0]
        shutil.copy(ROOT / b.path, early / f'p{k}_baseline_pndm30_w7.5.png')
        shutil.copy(ROOT / t.path, early / f'p{k}_tuned_{sched}{steps}_w{w:g}.png')
        a_txt, a_real, a_b, a_t = axes[r]
        a_txt.axis('off')
        a_txt.text(0, .95, f'Prompt {k} (seed {b.seed})', fontweight='bold', va='top')
        a_txt.text(0, .8, textwrap.fill(f'"{b.prompt}"', 32), va='top')
        a_txt.text(0, .15, f'CLIPScore baseline: {b.clipscore:.1f}\nCLIPScore tuned: {t.clipscore:.1f}\n'
                           f'CLIPScore real photo: {b.clipscore_real_reference:.1f}', fontsize=9, color='#57606a',
                   va='top')
        a_real.imshow(Image.open(ROOT / df.loc[b.prompt_source_image_id, 'image_path']).convert('RGB'))
        a_real.set_title('real photo (reference only)', fontsize=9)
        a_b.imshow(Image.open(ROOT / b.path)); a_b.set_title(f'baseline · {b.seconds_per_image:.1f} s', fontsize=9)
        a_t.imshow(Image.open(ROOT / t.path)); a_t.set_title(f'tuned · {t.seconds_per_image:.1f} s', fontsize=9)
        for a in (a_real, a_b, a_t):
            a.axis('off')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(early / 'early_samples.png', dpi=90)
    plt.close(fig)

    pd.set_option('display.width', 160)
    print('Guidance sweep\n', sg.round(3).to_string(index=False))
    print('\nSampler x steps (CLIPScore)\n', ss.pivot(index='scheduler', columns='steps', values='clipscore_mean')
          .round(2).to_string())
    print('\nSampler x steps (s/img)\n', ss.pivot(index='scheduler', columns='steps', values='sec_per_img')
          .round(2).to_string())
    print('\nConditioning strength\n', sc.round(3).to_string(index=False))
    print(f'\nReal-photo reference CLIPScore: {real_ref:.2f}')
    print(f'Flagged by safety checker: {int(res.safety_flagged.sum())} | all-black: {int(res.black_image.sum())}')
    print(f'Early samples: baseline mean {base.clipscore.mean():.2f} vs tuned mean {tuned.clipscore.mean():.2f}')
    print('Saved to', OUT.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['run', 'report'])
    ap.add_argument('--n', type=int, default=5, help='number of test-split prompts')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--early', default='dpmpp_2m,20,7.5',
                    help='tuned config for the early samples: scheduler,steps,guidance')
    args = ap.parse_args()
    run(args) if args.command == 'run' else report(args)


if __name__ == '__main__':
    main()
