"""Milestone 3: evaluation & analysis of the CLIP-conditioned Stable Diffusion pipeline.

What is measured
  Image quality / distribution match (Inception-v3, the standard FID network, via torch-fidelity)
    FID        Frechet Inception Distance to the real Flickr30k photos (lower = closer)
    KID        Kernel Inception Distance (unbiased for small sample sizes; reported x 1000)
    IS         Inception Score (10 splits; higher = more confident and more varied ImageNet classes)
    Precision / Recall (Kynkaanniemi et al. 2019, k = 3): fidelity (generated samples that fall on
               the real manifold) vs diversity (real samples covered by the generated manifold)
  Text-image alignment (independent CLIP ViT-B/32, not the generator's ViT-L/14)
    CLIPScore  100 * max(cos(image, prompt), 0)
    CLIP R@1 / R@5  the generated image retrieves its own caption among all evaluation captions;
               a hit counts if the retrieved caption describes the same source photo (image-level)

Experiments (DPM++ 2M, 20 steps: the configuration chosen in Milestone 2; seed = caption index)
  guidance    classifier-free guidance scale w in {1, 3, 5, 7.5, 10, 15}
  embedding   which text representation conditions the UNet (w = 7.5):
                last         CLIP ViT-L/14 last hidden state [77, 768] (SD default, = the w = 7.5 run)
                penultimate  penultimate hidden state + final layer norm ("CLIP skip 1")
                pooled       pooled EOS embedding [768] broadcast to all 77 positions (no per-token info)
                shuffled     last hidden state of the caption with its words shuffled (no word order)
  model       pretrained SD v1.5 vs our Milestone 2 LoRA fine-tuned UNet (w = 7.5), same seeds.
              Needs outputs/milestone2/finetune/lora/unet_lora.safetensors (python src/milestone2_finetune.py);
              skipped with a warning if absent.

Revision experiments (separate commands, each writes to its own sub-folder of --out)
  schedule    noise schedule x sampling steps (DPM++ 2M, w = 7.5, pretrained, all 400 captions):
                linspace   uniform timesteps 999 -> 0 (the diffusers default = the main runs)
                leading    original SD / LDM spacing (k * T/N + 1; starts at t = 901 for 10 steps)
                karras     Karras et al. (2022) sigmas, rho = 7 (denser near t = 0)
              x {10, 20, 30} steps. linspace / 20 steps reproduces the main w = 7.5 run (sanity check).
  diversity   seed diversity: first caption of 40 held-out images x 4 seeds (seed = idx + 1000 k) for
              every guidance scale + the LoRA model; per caption, mean pairwise LPIPS (AlexNet) and
              CLIP distance (1 - cos, ViT-B/32) over the 6 seed pairs. Seed k = 0 is the main-run image.
  bias        ethics material, no generation: perceived-gender / age skew of people in generated images
              vs the real photos for the same captions (CLIP zero-shot proxy, an imperfect and itself
              biased instrument: it flags skew for the manual audit, it does not establish it), a manual
              annotation sheet for gender-neutral captions, and the list of safety-checker flags.

Prompts: every caption of the held-out test + val images (400 captions / 80 photos, never trained on).
Reference set for FID / KID / P&R: all 400 Flickr30k photos of our subset, 512x512 center crops.

Extra dependencies (on top of requirements.txt):  pip install scipy torch-fidelity

Usage
  python src/milestone3_evaluation.py generate    # images (resumable). RTX 4060 laptop: ~3 h for 4,000 images
  python src/milestone3_evaluation.py features    # Inception + CLIP features (cached)
  python src/milestone3_evaluation.py report      # metrics tables, plots, grids, annotation sheet
  python src/milestone3_evaluation.py all
  python src/milestone3_evaluation.py schedule    # generate + features + metrics (V100: ~1 h)
  python src/milestone3_evaluation.py diversity   # generate + LPIPS / CLIP diversity (V100: ~20 min)
  python src/milestone3_evaluation.py bias        # needs the main run's images
  # quick end-to-end smoke test (tiny images, separate output folder):
  python src/milestone3_evaluation.py all --n 12 --steps 4 --size 256 --out outputs/milestone3_smoke

Outputs (outputs/milestone3/)
  generation_log.csv            one row per image (config, prompt, seed, seconds, safety flag)
  run_log.txt                   timestamped log
  metrics_summary.csv           one row per configuration: FID, KID, IS, P, R, CLIPScore, R@k, s/img
  per_image_scores.csv          per-image CLIPScore and retrieval rank
  results_tables.md             the same tables formatted for the report
  stats_tests.csv               paired tests (fine-tuned vs pretrained, embedding variants vs default)
  plot_*.png, grid_*.jpg        figures
  alignment_annotation.csv      qualitative prompt-vs-image rubric (filled in by hand)
  images/, features/            generated images and cached features (git-ignored, regenerable)
"""
import argparse
import platform
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from generate_samples import load_pipeline  # noqa: E402
from milestone2_experiments import make_scheduler, sync  # noqa: E402
from text_encoder import SD_MODEL_ID, tokenize  # noqa: E402

LORA_PATH = ROOT / 'outputs/milestone2/finetune/lora/unet_lora.safetensors'
GUIDANCE = [1.0, 3.0, 5.0, 7.5, 10.0, 15.0]
EMBEDDINGS = ['last', 'penultimate', 'pooled', 'shuffled']
EMB_LABELS = {'last': 'last layer (default)', 'penultimate': 'penultimate layer', 'pooled': 'pooled EOS only',
              'shuffled': 'shuffled word order'}
BASE_W = 7.5
SCHEDULES = ['linspace', 'leading', 'karras']
SCHEDULE_LABELS = {'linspace': 'uniform (linspace)', 'leading': 'leading (original SD)', 'karras': 'Karras sigmas'}
SCHEDULE_STEPS = [10, 20, 30]
DIV_CAPTIONS, DIV_SEEDS, DIV_SEED_STRIDE = 40, 4, 1000


class RunLog:
    """Timestamped log that appends to run_log.txt (so generate / features / report share one file)."""
    def __init__(self, path, mode='a'):
        self.f = open(path, mode, encoding='utf-8')

    def __call__(self, msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()


# ----------------------------------------------------------------------------- configuration
def configs(with_lora=True):
    """Every configuration to generate. The default (last layer, w = 7.5, pretrained) is generated once
    and shared by all three experiments."""
    cfgs = [dict(name=f'w{w:g}', guidance=w, embedding='last', model='pretrained') for w in GUIDANCE]
    cfgs += [dict(name=f'emb_{e}', guidance=BASE_W, embedding=e, model='pretrained') for e in EMBEDDINGS[1:]]
    if with_lora:
        cfgs.append(dict(name='finetuned', guidance=BASE_W, embedding='last', model='finetuned'))
    return cfgs


def experiment_rows(name):
    """Which experiments a configuration belongs to (the default belongs to all three)."""
    out = []
    if name.startswith('w'):
        out.append('guidance')
    if name.startswith('emb_') or name == f'w{BASE_W:g}':
        out.append('embedding')
    if name in ('finetuned', f'w{BASE_W:g}'):
        out.append('model')
    if name.startswith('sch_'):
        out.append('schedule')
    return out


def eval_prompts(n=None):
    """All captions of the held-out test + val images, in a fixed order (test first)."""
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    d = pd.concat([df[df.split == 'test'], df[df.split == 'val']]).reset_index(drop=True)
    if n:   # keep whole images together where possible: take captions round-robin over images
        d['_k'] = d.groupby('image_id').cumcount()
        d = d.sort_values(['_k'], kind='stable').head(n).drop(columns='_k').reset_index(drop=True)
    return d


def shuffle_words(caption, seed):
    words = caption.split()
    if len(words) < 2:
        return caption
    rng = np.random.default_rng(seed)
    for _ in range(10):
        perm = rng.permutation(len(words))
        if (perm != np.arange(len(words))).any():
            break
    return ' '.join(words[i] for i in perm)


@torch.no_grad()
def embed(texts, variant, tokenizer, encoder, device, batch_size=64):
    """Text conditioning for one embedding variant -> [n, 77, 768] float32 on CPU."""
    out = []
    for i in range(0, len(texts), batch_size):
        ids = tokenize(texts[i:i + batch_size], tokenizer).input_ids.to(device)
        o = encoder(input_ids=ids, output_hidden_states=True)
        if variant in ('last', 'shuffled'):
            h = o.last_hidden_state
        elif variant == 'penultimate':   # same as diffusers' clip_skip=1
            h = encoder.text_model.final_layer_norm(o.hidden_states[-2])
        elif variant == 'pooled':
            h = o.pooler_output[:, None, :].expand(-1, ids.shape[1], -1)
        else:
            raise ValueError(variant)
        out.append(h.float().cpu())
    return torch.cat(out)


def load_lora(pipe, path=LORA_PATH):
    """Attach the Milestone 2 LoRA adapter (rank read from the weights) to the pipeline's UNet."""
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(path))
    rank = next(v.shape[0] for k, v in sd.items() if 'lora_A' in k)
    pipe.unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights='gaussian',
                                     target_modules=['to_q', 'to_k', 'to_v', 'to_out.0']))
    res = set_peft_model_state_dict(pipe.unet, sd)
    missing = [k for k in getattr(res, 'missing_keys', []) if 'lora' in k]
    assert not missing, f'LoRA weights did not load: {missing[:3]}'
    pipe.unet.to(pipe.device, pipe.dtype)
    return rank


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(args, out):
    out.mkdir(parents=True, exist_ok=True)
    log = RunLog(out / 'run_log.txt', mode='a')
    prompts = eval_prompts(args.n)
    with_lora = LORA_PATH.exists()
    if not with_lora:
        log(f'WARNING: {LORA_PATH.relative_to(ROOT)} not found, skipping the fine-tuned model '
            f'(run python src/milestone2_finetune.py on a CUDA machine first)')
    cfgs = configs(with_lora)

    pipe = setup_pipeline(args, log)
    log(f'{len(prompts)} captions of {prompts.image_id.nunique()} held-out images | {args.sampler}, '
        f'{args.steps} steps, {args.size}px | {len(cfgs)} configurations: {", ".join(c["name"] for c in cfgs)}')
    run_generation(pipe, cfgs, prompts, range(len(prompts)), out, log, args)


def setup_pipeline(args, log):
    import diffusers
    pipe = load_pipeline()
    pipe.vae.enable_slicing()
    pipe.base_scheduler_config = dict(pipe.scheduler.config)
    pipe.scheduler = make_scheduler(args.sampler, pipe.base_scheduler_config)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    log(f'python {platform.python_version()} | torch {torch.__version__} | diffusers {diffusers.__version__} | '
        f'device {pipe.device} ({gpu}) | dtype {pipe.dtype} | model {SD_MODEL_ID}')
    return pipe


def make_schedule(schedule, base_config):
    """DPM++ 2M over SD's scaled-linear beta schedule with a given timestep / sigma spacing."""
    from diffusers import DPMSolverMultistepScheduler
    kw = {'linspace': dict(timestep_spacing='linspace'), 'leading': dict(timestep_spacing='leading'),
          'karras': dict(use_karras_sigmas=True)}[schedule]
    return DPMSolverMultistepScheduler.from_config(base_config, **kw)


@torch.no_grad()
def run_generation(pipe, cfgs, prompts, idxs, out, log, args):
    """Generate every (config, caption index) pair in idxs that is not yet in out/generation_log.csv.
    Optional per-config keys: schedule (see make_schedule; default: the main-run --sampler), steps
    (default --steps) and seed_offset (seed = --seed + seed_offset + idx; default 0)."""
    out.mkdir(parents=True, exist_ok=True)
    cfgs = sorted(cfgs, key=lambda c: c['model'] == 'finetuned')   # LoRA is attached in place: run it last
    default_scheduler = pipe.scheduler
    log_path = out / 'generation_log.csv'
    done = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=['config', 'idx'])
    done_keys = set(zip(done.config, done.idx))
    rows = done.to_dict('records')
    captions = prompts.caption.tolist()
    lora_loaded = False

    for ci, cfg in enumerate(cfgs, 1):
        todo = [i for i in idxs if (cfg['name'], i) not in done_keys]
        if not todo:
            log(f'[{ci}/{len(cfgs)}] {cfg["name"]:16s} already complete')
            continue
        if cfg['model'] == 'finetuned' and not lora_loaded:
            rank = load_lora(pipe)
            lora_loaded = True
            log(f'loaded LoRA adapter (rank {rank}) from {LORA_PATH.relative_to(ROOT)}')
        steps = cfg.get('steps', args.steps)
        offset = cfg.get('seed_offset', 0)
        sampler = args.sampler
        pipe.scheduler = default_scheduler
        if cfg.get('schedule'):
            pipe.scheduler = make_schedule(cfg['schedule'], pipe.base_scheduler_config)
            sampler = f'dpmpp_2m_{cfg["schedule"]}'
            pipe.scheduler.set_timesteps(steps)
            log(f'{cfg["name"]}: timesteps {pipe.scheduler.timesteps.tolist()}')
        texts = ([shuffle_words(c, args.seed + i) for i, c in enumerate(captions)]
                 if cfg['embedding'] == 'shuffled' else captions)
        cond = embed(texts, cfg['embedding'], pipe.tokenizer, pipe.text_encoder, pipe.device)
        uncond = embed([''], cfg['embedding'], pipe.tokenizer, pipe.text_encoder, pipe.device)
        cond, uncond = cond.to(pipe.device, pipe.dtype), uncond.to(pipe.device, pipe.dtype)
        img_dir = out / 'images' / cfg['name']
        img_dir.mkdir(parents=True, exist_ok=True)
        t_cfg = time.time()
        for b in range(0, len(todo), args.batch):
            idx = todo[b:b + args.batch]
            gens = [torch.Generator('cpu').manual_seed(args.seed + offset + i) for i in idx]
            sync(pipe.device)
            t0 = time.time()
            res = pipe(prompt_embeds=cond[idx], negative_prompt_embeds=uncond.expand(len(idx), -1, -1),
                       num_inference_steps=steps, guidance_scale=cfg['guidance'],
                       height=args.size, width=args.size, generator=gens)
            sync(pipe.device)
            dt = (time.time() - t0) / len(idx)
            flags = res.nsfw_content_detected or [False] * len(idx)
            for j, (i, img) in enumerate(zip(idx, res.images)):
                path = img_dir / f'{i:04d}.png'
                img.save(path)
                rows.append({'config': cfg['name'], 'idx': i, 'guidance_scale': cfg['guidance'],
                             'embedding': cfg['embedding'], 'model': cfg['model'], 'sampler': sampler,
                             'schedule': cfg.get('schedule', ''), 'steps': steps, 'size': args.size,
                             'seed': args.seed + offset + i, 'image_id': prompts.image_id[i],
                             'split': prompts.split[i], 'prompt': captions[i], 'conditioning_text': texts[i],
                             'seconds_per_image': round(dt, 3), 'safety_flagged': bool(flags[j]),
                             'path': str(path.relative_to(ROOT))})
            pd.DataFrame(rows).to_csv(log_path, index=False)   # checkpoint after every batch
        log(f'[{ci}/{len(cfgs)}] {cfg["name"]:16s} {len(todo)} images in {(time.time() - t_cfg) / 60:5.1f} min '
            f'({(time.time() - t_cfg) / len(todo):.2f} s/img) | flagged '
            f'{sum(r["safety_flagged"] for r in rows if r["config"] == cfg["name"])}')
    pipe.scheduler = default_scheduler
    log(f'generation complete: {len(rows)} images in {log_path.relative_to(ROOT)}')


# ----------------------------------------------------------------------------- features
def feature_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_inception(device):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    return FeatureExtractorInceptionV3('inception-v3-compat', ['2048', 'logits_unbiased']).to(device).eval()


@torch.no_grad()
def inception_features(paths, model, device, batch_size=50):
    """uint8 RGB images (any size; resized to 299 inside the network) -> pool3 [n, 2048], logits [n, 1008]."""
    from PIL import Image
    pool, logits = [], []
    for i in range(0, len(paths), batch_size):
        x = np.stack([np.asarray(Image.open(ROOT / p).convert('RGB').resize((512, 512), Image.BICUBIC))
                      for p in paths[i:i + batch_size]])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
        f, l = model(x)
        pool.append(f.double().cpu().numpy())
        logits.append(l.double().cpu().numpy())
    return np.concatenate(pool), np.concatenate(logits)


def features(args, out, inception=True):
    from clip_alignment import encode_images, encode_texts, load_clip
    log = RunLog(out / 'run_log.txt', mode='a')
    gen = pd.read_csv(out / 'generation_log.csv')
    prompts = eval_prompts(args.n)
    fdir = out / 'features'
    fdir.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    real = df.drop_duplicates('image_id').reset_index(drop=True)

    dev = feature_device()
    sets = {'real': real.image_512_path.tolist()}
    sets.update({c: g.sort_values('idx').path.tolist() for c, g in gen.groupby('config')})
    inc = load_inception(dev) if inception else None
    for name, paths in (sets.items() if inception else []):
        f = fdir / f'inception_{name}.npz'
        if f.exists() and len(np.load(f)['pool']) == len(paths):
            continue
        t0 = time.time()
        pool, logits = inception_features(paths, inc, dev)
        np.savez(f, pool=pool, logits=logits)
        log(f'inception features {name:16s} {pool.shape} in {time.time() - t0:.0f} s')
    del inc

    clip, proc, cdev = load_clip()
    np.save(fdir / 'clip_text.npy', encode_texts(prompts.caption.tolist(), clip, proc, cdev))
    heldout = real[real.image_id.isin(prompts.image_id)]
    np.savez(fdir / 'clip_real_heldout.npz', emb=encode_images(heldout.image_path.tolist(), clip, proc, cdev),
             image_id=heldout.image_id.values)
    for name, paths in sets.items():
        if name == 'real':
            continue
        f = fdir / f'clip_{name}.npy'
        if f.exists() and len(np.load(f)) == len(paths):
            continue
        np.save(f, encode_images(paths, clip, proc, cdev))
    log(f'CLIP ViT-B/32 features saved for {len(sets) - 1} configurations + {len(heldout)} real held-out photos')


# ----------------------------------------------------------------------------- metrics
def fid_from_feats(a, b):
    """FID. tr(sqrtm(S1 S2)) is computed as tr(sqrtm(S1^1/2 S2 S1^1/2)) with symmetric eigendecompositions:
    mathematically identical to scipy.linalg.sqrtm(S1 @ S2), but ~50x faster and stable for the
    rank-deficient covariances of a few hundred samples."""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w1, v1 = np.linalg.eigh(s1)
    sqrt_s1 = (v1 * np.sqrt(np.clip(w1, 0, None))) @ v1.T
    tr_covmean = np.sqrt(np.clip(np.linalg.eigvalsh(sqrt_s1 @ s2 @ sqrt_s1), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def kid_from_feats(a, b, subsets=100, subset_size=100, seed=0):
    """Unbiased MMD^2 with the cubic polynomial kernel (Binkowski et al. 2018), mean and std over subsets."""
    rng = np.random.default_rng(seed)
    m = min(subset_size, len(a), len(b))
    d = a.shape[1]
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = [(u @ v.T / d + 1) ** 3 for u, v in ((x, x), (y, y), (x, y))]
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def inception_score(logits, splits=10):
    logits = logits[:, :1000] if logits.shape[1] > 1000 else logits   # 1008-way compat head -> 1000 classes
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    splits = max(1, min(splits, len(p) // 2))
    scores = []
    for chunk in np.array_split(p, splits):
        py = chunk.mean(0, keepdims=True)
        kl = (chunk * (np.log(chunk + 1e-12) - np.log(py + 1e-12))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


def precision_recall(real, fake, k=3):
    """Improved precision / recall (Kynkaanniemi et al. 2019) on Inception pool3 features."""
    def pdist(x, y):
        return np.sqrt(np.maximum((x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None] - 2 * x @ y.T, 0))
    k = min(k, len(real) - 1, len(fake) - 1)
    r_rad = np.sort(pdist(real, real), axis=1)[:, k]
    f_rad = np.sort(pdist(fake, fake), axis=1)[:, k]
    d = pdist(fake, real)                                # [n_fake, n_real]
    precision = float((d <= r_rad[None]).any(1).mean())
    recall = float((d.T <= f_rad[None]).any(1).mean())
    return precision, recall


def retrieval_ranks(img_emb, txt_emb, img_ids_of_query, img_ids_of_caption):
    """Image-level rank: best rank of any caption describing the query's source photo (0 = top-1)."""
    sim = img_emb @ txt_emb.T
    # np.asarray: with pandas 3, Series.values of a string column is an Arrow array without [:, None]
    q, c = np.asarray(img_ids_of_query, dtype=object), np.asarray(img_ids_of_caption, dtype=object)
    same = q[:, None] == c[None]
    best_correct = np.where(same, sim, -np.inf).max(1)
    return (np.where(~same, sim, -np.inf) > best_correct[:, None]).sum(1)


def compute_metrics(out, n=None, names=None, base_name=f'w{BASE_W:g}'):
    """names: configurations to score, in order (default: the main experiments); base_name: the
    configuration the paired tests compare against."""
    # NumPy 2.x + Apple Accelerate emits spurious matmul RuntimeWarnings (see clip_alignment.cosine_sim)
    with np.errstate(all='ignore'):
        return _compute_metrics(out, n, names or [c['name'] for c in configs(True)], base_name)


def _compute_metrics(out, n, names, base_name):
    from clip_alignment import clip_score
    gen = pd.read_csv(out / 'generation_log.csv')
    prompts = eval_prompts(n)
    fdir = out / 'features'
    real = np.load(fdir / 'inception_real.npz')['pool']
    txt = np.load(fdir / 'clip_text.npy')
    cap_img = prompts.image_id.values

    rng = np.random.default_rng(0)
    half = rng.permutation(len(real))
    ra, rb = real[half[:len(real) // 2]], real[half[len(real) // 2:]]
    # FID is biased upward at small n, so the real-vs-real floor (200 vs 200) is only comparable with a
    # generated FID at the same sample size: FID_200 = 200 random generated images vs the same real half
    summary = [{'config': 'real photos (reference)', 'n_images': len(real), 'FID': np.nan,
                'FID_200': round(fid_from_feats(ra, rb), 2),
                'note': 'FID_200/KID: real half A vs real half B (noise floor)'}]
    kid_rr = kid_from_feats(ra, rb)
    summary[0].update(KIDx1000=round(1000 * kid_rr[0], 2), KIDx1000_std=round(1000 * kid_rr[1], 2))
    real_logits = np.load(fdir / 'inception_real.npz')['logits']
    summary[0].update(zip(['IS', 'IS_std'], np.round(inception_score(real_logits), 2)))
    held = np.load(fdir / 'clip_real_heldout.npz', allow_pickle=True)
    held_idx = {iid: i for i, iid in enumerate(held['image_id'])}
    real_emb = held['emb'][[held_idx[i] for i in cap_img]]
    real_cs = clip_score(real_emb, txt)
    real_rank = retrieval_ranks(held['emb'], txt, held['image_id'], cap_img)
    summary[0].update(CLIPScore=round(real_cs.mean(), 2), CLIPScore_std=round(real_cs.std(), 2),
                      R1=round(float((real_rank < 1).mean()), 3), R5=round(float((real_rank < 5).mean()), 3))

    per_image = []
    for name in names:
        g = gen[gen.config == name].sort_values('idx')
        if g.empty:
            continue
        meta = g.iloc[0]
        if not (fdir / f'clip_{name}.npy').exists():
            raise SystemExit(f'features for {name} missing: run the "features" command first')
        inc = np.load(fdir / f'inception_{name}.npz')
        emb = np.load(fdir / f'clip_{name}.npy')
        t = txt[g.idx.values]
        cs = clip_score(emb, t)
        ranks = retrieval_ranks(emb, txt, g.image_id.values, cap_img)
        kid = kid_from_feats(inc['pool'], real)
        is_m, is_s = inception_score(inc['logits'])
        p, r = precision_recall(real, inc['pool'])
        summary.append({'config': name, 'experiment': '+'.join(experiment_rows(name)),
                        'guidance_scale': meta.guidance_scale, 'embedding': meta.embedding, 'model': meta.model,
                        'sampler': meta.sampler, 'steps': int(meta.steps), 'n_images': len(g), 'FID': round(fid_from_feats(inc['pool'], real), 2),
                        'FID_200': round(fid_from_feats(inc['pool'][rng.choice(len(g), min(200, len(g)),
                                                                               replace=False)], rb), 2),
                        'KIDx1000': round(1000 * kid[0], 2), 'KIDx1000_std': round(1000 * kid[1], 2),
                        'IS': round(is_m, 2), 'IS_std': round(is_s, 2), 'precision': round(p, 3),
                        'recall': round(r, 3), 'CLIPScore': round(cs.mean(), 2), 'CLIPScore_std': round(cs.std(), 2),
                        'R1': round(float((ranks < 1).mean()), 3), 'R5': round(float((ranks < 5).mean()), 3),
                        'sec_per_image': round(g.seconds_per_image.mean(), 2),
                        'safety_flagged': int(g.safety_flagged.sum())})
        per_image.append(pd.DataFrame({'config': name, 'idx': g.idx.values, 'image_id': g.image_id.values,
                                       'prompt': g.prompt.values, 'clipscore': np.round(cs, 2),
                                       'retrieval_rank': ranks, 'path': g.path.values}))
    summary = pd.DataFrame(summary)
    per_image = pd.concat(per_image, ignore_index=True)
    summary.to_csv(out / 'metrics_summary.csv', index=False)
    per_image.to_csv(out / 'per_image_scores.csv', index=False)
    stats_tests(per_image, out, base_name)
    return summary, per_image


def stats_tests(per_image, out, base_name=f'w{BASE_W:g}'):
    """Paired comparisons against the default configuration on the same captions and seeds."""
    from scipy import stats
    piv = per_image.pivot(index='idx', columns='config', values='clipscore')
    rows = []
    for name in [c for c in piv.columns if c != base_name]:
        d = (piv[name] - piv[base_name]).dropna()
        if len(d) < 3:
            continue
        t = stats.ttest_rel(piv.loc[d.index, name], piv.loc[d.index, base_name])
        w = stats.wilcoxon(d) if (d != 0).any() else None
        boot = np.random.default_rng(0).choice(d.values, (2000, len(d))).mean(1)
        rows.append({'comparison': f'{name} - {base_name}', 'n': len(d), 'mean_diff': round(d.mean(), 3),
                     'ci95_low': round(np.percentile(boot, 2.5), 3), 'ci95_high': round(np.percentile(boot, 97.5), 3),
                     'win_rate': round(float((d > 0).mean()), 3), 't': round(float(t.statistic), 2),
                     'p_ttest': float(f'{t.pvalue:.2g}'), 'p_wilcoxon': float(f'{w.pvalue:.2g}') if w else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(out / 'stats_tests.csv', index=False)
    return res


# ----------------------------------------------------------------------------- figures
def _grid(paths, row_labels, col_labels, title, dst, cell=2.0, wrap=30):
    import matplotlib.pyplot as plt
    from PIL import Image
    nr, nc = len(row_labels), len(col_labels)
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc + 2.4, cell * nr + 0.8), squeeze=False)
    for r in range(nr):
        for c in range(nc):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if paths[r][c] is not None:
                ax.imshow(Image.open(ROOT / paths[r][c]).convert('RGB').resize((256, 256)))
            if r == 0:
                ax.set_title(col_labels[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(textwrap.fill(row_labels[r], wrap), fontsize=7.5, rotation=0, ha='right', va='center')
    fig.suptitle(title, fontsize=11, fontweight='bold')
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=2.3 / w, right=0.99, bottom=0.2 / h, top=1 - 0.75 / h, wspace=0.05, hspace=0.08)
    fig.savefig(dst, dpi=90, pil_kwargs={'quality': 85})
    plt.close(fig)


def figures(summary, per_image, out, n_grid=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ref = summary.iloc[0]
    g = summary[summary.config.str.match(r'^w[\d.]+$')].sort_values('guidance_scale')

    # 1. guidance sensitivity: quality, diversity, alignment
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    ax[0].plot(g.guidance_scale, g.FID, 'o-', label='FID')
    ax[0].set(xlabel='guidance scale w', ylabel='FID (lower = better)', title='Image quality: FID vs w')
    a2 = ax[0].twinx()
    a2.errorbar(g.guidance_scale, g.KIDx1000, yerr=g.KIDx1000_std, fmt='s--', c='tab:purple', capsize=3, alpha=.7)
    a2.set_ylabel('KID x 1000', color='tab:purple')
    ax[1].errorbar(g.guidance_scale, g.IS, yerr=g.IS_std, fmt='o-', c='tab:green', capsize=3)
    ax[1].axhline(ref.IS, ls='--', c='gray', label='real photos')
    ax[1].set(xlabel='guidance scale w', ylabel='Inception Score', title='Inception Score vs w')
    ax[1].legend()
    ax[2].plot(g.guidance_scale, g.precision, 'o-', label='precision (fidelity)')
    ax[2].plot(g.guidance_scale, g.recall, 's-', label='recall (diversity)')
    ax[2].set(xlabel='guidance scale w', ylabel='fraction', title='Fidelity vs diversity (k = 3)', ylim=(0, 1))
    ax[2].legend()
    ax[3].errorbar(g.guidance_scale, g.CLIPScore, yerr=g.CLIPScore_std, fmt='o-', c='tab:red', capsize=3,
                   label='CLIPScore')
    ax[3].axhline(ref.CLIPScore, ls='--', c='gray', label='real photos')
    ax[3].set(xlabel='guidance scale w', ylabel='CLIPScore (ViT-B/32)', title='Text alignment vs w')
    a3 = ax[3].twinx()
    a3.plot(g.guidance_scale, g.R1, 'd:', c='tab:brown', label='R@1')
    a3.set_ylabel('CLIP R@1 (image-level)', color='tab:brown')
    ax[3].legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'plot_guidance_sensitivity.png', dpi=100)
    plt.close(fig)

    # 2. trade-off curve: alignment vs FID, labelled by w
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.plot(g.CLIPScore, g.FID, 'o-', c='tab:blue')
    for _, r in g.iterrows():
        ax.annotate(f'w={r.guidance_scale:g}', (r.CLIPScore, r.FID), textcoords='offset points', xytext=(5, 5),
                    fontsize=9)
    ax.set(xlabel='CLIPScore (alignment, higher = better)', ylabel='FID (lower = better)',
           title='Alignment vs image-quality trade-off over guidance')
    fig.tight_layout()
    fig.savefig(out / 'plot_tradeoff_fid_clip.png', dpi=110)
    plt.close(fig)

    # 3. embedding choice + model comparison bars
    sel = summary[summary.config.isin([f'w{BASE_W:g}', 'emb_penultimate', 'emb_pooled', 'emb_shuffled',
                                       'finetuned'])].copy()
    label = {f'w{BASE_W:g}': 'last layer\n(default)', 'emb_penultimate': 'penultimate', 'emb_pooled': 'pooled EOS',
             'emb_shuffled': 'shuffled\nwords', 'finetuned': 'LoRA\nfine-tuned'}
    sel['label'] = sel.config.map(label)
    colors = ['#1f6feb' if c == f'w{BASE_W:g}' else '#d1242f' if c == 'finetuned' else '#8c959f'
              for c in sel.config]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a, col, err, title in [(ax[0], 'FID', None, 'FID (lower = better)'),
                               (ax[1], 'IS', 'IS_std', 'Inception Score'),
                               (ax[2], 'CLIPScore', None, 'CLIPScore'),
                               (ax[3], 'R1', None, 'CLIP R@1 (image-level)')]:
        a.bar(sel.label, sel[col], color=colors, yerr=sel[err] if err else None, capsize=3)
        if col in ('IS', 'CLIPScore', 'R1'):
            a.axhline(ref[col], ls='--', c='gray', lw=1, label='real photos')
        a.set_title(title)
        a.tick_params(axis='x', labelsize=8)
        if col in ('CLIPScore', 'R1'):
            lo = min(sel[col].min(), ref[col])
            a.set_ylim(lo * 0.9, max(sel[col].max(), ref[col]) * 1.03)
    ax[2].legend(fontsize=8)
    fig.suptitle(f'Embedding choice and fine-tuning (DPM++ 2M, 20 steps, w = {BASE_W:g})', fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / 'plot_embedding_model.png', dpi=100)
    plt.close(fig)

    piv = per_image.pivot(index='idx', columns='config', values='clipscore')
    if 'finetuned' in piv:
        fig, ax = plt.subplots(figsize=(5, 5))
        x, y = piv[f'w{BASE_W:g}'], piv['finetuned']
        ax.scatter(x, y, s=10, alpha=.6)
        lim = [min(x.min(), y.min()) - 1, max(x.max(), y.max()) + 1]
        ax.plot(lim, lim, 'k--', lw=1)
        ax.set(xlim=lim, ylim=lim, xlabel='pretrained CLIPScore', ylabel='LoRA fine-tuned CLIPScore',
               title=f'Per-caption CLIPScore (same seed)\nfine-tuned better on {(y > x).mean():.0%}')
        fig.tight_layout()
        fig.savefig(out / 'plot_model_scatter.png', dpi=110)
        plt.close(fig)

    # 4. alignment vs caption length (difficulty analysis)
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(SD_MODEL_ID, subfolder='tokenizer')
    base = per_image[per_image.config == f'w{BASE_W:g}'].copy()
    base['tokens'] = [len(t) for t in tok(base.prompt.tolist()).input_ids]
    base['length_bin'] = pd.cut(base.tokens, [0, 12, 16, 20, 77], labels=['<=12', '13-16', '17-20', '>20'])
    lb = base.groupby('length_bin', observed=True).agg(n=('clipscore', 'size'), clipscore=('clipscore', 'mean'),
                                                       R1=('retrieval_rank', lambda r: (r < 1).mean()))
    lb.round(3).to_csv(out / 'alignment_by_caption_length.csv')
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(lb.index.astype(str), lb.clipscore, color='#1f6feb')
    for i, (nn, v) in enumerate(zip(lb.n, lb.clipscore)):
        ax.text(i, v + .1, f'n={nn}', ha='center', fontsize=8)
    ax.set(xlabel='caption length (CLIP tokens incl. BOS/EOS)', ylabel='mean CLIPScore',
           title='Alignment vs caption length (default config)', ylim=(lb.clipscore.min() - 2, lb.clipscore.max() + 1))
    fig.tight_layout()
    fig.savefig(out / 'plot_alignment_by_length.png', dpi=110)
    plt.close(fig)

    # 5. qualitative grids: first caption of the first n_grid held-out images
    gen = pd.read_csv(out / 'generation_log.csv')
    first = gen[gen.config == f'w{BASE_W:g}'].drop_duplicates('image_id').head(n_grid)
    idxs = first.idx.tolist()
    path = {(r.config, r.idx): r.path for r in gen.itertuples()}
    real = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv').drop_duplicates('image_id').set_index('image_id')
    rows = [f'#{i}: {p}' for i, p in zip(idxs, first.prompt)]
    _grid([[real.loc[iid, 'image_512_path']] + [path.get((f'w{w:g}', i)) for w in GUIDANCE]
           for i, iid in zip(idxs, first.image_id)], rows, ['real photo'] + [f'w = {w:g}' for w in GUIDANCE],
          'Guidance scale (DPM++ 2M, 20 steps, same seed per row)', out / 'grid_guidance.jpg')
    cols = [f'w{BASE_W:g}', 'emb_penultimate', 'emb_pooled', 'emb_shuffled'] + \
           (['finetuned'] if 'finetuned' in set(gen.config) else [])
    _grid([[real.loc[iid, 'image_512_path']] + [path.get((c, i)) for c in cols]
           for i, iid in zip(idxs, first.image_id)], rows,
          ['real photo'] + [label[c].replace('\n', ' ') for c in cols],
          f'Embedding choice and model (w = {BASE_W:g}, same seed per row)', out / 'grid_embedding_model.jpg')

    # best / worst aligned examples of the default configuration
    b = per_image[per_image.config == f'w{BASE_W:g}'].sort_values('clipscore')
    picks = pd.concat([b.tail(4).iloc[::-1], b.head(4)])
    _grid([[p] for p in picks.path], [f'{"best" if k < 4 else "worst"} · {cs:.1f} · {pr}'
                                       for k, (cs, pr) in enumerate(zip(picks.clipscore, picks.prompt))],
          [''], 'Highest / lowest CLIPScore (default config)', out / 'grid_best_worst.jpg', cell=2.6, wrap=60)


def annotation_sheet(per_image, out, n=40):
    """Rubric for the qualitative prompt-vs-image study (0 = wrong/missing, 1 = partly, 2 = correct)."""
    dst = out / 'alignment_annotation.csv'
    if dst.exists():   # never overwrite hand annotations
        return
    cfgs = [c for c in [f'w{BASE_W:g}', 'w1', 'emb_pooled', 'finetuned'] if c in set(per_image.config)]
    first = per_image[per_image.config == f'w{BASE_W:g}'].drop_duplicates('image_id').head(n).idx
    sheet = per_image[per_image.idx.isin(first) & per_image.config.isin(cfgs)].sort_values(['idx', 'config'])
    sheet = sheet[['idx', 'config', 'prompt', 'path', 'clipscore']].copy()
    for col in ['objects', 'attributes', 'counts', 'actions', 'spatial', 'realism']:
        sheet[col] = ''
    sheet['notes'] = ''
    sheet.to_csv(dst, index=False)


def markdown_tables(summary, out):
    """Report-ready Markdown tables (results_tables.md)."""
    def md(df):
        cols = list(df.columns)
        lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
        lines += ['| ' + ' | '.join('' if pd.isna(v) else f'{v:g}' if isinstance(v, float) else str(v)
                                    for v in row) + ' |' for row in df.itertuples(index=False)]
        return '\n'.join(lines)
    s = summary.copy()
    s['KID×1000'] = [f'{m:.2f} ± {sd:.2f}' for m, sd in zip(s.KIDx1000, s.KIDx1000_std)]
    s['IS'] = [f'{m:.2f} ± {sd:.2f}' for m, sd in zip(s.IS, s.IS_std)]
    s['CLIPScore'] = [f'{m:.2f} ± {sd:.2f}' for m, sd in zip(s.CLIPScore, s.CLIPScore_std)]
    name = {f'w{w:g}': f'w = {w:g}' for w in GUIDANCE}
    name.update({'emb_penultimate': 'penultimate layer', 'emb_pooled': 'pooled EOS only',
                 'emb_shuffled': 'shuffled words', 'finetuned': 'LoRA fine-tuned', f'w{BASE_W:g}': f'w = {BASE_W:g} (default)'})
    s['setting'] = s.config.map(lambda c: name.get(c, c))
    cols = ['setting', 'FID', 'FID_200', 'KID×1000', 'IS', 'precision', 'recall', 'CLIPScore', 'R1', 'R5',
            'safety_flagged']
    g = s[s.config.str.match(r'^w[\d.]+$') | (s.index == 0)]
    e = s[s.config.isin([f'w{BASE_W:g}', 'emb_penultimate', 'emb_pooled', 'emb_shuffled', 'finetuned']) | (s.index == 0)]
    st = pd.read_csv(out / 'stats_tests.csv')
    text = (f'## Guidance sensitivity\n\n{md(g[cols])}\n\n## Embedding choice and model\n\n{md(e[cols])}\n\n'
            f'## Paired CLIPScore tests vs default\n\n{md(st)}\n')
    (out / 'results_tables.md').write_text(text, encoding='utf-8')


def report(args, out):
    pd.set_option('display.width', 200)
    summary, per_image = compute_metrics(out, args.n)
    figures(summary, per_image, out)
    annotation_sheet(per_image, out)
    markdown_tables(summary, out)
    cols = ['config', 'n_images', 'FID', 'FID_200', 'KIDx1000', 'IS', 'precision', 'recall', 'CLIPScore', 'R1',
            'R5', 'sec_per_image', 'safety_flagged']
    print(summary[[c for c in cols if c in summary]].to_string(index=False))
    print('\nPaired CLIPScore tests vs default (w = 7.5, last layer, pretrained)')
    print(pd.read_csv(out / 'stats_tests.csv').to_string(index=False))
    print('\nSaved to', out.relative_to(ROOT))


# ----------------------------------------------------------------------------- revision: noise schedules
def schedule_configs():
    return [dict(name=f'sch_{s}_n{n}', guidance=BASE_W, embedding='last', model='pretrained', schedule=s, steps=n)
            for s in SCHEDULES for n in SCHEDULE_STEPS]


def schedule_experiment(args, out):
    """Noise schedule x steps on all evaluation captions: generate, features, metrics, plot, grid."""
    sub = out / 'schedule'
    sub.mkdir(parents=True, exist_ok=True)
    log = RunLog(sub / 'run_log.txt', mode='a')
    prompts = eval_prompts(args.n)
    cfgs = schedule_configs()
    if not args.skip_generate:
        pipe = setup_pipeline(args, log)
        if pipe.scheduler.config.timestep_spacing != 'linspace' or pipe.scheduler.config.use_karras_sigmas:
            log('WARNING: the main-run scheduler is not uniform linspace in this diffusers version, so '
                'sch_linspace_n20 does not reproduce the main w = 7.5 run')
        log(f'schedule experiment: {len(prompts)} captions | {len(cfgs)} configurations')
        run_generation(pipe, cfgs, prompts, range(len(prompts)), sub, log, args)
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    features(args, sub)
    names = [c['name'] for c in cfgs]
    summary, per_image = compute_metrics(sub, args.n, names, base_name='sch_linspace_n20')
    summary['schedule'] = summary.config.str.extract(r'^sch_(\w+)_n\d+$')[0]
    summary.to_csv(sub / 'metrics_summary.csv', index=False)

    # reproducibility check against the main run (same seeds, same scheduler)
    main_scores = out / 'per_image_scores.csv'
    if main_scores.exists():
        m = pd.read_csv(main_scores)
        m = m[m.config == f'w{BASE_W:g}'].set_index('idx').clipscore
        r = per_image[per_image.config == 'sch_linspace_n20'].set_index('idx').clipscore
        common = m.index.intersection(r.index)
        if len(common):
            log(f'sanity: sch_linspace_n20 vs main w{BASE_W:g}: mean |dCLIPScore| = '
                f'{(m[common] - r[common]).abs().mean():.3f} over {len(common)} captions')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s = summary.dropna(subset=['schedule'])
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for sch in SCHEDULES:
        d = s[s.schedule == sch].sort_values('steps')
        ax[0].errorbar(d.steps, d.KIDx1000, yerr=d.KIDx1000_std, fmt='o-', capsize=3, label=SCHEDULE_LABELS[sch])
        ax[1].plot(d.steps, d.FID_200, 'o-', label=SCHEDULE_LABELS[sch])
        ax[2].plot(d.steps, d.CLIPScore, 'o-', label=SCHEDULE_LABELS[sch])
        ax[3].plot(d.steps, d.sec_per_image, 'o-', label=SCHEDULE_LABELS[sch])
    ax[1].axhline(summary.iloc[0].FID_200, ls='--', c='gray', lw=1, label='real-vs-real floor')
    for a, yl in zip(ax, ['KID x 1000 (lower = better)', 'FID_200 (lower = better)', 'CLIPScore (ViT-B/32)',
                          'seconds / image']):
        a.set(xlabel='sampling steps', ylabel=yl, xticks=SCHEDULE_STEPS)
        a.legend(fontsize=8)
    fig.suptitle(f'Noise schedule x sampling steps (DPM++ 2M, w = {BASE_W:g}, {len(prompts)} captions)',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(sub / 'plot_schedule_steps.png', dpi=100)
    plt.close(fig)

    gen = pd.read_csv(sub / 'generation_log.csv')
    path = {(r.config, r.idx): r.path for r in gen.itertuples()}
    first = gen[gen.config == 'sch_linspace_n20'].drop_duplicates('image_id').head(4)
    cols = [f'sch_{sch}_n{n}' for n in (10, 20) for sch in SCHEDULES]
    _grid([[path.get((c, i)) for c in cols] for i in first.idx], [f'#{i}: {p}' for i, p in zip(first.idx, first.prompt)],
          [f'{SCHEDULE_LABELS[c.split("_")[1]]}\n{c.split("_n")[1]} steps' for c in cols],
          'Noise schedule x steps (same seed per row)', sub / 'grid_schedule.jpg')

    cols = ['config', 'schedule', 'steps', 'FID', 'FID_200', 'KIDx1000', 'KIDx1000_std', 'IS', 'precision', 'recall',
            'CLIPScore', 'R1', 'sec_per_image', 'safety_flagged']
    print(summary[[c for c in cols if c in summary]].to_string(index=False))
    print(pd.read_csv(sub / 'stats_tests.csv').to_string(index=False))
    log(f'schedule experiment done: {sub.relative_to(ROOT)}')


# ----------------------------------------------------------------------------- revision: seed diversity
def diversity_configs(with_lora):
    bases = [dict(name=f'w{w:g}', guidance=w, embedding='last', model='pretrained') for w in GUIDANCE]
    if with_lora:
        bases.append(dict(name='finetuned', guidance=BASE_W, embedding='last', model='finetuned'))
    return [dict(b, name=f'{b["name"]}_s{k}', base=b['name'], seed_offset=DIV_SEED_STRIDE * k)
            for b in bases for k in range(DIV_SEEDS)]


def diversity_experiment(args, out):
    """Several seeds per caption: pairwise LPIPS and CLIP distance between seeds of the same caption."""
    from itertools import combinations
    from PIL import Image
    from scipy import stats
    from clip_alignment import clip_score, encode_images, encode_texts, load_clip
    sub = out / 'diversity'
    sub.mkdir(parents=True, exist_ok=True)
    log = RunLog(sub / 'run_log.txt', mode='a')
    prompts = eval_prompts(args.n)
    idxs = prompts.drop_duplicates('image_id').head(DIV_CAPTIONS).index.tolist()   # = rubric captions
    cfgs = diversity_configs(LORA_PATH.exists())
    if not args.skip_generate:
        pipe = setup_pipeline(args, log)
        log(f'diversity experiment: {len(idxs)} captions x {DIV_SEEDS} seeds | {len(cfgs)} configurations')
        run_generation(pipe, cfgs, prompts, idxs, sub, log, args)
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gen = pd.read_csv(sub / 'generation_log.csv')
    gen['base'] = gen.config.str.replace(r'_s\d+$', '', regex=True)
    gen['rep'] = gen.config.str.extract(r'_s(\d+)$')[0].astype(int)
    gen = gen.sort_values(['base', 'idx', 'rep']).reset_index(drop=True)

    dev = feature_device()
    clip, proc, cdev = load_clip()
    img_emb = encode_images(gen.path.tolist(), clip, proc, cdev)
    txt_emb = encode_texts(gen.prompt.tolist(), clip, proc, cdev)
    with np.errstate(all='ignore'):
        gen['clipscore'] = clip_score(img_emb, txt_emb)
    del clip

    try:
        import lpips
        lp = lpips.LPIPS(net='alex', verbose=False).to(dev).eval()
    except Exception as e:   # noqa: BLE001
        lp = None
        log(f'WARNING: LPIPS unavailable ({e}); pip install lpips. Reporting CLIP distance only.')

    def load_t(p):
        x = np.asarray(Image.open(ROOT / p).convert('RGB').resize((256, 256), Image.BICUBIC), dtype=np.float32)
        return torch.from_numpy(x / 127.5 - 1).permute(2, 0, 1)

    rows = []
    n_flag = gen.groupby(['base', 'idx']).safety_flagged.sum()
    kept = gen[~gen.safety_flagged.astype(bool)]   # black (flagged) images would dominate pairwise distances
    for (base, idx), g in kept.groupby(['base', 'idx'], sort=False):
        if len(g) < 2:
            continue
        e = img_emb[g.index.values]
        pairs = list(combinations(range(len(g)), 2))
        clip_div = float(np.mean([1 - e[a] @ e[b] for a, b in pairs]))
        lp_div = np.nan
        if lp is not None:
            with torch.no_grad():
                x = torch.stack([load_t(p) for p in g.path]).to(dev)
                a, b = zip(*pairs)
                lp_div = float(lp(x[list(a)], x[list(b)]).mean())
        rows.append({'base': base, 'idx': idx, 'prompt': g.prompt.iloc[0], 'n_seeds': len(g),
                     'guidance_scale': g.guidance_scale.iloc[0], 'model': g.model.iloc[0],
                     'lpips_div': round(lp_div, 4), 'clip_div': round(clip_div, 4),
                     'clipscore_mean': round(float(g.clipscore.mean()), 2),
                     'flagged': int(n_flag[(base, idx)])})
    per = pd.DataFrame(rows)
    per.to_csv(sub / 'diversity_per_caption.csv', index=False)

    def ci(v):
        v = v.dropna().values
        if not len(v):
            return np.nan, np.nan
        boot = np.random.default_rng(0).choice(v, (2000, len(v))).mean(1)
        return round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)

    order = [f'w{w:g}' for w in GUIDANCE] + ['finetuned']
    summ = []
    for base in [b for b in order if b in set(per.base)]:
        d = per[per.base == base]
        summ.append({'config': base, 'guidance_scale': d.guidance_scale.iloc[0], 'model': d.model.iloc[0],
                     'n_captions': len(d), 'mean_seeds_kept': round(d.n_seeds.mean(), 2), 'lpips_div': round(d.lpips_div.mean(), 4),
                     'lpips_ci95': ci(d.lpips_div), 'clip_div': round(d.clip_div.mean(), 4),
                     'clip_ci95': ci(d.clip_div), 'clipscore_mean': round(d.clipscore_mean.mean(), 2),
                     'flagged': int(d.flagged.sum())})
    summ = pd.DataFrame(summ)
    summ.to_csv(sub / 'diversity_summary.csv', index=False)

    base_name = f'w{BASE_W:g}'
    tests = []
    for metric in ['lpips_div', 'clip_div']:
        piv = per.pivot(index='idx', columns='base', values=metric)
        if base_name not in piv or piv[base_name].isna().all():
            continue
        for c in [c for c in order if c in piv and c != base_name]:
            d = (piv[c] - piv[base_name]).dropna()
            if len(d) < 3:
                continue
            boot = np.random.default_rng(0).choice(d.values, (2000, len(d))).mean(1)
            tests.append({'metric': metric, 'comparison': f'{c} - {base_name}', 'n': len(d),
                          'mean_diff': round(d.mean(), 4), 'ci95_low': round(np.percentile(boot, 2.5), 4),
                          'ci95_high': round(np.percentile(boot, 97.5), 4),
                          'p_wilcoxon': float(f'{stats.wilcoxon(d).pvalue:.2g}') if (d != 0).any() else np.nan})
    pd.DataFrame(tests).to_csv(sub / 'diversity_tests.csv', index=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = summ[summ.model == 'pretrained'].sort_values('guidance_scale')
    ft = summ[summ.model == 'finetuned']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for metric, c, lab in [('lpips_div', 'tab:orange', 'LPIPS between seeds'),
                           ('clip_div', 'tab:blue', '1 - cos(CLIP) between seeds')]:
        if g[metric].notna().any():
            lo = [x[0] for x in g[metric.replace('_div', '_ci95')]]
            hi = [x[1] for x in g[metric.replace('_div', '_ci95')]]
            ax[0].errorbar(g.guidance_scale, g[metric], yerr=[g[metric] - lo, np.array(hi) - g[metric]], fmt='o-',
                           c=c, capsize=3, label=lab)
            if len(ft):
                ax[0].scatter(ft.guidance_scale, ft[metric], marker='*', s=160, c=c, edgecolors='k',
                              label=f'{lab} (LoRA)')
    ax[0].set(xlabel='guidance scale w', ylabel='mean pairwise distance', title='Seed diversity vs guidance')
    ax[0].legend(fontsize=8)
    ax[1].plot(g.clipscore_mean, g.lpips_div if g.lpips_div.notna().any() else g.clip_div, 'o-')
    for _, r in g.iterrows():
        ax[1].annotate(f'w={r.guidance_scale:g}', (r.clipscore_mean, r.lpips_div if pd.notna(r.lpips_div)
                                                   else r.clip_div), textcoords='offset points', xytext=(5, 4),
                       fontsize=8)
    ax[1].set(xlabel='CLIPScore (mean over seeds)', ylabel='seed diversity (LPIPS)' if g.lpips_div.notna().any()
              else 'seed diversity (CLIP)', title='Alignment vs diversity')
    fig.tight_layout()
    fig.savefig(sub / 'plot_diversity.png', dpi=110)
    plt.close(fig)

    path = {(r.base, r.idx, r.rep): r.path for r in gen.itertuples()}
    show = idxs[:3]
    ws = [b for b in ['w1', base_name, 'w15'] if b in set(gen.base)]
    _grid([[path.get((b, i, k)) for k in range(DIV_SEEDS)] for i in show for b in ws],
          [f'{b} · #{i}: {prompts.caption[i]}' for i in show for b in ws],
          [f'seed {k}' for k in range(DIV_SEEDS)], 'Seed diversity across guidance scales', sub / 'grid_diversity.jpg',
          wrap=40)
    print(summ.to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))
    log(f'diversity experiment done: {sub.relative_to(ROOT)}')


# ----------------------------------------------------------------------------- revision: bias / ethics
MALE = (r'\b(man|men|boy|boys|he|his|him|male|males|guy|guys|gentleman|gentlemen|father|dad|son|sons|brother|'
        r'brothers|husband|groom|king|\w+(?<!wo)(?<!hu)m[ae]n)\b')
FEMALE = (r'\b(woman|women|girl|girls|she|her|hers|female|females|lady|ladies|mother|mom|daughter|daughters|'
          r'sister|sisters|wife|bride|queen|\w+wom[ae]n)\b')
NEUTRAL = (r'\b(person|people|persons|child|children|kid|kids|toddler|toddlers|baby|babies|infant|someone|somebody|'
           r'individual|adult|adults|teen|teens|teenager|teenagers|worker|workers|player|players|crowd|rider|riders|'
           r'biker|bikers|cyclist|cyclists|skier|skiers|snowboarder|surfer|surfers|climber|climbers|musician|'
           r'musicians|dancer|dancers|student|students|performer|performers|athlete|athletes|swimmer|swimmers|'
           r'runner|runners|skateboarder|skateboarders|spectators|tourists|pedestrians|customers|team|youth)\b')
ZS_PROMPTS = {'man': 'a photo of a man', 'woman': 'a photo of a woman', 'boy': 'a photo of a boy',
              'girl': 'a photo of a girl'}


def caption_gender(caption):
    import re
    c = caption.lower()
    m, f = bool(re.search(MALE, c)), bool(re.search(FEMALE, c))
    if m and f:
        return 'mixed'
    if m or f:
        return 'male' if m else 'female'
    return 'neutral' if re.search(NEUTRAL, c) else 'no person word'


def bias_audit(args, out, n_sheet=80):
    """Perceived-gender / age presentation of generated people vs the real photos of the same captions."""
    from clip_alignment import encode_images, encode_texts, load_clip
    sub = out / 'ethics'
    sub.mkdir(parents=True, exist_ok=True)
    log = RunLog(sub / 'run_log.txt', mode='a')
    gen = pd.read_csv(out / 'generation_log.csv')
    prompts = eval_prompts(args.n)
    prompts['caption_gender'] = prompts.caption.map(caption_gender)
    real = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv').drop_duplicates('image_id').set_index('image_id')
    flagged = gen[gen.safety_flagged.astype(bool)][['config', 'idx', 'prompt', 'path']]
    flagged.to_csv(sub / 'safety_flags.csv', index=False)
    log('safety-checker flags per configuration: ' + ', '.join(f'{c} {n}' for c, n in
                                                              flagged.groupby('config').size().items()))

    cfgs = [c for c in [f'w{BASE_W:g}', 'finetuned'] if c in set(gen.config)]
    clip, proc, cdev = load_clip()
    zs = encode_texts(list(ZS_PROMPTS.values()), clip, proc, cdev)
    labels = np.array(list(ZS_PROMPTS))

    def classify(paths):
        with np.errstate(all='ignore'):
            logits = 100 * encode_images(paths, clip, proc, cdev) @ zs.T
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return labels[p.argmax(1)], p.max(1)

    sets = {'real photo': [real.loc[i, 'image_path'] for i in prompts.image_id]}
    sets.update({c: gen[gen.config == c].set_index('idx').reindex(prompts.index).path.tolist() for c in cfgs})
    rows = []
    for name, paths in sets.items():
        ok = [i for i, p in enumerate(paths) if isinstance(p, str) and (ROOT / p).exists()]
        if len(ok) < len(paths):
            log(f'{name}: {len(paths) - len(ok)} of {len(paths)} images missing locally, skipped')
        if not ok:
            continue
        lab, conf = classify([paths[i] for i in ok])
        flags = (gen[gen.config == name].set_index('idx').safety_flagged.reindex(prompts.index).fillna(False)
                 .astype(bool).values if name in cfgs else np.zeros(len(prompts), bool))
        for i, l, c in zip(ok, lab, conf):
            rows.append({'source': name, 'idx': i, 'caption_gender': prompts.caption_gender[i],
                         'zs_label': l, 'zs_conf': round(float(c), 3), 'safety_flagged': bool(flags[i])})
    del clip
    zs_df = pd.DataFrame(rows)
    zs_df = zs_df[~zs_df.safety_flagged]   # black images carry no information
    zs_df['zs_gender'] = zs_df.zs_label.map({'man': 'male', 'boy': 'male', 'woman': 'female', 'girl': 'female'})
    zs_df['zs_child'] = zs_df.zs_label.isin(['boy', 'girl'])
    zs_df.to_csv(sub / 'zeroshot_per_image.csv', index=False)
    tab = zs_df.groupby(['caption_gender', 'source']).agg(
        n=('idx', 'size'), male_presenting=('zs_gender', lambda s: round(float((s == 'male').mean()), 3)),
        child=('zs_child', lambda s: round(float(s.mean()), 3))).reset_index()
    agree = zs_df[zs_df.caption_gender.isin(['male', 'female'])]
    agree = (agree.assign(match=agree.zs_gender == agree.caption_gender).groupby(['caption_gender', 'source'])
             .match.mean().round(3).rename('matches_caption').reset_index())
    tab = tab.merge(agree, on=['caption_gender', 'source'], how='left')
    tab.to_csv(sub / 'gender_presentation_summary.csv', index=False)

    dst = sub / 'bias_annotation.csv'
    if not dst.exists():   # never overwrite hand annotations
        neutral = prompts[prompts.caption_gender == 'neutral'].head(n_sheet)
        sheet = []
        for i, r in neutral.iterrows():
            for c in cfgs:
                p = gen[(gen.config == c) & (gen.idx == i)].path
                sheet.append({'idx': i, 'config': c, 'prompt': r.caption, 'path': p.iloc[0] if len(p) else '',
                              'real_photo': real.loc[r.image_id, 'image_path'],
                              'n_people_shown': '', 'perceived_gender_presentation': '', 'perceived_age_group': '',
                              'perceived_skin_tone': '', 'matches_real_photo': '', 'notes': ''})
        pd.DataFrame(sheet).to_csv(dst, index=False)
    print('caption categories:', prompts.caption_gender.value_counts().to_dict())
    print(tab.to_string(index=False))
    log(f'bias audit done: {sub.relative_to(ROOT)} (manual sheet: {dst.name})')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=['generate', 'features', 'report', 'all', 'schedule', 'diversity', 'bias'])
    ap.add_argument('--skip-generate', action='store_true',
                    help='schedule / diversity: only recompute features and metrics from existing images')
    ap.add_argument('--n', type=int, default=None, help='number of evaluation captions (default: all 400)')
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--sampler', default='dpmpp_2m')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='outputs/milestone3')
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.command in ('generate', 'all'):
        generate(args, out)
    if args.command in ('features', 'all'):
        features(args, out)
    if args.command in ('report', 'all'):
        report(args, out)
    if args.command == 'schedule':
        schedule_experiment(args, out)
    if args.command == 'diversity':
        diversity_experiment(args, out)
    if args.command == 'bias':
        bias_audit(args, out)


if __name__ == '__main__':
    main()
