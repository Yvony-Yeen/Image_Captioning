"""Text -> embedding pipeline: the exact conditioning Stable Diffusion v1.5 uses.

Stable Diffusion v1.5 conditions its UNet (via cross-attention) on the
per-token hidden states of the CLIP ViT-L/14 text Transformer:

    caption --CLIPTokenizer--> 77 token ids (BOS ... EOS, padded)
            --CLIPTextModel--> last_hidden_state [77, 768]   <- UNet conditioning
                               pooled (EOS token)  [768]     <- compact summary

We load the tokenizer and text encoder from the Stable Diffusion repository
itself, so these embeddings can be passed to the pipeline as `prompt_embeds`
without any re-encoding.

Outputs (outputs/):
  text_tokens.pt               input_ids / attention_mask [n, 77] + image_id, split
  text_embeddings_pooled.npy   float32 [n, 768] pooled embeddings
  text_token_stats.txt         token-length statistics
The full [n, 77, 768] conditioning is ~1 GB for 2k captions in float32, so it is
recomputed on the fly (seconds) instead of saved.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]
SD_MODEL_ID = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
SD_VARIANT = 'fp16'          # download the half-size weights; computation dtype is chosen separately


def get_device():
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_text_encoder(device=None, dtype=torch.float32):
    device = device or get_device()
    tokenizer = CLIPTokenizer.from_pretrained(SD_MODEL_ID, subfolder='tokenizer')
    encoder = CLIPTextModel.from_pretrained(SD_MODEL_ID, subfolder='text_encoder', variant=SD_VARIANT,
                                            torch_dtype=dtype).to(device).eval()
    return tokenizer, encoder, device


def tokenize(texts, tokenizer):
    """Pad/truncate to the encoder's 77-token context, exactly like the SD pipeline does."""
    return tokenizer(list(texts), padding='max_length', max_length=tokenizer.model_max_length,
                     truncation=True, return_tensors='pt')


@torch.no_grad()
def encode_text(texts, tokenizer, encoder, device, batch_size=64):
    """Returns (hidden [n, 77, 768], pooled [n, 768]) on CPU, float32."""
    hidden, pooled = [], []
    for i in range(0, len(texts), batch_size):
        tok = tokenize(texts[i:i + batch_size], tokenizer)
        out = encoder(input_ids=tok.input_ids.to(device))
        hidden.append(out.last_hidden_state.float().cpu())
        pooled.append(out.pooler_output.float().cpu())
    return torch.cat(hidden), torch.cat(pooled)


def token_lengths(texts, tokenizer):
    """Token count per caption including BOS/EOS, before truncation."""
    return np.array([len(ids) for ids in tokenizer(list(texts)).input_ids])


def main():
    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    tokenizer, encoder, device = load_text_encoder()
    print('Device:', device, '| captions:', len(df))

    lengths = token_lengths(df.caption, tokenizer)
    tok = tokenize(df.caption, tokenizer)
    _, pooled = encode_text(df.caption.tolist(), tokenizer, encoder, device)

    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    torch.save({'input_ids': tok.input_ids, 'attention_mask': tok.attention_mask,
                'image_id': df.image_id.tolist(), 'split': df.split.tolist(), 'model': SD_MODEL_ID},
               out / 'text_tokens.pt')
    np.save(out / 'text_embeddings_pooled.npy', pooled.numpy())
    stats = (f'Tokenizer: CLIP BPE from {SD_MODEL_ID} (context {tokenizer.model_max_length})\n'
             f'Captions: {len(df)}\n'
             f'Tokens per caption incl. BOS/EOS: mean {lengths.mean():.1f}, median {np.median(lengths):.0f}, '
             f'max {lengths.max()}\n'
             f'Truncated at {tokenizer.model_max_length}: {(lengths > tokenizer.model_max_length).sum()}\n'
             f'Conditioning shape per caption: [{tokenizer.model_max_length}, {encoder.config.hidden_size}]\n')
    (out / 'text_token_stats.txt').write_text(stats)
    print(stats + 'Saved outputs/text_tokens.pt, outputs/text_embeddings_pooled.npy')


if __name__ == '__main__':
    main()
