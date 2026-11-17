"""Tokenize every clean caption with the GPT-2 tokenizer.

GPT-2 has no pad token, so we reuse <|endoftext|> (id 50256) as pad and
append it as EOS so a decoder learns where to stop. Padded positions get
attention_mask=0 and label=-100 (ignored by the loss).

Outputs (outputs/):
  caption_tokens.pt     dict of input_ids, attention_mask, labels [n, max_len]
                        plus image_id / split lists aligned row-by-row
  token_stats.txt       length statistics used to choose max_len
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import GPT2TokenizerFast

ROOT = Path(__file__).resolve().parents[1]


def load_tokenizer():
    tok = GPT2TokenizerFast.from_pretrained('gpt2')
    tok.pad_token = tok.eos_token
    return tok


def tokenize_captions(captions, tok, max_len=40):
    texts = [c + tok.eos_token for c in captions]
    enc = tok(texts, max_length=max_len, padding='max_length', truncation=True, return_tensors='pt')
    labels = enc['input_ids'].clone()
    labels[enc['attention_mask'] == 0] = -100
    return {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask'], 'labels': labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-len', type=int, default=None, help='default: 95th percentile length, rounded up')
    args = ap.parse_args()

    df = pd.read_csv(ROOT / 'data/processed/clean_pairs.csv')
    tok = load_tokenizer()
    lengths = np.array([len(tok.encode(c)) + 1 for c in df.caption])   # +1 for EOS
    max_len = args.max_len or int(np.ceil(np.percentile(lengths, 95) / 8) * 8)
    truncated = int((lengths > max_len).sum())

    enc = tokenize_captions(df.caption.tolist(), tok, max_len)
    enc.update(image_id=df.image_id.tolist(), split=df.split.tolist(), max_len=max_len)

    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    torch.save(enc, out / 'caption_tokens.pt')
    stats = (f'Captions: {len(df)}\nVocab size: {tok.vocab_size}\n'
             f'Tokens/caption (incl. EOS): mean {lengths.mean():.1f}, median {np.median(lengths):.0f}, '
             f'p95 {np.percentile(lengths, 95):.0f}, max {lengths.max()}\n'
             f'max_len: {max_len} (truncated {truncated} captions)\n')
    (out / 'token_stats.txt').write_text(stats)
    print(stats + 'input_ids shape: ' + str(tuple(enc['input_ids'].shape)))

    print('\nExamples:')
    for cap in df.caption.head(3):
        ids = tok.encode(cap)
        print(f'  {cap!r}\n    ids={ids}\n    tokens={tok.convert_ids_to_tokens(ids)}')


if __name__ == '__main__':
    main()
