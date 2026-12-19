#!/usr/bin/env python3
"""Evaluate WikiText-2 PPL (16x512 tokens) + raw B=1/B=8 timing on an MLX Muse Glimmer model."""
import argparse, math, time, os
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.utils import load_model, load_config
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--wiki", default="/tmp/wikitext-2-raw/wiki.test.raw")
ap.add_argument("--chunks", type=int, default=16)
ap.add_argument("--ctx", type=int, default=512)
args = ap.parse_args()

t0 = time.time()
model = load_model(Path(args.model))
mx.eval(model.parameters())
tok = AutoTokenizer.from_pretrained(args.model)
print(f"Loaded in {time.time()-t0:.1f}s | active={mx.get_active_memory()/1048576:.1f} MiB | peak={mx.get_peak_memory()/1048576:.1f} MiB", flush=True)

# 1. Quick generation sanity check
prompt = tok.apply_chat_template([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], tokenize=False, add_generation_prompt=True)
ids = tok.encode(prompt, add_special_tokens=False)
cache = model.make_cache()
x = mx.array([ids])
out = model(x, cache=cache)
logits = out.logits if hasattr(out, "logits") else out
next_tok = int(mx.argmax(logits[0, -1]).item())
gen = [next_tok]
t_gen = time.time()
for _ in range(47):
    out = model(mx.array([[next_tok]]), cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    next_tok = int(mx.argmax(logits[0, -1]).item())
    gen.append(next_tok)
mx.eval(logits)
dt_gen = time.time() - t_gen
print(f"Sanity gen ({len(gen)} tok, {47/dt_gen:.2f} t/s): {tok.decode(gen)!r}", flush=True)
del cache
mx.clear_cache()

# 2. WikiText-2 PPL (16 x 512 tokens, stride 512, matching llama-perplexity)
text = open(args.wiki, "r", encoding="utf-8").read()
all_ids = tok.encode(text, add_special_tokens=False)
total_nll = 0.0
total_toks = 0
t_ppl = time.time()
for c in range(args.chunks):
    chunk = all_ids[c * args.ctx : (c + 1) * args.ctx]
    x = mx.array([chunk[:-1]])
    y = mx.array([chunk[1:]])
    out = model(x)
    logits = (out.logits if hasattr(out, "logits") else out).astype(mx.float32)
    # Use second half [256:] like llama-perplexity default (or full? compute both!)
    nll_all = nn.losses.cross_entropy(logits, y, reduction="none")
    mx.eval(nll_all)
    nll_half = float(mx.sum(nll_all[:, args.ctx // 2 :]).item())
    cnt_half = (args.ctx - 1) - (args.ctx // 2)
    total_nll += nll_half
    total_toks += cnt_half
    if (c + 1) in (1, 4, 8, 16) or (c + 1) == args.chunks:
        print(f"  chunk {c+1:2d}/{args.chunks}: PPL(2nd-half)={math.exp(total_nll/total_toks):.4f} ({time.time()-t_ppl:.1f}s)", flush=True)

print(f"FINAL WikiText-2 PPL ({args.chunks} chunks, 2nd-half): {math.exp(total_nll/total_toks):.4f} | active={mx.get_active_memory()/1048576:.1f} MiB | peak={mx.get_peak_memory()/1048576:.1f} MiB")
