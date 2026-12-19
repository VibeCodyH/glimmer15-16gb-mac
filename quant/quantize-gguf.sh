#!/usr/bin/env bash
# Reproducible GGUF quantization recipe for Muse-Glimmer-1.5-30B (16 GB Mac / zero 2-bit track)
# Requires: llama.cpp master (with PR #35153 Muse Glimmer 1.5 + PR #35154 hybrid SWA KV)
#
# NOTE (Vulkan/CPU split imatrix bugfix):
# When computing an imatrix from Q8_0 across CPU+Vulkan split offloading, ggml-backend.cpp names
# split host-weight copies "s<split>#<backend>#<tensor_name>". Patch tools/imatrix/imatrix.cpp
# filter_tensor_name() to strip the "s<split>#<backend>#" prefix before matching, otherwise
# CPU-resident layers (0..35) are silently skipped.
set -euo pipefail

BIN="${LLAMA_BIN:-$HOME/llm/llama.cpp/master-glimmer15}"
SRC_Q8="${SRC_Q8:-Muse-Glimmer-1.5-30B-Q8_0.gguf}"
IMATRIX="${IMATRIX:-glimmer15-q8-imatrix-full.gguf}"
STATE="${STATE:-q8-full-solver.state}"

# 1. Full 417-tensor imatrix from Q8_0 (24 chunks x 512 tokens = 12,288 mixed prose/code/ATEM tokens)
if [ ! -f "$IMATRIX" ]; then
  "$BIN/llama-imatrix" -m "$SRC_Q8" -f calib_mix.txt -o "$IMATRIX" \
    --chunks 24 -c 512 -b 512 -ngl 16 --output-frequency 4
fi

# 2. Zero-2-bit 10.69 GiB GGUF (9.98 GiB GPU with -ot "token_embd.weight=CPU", 0.1003 KLD / 87.2% top-1 vs Q8_0)
"$BIN/llama-quantize" \
  --allow-requantize \
  --imatrix "$IMATRIX" \
  --target-size 10945M \
  --target-exclude iq1_s,iq1_m,iq2_xxs,iq2_xs,iq2_s,q2_k \
  --tensor-type "token_embd\.weight=q4_0" \
  --tensor-type "blk\.(5|31|48)\.attn_output\.weight=q8_0" \
  --tensor-type "attn_k\.weight=q8_0" \
  --tensor-type "attn_v\.weight=q8_0" \
  --tensor-type "attn_output\.weight=q4_0" \
  --tensor-type "output\.weight=q4_0" \
  --state-file "$STATE" \
  "$SRC_Q8" G15-Cook-10.7G.gguf IQ3_XXS

# 3. Zero-2-bit Max-Quality 11.44 GiB GGUF (10.73 GiB GPU, 0.0746 KLD / 89.0% top-1 / 8.263 PPL vs Q8_0 7.768)
"$BIN/llama-quantize" \
  --allow-requantize \
  --imatrix "$IMATRIX" \
  --target-size 11715M \
  --target-exclude iq1_s,iq1_m,iq2_xxs,iq2_xs,iq2_s,q2_k \
  --tensor-type "token_embd\.weight=q4_0" \
  --tensor-type "blk\.(5|31|48)\.attn_output\.weight=q8_0" \
  --tensor-type "attn_k\.weight=q8_0" \
  --tensor-type "attn_v\.weight=q8_0" \
  --tensor-type "attn_output\.weight=q4_0" \
  --tensor-type "output\.weight=q4_0" \
  --state-file "$STATE" \
  "$SRC_Q8" G15-Cook-11.5G.gguf IQ3_XXS

# 4. Slimmed Meta QAT DFlash-2 GGUF drafter (-296 MiB Metal VRAM, 0 acceptance loss):
# Keeps 100% of Meta's QAT Q4_K layers bit-identical, quantizing only BF16 conv_proj/selector tensors to Q4_0.
if [ -f "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ]; then
  "$BIN/llama-quantize" \
    --tensor-type "conv_proj=q4_0" \
    --tensor-type "selector=q4_0" \
    --tensor-type ".*=q4_k" \
    dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-QAT-Slim-Q40.gguf Q4_K
fi
