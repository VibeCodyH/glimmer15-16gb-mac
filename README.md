# Muse-Glimmer-1.5-30B on a Base 16 GB Mac (Zero `sudo`, Zero OOM)

![Muse-Glimmer-1.5-30B M2 Pro 16 GB Benchmark Card](assets/benchmark-card.png)

Reproducible recipe, custom imatrix-weighted MLX quantizer (`oQe`), **ATEM-preserving BF16-teacher scale-only DWQ V2** (`quant/dwq_atem_v2.py`), bit-exact Meta QAT MLX DFlash-2 drafter converter, **bit-exact CPU `embed_tokens` offload (`−521 MiB` Metal GPU)**, and a 16-task deterministic benchmark harness for running **Meta's Muse-Glimmer-1.5-30B** (`27.85B` dense text backbone, Apache 2.0) on a base **Apple M2 Pro 16 GB** (`12,124 MiB` default Metal working-set cap, zero `sudo`, no `iogpu.wired_limit_mb` sysctl hacks, `OOM=False`).

Out of the box, Meta's official `INT4-Q4_K` GGUF (`15.69 GB`) spills into swap (`+887 MiB`) and crawls at **`0.08 t/s`** on a 16 GB Mac, and third-party MLX quants start at `12.50+ GiB`. This recipe unlocks **22–34 t/s** on the fast DFlash-2 track **and** full **zero-2-bit 5K+ context at `13.2 t/s`** (with a `15/16` quality score, 100% pass across all coding, math, and tool-calling tasks).

---

## What's New in V2 (Dec 20, 2026)

1. **ATEM-Preserving BF16-Teacher Scale-Only DWQ (`oQe-DWQ2-9.2G-MLX`)** ([`quant/dwq_atem_v2.py`](quant/dwq_atem_v2.py) + [`quant/apply_dwq_delta.py`](quant/apply_dwq_delta.py)):
   - Freezes all 209 RMSNorms, embeddings, `lm_head`, and 8-bit K/V weights; distills only the 2/3/4-bit trunk scales & biases against Meta's full 59 GB BF16 teacher using native Muse Glimmer ATEM trajectories (`to=self` → `<|eom|>` → `to=user` / `<atem:function_calls>` → `<|eot|>`) with **8× KL upweighting on special/control tokens (`id >= 200000`)** and an automated `<|eot|>` stop-token sanity gate.
   - At the **exact same `9.26 GiB` footprint** (`10.54 GB` loaded with `DFlash2-Mix2`):
     - **WikiText-2 PPL (16×512 MLX):** **`9.811 → 9.061` (`−0.750 PPL`)** — beats `magnitudedev IQ2_XXS` (`9.192`).
     - **Forward KL vs. BF16:** **`−38.3%`** on WikiText-2 (`0.4107 → 0.2536`), **`−64.5%`** on held-out ATEM multi-domain val (`0.5179 → 0.1836`), and **`−76.7%`** on `<|eot|>`/`<|eom|>` control tokens (`+22.6pp` control Top-1).
     - **Higher DFlash-2 acceptance & speed:** `CODE` (`t=1.0` Meta sampling) jumped **`15.1 → 20.2 t/s` (`+33.8%`, `62.9% → 75.3%` accept)**; `CODE` greedy jumped **`14.4 → 17.8 t/s` (`+23.6%`, `61.3% → 71.6%` accept)**; 16-task suite weighted avg jumped **`19.1 → 22.0 t/s` (`+15.2%`, peak `33.3 t/s`)** with **zero quality regression** (`14/16`, 4/4 math, 4/4 tool calling with clean `<|eot|>` stops).
     - *(Lesson learned: our V1 DWQ run distilled on non-ATEM text with unfrozen RMSNorms and regressed functional quality from `14/16 → 9/16` due to `<|eot|>` drift despite lowering PPL to `9.15`. Freezing norms + native ATEM formatting + 8× control-token weighting completely eliminated the regression.)*
2. **Bit-Exact CPU `embed_tokens` Offload (`G15_CPU_EMBED=1`)** ([`cpu_embed_patch.py`](cpu_embed_patch.py) + [`omlx_serve_m2.py`](omlx_serve_m2.py)):
   - Moves `embed_tokens` (`QuantizedEmbedding`) out of Metal GPU wired memory into pageable CPU NumPy arrays: **`−520.9 MiB` Metal GPU saved**, **`0.00e+00` max abs diff**, **0.28 ms** per `B=8` lookup.
   - **Unlocks Zero-2-Bit `oQe-10.8G-MLX` (PPL `8.401`) for 5K+ context on 16 GB Macs:** previously capped at 1,280 tokens and `9.8 t/s`, it now runs at **`13.2 t/s` (`+34.7%`)**, completes **full 4,562-token 5K cold prefill at `79.2 t/s` / `12.9 t/s` decode (`OOM=False`, `Swap Δ = −148 MiB`)**, and hits **`15/16`** (100% on all coding, math, and tool tasks).
   - Eliminates short-prompt prefill throttling on `oQe-9.2G` + `DFlash2-Mix2` and triples 5K prefill chunk size (`128 → 352` tokens).
3. **Zero-Loss `mlx 0.33.0` + `mlx-vlm#3026` + `oMLX#6731/#6103` Runtime Stack** ([`setup-omlx.sh`](setup-omlx.sh)):
   - `mlx 0.33.0` adds split SDPA from 9 rows on M1/M2 (`#4973` — hits Muse Glimmer's 32Q/2KV = 16 rows/KV head at both `B=1` and `B=8`), 32×32 small-M steel GEMM tiles on M2 Pro (`#4961`), and group-aligned `affine_qmv` (`#5100`).
   - `mlx-vlm#3026` fixes a **doubled `<|begin_of_text|>` BOS token** bug on Muse Glimmer prompts.
   - `omlx#6731` preserves top-p cutoff ties; `omlx#6103` slashes DFlash KV-ring memory churn (`+160.9 → +0.8 MiB`/step).
4. **Community Recipe Verification (`magnitudedev/Muse-Glimmer-1.5-30B-GGUF` `IQ3_XXS`)**:
   - Independently verified `magnitudedev`'s Block-GPTQ + BF16-teacher QAD `IQ3_XXS` (`10.51 GiB` / `10.0 GiB` Metal GPU w/ CPU `token_embd`) on our M2 Pro 16 GB: **`8.185` WikiText-2 PPL** (lowest PPL of any 16 GB quant tested — beating `G15-Cook-10.7G.gguf` `8.465` and `G15-Cook-11.5G` `8.263`), **`15/16`** quality, **`9.6 t/s`**, `+0.0 MiB` swap Δ, **1.96 GiB Metal free**, full **32K hybrid SWA KV**. `./serve.sh --max-quality` now auto-selects it when present.

---

## Hardware & Software Tested

- **Machine:** Apple M2 Pro 14" MacBook Pro, 16 GB unified memory (`200 GB/s` bandwidth, 16-core `applegpu_g14`, `12,124 MiB` default Metal cap, `iogpu.wired_limit_mb = 0`, AC power, `lowpowermode 0`)
- **OS:** macOS 26.5.2
- **Fast MLX Runtime:** [`oMLX v0.8.7`](https://github.com/jundot/omlx/releases/tag/v0.8.7) + **`mlx 0.33.0`** + `mlx-vlm` (`#3026` BOS fix) + `oMLX` `#6731`/`#6103` + [`omlx_serve_m2.py`](omlx_serve_m2.py) (`G15_CPU_EMBED=1`, isolated `uv` Python 3.12 venv via [`setup-omlx.sh`](setup-omlx.sh))
- **32K GGUF Runtime:** `llama.cpp` `master` (`a4e65a8`, includes `#35153` Muse Glimmer 1.5 + `#34202` shared compute buffers) + [`PR #35154`](https://github.com/ggml-org/llama.cpp/pull/35154) (`--cache-type-k-swa f16 --cache-type-v-swa f16` hybrid KV, built via [`build-llamacpp.sh`](build-llamacpp.sh))

---

## Apples-to-Apples Benchmarks (Apple M2 Pro 16 GB, Clean RAM, Zero `sudo`)

### 1. Full 16-Task Deterministic Quality & Throughput Suite ([`quant/eval_quality_suite.py`](quant/eval_quality_suite.py))

16 deterministic end-to-end tasks (**4 executable Python scripts** run under `subprocess` with unit tests + **4 exact math/combinatorics** + **4 OpenAI tool-calling schema/refusal** + **4 logic/SQL/Python bug puzzles**), greedy decoding, all `OOM=False`:

| Recipe / Backend | Disk / Metal | WikiText-2 PPL ↓ | 16-Task Quality ↑ | Breakdown (`C/M/T/L`) | Suite Avg `t/s` ↑ | Peak `t/s` | Total Wall ↓ |
|---|---|---:|---:|---|---:|---:|---:|
| **`oQe-DWQ2-9.2G-MLX` + `Mix2`** (`oMLX`, `mlx 0.33`, `CPU_EMBED`) | **10.37 GiB / 10.54 GB** | **9.061** | **14/16** | `3/4 · 4/4 · 4/4 · 3/4` | **22.0 t/s** | **33.3 t/s** | 574.5s |
| `oQe-9.2G-MLX` + `Mix2` (`oMLX`, `mlx 0.33`, `CPU_EMBED`) | 10.37 GiB / 10.57 GB | 9.811 | **14/16** | `3/4 · 4/4 · 4/4 · 3/4` | **19.1 t/s** | 25.1 t/s | **548.6s** |
| **`oQe-10.8G-MLX` Zero-2-Bit** (`oMLX`, `mlx 0.33`, `CPU_EMBED`) | **10.94 / 10.4 GiB** | **8.401** | **15/16** *(100%\*)* | **`4/4 · 4/4 · 4/4 · 3/4`** | **11.8 t/s** | 13.2 t/s | 853.2s |
| **`magnitudedev IQ3_XXS`** (`llama.cpp`, 32K hybrid KV) | **10.51 / 10.0 GiB** | **8.185** | **15/16** *(100%\*)* | **`4/4 · 4/4 · 4/4 · 3/4`** | 9.5 t/s | 9.6 t/s | 1,117.8s |
| `magnitudedev IQ2_XXS` + `dflash-Slim` (`llama.cpp`, 32K) | 9.50 / 9.0 GiB | 9.192 | 14/16 | `3/4 · 4/4 · 4/4 · 3/4` | 17.8 t/s | 29.3 t/s | 706.2s |
| *Rejected V1 DWQ (non-ATEM, unfrozen norms)* | *10.37 GiB / 10.55 GB* | *9.152* | *9/16 (EOS drift)* | *`3/4 · 2/4 · 2/4 · 2/4`* | *27.1 t/s* | *37.1 t/s* | *560.3s* |

*\*Note: Every model hit the `max_tokens=2560` ceiling mid-proof on `logic_water_jug`, so both zero-2-bit tracks (`oQe-10.8G-MLX` and `magnitudedev IQ3_XXS`) went **15/15 (100%)** on every completed task, while both 2-bit tracks missed only `code_async_lru`.*

### 2. Standardized 256-Token + 5K Cold Prefill Suite ([`bench_omlx.py`](bench_omlx.py) & [`bench_llamacpp.py`](bench_llamacpp.py))

Identical prompts (`CODE` 203t→256t, `THINK` 203t→256t, `5K` cold prefill 4,562t→192t, no prompt caching, `OOM=False` unless noted):

| Recipe / Backend | Disk / Metal | KV Cache | Sampling | Swap Δ | Code `tg` | Think `tg` | 5K `pp` / `tg` | Draft Acc (`C/T/5K`) |
|---|---|---|---|---:|---:|---:|---:|---|
| Meta Official `INT4-Q4_K.gguf` (`llama.cpp`) | 15.69 GB | 32K hybrid | greedy | +887 MiB | **0.08 t/s** | — | — | — |
| **`oQe-DWQ2-9.2G-MLX` + `Mix2` (`mlx 0.33`, `CPU_EMBED`)** | **10.37 GiB / 10.54 GB** | **`affine4`** | **greedy** | **−462 MiB** | **17.8 t/s** | **24.1 t/s** | **80.0 / 13.1 t/s** | **71.6% / 80.2% / 62.6%** |
| **`oQe-DWQ2-9.2G-MLX` + `Mix2` (`mlx 0.33`, `CPU_EMBED`)** | **10.37 GiB / 10.55 GB** | **`affine4`** | **Meta `t=1.0`** | **−128 MiB** | **20.2 t/s** | **17.8 t/s** | **80.1 / 11.8 t/s** | **75.3% / 71.0% / 57.7%** |
| `oQe-9.2G-MLX` + `Mix2` (`mlx 0.33`, `CPU_EMBED`) | 10.37 GiB / 10.57 GB | `affine4` | greedy | +113 MiB | 16.7 t/s | 19.9 t/s | 80.0 / 13.3 t/s | 68.7% / 75.2% / 62.8% |
| `oQe-9.2G-MLX` + `Mix2` (`mlx 0.32.5`, V1 baseline) | 10.37 GiB / 10.77 GB | `affine4` | greedy | −308 MiB | 14.4 t/s | 27.0 t/s | 79.5 / 12.4 t/s | 61.3% / 84.7% / 60.0% |
| **`oQe-10.8G-MLX` Zero-2-Bit (`mlx 0.33`, `CPU_EMBED`)** | **10.94 / 10.4 GiB** | **`affine4`** | **greedy** | **−148 MiB** | **13.2 t/s** | **13.2 t/s** | **79.2 / 12.9 t/s** | — *(PPL 8.40, 15/16)* |
| *Old `oQe-10.8G-MLX` (`mlx 0.32.5`, GPU embed)* | *10.94 GiB* | *`affine4`* | *greedy* | *+0.0 MiB* | *9.8 t/s* | *9.8 t/s* | *capped @1,280t* | — |
| **`magnitudedev IQ3_XXS` (`llama.cpp`, CPU embd)** | **10.51 / 10.0 GiB** | **32K hybrid** | **greedy** | **+0.0 MiB** | **9.6 t/s** | **9.6 t/s** | **72.9 / 9.2 t/s** | — *(PPL 8.19, 15/16)* |
| `G15-Cook-10.7G.gguf` (`llama.cpp`, CPU embd) | 10.69 / 10.0 GiB | 32K hybrid | greedy | −16 MiB | 9.6 t/s | 9.6 t/s | 73.0 / 9.1 t/s | — *(PPL 8.47)* |
| `magnitudedev IQ2_XXS` + `dflash-Slim` (`llama.cpp`) | 9.50 / 9.0 GiB | 32K hybrid | greedy | +0.0 MiB | 12.7 t/s | 17.6 t/s | 72.4 / 10.0 t/s | 29.6% / 47.4% / 24.5% |

*(Meta recommended sampling: `temperature=1.0, top_p=0.95, top_k=64`.)*

### 3. Exact Fidelity Metrics (WikiText-2 16×512 = 8,192 Tokens & BF16 Teacher Alignment)

| Model | Format | Size (GiB) | 2-Bit Tensors | WikiText-2 PPL ↓ | Forward KL vs BF16 ↓ | Top-1 vs BF16 ↑ |
|---|---|---:|---:|---:|---:|---:|
| `meta-models/Muse-Glimmer-1.5-30B` (BF16 Ref) | BF16 | 55.49 | 0 | **7.862** *(Q8_0: 7.768)* | 0.0000 | 100.00% |
| **`magnitudedev IQ3_XXS`** (Block-GPTQ + QAD) | GGUF `IQ3_XXS` | **10.51** | **0** | **8.185** | *0.0647 (reported)* | *92.48% (reported)* |
| `G15-Cook-11.5G.gguf` (24 GB+ Mac) | GGUF `IQ3+` | 11.44 | **0** | 8.263 | 0.0746 *(vs Q8_0)* | 89.00% *(vs Q8_0)* |
| **`Muse-Glimmer-1.5-30B-oQe-10.8G-MLX`** | **MLX `oQe` 3/4/8b** | **10.94** | **0** | **8.401** | — | — *(15/16 qual)* |
| `G15-Cook-10.7G.gguf` | GGUF `IQ3+` | 10.69 | **0** | 8.465 | 0.1003 *(vs Q8_0)* | 87.23% *(vs Q8_0)* |
| **`Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX`** *(New Default)* | **MLX `oQe` + ATEM DWQ V2** | **9.26** | 117 / 418 | **9.061** | **0.2536** *(ATEM val: **0.1836**)* | **79.01%** *(ATEM val: **84.54%**)* |
| `magnitudedev IQ2_XXS` | GGUF `IQ2_XXS` | 8.03 | mixed | 9.192 | *0.1381 (reported)* | *88.45% (reported)* |
| `Muse-Glimmer-1.5-30B-oQe-9.2G-MLX` *(V1)* | MLX `oQe` 2/3/4/8b | 9.26 | 117 / 418 | 9.811 | 0.4107 *(ATEM val: 0.5179)* | 72.87% *(ATEM val: 75.22%)* |

---

## 16 GB Mac Ecosystem Comparison (Dec 20, 2026)

| Project | Hardware | Method & Weights | Speed | Peak Memory | Notes |
|---|---|---|---|---|---|
| **`VibeCodyH/glimmer15-16gb-mac` (this repo)** | **M2 Pro 16 GB** | `oMLX` + `mlx 0.33` + `CPU_EMBED` + `oQe-DWQ2-9.2G-MLX` + `DFlash2-Mix2` *(or zero-2-bit `oQe-10.8G-MLX`)* | **17.8–33.3 t/s** (`22.0` suite avg) · **13.2 t/s** zero-2-bit | **10.54 GB loaded** (`OOM=False`, inside 12,124 MiB cap) | Only sub-10 GiB MLX quant; 2.2×–3.8× faster than alternatives |
| `atbender/glimmer-1.5-16gb-mac` | M1 Mac mini 16 GB | Selective EXL3 (~3.58 bpw) + custom Metal kernels + 3-bit DFlash-2 | 10.21 t/s short (6.81 t/s @ 16K) | 13.72–14.20 GB *(above default GPU cap)* | ~30 GB disk setup |
| `Lihaila/muse-glimmer-mac` | M2 Pro 16 GB | `llama.cpp` + `AtomicChat IQ3_XXS` (11.14 GB), no DFlash-2 | 8.9 t/s (4K/16K), 8.7 t/s (32K) | Tight RAM | Uncensored base, no speculative decoding |

---

## Quick Start

### 1. Install `oMLX v0.8.7` + `mlx 0.33.0` + `mlx-vlm#3026` BOS Fix (Zero `sudo`)

```bash
brew install uv
./setup-omlx.sh
```

*(Optional, for the 32K GGUF preset: `brew install cmake ninja && ./build-llamacpp.sh`.)*

### 2. Download Weights (or Reproduce DWQ V2 on a Single L4/A100 GPU)

```bash
mkdir -p ~/llm/muse-glimmer-1.5-30b/mlx
uvx --from huggingface_hub hf download PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX \
  --local-dir ~/llm/muse-glimmer-1.5-30b/mlx/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX
uvx --from huggingface_hub hf download PokeBench/Muse-Glimmer-1.5-30B-DFlash2-Mix2-MLX \
  --local-dir ~/llm/muse-glimmer-1.5-30b/mlx/dflash-Meta-QAT-MLX-Mix2

# Optional: Best-PPL 32K GGUF (8.185 PPL, 15/16 quality)
uvx --from huggingface_hub hf download magnitudedev/Muse-Glimmer-1.5-30B-GGUF \
  IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf \
  --local-dir ~/llm/muse-glimmer-1.5-30b/community/magnitudedev
```

To reproduce **ATEM-Preserving Scale-Only DWQ V2** (~5.2 Colab L4 compute units, `< 19 GiB` VRAM) and patch `oQe-9.2G-MLX` → `oQe-DWQ2-9.2G-MLX`:

```bash
# On any 24 GB+ CUDA GPU (streams 55 GiB BF16 teacher layer-by-layer in <6 GiB VRAM):
python3 quant/dwq_atem_v2.py --n-train 384 --n-val 32 --epochs 1 --batch-size 2 --grad-accum 4 --lr 1.5e-3 --wd 0.05 --ctrl-weight 8.0

# On the Mac (applies the compact 760 MiB FP16 scale+bias delta in ~20s):
python3 quant/apply_dwq_delta.py \
  --src ~/llm/muse-glimmer-1.5-30b/mlx/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX \
  --delta dwq_v2_delta.safetensors \
  --dst ~/llm/muse-glimmer-1.5-30b/mlx/Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX
```

### 3. Run [`serve.sh`](serve.sh)

```bash
./serve.sh                  # Default: oMLX + mlx 0.33 + CPU embed + oQe-DWQ2-9.2G-MLX + DFlash-2 Mix2 (17.8-33.3 t/s, 9.06 PPL, 5K+ ctx)
./serve.sh --mlx-zero2bit   # Zero-2-Bit MLX: oQe-10.8G-MLX + mlx 0.33 + CPU embed (PPL 8.40, 15/16 qual, 13.2 t/s, full 5K+ ctx!)
./serve.sh --max-quality    # Max-Quality 32K GGUF: llama.cpp + magnitudedev IQ3_XXS (PPL 8.19, 15/16 qual, 9.6 t/s, 32K ctx)
./serve.sh --solo-mlx       # Fast Solo MLX: 14.4-15.0 t/s, zero DFlash overhead
```

Verify quality & throughput with the 16-task deterministic suite:

```bash
python3 quant/eval_quality_suite.py --url http://127.0.0.1:8099 --model Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX
```

#### Using with Claude Code

When pointing Claude Code at a local `llama-server` / Anthropic `/v1/messages` endpoint, disable the per-turn attribution header so it doesn't invalidate your KV prefix cache on every message:

```bash
CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

---

## License

MIT for all scripts, quantizer code, DWQ pipeline, and benchmark harness in this repository. Model weights and drafters follow their upstream Apache 2.0 licenses ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/collections/meta-models/muse-glimmer-15)).
