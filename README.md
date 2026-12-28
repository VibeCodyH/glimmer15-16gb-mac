# Muse-Glimmer-1.5-30B on a Base 16 GB Mac (Zero `sudo`, Zero OOM)

![Muse-Glimmer-1.5-30B M2 Pro 16 GB V3 Benchmark Card](assets/benchmark-card.png)

Reproducible recipe, BF16-Hessian **Zero-2-Bit `oQh v1` Hadamard MLX quantizer** ([`quant/oqh_build.py`](quant/oqh_build.py)), **disk-mmapped `embed_tokens`** (`0 MB` GPU/RAM, bit-exact), **0-RAM `ContextCopyOnlyDrafter`** ([`context_copy_drafter.py`](context_copy_drafter.py)), and paged SSD KV prefix caching for running **Meta's Muse-Glimmer-1.5-30B** (`27.85B` dense text backbone, Apache 2.0) on a base **Apple M2 Pro 16 GB** (`11.84 GiB` / `12.71 GB` default Metal working-set cap — **zero `sudo`**, **zero `iogpu.wired_limit_mb` sysctl hacks**, **`OOM=False`**).

Out of the box, Meta's official `INT4-Q4_K` GGUF (`15.69 GB`) spills into swap and crawls at `0.08 tok/s` on a 16 GB Mac, and `llama.cpp` IQ2/IQ3 GGUFs run at `8.0–9.6 tok/s` (and OOM-crash if paired with DFlash-2 at 3.1bpw). **V3 (`PokeBench/Muse-Glimmer-1.5-30B-oQh-V3-MLX`)** retains **99.2% of 56 GB Full BF16 accuracy (`865/970`)** — tying Ora Computing's `#7` Local LLM Leaderboard `3.1bpw` GGUF to the exact question — while decoding at **13.9–14.0 tok/s** overall (**+62% faster** than Ora 3.1bpw solo), **18.8–19.6 tok/s** on code edits (**2.2× faster**, **0 MB** drafter RAM, **6/6 bit-exact greedy**), and **1.17 s** TTFT on 4K multi-turn follow-ups (**44.6× faster** than 52.15 s cold prefill).

---

## What's New in V3 (Dec 28, 2026)

1. **Zero-2-Bit `oQh v1` Hadamard Quantization (`PokeBench/Muse-Glimmer-1.5-30B-oQh-V3-MLX`)** ([`quant/oqh_build.py`](quant/oqh_build.py) + [`quant/oqh_core.py`](quant/oqh_core.py)):
   - Eliminates **every single 2-bit tensor** (`0 / 418` 2-bit, down from 117 in V1) by moving the 309 trunk linear matrices to **256-block signed Walsh-Hadamard `oQh v1`** (natively fused in [`oMLX v0.8.10.dev1`](https://github.com/jundot/omlx/releases/tag/v0.8.10.dev1) Metal kernels across all 52 layers) with BF16-Hessian GPTQ:
     - **107 × 8-bit lossless affine (`gs=128`):** all 52 `k_proj`, all 52 `v_proj`, and outlier `o_proj` layers `{5, 31, 48}`
     - **22 × 4-bit Hadamard `oQh` row-scale (`block=256`):** late-layer `mlp.down_proj` (`L30–51`)
     - **10 × 4-bit Hadamard `oQh` group-scale (`block=256, gs=128`):** sensitive `o_proj` layers `{0, 1, 2, 4, 6, 30, 32, 49, 50, 51}`
     - **2 × 4-bit affine (`gs=128`):** `embed_tokens` (disk-mmapped, 0 MB GPU/RAM) and `lm_head`
     - **277 × 3-bit Hadamard `oQh` row-scale (`block=256`):** all 52 `q_proj`, all 52 `self_attn.gate_proj`, all 52 `mlp.gate_proj`, all 52 `mlp.up_proj`, 39 remaining `o_proj`, and early `mlp.down_proj` (`L0–29`)
   - **Why pure BF16-Hessian `oQh v1` shipped untuned:** We tested three post-hoc KL/QAT distillation variants on top of V3 (unfrozen-norm scale tuning `851/970`, frozen-norm clean scale polish `854/970`, and layer-wise STE code flipping). Every post-hoc KL tune lowered held-out KL slightly (`0.1166 → 0.1091`) while inflating reasoning token count (`664 → 705`) and losing `11–14` real-answer points. Pure untuned `oQh v1` GPTQ beat every tuned variant at **`865/970` (`99.2%` of 56 GB BF16)** and matched BF16's exact reasoning length (`664` vs `672` avg tokens).
2. **Disk-Mmapped `embed_tokens` (`G15_DISK_EMBED=1`)** ([`embed_disk_patch.py`](embed_disk_patch.py) + [`omlx_serve_v3.py`](omlx_serve_v3.py)):
   - Reads the 4-bit `embed_tokens` table (`~714 MB`) straight from the safetensors file via `mmap(MADV_RANDOM)` one row per token — **0 MB Metal GPU / host RAM** and **bit-exact** against stock MLX `QuantizedEmbedding`, bringing V3 down to **`10.32 GB` loaded / `11.4 GB` peak `phys_footprint`** (`OOM=False`).
   - Also shares the `attn_in` Hadamard rotation across `q_proj` and `self_attn.gate_proj` in all 52 layers.
3. **Zero-RAM `ContextCopyOnlyDrafter` (`G15_CONTEXT_COPY=1`)** ([`context_copy_drafter.py`](context_copy_drafter.py)):
   - Hooks `oMLX 0.8.10`'s native suffix-lookup prompt copier + Lightning MTP verifier **without loading a 1.1–1.9 GB neural drafter or allocating drafter KV rings (`0 MB` GPU RAM overhead)**.
   - On fresh generation, emits 0 drafts so the backbone runs pure `M=1` solo; on repeated symbols/code/edits/reasoning steps, proposes verified multi-token bursts (`7 → 15 → 63` rows) with **6/6 bit-exact greedy match** and exact Leviathan/Chen stochastic acceptance at `t=1.0`.
   - Real M2 Pro back-to-back A/B vs pure solo: **+9.4%** greedy (`13.9 vs 12.7 tok/s`), **+12.9%** at `t=1.0` (`14.0 vs 12.4 tok/s`), **+19.0%** on high-effort reasoning (`14.55 vs 12.23`), and **+47% to +63%** on code edits (`18.8–19.6 tok/s`).
4. **44.6× Faster Multi-Turn Chat (`G15_TAIL=1` + Paged SSD KV Cache):**
   - Keeps paged SSD KV snapshots aligned to the prompt tail with zero hot-RAM pinning (`--hot-cache-max-size 0`), cutting 4K multi-turn follow-up TTFT from **`52.15 s` cold → `1.17 s` / `1.58 s`** (3,994 / 4,015 cached tokens) on base 16 GB.

*(Note on V2: the earlier V2 README referenced an unpublished `oQe-DWQ2-9.2G-MLX` delta. V3 supersedes both V1 and V2 with publicly downloadable weights, zero 2-bit tensors, and +86 points over V1 on a 970-question benchmark suite.)*

---

## Benchmarks (970-Question Head-to-Head + Real 16 GB M2 Pro)

### 1. 970-Question Accuracy Suite (`MATH-320` + `MMLU-Pro-400` + `MBPP-250`)

All models evaluated on the exact same 970 questions with Meta's recommended sampling (`temperature=1.0, top_p=0.95, top_k=64, reasoning_effort=low`, identical per-question seeds; zero test prompts used in calibration). Real Mac decode speeds measured on our base 16 GB Apple M2 Pro (`200 GB/s`, default `11.84 GiB` Metal cap, zero `sudo`):

| Model (16 GB Mac Track) | Format | MATH-320 | MMLU-400 | MBPP-250 | **Total / 970** | vs BF16 | Real 16 GB M2 Pro Speed |
|---|---|---:|---:|---:|---:|---:|---|
| Full BF16 (`meta-models/Muse-Glimmer-1.5-30B`) | BF16 (56 GB) | 308/320 | 319/400 | 245/250 | **872 (89.9%)** | 100.0% | N/A (56 GB) |
| **`PokeBench/Muse-Glimmer-1.5-30B-oQh-V3-MLX` (V3)** | **MLX `oQh v1` (0% 2b)** | **308/320** | **313/400** | **244/250** | **865 (89.2%)** | **99.2%** | **13.9–14.0 t/s (18.8–19.6 edit), 0 OOM** |
| `oracomputing` `Ora-3.1bpw` (#7 Local LLM LB) | GGUF (10.74 GB) | 305/320 | 315/400 | 245/250 | **865 (89.2%)** | 99.2% | 8.6 t/s solo (**DFlash-2: Metal OOM**) |
| `oracomputing` `Ora-2.5bpw` (#15 Local LLM LB) | GGUF (8.88 GB) | 303/320 | 310/400 | 240/250 | 853 (87.9%) | 97.8% | 8.5 solo / 11.0–11.6 w/ 1.9 GB DFlash |
| `magnitudedev` `IQ3_XXS` | GGUF (10.51 GiB) | 290/320 | 307/400 | 246/250 | 843 (86.9%) | 96.7% | 9.6 t/s solo |
| `ISTA-DASLab` `GSQ-RCO IQ2_XS` | GGUF (10.99 GB) | 292/320 | 310/400 | 236/250 | 838 (86.4%) | 96.1% | 8.0 t/s (on M4) |
| Public `V1` (`PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX`) | MLX `oQe` (117 2b) | 257/320 | 294/400 | 228/250 | 779 (80.3%) | 89.3% | ~14.8 t/s solo |

**Paired sign-test highlights for V3 (`865/970`):**
- **vs Full 56 GB BF16 (`872/970`):** **no statistically significant drop on any benchmark** — MATH `308 vs 308 (p=1.000)`, MMLU `313 vs 319 (p=0.345)`, MBPP `244 vs 245 (p=1.000)` — closing **92.5%** of the V1→BF16 gap.
- **vs Ora 3.1bpw (`865/970`):** exact total tie (`MATH +3 p=0.629`, `MMLU -2 p=0.856`, `MBPP -1 p=1.000`) while running **+62% faster overall** and **2.2× faster on edits** on M2 Pro (where Ora 3.1bpw + DFlash-2 crashes with `kIOGPUCommandBufferCallbackErrorOutOfMemory`).
- **vs Ora 2.5bpw (`853/970`):** **+12 points** ahead across all three suites (`+5` MATH, `+3` MMLU, `+4` MBPP) AND **+20–27% faster** on M2 Pro even against Ora 2.5bpw with its 1.9 GB DFlash-2 drafter.
- **vs `magnitudedev IQ3_XXS` (`843/970`) & `ISTA GSQ-RCO IQ2_XS` (`838/970`):** **+22** (`MATH +18 p=0.002`) and **+27** (`MATH +16 p=0.007`, `MBPP +8 p=0.039`) at ~1.5–1.8× Apple Silicon speed.
- **vs Public V1 (`779/970`):** **+86 points** (`MATH +51 p=0.000`, `MMLU +19 p=0.013`, `MBPP +16/-0 p=0.000`, **−34% reasoning tokens**: `664` vs `1,002`).

### 2. Real 16 GB M2 Pro Speed, RAM & OOM Showdown (Same 6 Prompts)

Measured back-to-back on an Apple M2 Pro 16 GB (AC power, default Metal cap, zero `sudo`; note 3 background iOS Simulator processes were active on GPU during this session, so quiet-Mac V3 solo runs ~`14.8 tok/s` and edit bursts reach ~`21–25+ tok/s`):

| 16 GB M2 Pro Config | Greedy Agg | `t=1.0` Agg | `code_new` | `think` | `chat` | `edit` | Status / Footprint |
|---|---:|---:|---:|---:|---:|---:|---|
| **V3 `oQh v1` + 0-RAM ContextCopy (MLX)** | **13.9 t/s** | **14.0 t/s** | **13.3–13.7** | **13.3–14.8** | **13.0–13.3** | **18.8–19.6** | **OK (`10.32 GB` loaded, `11.4 GB` peak, 6/6 exact)** |
| V3 `oQh v1` Pure Solo (MLX) | 12.7 t/s | 12.4 t/s | 12.5–12.7 | 12.2–12.4 | 12.5–12.9 | 12.0–12.8 | OK (`10.42 GB` loaded, `11.6 GB` peak) |
| Ora `2.5bpw` + 1.9 GB DFlash-2 (`llama.cpp`) | 11.6 t/s | 11.0 t/s | 10.0–12.0 | 10.1–13.3 | 9.1–9.5 | 16.8–17.4 | OK (tight, mean draft len 2.4–3.5) |
| Ora `3.1bpw` + 1.9 GB DFlash-2 (`llama.cpp`) | **OOM** | **OOM** | — | — | — | — | **Metal OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`)** |
| Ora `3.1bpw` Solo (`llama.cpp`, CPU embed) | 8.6 t/s | 8.6 t/s | 8.6 | 8.6 | 8.6 | 8.5 | OK |
| Ora `2.5bpw` Solo (`llama.cpp`, CPU embed) | 8.5 t/s | 8.5 t/s | 8.5 | 8.5 | 8.5 | 8.5 | OK |

### 3. Real 16 GB M2 Pro End-to-End Quality & Multi-Turn Verification

- **4K Multi-Turn Chat (`G15_TAIL=1`, paged SSD KV):** Turn 1 (3,996 tok, cold) `52.15 s` → Turn 2 (4,017 tok, **3,994 cached**) **`1.17 s`** → Turn 3 (4,073 tok, **4,015 cached**) **`1.58 s`**.
- **120-Question Mac MATH Level 4–5 (`jobs2m.jsonl`, `t=1.0`, `ContextCopy=ON`):** **`115/120` (95.8%)**, **0 cut-offs**, **0 OOM** (`phys_max = 11.4 GB`), **45.2 s/Q** (fastest zero-2-bit build on Mac — vs `oQe-10.8G` `47.8 s/Q` and `IQ3_XXS` `59.0 s/Q`, beating Public V1 `110/120` by +5).
- **30-Question Mac BFCL Tool Calling:** **`28/30` (93.3%)** (matching V1's `28/30`, avg 239 tok / 27.6 s).

---

## Quick Start (Base 16 GB Apple Silicon Mac)

### 1. Install `oMLX v0.8.10.dev1` + `mlx 0.33.0+` (Zero `sudo`)

```bash
brew install uv
./setup-omlx.sh
```

*(Alternatively, install the `oMLX-0.8.10.dev1` `.dmg` into `/Applications/oMLX.app` — `./serve.sh` auto-detects both.)*

### 2. Download V3 Weights (`10.67 GiB` on disk, `10.32 GB` loaded)

```bash
mkdir -p ~/llm/muse-glimmer-1.5-30b/mlx
uvx --from huggingface_hub hf download PokeBench/Muse-Glimmer-1.5-30B-oQh-V3-MLX \
  --local-dir ~/llm/muse-glimmer-1.5-30b/mlx/Muse-Glimmer-1.5-30B-oQh-V3-MLX
```

### 3. Run [`serve.sh`](serve.sh)

```bash
./serve.sh                  # V3 Default: oQh v1 (0% 2-bit, 865/970) + 0-RAM ContextCopy + disk embed + SSD KV cache (14-20 t/s, 1.17s 4K follow-ups)
./serve.sh --solo-v3        # V3 Pure Solo: oQh v1 without ContextCopy
./serve.sh --dflash-v1      # Legacy V1 Fast: oQe-9.2G-MLX (2-bit) + DFlash-2 Mix2
./serve.sh --max-quality    # 32K GGUF: llama.cpp + Ora 3.1bpw / magnitudedev IQ3_XXS (8.6-9.6 t/s, 32K hybrid KV)
```

Verify the server with any OpenAI-compatible client at `http://127.0.0.1:8099/v1` (recommended sampling: `temperature=1.0, top_p=0.95, top_k=64`, `chat_template_kwargs: {"reasoning_effort": "low"}`).

### Reproducing V3 Quantization from BF16

On a single 24 GB CUDA GPU (flat ~14.7 GiB VRAM, streams BF16 teacher layer-by-layer):

```bash
python3 quant/oqh_build.py \
  --preset zero2_d4_wide \
  --teacher /path/to/Muse-Glimmer-1.5-30B \
  --calib /path/to/calib.pt \
  --out ./Muse-Glimmer-1.5-30B-oQh-V3-MLX
```

#### Using with Claude Code

When pointing Claude Code at a local server endpoint, disable the per-turn attribution header so it doesn't invalidate your KV prefix cache on every message:

```bash
CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

---

## License & Attribution

- Scripts, quantizer code (`quant/oqh_build.py`, `quant/oqh_core.py`), disk embedding offload (`embed_disk_patch.py`), and `ContextCopyOnlyDrafter` (`context_copy_drafter.py`) in this repository are MIT licensed.
- Model weights follow Meta's upstream Apache 2.0 license and usage policy ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)).
