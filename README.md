# Muse-Glimmer-1.5-30B at 22–34 t/s on a Base 16 GB Mac (Zero `sudo`, Zero OOM)

![Muse-Glimmer-1.5-30B M2 Pro 16 GB Benchmark Card](assets/benchmark-card.png)

Reproducible recipe, custom imatrix-weighted MLX quantizer (`oQe`), bit-exact Meta QAT MLX DFlash-2 drafter converter, and benchmark harness for running **Meta's Muse-Glimmer-1.5-30B** (`27.85B` dense text backbone, Apache 2.0) at **22.1 t/s sustained Python code**, **27.4–29.7 t/s math & reasoning**, and **34.0 t/s tool calls** (plus **80.1 t/s 5K cold prefill**) on a base **Apple M2 Pro 16 GB** (`12,124 MiB` default Metal working-set cap, zero `sudo`, no `iogpu.wired_limit_mb` sysctl hacks, `OOM=False`).

Out of the box, Meta's official `INT4-Q4_K` GGUF (`15.69 GB`) spills into swap (`+887 MiB`) and crawls at **`0.08 t/s`** on a 16 GB Mac, and even third-party `UD-IQ2_XXS` GGUFs (`10.74 GB`) cannot fit alongside Meta's `1.88 GB` DFlash-2 drafter inside macOS's `12,124 MiB` Metal cap. This recipe unlocks **425× faster decode** (and **2.3×–3.5× faster than `llama.cpp` IQ quants**) by combining five new pieces:

1. **Custom C++ OpenMP `oQe` imatrix-weighted least-squares MLX quantizer** ([`quant/oqe_wls.cpp`](quant/oqe_wls.cpp) + [`quant/build_oqe_mlx.py`](quant/build_oqe_mlx.py)) calibrated with a full **417-tensor, 24-chunk `Q8_0` imatrix** (`-11%` to `-17%` lower RMSE than stock MLX RTN on 2/3-bit, normalized by exact signal energy `sum(imp * w^2)` so `ffn_down` and `attn_gate` keep 3-bit precision while vision weights are cleanly stripped).
2. **Bit-exact Meta QAT → MLX DFlash-2 `Mix2` drafter (`1.11 GiB` / `1,134 MiB`)** ([`quant/convert_dflash_mix2_mlx.py`](quant/convert_dflash_mix2_mlx.py)): maps Meta's `fractional_q4` QAT `fc` + all 20 `self_attn` projections bit-for-bit (`RMSE = 2.1e-5`) into MLX 4-bit `gs=128`, compresses the 15 drafter MLPs to `oQe` 2-bit `gs=64` (`-650 MiB` vs Meta GGUF), and keeps BF16 candidate-selector codebooks so `oMLX`'s single-launch fused Metal selector stays active.
3. **Why `oMLX` beats `llama.cpp` by ~2× on M2 Pro 16 GB:** `llama.cpp`'s sub-4-bit IQ formats (`IQ2_S`/`IQ3_XXS`) are LUT/ALU-bound at `75–100 GB/s` (`8.0–9.6 t/s` solo, `199–252 ms` per `B=8` verify), whereas native MLX affine 2/3/4-bit streams at **`155–177 GB/s`** (`14.6–14.9 t/s` solo, `137–156 ms` per `B=8` verify).
4. **M2 Pro (`applegpu_g14`) `oMLX` launcher patch** ([`omlx_serve_m2.py`](omlx_serve_m2.py)): bypasses `oMLX`'s M3-Ultra `verify_qmm` kernel (which was **+37% slower** on 16-core M2 Pro `gs=128` `B=8`) and sets `_KEPT_REQUESTS = 0` so idle drafter contexts don't hoard `~300 MB` on 16 GB UMA.
5. **Two zero-2-bit max-quality options** when every bit of perplexity matters: **`G15-Cook-10.7G.gguf`** (`0.1003 KLD`, **`87.2%` top-1 agreement vs `Q8_0`**, `1,092 MiB` Metal free, full **32K hybrid Q4_1/F16 SWA KV** at `9.6 t/s`) and **`oQe-10.8G-MLX`** (**`8.40` WikiText-2 PPL** vs `Q8_0` `7.77`, zero 2-bit tensors).

---

## Hardware & Software Tested

- **Machine:** Apple M2 Pro 14" MacBook Pro, 16 GB unified memory (`200 GB/s` bandwidth, 16-core `applegpu_g14`, `12,124 MiB` default Metal cap, `iogpu.wired_limit_mb = 0`, AC power, `lowpowermode 0`)
- **OS:** macOS 26.5.2
- **Fast MLX Runtime:** [`oMLX v0.8.7`](https://github.com/jundot/omlx/releases/tag/v0.8.7) (`mlx 0.32.5`, `mlx-vlm 0.8.1`, isolated `uv` Python 3.12 venv via [`setup-omlx.sh`](setup-omlx.sh))
- **Zero-2-Bit GGUF Runtime:** `llama.cpp` `master` (`a4e65a8`, includes `#35153` Muse Glimmer 1.5 + `#34202` shared compute buffers) + [`PR #35154`](https://github.com/ggml-org/llama.cpp/pull/35154) (`--cache-type-k-swa f16 --cache-type-v-swa f16` hybrid KV, built via [`build-llamacpp.sh`](build-llamacpp.sh))

---

## Measured Benchmarks (Apple M2 Pro 16 GB, AC Power)

### 1. Sustained Real-World Quality & Speed Suite ([`quant/eval_quality.py`](quant/eval_quality.py), `oMLX` + `oQe-9.2G-MLX` + `dflash-Meta-QAT-MLX-Mix2`, Greedy)

All server decode speeds are exact `oMLX` `MTP`/`Chat completion` server metrics (`11.02 GB` loaded, `block=8`, `verify_mode=dflash`, `OOM=False`):

| Task | Tokens | Server Decode `t/s` | Draft Acc | `tok / cycle` | DFlash Overhead | Functional Result |
|---|---:|---:|---:|---:|---:|---|
| **OpenAI Tool Calling (`query_metrics`)** | 132 | **34.0 t/s** | **93.2%** | **6.33** | 112 ms / 3.7s | **PASS** (`checkout-api`, `prod`, `45`, `99.0`) |
| **Sustained CoT Reasoning (Water-Jug)** | 3,072 | **29.7 t/s** | **88.7%** | **5.49** | 592 ms / 102.5s | *hit `max_tokens=3072` mid-thought* |
| **Exact Math (Divisor Count & Sum)** | 532 | **27.4 t/s** | **85.7%** | **4.85** | 113 ms / 19.2s | **PASS** (`COUNT=60, SUM=38440`) |
| **Executable Python (`AsyncLRUTTLCache`)** | 2,929 | **22.1 t/s** | **79.5%** | **4.06** | 280 ms / 131.6s | **PASS** (`Ran 3 tests in 0.145s — OK`) |

> **Hardware physics note (why M2 Pro tops out around 34 t/s on 27.85B dense):** With `200 GB/s` memory bandwidth and `9.94 GB` of weights per verification step, a theoretical 100%-bandwidth `B=8` pass takes ~`156 ms` (`51.1 t/s` absolute ceiling if 8/8 tokens accepted every single cycle). Reaching **22.1–34.0 t/s** on a base 16 GB M2 Pro approaches Meta's published **37.8 t/s on an M4 Max (`546 GB/s`, 2.73× more bandwidth)**.

### 2. Standardized 256-Token + 5K Cold Prefill Suite ([`bench_omlx.py`](bench_omlx.py) & [`bench_llamacpp.py`](bench_llamacpp.py))

Identical prompts (`CODE` 203t→256t, `THINK` 203t→256t, `5K` cold prefill 4,562t→192t, no prompt caching, `OOM=False` unless noted):

| Recipe / Backend | Disk / GPU | KV Cache | Sampling | Swap Δ | Code `tg` | Think `tg` | 5K `pp` / `tg` | Draft Acc |
|---|---|---|---|---:|---:|---:|---:|---|
| Meta Official `INT4-Q4_K.gguf` (`llama.cpp`) | 15.69 GB | 32K hybrid | greedy | +887 MiB | **0.08 t/s** | — | — | — |
| `G15-CookV3-10.0G.gguf` solo (`llama.cpp`) | 9.94 / 9.45 GiB | 32K hybrid (218 MiB) | greedy | **+0.0 MiB** | 8.0 t/s | 7.9 t/s | 72.7 / 7.6 t/s | — |
| `G15-CookV3-10.0G` + `dflash-Slim-Q40` (`llama.cpp`) | 11.40 / 10.90 GiB | 32K hybrid (218 MiB) | greedy | **+0.0 MiB** | 11.3 t/s | 12.5 t/s | 71.6 / 7.9 t/s | 31.5% / 36.4% / 21.3% |
| **`G15-Cook-10.7G.gguf` Zero-2-Bit (`llama.cpp`)** | **10.69 / 9.98 GiB** | **32K hybrid (218 MiB)** | greedy | **+0.0 MiB** | **9.6 t/s** | **9.6 t/s** | **73.6 / 9.2 t/s** | — *(1,092 MiB free)* |
| `oQe-10.8G-MLX` Zero-2-Bit solo (`oMLX`) | 10.94 GiB | `affine4` | greedy | **+0.0 MiB** | 9.8 t/s | 9.8 t/s | *cap @1,280t* | — *(PPL 8.40)* |
| `oQe-9.2G-MLX` solo (`oMLX`) | 9.26 GiB | `affine4` | greedy | **+0.0 MiB** | 14.6 t/s | 14.9 t/s | 80.2 / 14.5 t/s | — |
| **`oQe-9.2G-MLX` + `Mix2` DFlash-2 (`oMLX`)** | **10.37 GiB (11.02 GB)** | **`affine4`** | **greedy** | +3.9 MiB | **19.2 t/s** | **19.0 t/s** | **80.1 / 14.5 t/s** | **72.5% / 71.8% / 65.6%** |
| **`oQe-9.2G-MLX` + `Mix2` DFlash-2 (`oMLX`)** | **10.37 GiB (11.08 GB)** | **`affine4`** | **Meta `t=1.0`** | +1.0 MiB | **15.1 t/s** | **19.8 t/s** | **80.1 / 10.7 t/s** | **62.9% / 72.5% / 53.2%** |

*(Meta recommended sampling: `temperature=1.0, top_p=0.95, top_k=64`. Note that short 256-token `CODE` stays mostly inside `<|thought|>`; once full code generation runs, sustained `CODE_EXEC` hits **22.1 t/s**.)*

### 3. Exact Quality Metrics (WikiText-2, 16×512 = 8,192 Tokens vs `Q8_0` Ground Truth)

| Model | Format | Size (GiB) | 2-Bit Tensors | WikiText-2 PPL | Mean KLD vs `Q8_0` | Top-1 Match vs `Q8_0` |
|---|---|---:|---:|---:|---:|---:|
| `Muse-Glimmer-1.5-30B-Q8_0.gguf` (Ground Truth) | GGUF `Q8_0` | 28.00 | 0 | **7.768** | 0.0000 | 100.00% |
| `G15-Cook-11.5G.gguf` (Zero-2-Bit Max, 24 GB+ Mac) | GGUF `IQ3+` | 11.44 | **0** | **8.263** | **0.0746** | **89.00%** |
| **`Muse-Glimmer-1.5-30B-oQe-10.8G-MLX`** | **MLX `oQe` 3/4/8b** | **10.94** | **0** | **8.401** | — | — *(3/3 core eval PASS)* |
| **`G15-Cook-10.7G.gguf`** (`9.98 GiB` GPU w/ CPU embd) | **GGUF `IQ3+`** | **10.69** | **0** | **8.481** | **0.1003** | **87.23%** |
| `G15-CookV3-10.0G.gguf` | GGUF `IQ2_S/IQ3` | 9.94 | 48% | 8.649 | 0.1475 | 85.34% |
| **`Muse-Glimmer-1.5-30B-oQe-9.2G-MLX`** *(Default)* | **MLX `oQe` 2/3/4/8b** | **9.26** | 117 / 418 | **9.811** | — | — *(3/3 core eval PASS)* |
| *Abandoned V2 (`attn_gate`/`q_proj` at 2-bit `gs=64`)* | *MLX* | *9.20* | *212 / 418* | *10.314* | — | — |

---

## Exact Memory Breakdown (Default Fast Preset on 16 GB Mac)

```text
Apple M2 Pro 16 GB — Default macOS Metal Cap: 12,124 MiB (12.71 GB)
  Target: Muse-Glimmer-1.5-30B-oQe-9.2G-MLX (text-only, vision stripped) :  9,477 MiB (9.26 GiB)
    - 107x 8-bit (k_proj, v_proj, 3 outlier o_proj)
    -  13x 4-bit (embed_tokens, lm_head, 10 sensitive o_proj, 2 outlier up_proj)
    - 181x 3-bit gs=128 (46/52 ffn_down, 43/52 attn_gate, all 52 q_proj, 39 o_proj)
    - 111x 2-bit gs=128 + 6x 2-bit gs=64 (least-sensitive ffn_gate/ffn_up/6 ffn_down)
  Drafter: dflash-Meta-QAT-MLX-Mix2 (fused BF16 candidate selector)      :  1,134 MiB (1.11 GiB)
    - Bit-exact Meta QAT 4-bit gs=128: fc + all 20 self_attn projections
    - oQe 4-bit gs=128: 10 conv.kernel_projection + hidden_projection
    - oQe 2-bit gs=64: 15 drafter MLP projections
  KV Cache (13 global + 39 rotating SWA@2048, affine4) + draft window 512:   ~410 MiB
  Total oMLX Loaded Footprint (measured actual)                          : 11.02 GB (10.26 GiB)
  Prefill Peak (4,562 tokens, chunked 128-token steps)                   : 11.63 GB (OOM=False)
```

---

## Five Gotchas on 16 GB Apple Silicon

1. **The `block_size = 8` vs `block_size = 9` Metal Tile Cliff (`+63%` Latency Jump).**
   Stock MLX `quantized_matmul` processes 8 rows per simdgroup tile. On M2 Pro `applegpu_g14`, verifying `B=8` tokens takes **`156.6 ms`** (`51.1 t/s` ceiling), while `B=9` jumps to **`255.2 ms` (+63% slower)**! Always lock `"dflash_block_size": 8` and `"dflash_verify_mode": "dflash"` in `"version": 4` `model_settings.json`.

2. **Disable `oMLX`'s M3-Ultra `verify_qmm` Patch on 16-Core M2 Pro ([`omlx_serve_m2.py`](omlx_serve_m2.py)).**
   `oMLX v0.8.7`'s custom `qwen35_verify_qmm` routes `B=7,8` on `gs=128` into `mma` (`214.6 ms`, **+37% slower** than stock MLX `156.6 ms` on M2 Pro), and its `sg8` kernel on `gs=64` was `0.68×–0.94×` slower than stock MLX for 2/3-bit. Neutralizing `apply_verify_qmm_patch` in [`omlx_serve_m2.py`](omlx_serve_m2.py) cut verify latency from `241 ms → 174 ms/cycle` and jumped short `CODE` decode from **`11.3 → 19.2 t/s`**.

3. **Set `omlx.speculative.dflash.drafter._KEPT_REQUESTS = 0` on 16 GB UMA.**
   By default `_KEPT_REQUESTS = 32` keeps `~300 MB` of finished request drafter contexts resident across turns, causing `oMLX`'s `12.06 GB` prefill guard to reject subsequent long prompts. Clearing it in [`omlx_serve_m2.py`](omlx_serve_m2.py) + `"dflash_draft_window_size": 512` + `dflash-Meta-QAT-MLX-Mix2` (`1.11 GiB`) unlocked full **4,562-token 5K cold prefill at `80.1 t/s`** with `OOM=False`.

4. **Never pass `--memory-guard off` when expecting chunked prefill.**
   Passing `--memory-guard off` silently sets `memory.prefill_memory_guard = False`, sending unchunked 4.5K-token prefills straight into a hard Metal OOM. Instead keep `"prefill_memory_guard": true`, `"chunked_prefill": true`, `"memory_guard_tier": "custom"`, `"memory_guard_custom_ceiling_gb": 13.5`, and `"prefill_min_chunk_tokens": 32` (already handled automatically by [`serve.sh`](serve.sh)).

5. **Why Zero-2-Bit Long-Context Uses `llama.cpp` (`-ot "token_embd.weight=CPU"`) on 16 GB Macs.**
   MLX keeps `embed_tokens` (`506 MiB` at 4-bit) resident on Metal GPU, pushing zero-2-bit `oQe-10.8G-MLX` to `11.16 GB` loaded — which achieves an outstanding **`8.40` WikiText-2 PPL**, but leaves only `~600 MiB` below the Metal prefill guard (tripping at `1,280` tokens on 16 GB; ideal on 24 GB+ Macs). In `llama.cpp`, `-ot "token_embd.weight=CPU"` parks the `710 MiB` embedding table in regular RAM at zero decode penalty, leaving **`1,092 MiB` Metal free** for full **32K context (`218 MiB` hybrid Q4_1/F16 SWA KV)** and **5K+ prefill** at the exact same `9.6 t/s` speed.

---

## Quick Start

### 1. Install `oMLX v0.8.7` (Isolated Venv, Zero `sudo`)

```bash
brew install uv
./setup-omlx.sh
```

*(Optional, for the zero-2-bit 32K GGUF preset: `brew install cmake ninja && ./build-llamacpp.sh`.)*

### 2. Download the Winning MLX Combo from Hugging Face (or Build from `Q8_0`)

```bash
mkdir -p ~/llm/muse-glimmer-1.5-30b/mlx
uvx --from huggingface_hub hf download PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX \
  --local-dir ~/llm/muse-glimmer-1.5-30b/mlx/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX
uvx --from huggingface_hub hf download PokeBench/Muse-Glimmer-1.5-30B-DFlash2-Mix2-MLX \
  --local-dir ~/llm/muse-glimmer-1.5-30b/mlx/dflash-Meta-QAT-MLX-Mix2
```

*(Or reproduce the quantization from scratch using `ggml-org/Muse-Glimmer-1.5-30B-GGUF` `Q8_0` + `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` via [`quant/`](quant/):)*

```bash
# Compile 16-thread OpenMP oQe least-squares MLX quantizer
g++ -O3 -march=native -fopenmp -shared -fPIC quant/oqe_wls.cpp -o quant/liboqe_wls.so

# Build fast 9.26 GiB MLX target (or add --zero-2bit for 10.94 GiB zero-2-bit MLX)
python3 quant/build_oqe_mlx.py \
  --gguf Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --imatrix glimmer15-q8-imatrix-full.gguf \
  --hf-config-dir hf-meta-config \
  --target-mib 9450 \
  --out-dir ~/llm/muse-glimmer-1.5-30b/mlx/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX

# Build bit-exact 1.11 GiB Meta QAT MLX DFlash-2 Mix2 drafter
python3 quant/convert_dflash_mix2_mlx.py \
  --src hf-meta-assistant \
  --dst ~/llm/muse-glimmer-1.5-30b/mlx/dflash-Meta-QAT-MLX-Mix2
```

### 3. Run [`serve.sh`](serve.sh)

```bash
./serve.sh                  # Default: oMLX + oQe-9.2G-MLX + DFlash-2 Mix2 (19–34 t/s, 5K+ ctx)
./serve.sh --solo-mlx       # Fast solo MLX: oQe-9.2G-MLX (14.6–14.9 t/s, 9.67 GB, +0.0 MiB swap)
./serve.sh --max-quality    # Zero-2-Bit 32K GGUF: llama.cpp + G15-Cook-10.7G.gguf (9.6 t/s, 1.1 GiB free)
./serve.sh --mlx-zero2bit   # Zero-2-Bit MLX: oQe-10.8G-MLX (PPL 8.40, 9.8 t/s; <=1K ctx on 16 GB, full on 24 GB+)
```

The server listens on `http://127.0.0.1:8099/v1` (OpenAI-compatible). Verify with:

```bash
python3 quant/eval_quality.py --url http://127.0.0.1:8099 --model Muse-Glimmer-1.5-30B-oQe-9.2G-MLX
```

---

## License

MIT for all scripts, quantizer code, and benchmark harness in this repository. Model weights and drafters follow their upstream Apache 2.0 licenses ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/collections/meta-models/muse-glimmer-15)).
