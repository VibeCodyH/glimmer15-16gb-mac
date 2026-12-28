#!/bin/zsh
# Muse-Glimmer-1.5-30B (27.85B dense) on a Base 16 GB Apple Silicon Mac (Zero sudo, Zero OOM)
#
# Presets:
#   ./serve.sh                  # V3 Default: oQh v1 (0% 2-bit, 865/970 = 99.2% BF16) + 0-RAM ContextCopy + SSD KV cache (14-20 t/s, 1.17s 4K follow-ups)
#   ./serve.sh --solo-v3        # V3 Pure Solo: oQh v1 without ContextCopy (12.4-14.8 t/s, 0 OOM)
#   ./serve.sh --dflash-v1      # V1 Legacy Fast: oQe-9.2G-MLX (2-bit) + DFlash-2 Mix2 (19-34 t/s)
#   ./serve.sh --max-quality    # 32K GGUF: llama.cpp + Ora 3.1bpw / IQ3_XXS (8.6-9.6 t/s, 32K hybrid KV)
#
# Environment overrides:
#   G15_HOST=127.0.0.1 G15_PORT=8099 G15_DIR=~/llm/muse-glimmer-1.5-30b OMLX_PY=...

set -euo pipefail

SCRIPT_DIR="${0:A:h}"
HOST="${G15_HOST:-127.0.0.1}"
PORT="${G15_PORT:-8099}"
DIR="${G15_DIR:-$HOME/llm/muse-glimmer-1.5-30b}"
MLX_DIR="${MLX_DIR:-$DIR/mlx}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/llm/llama.cpp/master-glimmer15/llama-server}"

# Auto-detect oMLX 0.8.10+ Python (venv from setup-omlx.sh OR bundled oMLX.app)
if [ -n "${OMLX_PY:-}" ]; then
  PY="$OMLX_PY"
elif [ -n "${OMLX_VENV:-}" ] && [ -x "$OMLX_VENV/bin/python" ]; then
  PY="$OMLX_VENV/bin/python"
elif [ -x "$HOME/llm/omlx-venv/bin/python" ]; then
  PY="$HOME/llm/omlx-venv/bin/python"
elif [ -x "$HOME/llm/omlx-0810/oMLX.app/Contents/MacOS/omlx-cluster-python" ]; then
  PY="$HOME/llm/omlx-0810/oMLX.app/Contents/MacOS/omlx-cluster-python"
elif [ -x "/Applications/oMLX.app/Contents/MacOS/omlx-cluster-python" ]; then
  PY="/Applications/oMLX.app/Contents/MacOS/omlx-cluster-python"
else
  PY="$HOME/llm/omlx-venv/bin/python"
fi

MODE="v3"
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --v3|--oqh)
      MODE="v3"
      ;;
    --solo-v3|--solo|--solo-mlx)
      MODE="solo-v3"
      ;;
    --dflash-v1|--dflash|--v1)
      MODE="dflash-v1"
      ;;
    --max-quality|--llamacpp|--gguf)
      MODE="llamacpp"
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

if [ "$MODE" = "llamacpp" ]; then
  if [ -n "${G15_GGUF:-}" ]; then
    MODEL="$G15_GGUF"
  elif [ -f "$DIR/community/oracomputing/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf" ]; then
    MODEL="$DIR/community/oracomputing/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf"
  elif [ -f "$DIR/community/magnitudedev/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf" ]; then
    MODEL="$DIR/community/magnitudedev/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
  else
    MODEL="$DIR/G15-Cook-10.7G.gguf"
  fi
  echo "Starting llama.cpp (Zero-2-Bit 32K GGUF Preset): $(basename "$MODEL") on http://$HOST:$PORT"
  exec "$LLAMA_BIN" \
    -m "$MODEL" \
    --alias muse-glimmer-1.5-30b \
    --load-mode mmap \
    --cache-ram 0 \
    -fa on \
    --fit off \
    -ngl 999 \
    -ot "token_embd.weight=CPU" \
    -c 32768 \
    -ctk q4_1 -ctv q4_1 \
    --cache-type-k-swa f16 --cache-type-v-swa f16 \
    -b 512 -ub 256 -np 1 --jinja \
    --temp 1.0 --top-p 0.95 --top-k 64 \
    --host "$HOST" --port "$PORT" \
    "${EXTRA_ARGS[@]}"
fi

BASE_PATH="${OMLX_BASE_PATH:-$DIR/omlx-home-$MODE}"
mkdir -p "$BASE_PATH"

if [ "$MODE" = "v3" ] || [ "$MODE" = "solo-v3" ]; then
  MODEL_ID="${G15_V3_MODEL:-Muse-Glimmer-1.5-30B-oQh-V3-MLX}"
  LAUNCHER="${OMLX_LAUNCHER:-$SCRIPT_DIR/omlx_serve_v3.py}"
  export G15_DISK_EMBED="${G15_DISK_EMBED:-1}"
  export G15_TAIL="${G15_TAIL:-1}"
  export G15_KEPT="${G15_KEPT:-1}"
  if [ "$MODE" = "v3" ]; then
    export G15_CONTEXT_COPY="${G15_CONTEXT_COPY:-1}"
  else
    export G15_CONTEXT_COPY="0"
  fi

  cat > "$BASE_PATH/settings.json" << 'EOF'
{
  "scheduler": {
    "max_concurrent_requests": 1,
    "chunked_prefill": true
  },
  "memory": {
    "prefill_memory_guard": true,
    "memory_guard_tier": "custom",
    "memory_guard_custom_ceiling_gb": 13.5,
    "prefill_safe_zone_ratio": 0.75,
    "prefill_min_chunk_tokens": 32
  },
  "cache": {
    "enabled": true
  }
}
EOF
  cat > "$BASE_PATH/model_settings.json" << EOF
{
  "version": 4,
  "models": {
    "$MODEL_ID": {
      "turboquant_kv_enabled": false,
      "dflash_enabled": false
    }
  }
}
EOF
  echo "Starting oMLX V3 ($MODE, ContextCopy=$G15_CONTEXT_COPY, DiskEmbed=$G15_DISK_EMBED): $MODEL_ID on http://$HOST:$PORT"
  exec "$PY" "$LAUNCHER" serve \
    --model-dir "$MLX_DIR" \
    --base-path "$BASE_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --headless \
    --no-hf-cache \
    --max-concurrent-requests 1 \
    --paged-ssd-cache-dir "$BASE_PATH/kv" \
    --paged-ssd-cache-max-size "${G15_KV_CACHE_SIZE:-4GB}" \
    --hot-cache-max-size 0 \
    --log-level info \
    "${EXTRA_ARGS[@]}"
fi

# Legacy V1 DFlash-2 Preset (oQe-9.2G-MLX + DFlash2-Mix2)
LAUNCHER="${OMLX_LAUNCHER:-$SCRIPT_DIR/omlx_serve_m2.py}"
export G15_CPU_EMBED="${G15_CPU_EMBED:-1}"
MODEL_ID="${G15_MLX_MODEL:-Muse-Glimmer-1.5-30B-oQe-9.2G-MLX}"
DRAFT_PATH="${G15_MLX_DRAFT:-$MLX_DIR/dflash-Meta-QAT-MLX-Mix2}"

cat > "$BASE_PATH/settings.json" << 'EOF'
{
  "scheduler": {
    "max_concurrent_requests": 1,
    "chunked_prefill": true
  },
  "memory": {
    "prefill_memory_guard": true,
    "memory_guard_tier": "custom",
    "memory_guard_custom_ceiling_gb": 13.5,
    "prefill_safe_zone_ratio": 0.75,
    "prefill_min_chunk_tokens": 32
  },
  "cache": {
    "enabled": false
  }
}
EOF
cat > "$BASE_PATH/model_settings.json" << EOF
{
  "version": 4,
  "models": {
    "$MODEL_ID": {
      "turboquant_kv_enabled": true,
      "turboquant_kv_scheme": "affine4",
      "turboquant_kv_bits": 4,
      "dflash_enabled": true,
      "dflash_draft_model": "$DRAFT_PATH",
      "dflash_draft_quant_enabled": false,
      "dflash_block_size": 8,
      "dflash_verify_mode": "dflash",
      "dflash_draft_window_size": 512
    }
  }
}
EOF
echo "Starting oMLX V1 Legacy DFlash-2 Preset: $MODEL_ID + $(basename "$DRAFT_PATH") on http://$HOST:$PORT"
exec "$PY" "$LAUNCHER" serve \
  --model-dir "$MLX_DIR" \
  --base-path "$BASE_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --headless \
  --no-hf-cache \
  --no-cache \
  --max-concurrent-requests 1 \
  --log-level info \
  "${EXTRA_ARGS[@]}"
