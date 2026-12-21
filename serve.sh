#!/bin/zsh
# Muse-Glimmer-1.5-30B (27.85B dense) on a Base 16 GB Apple M2 Pro (Zero sudo, Zero OOM)
#
# Presets:
#   ./serve.sh                  # Default: oMLX + mlx 0.33.0 + oQe-9.2G-MLX + DFlash-2 Mix2 (16.7-25+ t/s, 5K+ ctx)
#   ./serve.sh --solo-mlx       # Fast Solo MLX: oMLX + oQe-9.2G-MLX (14.4-15.0 t/s, +0.0 MiB swap)
#   ./serve.sh --mlx-zero2bit   # Zero-2-Bit MLX: oMLX + mlx 0.33.0 + CPU embed + oQe-10.8G-MLX (PPL 8.40, 15/16 qual, 13.2 t/s, full 5K+ ctx!)
#   ./serve.sh --max-quality    # Zero-2-Bit 32K GGUF: llama.cpp + magnitudedev IQ3_XXS (PPL 8.19) or G15-Cook-10.7G.gguf (9.6 t/s, 32K ctx)
#
# Environment overrides:
#   G15_HOST=127.0.0.1 G15_PORT=8099 G15_DIR=~/llm/muse-glimmer-1.5-30b OMLX_VENV=~/llm/omlx-venv

set -euo pipefail

SCRIPT_DIR="${0:A:h}"
HOST="${G15_HOST:-127.0.0.1}"
PORT="${G15_PORT:-8099}"
DIR="${G15_DIR:-$HOME/llm/muse-glimmer-1.5-30b}"
MLX_DIR="${MLX_DIR:-$DIR/mlx}"
if [ -z "${OMLX_VENV:-}" ]; then
  if [ -d "$HOME/llm/omlx-venv-v033" ]; then
    OMLX_VENV="$HOME/llm/omlx-venv-v033"
  else
    OMLX_VENV="$HOME/llm/omlx-venv"
  fi
fi
export G15_CPU_EMBED="${G15_CPU_EMBED:-1}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/llm/llama.cpp/master-glimmer15/llama-server}"

MODE="dflash"
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --solo-mlx|--solo)
      MODE="solo-mlx"
      ;;
    --max-quality|--llamacpp|--gguf)
      MODE="llamacpp"
      ;;
    --mlx-zero2bit)
      MODE="mlx-zero2bit"
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

if [ "$MODE" = "llamacpp" ]; then
  if [ -z "${G15_GGUF:-}" ] && [ -f "$DIR/community/magnitudedev/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf" ]; then
    MODEL="$DIR/community/magnitudedev/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
  else
    MODEL="${G15_GGUF:-$DIR/G15-Cook-10.7G.gguf}"
  fi
  echo "Starting llama.cpp (Zero-2-Bit Max-Quality 32K Preset): $(basename "$MODEL") on http://$HOST:$PORT"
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

PY="$OMLX_VENV/bin/python"
LAUNCHER="${OMLX_LAUNCHER:-$MLX_DIR/omlx_serve_m2.py}"
if [ ! -f "$LAUNCHER" ] && [ -f "$SCRIPT_DIR/omlx_serve_m2.py" ]; then
  LAUNCHER="$SCRIPT_DIR/omlx_serve_m2.py"
fi

BASE_PATH="${OMLX_BASE_PATH:-$DIR/omlx-home-$MODE}"
mkdir -p "$BASE_PATH"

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

if [ "$MODE" = "dflash" ]; then
  if [ -z "${G15_MLX_MODEL:-}" ] && [ -d "$MLX_DIR/Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX" ]; then
    MODEL_ID="Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX"
  else
    MODEL_ID="${G15_MLX_MODEL:-Muse-Glimmer-1.5-30B-oQe-9.2G-MLX}"
  fi
  DRAFT_PATH="${G15_MLX_DRAFT:-$MLX_DIR/dflash-Meta-QAT-MLX-Mix2}"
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
  echo "Starting oMLX (DFlash-2 Fast Preset): $MODEL_ID + $(basename "$DRAFT_PATH") on http://$HOST:$PORT"
elif [ "$MODE" = "solo-mlx" ]; then
  if [ -z "${G15_MLX_MODEL:-}" ] && [ -d "$MLX_DIR/Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX" ]; then
    MODEL_ID="Muse-Glimmer-1.5-30B-oQe-DWQ2-9.2G-MLX"
  else
    MODEL_ID="${G15_MLX_MODEL:-Muse-Glimmer-1.5-30B-oQe-9.2G-MLX}"
  fi
  cat > "$BASE_PATH/model_settings.json" << EOF
{
  "version": 4,
  "models": {
    "$MODEL_ID": {
      "turboquant_kv_enabled": true,
      "turboquant_kv_scheme": "affine4",
      "turboquant_kv_bits": 4,
      "dflash_enabled": false
    }
  }
}
EOF
  echo "Starting oMLX (Solo Fast MLX Preset): $MODEL_ID on http://$HOST:$PORT"
else
  MODEL_ID="${G15_MLX_ZERO2BIT_MODEL:-Muse-Glimmer-1.5-30B-oQe-10.8G-MLX}"
  cat > "$BASE_PATH/model_settings.json" << EOF
{
  "version": 4,
  "models": {
    "$MODEL_ID": {
      "turboquant_kv_enabled": true,
      "turboquant_kv_scheme": "affine4",
      "turboquant_kv_bits": 4,
      "dflash_enabled": false
    }
  }
}
EOF
  echo "Starting oMLX (Zero-2-Bit MLX Preset): $MODEL_ID on http://$HOST:$PORT"
fi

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
