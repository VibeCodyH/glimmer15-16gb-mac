#!/bin/zsh
# Install oMLX v0.8.7 (with prebuilt Apple Silicon custom Metal kernels, native muse_glimmer,
# DFlash-2 speculative decoding, and affine4 KV cache) into an isolated uv Python 3.12 venv.
# Zero sudo, zero global Python pollution.

set -euo pipefail

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
VENV="${OMLX_VENV:-$HOME/llm/omlx-venv}"
OMLX_WHL="${OMLX_WHL:-https://github.com/jundot/omlx/releases/download/v0.8.7/omlx-0.8.7-cp312-cp312-macosx_15_0_universal2.whl}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv not found. Install via: brew install uv" >&2
  exit 1
fi

uv venv --python 3.12 --clear "$VENV"
uv pip install --python "$VENV/bin/python" "$OMLX_WHL"

"$VENV/bin/python" -c '
import mlx.core as mx, omlx, mlx_vlm
from omlx.custom_kernels.quant_matmul import fast
print(f"Installed oMLX {omlx.__version__} | MLX {mx.__version__} | mlx-vlm {mlx_vlm.__version__}")
print(f"Native Metal kernels: {fast.is_native_available()} (gs64={fast.qmm_supports_group_size(64)}, gs128={fast.qmm_supports_group_size(128)})")
'
echo "Installed to: $VENV"
