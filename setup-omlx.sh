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
# Upgrade MLX to 0.33.0 (zero-loss M2 Pro G14 Metal speedups: #4973 split SDPA, #4961 32x32 steel GEMM, #5100 affine_qmv)
uv pip install --python "$VENV/bin/python" --no-deps --upgrade mlx==0.33.0 mlx-metal==0.33.0

# Apply mlx-vlm PR #3026 (stop prepending duplicate <|begin_of_text|> BOS token on muse_glimmer prompts)
"$VENV/bin/python" -c '
import mlx_vlm.utils as u
p = u.__file__
s = open(p).read()
if "\"muse_glimmer\"" not in s and "\"gemma4_unified\"," in s:
    open(p, "w").write(s.replace("\"gemma4_unified\",", "\"gemma4_unified\",\n        \"muse_glimmer\","))
    print("Patched mlx_vlm/utils.py with PR #3026 muse_glimmer BOS fix")
'

"$VENV/bin/python" -c '
import mlx.core as mx, omlx, mlx_vlm
from omlx.custom_kernels.quant_matmul import fast
print(f"Installed oMLX {omlx.__version__} | MLX {mx.__version__} | mlx-vlm {mlx_vlm.__version__}")
print(f"Native Metal kernels: {fast.is_native_available()} (gs64={fast.qmm_supports_group_size(64)}, gs128={fast.qmm_supports_group_size(128)})")
'
echo "Installed to: $VENV"
