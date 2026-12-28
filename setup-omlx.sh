#!/bin/zsh
# Install oMLX v0.8.10.dev1 (with native oQh v1 Hadamard Metal kernels, muse_glimmer support,
# ContextCopy MTP, and paged SSD KV cache) + mlx 0.33.0 into an isolated uv Python 3.12 venv.
# Zero sudo, zero global Python pollution.

set -euo pipefail

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
VENV="${OMLX_VENV:-$HOME/llm/omlx-venv}"
OMLX_WHL="${OMLX_WHL:-https://github.com/jundot/omlx/releases/download/v0.8.10.dev1/omlx-0.8.10.dev1-cp312-cp312-macosx_15_0_universal2.whl}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv not found. Install via: brew install uv" >&2
  exit 1
fi

uv venv --python 3.12 --clear "$VENV"
uv pip install --python "$VENV/bin/python" "$OMLX_WHL"
# Ensure MLX 0.33.0+ (zero-loss M1/M2 Metal speedups: split SDPA, 32x32 steel GEMM, affine_qmv)
uv pip install --python "$VENV/bin/python" --no-deps --upgrade "mlx>=0.33.0" "mlx-metal>=0.33.0"

# Apply mlx-vlm PR #3026 if not already upstream (avoid duplicate <|begin_of_text|> BOS on muse_glimmer)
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
from omlx.oqh.modules import OQH_MODULES
print(f"Installed oMLX {omlx.__version__} | MLX {mx.__version__} | mlx-vlm {mlx_vlm.__version__}")
print(f"Native oQh v1 modules available: {len(OQH_MODULES)} classes")
'
echo "Installed to: $VENV"
