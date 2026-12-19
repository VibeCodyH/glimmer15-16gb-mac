#!/bin/zsh
# Build llama.cpp master (with #35153 Muse Glimmer 1.5, #34202 shared draft compute buffers,
# and #33695 DFlash-2) + PR #35154 (--cache-type-k-swa / --cache-type-v-swa hybrid SWA KV)
# with Metal on Apple Silicon.
#
# Requires: Xcode Command Line Tools, cmake, ninja (brew install cmake ninja)

set -euo pipefail

SRC_DIR="${LLAMA_SRC:-$HOME/llm/src/llama.cpp}"
OUT_DIR="${LLAMA_OUT:-$HOME/llm/llama.cpp/master-glimmer15}"

mkdir -p "$(dirname "$SRC_DIR")" "$OUT_DIR"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone --depth=50 https://github.com/ggml-org/llama.cpp.git "$SRC_DIR"
else
  git -C "$SRC_DIR" fetch origin master --depth=50
fi

cd "$SRC_DIR"
git checkout -B glimmer15-cook origin/master

# Apply PR #35154 (hybrid SWA KV cache types: Q4_1 global + F16 SWA = 218 MiB for 32K) if not yet merged
if ! git grep -q "cache-type-k-swa" common/arg.cpp 2>/dev/null; then
  curl -fL "https://github.com/ggml-org/llama.cpp/pull/35154.diff" -o /tmp/pr35154.diff
  git apply /tmp/pr35154.diff
  rm -f /tmp/pr35154.diff
fi

rm -rf build
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build build --target llama-server llama-bench llama-fit-params llama-quantize -j "$(sysctl -n hw.ncpu)"

cp -f build/bin/llama-server build/bin/llama-bench build/bin/llama-fit-params build/bin/llama-quantize build/bin/*.dylib "$OUT_DIR/"
"$OUT_DIR/llama-server" --version
echo "Installed to: $OUT_DIR"
