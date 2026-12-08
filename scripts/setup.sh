#!/usr/bin/env bash
# End-to-end builder & model downloader for Qwen4-35B-A3B on Steam Deck OLED (16 GB UMA, RADV Vulkan).
# Clones llama.cpp at the tested commit, applies the Qwen4/DFlash2/Vulkan patch,
# compiles with -DGGML_VULKAN=ON -DGGML_NATIVE=ON, downloads UD-IQ2_XXS, and quantizes DFlash2 to Q4_K_M.
#
# Environment overrides:
#   LLAMA_DIR   (default: $HOME/llama.cpp)
#   MODEL_DIR   (default: $HOME/models/Qwen4-35B-A3B)
#   QUANT       (default: UD-IQ2_XXS; fits 16 GB Steam Deck UMA with 4.4+ GiB RAM headroom)
#   SKIP_BUILD  (default: 0)
#   SKIP_MODELS (default: 0)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_FILE="$REPO_ROOT/patches/llama.cpp-6606b17-qwen4-dflash2-vulkan.patch"
LLAMA_COMMIT="6606b17dd38199a6320ea788536ab14007ebe60c"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B}"
QUANT="${QUANT:-UD-IQ2_XXS}"
JOBS="${JOBS:-6}"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  for cmd in git cmake ninja glslc; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "ERROR: Missing build dependency '$cmd'." >&2
      echo "On Arch / CachyOS / SteamOS (writable): sudo pacman -S --needed cmake ninja shaderc spirv-headers vulkan-headers" >&2
      exit 1
    fi
  done

  echo "==> Preparing llama.cpp at commit ${LLAMA_COMMIT:0:9} in $LLAMA_DIR"
  if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" fetch --depth=1 origin "$LLAMA_COMMIT"
  git -C "$LLAMA_DIR" checkout -f "$LLAMA_COMMIT"

  if git -C "$LLAMA_DIR" apply --check "$PATCH_FILE" 2>/dev/null; then
    echo "==> Applying patch: $(basename "$PATCH_FILE")"
    git -C "$LLAMA_DIR" apply "$PATCH_FILE"
  elif git -C "$LLAMA_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "==> Patch already applied"
  else
    echo "ERROR: Patch failed to apply cleanly to $LLAMA_DIR (expected clean checkout of ${LLAMA_COMMIT:0:9})" >&2
    exit 1
  fi

  echo "==> Building llama-server, llama-quantize, llama-bench (Vulkan + native Zen 2 AVX2)"
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_CUDA=OFF \
    -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "$LLAMA_DIR/build" --target llama-server llama-quantize llama-bench -j "$JOBS"
fi

if [[ "${SKIP_MODELS:-0}" != "1" ]]; then
  mkdir -p "$MODEL_DIR/$QUANT" "$MODEL_DIR/dflash2"

  dl() {
    local url=$1 out=$2
    echo "==> Downloading $(basename "$out")"
    curl -fL -C - --retry 5 --retry-delay 3 -o "$out" "$url"
  }

  BASE_URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/$QUANT"
  dl "$BASE_URL/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf" \
     "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
  dl "$BASE_URL/Qwen4-35B-A3B-${QUANT}-00002-of-00002.gguf" \
     "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-${QUANT}-00002-of-00002.gguf"

  DFLASH_Q8="$MODEL_DIR/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
  DFLASH_Q4="$MODEL_DIR/dflash2/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf"
  if [[ ! -f "$DFLASH_Q4" ]]; then
    dl "https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q8_0.gguf" \
       "$DFLASH_Q8"
    echo "==> Quantizing DFlash2 Q8_0 -> Q4_K_M (401 MiB -> 219 MiB)"
    "$LLAMA_DIR/build/bin/llama-quantize" --allow-requantize "$DFLASH_Q8" "$DFLASH_Q4" Q4_K_M "$JOBS"
    rm -f "$DFLASH_Q8"
  fi
fi

echo ""
echo "Done! Start the server manually with:"
echo "  $REPO_ROOT/scripts/qwen4-server.sh"
echo ""
echo "Or install the on-demand cold-start + 15m idle auto-stop systemd service with:"
echo "  $REPO_ROOT/systemd/install-systemd.sh"
