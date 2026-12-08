#!/usr/bin/env bash
# Qwen4-35B-A3B (unsloth UD-IQ2_XXS) on Steam Deck OLED (16 GB UMA, RDNA 2 Vulkan) via llama-server.
# Optimized for 128K coding-agent sessions with heavy prefix cache hits and zero GTT OOM.
#
# usage: qwen4-server.sh [coding|balanced|long|fast|fit] [extra llama-server args...]
#   coding   (default): 128K ctx, q4_0 KV, ub=512, dynamic ~5.5 GiB GPU MoE cache (cpu-share 0.0), DFlash2 + ngram-mod
#   balanced:            64K ctx, q4_0 KV, ub=512, dynamic ~5.8 GiB GPU MoE cache (cpu-share 0.0), DFlash2 + ngram-mod
#   long:               192K ctx, q4_0 KV, ub=256, dynamic ~4.9 GiB GPU MoE cache (cpu-share 0.0), DFlash2 + ngram-mod
#   fast:                16K ctx, q8_0 KV, ub=512, dynamic ~6.0 GiB GPU MoE cache (cpu-share 0.0), DFlash2 + ngram-mod
#   fit:                 16K ctx, q4_0 KV, ub=256, no MoE cache, MTP-1 fallback (~2.4 GiB Vulkan, safe alongside apps)
#
# Env knobs:
#   QWEN4_MOE_CACHE_MIB=<MiB>     override dynamic GPU MoE cache sizing (0 disables MoE cache)
#   QWEN4_GPU_RESERVE_MIB=650     free VRAM+GTT safety reserve in MiB (prevents RADV/amdgpu GTT thrashing)
#   LLAMA_QWEN4_DRAFT_VOCAB=32768 (default in patched binary; set 0 to disable zero-VRAM 32K draft lm_head)
# OpenAI-compatible endpoint: http://127.0.0.1:8080/v1
set -euo pipefail

MODE=${1:-coding}; shift || true
LLAMA=${LLAMA_SERVER_BIN:-$HOME/llama.cpp/build/bin/llama-server}
MODEL=${QWEN4_MODEL:-$HOME/models/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
DFLASH_Q4=${QWEN4_DFLASH:-$HOME/models/Qwen4-35B-A3B/dflash2/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf}

# Pick DFlash2 + ngram-mod speculative chain (falls back cleanly to built-in MTP-1 if absent or fit mode)
DFLASH_ARGS=()
if [[ "$MODE" != "fit" && -r "$DFLASH_Q4" ]]; then
  DFLASH_ARGS=(
    -md "$DFLASH_Q4" -ngld all
    --spec-type ngram-mod,draft-dflash2
    --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 12
    --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-sampling probabilistic
  )
else
  DFLASH_ARGS=(--spec-type draft-mtp --spec-draft-n-max 1)
fi

# Keep Engram/PLE (10.73 GiB Shard 2, lazy NVMe) and token_embd on CPU_Mapped.
OT_BASE='per_layer_token_embd=CPU,token_embd\.weight=CPU'

COMMON=(
  -m "$MODEL" --alias qwen4-35b-a3b
  -ngl all --fit off
  # --load-mode mmap + --no-host prevents RADV from trying to pin all 9.1 GiB of experts into the 5.8 GiB GTT heap.
  --load-mode mmap --lazy-mode on --no-host
  --cpu-moe
  -fa on -np 1 -t 6 -tb 6 --poll 0
  # Cap prompt-cache RAM at 512 MiB so GDN+DFlash2 checkpoints stay hot without starving the 11.5 GiB OS RAM.
  -cram 512 -ctxcp 16 -cms 2048
  --no-mmproj --jinja
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
  --host 127.0.0.1 --port 8080
)

# Read live free Vulkan UMA budget (dedicated VRAM + GTT) from AMD DRM sysfs.
amd_free_gpu_mib() {
  local dev vt vu gt gu
  for dev in /sys/class/drm/card*/device; do
    if [[ -r "$dev/mem_info_vram_total" && -r "$dev/mem_info_gtt_total" ]]; then
      vt=$(<"$dev/mem_info_vram_total")
      vu=$(<"$dev/mem_info_vram_used")
      gt=$(<"$dev/mem_info_gtt_total")
      gu=$(<"$dev/mem_info_gtt_used")
      echo $(( (vt - vu + gt - gu) / 1048576 ))
      return 0
    fi
  done
  echo 0
}

# Auto-size --moe-cache-mib from live free VRAM+GTT so Steam/KDE/browser usage never causes RADV device-lost.
# Key Steam Deck UMA setting: --moe-cache-cpu-share 0.0 routes cache misses over 102 GB/s unified memory
# to the RDNA 2 GPU instead of falling back to the 4-core Zen 2 CPU (+57% decode speedup vs 0.99).
calc_moe_cache_args() {
  local base_mib=$1
  local reserve_mib=${QWEN4_GPU_RESERVE_MIB:-650}
  local cache_mib
  if [[ -n "${QWEN4_MOE_CACHE_MIB:-}" ]]; then
    cache_mib=$QWEN4_MOE_CACHE_MIB
  else
    local free_mib
    free_mib=$(amd_free_gpu_mib)
    cache_mib=$(( free_mib - base_mib - reserve_mib ))
    (( cache_mib > 6144 )) && cache_mib=6144
  fi
  if (( cache_mib >= 256 )); then
    MOE_CACHE_ARGS=(--moe-cache-mib "$cache_mib" --moe-cache-cpu-share 0.0)
  else
    MOE_CACHE_ARGS=()
  fi
}

MOE_CACHE_ARGS=()
case "$MODE" in
  coding)
    calc_moe_cache_args 3365
    EXTRA=(-ot "$OT_BASE" -c 131072 -ctk q4_0 -ctv q4_0 -ub 512 -b 1024 "${MOE_CACHE_ARGS[@]}")
    ;;
  balanced)
    calc_moe_cache_args 3050
    EXTRA=(-ot "$OT_BASE" -c 65536 -ctk q4_0 -ctv q4_0 -ub 512 -b 1024 "${MOE_CACHE_ARGS[@]}")
    ;;
  long)
    calc_moe_cache_args 3850
    EXTRA=(-ot "$OT_BASE" -c 196608 -ctk q4_0 -ctv q4_0 -ub 256 -b 512 "${MOE_CACHE_ARGS[@]}")
    ;;
  fast)
    calc_moe_cache_args 2850
    EXTRA=(-ot "$OT_BASE" -c 16384 -ctk q8_0 -ctv q8_0 -ub 512 -b 1024 "${MOE_CACHE_ARGS[@]}")
    ;;
  fit)
    EXTRA=(-ot "${OT_BASE},ffn_.*_shexp=CPU" -c 16384 -ctk q4_0 -ctv q4_0 -ub 256 -b 512)
    ;;
  *)
    echo "usage: $0 [coding|balanced|long|fast|fit] [extra args]" >&2
    exit 1
    ;;
esac

exec "$LLAMA" "${COMMON[@]}" "${DFLASH_ARGS[@]}" "${EXTRA[@]}" "$@"
