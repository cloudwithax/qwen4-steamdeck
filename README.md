# qwen4-steamdeck

Run **Qwen4-35B-A3B** locally at **128K context** on a **Steam Deck OLED** (16 GB LPDDR5-6400 UMA, RDNA 2 8 CU via Mesa RADV Vulkan, 15W APU) at **`15.5–18.1 t/s` decode** and **`78.6 t/s` long-context prefill** — with **0 MiB idle memory** via on-demand `systemd` socket activation.

> **Forked & redesigned for Steam Deck UMA** from [`cloudwithax/qwen4-6gb`](https://github.com/cloudwithax/qwen4-6gb) (desktop NVIDIA Pascal/CUDA). Everything here is tuned specifically for AMD Van Gogh / Sephiroth RDNA 2 Vulkan unified memory and a 16 GB total RAM+VRAM envelope.

---

## Measured Performance (Steam Deck OLED, 15W TDP)

Tested on **Steam Deck OLED** (CachyOS Linux, kernel 7.3, Mesa RADV 26.3.1, Vulkan 1.4.363, 4 GiB UMA VRAM + 11.5 GiB RAM) with KDE Plasma + Steam running in the background:

| Workload (`coding` mode, `128K` ctx, `UD-IQ2_XXS`) | Measured |
|---|---|
| Short-prompt fresh coding decode (`DFlash2 Q4_K_M` + `ngram-mod`) | **`17.75 t/s`** (`71%` draft acc) |
| Short-prompt code refactor (`ngram-mod` + `DFlash2`) | **`18.13 t/s`** (`93%` draft acc) |
| **13,178-token cold prefill** (`-ub 512`) | **`78.6 t/s`** |
| **Mid-context needle recall** (`13K` codebase, `q4_0` KV) | **100% exact match** |
| **13K prefix cache hit** + fresh coding decode | **`15.54 t/s`** (`13,225` cached tok) |
| **13.5K prefix cache hit** + code edit decode | **`16.40 t/s`** (`95.5%` draft acc) |
| Active memory footprint | `4.0 GiB` VRAM + `5.3 GiB` GTT (**`~4.4 GiB` RAM & `~450–630 MiB` GTT still free**) |
| Cold-start time (`systemd` socket activation) | **`15.2s`** |
| Idle memory (after 15m auto-stop) | **`0 MiB` extra** (returns cleanly to idle in `<1s`) |

---

## Why This Needed a Steam Deck Fork

A desktop 6 GB discrete GPU recipe (`qwen4-6gb`) crashes or runs 2x slower on a Steam Deck because of four UMA hardware differences:

1. **Quant selection (`UD-IQ2_XXS`, `11.06 GiB` Shard 1 + `10.73 GiB` lazy NVMe Shard 2)**
   - `UD-IQ4_XS` (`19.11 GiB` Shard 1) exceeds 16 GB total memory and thrashes NVMe on every token.
   - `UD-IQ2_XXS` has **zero 1-bit tensors** (every routed expert is `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`Q4_K`), only **`1.96 GiB`** of shared weights, and keeps the `10.73 GiB` Engram/PLE table (`00002-of-00002.gguf`) on NVMe via `--lazy-mode on`.
2. **Preventing RADV `Vulkan_Host` GTT crashes (`--load-mode mmap --no-host`)**
   - By default `llama.cpp` tries to pin all `9.15 GiB` of `--cpu-moe` experts into `Vulkan_Host` (GTT), immediately exceeding `amdgpu`'s `5.76 GiB` GTT cap (`radv/amdgpu: Not enough memory for command submission`).
   - `--load-mode mmap --no-host` keeps cold experts in `CPU_Mapped` RAM while letting `Vulkan0` use the full `9.76 GiB` VRAM+GTT budget cleanly.
3. **Flipping `--moe-cache-cpu-share` from `0.99` → `0.0` (+57% decode speedup!)**
   - On a discrete PCIe GPU, `0.99` avoids slow PCIe uploads by running MoE cache misses on the desktop CPU.
   - On the Steam Deck's **102 GB/s LPDDR5-6400 UMA**, `0.0` routes misses directly to the RDNA 2 GPU instead of the 4-core Zen 2 CPU — jumping fresh coding decode from **`11.30 t/s` → `17.75 t/s`** (`+57%`)!
4. **Live AMD DRM sysfs auto-sizing + Vulkan clean-shutdown patch**
   - `scripts/qwen4-server.sh` reads `/sys/class/drm/card*/device/mem_info_{vram,gtt}_{total,used}` at launch and sizes `--moe-cache-mib` dynamically with a `650 MiB` reserve so Steam/KDE/browser usage never causes GTT thrashing or `vk::DeviceLostError`.
   - Includes a 1-line upstream `llama.cpp` fix (`moe_cache.reset()` in `~llama_context()`) preventing a Vulkan `vkResetCommandBuffer` abort/coredump on clean idle shutdown.

---

## Included Patch (`patches/llama.cpp-6606b17-qwen4-dflash2-vulkan.patch`)

Minimal 5-file backend-agnostic patch on top of `llama.cpp@6606b17dd`:

- **`src/models/qwen4exp.cpp`**: Fixes DFlash2 target hidden-state tap (`attn_mix.cur` instead of `hc_stream_mean(res_hc)`, `+40–60%` draft acceptance) + zero-VRAM 32K draft `lm_head` (`LLAMA_QWEN4_DRAFT_VOCAB=32768`).
- **`src/models/dflash.cpp` & `src/models/dflash2.cpp`**: Zero-VRAM 32K draft `lm_head` + compact `ggml_top_k` + Qwen4 special-token remap (`248044..248076`).
- **`src/llama-context.cpp`**: Caps DFlash2 compute scratch (`511.5 MiB → 9.65 MiB`) and resets `moe_cache` before Vulkan backend/command-pool teardown (fixes clean idle auto-stop).
- **`common/common.h`**: Enables GPU GDN `rs_replay` (zero checkpoint copies) for `--spec-ngram-mod-n-max <= 16` paired with a drafter.

---

## Quickstart (Steam Deck / CachyOS / Arch / Writable SteamOS)

### 1. Install build dependencies
```bash
sudo pacman -S --needed git cmake ninja shaderc spirv-headers vulkan-headers curl jq
```

### 2. Build patched `llama.cpp` (Vulkan) & download models (~22 GB total)
```bash
git clone https://github.com/cloudwithax/qwen4-steamdeck.git
cd qwen4-steamdeck
./scripts/setup.sh
```
This builds `llama-server`, `llama-quantize`, and `llama-bench` with `-DGGML_VULKAN=ON -DGGML_NATIVE=ON`, downloads `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`, both shards), and quantizes `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` to `Q4_K_M` (`219 MiB`).

### 3. Run manually OR install on-demand auto-stop (`systemd --user`)

**Option A — On-demand cold-start + 15-minute idle auto-stop (recommended):**
```bash
./systemd/install-systemd.sh          # defaults: mode=coding, idle_timeout=15m
```
- `127.0.0.1:8080` is always listening (`0 MiB` extra VRAM/RAM when idle).
- The first OpenAI API call automatically cold-starts `llama-server` (~15s) and streams seamlessly.
- After 15 minutes with no active requests, `llama-server` unloads cleanly in `<1s` so games get 100% of VRAM/RAM back.
- Stop immediately anytime: `systemctl --user stop qwen4-proxy.service`

**Option B — Manual run with mode selector:**
```bash
./scripts/qwen4-server.sh [coding|balanced|long|fast|fit]
```

| Mode | Context | KV Quant | `-ub` | Target GPU MoE Cache | Use Case |
|---|---:|---|---:|---:|---|
| `coding` *(default)* | `128K` | `q4_0` | `512` | auto (`~5.5 GiB`) | Coding agents (`pi`, OpenCode, etc.) |
| `balanced` | `64K` | `q4_0` | `512` | auto (`~5.8 GiB`) | Medium repos, slightly higher cache hit rate |
| `long` | `192K` | `q4_0` | `256` | auto (`~4.9 GiB`) | Very long sessions |
| `fast` | `16K` | `q8_0` | `512` | auto (`~6.0 GiB`) | Short prompts / chat |
| `fit` | `16K` | `q4_0` | `256` | off (`~2.4 GiB` total) | Minimal footprint while running heavy desktop apps |

---

## Hook Up to `pi` Coding Agent (with Live Streaming `t/s`)

```bash
npm config set prefix "$HOME/.local"
npm install -g @mariozechner/pi-coding-agent

mkdir -p ~/.pi/agent/extensions
cp configs/pi-provider.json ~/.pi/agent/models.json
cp configs/token-speed.ts ~/.pi/agent/extensions/token-speed.ts
cat > ~/.pi/agent/settings.json << 'EOF'
{
  "defaultProvider": "qwen4-local",
  "defaultModel": "qwen4-35b-a3b"
}
EOF
```

Now run `pi` — it will cold-start Qwen4 on demand, stream with live `t/s` and TTFT in the TUI, and automatically unload 15 minutes after you stop coding.

---

## Credits

- **Model**: Qwen4-35B-A3B (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_XXS`)
- **DFlash2 drafter**: `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`
- **Engine**: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`ggml-vulkan` + `llama_moe_cache`)
- **Desktop NVIDIA sibling repo**: [`cloudwithax/qwen4-6gb`](https://github.com/cloudwithax/qwen4-6gb)
