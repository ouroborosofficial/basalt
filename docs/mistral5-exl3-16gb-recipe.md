# Recipe V4: Mistral 5 Nano (95B-A7B) Heretic EXL3 + Blackwell NVFP4 Dense Trunk on a Single 16 GB GPU

**Branch [`mistral5-v011-exl3-nvfp4`](https://github.com/ouroborosofficial/basalt/tree/mistral5-v011-exl3-nvfp4)** rebases our type-166 gateless `relu²` EXL3 expert port and Hadamard NVFP4 KV cache onto **upstream Basalt `v0.11.0+`** (`6a6f26df2`), adds gateless EXL3 scratch sizing (`-41%`) + `moe_sort` `16K` prefill slicing, and introduces **load-time Blackwell `NVFP4` (`4.5 bpw`) dense-trunk quantization** (`BASALT_MISTRAL5_NVFP3=nvfp4`) with 4-op branchless E2M1 unpack + 1-op branchless IEEE `UE4M3` int8 Tensor Core MMVQ.

Compressing the 149 dense MXFP8 trunk + MTP matrices from `8.25 bpw` to **`4.5 bpw` `NVFP4`** (leaving all `512×28` EXL3 routed experts, `lm_head`, embeddings, SDSA indexer `idx_q`, Pixtral vision, and FP8 KV cache untouched) achieves **official-NVFP4-grade fidelity** (**assistant mean KLD `0.0442`**, **`92.97%` Top-1 agreement** vs MXFP8 — cleaner than Meta/NVIDIA's official `0.0493` NVFP4 packs; or **`0.0383` KLD** with `nvfp4+gdp` keeping attention in pure MXFP8), frees **`1.42 GiB` VRAM** for **`+638` extra GPU EXL3 routed experts (`3,857 → 4,495` slots, `77.8%` hit rate)**, and pushes our **95B MoE + vision + 512K lossless FP8 context** to **219–282 tok/s decode** and **3.5–3.8k tok/s prefill** on a single **16 GB RTX 5080 (PCIe 4.0 x16 riser)**.

## Numbers first (V1 `v0.9` → V3 `v0.11+ MXFP8` → **V4 `v0.11+ NVFP4 4.5 bpw`**)

Measured 2026-12-27 on **RTX 5080 16 GB (PCIe 4.0 x16 riser)** + **Ryzen 9 9950X3D (16C/32T AVX-512 VNNI)** + **64 GB DDR5-6000** (`61.6 GiB` usable), Windows 11, single stream (`max-running: 1`), `vision: dynamic`, `spec: 4`, `vram-reserve-mib: 512`, `reasoning_effort: low`. Teacher-forced KLD measured over `2,681` tokens (`768` assistant decode rows) with fixed `--expert-cache 3857 --reproducible`; speed rows use interleaved flanking controls (`off_1 → nvfp4 → nvfp4+gdp → all → off_2`, 9 decode samples/run).

| Metric | V1 (`v0.9`, 262K nvfp4) | V3 (`v0.11+`, MXFP8 ctrl mean) | **V4 (`NVFP4 4.5 bpw`, WINNER)** | `nvfp4+gdp` *(pure MXFP8 attn)* | `NVFP3-DUAL` *(3.5 bpw, `all`)* |
|---|---:|---:|---:|---:|---:|
| **Assistant Mean KLD vs MXFP8** *(768 rows)* | — | `0.0000` (ref) | **`0.0442`** *(med `0.0094`)* | **`0.0383`** *(med `0.0062`)* | `0.1331` *(3.0–3.5× worse)* |
| **Assistant Top-1 Agreement vs MXFP8** | — | `100.00%` | **`92.97%`** | **`92.58%`** | `86.85%` |
| **2,681-Token PPL vs MXFP8 (`3.4679`)** | — | `3.4679` (`0.00%`) | **`3.4394` (`-0.82%`)** | **`3.4482` (`-0.57%`)** | `3.5151` (`+1.36%`) |
| **Decode — conversational (`temp=1.0`)** | 144.7 | 172.4 *(174.9 / 169.9)* | **218.9 tok/s** *(+27.0% vs V3, +51.3% vs V1)* | 209.2 *(+21.3%)* | 209.3 *(+21.4%)* |
| **Decode — structured / code (`temp=1.0`)** | 176.9 | 211.1 *(218.3 / 203.9)* | **233.9–276.6 tok/s** *(P3 diffs 211–277)* | **242.1 tok/s** *(+14.7%)* | 245.6 *(+16.3%)* |
| **Decode — greedy JSON (`temp=0.0`)** | 192.5 | 230.9 *(227.3 / 234.4)* | **267.4 tok/s** *(+15.8% vs V3, +38.9% vs V1)* | **272.1 tok/s** *(+17.8%)* | 286.7 *(+24.2%)* |
| **Decode — 35K Pillar 4 long-context audit** | N/A | 242.3 | **282.1 tok/s** (`10/10`) | — | 281.7 (`10/10`) |
| **Prompt prefill (11K / 35K / 116K)** | 1,754 | 3,508 / 3,885 / — | **3,463 / 3,778 / 3,783 tok/s** | **3,488 tok/s** | 3,480 / 3,793 / 3,805 |
| **GPU EXL3 slots · hit rate · MTP accept** | ~3,700 (72.3%) | 3,857 · 72.6% · 61.0% | **4,495 (+638) · 77.8% · 65.8%** | 4,466 (+609) · 77.7% · 64.3% | 4,669 (+812) · 78.7% · 61.4% |
| **Hard gates (P3 bugs / P4 35K / 116K / Vision)** | GSM8K 98% | 9/9 · 10/10 · 449K · OK | **9/9 bugs · 10/10 · 116K FOUND (`216.7 dec`) · Vision OK** | 7/7 quick gate | 9/9 · 10/10 · 116K · OK |

> **Why `NVFP4` (`4.5 bpw`) beats `NVFP3-DUAL` (`3.5 bpw`) as the default dense-trunk mode:** `NVFP4` cuts assistant KLD **3.0–3.5×** (`0.0442` / `0.0383` vs `0.1331`), jumps Top-1 agreement by **+6.1 pp** (`92.97%` vs `86.85%`), raises MTP draft acceptance **+4.4 pp** (`65.8%` vs `61.4%`), and actually **matches or beats `3.5 bpw` on conversational (`218.9` vs `209.3`), 35K audit (`282.1` vs `281.7`), and 116K deep decode (`216.7` vs `211.2`)** while keeping `+638` extra GPU EXL3 slots (`155/512` per layer) in 16 GB VRAM.

## Downloads & Pack Setup

1. **Pre-built V4 Heretic EXL3 pack (recommended, `41.84 GiB` — direct download, no manual splicing needed):**
   [`ouroborosofficial/nemochonk-nano-95b`](https://huggingface.co/ouroborosofficial/nemochonk-nano-95b) — `Mistral-5-Nano-Heretic-EXL3.basalt` (`turboderp` `sc_3.12bpw` EXL3 type-166 experts + surgical [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) dense write-back splice + upstream Basalt format):
   ```sh
   huggingface-cli download ouroborosofficial/nemochonk-nano-95b Mistral-5-Nano-Heretic-EXL3.basalt --local-dir ./models
   ```
2. **Base EXL3 pack (non-abliterated, `42.57 GiB`):**
   [`ouroborosofficial/nemochonk-nano-95b`](https://huggingface.co/ouroborosofficial/nemochonk-nano-95b) — `Mistral-5-Nano-Preview-EXL3.basalt` (GSM8K 98.0% validated).
3. **Reproducing the surgical Heretic abliteration splice yourself (optional):**
   [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) only modifies **53 dense write-back matrices** in blocks `11..31`, leaving all `512×28` routed experts, Pixtral vision, embeddings, `lm_head`, and the MTP drafter bit-for-bit untouched.
   [`tools/splice_heretic_exl3.py`](../tools/splice_heretic_exl3.py) fetches *only* the verified `8.899 GiB` `gguf` section from [`L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt`](https://huggingface.co/L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt) via HTTP range requests, verifies SHA-256 and runs a 1,048-tensor diff audit (`995` bit-identical, `53` modified, `0` vision/MTP/head changes), and splices it onto your EXL3 experts in ~5 minutes:

   ```sh
   python tools/splice_heretic_exl3.py \
     --base /path/to/Mistral-5-Nano-Preview-EXL3.basalt \
     --out  /path/to/Mistral-5-Nano-Heretic-EXL3.basalt
   ```

## Build & Serve

Build branch `mistral5-v011-exl3-nvfp4` per [`docs/building.md`](building.md) (Blackwell `sm_120`, CUDA 13.0+, MSVC 2022 / GCC 13+, `uv sync`):

```sh
git clone -b mistral5-v011-exl3-nvfp4 https://github.com/ouroborosofficial/basalt
cd basalt
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset release --target basalt basalt-vision
uv sync
```

Production config (`basalt_config.json`):

```json
{
  "version": 2,
  "models": [
    {
      "model": "/path/to/Mistral-5-Nano-Heretic-EXL3.basalt",
      "alias": "nemochonk-95b-exl3",
      "kv": "fp8",
      "max-context": 524288,
      "vision": "dynamic",
      "max-running": 1,
      "spec": 4,
      "vram-reserve-mib": 512
    }
  ],
  "server": { "port": 8080 }
}
```

```sh
# Recommended (V4 — 4.5 bpw NVFP4 dense trunk + MTP, KLD 0.0442, 92.97% top-1, +638 GPU slots):
BASALT_MISTRAL5_NVFP3=nvfp4 ./bin/basalt serve --config basalt_config.json

# Ultra-high-fidelity NVFP4 (keeps attn_qkv/out & mtp.eh_proj in pure MXFP8, KLD 0.0383, +609 GPU slots):
BASALT_MISTRAL5_NVFP3=nvfp4+gdp ./bin/basalt serve --config basalt_config.json

# Aggressive 3.5 bpw NVFP3-DUAL speed mode (+812 GPU slots, KLD 0.1331):
BASALT_MISTRAL5_NVFP3=all ./bin/basalt serve --config basalt_config.json

# 100%-target-lossless option (only 5 mtp.* drafter matrices compressed, bit-exact greedy parity):
BASALT_MISTRAL5_NVFP3=mtp ./bin/basalt serve --config basalt_config.json
```

*(Note: on Windows, set `BASALT_MISTRAL5_NVFP3=nvfp4` in the launcher environment before invoking `basalt.exe`, and keep the 7 FFmpeg shared DLLs beside `basalt-vision.exe` if you also serve Qwen4 video from the same `bin/` directory; Mistral 5 itself is image-only via Pixtral.)*

## Why `v0.11.0+` + Load-Time `NVFP4` (`4.5 bpw`) Are This Much Faster

1. **Blackwell `NVFP4` (W4.5A8) & `NVFP3-DUAL` (W3.5A8) load-time dense quantization (`nvfp3_dual.cu`):**
   - **Official-grade `4.5 bpw` `NVFP4` (`BASALT_MISTRAL5_NVFP3=nvfp4`):** Quantizes the 149 dense MXFP8 matrices (`ffn`, `shexp`, `gdp_in/out`, `attn_qkv/out`, `mtp.*`; leaving `lm_head`, embeddings, `idx_q`, vision, FP8 KV, and all `512×28` EXL3 experts untouched) into 4-bit signed FP4-E2M1 codes + 7-bit `UE4M3` micro-scales per 16 weights using 9-scale MSE optimization (`rel_rmse = 0.086`, assistant KLD `0.0442`, `92.97%` Top-1 agreement — zero pack rebuild required!).
   - **4-op branchless E2M1 unpack + 1-op branchless IEEE `UE4M3`:** Unpacks 4 signed FP4-E2M1 nibbles into `int8x4` in 4 ALU/PRMT ops for `mma.sync.aligned.m16n8k16.s32.s8.s8.s32` and decodes `UE4M3` scales via `(c << 20) + 0x3C000000u` (zero constant-cache warp serialization).
   - **Double win on 16 GB:** Frees **`1.42 GiB` VRAM → `+638` extra GPU EXL3 routed experts (`3,857 → 4,495`, `72.6% → 77.8%` hit rate)** while cutting dense decode bandwidth **`1.83×`** and boosting MTP acceptance to **`65.8%`** (`+4.8 pp`).
   - **Full-speed PromptPath:** Chunked on-the-fly `NVFP4 → MXFP8` dequant feeds Blackwell's FP8 TMA prompt GEMMs at `3,463–3,783 tok/s`.
2. **Upstream Basalt `v0.11.0+` one-card leaps:**
   - **AVX-512 VNNI 512-bit EXL3 CPU decode** (`f194be788`) directly accelerates RAM-resident experts on Zen 5 / AVX-512 CPUs.
   - **Blackwell `cp.async.cg` `mul1` band-pair EXL3 kernel + `nb=6` dispatch** (`27812f15e`) matches Mistral 5's `768 -> 4096 -> 768` latent geometry directly (`768 / 128 = 6`).
   - **2-stage output head (`#4079`):** a 240 MiB 2-bit screen cuts `lm_head` bandwidth on single-slot decode (`min_p >= 0.001` with `top_p = 1.0`).
   - **SM120 Tensor Core sparse attention (`#3827`, `sdsa_attend_tc.cuh`)** + TMA dense prompt products + 256B-aligned dense arena.
   - **Single-slot KV-tail lending (`#3741`) & 32-row lookup verify:** KV space above 32K automatically holds extra GPU expert copies until context actually grows past 32K — making **512K lossless `fp8` KV** free during `0–32K` work (`133/512` experts/layer on GPU, weighted up to `182` on early layers and `245` on the MTP drafter).
3. **Gateless EXL3 scratch & `moe_sort` prefill slicing (`f6527a429`):**
   - `native_expert_scratch_bytes` previously allocated `2×` gated buffers for gateless `relu²` experts; fixing it cuts EXL3 scratch by **41%** (`+119 MiB` free VRAM headroom).
   - Replacing `moe_plan` (`kPlanMaxPairs = 4096`, `409`-row slices) in `PromptPath::experts()` with the already-allocated `moe_sort` (`16K`-entry slices, `1,638` rows) unlocks `exl3_mul1_bands_kernel`'s `b1 - b0 == 1` SMEM `W_up` weight reuse across multi-chunk passes and cuts `W_down` VRAM re-reads `4×`, lifting prefill from `1,754` (`v0.9`) → `3,432` (`v0.11` 4K) → **`3,643–3,727 tok/s`** (`+112%`) while keeping `~610 MiB` scratch small enough for 450K+ prompt ingestion.

## Measured A/B Sweep Summary (2026-12-26)

Every knob was swept 1-variable-at-a-time on the same host (`vision: dynamic`, `max-running: 1`, `spec: 4`):

| Config tested | Conv | Struct | Prose | Greedy | Prefill (10.4K) | Free VRAM | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `v0.9` old prod (`mr2, r2048, 262K nvfp4`) | OOM | OOM | OOM | OOM | OOM | — | Old `r2048` exhausted expert-tier VRAM |
| `v0.9` baseline (`mr1, r512, 262K nvfp4`) | 144.7 | 176.9 | 147.5 | 192.5 | 1,754 | 1,953 MiB | Baseline |
| `v0.11+` (`262K nvfp4, r512`, 4K slice) | 183.1 | 214.5 | 178.9 | 221.5 | 3,396 | 841 MiB | Pure engine leap (`+26%` conv, `+94%` pp) |
| `v0.11+` (`512K fp8, r512`, 4K slice) | 180.5 | 206.1 | 179.4 | 226.3 | 3,432 | 920 MiB | **Keep** — 2× ctx free + lossless `fp8` TC attn |
| `v0.11+` (`512K nvfp4, r512`, 4K slice) | 182.6 | 205.1 | 178.5 | 218.3 | 3,388 | 852 MiB | Reject — only +1 expert/layer, `+0.0045` KLD |
| `v0.11+` (`512K fp8, kv-resident=host`) | 174.6 | 204.2 | 175.9 | 182.3 | 3,381 | 700 MiB | Reject — slower conv/greedy |
| `v0.11+` (`512K fp8, r384`) | 189.4 | 193.0 | 179.7 | 218.2 | 3,398 | 863 MiB | Reject — inside noise, less desktop/vision margin |
| `v0.11+` (`512K fp8, pool-workers 12 / 16 / 24`) | 178.7 / 175.6 / 173.2 | 196.9 / 193.9 / 191.9 | 180.7 / 176.5 / 176.5 | 225.3 / 217.1 / 221.5 | ~3,426 | ~1,013 MiB | Reject — auto `15` (`16 - 1`) wins on 9950X3D |
| **`v0.11+` V3 (`512K fp8, r512, moe_sort 16K`)** | **182.5** | **208.0** | **183.6** | **219.9** | **3,643** *(3,727 @ 449K)* | **1,039 MiB** | V3 baseline (MXFP8 trunk, 3,857 GPU slots) |
| `v0.11+` `NVFP3-DUAL` `mtp` *(100% target-lossless)* | 183.5 | 195.9 | — | 235.1 | 3,527 | 1,026 MiB | Bit-exact greedy parity, `+29` slots (-40 MiB), inside noise |
| `v0.11+` `NVFP3-DUAL` external `DFlash2` *(lossless)* | 148.8 | 184.0 | — | 201.2 | 3,565 | ~990 MiB | Reject — 2.6× faster than BF16 DFlash2, but native 1-layer MoE MTP still beats 5-layer dense DFlash2 on 16 GB |
| **`v0.11+` V4 (`BASALT_MISTRAL5_NVFP3=nvfp4`, 4.5 bpw)** | **218.9** | **233.9** *(P3: 211–277)* | — | **267.4** *(P4 35K: 282.1)* | **3,463** *(3,783 @ 116K)* | **1,050 MiB** | **V4 WINNER** — KLD `0.0442`, `92.97%` top-1, `4,495` slots (+638), `65.8%` acc, 9/9 P3 bugs, 10/10 P4, 116K needle |
| `v0.11+` `nvfp4+gdp` *(4.5 bpw, MXFP8 attn)* | 209.2 | **242.1** | — | **272.1** | 3,488 | 1,050 MiB | Best KLD (`0.0383`, med `0.0062`), `4,466` slots (+609) |
| `v0.11+` `NVFP3-DUAL` `all` *(3.5 bpw)* | 209.3–218.5 | 245.6–251.7 | 220–274 | 263.5–286.7 | 3,480 *(3,805 @ 116K)* | 1,054 MiB | Max GPU slots (`4,669`, +812), but `3×` higher KLD (`0.1331`, `86.85%` top-1) |

*(Note: `--kv nvfp4` remains supported on this branch for multi-slot / >512K capacity-bound setups where saving ~30% KV footprint matters more than FP8 Tensor Core sparse attention.)*

## Minimum hardware — read before you download 42 GB

| Resource | Reference host | Hard floor | Why |
|---|---:|---:|---|
| **RAM** | 62 GiB | **48 GiB** (`~37.5 GiB` loaded w/ vision) | `32.9 GiB` pinned EXL3 experts + `3.11 GiB` staged vision + `1.5 GiB` embeddings. **Does not fit 32 GB RAM** without SSD spill; use [Qwen4-35B](https://github.com/ouroborosofficial/qwen4-35b-16gb-recipe) on 32 GB machines |
| **VRAM** | 16 GiB (RTX 5080) | **~10–12 GiB** (est.) | `4.28 GiB` dense trunk + `240 MiB` 2-bit head + KV pool; everything remaining (`8.55 GiB` here = `133/512` experts/layer) accelerates decode |
| **CPU** | Ryzen 9 9950X3D | AVX-512 VNNI class | Host pool evaluates cold experts in parallel with GPU (`15` workers auto-selected on 16 cores) |
| **Host link** | PCIe 4.0 x16 (riser) | PCIe 4.0 x16 | Prompt prefill stages off-card experts over PCIe; `~3.7k tok/s` measured even on a Gen 4 riser |

## Honest limitations

- **Prefill ceiling on EXL3:** Prompt ingestion uses the EXL3 trellis-decode grouped kernel (`~3.7k tok/s`), not a dequant-to-FP16 cuBLAS GEMM path. For prefill-heavy multi-agent loops (19k tok/s prefill, 861 tok/s 8-way aggregate, plus video input), see the companion [Qwen4-35B-A3B 16 GB recipe](https://github.com/ouroborosofficial/qwen4-35b-16gb-recipe).
- **Single-stream tuned:** `max-running: 1` maximizes GPU expert slots, activates `#3741` KV-tail lending and 32-row lookup verify, and keeps `1.03 GiB` free VRAM for Windows + dynamic vision (`0.85 GiB` transient). Raise `max-running` (and consider `--kv nvfp4` / lower `max-context`) if you need concurrent slots.
- **Validation scope:** Refusals (`0/5`), math, vision, and 449K needle retrieval were live-verified on the spliced pack; full GSM8K/HumanEval/GPQA sweeps rely on `L3Digital`'s verified Heretic `gguf` (GPQA 90.4%, GSM8K 97.5%, HumanEval 98.2%, MMMU 84.8%) + our prior GSM8K 98.0% EXL3 expert validation and the 1,048-tensor bit-identity audit.
- **Greedy non-determinism:** Adaptive expert placement shifts rounding slightly run-to-run (documented upstream Basalt behavior); use 3× medians for speed/eval comparisons.
