# Muse Glimmer 1.5 30B (`STQ-3.50bpw-Attn4.00`) on a Single 16 GB RTX 5080

**Status:** Qualified and promoted on Windows 11 (`basalt v0.11.0`, Round 3, branch `museglimmer-stq-16gb`) on a single **NVIDIA GeForce RTX 5080 (16 GB GDDR7, 360 W stock, PCIe 4.0 x16 riser)** + **Ryzen 9 9950X3D** + **64 GB DDR5-6000**.

**Pack Download:** [`ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB`](https://huggingface.co/ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB) (base STQ-3.50bpw-Attn4.00 pack originally quantized by [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), paired with Ouroboros load-time **NVFP-Dual** compression & 16 GB configs).

> **Quantization Specification:** Full math, bit-packing, 16×64 tiled kernel design, and porting playbook for **NVFP-Dual** (`NVFP3-DUAL` & `NVFP2.5-DUAL`) live in [`docs/nvfp-dual-quantization.md`](nvfp-dual-quantization.md).

## Summary of Breakthroughs

Stock `basalt` cannot start `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` with `--spec 16` DFlash 2 on a 16 GB RTX 5080 (`largest_context: 0` across all KV formats — fails to allocate even 1K context).

Across three Nsight-driven optimization passes in `src/models/museglimmer/` and `src/kernels/cuda/`, we freed **1,177–1,256 MiB of VRAM**, pushed prefill to **4,409–4,412 tok/s (`pp16k`) / 3,704–3,706 tok/s (`pp64k`)** (and **4,430 / 3,719** with opt-in BF16 `u_gu`), pushed decode to **194.0 conv / 1,023.8 struct / 137.9 prose tok/s** (and **192.4 / 1,002.7 / 136.7** at full 262K!), and kept **0.000000 KLD delta** and **4/4 (1,024 / 1,024 tokens) 100% bitwise greedy parity** against `--spec 0`:

1. **Host-mapped exact BF16 DFlash 2 selector codebooks + SMEM-cached `uint4` bursts + single GPU slab (`-240 MiB` VRAM, `9.7×` faster selector scoring):** `dflash.selector.pred` and `dflash.selector.succ` (`197.3 MiB`) live in pinned zero-copy host RAM while all remaining GPU drafter weights pack into one contiguous slab (`-43 MiB`). In Round 2, `candidate_pairs_tree_smem_kernel` (`BASALT_CAND_SMEM=1`) cooperatively caches each position's `<= 16` unique `pred` and `succ` rows once into shared memory via coalesced `uint4` PCIe bursts instead of re-reading them `16×` per step, slashing exclusive selector time from `442.8 us` -> `45.5 us` (`9.74×` faster, 100% bit-identical drafts).
2. **Load-time Blackwell NVFP-Dual (`NVFP2.5-DUAL` / `NVFP3-DUAL`) DFlash 2 compression + 16×64 tiled register-pipelined kernels (`BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix`, `-590 MiB` more -> `-830 MiB` drafter weights):**
   - `10 × blk.{gate,up}` -> **NVFP2.5-DUAL (2.50 bpw)**: 2-bit codes + 1B UE4M3 scale/16 whose unused Bit 7 selects Compact `{-3,-1,+1,+3}` vs Outlier `{-6,-1,+1,+6}` via one `__byte_perm`, fused with **SwiGLU -> Q8_1** in one int8 Tensor Core (`mma.m16n8k16.s32.s8.s8.s32`) kernel.
   - `5 × blk.down` + `10 × blk.{q,o}` + `10 × conv.weight` (BF16) -> **NVFP3-DUAL (3.50 bpw)**: Bit 7 selects Even `{0,±1,±2,±4}` vs Odd `{±0.5,±1.5,±3,±6}`.
   - Round 2 repacked all NVFP-Dual planes into **16-row × 64-K tiles** (zero byte overhead, 100% coalesced 128B/64B warp cache-line loads replacing 12.5–50% row-major sector utilization), added **adaptive warp counts** (`NW=8` for small `conv`/`q` grids, `NW=4` for wide `o`/`down` grids), **sequential half-tile register reduction** on fused SwiGLU (`166 -> 124` regs, `4×` occupancy), **register tile double-buffering**, and **`d8` scale factoring** — cutting exclusive drafter GEMM time by `>30%` with zero target impact.
   - Because the target model verifies every draft token, target output distribution and greedy parity are **100% lossless**.
3. **Solo DFlash 2 CUDA Graph capture (`BASALT_MUSEGLIMMER_DFLASH_GRAPH=1`):** Captures the entire solo DFlash 2 tree draft pass using device-side `pos_dev = d.bpos` (`+1.1%` decode, zero WDDM launch overhead).
4. **Single-card `PromptPath` aliasing + `dacc_` trim + dead-chunk skip + STQ prefill wave/static-rate optimization (`-187 MiB` workspace + `-160 MiB` solo slack, `+2%` prefill above `--spec 0`):**
   - Aliases `wb_` (`84.5 MiB`) + `dact_` (`52.0 MiB`) onto dead `qp_+qg_+att_` (keeping `vision_room = 0 MiB`), trims `dacc_` to `2112` rows (`-50.4 MiB`), and skips dead non-tail `drafter_tap`/`draft_commit`.
   - Round 2 added missing compile-time **`StaticDqPolicy<58, 62>`** (eliminating `DynDqPolicy` fallback on 31 tensors in `STQ-3.50bpw`), **register-packed `quant128_mxfp8`**, **wave-exact `BASALT_STQ_GU_STRIP=3328`** (`6 × 3328 = 19,968`, hitting the exact 60-wave floor on 84 SMs: `+112 tok/s` pp16k / `+100 tok/s` pp64k, 100% bit-identical), optional **`BASALT_MUSEGLIMMER_PROMPT_CHUNK=2048`** (`1.04M` max int8 context / `2×–4×` more VRAM-resident 262K global KV layers), and optional **`BASALT_STQ_UGU_BF16=1`** (`-52 MiB` VRAM, **lower BF16 KLD `0.036081`**, `776K` max int8).
   - Round 3 added **independent 128-thread named-barrier `stq_prompt_norm_mxfp8_in_fast_kernel`** (`bar.sync grp+1, 128` + register warp-shuffle 4-byte E4M3 packing + early idle-group exit, dropping fused norm+FWHT+quant from `136.2 ms -> 115.7 ms`, `-15.1%`, 100% bit-exact) and **balanced uncapped short-chunk strips** (`balance_short_strip` for `M <= 512`, collapsing `M=162` tail-chunk `stq_mxfp8_gemm_kernel` launches from `988 -> 208` and cutting `99.9 ms -> 62.9 ms`, `-37%`), lifting 262K `pp16384` to **4,409–4,412** (`+35–50 tok/s`) and `pp65536` to **3,704–3,706** (`+16–27 tok/s`), and **4,430 / 3,719** with `BASALT_STQ_UGU_BF16=1`.
5. **64-row STQ lookup verification (`BASALT_MUSEGLIMMER_VERIFY_ROWS=64`):** Unlocks full 64-row greedy/suffix verification on STQ packs, breaking **1,023.8 tok/s** pure-VRAM and **1,001.3 tok/s** at 262K structured decode.

## Verified Benchmarks (Single RTX 5080 16 GB, Stock 360 W, Windows 11 Desktop)

All numbers measured on `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` (`15.32 GiB`, SHA-256 `fe98f7c78d...6a`) with `basalt-bench --seed 1 --vram-reserve-mib 192` while 1.44 GiB of Windows desktop apps were open:

| Configuration | Context | `pp16384` | `pp65536` | `tg conv` | `tg struct` | `tg prose` | Accept (c/s/p) |
|---|---|---:|---:|---:|---:|---:|---|
| Stock `94bb42392` `--spec 16` | any | OOM | OOM | OOM | OOM | OOM | fails to start |
| Stock `94bb42392` `--spec 0 --kv int8` | 131K | 4,314 | 3,620 | 64.4 | 63.1 | 64.4 | - |
| Basalt Community best Win RTX 5080 (`3.00bpw`, OC 17801 MHz) | 64K | 2,790 | 2,464 | 178.6 | 682.6 | 137.7 | 20.1 / 97.1 / 12.8 |
| Basalt Community Linux RTX 5080 (`3.00bpw`) | 64K | - | - | 168.7 | 651.1 | - | - |
| HF `OpenEvals` `#1` <= 16 GB (`Ora 3.1bpw`, llama.cpp) | 262K | - | - | 43.6 | 43.6 | 43.6 | - |
| Round 1 (`nvfp25_mix`, `verify=64`, `--kv int8` pure VRAM) | 64K (`65,742`) | 4,288 | 3,610 | 184.4 | 1,003.5 | 131.0 | 20.6 / 95.2 / 12.7 |
| Round 1 (`nvfp25_mix`, `verify=64`, `--kv int8 --kv-resident auto`) | 262K (`262,144`) | 4,277 | 3,597 | 182.8 | 978.0 | 129.8 | 20.6 / 95.2 / 12.7 |
| **Round 2C (`+tiled NVFP-Dual +SMEM cand +strip=3328`, pure VRAM)** | **72K (`73,728`)** | **4,360** | **3,680** | **194.0** | **1,023.8** | **137.9** | **20.6 / 95.2 / 12.7** |
| **Round 2C (`+tiled NVFP-Dual +SMEM cand +strip=3328`, 262K auto)** | **262K (`262,144`)** | **4,359** | **3,677** | **192.3** | **1,001.3** | **136.6** | **20.6 / 95.2 / 12.7** |
| **Round 3 (`+bar.sync norm +balanced short strips`, 262K auto)** | **262K (`262,144`)** | **4,409** | **3,704** | **192.3** | **1,001.8** | **136.5** | **20.6 / 95.2 / 12.7** |
| **Round 3 + opt-in `BASALT_STQ_UGU_BF16=1` (`-52 MiB`, KLD `0.03608`)** | **262K (`262,144`)** | **4,430** | **3,719** | 182.2* | **1,006.4** | **138.2** | *diff seed1 sample |

### Hardware Ceiling & Decode Plateau Verdict (Round 3 Nsight Audit)

PDL-adjusted exclusive/shared GPU timeline analysis (`nsys --cuda-graph-trace=node`) confirms single-stream decode has reached the RTX 5080 GDDR7 physical bandwidth plateau (~880 GB/s real device-copy ceiling):

- **Target STQ `ws16` (`65.4%` of GPU wall time):** `gate+up` runs at **`835 GB/s` (95% of real GDDR7 ceiling)**, `ffn_down + attn_o` at **`827 GB/s` (94%)**, `attn_qgkv` at **`760 GB/s` (86%)**.
- **Target + Drafter LM head `wgemm` (`7.9%`):** **`886 GB/s` (98% of real GDDR7 ceiling)**.
- **Three consecutive Round 3 decode levers tested and rejected (cleanly reverted):**
  1. `stq_dense_ws16_b16` / `ws32_b16` (16-row CTAs for 84-SM balance on 208/272-CTA grids): `192.1 -> 191.9 / 190.9 tok/s` (`-0.1%` to `-0.7%`; 40 SMs already saturate GDDR7 during tail waves, and splitting 32-row contiguous `pair_tiles` bursts regressed `attn_qgkv` by `+4.5 us/layer`).
  2. `nvfp3_dual` K-block-major coalesced `Q8_1` + `NW=8` on `gx <= 416`: `191.5 -> 188.8 tok/s` (`-1.4%`; extra inner-loop branches and scattered writes outweighed L1 coalescing).
  3. `nvfp3_dual` hardware `cvt.rn.f16x2.e4m3x2` + 2-step bit-spread unpack + PDL overlap (`-56` to `-80` SASS ops/tile): `192.4 / 192.5 -> 192.4 / 192.2 tok/s` (`±0.1%`, inside noise since drafter GEMMs are only `8.4%` of total decode).

### Real Filled-Context Depth Curve (Live `262K` Server, `--kv int8 --kv-resident auto`, PCIe 4.0 x16 Riser)

Measured end-to-end over HTTP (`/v1/chat/completions`, `reasoning_effort=low`, `temp=0`, 320-token technical summary + mid-context secret needle recall):

| Filled Context | Exact Prompt Tokens | Wall Prefill | Wall Decode | Needle Recall |
|---|---:|---:|---:|:---:|
| ~16K | 16,587 | 3,989 tok/s (4.16 s) | **138.0 tok/s** | PASS |
| ~60K | 59,788 | 3,680 tok/s (16.25 s) | **105.8 tok/s** | PASS |
| ~120K | 119,188 | 3,006 tok/s (39.65 s) | **92.5 tok/s** | PASS |
| ~190K | 189,388 | 2,483 tok/s (76.26 s) | **61.6 tok/s** | PASS |

### DFlash Compression & Tree Ablation (64K `int8`, `verify=64`)

| Experiment | Drafter Weight Delta | `tg conv` | `tg struct` | `tg prose` | Notes |
|---|---:|---:|---:|---:|---|
| `nvfp3` (`16K auto`, `verify=32`) | `-673 MiB` | 181.8 | 940.5 | 129.3 | Tight on 1.44 GiB crowded desktop (`59K` max `int8`) |
| **`nvfp25_mix` (`verify=64`, `tree=16`)** | **`-830 MiB`** | **184.4** | **1,003.5** | **131.0** | **Winner: fits 83K pure VRAM `int8` / 262K `auto` + vision** |
| `nvfp25` (`verify=64`, `tree=16`) | `-909 MiB` | 178.4 | 1,001.7 | 127.4 | Extra +79 MiB VRAM (`94K` pure `int8` / `148K` `nvfp4`) |
| `nvfp25` (`verify=64`, `graph=0` vs `1` at `32K`) | `-909 MiB` | 176.8 -> 178.7 | 965.4 -> 970.7 | 126.2 -> 127.7 | Solo CUDA graph wins +0.5% to +1.1% across all 3 |
| `nvfp25` (`verify=64`, `tree=24` / `32`) | `-909 MiB` | 163.1 / 160.2 | 953.5 / 756.7 | 113.0 / 109.7 | More accepted tok/step (`4.28` / `4.48`), but STQ tile jump at `T>16` makes `tree=16` optimal |

## Qualification & Quality Verification

1. **100% Bitwise Greedy Parity (`--spec 0` vs `--spec 16 nvfp25_mix + verify=64 + graph=1`, verified on Round 3):**
   - **4/4 prompts (1,024 / 1,024 tokens) 100% bit-for-bit identical** (coding, math, JSON, prose), running **2.97×–4.74× faster** (`311.7 tok/s` math, `232.7 tok/s` JSON, `195.0 tok/s` prose).
2. **Official `basalt-quality-v2` BF16 Smoke Gate (`20,894` assistant rows, `21` convs vs `ref_glimmer15_bf16_assistant.safetensors`):**
   - `--kv int8 --spec 0` (stock): `KLD mean 0.036354`, `median 0.000970`, `Top-1 94.26%`, `PPL ratio 1.041483`.
   - `--kv int8 --spec 16` (`nvfp25_mix + verify=64 + strip=3328`, FP32 `u_gu`): **`KLD mean 0.036354`, `median 0.000970`, `Top-1 94.26%`, `PPL ratio 1.041483`** (**0.000000 delta** — far cleaner than Meta's official NVFP4 `0.0493` / `93.09%`!).
   - `--kv int8 --spec 16` (`+ BASALT_STQ_UGU_BF16=1`): **`KLD mean 0.036081`, `Top-1 94.30%`, `PPL ratio 1.041182`** (`-0.000273` closer to BF16 reference, `-52 MiB` VRAM, `+37/+25` tok/s prefill!).
   - `--kv nvfp4 --spec 16`: `KLD mean 0.043658`, `Top-1 93.61%` -> **rejected in favor of `--kv int8` + `--kv-resident auto`**.
3. **Official Harbor + Pi Terminal-Bench 2.0 (`terminal-bench-sample@2.0`, 5 tasks, live 262K server, `effort=xhigh`):**
   - **Score: `4 / 5 = 80.0%` (`0.800` Mean, 0 errors, 15m 14s total, `6.02M` input tokens @ `97.5%` prefix cache hit, `51.1K` output tokens):**
     - `build-cython-ext`: **PASS (1.0)** (`7m 31s`)
     - `chess-best-move`: **PASS (1.0)** (`2m 20s`)
     - `configure-git-webserver`: **FAIL (0.0)** (`2m 38s`)
     - `fix-code-vulnerability`: **PASS (1.0)** (`1m 34s`)
     - `log-summary-date-ranges`: **PASS (1.0)** (`1m 08s`)
4. **Hard Coding & Long-Context Eval (`eval_coding_hard.py`):**
   - **Pillar 3 (Code Review — 3 planted bugs + 1 clean control):** **`10/10 (100.0%)`** at `171–243 tok/s`.
   - **Pillar 4 (`35,217`-token cross-file contradiction + strict JSON):** **`10/10 (100.0%)`** at **`4,069 tok/s` prefill / `377.7 tok/s` decode** (`11.28 s` total wall time).
4. **Multimodal, Long-Context Needle & Universal System Prompt Guard (`serve/service_prompt.py`):**
   - `/v1/models` reports `input_modalities: ["text", "image", "video"]` with FFmpeg 9 shared DLLs (`avformat-63.dll`).
   - Live Image Vision (**PASS**, `0.89 s`), Native Video `video_url` (**PASS**, `1.34 s`, exact RGB colors + words in chronological order), `81,377`-token needle recall on `262K` `--kv-resident auto` (**PASS**, `24.36 s`), and Server-Side Local System Prompt Guard (`BASALT_SYSTEM_PROMPT_FILE`, hot-reloaded by mtime, injects exact model alias `muse-glimmer-1.5-30b-stq35`, **PASS**, `0.97 s`) all verified live on `127.0.0.1:8080`.

## Production Launch Recipe

```json
{
  "version": 2,
  "models": [
    {
      "model": "C:/models/basalt-upstream/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt",
      "alias": "muse-glimmer-1.5-30b-stq35",
      "kv": "int8",
      "kv-resident": "auto",
      "max-context": 262144,
      "vision": "dynamic",
      "media-cache": true,
      "video-max-tokens": 4096,
      "max-running": 1,
      "spec": 16,
      "vram-reserve-mib": 192
    }
  ],
  "server": { "port": 8080 }
}
```

```bat
set "BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix"
set "BASALT_MUSEGLIMMER_DFLASH_GRAPH=1"
set "BASALT_MUSEGLIMMER_VERIFY_ROWS=64"
set "BASALT_CAND_SMEM=1"
set "BASALT_STQ_GU_STRIP=3328"
set "BASALT_SYSTEM_PROMPT_FILE=D:\inference-launchers\local-system-prompt.txt"
basalt.exe serve --config basalt_config_stq35_production.json
```
