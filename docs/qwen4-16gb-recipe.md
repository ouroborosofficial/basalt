# Recipe: Qwen4-35B-A3B on a 16 GB GPU — Basalt v0.11.0+ (`spec: 32`, vision + video, up to 1M)

A **35B-parameter MoE serving at 406–1,622 tok/s decode with image, video, and 8-slot concurrency on
a single 16 GB consumer GPU** — Basalt **v0.11.0+**, one config file, no cloud. This is the
throughput tier alongside the [Mistral 5 Nano Heretic EXL3 recipe](mistral5-exl3-16gb-recipe.md)
(the 95B quality-per-memory tier).

Full evidence logs and detailed methodology live in the dedicated recipe repository:
[ouroborosofficial/qwen4-35b-16gb-recipe](https://github.com/ouroborosofficial/qwen4-35b-16gb-recipe).

Validated 2026-12-26 on: RTX 5080 (16 GB, PCIe 4.0 x16 via riser, 28.9 GB/s H2D), Ryzen 9 9950X3D,
62 GiB DDR5-6000, Windows 11, Basalt `v0.11.0+` (`4a377292bb`).

## Numbers first (v0.10.0 → v0.11.0+ optimized)

| measure | v0.10.0 | **v0.11.0+ (`spec: 32`, `mr8`)** | notes |
|---|---:|---:|---|
| decode — structured/JSON (fixture) | 810 *(849 paired)* | **1,622 tok/s** *(1,628 warm)* | **2.0×** — lossless 32-row verify (`99.1%` acc) |
| decode — uniform JSON 3K (HTTP e2e) | 728 / 788 | **1,403 / 1,659 / 1,659 tok/s** | **2.1×** real client e2e (`1,714` decode-phase) |
| decode — conversational (fixture) | 370 *(373 paired)* | **406 tok/s** *(412 warm)* | `+9–10%` |
| decode — prose (fixture / cold HTTP e2e) | 298 / 222 | **323 / 316–335 tok/s** | `+8.5%` / `+42–51%` |
| prefill — warm 16k unique | ~18.4–19.0k | **22.9–24.2k tok/s** engine | startup ready `17–21 s → 11–13 s` |
| concurrency — 8 agents @ 2k / 32k / 64k | 861 / 671 / 398 ⚠ | **876 / 730 / 593 tok/s** | **+48.8% at 64K×8** (cliff eliminated) |
| deep single-stream — 258K (production cap) | 225–268 (med 249) | **260–273 tok/s e2e** *(269–291 eng)* | `20.3k` ingest, 50% needle PASS |
| near-1M probe — 980K (raised-cap test) | 77.7 s · 142.9 e2e | **67.5 s · 154.8 tok/s e2e** | `-10.3 s` ingest, 50% needle PASS |
| modalities & abliteration | text + image + video | **text + image + video** · **0/5 refusals** | 30s video `1.25 s` cold / `0.09 s` warm (`media-cache`) |
| footprint | 34.4 GB pack | **~15.1 GiB VRAM + ~23–29 GiB RAM** | GPTQ-NVFP4 (KLD 0.0467), DFlash2 in-pack |

## Key 16 GB v0.11.0+ findings

1. **Always pair `spec: 32` with `max-running: 8` (or `4`) on 16 GB:** with `max-running: 1`,
   Basalt's 16 GB heuristic clamps verify windows to 8 rows (`"32 would leave experts out of VRAM"`,
   stuck at `902 tok/s`). With `max-running: 8`, 32-row batch windows are allocated anyway, so
   `spec: 32` unlocks `1,622 tok/s` for only **4 GPU expert slots (6.6 MiB VRAM)**.
2. **Keep `kv: nvfp4` (resident, NOT `kv-resident` and NOT `int8`):** `kv: nvfp4` beats `int8` by
   `+9.4%` on conv and warm prefill at 41% less VRAM. Adding `kv-resident` disables GPU-KV 32-row
   verification (`1,622 → 872 tok/s`, `-46%`).
3. **Enable `media-cache: true`:** cuts repeat image TTFT to `0.05 s` and repeat 30s/60s video TTFT
   to `0.09–0.10 s` with zero standing VRAM cost under `vision: dynamic`.
4. **Stay on GPTQ-NVFP4 over `STQ-3.000bpw-16GB`:** `STQ-3.000bpw-16GB` fits 100% in 16 GB VRAM
   but raises KLD to `0.1117` (~2.4× GPTQ-NVFP4's `0.0467`), drops top-1 to `91.95%`, is not
   abliterated, and loses native Blackwell FP4 tensor-core decode.

## Using it

Pack: [`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt)
(34.40 GB, GPTQ-NVFP4, DFlash2 in-pack, Heretic abliterated).

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2-v07.basalt",
      "alias": "qwen4",
      "kv": "nvfp4",
      "max-context": 262144,
      "vision": "dynamic",
      "media-cache": true,
      "ple-io": "direct",
      "max-running": 8,
      "spec": 32,
      "video-max-tokens": 4096
    }
  ],
  "server": { "port": 8080 }
}
```

Video input requires the FFmpeg 9 **shared** DLLs (`avcodec-63.dll`, `avformat-63.dll`,
`avutil-61.dll`, `avdevice-63.dll`, `avfilter-12.dll`, `swresample-7.dll`, `swscale-10.dll`)
beside `basalt-vision.exe` (verify with `basalt doctor`). For screen recordings pass `fps: 0.5` in
the `video_url` content part.
