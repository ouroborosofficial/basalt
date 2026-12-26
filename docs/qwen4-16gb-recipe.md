# Recipe: Qwen4-35B-A3B on a 16 GB GPU — agentic speed with full vision and video

A **35B-parameter MoE serving at 300-850 tok/s decode with image and video input on a single 16 GB
consumer GPU** — upstream Basalt, one config file, no cloud. This is the throughput tier of the two
recipes here (Mistral 5 Nano EXL3 is the quality-per-memory tier); for agentic coding traffic it is
the fastest thing we have measured on this card.

Validated on an RTX 5080 (16 GB) + 62 GB RAM, Ryzen 9 9950X3D, Windows 11, 2026-12-20.

## Numbers first

| measure | this recipe | notes |
|---|---:|---|
| decode, structured/JSON output | **846.9 tok/s** | the agentic-tooling shape |
| decode, conversational | **363.3 tok/s** | |
| decode, prose | **302.0 tok/s** | |
| prefill, 16k prompt | **13,691 tok/s** | agentic loops feel instant |
| prefill, 64k prompt | **18,332 tok/s** | |
| production context | **262,144 tokens** | per-conversation cap, elastic pool |
| modalities | text + image + video | video ingestion ~1.5 s for a 30 s clip |
| footprint | 34.4 GB pack | ~15.1 GiB VRAM + ~23 GiB RAM working set |

The decode/prefill rows above are the **standardized community-bench measurements**, submitted to
the upstream community table ([run file](community/runs/qwen4-35b-a3b/016ff5aa8a1b.json), fixed
`--kv int8` comparability preset, not the production config). Production nvfp4 decode measures the
same within noise. This is not a self-reported number — the methodology is fixed by the bench and
the row is reviewable in the linked upstream PR.

## Why it works

Qwen4-35B-A3B activates only ~3.5B parameters per token, and the recipe leans into every structural
advantage upstream Basalt already has:

1. **NVFP4 weights end to end** — the pack is a GPTQ-NVFP4 conversion; the card reads half the bytes
   per parameter of an int8-class quant. Measured effective bandwidth on card ~800 GB/s: decode is
   weight-read-bound, and lighter weights *are* the speed.
2. **Hybrid drafting (the upstream `dmtp` default)** — MTP drafts the first token, the in-pack
   DFlash 2 section drafts the block behind it. Structured output hits 93.8% draft acceptance,
   which is why JSON-shaped agentic traffic decodes at 800+.
3. **nvfp4 KV cache** — 7.0 KB/token vs int8's 11.8. On this engine it is not just smaller, it is
   *faster than int8 in direct measurement* — do not "upgrade" the cache to int8. It is what makes
   262k context practical on 16 GB alongside vision transients and 8 request slots.
4. **`vision: dynamic`** — the encoder lives in RAM until an image or video arrives, so vision
   costs nothing between media requests. Video is real: server-side decode, temporal order intact,
   18 px screen text reads correctly at `fps: 0.5`.
5. **CPU/RAM as a tier, not a bottleneck** — experts that don't fit on the card evaluate on the
   host in parallel with GPU compute; the decode window is 87% pure GPU verify time and the host
   pipeline totals ~0.5 ms of 8.4 ms. There is no host-side optimization left on the table.

## Using it

Pack: [`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt)
(heretic abliterated conversion, DFlash2-v07 drafting weights in-pack; SHA-256
`abe9b29f…5a12` verified against the production copy). The official non-abliterated conversion
performs identically in the hard-coding harness (57/73 vs 56/73) if you prefer it.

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
      "ple-io": "direct",
      "max-running": 8,
      "video-max-tokens": 4096
    }
  ],
  "server": { "port": 8080 }
}
```

Notes on the knobs:

- `kv: nvfp4` is the context enabler, not an incidental optimization. fp16 or int8 KV does not
  leave a workable layout at 262k on this card.
- `drafter` and `spec` are deliberately absent — the upstream `dmtp` hybrid default at window 8
  outperforms pure MTP on tool-call-shaped traffic by ~10%.
- `ple-io: direct` reads the n-gram table from SSD instead of pinning +10.7 GiB in RAM.
- `video-max-tokens 4096` — the server rescales frames to fit; for screen recordings pass
  `fps: 0.5` in the `video_url` part so small text survives.
- Video needs the FFmpeg **shared** DLLs beside the vision sidecar (avcodec-63 & co. from a
  full-shared ffmpeg build); without them video silently disappears from the modality list.

## Minimum hardware — read before you download 34 GB

| resource | reference host | floor | why |
|---|---:|---:|---|
| VRAM | 16 GiB | ~12 GiB (est.) | measured 15.1 GiB after load at this config; less means fewer expert slots and KV headroom — it degrades gracefully but slows |
| RAM | 62 GiB | **32 GiB workable**, 48+ recommended | ~23 GiB working set at this config. This is the 32-GB-friendly recipe of the two here — Mistral 5 Nano does **not** fit 32 GB at interactive speed |
| CPU | 9950X3D | modern 8+ cores | host experts ride in parallel with the GPU; a slow CPU caps concurrency more than solo speed |
| storage | NVMe | NVMe | the pack is memory-mapped; the n-gram table reads per-token rows from disk by design |
| host link | PCIe 4.0 x16 | PCIe 3.0 x16 tolerable | 28.8 GB/s measured host-to-device |

## Honest limitations

- Greedy output is **not bit-reproducible run to run**: adaptive expert placement shifts NVFP4
  rounding mid-generation. It is documented upstream behavior, not a bug — never diff-test raw
  text, use repeat distributions for quality claims.
- The abliteration is a fine-tune choice, not free lunch: it measures parity on hard-coding and
  zero refusals on the validation corpus, nothing broader.
- 262,144 is the production cap we measure, not the checkpoint's architectural ceiling
  (1,048,576 positions) — the larger ceiling is untested on 16 GB and almost certainly impractical.
- The decode figures are single-user focused workload at production sampling. Eight saturated
  concurrent slots share the same card — concurrency numbers are workload-dependent and not
  claimed here.
