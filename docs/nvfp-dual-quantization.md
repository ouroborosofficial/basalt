# NVFP-Dual: Dual-Grid Scale-Bit Quantization (`NVFP3-DUAL` & `NVFP2.5-DUAL`)

> **Name:** **NVFP-Dual** (*Dual-Grid Scale-Bit Quantization*)  
> **Formats:** **`NVFP3-DUAL` (`W3.5A8`, 3.50 bpw)** and **`NVFP2.5-DUAL` (`W2.5A8`, 2.50 bpw)**  
> **Reference Implementation:** [`include/basalt/kernels/nvfp3_dual.hpp`](../include/basalt/kernels/nvfp3_dual.hpp), [`src/kernels/cuda/nvfp3_dual.cu`](../src/kernels/cuda/nvfp3_dual.cu)  
> **First Deployed In:** Mistral 5 Nano 95B MTP, Qwen4-35B-A3B DFlash 2, and Muse Glimmer 1.5 30B STQ DFlash 2 on single consumer 16 GB NVIDIA RTX 5080 (Blackwell `sm_120`).

---

## 1. Core Insight: Zero-Overhead Per-Subblock Codebook Switching

Standard micro-scaled 4-bit floating-point quantization (**NVFP4**, E2M1 weights with 16-element micro-scales) stores one 8-bit **FP8 E4M3** scale byte per 16 weights (`0.50 bpw` scale overhead). Because block scales are strictly non-negative, **Bit 7 (the IEEE sign bit) of every micro-scale byte is permanently `0` — wasting 1 full bit per 16 weights (`0.0625 bpw`) across the entire model.**

**NVFP-Dual** reclaims that free sign bit (`odd = sc >> 7`) to dynamically switch every 16-weight subblock between **two complementary non-uniform symmetric codebooks** at **zero extra memory cost**:

1. **Grid 0 (`odd = 0`) — Zero-Centered / Compact Bulk Grid:** optimized for sparse, peaked, or tight Gaussian subblocks where representing `0` cleanly or preserving inner resolution minimizes MSE.
2. **Grid 1 (`odd = 1`) — Interleaved / Outlier-Tail Grid:** shifts quantization levels to half-steps and expands the outer tail by **1.5×–2.0×**, capturing heavy-tailed or outlier-containing subblocks without crushing the remaining 15 weights.

During GPU load-time quantization, every 16-weight subblock searches **`2 grids × 9 scale multipliers = 18` candidates** in parallel (~20 ms total for an entire 5-layer drafter) and selects the exact **MSE-optimal `(grid, UE4M3 scale)`** pair.

Because both grids map to small integers (exact multiples of `0.5` for `NVFP3-DUAL`, exact integers for `NVFP2.5-DUAL`), unpacking 4 weights directly into 4 signed `int8` lanes takes a **single CUDA `PRMT` (`__byte_perm`) instruction** and executes natively on **INT8 Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`)** against `Q8_1` activations (`W3.5A8` / `W2.5A8`).

---

## 2. Exact Format Specifications

Both formats require matrix dimensions `rows % 16 == 0` and `K % 128 == 0` (fused SwiGLU variants require `rows % 32 == 0`). Every matrix carries one host-side FP32 global tensor scale `gscale`, computed from the tensor `amax`:

```text
gscale = max(amax / (6.0 * 448.0), 1e-12)
```

For each 16-weight subblock `(r, sb)` (`sb = k / 16`), the 8-bit micro-scale byte `sc_byte` encodes:
- **Bits `[6:0]`:** 7-bit unsigned **UE4M3** micro-scale `c ∈ [0..126]` (`0x7F` NaN is never emitted).
- **Bit `[7]`:** codebook selector `odd = (sc_byte >> 7) & 1`.
- **Subblock step:** `step = ue4m3_to_f32(c) * gscale`.

### 2.1 `NVFP3-DUAL` (`W3.5A8` — 3.50 bits/weight)

| Plane | Logical Shape | Bits / Weight | Meaning |
|---|---|---:|---|
| `base` | `[rows, K/4]` | `2.00` | 2-bit unsigned magnitude index `m2 ∈ {0,1,2,3}` (4 weights/byte, LSB-first) |
| `hi` | `[rows, K/8]` | `1.00` | 1-bit sign `sgn ∈ {0,1}` (`1` = negative, 8 weights/byte, LSB-first) |
| `sc` | `[rows, K/16]` | `0.50` | `bit[7] = odd`, `bits[6:0] = UE4M3` micro-scale per 16 weights |
| **Total** | | **`3.50 bpw`** | **22.2% smaller than NVFP4 (4.50 bpw); 56.3% smaller than FP8; 78.1% smaller than BF16** |

**Dual E2M1 Sub-Codebooks (exact partition of the 16-level FP4 E2M1 alphabet):**

| `m2` | `odd = 0` (Even / Zero-Center) | `2×` Int8 (`pos` / `neg`) | `odd = 1` (Odd / Wide-Tail) | `2×` Int8 (`pos` / `neg`) |
|---:|---:|---:|---:|---:|
| `0` | `0.0` | `0` / `0` | `±0.5` | `+1` / `-1` |
| `1` | `±1.0` | `+2` / `-2` | `±1.5` | `+3` / `-3` |
| `2` | `±2.0` | `+4` / `-4` | `±3.0` | `+6` / `-6` |
| `3` | `±4.0` | `+8` / `-8` | `±6.0` | `+12` / `-12` |

- **Reconstruction:** `w = (sgn ? -1 : +1) * mag(odd, m2) * ue4m3(sc & 0x7F) * gscale`
- **Tensor Core factor:** Unpacked signed `int8` values represent `2 * w / step ∈ [-12, +12]`, so the epilogue multiplies by `half_gscale = 0.5f * gscale`.
- **Single-`PRMT` unpack (4 weights → 4× `int8`):**
  ```cpp
  const uint32_t pos_lut = odd ? 0x0c060301u : 0x08040200u;
  const uint32_t neg_lut = odd ? 0xf4fafdffu : 0xf8fcfe00u;
  uint32_t i8x4 = __byte_perm(pos_lut, neg_lut, sel); // sel merges 2-bit m2 + 1-bit sgn per lane
  ```
- **Encoder search grid:** `kMult[9] = {0.68, 0.76, 0.84, 0.90, 0.96, 1.00, 1.06, 1.14, 1.24}`, `max_q = odd ? 6.0 : 4.0`.

### 2.2 `NVFP2.5-DUAL` (`W2.5A8` — 2.50 bits/weight)

| Plane | Logical Shape | Bits / Weight | Meaning |
|---|---|---:|---|
| `base` | `[rows, K/4]` | `2.00` | 2-bit signed code `c2 ∈ {0,1,2,3}` (4 weights/byte, LSB-first) |
| `sc` | `[rows, K/16]` | `0.50` | `bit[7] = odd`, `bits[6:0] = UE4M3` micro-scale per 16 weights |
| **Total** | | **`2.50 bpw`** | **44.4% smaller than NVFP4 (4.50 bpw); 84.4% smaller than BF16** |

**Dual Symmetric 2-Bit Codebooks:**

| `c2` | `odd = 0` (Compact Bulk, `thr = 2.0`) | `odd = 1` (Outlier Tail, `thr = 3.5`) |
|---:|---:|---:|
| `0` | `-3` (`0xFD`) | `-6` (`0xFA`) |
| `1` | `-1` (`0xFF`) | `-1` (`0xFF`) |
| `2` | `+1` (`0x01`) | `+1` (`0x01`) |
| `3` | `+3` (`0x03`) | `+6` (`0x06`) |

- **Reconstruction:** `w = code(odd, c2) * ue4m3(sc & 0x7F) * gscale` (direct integer values, no `0.5` factor!).
- **Single-`PRMT` unpack (4 weights → 4× `int8`):**
  ```cpp
  const uint32_t lut = odd ? 0x0601fffau : 0x0301fffdu;
  uint32_t i8x4 = __byte_perm(lut, 0u, sel);
  ```

---

## 3. Hardware-Coalesced 16×64 Tiled Plane Layout

All planes live inside a single 256-byte-aligned GPU arena (`nvfp3_dual_bytes` / `nvfp25_dual_bytes`) and are stored in **16-row × 64-K tile-major order** (exact same byte count as row-major, zero padding waste):

For row `r` (`rb = r >> 4`, `rl = r & 15`) and 16-element subblock `sb = k >> 4` (`kc = sb >> 2`, `s = sb & 3`, `n_kc = K >> 6`):

```cpp
tile_idx        = rb * n_kc + kc;
base_byte_off   = tile_idx * 256 + rl * 16 + s * 4;   // 256 B/tile -> 2 x 128B warp cache lines
hi_byte_off     = tile_idx * 128 + rl *  8 + s * 2;   // 128 B/tile -> 1 x 128B warp cache line
sc_byte_off     = tile_idx *  64 + rl *  4 + s;       //  64 B/tile -> 1 x  64B half-warp cache line
```

**Why this matters on GDDR7 / Blackwell:**
- Row-major `[rows][K/16]` forces a 32-thread warp spanning 8 rows (`g = lane >> 2`) to fetch 8 separate 32-byte L2 sectors for `sc` (`12.5%` efficiency — **8× overfetch**), 8 sectors for `hi` (`25%` efficiency — **4× overfetch**), and 8 sectors for `base` (`50%` efficiency — **2× overfetch**).
- The 16×64 tiled layout maps directly to warp lanes:
  - `ba_w = __ldg(bt + lane)` & `bb_w = __ldg(bt + 32 + lane)` → **2 contiguous 128B lines (`100%` sector util)**
  - `h_w  = __ldg(ht + lane)` → **1 contiguous 128B line for all 16 rows (`100%` sector util)**, broadcast via `__shfl_sync`
  - `s_w  = (lane < 16) ? __ldg(st + lane) : 0u` → **1 contiguous 64B load for all 16 rows (`100%` sector util)**, broadcast via `__shfl_sync`

---

## 4. Branchless Micro-Scale Decode & Kernel Design

### 4.1 1-Add IEEE UE4M3 → FP32 (Zero Constant-Cache Serialization)
```cpp
__device__ __forceinline__ float ue4m3_fast(uint32_t c) {
    c &= 0x7Fu;
    return (c >= 8u) ? __uint_as_float((c << 20) + 0x3C000000u)
                     : ((float) c * 0.001953125f);   // subnormal: c * 2^-9
}
```
Normal 7-bit UE4M3 (`exp ∈ [1..15]`, `mant ∈ [0..7]`) shifts its exponent bias from `7` to IEEE FP32's `127` via a single integer add (`120 << 23 = 0x3C000000u`), avoiding shared-memory / constant-cache LUT bank conflicts.

### 4.2 Execution & Occupancy Rules
- **Activations:** `bf16_to_q8_1_kernel` packs BF16 rows `[ncols, K]` into GGML `block_q8_1` (36 B per 32 elements: `fp16 d`, `fp16 s`, `32 × int8`).
- **MMA Tile:** `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` computes 16 output rows × 8 token columns × 16 K elements per instruction; `CT ∈ {1, 2, 4}` handles `ncols ≤ 8`, `≤ 16`, or `> 16` without re-reading weights.
- **4-Warp Launch Geometry:** All MMVQ kernels use **4 warps (`128` threads/block, `__launch_bounds__(128, 6)` for standard MMVQ and `__launch_bounds__(128, 4)` for fused SwiGLU)**. Fused SwiGLU processes its two 16-row halves sequentially (`h = 0, 1`) reusing the same accumulator registers, keeping register usage low (`~78–96` regs instead of `166`) so 4–6 CTAs stay resident per SM.
- **Fused `SwiGLU → Q8_1`:** `nvfp3_dual_mmvq_swiglu_q8_1` and `nvfp25_dual_mmvq_swiglu_q8_1` compute `silu(gate * x) * (up * x)` for 32 output rows in shared memory and immediately emit packed `block_q8_1` directly for the `down` projection, eliminating an entire global-memory round-trip and activation-quantize launch per MLP layer.
- **Zero-Re-Download Load-Time Transcoding:** Supported directly from GPU-staged `MXFP8`, `NVFP4_PLANES`, `BF16`, and `Q8_0` sources (`nvfp3_dual_from_*`, `nvfp25_dual_from_nvfp4_planes`), plus `nvfp3_dual_to_mxfp8` for chunked prefill interoperability.

---

## 5. Framework & Playbook: Applying NVFP-Dual to Future Models

Use this 5-step recipe whenever porting **NVFP-Dual** to a new model, speculative drafter (DFlash 2, EAGLE, MTP), or consumer-VRAM deployment:

### Step 1 — Decide Where to Apply It (Target-Lossless vs. Lossy)
- **Best First Target (100% Target-Lossless):** **Speculative drafters & MTP heads** (`DFlash 2`, `EAGLE`, `MTP`). Because the full target model verifies every draft token via exact rejection sampling, compressing the drafter changes **zero** target logits (`0.000000` KLD delta, `100%` bitwise greedy parity) while reclaiming `500 MiB – 1.2 GiB` of VRAM for KV cache and cutting drafter memory traffic.
- **Sensitivity Tiering Recipe (`nvfp25_mix`):**
  1. **Keep native** (`NVFP4` / `BF16`): small prompt-path or residual-tap projections (`attn_k`, `attn_v`, `fc` taps, `lm_head`, norms).
  2. **`NVFP3-DUAL` (3.50 bpw):** medium-sensitivity projections — `attn_q`, `attn_o`, `ffn_down`, and dynamic convolution projections (`conv_a`, `conv_f`, typically stored in BF16 → **4.6× VRAM reduction!**).
  3. **`NVFP2.5-DUAL` (2.50 bpw):** high-width, high-redundancy projections — `ffn_gate` and `ffn_up`, paired with **`nvfp25_dual_mmvq_swiglu_q8_1`** so `down` reads packed `Q8_1` directly.
  4. **Host-map + SMEM-cache lookup tables:** any large vocab-indexed BF16 selector/auxiliary tables (`selector.pred`/`succ`) go into pinned host-mapped RAM (`cudaHostAllocMapped`) and are fetched once per unique candidate into shared memory via coalesced `uint4` bursts (`candidate_pairs_tree_smem_kernel`).
- **Single-Slab Packing:** Compute exact slab size (`nvfp3_dual_bytes` / `nvfp25_dual_bytes` aligned to 256 B) up front, allocate **one** `cudaMalloc` slab for the entire drafter (eliminating per-tensor 2 MiB VMM rounding overhead — typically `-40 to -80 MiB`), and reuse a **single** temporary staging buffer (`max_stage`) freed immediately after load-time quantization finishes.

### Step 2 — Check Shape Constraints
- Ensure `rows % 16 == 0` (`rows % 32 == 0` for fused SwiGLU) and `K % 128 == 0`.
- Allocate a single reusable scratch `act_q8` buffer of `native_q8_1_bytes(max_K, max_R)` bytes (typically `< 1 MiB`), and alias `act_h` for the fused SwiGLU `Q8_1` output (`native_q8_1_bytes(n_ff, max_R)`).

### Step 3 — Wire Load-Time Quantizer + Self-Test
1. Call `basalt::kernels::nvfp3_dual_selftest(err)` once per process before quantizing any weights. It verifies quant RMSE, `to_mxfp8` round-trip, `ncols ∈ {1, 5, 16, 32}` parity, `col0` bitwise invariance across batch sizes, `mmvq_multi`, and both `NVFP3` and `NVFP2.5` fused `SwiGLU → Q8_1` outputs.
2. Add an env switch (`off | sel | nvfp4 | nvfp3 | nvfp25_mix | nvfp25`) so every tier can be A/B benchmarked cleanly against stock weights.
3. For each tensor:
   ```cpp
   const uint64_t qb = kernels::nvfp25_dual_bytes(rows, K); // or nvfp3_dual_bytes
   uint8_t* dst = take_slab(qb);
   float out_gs = 1.0f;
   kernels::nvfp25_dual_from_nvfp4_planes(d_stage, src_gscale, rows, K, dst, &out_gs, qst);
   auto p = kernels::nvfp25_dual_split(dst, rows, K);
   ```

### Step 4 — Wire Dispatch in Forward Pass
- Keep `DraftOps` / model ops CUDA-graph-capturable (`pdl_wait()` compatible, zero host syncs during forward):
  - Single projection: `nvfp3_dual_quantize_bf16_to_q8_1` → `nvfp3_dual_mmvq` (or `nvfp25_dual_mmvq`).
  - Shared-input projections (`Q+K+V` or `ConvA`/`Q`): fuse into one launch with `nvfp3_dual_mmvq_multi`.
  - MLP: `nvfp3_dual_quantize_bf16_to_q8_1` → `nvfp25_dual_mmvq_swiglu_q8_1` → `nvfp3_dual_mmvq` (`down`, reading `act_h` directly with no intermediate quantize!).

### Step 5 — Mandatory Qualification Gates
Before shipping NVFP-Dual on a new model:
1. **Unit self-test:** `nvfp3_dual_selftest` PASS.
2. **Draft acceptance check:** Compare acceptance rate across `conv`, `struct`, `prose` fixtures against stock drafter (target: `< 1%` acceptance delta while reclaiming VRAM and matching or beating wall-clock tok/s).
3. **Target losslessness check (if on drafter/MTP):** Verify **100% bitwise greedy token parity** (`--spec 0` vs `--spec N`) and **`0.000000` KLD delta** against the BF16 reference (`basalt-quality-v2`).
4. **Nsight Systems check (`--cuda-graph-trace=node`):** Confirm `nvfp3_dual_mmvq` and `nvfp25_dual_mmvq_swiglu` achieve high GDDR7 bandwidth utilization and low exclusive time per step.
