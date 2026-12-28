// src/kernels/cuda/nvfp3_dual.cu - NVFP-Dual (Dual-Grid Scale-Bit Quantization) CUDA implementation.
//
// Full specification & porting playbook: docs/nvfp-dual-quantization.md.
// Architecture summary:
//   1. Repurposes unused Bit 7 of each 16-weight UE4M3 micro-scale (`odd = sc >> 7`) to switch between two symmetric
//      codebooks per subblock at zero memory overhead, chosen via on-GPU MSE search (2 grids x 9 scale multipliers):
//        - NVFP3-DUAL   (3.50 bpw, W3.5A8): Even {0,+-1,+-2,+-4} vs Odd {+-0.5,+-1.5,+-3,+-6} (1-PRMT -> 2*E2M1 int8).
//        - NVFP2.5-DUAL (2.50 bpw, W2.5A8): Compact {-3,-1,+1,+3} vs Outlier {-6,-1,+1,+6}    (1-PRMT -> exact int8).
//   2. Stores all planes in 16-row x 64-K tiled layout (`nv_tile_{base,hi,sc}_off`) for 100% coalesced 128B/64B warp
//      cache-line loads with zero byte overhead vs row-major.
//   3. Executes 4-warp (128-thread) int8 Tensor Core MMVQ (`mma.m16n8k16.s32.s8.s8.s32`) with branchless 1-add IEEE
//      UE4M3 scale decode (`ue4m3_fast`) and fused SwiGLU->Q8_1 MLP output quantization.
//   4. Load-time GPU transcoders support MXFP8, NVFP4_PLANES, BF16, and Q8_0 sources; `nvfp3_dual_selftest()` validates
//      every quantizer, `to_mxfp8` round-trip, MMVQ parity, and fused SwiGLU->Q8_1 exactness.
#include "basalt/kernels/nvfp3_dual.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace basalt::kernels {

namespace {

constexpr int kMxBlock = 132;   // 4 UE8M0 scales + 128 E4M3 bytes per 128 values
constexpr int kQ80Block = 34;   // 2B fp16 d + 32B int8 qs per 32 values

// 16-row x 64-K tiled plane offsets for NVFP3-DUAL & NVFP2.5-DUAL (identical byte size to row-major, 100% coalesced
// single-cache-line warp loads: base = 2x128B, hi = 1x128B, sc = 1x64B per 16x64 tile).
__host__ __device__ __forceinline__ int64_t nv_tile_base_off(int64_t r, int64_t sb, int64_t K) {
    const int64_t n_kc = K >> 6;
    return ((r >> 4) * n_kc + (sb >> 2)) * 256 + (r & 15) * 16 + (sb & 3) * 4;
}
__host__ __device__ __forceinline__ int64_t nv_tile_hi_off(int64_t r, int64_t sb, int64_t K) {
    const int64_t n_kc = K >> 6;
    return ((r >> 4) * n_kc + (sb >> 2)) * 128 + (r & 15) * 8 + (sb & 3) * 2;
}
__host__ __device__ __forceinline__ int64_t nv_tile_sc_off(int64_t r, int64_t sb, int64_t K) {
    const int64_t n_kc = K >> 6;
    return ((r >> 4) * n_kc + (sb >> 2)) * 64 + (r & 15) * 4 + (sb & 3);
}

__device__ __forceinline__ float ue8m0_to_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = (u == 0u) ? 0x00400000u : bits;
    bits = (u == 0xFFu) ? 0u : bits;
    return __uint_as_float(bits);
}

// Branchless 1-add IEEE UE4M3 -> FP32 conversion (zero constant-cache serialization across threads!):
// Normal UE4M3 (c >= 8): exp in 1..15, mant in 0..7 -> IEEE exp = exp + 120 -> (c << 20) + 0x3C000000u.
// Subnormal UE4M3 (c < 8): c * 2^-9. (0x7F is NaN -> never emitted by quantizer, safe as 0.0f.)
__device__ __forceinline__ float ue4m3_fast(uint32_t c) {
    c &= 0x7Fu;
    return (c >= 8u) ? __uint_as_float((c << 20) + 0x3C000000u) : ((float) c * 0.001953125f);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t c) {
    const uint32_t u = c & 0x7Fu;
    const float v = (u == 0x7Fu) ? 0.0f : ue4m3_fast(u);
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    if (v <= 0.0f) return 0u;
    const float clamped = fminf(v, 448.0f);
    uint8_t c = (uint8_t) __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
    if (c > 0x7Eu) c = 0x7Eu;
    return c;
}

__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax) {
    if (amax <= 0.0f) return 0u;
    const float s = amax / 448.0f;
    uint32_t bits = __float_as_uint(s);
    int exp = (int) ((bits >> 23) & 0xFFu);
    if ((bits & 0x007FFFFFu) != 0u) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return (uint8_t) exp;
}

__device__ __forceinline__ uint32_t atomicMaxFloatBits(uint32_t* addr, float val) {
    const uint32_t b = __float_as_uint(fabsf(val));
    return atomicMax(addr, b);
}

// Shared device MSE-optimal 16-element NVFP3-DUAL sub-block encoder (9 scales x Even/Odd E2M1).
__device__ __forceinline__ void encode_subblock_16(const float (&w)[16], float bmax, float gscale,
                                                   uint8_t* dst_base_4, uint8_t* dst_hi_2, uint8_t* dst_sc_1) {
    if (bmax == 0.0f || gscale <= 0.0f) {
        *dst_sc_1 = 0u;
        *reinterpret_cast<uint32_t*>(dst_base_4) = 0u;
        *reinterpret_cast<uint16_t*>(dst_hi_2) = 0u;
        return;
    }

    constexpr float kMult[9] = {0.68f, 0.76f, 0.84f, 0.90f, 0.96f, 1.00f, 1.06f, 1.14f, 1.24f};

    float best_err = 1e38f;
    uint8_t best_sc_byte = 0u;
    int best_odd = 0;
    float best_step = 1.0f;

    for (int odd = 0; odd < 2; ++odd) {
        const float max_q = odd ? 6.0f : 4.0f;
        const float raw_s = bmax / (max_q * gscale);
        uint8_t prev_code = 255u;
        for (int mi = 0; mi < 9; ++mi) {
            uint8_t code = f32_to_ue4m3(raw_s * kMult[mi]);
            if (code == 0u) code = 1u;
            if (code == prev_code) continue;
            prev_code = code;
            const float step = e4m3_to_f32(code) * gscale;
            const float inv_step = 1.0f / step;
            float err = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float av = fabsf(w[i]) * inv_step;
                float qm;
                if (odd == 0) {
                    qm = (av < 0.5f) ? 0.0f : (av < 1.5f) ? 1.0f : (av < 3.0f) ? 2.0f : 4.0f;
                } else {
                    qm = (av < 1.0f) ? 0.5f : (av < 2.25f) ? 1.5f : (av < 4.5f) ? 3.0f : 6.0f;
                }
                const float diff = fabsf(w[i]) - qm * step;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_odd = odd;
                best_step = step;
                best_sc_byte = (uint8_t) (code | (odd ? 0x80u : 0x00u));
            }
        }
    }

    const float inv_step = 1.0f / best_step;
    uint32_t base_word = 0u;
    uint16_t hi_word = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float av = fabsf(w[i]) * inv_step;
        uint32_t m2;
        if (best_odd == 0) {
            m2 = (av < 0.5f) ? 0u : (av < 1.5f) ? 1u : (av < 3.0f) ? 2u : 3u;
        } else {
            m2 = (av < 1.0f) ? 0u : (av < 2.25f) ? 1u : (av < 4.5f) ? 2u : 3u;
        }
        const uint32_t sgn = (w[i] < 0.0f) ? 1u : 0u;
        base_word |= (m2 << (2 * i));
        hi_word |= (uint16_t) (sgn << i);
    }

    *dst_sc_1 = best_sc_byte;
    *reinterpret_cast<uint32_t*>(dst_base_4) = base_word;
    *reinterpret_cast<uint16_t*>(dst_hi_2) = hi_word;
}

// Shared device MSE-optimal 16-element NVFP4 (full 16-level E2M1) sub-block encoder.
__device__ __forceinline__ void encode_subblock_16_nv4(const float (&w)[16], float bmax, float gscale,
                                                       uint8_t* dst_codes_8, uint8_t* dst_sc_1) {
    if (bmax == 0.0f || gscale <= 0.0f) {
        *dst_sc_1 = 0u;
        *reinterpret_cast<uint2*>(dst_codes_8) = make_uint2(0u, 0u);
        return;
    }
    constexpr float kMult[9] = {0.72f, 0.80f, 0.86f, 0.92f, 0.96f, 1.00f, 1.05f, 1.12f, 1.20f};
    const float raw_s = bmax / (6.0f * gscale);
    float best_err = 1e38f;
    uint8_t best_code = 1u;
    float best_step = 1.0f;
    uint8_t prev_code = 255u;

    for (int mi = 0; mi < 9; ++mi) {
        uint8_t code = f32_to_ue4m3(raw_s * kMult[mi]);
        if (code == 0u) code = 1u;
        if (code == prev_code) continue;
        prev_code = code;
        const float step = e4m3_to_f32(code) * gscale;
        const float inv_step = 1.0f / step;
        float err = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float av = fabsf(w[i]) * inv_step;
            const float qm = (av < 0.25f) ? 0.0f : (av < 0.75f) ? 0.5f : (av < 1.25f) ? 1.0f
                           : (av < 1.75f) ? 1.5f : (av < 2.50f) ? 2.0f : (av < 3.50f) ? 3.0f
                           : (av < 5.00f) ? 4.0f : 6.0f;
            const float diff = fabsf(w[i]) - qm * step;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_code = code;
            best_step = step;
        }
    }

    const float inv_step = 1.0f / best_step;
    uint32_t lo32 = 0u, hi32 = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float av = fabsf(w[i]) * inv_step;
        const uint32_t m3 = (av < 0.25f) ? 0u : (av < 0.75f) ? 1u : (av < 1.25f) ? 2u
                          : (av < 1.75f) ? 3u : (av < 2.50f) ? 4u : (av < 3.50f) ? 5u
                          : (av < 5.00f) ? 6u : 7u;
        const uint32_t nib = m3 | ((m3 > 0u && w[i] < 0.0f) ? 8u : 0u);
        if (i < 8) lo32 |= (nib << (4 * i));
        else hi32 |= (nib << (4 * (i - 8)));
    }
    *dst_sc_1 = best_code;
    *reinterpret_cast<uint2*>(dst_codes_8) = make_uint2(lo32, hi32);
}

// Shared device MSE-optimal 16-element NVFP2.5-DUAL sub-block encoder:
// Bit 7 of UE4M3 scale selects Even {-3,-1,+1,+3} vs Odd {-6,-1,+1,+6} 2-bit symmetric codebook.
__device__ __forceinline__ void encode_subblock_16_nv25(const float (&w)[16], float bmax, float gscale,
                                                        uint8_t* dst_base_4, uint8_t* dst_sc_1) {
    if (bmax == 0.0f || gscale <= 0.0f) {
        *dst_sc_1 = 0u;
        *reinterpret_cast<uint32_t*>(dst_base_4) = 0u;
        return;
    }
    constexpr float kMult[9] = {0.68f, 0.76f, 0.84f, 0.90f, 0.96f, 1.00f, 1.06f, 1.14f, 1.24f};
    float best_err = 1e38f;
    uint8_t best_sc_byte = 1u;
    int best_odd = 0;
    float best_step = 1.0f;

    for (int odd = 0; odd < 2; ++odd) {
        const float max_q = odd ? 6.0f : 3.0f;
        const float thr = odd ? 3.5f : 2.0f;
        const float outer = max_q;
        const float raw_s = bmax / (max_q * gscale);
        uint8_t prev_code = 255u;
        for (int mi = 0; mi < 9; ++mi) {
            uint8_t code = f32_to_ue4m3(raw_s * kMult[mi]);
            if (code == 0u) code = 1u;
            if (code == prev_code) continue;
            prev_code = code;
            const float step = e4m3_to_f32(code) * gscale;
            const float inv_step = 1.0f / step;
            float err = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float x = w[i] * inv_step;
                const float qv = (x < -thr) ? -outer : (x < 0.0f) ? -1.0f : (x < thr) ? 1.0f : outer;
                const float diff = w[i] - qv * step;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_odd = odd;
                best_step = step;
                best_sc_byte = (uint8_t) (code | (odd ? 0x80u : 0x00u));
            }
        }
    }

    const float inv_step = 1.0f / best_step;
    const float thr = best_odd ? 3.5f : 2.0f;
    uint32_t base_word = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float x = w[i] * inv_step;
        const uint32_t c2 = (x < -thr) ? 0u : (x < 0.0f) ? 1u : (x < thr) ? 2u : 3u;
        base_word |= (c2 << (2 * i));
    }
    *dst_sc_1 = best_sc_byte;
    *reinterpret_cast<uint32_t*>(dst_base_4) = base_word;
}

// ---------- MXFP8 -> NVFP3-DUAL ----------
__global__ void mxfp8_amax_kernel(const uint8_t* __restrict__ src, int64_t n_blocks, uint32_t* __restrict__ out_amax_bits) {
    float local_max = 0.0f;
    for (int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; bi < n_blocks; bi += (int64_t) gridDim.x * blockDim.x) {
        const uint8_t* blk = src + bi * kMxBlock;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = ue8m0_to_f32(blk[g]);
            if (sc == 0.0f) continue;
            const uint8_t* q = blk + 4 + 32 * g;
            float gmax = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                gmax = fmaxf(gmax, fabsf(e4m3_to_f32(q[j])));
            }
            local_max = fmaxf(local_max, gmax * sc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    __shared__ float smem[8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0 && v > 0.0f) atomicMaxFloatBits(out_amax_bits, v);
    }
}

__global__ void mxfp8_to_nvfp3_dual_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K,
                                           float gscale, uint8_t* __restrict__ dst_base,
                                           uint8_t* __restrict__ dst_hi, uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;

    const int64_t mx_bi = r * (K / 128) + (sb >> 3);
    const int g32 = (int) ((sb & 7) >> 1);
    const int half16 = (int) (sb & 1);
    const uint8_t* blk = src + mx_bi * kMxBlock;
    const float mx_sc = ue8m0_to_f32(blk[g32]);
    const uint8_t* q = blk + 4 + 32 * g32 + 16 * half16;

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = e4m3_to_f32(q[i]) * mx_sc;
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    encode_subblock_16(w, bmax, gscale, dst_base + nv_tile_base_off(r, sb, K),
                       dst_hi + nv_tile_hi_off(r, sb, K), dst_sc + nv_tile_sc_off(r, sb, K));
}

// ---------- BF16 -> NVFP3-DUAL ----------
__global__ void bf16_amax_kernel(const uint16_t* __restrict__ src, int64_t n_elems, uint32_t* __restrict__ out_amax_bits) {
    float local_max = 0.0f;
    const int64_t n4 = n_elems >> 2;
    const uint64_t* src4 = reinterpret_cast<const uint64_t*>(src);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const uint64_t pack = src4[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bits = ((uint32_t) ((pack >> (16 * j)) & 0xFFFFu)) << 16;
            local_max = fmaxf(local_max, fabsf(__uint_as_float(bits)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    __shared__ float smem[8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0 && v > 0.0f) atomicMaxFloatBits(out_amax_bits, v);
    }
}

__global__ void bf16_to_nvfp3_dual_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t K,
                                          float gscale, uint8_t* __restrict__ dst_base,
                                          uint8_t* __restrict__ dst_hi, uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;
    const uint16_t* srow = src + r * K + sb * 16;

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = __uint_as_float(((uint32_t) srow[i]) << 16);
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    encode_subblock_16(w, bmax, gscale, dst_base + nv_tile_base_off(r, sb, K),
                       dst_hi + nv_tile_hi_off(r, sb, K), dst_sc + nv_tile_sc_off(r, sb, K));
}

// ---------- Q8_0 (34B / 32 vals) -> NVFP3-DUAL ----------
__global__ void q8_0_amax_kernel(const uint8_t* __restrict__ src, int64_t n_blocks, uint32_t* __restrict__ out_amax_bits) {
    float local_max = 0.0f;
    for (int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; bi < n_blocks; bi += (int64_t) gridDim.x * blockDim.x) {
        const uint8_t* blk = src + bi * kQ80Block;
        const uint16_t dbits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = fabsf(__half2float(__ushort_as_half(dbits)));
        if (d == 0.0f) continue;
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        int qmax = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int aq = qs[j] < 0 ? -(int) qs[j] : (int) qs[j];
            if (aq > qmax) qmax = aq;
        }
        local_max = fmaxf(local_max, (float) qmax * d);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    __shared__ float smem[8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0 && v > 0.0f) atomicMaxFloatBits(out_amax_bits, v);
    }
}

__global__ void q8_0_to_nvfp3_dual_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K,
                                          float gscale, uint8_t* __restrict__ dst_base,
                                          uint8_t* __restrict__ dst_hi, uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;

    const int64_t q8_bi = r * (K / 32) + (sb >> 1);
    const int half16 = (int) (sb & 1);
    const uint8_t* blk = src + q8_bi * kQ80Block;
    const uint16_t dbits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(dbits));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + 16 * half16);

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = (float) qs[i] * d;
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    encode_subblock_16(w, bmax, gscale, dst_base + nv_tile_base_off(r, sb, K),
                       dst_hi + nv_tile_hi_off(r, sb, K), dst_sc + nv_tile_sc_off(r, sb, K));
}

// ---------- NVFP4_PLANES -> NVFP3-DUAL / NVFP2.5-DUAL ----------
__global__ void nvfp4_planes_amax_kernel(const uint8_t* __restrict__ src_planes, float src_gscale,
                                         int64_t rows, int64_t K, uint32_t* __restrict__ out_amax_bits) {
    constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int64_t n_sub = K / 16;
    const int64_t total = rows * n_sub;
    const uint8_t* scales = src_planes + nvfp4p::scale_offset(rows, K);
    float local_max = 0.0f;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = idx / n_sub;
        const int64_t sb = idx - r * n_sub;
        const uint8_t sc_b = scales[nvfp4p::scale_index(r, sb, K)] & 0x7Fu;
        const float step = e4m3_to_f32(sc_b) * src_gscale;
        if (step == 0.0f) continue;
        const uint2 cw = *reinterpret_cast<const uint2*>(src_planes + r * (K / 2) + sb * 8);
        float smax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t nib = ((i < 8 ? cw.x : cw.y) >> (4 * (i & 7))) & 0xFu;
            smax = fmaxf(smax, kE2M1[nib & 7u]);
        }
        local_max = fmaxf(local_max, smax * step);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    __shared__ float smem[8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0 && v > 0.0f) atomicMaxFloatBits(out_amax_bits, v);
    }
}

__global__ void nvfp4_planes_to_nvfp3_dual_kernel(const uint8_t* __restrict__ src_planes, float src_gscale,
                                                  int64_t rows, int64_t K, float gscale,
                                                  uint8_t* __restrict__ dst_base, uint8_t* __restrict__ dst_hi,
                                                  uint8_t* __restrict__ dst_sc) {
    constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;
    const uint8_t* scales = src_planes + nvfp4p::scale_offset(rows, K);
    const uint8_t sc_b = scales[nvfp4p::scale_index(r, sb, K)] & 0x7Fu;
    const float step = e4m3_to_f32(sc_b) * src_gscale;
    const uint2 cw = *reinterpret_cast<const uint2*>(src_planes + r * (K / 2) + sb * 8);

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t nib = ((i < 8 ? cw.x : cw.y) >> (4 * (i & 7))) & 0xFu;
        const float v = ((nib & 8u) ? -1.0f : 1.0f) * kE2M1[nib & 7u] * step;
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    encode_subblock_16(w, bmax, gscale, dst_base + nv_tile_base_off(r, sb, K),
                       dst_hi + nv_tile_hi_off(r, sb, K), dst_sc + nv_tile_sc_off(r, sb, K));
}

__global__ void nvfp4_planes_to_nvfp25_dual_kernel(const uint8_t* __restrict__ src_planes, float src_gscale,
                                                   int64_t rows, int64_t K, float gscale,
                                                   uint8_t* __restrict__ dst_base, uint8_t* __restrict__ dst_sc) {
    constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;
    const uint8_t* scales = src_planes + nvfp4p::scale_offset(rows, K);
    const uint8_t sc_b = scales[nvfp4p::scale_index(r, sb, K)] & 0x7Fu;
    const float step = e4m3_to_f32(sc_b) * src_gscale;
    const uint2 cw = *reinterpret_cast<const uint2*>(src_planes + r * (K / 2) + sb * 8);

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t nib = ((i < 8 ? cw.x : cw.y) >> (4 * (i & 7))) & 0xFu;
        const float v = ((nib & 8u) ? -1.0f : 1.0f) * kE2M1[nib & 7u] * step;
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    encode_subblock_16_nv25(w, bmax, gscale, dst_base + nv_tile_base_off(r, sb, K), dst_sc + nv_tile_sc_off(r, sb, K));
}

__global__ void bf16_to_nvfp4_w4a8_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t K,
                                          float gscale, uint8_t* __restrict__ dst_codes,
                                          uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;
    const uint16_t* srow = src + r * K + sb * 16;
    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = __uint_as_float(((uint32_t) srow[i]) << 16);
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    encode_subblock_16_nv4(w, bmax, gscale, dst_codes + r * (K / 2) + sb * 8, dst_sc + r * n_sub + sb);
}
// 1 warp (32 lanes) per 32-element block; PDL-enabled & CUDA-graph-capturable.
__global__ void __launch_bounds__(256)
bf16_to_q8_1_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    basalt::kernels::pdl_wait();
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = __uint_as_float(((uint32_t) __ldg(src + b * 32 + lane)) << 16);
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));

    uint8_t* out = dst + b * 36;
    if (lane == 0) {
        const uint16_t d16 = __half_as_ushort(__float2half(d));
        const uint16_t s16 = __half_as_ushort(__float2half(sum));
        *reinterpret_cast<uint32_t*>(out) = (uint32_t) d16 | ((uint32_t) s16 << 16);
    }
    out[4 + lane] = (uint8_t) (int8_t) q;
}

// Single-PRMT unpack: 4 NVFP3-DUAL weights -> 4 signed int8 values representing (2 * E2M1) in [-12..+12].
__device__ __forceinline__ uint32_t nv3_unpack_i8x4(uint32_t base_byte, uint32_t hi_nib, uint32_t odd) {
    const uint32_t pos_lut = odd ? 0x0c060301u : 0x08040200u;
    const uint32_t neg_lut = odd ? 0xf4fafdffu : 0xf8fcfe00u;
    const uint32_t sel =
        (base_byte & 0x03u) |
        ((base_byte & 0x0Cu) << 2) |
        ((base_byte & 0x30u) << 4) |
        ((base_byte & 0xC0u) << 6) |
        ((hi_nib & 0x1u) << 2) |
        ((hi_nib & 0x2u) << 5) |
        ((hi_nib & 0x4u) << 8) |
        ((hi_nib & 0x8u) << 11);
    return __byte_perm(pos_lut, neg_lut, sel);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
#endif

// W3.5A8 MMVQ on int8 Tensor Cores (mma.m16n8k16.s32.s8.s8.s32): 100% coalesced 16x64 tiles + register double-buffering.
// NW = 8 (256 threads) for small grids (gx <= 256: conv/q) to fill all SMs; NW = 4 (128 threads) for wider grids (o/down).
template <int CT, int NW>
__global__ void __launch_bounds__(32 * NW, NW == 4 ? 6 : 3)
nvfp3_dual_mmvq_kernel(const uint8_t* __restrict__ base, const uint8_t* __restrict__ hi,
                       const uint8_t* __restrict__ sc, float half_gscale,
                       const uint32_t* __restrict__ x_q8_1, float* __restrict__ y,
                       int K, int rows, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int rb = (int) blockIdx.x;
    const int row0 = rb * 16;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (row0 >= rows || col0 >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int n_chunks = K >> 6;   // K / 64
    const int64_t rb_off = (int64_t) rb * n_chunks;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    float acc[CT][4] = {};

    auto load_tile = [&](int kc, uint32_t& ba_w, uint32_t& bb_w, uint32_t& h_w, uint32_t& s_w) {
        const int64_t tidx = rb_off + kc;
        const uint32_t* bt = reinterpret_cast<const uint32_t*>(base + tidx * 256);
        const uint32_t* ht = reinterpret_cast<const uint32_t*>(hi + tidx * 128);
        const uint32_t* st = reinterpret_cast<const uint32_t*>(sc + tidx * 64);
        ba_w = __ldg(bt + lane);
        bb_w = __ldg(bt + 32 + lane);
        h_w  = __ldg(ht + lane);
        s_w  = (lane < 16) ? __ldg(st + lane) : 0u;
    };

    uint32_t ba_w = 0u, bb_w = 0u, h_w = 0u, s_w = 0u;
    if (wp < n_chunks) load_tile(wp, ba_w, bb_w, h_w, s_w);

    for (int kc = wp; kc < n_chunks; kc += NW) {
        uint32_t ba_n = 0u, bb_n = 0u, h_n = 0u, s_n = 0u;
        const bool has_next = (kc + NW < n_chunks);
        if (has_next) load_tile(kc + NW, ba_n, bb_n, h_n, s_n);

        const uint32_t sa_all = __shfl_sync(0xFFFFFFFFu, s_w, g);
        const uint32_t sb_all = __shfl_sync(0xFFFFFFFFu, s_w, 8 + g);
        const uint32_t ha_lo  = __shfl_sync(0xFFFFFFFFu, h_w, 2 * g);
        const uint32_t ha_hi  = __shfl_sync(0xFFFFFFFFu, h_w, 2 * g + 1);
        const uint32_t hb_lo  = __shfl_sync(0xFFFFFFFFu, h_w, 16 + 2 * g);
        const uint32_t hb_hi  = __shfl_sync(0xFFFFFFFFu, h_w, 16 + 2 * g + 1);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = (kc << 1) + p;
            float d8_0[CT], d8_1[CT];
            float pacc[CT][4] = {};
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                d8_0[ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                d8_1[ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            }
            const uint32_t ha_src = (p == 0) ? ha_lo : ha_hi;
            const uint32_t hb_src = (p == 0) ? hb_lo : hb_hi;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int s = (p << 1) + sub;
                const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, ba_w, g_base_lane + s);
                const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, bb_w, g_base_lane + s);
                const int hshift = 16 * sub + 4 * t;
                const uint32_t sa_b = (sa_all >> (8 * s)) & 0xFFu;
                const uint32_t sb_b = (sb_all >> (8 * s)) & 0xFFu;
                const uint32_t a0 = nv3_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, (ha_src >> hshift) & 0xFu, sa_b >> 7);
                const uint32_t a1 = nv3_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, (hb_src >> hshift) & 0xFu, sb_b >> 7);
                const float d4a = ue4m3_fast(sa_b);
                const float d4b = ue4m3_fast(sb_b);
                const int a_off = 1 + 4 * sub + t;
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    if (ct > 0 && col0 + 8 * ct >= ncols) break;
                    const uint32_t b0 = xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;
                    int si[4];
                    mma_s8_k16(si, a0, a1, b0);
                    pacc[ct][0] = fmaf(d4a, (float) si[0], pacc[ct][0]);
                    pacc[ct][1] = fmaf(d4a, (float) si[1], pacc[ct][1]);
                    pacc[ct][2] = fmaf(d4b, (float) si[2], pacc[ct][2]);
                    pacc[ct][3] = fmaf(d4b, (float) si[3], pacc[ct][3]);
                }
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                acc[ct][0] = fmaf(d8_0[ct], pacc[ct][0], acc[ct][0]);
                acc[ct][1] = fmaf(d8_1[ct], pacc[ct][1], acc[ct][1]);
                acc[ct][2] = fmaf(d8_0[ct], pacc[ct][2], acc[ct][2]);
                acc[ct][3] = fmaf(d8_1[ct], pacc[ct][3], acc[ct][3]);
            }
        }
        ba_w = ba_n; bb_w = bb_n; h_w = h_n; s_w = s_n;
    }

    __shared__ float smem[NW][8 * CT][16];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int c_loc0 = 8 * ct + 2 * t;
        smem[wp][c_loc0][g] = acc[ct][0];
        smem[wp][c_loc0 + 1][g] = acc[ct][1];
        smem[wp][c_loc0][g + 8] = acc[ct][2];
        smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
    }
    __syncthreads();

    const int n_out_elem = 16 * 8 * CT;
    for (int idx = tid; idx < n_out_elem; idx += 32 * NW) {
        const int r = idx & 15;
        const int c_loc = idx >> 4;
        const int col = col0 + c_loc;
        if (col < ncols) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) sum += smem[w][c_loc][r];
            y[(int64_t) col * rows + row0 + r] = sum * half_gscale;
        }
    }
#endif
}

struct Nvfp3MultiDesc {
    const uint8_t* base[3];
    const uint8_t* hi[3];
    const uint8_t* sc[3];
    float half_gscale[3];
    float* y[3];
    int rows[3];
    int tile_end[3];
    int n;
};

template <int CT>
__global__ void __launch_bounds__(128, 6)
nvfp3_dual_mmvq_multi_kernel(Nvfp3MultiDesc desc, const uint32_t* __restrict__ x_q8_1, int K, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int tile = (int) blockIdx.x;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (col0 >= ncols) return;

    int mi = 0;
    int tile_start = 0;
    if (tile >= desc.tile_end[0]) {
        mi = 1;
        tile_start = desc.tile_end[0];
        if (desc.n > 2 && tile >= desc.tile_end[1]) {
            mi = 2;
            tile_start = desc.tile_end[1];
        }
    }
    const int rows = desc.rows[mi];
    const int rb = tile - tile_start;
    const int row0 = rb * 16;
    if (row0 >= rows) return;

    const uint8_t* base = desc.base[mi];
    const uint8_t* hi = desc.hi[mi];
    const uint8_t* sc = desc.sc[mi];
    const float half_gscale = desc.half_gscale[mi];
    float* y = desc.y[mi];

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int n_chunks = K >> 6;
    const int64_t rb_off = (int64_t) rb * n_chunks;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    float acc[CT][4] = {};

    for (int kc = wp; kc < n_chunks; kc += 4) {
        const int64_t tidx = rb_off + kc;
        const uint32_t* bt = reinterpret_cast<const uint32_t*>(base + tidx * 256);
        const uint32_t* ht = reinterpret_cast<const uint32_t*>(hi + tidx * 128);
        const uint32_t* st = reinterpret_cast<const uint32_t*>(sc + tidx * 64);

        const uint32_t ba_w = __ldg(bt + lane);
        const uint32_t bb_w = __ldg(bt + 32 + lane);
        const uint32_t h_w  = __ldg(ht + lane);
        const uint32_t s_w  = (lane < 16) ? __ldg(st + lane) : 0u;

        const uint32_t sa_all = __shfl_sync(0xFFFFFFFFu, s_w, g);
        const uint32_t sb_all = __shfl_sync(0xFFFFFFFFu, s_w, 8 + g);
        const uint32_t ha_lo  = __shfl_sync(0xFFFFFFFFu, h_w, 2 * g);
        const uint32_t ha_hi  = __shfl_sync(0xFFFFFFFFu, h_w, 2 * g + 1);
        const uint32_t hb_lo  = __shfl_sync(0xFFFFFFFFu, h_w, 16 + 2 * g);
        const uint32_t hb_hi  = __shfl_sync(0xFFFFFFFFu, h_w, 16 + 2 * g + 1);

        float d8_0[CT], d8_1[CT];

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, ba_w, g_base_lane + s);
            const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, bb_w, g_base_lane + s);
            const uint32_t ha_src = (s < 2) ? ha_lo : ha_hi;
            const uint32_t hb_src = (s < 2) ? hb_lo : hb_hi;
            const int hshift = 16 * (s & 1) + 4 * t;

            const uint32_t sa_b = (sa_all >> (8 * s)) & 0xFFu;
            const uint32_t sb_b = (sb_all >> (8 * s)) & 0xFFu;
            const uint32_t a0 = nv3_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, (ha_src >> hshift) & 0xFu, sa_b >> 7);
            const uint32_t a1 = nv3_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, (hb_src >> hshift) & 0xFu, sb_b >> 7);
            const float d4a = ue4m3_fast(sa_b);
            const float d4b = ue4m3_fast(sb_b);

            const int u = (kc << 1) + (s >> 1);
            const int a_off = 1 + 4 * (s & 1) + t;

            if ((s & 1) == 0) {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    d8_0[ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                    d8_1[ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                }
            }

#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t b0 = xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;
                int si[4];
                mma_s8_k16(si, a0, a1, b0);
                acc[ct][0] += (d8_0[ct] * d4a) * (float) si[0];
                acc[ct][1] += (d8_1[ct] * d4a) * (float) si[1];
                acc[ct][2] += (d8_0[ct] * d4b) * (float) si[2];
                acc[ct][3] += (d8_1[ct] * d4b) * (float) si[3];
            }
        }
    }

    __shared__ float smem[4][8 * CT][16];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int c_loc0 = 8 * ct + 2 * t;
        smem[wp][c_loc0][g] = acc[ct][0];
        smem[wp][c_loc0 + 1][g] = acc[ct][1];
        smem[wp][c_loc0][g + 8] = acc[ct][2];
        smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
    }
    __syncthreads();

    const int n_out_elem = 16 * 8 * CT;
    for (int idx = tid; idx < n_out_elem; idx += 128) {
        const int r = idx & 15;
        const int c_loc = idx >> 4;
        const int col = col0 + c_loc;
        if (col < ncols) {
            float sum = smem[0][c_loc][r] + smem[1][c_loc][r] + smem[2][c_loc][r] + smem[3][c_loc][r];
            y[(int64_t) col * rows + row0 + r] = sum * half_gscale;
        }
    }
#endif
}

__global__ void nvfp3_dual_to_mxfp8_kernel(const uint8_t* __restrict__ base, const uint8_t* __restrict__ hi,
                                           const uint8_t* __restrict__ sc, float gscale,
                                           int64_t row0, int64_t n_rows, int64_t K, uint8_t* __restrict__ dst) {
    const int64_t ng32 = K / 32;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * ng32) return;
    const int64_t lr = idx / ng32;
    const int64_t gr = row0 + lr;
    const int64_t g = idx - lr * ng32;

    const int64_t mx_bi = lr * (K / 128) + (g >> 2);
    const int g_in_blk = (int) (g & 3);
    uint8_t* blk = dst + mx_bi * kMxBlock;

    constexpr float kEven[4] = {0.0f, 1.0f, 2.0f, 4.0f};
    constexpr float kOdd[4]  = {0.5f, 1.5f, 3.0f, 6.0f};

    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int64_t sb = (g << 1) + h;
        const uint8_t sc_b = sc[nv_tile_sc_off(gr, sb, K)];
        const int odd = (int) (sc_b >> 7);
        const float step = e4m3_to_f32((uint8_t) (sc_b & 0x7Fu)) * gscale;
        const uint32_t bword = *reinterpret_cast<const uint32_t*>(base + nv_tile_base_off(gr, sb, K));
        const uint16_t hword = *reinterpret_cast<const uint16_t*>(hi + nv_tile_hi_off(gr, sb, K));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t m2 = (bword >> (2 * i)) & 3u;
            const float mag = odd ? kOdd[m2] : kEven[m2];
            const float sgn = ((hword >> i) & 1u) ? -1.0f : 1.0f;
            const float v = sgn * mag * step;
            vals[16 * h + i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    const uint8_t u8 = amax_to_ue8m0(amax);
    blk[g_in_blk] = u8;
    const float sc_mx = ue8m0_to_f32(u8);
    const float inv_sc = (sc_mx > 0.0f) ? (1.0f / sc_mx) : 0.0f;
    uint8_t* out_q = blk + 4 + 32 * g_in_blk;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        out_q[i] = (uint8_t) __nv_cvt_float_to_fp8(vals[i] * inv_sc, __NV_SATFINITE, __NV_E4M3);
    }
}

// ---------- NVFP4 (W4.5A8): full 16-level E2M1 codes [rows, K/2] + 7-bit UE4M3 micro-scales [rows, K/16] ----------
__global__ void mxfp8_to_nvfp4_w4a8_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K,
                                           float gscale, uint8_t* __restrict__ dst_codes,
                                           uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;

    const int64_t mx_bi = r * (K / 128) + (sb >> 3);
    const int g32 = (int) ((sb & 7) >> 1);
    const int half16 = (int) (sb & 1);
    const uint8_t* blk = src + mx_bi * kMxBlock;
    const float mx_sc = ue8m0_to_f32(blk[g32]);
    const uint8_t* q = blk + 4 + 32 * g32 + 16 * half16;

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = e4m3_to_f32(q[i]) * mx_sc;
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    if (bmax == 0.0f || gscale <= 0.0f) {
        dst_sc[r * n_sub + sb] = 0u;
        *reinterpret_cast<uint2*>(dst_codes + r * (K / 2) + sb * 8) = make_uint2(0u, 0u);
        return;
    }

    constexpr float kMult[9] = {0.72f, 0.80f, 0.86f, 0.92f, 0.96f, 1.00f, 1.05f, 1.12f, 1.20f};
    const float raw_s = bmax / (6.0f * gscale);
    float best_err = 1e38f;
    uint8_t best_code = 1u;
    float best_step = 1.0f;
    uint8_t prev_code = 255u;

    for (int mi = 0; mi < 9; ++mi) {
        uint8_t code = f32_to_ue4m3(raw_s * kMult[mi]);
        if (code == 0u) code = 1u;
        if (code == prev_code) continue;
        prev_code = code;
        const float step = e4m3_to_f32(code) * gscale;
        const float inv_step = 1.0f / step;
        float err = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float av = fabsf(w[i]) * inv_step;
            const float qm = (av < 0.25f) ? 0.0f : (av < 0.75f) ? 0.5f : (av < 1.25f) ? 1.0f
                           : (av < 1.75f) ? 1.5f : (av < 2.50f) ? 2.0f : (av < 3.50f) ? 3.0f
                           : (av < 5.00f) ? 4.0f : 6.0f;
            const float diff = fabsf(w[i]) - qm * step;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_code = code;
            best_step = step;
        }
    }

    const float inv_step = 1.0f / best_step;
    uint32_t lo32 = 0u, hi32 = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float av = fabsf(w[i]) * inv_step;
        const uint32_t m3 = (av < 0.25f) ? 0u : (av < 0.75f) ? 1u : (av < 1.25f) ? 2u
                          : (av < 1.75f) ? 3u : (av < 2.50f) ? 4u : (av < 3.50f) ? 5u
                          : (av < 5.00f) ? 6u : 7u;
        // Guarantee -0 is never emitted (so branchless (mag^smask)+(smask&0x01010101) has zero byte carry)
        const uint32_t nib = m3 | ((m3 > 0u && w[i] < 0.0f) ? 8u : 0u);
        if (i < 8) lo32 |= (nib << (4 * i));
        else hi32 |= (nib << (4 * (i - 8)));
    }
    dst_sc[r * n_sub + sb] = best_code;
    *reinterpret_cast<uint2*>(dst_codes + r * (K / 2) + sb * 8) = make_uint2(lo32, hi32);
}

// 4-op branchless full 16-level E2M1 unpack: 4 nibbles -> 4 signed int8 values representing (2 * E2M1) in [-12..+12].
__device__ __forceinline__ uint32_t nv4_unpack_i8x4(uint32_t w16) {
    const uint32_t mag = __byte_perm(0x03020100u, 0x0c080604u, w16 & 0x7777u);
    const uint32_t smask = __byte_perm(0x00000000u, 0xFFFFFFFFu, (w16 & 0x8888u) >> 1);
    return (mag ^ smask) + (smask & 0x01010101u);
}

template <int CT>
__global__ void __launch_bounds__(256)
nvfp4_w4a8_mmvq_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc, float half_gscale,
                       const uint32_t* __restrict__ x_q8_1, float* __restrict__ y,
                       int K, int rows, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int row0 = (int) blockIdx.x * 16;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (row0 >= rows || col0 >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int64_t ra = (int64_t) row0 + g;
    const int64_t rb = ra + 8;
    const int64_t code_stride = (int64_t) K >> 1;
    const int64_t sc_stride = (int64_t) K >> 4;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint8_t* ca_row = codes + ra * code_stride;
    const uint8_t* cb_row = codes + rb * code_stride;
    const uint8_t* sa_row = sc + ra * sc_stride;
    const uint8_t* sb_row = sc + rb * sc_stride;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    float acc[CT][4] = {};
    const int n_chunks = K >> 6;   // K / 64

    for (int kc = wp; kc < n_chunks; kc += 8) {
        // Coalesced loads: 32B codes across t=0..3 (8B uint2 per lane) + 4B sc (t=0)
        const uint2 ca_w = __ldg(reinterpret_cast<const uint2*>(ca_row + kc * 32) + t);
        const uint2 cb_w = __ldg(reinterpret_cast<const uint2*>(cb_row + kc * 32) + t);
        const uint32_t sa_w = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + kc * 4)) : 0u;
        const uint32_t sb_w = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(sb_row + kc * 4)) : 0u;

        const uint32_t sa_all = __shfl_sync(0xFFFFFFFFu, sa_w, g_base_lane);
        const uint32_t sb_all = __shfl_sync(0xFFFFFFFFu, sb_w, g_base_lane);

        float d8_0[CT], d8_1[CT];
        const int half_shift = 16 * (t & 1);

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t ca_lo = __shfl_sync(0xFFFFFFFFu, ca_w.x, g_base_lane + s);
            const uint32_t ca_hi = __shfl_sync(0xFFFFFFFFu, ca_w.y, g_base_lane + s);
            const uint32_t cb_lo = __shfl_sync(0xFFFFFFFFu, cb_w.x, g_base_lane + s);
            const uint32_t cb_hi = __shfl_sync(0xFFFFFFFFu, cb_w.y, g_base_lane + s);
            const uint32_t wa16 = (((t < 2) ? ca_lo : ca_hi) >> half_shift) & 0xFFFFu;
            const uint32_t wb16 = (((t < 2) ? cb_lo : cb_hi) >> half_shift) & 0xFFFFu;

            const uint32_t a0 = nv4_unpack_i8x4(wa16);
            const uint32_t a1 = nv4_unpack_i8x4(wb16);
            const float d4a = ue4m3_fast((sa_all >> (8 * s)) & 0x7Fu);
            const float d4b = ue4m3_fast((sb_all >> (8 * s)) & 0x7Fu);

            const int u = (kc << 1) + (s >> 1);
            const int a_off = 1 + 4 * (s & 1) + t;

            if ((s & 1) == 0) {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    d8_0[ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                    d8_1[ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                }
            }

#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t b0 = xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;
                int si[4];
                mma_s8_k16(si, a0, a1, b0);
                acc[ct][0] += (d8_0[ct] * d4a) * (float) si[0];
                acc[ct][1] += (d8_1[ct] * d4a) * (float) si[1];
                acc[ct][2] += (d8_0[ct] * d4b) * (float) si[2];
                acc[ct][3] += (d8_1[ct] * d4b) * (float) si[3];
            }
        }
    }

    __shared__ float smem[8][8 * CT][16];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int c_loc0 = 8 * ct + 2 * t;
        smem[wp][c_loc0][g] = acc[ct][0];
        smem[wp][c_loc0 + 1][g] = acc[ct][1];
        smem[wp][c_loc0][g + 8] = acc[ct][2];
        smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
    }
    __syncthreads();

    const int n_out_elem = 16 * 8 * CT;
    for (int idx = tid; idx < n_out_elem; idx += 256) {
        const int r = idx & 15;
        const int c_loc = idx >> 4;
        const int col = col0 + c_loc;
        if (col < ncols) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem[w][c_loc][r];
            y[(int64_t) col * rows + row0 + r] = sum * half_gscale;
        }
    }
#endif
}

__global__ void nvfp4_w4a8_to_mxfp8_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc,
                                           float gscale, int64_t row0, int64_t n_rows, int64_t K,
                                           uint8_t* __restrict__ dst) {
    const int64_t ng32 = K / 32;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * ng32) return;
    const int64_t lr = idx / ng32;
    const int64_t gr = row0 + lr;
    const int64_t g = idx - lr * ng32;

    const int64_t mx_bi = lr * (K / 128) + (g >> 2);
    const int g_in_blk = (int) (g & 3);
    uint8_t* blk = dst + mx_bi * kMxBlock;

    constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int64_t sb = (g << 1) + h;
        const float step = e4m3_to_f32((uint8_t) (sc[gr * (K / 16) + sb] & 0x7Fu)) * gscale;
        const uint2 cw = *reinterpret_cast<const uint2*>(codes + gr * (K / 2) + sb * 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t nib = ((i < 8 ? cw.x : cw.y) >> (4 * (i & 7))) & 0xFu;
            const float v = ((nib & 8u) ? -1.0f : 1.0f) * kE2M1[nib & 7u] * step;
            vals[16 * h + i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    const uint8_t u8 = amax_to_ue8m0(amax);
    blk[g_in_blk] = u8;
    const float sc_mx = ue8m0_to_f32(u8);
    const float inv_sc = (sc_mx > 0.0f) ? (1.0f / sc_mx) : 0.0f;
    uint8_t* out_q = blk + 4 + 32 * g_in_blk;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        out_q[i] = (uint8_t) __nv_cvt_float_to_fp8(vals[i] * inv_sc, __NV_SATFINITE, __NV_E4M3);
    }
}

// ---------- Fused W3.5A8 Gate+Up SwiGLU -> Q8_1 [ncols, rows/32] (4 warps, 16x64 coalesced tiles, sequential h=0..1) ----------
template <int CT>
__global__ void __launch_bounds__(128, 4)
nvfp3_dual_mmvq_swiglu_q8_1_kernel(const uint8_t* __restrict__ g_base, const uint8_t* __restrict__ g_hi,
                                   const uint8_t* __restrict__ g_sc, float g_half_gscale,
                                   const uint8_t* __restrict__ u_base, const uint8_t* __restrict__ u_hi,
                                   const uint8_t* __restrict__ u_sc, float u_half_gscale,
                                   const uint32_t* __restrict__ x_q8_1, uint8_t* __restrict__ dst_q8_1,
                                   int K, int rows, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int blk32 = (int) blockIdx.x;
    const int row0 = blk32 * 32;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (row0 >= rows || col0 >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int n_chunks = K >> 6;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    __shared__ float smem[4][8 * CT][16];
    __shared__ float out32[8 * CT][32];
    const int n_out_elem = 16 * 8 * CT;

    auto reduce_half = [&](const float (&acc)[CT][4], float scale, int roff, bool apply_swiglu) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            const int c_loc0 = 8 * ct + 2 * t;
            smem[wp][c_loc0][g] = acc[ct][0];
            smem[wp][c_loc0 + 1][g] = acc[ct][1];
            smem[wp][c_loc0][g + 8] = acc[ct][2];
            smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
        }
        __syncthreads();
        for (int idx = tid; idx < n_out_elem; idx += 128) {
            const int r = idx & 15;
            const int c_loc = idx >> 4;
            if (col0 + c_loc < ncols) {
                const float sum = smem[0][c_loc][r] + smem[1][c_loc][r] + smem[2][c_loc][r] + smem[3][c_loc][r];
                const float v = sum * scale;
                if (!apply_swiglu) {
                    out32[c_loc][roff + r] = v;
                } else {
                    const float gv = out32[c_loc][roff + r];
                    out32[c_loc][roff + r] = (gv / (1.0f + expf(-gv))) * v;
                }
            }
        }
        __syncthreads();
    };

    for (int h = 0; h < 2; ++h) {
        const int64_t rb_off = (int64_t) (2 * blk32 + h) * n_chunks;
        float gacc[CT][4] = {};
        float uacc[CT][4] = {};

        for (int kc = wp; kc < n_chunks; kc += 4) {
            const int64_t tidx = rb_off + kc;
            uint32_t b0_s[4][CT];
            float d8_0_pair[2][CT], d8_1_pair[2][CT];

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int u = (kc << 1) + p;
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    d8_0_pair[p][ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                    d8_1_pair[p][ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int u = (kc << 1) + (s >> 1);
                const int a_off = 1 + 4 * (s & 1) + t;
#pragma unroll
                for (int ct = 0; ct < CT; ++ct)
                    b0_s[s][ct] = (ct == 0 || col0 + 8 * ct < ncols) && xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;
            }

            auto accum_mat = [&](const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float (&acc)[CT][4]) {
                const uint32_t* bt = reinterpret_cast<const uint32_t*>(base + tidx * 256);
                const uint32_t* ht = reinterpret_cast<const uint32_t*>(hi + tidx * 128);
                const uint32_t* st = reinterpret_cast<const uint32_t*>(sc + tidx * 64);

                const uint32_t ba_w = __ldg(bt + lane);
                const uint32_t bb_w = __ldg(bt + 32 + lane);
                const uint32_t h_w  = __ldg(ht + lane);
                const uint32_t s_w  = (lane < 16) ? __ldg(st + lane) : 0u;

                const uint32_t sa_all = __shfl_sync(0xFFFFFFFFu, s_w, g);
                const uint32_t sb_all = __shfl_sync(0xFFFFFFFFu, s_w, 8 + g);
                const uint32_t ha_lo  = __shfl_sync(0xFFFFFFFFu, h_w, 2 * g);
                const uint32_t ha_hi  = __shfl_sync(0xFFFFFFFFu, h_w, 2 * g + 1);
                const uint32_t hb_lo  = __shfl_sync(0xFFFFFFFFu, h_w, 16 + 2 * g);
                const uint32_t hb_hi  = __shfl_sync(0xFFFFFFFFu, h_w, 16 + 2 * g + 1);

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, ba_w, g_base_lane + s);
                    const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, bb_w, g_base_lane + s);
                    const uint32_t ha_src = (s < 2) ? ha_lo : ha_hi;
                    const uint32_t hb_src = (s < 2) ? hb_lo : hb_hi;
                    const int hshift = 16 * (s & 1) + 4 * t;
                    const uint32_t sa_b = (sa_all >> (8 * s)) & 0xFFu;
                    const uint32_t sb_b = (sb_all >> (8 * s)) & 0xFFu;
                    const uint32_t a0 = nv3_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, (ha_src >> hshift) & 0xFu, sa_b >> 7);
                    const uint32_t a1 = nv3_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, (hb_src >> hshift) & 0xFu, sb_b >> 7);
                    const float d4a = ue4m3_fast(sa_b);
                    const float d4b = ue4m3_fast(sb_b);
                    const int p = s >> 1;
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct) {
                        if (ct > 0 && col0 + 8 * ct >= ncols) break;
                        int si[4];
                        mma_s8_k16(si, a0, a1, b0_s[s][ct]);
                        acc[ct][0] += (d8_0_pair[p][ct] * d4a) * (float) si[0];
                        acc[ct][1] += (d8_1_pair[p][ct] * d4a) * (float) si[1];
                        acc[ct][2] += (d8_0_pair[p][ct] * d4b) * (float) si[2];
                        acc[ct][3] += (d8_1_pair[p][ct] * d4b) * (float) si[3];
                    }
                }
            };

            accum_mat(g_base, g_hi, g_sc, gacc);
            accum_mat(u_base, u_hi, u_sc, uacc);
        }

        reduce_half(gacc, g_half_gscale, 16 * h, false);
        reduce_half(uacc, u_half_gscale, 16 * h, true);
    }

    const int n_blocks_per_col = rows >> 5;
    for (int c_loc = wp; c_loc < 8 * CT; c_loc += 4) {
        const int col = col0 + c_loc;
        if (col >= ncols) continue;
        const float v = out32[c_loc][lane];
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        uint8_t* out = dst_q8_1 + ((int64_t) col * n_blocks_per_col + blk32) * 36;
        if (lane == 0) {
            const uint16_t d16 = __half_as_ushort(__float2half(d));
            const uint16_t s16 = __half_as_ushort(__float2half(sum));
            *reinterpret_cast<uint32_t*>(out) = (uint32_t) d16 | ((uint32_t) s16 << 16);
        }
        out[4 + lane] = (uint8_t) (int8_t) q;
    }
#endif
}

// ---------- NVFP2.5-DUAL (W2.5A8): 1-op PRMT unpack {-3,-1,+1,+3} vs {-6,-1,+1,+6} ----------
__device__ __forceinline__ uint32_t nv25_unpack_i8x4(uint32_t base_byte, uint32_t odd) {
    const uint32_t lut = odd ? 0x0601fffau : 0x0301fffdu;
    const uint32_t sel =
        (base_byte & 0x03u) |
        ((base_byte & 0x0Cu) << 2) |
        ((base_byte & 0x30u) << 4) |
        ((base_byte & 0xC0u) << 6);
    return __byte_perm(lut, 0u, sel);
}

template <int CT>
__global__ void __launch_bounds__(128, 6)
nvfp25_dual_mmvq_kernel(const uint8_t* __restrict__ base, const uint8_t* __restrict__ sc, float gscale,
                        const uint32_t* __restrict__ x_q8_1, float* __restrict__ y,
                        int K, int rows, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int rb = (int) blockIdx.x;
    const int row0 = rb * 16;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (row0 >= rows || col0 >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int n_chunks = K >> 6;
    const int64_t rb_off = (int64_t) rb * n_chunks;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    float acc[CT][4] = {};

    for (int kc = wp; kc < n_chunks; kc += 4) {
        const int64_t tidx = rb_off + kc;
        const uint32_t* bt = reinterpret_cast<const uint32_t*>(base + tidx * 256);
        const uint32_t* st = reinterpret_cast<const uint32_t*>(sc + tidx * 64);

        const uint32_t ba_w = __ldg(bt + lane);
        const uint32_t bb_w = __ldg(bt + 32 + lane);
        const uint32_t s_w  = (lane < 16) ? __ldg(st + lane) : 0u;

        const uint32_t sa_all = __shfl_sync(0xFFFFFFFFu, s_w, g);
        const uint32_t sb_all = __shfl_sync(0xFFFFFFFFu, s_w, 8 + g);
        float d8_0[CT], d8_1[CT];

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, ba_w, g_base_lane + s);
            const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, bb_w, g_base_lane + s);
            const uint32_t sa_b = (sa_all >> (8 * s)) & 0xFFu;
            const uint32_t sb_b = (sb_all >> (8 * s)) & 0xFFu;
            const uint32_t a0 = nv25_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, sa_b >> 7);
            const uint32_t a1 = nv25_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, sb_b >> 7);
            const float d4a = ue4m3_fast(sa_b);
            const float d4b = ue4m3_fast(sb_b);

            const int u = (kc << 1) + (s >> 1);
            const int a_off = 1 + 4 * (s & 1) + t;
            if ((s & 1) == 0) {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    d8_0[ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                    d8_1[ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                }
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t b0 = xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;
                int si[4];
                mma_s8_k16(si, a0, a1, b0);
                acc[ct][0] += (d8_0[ct] * d4a) * (float) si[0];
                acc[ct][1] += (d8_1[ct] * d4a) * (float) si[1];
                acc[ct][2] += (d8_0[ct] * d4b) * (float) si[2];
                acc[ct][3] += (d8_1[ct] * d4b) * (float) si[3];
            }
        }
    }

    __shared__ float smem[4][8 * CT][16];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int c_loc0 = 8 * ct + 2 * t;
        smem[wp][c_loc0][g] = acc[ct][0];
        smem[wp][c_loc0 + 1][g] = acc[ct][1];
        smem[wp][c_loc0][g + 8] = acc[ct][2];
        smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
    }
    __syncthreads();

    const int n_out_elem = 16 * 8 * CT;
    for (int idx = tid; idx < n_out_elem; idx += 128) {
        const int r = idx & 15;
        const int c_loc = idx >> 4;
        const int col = col0 + c_loc;
        if (col < ncols) {
            const float sum = smem[0][c_loc][r] + smem[1][c_loc][r] + smem[2][c_loc][r] + smem[3][c_loc][r];
            y[(int64_t) col * rows + row0 + r] = sum * gscale;
        }
    }
#endif
}

template <int CT>
__global__ void __launch_bounds__(128, 4)
nvfp25_dual_mmvq_swiglu_q8_1_kernel(const uint8_t* __restrict__ g_base, const uint8_t* __restrict__ g_sc, float g_gscale,
                                    const uint8_t* __restrict__ u_base, const uint8_t* __restrict__ u_sc, float u_gscale,
                                    const uint32_t* __restrict__ x_q8_1, uint8_t* __restrict__ dst_q8_1,
                                    int K, int rows, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int blk32 = (int) blockIdx.x;
    const int row0 = blk32 * 32;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (row0 >= rows || col0 >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int n_chunks = K >> 6;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    __shared__ float smem[4][8 * CT][16];
    __shared__ float out32[8 * CT][32];
    const int n_out_elem = 16 * 8 * CT;

    auto reduce_half = [&](const float (&acc)[CT][4], float scale, int roff, bool apply_swiglu) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            const int c_loc0 = 8 * ct + 2 * t;
            smem[wp][c_loc0][g] = acc[ct][0];
            smem[wp][c_loc0 + 1][g] = acc[ct][1];
            smem[wp][c_loc0][g + 8] = acc[ct][2];
            smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
        }
        __syncthreads();
        for (int idx = tid; idx < n_out_elem; idx += 128) {
            const int r = idx & 15;
            const int c_loc = idx >> 4;
            if (col0 + c_loc < ncols) {
                const float sum = smem[0][c_loc][r] + smem[1][c_loc][r] + smem[2][c_loc][r] + smem[3][c_loc][r];
                const float v = sum * scale;
                if (!apply_swiglu) {
                    out32[c_loc][roff + r] = v;
                } else {
                    const float gv = out32[c_loc][roff + r];
                    out32[c_loc][roff + r] = (gv / (1.0f + expf(-gv))) * v;
                }
            }
        }
        __syncthreads();
    };

    for (int h = 0; h < 2; ++h) {
        const int64_t rb_off = (int64_t) (2 * blk32 + h) * n_chunks;
        float gacc[CT][4] = {};
        float uacc[CT][4] = {};

        auto load_gu = [&](int kc, uint32_t& g_ba, uint32_t& g_bb, uint32_t& g_s,
                           uint32_t& u_ba, uint32_t& u_bb, uint32_t& u_s) {
            const int64_t tidx = rb_off + kc;
            const uint32_t* gbt = reinterpret_cast<const uint32_t*>(g_base + tidx * 256);
            const uint32_t* gst = reinterpret_cast<const uint32_t*>(g_sc + tidx * 64);
            const uint32_t* ubt = reinterpret_cast<const uint32_t*>(u_base + tidx * 256);
            const uint32_t* ust = reinterpret_cast<const uint32_t*>(u_sc + tidx * 64);
            g_ba = __ldg(gbt + lane);
            g_bb = __ldg(gbt + 32 + lane);
            g_s  = (lane < 16) ? __ldg(gst + lane) : 0u;
            u_ba = __ldg(ubt + lane);
            u_bb = __ldg(ubt + 32 + lane);
            u_s  = (lane < 16) ? __ldg(ust + lane) : 0u;
        };

        uint32_t g_ba = 0u, g_bb = 0u, g_s = 0u, u_ba = 0u, u_bb = 0u, u_s = 0u;
        if (wp < n_chunks) load_gu(wp, g_ba, g_bb, g_s, u_ba, u_bb, u_s);

        for (int kc = wp; kc < n_chunks; kc += 4) {
            uint32_t g_ba_n = 0u, g_bb_n = 0u, g_s_n = 0u, u_ba_n = 0u, u_bb_n = 0u, u_s_n = 0u;
            if (kc + 4 < n_chunks) load_gu(kc + 4, g_ba_n, g_bb_n, g_s_n, u_ba_n, u_bb_n, u_s_n);

            const uint32_t g_sa_all = __shfl_sync(0xFFFFFFFFu, g_s, g);
            const uint32_t g_sb_all = __shfl_sync(0xFFFFFFFFu, g_s, 8 + g);
            const uint32_t u_sa_all = __shfl_sync(0xFFFFFFFFu, u_s, g);
            const uint32_t u_sb_all = __shfl_sync(0xFFFFFFFFu, u_s, 8 + g);

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int u = (kc << 1) + p;
                float d8_0[CT], d8_1[CT];
                float gp[CT][4] = {};
                float up[CT][4] = {};
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    d8_0[ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                    d8_1[ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int s = (p << 1) + sub;
                    const int a_off = 1 + 4 * sub + t;
                    uint32_t b0_c[CT];
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct)
                        b0_c[ct] = (ct == 0 || col0 + 8 * ct < ncols) && xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;

                    // Gate
                    {
                        const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, g_ba, g_base_lane + s);
                        const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, g_bb, g_base_lane + s);
                        const uint32_t sa_b = (g_sa_all >> (8 * s)) & 0xFFu;
                        const uint32_t sb_b = (g_sb_all >> (8 * s)) & 0xFFu;
                        const uint32_t a0 = nv25_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, sa_b >> 7);
                        const uint32_t a1 = nv25_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, sb_b >> 7);
                        const float d4a = ue4m3_fast(sa_b);
                        const float d4b = ue4m3_fast(sb_b);
#pragma unroll
                        for (int ct = 0; ct < CT; ++ct) {
                            if (ct > 0 && col0 + 8 * ct >= ncols) break;
                            int si[4];
                            mma_s8_k16(si, a0, a1, b0_c[ct]);
                            gp[ct][0] = fmaf(d4a, (float) si[0], gp[ct][0]);
                            gp[ct][1] = fmaf(d4a, (float) si[1], gp[ct][1]);
                            gp[ct][2] = fmaf(d4b, (float) si[2], gp[ct][2]);
                            gp[ct][3] = fmaf(d4b, (float) si[3], gp[ct][3]);
                        }
                    }
                    // Up
                    {
                        const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, u_ba, g_base_lane + s);
                        const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, u_bb, g_base_lane + s);
                        const uint32_t sa_b = (u_sa_all >> (8 * s)) & 0xFFu;
                        const uint32_t sb_b = (u_sb_all >> (8 * s)) & 0xFFu;
                        const uint32_t a0 = nv25_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, sa_b >> 7);
                        const uint32_t a1 = nv25_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, sb_b >> 7);
                        const float d4a = ue4m3_fast(sa_b);
                        const float d4b = ue4m3_fast(sb_b);
#pragma unroll
                        for (int ct = 0; ct < CT; ++ct) {
                            if (ct > 0 && col0 + 8 * ct >= ncols) break;
                            int si[4];
                            mma_s8_k16(si, a0, a1, b0_c[ct]);
                            up[ct][0] = fmaf(d4a, (float) si[0], up[ct][0]);
                            up[ct][1] = fmaf(d4a, (float) si[1], up[ct][1]);
                            up[ct][2] = fmaf(d4b, (float) si[2], up[ct][2]);
                            up[ct][3] = fmaf(d4b, (float) si[3], up[ct][3]);
                        }
                    }
                }
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    gacc[ct][0] = fmaf(d8_0[ct], gp[ct][0], gacc[ct][0]);
                    gacc[ct][1] = fmaf(d8_1[ct], gp[ct][1], gacc[ct][1]);
                    gacc[ct][2] = fmaf(d8_0[ct], gp[ct][2], gacc[ct][2]);
                    gacc[ct][3] = fmaf(d8_1[ct], gp[ct][3], gacc[ct][3]);
                    uacc[ct][0] = fmaf(d8_0[ct], up[ct][0], uacc[ct][0]);
                    uacc[ct][1] = fmaf(d8_1[ct], up[ct][1], uacc[ct][1]);
                    uacc[ct][2] = fmaf(d8_0[ct], up[ct][2], uacc[ct][2]);
                    uacc[ct][3] = fmaf(d8_1[ct], up[ct][3], uacc[ct][3]);
                }
            }
            g_ba = g_ba_n; g_bb = g_bb_n; g_s = g_s_n;
            u_ba = u_ba_n; u_bb = u_bb_n; u_s = u_s_n;
        }

        reduce_half(gacc, g_gscale, 16 * h, false);
        reduce_half(uacc, u_gscale, 16 * h, true);
    }

    const int n_blocks_per_col = rows >> 5;
    for (int c_loc = wp; c_loc < 8 * CT; c_loc += 4) {
        const int col = col0 + c_loc;
        if (col >= ncols) continue;
        const float v = out32[c_loc][lane];
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        uint8_t* out = dst_q8_1 + ((int64_t) col * n_blocks_per_col + blk32) * 36;
        if (lane == 0) {
            const uint16_t d16 = __half_as_ushort(__float2half(d));
            const uint16_t s16 = __half_as_ushort(__float2half(sum));
            *reinterpret_cast<uint32_t*>(out) = (uint32_t) d16 | ((uint32_t) s16 << 16);
        }
        out[4 + lane] = (uint8_t) (int8_t) q;
    }
#endif
}

}  // namespace

bool nvfp3_dual_from_mxfp8(const uint8_t* src_mxfp8, int64_t rows, int64_t K, uint8_t* dst_arena,
                           float* out_gscale, void* stream) {
    if (!src_mxfp8 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_blocks = rows * (K / 128);
    const unsigned grid1 = (unsigned) std::min<int64_t>((n_blocks + 255) / 256, 4096);
    mxfp8_amax_kernel<<<grid1, 256, 0, st>>>(src_mxfp8, n_blocks, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp3Planes p = nvfp3_dual_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    mxfp8_to_nvfp3_dual_kernel<<<grid2, 256, 0, st>>>(src_mxfp8, rows, K, gscale, p.base, p.hi, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

bool nvfp3_dual_from_bf16(const uint16_t* src_bf16, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream) {
    if (!src_bf16 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_elems = rows * K;
    const unsigned grid1 = (unsigned) std::min<int64_t>(((n_elems >> 2) + 255) / 256, 4096);
    bf16_amax_kernel<<<grid1, 256, 0, st>>>(src_bf16, n_elems, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp3Planes p = nvfp3_dual_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    bf16_to_nvfp3_dual_kernel<<<grid2, 256, 0, st>>>(src_bf16, rows, K, gscale, p.base, p.hi, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

bool nvfp3_dual_from_q8_0(const uint8_t* src_q8_0, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream) {
    if (!src_q8_0 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_blocks = rows * (K / 32);
    const unsigned grid1 = (unsigned) std::min<int64_t>((n_blocks + 255) / 256, 4096);
    q8_0_amax_kernel<<<grid1, 256, 0, st>>>(src_q8_0, n_blocks, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp3Planes p = nvfp3_dual_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    q8_0_to_nvfp3_dual_kernel<<<grid2, 256, 0, st>>>(src_q8_0, rows, K, gscale, p.base, p.hi, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

void nvfp3_dual_quantize_bf16_to_q8_1(const uint16_t* src_bf16, void* dst_q8_1, int K, int ncols, void* stream) {
    if (K <= 0 || ncols <= 0) return;
    if ((K % 32) != 0) throw std::runtime_error("nvfp3_dual_quantize_bf16_to_q8_1: K must be %32==0");
    const int64_t n_blocks = (int64_t) ncols * (int64_t) (K / 32);
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);   // 8 warps (256 threads) per block
    basalt::kernels::launch_pdl(bf16_to_q8_1_kernel, dim3(grid), dim3(256), 0, (cudaStream_t) stream,
                                src_bf16, static_cast<uint8_t*>(dst_q8_1), n_blocks);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_quantize_bf16_to_q8_1: ") + cudaGetErrorString(e));
}

void nvfp3_dual_mmvq(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                     const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream) {
    if (rows <= 0 || ncols <= 0 || K <= 0) return;
    if ((rows % 16) != 0 || (K % 128) != 0)
        throw std::runtime_error("nvfp3_dual_mmvq: rows must be %16==0 and K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    const float half_gscale = 0.5f * gscale;
    const unsigned gx = (unsigned) (rows / 16);
    const bool use_8w = (gx <= 256u);
    if (ncols <= 8) {
        if (use_8w)
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<1, 8>, dim3(gx, 1), dim3(256), 0, st,
                                        base, hi, sc, half_gscale, xw, y, K, rows, ncols);
        else
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<1, 4>, dim3(gx, 1), dim3(128), 0, st,
                                        base, hi, sc, half_gscale, xw, y, K, rows, ncols);
    } else if (ncols <= 16) {
        if (use_8w)
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<2, 8>, dim3(gx, 1), dim3(256), 0, st,
                                        base, hi, sc, half_gscale, xw, y, K, rows, ncols);
        else
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<2, 4>, dim3(gx, 1), dim3(128), 0, st,
                                        base, hi, sc, half_gscale, xw, y, K, rows, ncols);
    } else {
        const unsigned gy = (unsigned) ((ncols + 31) / 32);
        if (use_8w)
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<4, 8>, dim3(gx, gy), dim3(256), 0, st,
                                        base, hi, sc, half_gscale, xw, y, K, rows, ncols);
        else
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<4, 4>, dim3(gx, gy), dim3(128), 0, st,
                                        base, hi, sc, half_gscale, xw, y, K, rows, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_mmvq: ") + cudaGetErrorString(e));
}

void nvfp3_dual_mmvq_multi(const Nvfp3MultiMat* mats, int n, const void* x_q8_1, int K, int ncols, void* stream) {
    if (n <= 0 || ncols <= 0 || K <= 0) return;
    if (n == 1) {
        nvfp3_dual_mmvq(mats[0].base, mats[0].hi, mats[0].sc, mats[0].gscale, x_q8_1, mats[0].y, K, mats[0].rows, ncols, stream);
        return;
    }
    if ((K % 128) != 0) throw std::runtime_error("nvfp3_dual_mmvq_multi: K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    for (int i0 = 0; i0 < n; i0 += 3) {
        const int m = std::min(3, n - i0);
        if (m == 1) {
            const Nvfp3MultiMat& mt = mats[i0];
            nvfp3_dual_mmvq(mt.base, mt.hi, mt.sc, mt.gscale, x_q8_1, mt.y, K, mt.rows, ncols, stream);
            continue;
        }
        Nvfp3MultiDesc desc{};
        desc.n = m;
        int tot_tiles = 0;
        for (int i = 0; i < m; ++i) {
            const Nvfp3MultiMat& mt = mats[i0 + i];
            if ((mt.rows % 16) != 0) throw std::runtime_error("nvfp3_dual_mmvq_multi: rows must be %16==0");
            desc.base[i] = mt.base;
            desc.hi[i] = mt.hi;
            desc.sc[i] = mt.sc;
            desc.half_gscale[i] = 0.5f * mt.gscale;
            desc.y[i] = mt.y;
            desc.rows[i] = mt.rows;
            tot_tiles += mt.rows / 16;
            desc.tile_end[i] = tot_tiles;
        }
        if (ncols <= 8) {
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_multi_kernel<1>, dim3((unsigned) tot_tiles, 1), dim3(128), 0, st, desc, xw, K, ncols);
        } else if (ncols <= 16) {
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_multi_kernel<2>, dim3((unsigned) tot_tiles, 1), dim3(128), 0, st, desc, xw, K, ncols);
        } else {
            const unsigned gy = (unsigned) ((ncols + 31) / 32);
            basalt::kernels::launch_pdl(nvfp3_dual_mmvq_multi_kernel<4>, dim3((unsigned) tot_tiles, gy), dim3(128), 0, st, desc, xw, K, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_mmvq_multi: ") + cudaGetErrorString(e));
}

void nvfp3_dual_to_mxfp8(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                         int64_t row0, int64_t n_rows, int64_t K, uint8_t* dst_mxfp8, void* stream) {
    if (n_rows <= 0 || K <= 0) return;
    const int64_t n_grp = n_rows * (K / 32);
    const unsigned grid = (unsigned) ((n_grp + 255) / 256);
    nvfp3_dual_to_mxfp8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        base, hi, sc, gscale, row0, n_rows, K, dst_mxfp8);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_to_mxfp8: ") + cudaGetErrorString(e));
}

bool nvfp3_dual_selftest(std::string& err) {
    const int R = 64, K = 512;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // 1. Test MXFP8 -> NVFP3-DUAL + MMVQ exactness across ncols = 1, 5, 16, 32
    std::vector<uint8_t> h_mx((size_t) R * (K / 128) * kMxBlock, 0);
    std::vector<uint8_t> h_q8((size_t) R * (K / 32) * kQ80Block, 0);
    std::vector<float> h_w_ref((size_t) R * K, 0.0f);
    for (int r = 0; r < R; ++r) {
        for (int bi = 0; bi < K / 128; ++bi) {
            uint8_t* blk = h_mx.data() + ((size_t) r * (K / 128) + bi) * kMxBlock;
            for (int g = 0; g < 4; ++g) {
                blk[g] = 123;   // 2^-4 = 0.0625
                const float sc = 0.0625f;
                float vals32[32];
                float amax32 = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v = dist(rng);
                    const uint8_t c = (uint8_t) __nv_cvt_float_to_fp8(v / sc, __NV_SATFINITE, __NV_E4M3);
                    blk[4 + 32 * g + j] = c;
                    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
                    const float vr = __half2float(__ushort_as_half(hr.x)) * sc;
                    h_w_ref[(size_t) r * K + bi * 128 + g * 32 + j] = vr;
                    vals32[j] = vr;
                    amax32 = std::max(amax32, std::fabs(vr));
                }
                uint8_t* qblk = h_q8.data() + ((size_t) r * (K / 32) + bi * 4 + g) * kQ80Block;
                const float d = amax32 / 127.0f;
                const uint16_t d16 = __half_as_ushort(__float2half(d));
                qblk[0] = (uint8_t) (d16 & 0xFFu);
                qblk[1] = (uint8_t) (d16 >> 8);
                for (int j = 0; j < 32; ++j) {
                    const int q = d > 0.0f ? std::max(-127, std::min(127, (int) std::lrint(vals32[j] / d))) : 0;
                    qblk[2 + j] = (uint8_t) (int8_t) q;
                }
            }
        }
    }

    uint8_t *d_mx = nullptr, *d_q8 = nullptr, *d_nv3 = nullptr, *d_nv3_q8 = nullptr, *d_mx_rt = nullptr;
    cudaMalloc(&d_mx, h_mx.size());
    cudaMalloc(&d_q8, h_q8.size());
    cudaMalloc(&d_nv3, (size_t) nvfp3_dual_bytes(R, K));
    cudaMalloc(&d_nv3_q8, (size_t) nvfp3_dual_bytes(R, K));
    cudaMalloc(&d_mx_rt, h_mx.size());
    cudaMemcpy(d_mx, h_mx.data(), h_mx.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice);

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    float gscale = 1.0f, gscale_q8 = 1.0f;
    if (!nvfp3_dual_from_mxfp8(d_mx, R, K, d_nv3, &gscale, st) ||
        !nvfp3_dual_from_q8_0(d_q8, R, K, d_nv3_q8, &gscale_q8, st)) {
        err = "nvfp3_dual quantizer failed";
        cudaStreamDestroy(st); cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_mx_rt);
        return false;
    }
    const Nvfp3Planes p = nvfp3_dual_split(d_nv3, R, K);
    const Nvfp3Planes pq = nvfp3_dual_split(d_nv3_q8, R, K);
    nvfp3_dual_to_mxfp8(p.base, p.hi, p.sc, gscale, 0, R, K, d_mx_rt, st);
    cudaStreamSynchronize(st);

    // Reconstruct exact NVFP3-DUAL weights for both MXFP8 and Q8_0 paths
    auto check_rmse = [&](const uint8_t* d_buf, float gs, std::vector<float>& out_w) -> double {
        std::vector<uint8_t> h_nv3((size_t) nvfp3_dual_bytes(R, K));
        cudaMemcpy(h_nv3.data(), d_buf, h_nv3.size(), cudaMemcpyDeviceToHost);
        const Nvfp3Planes hp = nvfp3_dual_split(h_nv3.data(), R, K);
        constexpr float kEven[4] = {0.0f, 1.0f, 2.0f, 4.0f};
        constexpr float kOdd[4]  = {0.5f, 1.5f, 3.0f, 6.0f};
        out_w.assign((size_t) R * K, 0.0f);
        double mse = 0.0, ref_e = 0.0;
        for (int r = 0; r < R; ++r) {
            for (int sb = 0; sb < K / 16; ++sb) {
                const uint8_t sc_b = hp.sc[nv_tile_sc_off(r, sb, K)];
                const int odd = (int) (sc_b >> 7);
                const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc_b & 0x7Fu), __NV_E4M3);
                const float step = __half2float(__ushort_as_half(hr.x)) * gs;
                uint32_t bw = 0; uint16_t hw = 0;
                std::memcpy(&bw, hp.base + nv_tile_base_off(r, sb, K), 4);
                std::memcpy(&hw, hp.hi + nv_tile_hi_off(r, sb, K), 2);
                for (int i = 0; i < 16; ++i) {
                    const uint32_t m2 = (bw >> (2 * i)) & 3u;
                    const float v = (((hw >> i) & 1u) ? -1.0f : 1.0f) * (odd ? kOdd[m2] : kEven[m2]) * step;
                    const float wr = h_w_ref[(size_t) r * K + sb * 16 + i];
                    out_w[(size_t) r * K + sb * 16 + i] = v;
                    mse += (double) (v - wr) * (v - wr);
                    ref_e += (double) wr * wr;
                }
            }
        }
        return std::sqrt(mse / ref_e);
    };

    std::vector<float> h_w_nv3, h_w_q8;
    const double rel_rmse = check_rmse(d_nv3, gscale, h_w_nv3);
    const double rel_rmse_q8 = check_rmse(d_nv3_q8, gscale_q8, h_w_q8);
    if (rel_rmse > 0.20 || rel_rmse_q8 > 0.20) {
        err = "unexpectedly high NVFP3 quant RMSE: mx=" + std::to_string(rel_rmse) + " q8=" + std::to_string(rel_rmse_q8);
        cudaStreamDestroy(st); cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_mx_rt);
        return false;
    }

    // 2. Test MMVQ parity with BF16 -> Q8_1 activation quantizer across ncols = 1, 5, 16, 32
    const int max_cols = 32;
    std::vector<uint16_t> h_x_bf16((size_t) max_cols * K);
    for (uint16_t& b : h_x_bf16) {
        const float f = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        b = (uint16_t) (u >> 16);
    }
    uint16_t* d_x_bf16 = nullptr;
    float* d_y = nullptr;
    void* d_xq = nullptr;
    cudaMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(uint16_t));
    cudaMalloc(&d_xq, basalt::kernels::native_q8_1_bytes(K, max_cols));
    cudaMalloc(&d_y, (size_t) max_cols * R * sizeof(float));
    cudaMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    nvfp3_dual_quantize_bf16_to_q8_1(d_x_bf16, d_xq, K, max_cols, st);
    cudaStreamSynchronize(st);

    std::vector<uint8_t> h_xq(basalt::kernels::native_q8_1_bytes(K, max_cols));
    cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost);

    std::vector<float> h_y_ref((size_t) max_cols * R, 0.0f);
    for (int c = 0; c < max_cols; ++c) {
        const uint8_t* col_xq = h_xq.data() + (size_t) c * (K / 32) * 36;
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int u = 0; u < K / 32; ++u) {
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, col_xq + u * 36, 2);
                const float d_q8 = __half2float(__ushort_as_half(d_bits));
                const int8_t* qs = reinterpret_cast<const int8_t*>(col_xq + u * 36 + 4);
                for (int j = 0; j < 32; ++j) {
                    acc += (double) h_w_q8[(size_t) r * K + u * 32 + j] * ((double) qs[j] * d_q8);
                }
            }
            h_y_ref[(size_t) c * R + r] = (float) acc;
        }
    }

    std::vector<float> col0_nc1;
    for (int nc : {1, 5, 16, 32}) {
        cudaMemsetAsync(d_y, 0, (size_t) nc * R * sizeof(float), st);
        nvfp3_dual_mmvq(pq.base, pq.hi, pq.sc, gscale_q8, d_xq, d_y, K, R, nc, st);
        cudaStreamSynchronize(st);
        std::vector<float> h_y((size_t) nc * R);
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        for (int i = 0; i < nc * R; ++i) max_diff = std::max(max_diff, std::fabs(h_y[i] - h_y_ref[i]));
        if (max_diff > 1e-4f) {
            err = "nvfp3_dual_mmvq parity fail at ncols=" + std::to_string(nc) + " max_diff=" + std::to_string(max_diff);
            cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
            cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_mx_rt);
            return false;
        }
        if (nc == 1) col0_nc1.assign(h_y.begin(), h_y.begin() + R);
        else {
            for (int r = 0; r < R; ++r) {
                if (h_y[r] != col0_nc1[r]) {
                    err = "nvfp3_dual_mmvq bitwise mismatch col0 ncols=" + std::to_string(nc) + " vs ncols=1";
                    cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
                    cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_mx_rt);
                    return false;
                }
            }
        }
    }

    // 3. Test NVFP4 (W4.5A8) quantize + MMVQ parity across ncols = 1, 5, 16, 32
    uint8_t* d_nv4 = nullptr;
    cudaMalloc(&d_nv4, (size_t) nvfp4_w4a8_bytes(R, K));
    float gscale_nv4 = 1.0f;
    if (!nvfp4_w4a8_from_mxfp8(d_mx, R, K, d_nv4, &gscale_nv4, st)) {
        err = "nvfp4_w4a8_from_mxfp8 failed";
        cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
        cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_nv4); cudaFree(d_mx_rt);
        return false;
    }
    const Nvfp4W4A8Planes p4 = nvfp4_w4a8_split(d_nv4, R, K);
    nvfp4_w4a8_to_mxfp8(p4.codes, p4.sc, gscale_nv4, 0, R, K, d_mx_rt, st);
    cudaStreamSynchronize(st);

    std::vector<uint8_t> h_nv4((size_t) nvfp4_w4a8_bytes(R, K));
    cudaMemcpy(h_nv4.data(), d_nv4, h_nv4.size(), cudaMemcpyDeviceToHost);
    const Nvfp4W4A8Planes hp4 = nvfp4_w4a8_split(h_nv4.data(), R, K);
    constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::vector<float> h_w_nv4((size_t) R * K, 0.0f);
    double mse4 = 0.0, ref4 = 0.0;
    for (int r = 0; r < R; ++r) {
        for (int sb = 0; sb < K / 16; ++sb) {
            const uint8_t sc_b = hp4.sc[r * (K / 16) + sb] & 0x7Fu;
            const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sc_b, __NV_E4M3);
            const float step = __half2float(__ushort_as_half(hr.x)) * gscale_nv4;
            uint32_t lo32 = 0, hi32 = 0;
            std::memcpy(&lo32, hp4.codes + r * (K / 2) + sb * 8, 4);
            std::memcpy(&hi32, hp4.codes + r * (K / 2) + sb * 8 + 4, 4);
            for (int i = 0; i < 16; ++i) {
                const uint32_t nib = ((i < 8 ? lo32 : hi32) >> (4 * (i & 7))) & 0xFu;
                const float v = ((nib & 8u) ? -1.0f : 1.0f) * kE2M1[nib & 7u] * step;
                const float wr = h_w_ref[(size_t) r * K + sb * 16 + i];
                h_w_nv4[(size_t) r * K + sb * 16 + i] = v;
                mse4 += (double) (v - wr) * (v - wr);
                ref4 += (double) wr * wr;
            }
        }
    }
    const double rel_rmse_nv4 = std::sqrt(mse4 / ref4);
    if (rel_rmse_nv4 > 0.13) {
        err = "unexpectedly high NVFP4 quant RMSE: " + std::to_string(rel_rmse_nv4);
        cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
        cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_nv4); cudaFree(d_mx_rt);
        return false;
    }
    std::vector<float> h_y4_ref((size_t) max_cols * R, 0.0f);
    for (int c = 0; c < max_cols; ++c) {
        const uint8_t* col_xq = h_xq.data() + (size_t) c * (K / 32) * 36;
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int u = 0; u < K / 32; ++u) {
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, col_xq + u * 36, 2);
                const float d_q8 = __half2float(__ushort_as_half(d_bits));
                const int8_t* qs = reinterpret_cast<const int8_t*>(col_xq + u * 36 + 4);
                for (int j = 0; j < 32; ++j)
                    acc += (double) h_w_nv4[(size_t) r * K + u * 32 + j] * ((double) qs[j] * d_q8);
            }
            h_y4_ref[(size_t) c * R + r] = (float) acc;
        }
    }
    std::vector<float> col0_nv4_nc1;
    for (int nc : {1, 5, 16, 32}) {
        cudaMemsetAsync(d_y, 0, (size_t) nc * R * sizeof(float), st);
        nvfp4_w4a8_mmvq(p4.codes, p4.sc, gscale_nv4, d_xq, d_y, K, R, nc, st);
        cudaStreamSynchronize(st);
        std::vector<float> h_y((size_t) nc * R);
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        for (int i = 0; i < nc * R; ++i) max_diff = std::max(max_diff, std::fabs(h_y[i] - h_y4_ref[i]));
        if (max_diff > 1e-4f) {
            err = "nvfp4_w4a8_mmvq parity fail at ncols=" + std::to_string(nc) + " max_diff=" + std::to_string(max_diff);
            cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
            cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_nv4); cudaFree(d_mx_rt);
            return false;
        }
        if (nc == 1) col0_nv4_nc1.assign(h_y.begin(), h_y.begin() + R);
        else {
            for (int r = 0; r < R; ++r) {
                if (h_y[r] != col0_nv4_nc1[r]) {
                    err = "nvfp4_w4a8_mmvq bitwise mismatch col0 ncols=" + std::to_string(nc);
                    cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
                    cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_nv4); cudaFree(d_mx_rt);
                    return false;
                }
            }
        }
    }

    // 4. Test NVFP4_PLANES -> NVFP3-DUAL & NVFP2.5-DUAL + fused SwiGLU->Q8_1 + BF16->NVFP4
    {
        uint8_t *d_p4 = nullptr, *d_nv3_p4 = nullptr, *d_nv25 = nullptr, *d_nv4_bf = nullptr;
        uint8_t *d_sq3 = nullptr, *d_sq25 = nullptr;
        float* d_y_g = nullptr;
        float* d_y_u = nullptr;
        cudaMalloc(&d_p4, nvfp4p::bytes(128, K));
        cudaMalloc(&d_nv3_p4, (size_t) nvfp3_dual_bytes(128, K));
        cudaMalloc(&d_nv25, (size_t) nvfp25_dual_bytes(128, K));
        cudaMalloc(&d_nv4_bf, (size_t) nvfp4_w4a8_bytes(R, K));
        cudaMalloc(&d_sq3, basalt::kernels::native_q8_1_bytes(128, 16));
        cudaMalloc(&d_sq25, basalt::kernels::native_q8_1_bytes(128, 16));
        cudaMalloc(&d_y_g, (size_t) 16 * 128 * sizeof(float));
        cudaMalloc(&d_y_u, (size_t) 16 * 128 * sizeof(float));

        // Build synthetic valid NVFP4_PLANES [128, K]
        std::vector<uint8_t> h_p4(nvfp4p::bytes(128, K), 0);
        const size_t sc_off = nvfp4p::scale_offset(128, K);
        for (int r = 0; r < 128; ++r) {
            for (int sb = 0; sb < K / 16; ++sb) {
                h_p4[sc_off + (size_t) nvfp4p::scale_index(r, sb, K)] = (uint8_t) (0x38u + ((r + sb) & 7u));
                for (int b = 0; b < 8; ++b) h_p4[(size_t) r * (K / 2) + sb * 8 + b] = (uint8_t) ((rng() & 0x77u) | ((rng() & 1u) ? 0x80u : 0u));
            }
        }
        cudaMemcpy(d_p4, h_p4.data(), h_p4.size(), cudaMemcpyHostToDevice);
        float gs3 = 1.0f, gs25 = 1.0f, gs4b = 1.0f;
        bool ok4 = nvfp3_dual_from_nvfp4_planes(d_p4, 0.05f, 128, K, d_nv3_p4, &gs3, st) &&
                   nvfp25_dual_from_nvfp4_planes(d_p4, 0.05f, 128, K, d_nv25, &gs25, st) &&
                   nvfp4_w4a8_from_bf16(d_x_bf16, 32, K, d_nv4_bf, &gs4b, st);
        if (ok4) {
            const Nvfp3Planes p3p = nvfp3_dual_split(d_nv3_p4, 128, K);
            const Nvfp25Planes p25 = nvfp25_dual_split(d_nv25, 128, K);
            nvfp3_dual_mmvq(p3p.base, p3p.hi, p3p.sc, gs3, d_xq, d_y_g, K, 128, 16, st);
            nvfp3_dual_mmvq_swiglu_q8_1(p3p.base, p3p.hi, p3p.sc, gs3, p3p.base, p3p.hi, p3p.sc, gs3, d_xq, d_sq3, K, 128, 16, st);
            nvfp25_dual_mmvq(p25.base, p25.sc, gs25, d_xq, d_y_u, K, 128, 16, st);
            nvfp25_dual_mmvq_swiglu_q8_1(p25.base, p25.sc, gs25, p25.base, p25.sc, gs25, d_xq, d_sq25, K, 128, 16, st);
            cudaStreamSynchronize(st);

            // Verify fused SwiGLU->Q8_1 matches unfused MMVQ + silu(g)*g -> Q8_1
            std::vector<float> h_yg(16 * 128), h_yu(16 * 128);
            std::vector<uint8_t> h_sq3(basalt::kernels::native_q8_1_bytes(128, 16));
            std::vector<uint8_t> h_sq25(basalt::kernels::native_q8_1_bytes(128, 16));
            cudaMemcpy(h_yg.data(), d_y_g, h_yg.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_yu.data(), d_y_u, h_yu.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_sq3.data(), d_sq3, h_sq3.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_sq25.data(), d_sq25, h_sq25.size(), cudaMemcpyDeviceToHost);

            auto check_swiglu_q8 = [&](const std::vector<float>& yg, const std::vector<uint8_t>& sq, const char* tag) -> bool {
                for (int c = 0; c < 16; ++c) {
                    for (int blk = 0; blk < 128 / 32; ++blk) {
                        const uint8_t* qblk = sq.data() + ((size_t) c * 4 + blk) * 36;
                        uint16_t db = 0;
                        std::memcpy(&db, qblk, 2);
                        const float d = __half2float(__ushort_as_half(db));
                        const int8_t* qs = reinterpret_cast<const int8_t*>(qblk + 4);
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) {
                            const float gv = yg[(size_t) c * 128 + blk * 32 + i];
                            const float sv = (gv / (1.0f + std::exp(-gv))) * gv;
                            amax = std::max(amax, std::fabs(sv));
                        }
                        const float tol = std::max(1e-3f, 0.02f * amax);
                        for (int i = 0; i < 32; ++i) {
                            const float gv = yg[(size_t) c * 128 + blk * 32 + i];
                            const float sv = (gv / (1.0f + std::exp(-gv))) * gv;
                            const float got = (float) qs[i] * d;
                            if (std::fabs(got - sv) > tol) {
                                err = std::string(tag) + " swiglu_q8 mismatch: got=" + std::to_string(got) + " want=" + std::to_string(sv);
                                return false;
                            }
                        }
                    }
                }
                return true;
            };
            ok4 = check_swiglu_q8(h_yg, h_sq3, "nvfp3") && check_swiglu_q8(h_yu, h_sq25, "nvfp25");
        } else {
            err = "nvfp4_planes / nvfp25 / bf16_nv4 quantizer failed";
        }
        cudaFree(d_p4); cudaFree(d_nv3_p4); cudaFree(d_nv25); cudaFree(d_nv4_bf);
        cudaFree(d_sq3); cudaFree(d_sq25); cudaFree(d_y_g); cudaFree(d_y_u);
        if (!ok4) {
            cudaStreamDestroy(st); cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
            cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_nv4); cudaFree(d_mx_rt);
            return false;
        }
    }

    cudaStreamDestroy(st);
    cudaFree(d_x_bf16); cudaFree(d_xq); cudaFree(d_y);
    cudaFree(d_mx); cudaFree(d_q8); cudaFree(d_nv3); cudaFree(d_nv3_q8); cudaFree(d_nv4); cudaFree(d_mx_rt);
    basalt::log::info("basalt nvfp3", "NVFP3-DUAL, NVFP4 & NVFP2.5 selftest PASS (nv3_rmse=%.4f, q8_rmse=%.4f, nv4_rmse=%.4f, swiglu_q8 exact)", rel_rmse, rel_rmse_q8, rel_rmse_nv4);
    return true;
}

bool nvfp4_w4a8_from_mxfp8(const uint8_t* src_mxfp8, int64_t rows, int64_t K, uint8_t* dst_arena,
                           float* out_gscale, void* stream) {
    if (!src_mxfp8 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_blocks = rows * (K / 128);
    const unsigned grid1 = (unsigned) std::min<int64_t>((n_blocks + 255) / 256, 4096);
    mxfp8_amax_kernel<<<grid1, 256, 0, st>>>(src_mxfp8, n_blocks, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp4W4A8Planes p = nvfp4_w4a8_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    mxfp8_to_nvfp4_w4a8_kernel<<<grid2, 256, 0, st>>>(src_mxfp8, rows, K, gscale, p.codes, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

void nvfp4_w4a8_mmvq(const uint8_t* codes, const uint8_t* sc, float gscale,
                     const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream) {
    if (rows <= 0 || ncols <= 0 || K <= 0) return;
    if ((rows % 16) != 0 || (K % 128) != 0)
        throw std::runtime_error("nvfp4_w4a8_mmvq: rows must be %16==0 and K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    const float half_gscale = 0.5f * gscale;
    const unsigned gx = (unsigned) (rows / 16);
    if (ncols <= 8) {
        basalt::kernels::launch_pdl(nvfp4_w4a8_mmvq_kernel<1>, dim3(gx, 1), dim3(256), 0, st,
                                    codes, sc, half_gscale, xw, y, K, rows, ncols);
    } else if (ncols <= 16) {
        basalt::kernels::launch_pdl(nvfp4_w4a8_mmvq_kernel<2>, dim3(gx, 1), dim3(256), 0, st,
                                    codes, sc, half_gscale, xw, y, K, rows, ncols);
    } else {
        const unsigned gy = (unsigned) ((ncols + 31) / 32);
        basalt::kernels::launch_pdl(nvfp4_w4a8_mmvq_kernel<4>, dim3(gx, gy), dim3(256), 0, st,
                                    codes, sc, half_gscale, xw, y, K, rows, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp4_w4a8_mmvq: ") + cudaGetErrorString(e));
}

void nvfp4_w4a8_to_mxfp8(const uint8_t* codes, const uint8_t* sc, float gscale,
                         int64_t row0, int64_t n_rows, int64_t K, uint8_t* dst_mxfp8, void* stream) {
    if (n_rows <= 0 || K <= 0) return;
    const int64_t n_grp = n_rows * (K / 32);
    const unsigned grid = (unsigned) ((n_grp + 255) / 256);
    nvfp4_w4a8_to_mxfp8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        codes, sc, gscale, row0, n_rows, K, dst_mxfp8);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp4_w4a8_to_mxfp8: ") + cudaGetErrorString(e));
}

bool nvfp3_dual_from_nvfp4_planes(const uint8_t* src_planes, float src_gscale, int64_t rows, int64_t K,
                                  uint8_t* dst_arena, float* out_gscale, void* stream) {
    if (!src_planes || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || !nvfp4p::fits(rows, K) || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid1 = (unsigned) std::min<int64_t>((n_sub + 255) / 256, 4096);
    nvfp4_planes_amax_kernel<<<grid1, 256, 0, st>>>(src_planes, src_gscale, rows, K, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp3Planes p = nvfp3_dual_split(dst_arena, rows, K);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    nvfp4_planes_to_nvfp3_dual_kernel<<<grid2, 256, 0, st>>>(src_planes, src_gscale, rows, K, gscale, p.base, p.hi, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

void nvfp3_dual_mmvq_swiglu_q8_1(const uint8_t* g_base, const uint8_t* g_hi, const uint8_t* g_sc, float g_gscale,
                                 const uint8_t* u_base, const uint8_t* u_hi, const uint8_t* u_sc, float u_gscale,
                                 const void* x_q8_1, void* dst_q8_1, int K, int rows, int ncols, void* stream) {
    if (rows <= 0 || ncols <= 0 || K <= 0) return;
    if ((rows % 32) != 0 || (K % 128) != 0)
        throw std::runtime_error("nvfp3_dual_mmvq_swiglu_q8_1: rows must be %32==0 and K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    uint8_t* out = static_cast<uint8_t*>(dst_q8_1);
    const unsigned gx = (unsigned) (rows / 32);
    if (ncols <= 8) {
        basalt::kernels::launch_pdl(nvfp3_dual_mmvq_swiglu_q8_1_kernel<1>, dim3(gx, 1), dim3(128), 0, st,
                                    g_base, g_hi, g_sc, 0.5f * g_gscale, u_base, u_hi, u_sc, 0.5f * u_gscale,
                                    xw, out, K, rows, ncols);
    } else if (ncols <= 16) {
        basalt::kernels::launch_pdl(nvfp3_dual_mmvq_swiglu_q8_1_kernel<2>, dim3(gx, 1), dim3(128), 0, st,
                                    g_base, g_hi, g_sc, 0.5f * g_gscale, u_base, u_hi, u_sc, 0.5f * u_gscale,
                                    xw, out, K, rows, ncols);
    } else {
        const unsigned gy = (unsigned) ((ncols + 31) / 32);
        basalt::kernels::launch_pdl(nvfp3_dual_mmvq_swiglu_q8_1_kernel<4>, dim3(gx, gy), dim3(128), 0, st,
                                    g_base, g_hi, g_sc, 0.5f * g_gscale, u_base, u_hi, u_sc, 0.5f * u_gscale,
                                    xw, out, K, rows, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_mmvq_swiglu_q8_1: ") + cudaGetErrorString(e));
}

bool nvfp4_w4a8_from_bf16(const uint16_t* src_bf16, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream) {
    if (!src_bf16 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_elems = rows * K;
    const unsigned grid1 = (unsigned) std::min<int64_t>(((n_elems >> 2) + 255) / 256, 4096);
    bf16_amax_kernel<<<grid1, 256, 0, st>>>(src_bf16, n_elems, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp4W4A8Planes p = nvfp4_w4a8_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    bf16_to_nvfp4_w4a8_kernel<<<grid2, 256, 0, st>>>(src_bf16, rows, K, gscale, p.codes, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

bool nvfp25_dual_from_nvfp4_planes(const uint8_t* src_planes, float src_gscale, int64_t rows, int64_t K,
                                   uint8_t* dst_arena, float* out_gscale, void* stream) {
    if (!src_planes || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || !nvfp4p::fits(rows, K) || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid1 = (unsigned) std::min<int64_t>((n_sub + 255) / 256, 4096);
    nvfp4_planes_amax_kernel<<<grid1, 256, 0, st>>>(src_planes, src_gscale, rows, K, d_amax);
    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { cudaFree(d_amax); return false; }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-12f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp25Planes p = nvfp25_dual_split(dst_arena, rows, K);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    nvfp4_planes_to_nvfp25_dual_kernel<<<grid2, 256, 0, st>>>(src_planes, src_gscale, rows, K, gscale, p.base, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

void nvfp25_dual_mmvq(const uint8_t* base, const uint8_t* sc, float gscale,
                      const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream) {
    if (rows <= 0 || ncols <= 0 || K <= 0) return;
    if ((rows % 16) != 0 || (K % 128) != 0)
        throw std::runtime_error("nvfp25_dual_mmvq: rows must be %16==0 and K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    const unsigned gx = (unsigned) (rows / 16);
    if (ncols <= 8) {
        basalt::kernels::launch_pdl(nvfp25_dual_mmvq_kernel<1>, dim3(gx, 1), dim3(128), 0, st,
                                    base, sc, gscale, xw, y, K, rows, ncols);
    } else if (ncols <= 16) {
        basalt::kernels::launch_pdl(nvfp25_dual_mmvq_kernel<2>, dim3(gx, 1), dim3(128), 0, st,
                                    base, sc, gscale, xw, y, K, rows, ncols);
    } else {
        const unsigned gy = (unsigned) ((ncols + 31) / 32);
        basalt::kernels::launch_pdl(nvfp25_dual_mmvq_kernel<4>, dim3(gx, gy), dim3(128), 0, st,
                                    base, sc, gscale, xw, y, K, rows, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp25_dual_mmvq: ") + cudaGetErrorString(e));
}

void nvfp25_dual_mmvq_swiglu_q8_1(const uint8_t* g_base, const uint8_t* g_sc, float g_gscale,
                                  const uint8_t* u_base, const uint8_t* u_sc, float u_gscale,
                                  const void* x_q8_1, void* dst_q8_1, int K, int rows, int ncols, void* stream) {
    if (rows <= 0 || ncols <= 0 || K <= 0) return;
    if ((rows % 32) != 0 || (K % 128) != 0)
        throw std::runtime_error("nvfp25_dual_mmvq_swiglu_q8_1: rows must be %32==0 and K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    uint8_t* out = static_cast<uint8_t*>(dst_q8_1);
    const unsigned gx = (unsigned) (rows / 32);
    if (ncols <= 8) {
        basalt::kernels::launch_pdl(nvfp25_dual_mmvq_swiglu_q8_1_kernel<1>, dim3(gx, 1), dim3(128), 0, st,
                                    g_base, g_sc, g_gscale, u_base, u_sc, u_gscale, xw, out, K, rows, ncols);
    } else if (ncols <= 16) {
        basalt::kernels::launch_pdl(nvfp25_dual_mmvq_swiglu_q8_1_kernel<2>, dim3(gx, 1), dim3(128), 0, st,
                                    g_base, g_sc, g_gscale, u_base, u_sc, u_gscale, xw, out, K, rows, ncols);
    } else {
        const unsigned gy = (unsigned) ((ncols + 31) / 32);
        basalt::kernels::launch_pdl(nvfp25_dual_mmvq_swiglu_q8_1_kernel<4>, dim3(gx, gy), dim3(128), 0, st,
                                    g_base, g_sc, g_gscale, u_base, u_sc, u_gscale, xw, out, K, rows, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp25_dual_mmvq_swiglu_q8_1: ") + cudaGetErrorString(e));
}

}  // namespace basalt::kernels
