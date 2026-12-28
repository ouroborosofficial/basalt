// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp):
// stock mode loads all NVFP4/BF16 weights verbatim; BASALT_MUSEGLIMMER_DFLASH_QUANT=sel|nvfp4|nvfp3|nvfp25
// maps selector.pred/succ in pinned host RAM (-197 MiB), packs all GPU drafter weights into ONE slab (-43 MiB),
// and optionally compresses conv + blk.{q,o,gate,up,down} at load time (100% target-lossless).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/nvfp3_dual.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

inline uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

struct SlabPlan {
    uint64_t total_slab = 0;
    uint64_t max_stage = 0;
    uint64_t stock_raw = 0;
};

bool compute_drafter_slab_plan(const Pack& pack, DflashQuant qm, SlabPlan& sp) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const Geometry& g = pack.geo;
    const DraftGeometry& d = g.draft;
    if (d.layers <= 0) return false;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    const int64_t dyn = 4 * E / d.conv_group;
    sp = {};

    auto add_slab = [&](uint64_t b) { sp.total_slab += align256(b); };
    auto stage = [&](uint64_t b) { sp.max_stage = std::max(sp.max_stage, b); };

    // 5x fc (NVFP4_PLANES + F32 scale)
    for (int j = 0; j < kTaps; ++j) {
        const uint64_t b = (uint64_t) nvfp4p::bytes(E, E);
        add_slab(b); add_slab(4);
        sp.stock_raw += b + 4;
    }
    // hidden_norm, norm (FP32) + sel_h (BF16)
    add_slab((uint64_t) E * 4);
    add_slab((uint64_t) E * 4);
    add_slab((uint64_t) d.rank * E * 2);
    sp.stock_raw += (uint64_t) E * 8 + (uint64_t) d.rank * E * 2;
    // pred, succ live in host-mapped pinned RAM when qm != Off
    sp.stock_raw += 2ull * (uint64_t) g.n_vocab * (uint64_t) d.rank * 2;

    const bool q_conv_nv4 = (qm == DflashQuant::Nvfp4);
    const bool q_conv_nv3 = (qm == DflashQuant::Nvfp3 || qm == DflashQuant::Nvfp25Mix || qm == DflashQuant::Nvfp25);
    const bool q_qo_nv3 = (qm == DflashQuant::Nvfp3 || qm == DflashQuant::Nvfp25Mix || qm == DflashQuant::Nvfp25);
    const bool q_gu_nv3 = (qm == DflashQuant::Nvfp3);
    const bool q_gu_nv25 = (qm == DflashQuant::Nvfp25Mix || qm == DflashQuant::Nvfp25);
    const bool q_dn_nv3 = (qm == DflashQuant::Nvfp3 || qm == DflashQuant::Nvfp25Mix);
    const bool q_dn_nv25 = (qm == DflashQuant::Nvfp25);

    auto mat_plan = [&](int64_t rows, int64_t K, bool to_nv3, bool to_nv25) {
        const uint64_t src_b = (uint64_t) nvfp4p::bytes(rows, K);
        sp.stock_raw += src_b + 4;
        if (to_nv25 && (rows % 16 == 0) && (K % 128 == 0)) {
            stage(src_b);
            add_slab(kernels::nvfp25_dual_bytes(rows, K));
        } else if (to_nv3 && (rows % 16 == 0) && (K % 128 == 0)) {
            stage(src_b);
            add_slab(kernels::nvfp3_dual_bytes(rows, K));
        } else {
            add_slab(src_b);
            add_slab(4);
        }
    };

    auto conv_plan = [&]() {
        const uint64_t src_b = (uint64_t) dyn * E * 2;
        sp.stock_raw += src_b;
        if (q_conv_nv4 && (dyn % 16 == 0) && (E % 128 == 0)) {
            stage(src_b);
            add_slab(kernels::nvfp4_w4a8_bytes(dyn, E));
        } else if (q_conv_nv3 && (dyn % 16 == 0) && (E % 128 == 0)) {
            stage(src_b);
            add_slab(kernels::nvfp3_dual_bytes(dyn, E));
        } else {
            add_slab(src_b);
        }
    };

    for (int l = 0; l < d.layers; ++l) {
        mat_plan(qd, E, q_qo_nv3, false);      // attn_q
        mat_plan(kd, E, false, false);         // attn_k (native NVFP4 for PromptPath)
        mat_plan(kd, E, false, false);         // attn_v (native NVFP4 for PromptPath)
        mat_plan(E, qd, q_qo_nv3, false);      // attn_output
        mat_plan(d.n_ff, E, q_gu_nv3, q_gu_nv25);    // ffn_gate
        mat_plan(d.n_ff, E, q_gu_nv3, q_gu_nv25);    // ffn_up
        mat_plan(E, d.n_ff, q_dn_nv3, q_dn_nv25);    // ffn_down
        conv_plan();                           // attn_conv
        conv_plan();                           // ffn_conv
        // norms & base kernels (FP32)
        const uint64_t vec_b = (uint64_t) (2 * E + 2 * d.hd + 8 * E) * 4;
        add_slab((uint64_t) E * 4);
        add_slab((uint64_t) E * 4);
        add_slab((uint64_t) d.hd * 4);
        add_slab((uint64_t) d.hd * 4);
        add_slab((uint64_t) 4 * E * 4);
        add_slab((uint64_t) 4 * E * 4);
        sp.stock_raw += vec_b;
    }
    return true;
}

}  // namespace

DraftWeights::~DraftWeights() {
    if (pred_host) cudaFreeHost(pred_host);
    if (succ_host) cudaFreeHost(succ_host);
}

uint64_t drafter_card_bytes(const Pack& pack) {
    const DflashQuant qm = dflash_quant_from_env();
    if (qm != DflashQuant::Off && pack.geo.draft.layers > 0) {
        SlabPlan sp;
        if (compute_drafter_slab_plan(pack, qm, sp)) {
            return core::cuda_malloc_bytes(sp.total_slab);
        }
    }
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    const DflashQuant qm = dflash_quant_from_env();
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    w->qmode = qm;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;

    if (qm == DflashQuant::Off) {
        for (int j = 0; j < kTaps; ++j)
            if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
        if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
            !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
            !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
            !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
            return false;
        w->layers.assign((size_t) d.layers, DraftLayer{});
        for (int l = 0; l < d.layers; ++l) {
            DraftLayer& L = w->layers[(size_t) l];
            const std::string b = "dflash.blk." + std::to_string(l) + ".";
            if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
                !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
                !mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
                !mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, err))
                return false;
            if (!(L.conv_a = bf16_as_stored(b + "attn_conv.weight", dyn, E, reads, file, err)) ||
                !(L.conv_f = bf16_as_stored(b + "ffn_conv.weight", dyn, E, reads, file, err)) ||
                !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
                !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
                !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
                return false;
        }
        w->bytes = weight_bytes_ - before;
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                          d.layers, d.block, (double) w->bytes / (double) kGiB);
        draft_ = std::move(w);
        return true;
    }

    // ---- Optimized 100%-target-lossless path (host-mapped selector + single slab + optional load-time quant) ----
    if (qm >= DflashQuant::Nvfp4) {
        static bool selftest_done = false;
        if (!selftest_done) {
            std::string st_err;
            if (!kernels::nvfp3_dual_selftest(st_err)) {
                err = "dflash quant selftest failed: " + st_err;
                return false;
            }
            selftest_done = true;
        }
    }

    SlabPlan sp;
    if (!compute_drafter_slab_plan(pack_, qm, sp)) {
        err = "cannot size drafter slab";
        return false;
    }

    // 1. Host-map selector.pred and selector.succ in pinned host RAM (197.3 MiB saved; exact BF16 bits, ~128 KiB/draft).
    auto load_selector_host = [&](const std::string& name, void*& hptr, const uint16_t*& dptr) -> bool {
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) g.n_vocab * d.rank * 2 || t->shape.size() != 2 ||
            (int64_t) t->shape[0] != d.rank || (int64_t) t->shape[1] != g.n_vocab) {
            err = name + " is missing or has unexpected shape";
            return false;
        }
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, t->bytes, cudaHostAllocMapped) != cudaSuccess || !hp) {
            (void) cudaGetLastError();
            err = "out of pinned host memory loading " + name;
            return false;
        }
        hptr = hp;
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
            (void) cudaGetLastError();
            err = "cannot map pinned host memory for " + name;
            return false;
        }
        if (!platform::pread_all(fd_, hp, t->bytes, t->offset)) {
            err = "cannot read " + name;
            return false;
        }
        dptr = static_cast<const uint16_t*>(dp);
        w->host_selector_bytes += t->bytes;
        return true;
    };
    if (!load_selector_host("dflash.selector.pred", w->pred_host, w->pred) ||
        !load_selector_host("dflash.selector.succ", w->succ_host, w->succ))
        return false;

    // 2. Single GPU slab for all device drafter weights + one temporary staging buffer freed before return.
    uint8_t* slab = static_cast<uint8_t*>(device_buf(sp.total_slab));
    if (!slab) {
        err = "out of device memory for DFlash 2 slab (" + std::to_string(sp.total_slab >> 20) + " MiB)";
        return false;
    }
    uint64_t cur = 0;
    auto take_slab = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* p = slab + cur;
        cur += align256(bytes);
        return p;
    };

    uint8_t* d_stage = nullptr;
    cudaStream_t qst = nullptr;
    auto cleanup = [&]() {
        if (qst) cudaStreamDestroy(qst);
        if (d_stage) cudaFree(d_stage);
    };
    if (sp.max_stage > 0) {
        if (cudaMalloc(&d_stage, sp.max_stage) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "out of device memory for DFlash 2 staging buffer";
            return false;
        }
        if (cudaStreamCreateWithFlags(&qst, cudaStreamNonBlocking) != cudaSuccess) {
            cleanup();
            err = "cannot create DFlash 2 quant stream";
            return false;
        }
    }
    std::vector<uint8_t> h_stage;

    auto read_tensor_bytes = [&](const std::string& name, int want_type, uint64_t want_bytes,
                                 const TensorRef*& out_t) -> bool {
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != want_type || t->bytes != want_bytes) {
            err = name + (t ? " has unexpected type or byte size" : " is missing");
            return false;
        }
        out_t = t;
        return true;
    };

    auto load_f32_vec_slab = [&](const std::string& name, int64_t n, const float*& dst_ptr) -> bool {
        const TensorRef* t = nullptr;
        if (!read_tensor_bytes(name, kTypeBF16, (uint64_t) n * 2, t)) return false;
        std::vector<uint16_t> raw((size_t) n);
        if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) { err = "cannot read " + name; return false; }
        std::vector<float> f((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(&f[(size_t) i], &u, 4);
        }
        uint8_t* dp = take_slab((uint64_t) n * 4);
        if (core::device_copy(dp, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "H2D copy failed for " + name;
            return false;
        }
        dst_ptr = reinterpret_cast<const float*>(dp);
        return true;
    };

    auto load_bf16_slab = [&](const std::string& name, int64_t rows, int64_t cols, const uint16_t*& dst_ptr) -> bool {
        const TensorRef* t = nullptr;
        const uint64_t bytes = (uint64_t) rows * cols * 2;
        if (!read_tensor_bytes(name, kTypeBF16, bytes, t)) return false;
        uint8_t* dp = take_slab(bytes);
        core::LoadItem it;
        it.file = file; it.off = t->offset; it.bytes = bytes; it.dev = dp; it.device = device_;
        reads.add(it);
        dst_ptr = reinterpret_cast<const uint16_t*>(dp);
        return true;
    };

    auto load_nvfp4_native_slab = [&](const std::string& name, int64_t rows, int64_t K, Mat& m) -> bool {
        const TensorRef *tw = nullptr, *ts = nullptr;
        const uint64_t wbytes = (uint64_t) nvfp4p::bytes(rows, K);
        if (!read_tensor_bytes(name + ".weight", kTypeNvfp4Planes, wbytes, tw) ||
            !read_tensor_bytes(name + ".scale", kTypeF32, 4, ts))
            return false;
        uint8_t* dpw = take_slab(wbytes);
        uint8_t* dps = take_slab(4);
        core::LoadItem iw, is;
        iw.file = file; iw.off = tw->offset; iw.bytes = wbytes; iw.dev = dpw; iw.device = device_;
        is.file = file; is.off = ts->offset; is.bytes = 4; is.dev = dps; is.device = device_;
        reads.add(iw);
        reads.add(is);
        m.w = dpw;
        m.scale = reinterpret_cast<const float*>(dps);
        m.rows = rows;
        m.K = K;
        return true;
    };

    auto load_nvfp4_quant_slab = [&](const std::string& name, int64_t rows, int64_t K,
                                     bool to_nv3, bool to_nv25, Mat& m_nat, QMat& qm_out) -> bool {
        if ((!to_nv3 && !to_nv25) || (rows % 16 != 0) || (K % 128 != 0))
            return load_nvfp4_native_slab(name, rows, K, m_nat);
        const TensorRef *tw = nullptr, *ts = nullptr;
        const uint64_t wbytes = (uint64_t) nvfp4p::bytes(rows, K);
        if (!read_tensor_bytes(name + ".weight", kTypeNvfp4Planes, wbytes, tw) ||
            !read_tensor_bytes(name + ".scale", kTypeF32, 4, ts))
            return false;
        float src_gscale = 1.0f;
        if (!platform::pread_all(fd_, &src_gscale, 4, ts->offset)) { err = "cannot read " + name + ".scale"; return false; }
        h_stage.resize((size_t) wbytes);
        if (!platform::pread_all(fd_, h_stage.data(), wbytes, tw->offset)) { err = "cannot read " + name + ".weight"; return false; }
        if (cudaMemcpyAsync(d_stage, h_stage.data(), wbytes, cudaMemcpyHostToDevice, qst) != cudaSuccess) {
            err = "H2D staging failed for " + name;
            return false;
        }
        float out_gs = 1.0f;
        if (to_nv25) {
            const uint64_t qb = kernels::nvfp25_dual_bytes(rows, K);
            uint8_t* dst = take_slab(qb);
            if (!kernels::nvfp25_dual_from_nvfp4_planes(d_stage, src_gscale, rows, K, dst, &out_gs, qst)) {
                err = "nvfp25_dual quant failed for " + name;
                return false;
            }
            const kernels::Nvfp25Planes p = kernels::nvfp25_dual_split(dst, rows, K);
            qm_out = {QMat::Kind::Nvfp25, p.base, nullptr, p.sc, out_gs, rows, K};
        } else {
            const uint64_t qb = kernels::nvfp3_dual_bytes(rows, K);
            uint8_t* dst = take_slab(qb);
            if (!kernels::nvfp3_dual_from_nvfp4_planes(d_stage, src_gscale, rows, K, dst, &out_gs, qst)) {
                err = "nvfp3_dual quant failed for " + name;
                return false;
            }
            const kernels::Nvfp3Planes p = kernels::nvfp3_dual_split(dst, rows, K);
            qm_out = {QMat::Kind::Nvfp3, p.base, p.hi, p.sc, out_gs, rows, K};
        }
        return true;
    };

    const bool q_conv_nv4 = (qm == DflashQuant::Nvfp4);
    const bool q_conv_nv3 = (qm == DflashQuant::Nvfp3 || qm == DflashQuant::Nvfp25Mix || qm == DflashQuant::Nvfp25);
    const bool q_qo_nv3 = (qm == DflashQuant::Nvfp3 || qm == DflashQuant::Nvfp25Mix || qm == DflashQuant::Nvfp25);
    const bool q_gu_nv3 = (qm == DflashQuant::Nvfp3);
    const bool q_gu_nv25 = (qm == DflashQuant::Nvfp25Mix || qm == DflashQuant::Nvfp25);
    const bool q_dn_nv3 = (qm == DflashQuant::Nvfp3 || qm == DflashQuant::Nvfp25Mix);
    const bool q_dn_nv25 = (qm == DflashQuant::Nvfp25);

    auto load_conv_slab = [&](const std::string& name, int64_t rows, int64_t K,
                              const uint16_t*& dst_bf16, QMat& qm_out) -> bool {
        if ((!q_conv_nv4 && !q_conv_nv3) || (rows % 16 != 0) || (K % 128 != 0))
            return load_bf16_slab(name, rows, K, dst_bf16);
        const TensorRef* t = nullptr;
        const uint64_t bytes = (uint64_t) rows * K * 2;
        if (!read_tensor_bytes(name, kTypeBF16, bytes, t)) return false;
        h_stage.resize((size_t) bytes);
        if (!platform::pread_all(fd_, h_stage.data(), bytes, t->offset)) { err = "cannot read " + name; return false; }
        if (cudaMemcpyAsync(d_stage, h_stage.data(), bytes, cudaMemcpyHostToDevice, qst) != cudaSuccess) {
            err = "H2D staging failed for " + name;
            return false;
        }
        float out_gs = 1.0f;
        if (q_conv_nv4) {
            const uint64_t qb = kernels::nvfp4_w4a8_bytes(rows, K);
            uint8_t* dst = take_slab(qb);
            if (!kernels::nvfp4_w4a8_from_bf16(reinterpret_cast<const uint16_t*>(d_stage), rows, K, dst, &out_gs, qst)) {
                err = "nvfp4_w4a8_from_bf16 failed for " + name;
                return false;
            }
            const kernels::Nvfp4W4A8Planes p = kernels::nvfp4_w4a8_split(dst, rows, K);
            qm_out = {QMat::Kind::Nvfp4, p.codes, nullptr, p.sc, out_gs, rows, K};
        } else {
            const uint64_t qb = kernels::nvfp3_dual_bytes(rows, K);
            uint8_t* dst = take_slab(qb);
            if (!kernels::nvfp3_dual_from_bf16(reinterpret_cast<const uint16_t*>(d_stage), rows, K, dst, &out_gs, qst)) {
                err = "nvfp3_dual_from_bf16 failed for " + name;
                return false;
            }
            const kernels::Nvfp3Planes p = kernels::nvfp3_dual_split(dst, rows, K);
            qm_out = {QMat::Kind::Nvfp3, p.base, p.hi, p.sc, out_gs, rows, K};
        }
        return true;
    };

    for (int j = 0; j < kTaps; ++j)
        if (!load_nvfp4_native_slab("dflash.fc." + std::to_string(j), E, E, w->fc[j])) { cleanup(); return false; }
    if (!load_f32_vec_slab("dflash.hidden_norm.weight", E, w->hidden_norm) ||
        !load_f32_vec_slab("dflash.norm.weight", E, w->norm) ||
        !load_bf16_slab("dflash.selector.hidden.weight", d.rank, E, w->sel_h)) {
        cleanup();
        return false;
    }

    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!load_nvfp4_quant_slab(b + "attn_q", qd, E, q_qo_nv3, false, L.q, L.q_q) ||
            !load_nvfp4_native_slab(b + "attn_k", kd, E, L.k) ||
            !load_nvfp4_native_slab(b + "attn_v", kd, E, L.v) ||
            !load_nvfp4_quant_slab(b + "attn_output", E, qd, q_qo_nv3, false, L.o, L.o_q) ||
            !load_nvfp4_quant_slab(b + "ffn_gate", d.n_ff, E, q_gu_nv3, q_gu_nv25, L.gate, L.gate_q) ||
            !load_nvfp4_quant_slab(b + "ffn_up", d.n_ff, E, q_gu_nv3, q_gu_nv25, L.up, L.up_q) ||
            !load_nvfp4_quant_slab(b + "ffn_down", E, d.n_ff, q_dn_nv3, q_dn_nv25, L.down, L.down_q) ||
            !load_conv_slab(b + "attn_conv.weight", dyn, E, L.conv_a, L.conv_a_q) ||
            !load_conv_slab(b + "ffn_conv.weight", dyn, E, L.conv_f, L.conv_f_q) ||
            !load_f32_vec_slab(b + "attn_norm.weight", E, L.attn_norm) ||
            !load_f32_vec_slab(b + "post_attention_norm.weight", E, L.ffn_norm) ||
            !load_f32_vec_slab(b + "attn_q_norm.weight", d.hd, L.q_norm) ||
            !load_f32_vec_slab(b + "attn_k_norm.weight", d.hd, L.k_norm) ||
            !load_f32_vec_slab(b + "attn_conv.base", 4 * E, L.base_a) ||
            !load_f32_vec_slab(b + "ffn_conv.base", 4 * E, L.base_f)) {
            cleanup();
            return false;
        }
    }

    if (qst && cudaStreamSynchronize(qst) != cudaSuccess) {
        cleanup();
        err = "DFlash 2 quantize sync failed";
        return false;
    }
    cleanup();
    if (cur != sp.total_slab) {
        err = "DFlash 2 slab size mismatch (" + std::to_string(cur) + " != " + std::to_string(sp.total_slab) + ")";
        return false;
    }
    weight_bytes_ += sp.total_slab;
    w->bytes = weight_bytes_ - before;
    const double saved_mib = (sp.stock_raw > sp.total_slab) ? (double) (sp.stock_raw - sp.total_slab) / (double) kMiB : 0.0;
    basalt::log::info("basalt museglimmer",
                      "drafter: DFlash 2 [%s], %d layers, blocks of %d, %.2f GiB single-slab on card + %.0f MiB host-mapped selector (saved %.0f MiB raw VRAM, 100%% target-lossless)",
                      dflash_quant_name(qm), d.layers, d.block, (double) w->bytes / (double) kGiB,
                      (double) w->host_selector_bytes / (double) kMiB, saved_mib);
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
