// src/models/museglimmer/drafter.hpp - Muse Glimmer's DFlash 2 drafter (the pack's dflash.* tensors, Meta's assistant
// release: tools/convert/checkpoint_museglimmer_drafter.py) on the main card beside the model.
//
// Supports load-time 100%-target-lossless compression via BASALT_MUSEGLIMMER_DFLASH_QUANT=off|sel|nvfp4|nvfp3|nvfp25:
//   - sel:    host-mapped BF16 selector codebooks (pred/succ, -197 MiB) + single device slab (-43 MiB), bit-exact drafts
//   - nvfp4:  sel + 10x BF16 conv weights -> Blackwell NVFP4 W4.5A8 (-152 MiB, 3.6x fewer conv reads)
//   - nvfp3:  sel + 10x conv + 25x blk.{q,o,gate,up,down} -> NVFP3-DUAL W3.5A8 + fused SwiGLU->Q8_1 (-675 MiB total)
//   - nvfp25: sel + 10x conv + 10x blk.{q,o} -> NVFP3-DUAL + 15x blk.{gate,up,down} -> NVFP2.5-DUAL W2.5A8 (-913 MiB)
// Because the target verifies every draft token, target output distribution and greedy parity are 100% lossless.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp3_dual.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

enum class DflashQuant { Off = 0, Sel = 1, Nvfp4 = 2, Nvfp3 = 3, Nvfp25Mix = 4, Nvfp25 = 5 };

inline DflashQuant dflash_quant_from_env() {
    const char* v = std::getenv("BASALT_MUSEGLIMMER_DFLASH_QUANT");
    if (!v || !*v || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0)
        return DflashQuant::Off;
    if (std::strcmp(v, "sel") == 0 || std::strcmp(v, "SEL") == 0) return DflashQuant::Sel;
    if (std::strcmp(v, "nvfp4") == 0 || std::strcmp(v, "NVFP4") == 0) return DflashQuant::Nvfp4;
    if (std::strcmp(v, "nvfp3") == 0 || std::strcmp(v, "NVFP3") == 0 || std::strcmp(v, "1") == 0)
        return DflashQuant::Nvfp3;
    if (std::strcmp(v, "nvfp25_mix") == 0 || std::strcmp(v, "NVFP25_MIX") == 0)
        return DflashQuant::Nvfp25Mix;
    if (std::strcmp(v, "nvfp25") == 0 || std::strcmp(v, "NVFP25") == 0 || std::strcmp(v, "nvfp2.5") == 0)
        return DflashQuant::Nvfp25;
    return DflashQuant::Off;
}

inline const char* dflash_quant_name(DflashQuant q) {
    switch (q) {
        case DflashQuant::Sel: return "sel";
        case DflashQuant::Nvfp4: return "nvfp4";
        case DflashQuant::Nvfp3: return "nvfp3";
        case DflashQuant::Nvfp25Mix: return "nvfp25_mix";
        case DflashQuant::Nvfp25: return "nvfp25";
        default: return "off";
    }
}

inline bool dflash_graph_enabled() {
    const char* v = std::getenv("BASALT_MUSEGLIMMER_DFLASH_GRAPH");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0;
}

/// Compact quantized drafter matrix (NVFP4 W4.5A8, NVFP3-DUAL W3.5A8, or NVFP2.5-DUAL W2.5A8).
struct QMat {
    enum class Kind : uint8_t { None = 0, Nvfp4 = 1, Nvfp3 = 2, Nvfp25 = 3 };
    Kind kind = Kind::None;
    const uint8_t* p0 = nullptr;   ///< codes (nv4) or base (nv3/nv25)
    const uint8_t* p1 = nullptr;   ///< hi (nv3) or nullptr
    const uint8_t* sc = nullptr;   ///< UE4M3 micro-scales [rows, K/16]
    float gscale = 1.0f;
    int64_t rows = 0, K = 0;
    bool active() const { return kind != Kind::None; }
};

struct DraftLayer {
    Mat q, k, v, o, gate, up, down;                      ///< NVFP4 planes as released (k, v always native for PromptPath)
    const uint16_t *conv_a = nullptr, *conv_f = nullptr; ///< BF16 [4 E / group][E]: when unquantized
    QMat q_q, o_q, gate_q, up_q, down_q, conv_a_q, conv_f_q;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;    ///< the convolutions' base kernels [2][2][E]
};

struct DraftWeights {
    ~DraftWeights();
    DraftGeometry g;
    DflashQuant qmode = DflashQuant::Off;
    Mat fc[kTaps];                                       ///< tap j's block of the feature projection [E][E]
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t* sel_h = nullptr;                     ///< BF16 [rank][E]
    const uint16_t *pred = nullptr, *succ = nullptr;     ///< BF16 [vocab][rank] (device or mapped pinned host)
    void *pred_host = nullptr, *succ_host = nullptr;     ///< pinned host backing when selector is host-mapped
    std::vector<DraftLayer> layers;
    uint64_t bytes = 0;
    uint64_t host_selector_bytes = 0;
};

/// One session's rings, in bytes (fp16 keys and values of every drafter layer).
inline uint64_t draft_ring_bytes(const DraftGeometry& d) {
    return (uint64_t) d.layers * 2 * draft_ring_cells(d) * d.n_kv * d.hd * 2;
}

/// The drafter's scratch beside a forward's (Shared's, R rows): the taps' sum and a block's buffers.
struct DraftScratch {
    float* dacc = nullptr;       ///< [R][E] the taps' projected sum of the window's rows
    float* dtmp = nullptr;       ///< [R][E] a tap's product before it is added
    void* dact = nullptr;        ///< bf16 rows [R][E] of a tap, then of the context's normed rows
    float *dk = nullptr, *dv = nullptr;   ///< [R][n_kv hd] the context's keys and values before their prep
    int32_t* cpos = nullptr;     ///< [R][3] the context rows' positions
    // a block (kRows rows)
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr;
    float *bqo = nullptr, *battn = nullptr, *tmp = nullptr;
    void *act = nullptr, *act_h = nullptr;   ///< bf16 inputs [B][max(E, qd)] and [B][ff] (or packed Q8_1 when fused SwiGLU)
    void* act_q8 = nullptr;                  ///< Q8_1 activation buffer [B][max(E, qd)] for quantized drafter GEMMs
    float *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr;
    float* pairs = nullptr;                  ///< a block's selector dots of every candidate pair (candidate_path_pair_floats)
    int32_t *tok = nullptr, *bpos = nullptr;
    int64_t att_cells = 0;
};

/// A session's drafter: its rings, what they hold, and its last block's drafts.
constexpr float kTreeTemp = 1.0f / 0.6f;

struct DraftState {
    std::vector<uint16_t*> dk, dv;   ///< [layer] fp16 [cells][n_kv][hd], position p in cell p % cells
    int64_t cells = 0;
    int64_t from = 0;                ///< the lowest position the rings hold for this conversation
    int64_t end = 0;                 ///< the position after the last committed row
    int32_t* anchor = nullptr;       ///< device: the block's anchor
    int32_t* ids = nullptr;          ///< device [kRows]: the drafts
    float* conf = nullptr;           ///< device [kRows]: their chances
    int32_t* ids_h = nullptr;        ///< pinned copies
    float* conf_h = nullptr;
    int32_t* tok_h = nullptr;        ///< pinned staging: a block's tokens [kRows], positions [kRows][3], a commit's positions
    int32_t* pos_h = nullptr;
    int32_t* cpos_h = nullptr;       ///< [kBatchRows][3]
    int pending = 0;                 ///< drafts the last draft_begin started
    kernels::DraftTree* tree = nullptr;
    kernels::DraftTree* tree_h = nullptr;
    float* tree_scale = nullptr;     ///< device [2][kTreeNodes]: candidate_tree's unary and coupling scales by depth
    bool tree_ready = false;         ///< tree_h holds the last draft_begin's tree
    int tree_offered = 0;            ///< the nodes after the root that draft_end offered
    core::CapturedGraph graph;       ///< captured solo DFlash 2 draft pass (pos_dev = d.bpos)
    int graph_B = 0;
    int graph_tn = 0;
    bool graph_warmed = false;
    bool graph_failed = false;

    void clear_offer() {
        pending = 0;
        tree_ready = false;
        tree_offered = 0;
    }

    void rewind(int64_t pos) {
        end = std::min(end, pos);
        from = std::min(from, end);
        clear_offer();
    }
};

inline spec::dflash2::Shape draft_shape(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    spec::dflash2::Shape sh;
    sh.H = g.n_embd;
    sh.n_head = d.n_head;
    sh.n_kv = d.n_kv;
    sh.head_dim = d.hd;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) g.n_embd / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.rope = spec::dflash2::block_rope(d.hd, d.rope_base);
    return sh;
}

// The drafter's products on the window gemm (spec/dflash2_block.hpp's Ops): native NVFP4/BF16 when unquantized,
// or int8 Tensor Core NVFP4/NVFP3-DUAL/NVFP2.5-DUAL with fused SwiGLU->Q8_1 when BASALT_MUSEGLIMMER_DFLASH_QUANT is set.
struct DraftOps {
    const DraftWeights& w;
    const Geometry& g;
    void* abuf;                 // the products' bf16 rows
    float* xn;                  // the normed fp32 rows (the convolutions read them)
    const kernels::wgemm::Workspace& ws;
    cudaStream_t s;
    void* hbuf = nullptr;       // a block's pass: SwiGLU bf16 (or packed Q8_1 when gate/up are quantized)
    void* act_q8 = nullptr;     // scratch Q8_1 activation buffer [B][max(E, qd)]

    spec::dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return w.g.n_ff; }
    const void* norm(spec::dflash2::Kind, int, const float* x, const float* nw, int R) {
        kernels::wgemm::norm_pack(x, nw, w.g.eps, g.n_embd, R, abuf, xn, s);
        return abuf;
    }
    // Only the down projection asks for act(): its input is already packed by SwiGLU.
    const void* act(spec::dflash2::Kind, int, const float*, int, int) { return hbuf; }
    void* attn_act() { return abuf; }
    int64_t ld_dyn() const { return 4 * (int64_t) g.n_embd / w.g.conv_group; }
    const void* conv_act(spec::dflash2::Kind, int, const float* x, const float* dyn, const float* base, int R,
                         const kernels::WindowSegs* segs) {
        kernels::dyn_conv2_bf16(x, dyn, ld_dyn(), base, abuf, R, g.n_embd, w.g.conv_group, s, segs);
        return abuf;
    }
    static kernels::wgemm::Matrix mat(const Mat& m, float* y, int64_t ld) { return {m.w, m.rows, m.scale, y, ld}; }
    void run(kernels::wgemm::Call& c, const void* a, int R) { kernels::wgemm::gemm(c, a, R, ws, s); }

    void run_qmat(const QMat& qm, const void* a_q8, float* y, int R) {
        if (qm.kind == QMat::Kind::Nvfp4)
            kernels::nvfp4_w4a8_mmvq(qm.p0, qm.sc, qm.gscale, a_q8, y, (int) qm.K, (int) qm.rows, R, s);
        else if (qm.kind == QMat::Kind::Nvfp3)
            kernels::nvfp3_dual_mmvq(qm.p0, qm.p1, qm.sc, qm.gscale, a_q8, y, (int) qm.K, (int) qm.rows, R, s);
        else
            kernels::nvfp25_dual_mmvq(qm.p0, qm.sc, qm.gscale, a_q8, y, (int) qm.K, (int) qm.rows, R, s);
    }

    void prod(spec::dflash2::Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (k == spec::dflash2::Kind::ConvA || k == spec::dflash2::Kind::ConvF) {
            const QMat& qm = (k == spec::dflash2::Kind::ConvA) ? L.conv_a_q : L.conv_f_q;
            if (qm.active()) {
                kernels::nvfp3_dual_quantize_bf16_to_q8_1(static_cast<const uint16_t*>(a), act_q8, (int) qm.K, R, s);
                run_qmat(qm, act_q8, y, R);
                return;
            }
            kernels::wgemm::Call c;
            const int64_t dyn = ld_dyn();
            c.fmt = kernels::wgemm::Format::Bf16;
            c.K = g.n_embd;
            c.m[0] = {(const uint8_t*) (k == spec::dflash2::Kind::ConvA ? L.conv_a : L.conv_f), dyn, nullptr, y, dyn};
            run(c, a, R);
            return;
        }
        if (k == spec::dflash2::Kind::O && L.o_q.active()) {
            kernels::nvfp3_dual_quantize_bf16_to_q8_1(static_cast<const uint16_t*>(a), act_q8, (int) L.o_q.K, R, s);
            run_qmat(L.o_q, act_q8, y, R);
            return;
        }
        if (k == spec::dflash2::Kind::Down && L.down_q.active()) {
            // hbuf already holds packed Q8_1 written directly by fused swiglu!
            run_qmat(L.down_q, a, y, R);
            return;
        }
        kernels::wgemm::Call c;
        const Mat& m = k == spec::dflash2::Kind::O ? L.o : L.down;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = m.K;
        c.m[0] = mat(m, y, m.rows);
        run(c, a, R);
    }

    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (L.q_q.active()) {
            kernels::nvfp3_dual_quantize_bf16_to_q8_1(static_cast<const uint16_t*>(a), act_q8, (int) L.q_q.K, R, s);
            run_qmat(L.q_q, act_q8, q, R);
            kernels::wgemm::Call c;
            c.fmt = kernels::wgemm::Format::Nvfp4;
            c.K = g.n_embd;
            c.m[0] = mat(L.k, k, L.k.rows);
            c.m[1] = mat(L.v, v, L.v.rows);
            c.n = 2;
            run(c, a, R);
            return;
        }
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.q, q, L.q.rows);
        c.m[1] = mat(L.k, k, L.k.rows);
        c.m[2] = mat(L.v, v, L.v.rows);
        c.n = 3;
        run(c, a, R);
    }

    void swiglu(int l, const float*, const void* a, float*, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (L.gate_q.active() && L.up_q.active()) {
            kernels::nvfp3_dual_quantize_bf16_to_q8_1(static_cast<const uint16_t*>(a), act_q8, (int) L.gate_q.K, R, s);
            if (L.gate_q.kind == QMat::Kind::Nvfp25) {
                kernels::nvfp25_dual_mmvq_swiglu_q8_1(L.gate_q.p0, L.gate_q.sc, L.gate_q.gscale,
                                                      L.up_q.p0, L.up_q.sc, L.up_q.gscale,
                                                      act_q8, hbuf, (int) L.gate_q.K, (int) L.gate_q.rows, R, s);
            } else {
                kernels::nvfp3_dual_mmvq_swiglu_q8_1(L.gate_q.p0, L.gate_q.p1, L.gate_q.sc, L.gate_q.gscale,
                                                     L.up_q.p0, L.up_q.p1, L.up_q.sc, L.up_q.gscale,
                                                     act_q8, hbuf, (int) L.gate_q.K, (int) L.gate_q.rows, R, s);
            }
            return;
        }
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.gate, nullptr, L.gate.rows);
        c.m[1] = mat(L.up, nullptr, L.up.rows);
        c.n = 2;
        c.epi = kernels::wgemm::Epilogue::SwiGLU;
        c.act_out = hbuf;
        run(c, a, R);
    }

    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.k, k, L.k.rows);
        c.m[1] = mat(L.v, v, L.v.rows);
        c.n = 2;
        run(c, a, n);
    }
};

// rows' positions pos .. pos + n - 1 as [n][3] (every axis the same) in pinned `h`, then on the device in `d`
inline void upload_positions(int32_t* h, int32_t* d, int n, int64_t pos, cudaStream_t s) {
    for (int t = 0; t < n; ++t) h[t * 3] = h[t * 3 + 1] = h[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(d, h, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
}

inline void note_reset(DraftState& ds, int64_t pos) {
    ds.from = ds.end = pos;
    ds.clear_offer();
}

inline void note_written(DraftState& ds, int64_t to) { ds.from = std::max(ds.from, to - ds.cells); }

inline void note_commit(DraftState& ds, int64_t pos, int n) {
    if (pos == 0 || pos > ds.end || pos < ds.from) ds.from = pos;
    note_written(ds, pos + n);
    ds.end = pos + n;
    ds.clear_offer();
}

inline void note_rewind(DraftState& ds, int64_t pos) {
    if (pos > ds.end) note_reset(ds, pos);
    else ds.rewind(pos);
}

/// The scratch for a forward of R rows, one allocation each through `a` (bytes -> pointer; a counting `a` sizes it).
template <class A>
void lay_draft(DraftScratch& s, const Geometry& g, int64_t R, int64_t B, A&& a) {
    const DraftGeometry& d = g.draft;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    auto i = [&](int64_t n) { return (int32_t*) a((size_t) n * 4); };
    s.dacc = f(R * E), s.dtmp = f(R * E);
    s.dact = a((size_t) R * E * 2);
    s.dk = f(R * kd), s.dv = f(R * kd);
    s.cpos = i(R * 3);
    if (!B) return;   // side prefill only commits context rows
    s.x = f(B * E), s.xn = f(B * E), s.dyn = f(B * 4 * E / d.conv_group);
    s.bq = f(B * qd), s.bk = f(B * kd), s.bv = f(B * kd), s.bqo = f(B * qd), s.tmp = f(B * E);
    s.att_cells = draft_ring_cells(d);
    s.battn = f((int64_t) kernels::gqa_decode_scratch_floats(s.att_cells, (int) B, d.n_head, d.hd));
    s.act = a((size_t) B * std::max(E, qd) * 2);
    s.act_h = a((size_t) B * d.n_ff * 2);
    s.act_q8 = (dflash_quant_from_env() >= DflashQuant::Nvfp4)
        ? a(kernels::native_q8_1_bytes((int) std::max(E, qd), (int) B))
        : nullptr;
    s.sel = f(B * d.rank);
    s.lp = f(kRows * kernels::kLogprobStride);
    s.lp_scratch = f((int64_t) kernels::row_logprobs_scratch_floats(kRows, g.n_vocab));
    s.pairs = f((int64_t) kernels::candidate_path_pair_floats((int) B, d.top_k));
    s.tok = i(B), s.bpos = i(B * 3);
}

}  // namespace basalt::models::museglimmer
