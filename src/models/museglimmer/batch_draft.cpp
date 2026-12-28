// src/models/museglimmer/batch_draft.cpp - the DFlash 2 drafter for several sessions at once, plus solo CUDA graph
// capture (BASALT_MUSEGLIMMER_DFLASH_GRAPH, default on) using device-side pos_dev = d.bpos.
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 0) return {};
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return {model::Status::Error, "museglimmer: a draft batch of sessions of another model"};
    }
    return draft_blocks(ss.data(), anchors, pos, n, count);
}

model::Result Session::draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    const bool tree = count == 1;
    constexpr int kBlockStep = 2;
    const int ask = count == 1 ? dg.block - 1 : *std::max_element(n, n + count);
    const int B = std::min(dg.block, (std::max(ask, 1) + kBlockStep) / kBlockStep * kBlockStep);
    struct Block {
        int slot, drafts, row;
    };
    std::vector<Block> act;
    int total = 0;
    for (int i = 0; i < count; ++i) ss[i]->ds_->clear_offer();
    for (int i = 0; i < count; ++i) {
        Session& x = *ss[i];
        DraftState& ds = *x.ds_;
        if (n[i] < 1 || pos[i] < 1 || pos[i] - 1 < ds.from || pos[i] > ds.end || m_.context() - pos[i] < B) continue;
        const int tn_i = tree ? (int) std::min<int64_t>({(int64_t) m_.tree_nodes(), (int64_t) kTreeNodes, m_.context() - pos[i]}) : B;
        if (model::Result b = x.kv_back(std::min<int64_t>(pos[i] + tn_i, m_.context())); !b.ok()) {
            if (b.status == model::Status::Refused) continue;
            return b;
        }
        int drafts = (int) std::min<int64_t>({tn_i - 1, x.max_window() - 1, m_.context() - pos[i] - 1});
        if (count > 1) drafts = std::min(drafts, n[i]);
        act.push_back({i, drafts, total});
        note_written(ds, pos[i] + B);
        total += tree ? B - 1 : drafts;
    }
    if (act.empty()) return {};

    Shared& sh = *sh_;
    DraftScratch& d = sh.draft;
    const cudaStream_t s = ss[act[0].slot]->stream_;
    for (size_t a = 1; a < act.size(); ++a)
        if (cudaStreamSynchronize(ss[act[a].slot]->stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: a session's stream failed"};
    cudaStreamWaitEvent(s, sh.draft_done, 0);

    // Fast path: solo tree draft pass captured into a single CUDA graph (eliminates ~110 WDDM kernel launches/step).
    if (tree && act.size() == 1 && dflash_graph_enabled()) {
        const Block& b = act[0];
        DraftState& ds = *ss[b.slot]->ds_;
        const int64_t p0 = pos[b.slot];
        const int tn = (int) std::min<int64_t>({(int64_t) m_.tree_nodes(), (int64_t) kTreeNodes, m_.context() - p0});
        const bool can_graph = !ds.graph_failed && ds.cells > 0 && (ds.from == 0 || p0 - dg.window >= ds.from);
        if (can_graph) {
            ds.tok_h[0] = anchors[b.slot];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(d.tok, ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
            upload_positions(ds.pos_h, d.bpos, B, p0, s);

            auto emit_solo = [&]() {
                spec::dflash2::Seg seg[1];
                int r0[2] = {0, B};
                seg[0] = {ds.dk.data(), ds.dv.data(), 0, B, ds.cells, 0, d.bpos};
                const int depth = B - 1;
                {
                    bk::PdlScope pdl(true, true);
                    embed_tokens(m_, d.tok, B, d.x, s, false);
                    spec::dflash2::Scratch<float> sc;
                    sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
                    sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = d.bpos;
                    DraftOps ops{w, g_, d.act, d.xn, sh.ws, s, d.act_h, d.act_q8};
                    spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, seg, 1, r0, B, d.att_cells, s);
                    wg::norm_pack(d.x + E, w.norm, dg.eps, E, depth, d.act, nullptr, s);
                    const Mat& hm = m_.head();
                    product(sh, hm, sh.hraw, hm.rows, depth, d.act, s);
                    wg::Call cs;
                    cs.fmt = wg::Format::Bf16;
                    cs.K = E;
                    cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
                    wg::gemm(cs, d.act, depth, sh.ws, s);
                }
                bk::row_logprobs(sh.hraw, depth, (int) V, d.tok + 1, dg.top_k, d.lp, d.lp_scratch, s, m_.head().rows);
                bk::candidate_tree(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, depth,
                                   tn, ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes, d.pairs);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
            };

            if (ds.graph_B != B || ds.graph_tn != tn) {
                ds.graph = core::CapturedGraph{};
                ds.graph_B = B;
                ds.graph_tn = tn;
                ds.graph_warmed = false;
            }
            std::string gerr;
            bool ran = false;
            if (ds.graph.valid()) {
                ran = ds.graph.launch(s, gerr);
            } else if (!ds.graph_warmed) {
                emit_solo();
                ds.graph_warmed = true;
                ran = true;
            } else {
                core::CapturedGraph gr;
                if (gr.begin(s, gerr)) {
                    emit_solo();
                    if (gr.end(s, gerr) && gr.launch(s, gerr)) {
                        ds.graph = std::move(gr);
                        ran = true;
                    }
                }
                if (!ran) {
                    (void) cudaGetLastError();
                    ds.graph_failed = true;
                    gerr.clear();
                    emit_solo();
                    ran = true;
                }
            }
            if (!ran) return {model::Status::Error, "museglimmer: drafter graph: " + gerr};
            cudaEventRecord(sh.draft_done, s);
            std::string err;
            if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
            ds.pending = b.drafts;
            ds.tree_ready = true;
            return {};
        }
    }

    const int per = std::max(1, std::min(sh.R / B, kernels::kWindowSegsMax));
    const bool combine = act.size() > (size_t) per && total <= sh.R && total <= wg::kRows;
    for (size_t a0 = 0; a0 < act.size(); a0 += (size_t) per) {
        const int S = (int) std::min<size_t>((size_t) per, act.size() - a0), R = S * B;
        spec::dflash2::Seg seg[kernels::kWindowSegsMax];
        int r0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k].slot;
            DraftState& ds = *ss[i]->ds_;
            r0[k + 1] = r0[k] + B;
            ds.tok_h[0] = anchors[i];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(d.tok + r0[k], ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
            upload_positions(ds.pos_h, d.bpos + (size_t) r0[k] * 3, B, pos[i], s);
            seg[k] = {ds.dk.data(), ds.dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
        }
        const size_t end = a0 + (size_t) S;
        const int start = act[a0].row;
        const int limit = end == act.size() ? total : act[end].row;
        const int base = combine ? 0 : start;
        const int Rh = limit - base;
        {
            bk::PdlScope pdl(true, true);
            embed_tokens(m_, d.tok, R, d.x, s, false);
            spec::dflash2::Scratch<float> sc;
            sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
            sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = d.bpos;
            DraftOps ops{w, g_, d.act, d.xn, sh.ws, s, d.act_h, d.act_q8};
            spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, seg, S, r0, R, d.att_cells, s);
            const float* rows = d.x + E;
            if (S > 1) {
                for (int k = 0; k < S; ++k) {
                    const Block& b = act[a0 + (size_t) k];
                    cudaMemcpyAsync(d.tmp + (size_t) (b.row - start) * E, d.x + (size_t) (r0[k] + 1) * E,
                                    (size_t) b.drafts * E * 4, cudaMemcpyDeviceToDevice, s);
                }
                rows = d.tmp;
            }
            auto* packed = static_cast<uint16_t*>(combine ? d.dact : d.act);
            wg::norm_pack(rows, w.norm, dg.eps, E, limit - start, packed + (size_t) (start - base) * E, nullptr, s);
            if (combine && end < act.size()) continue;
            const Mat& hm = m_.head();
            product(sh, hm, sh.hraw, hm.rows, Rh, packed, s);
            wg::Call cs;
            cs.fmt = wg::Format::Bf16;
            cs.K = E;
            cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
            wg::gemm(cs, packed, Rh, sh.ws, s);
        }
        for (size_t a = combine ? 0 : a0; a < end; ++a) {
            const Block& b = act[a];
            DraftState& ds = *ss[b.slot]->ds_;
            const int row = b.row - base;
            const int depth = tree ? B - 1 : b.drafts;
            bk::row_logprobs(sh.hraw + (size_t) row * m_.head().rows, depth, (int) V, d.tok + 1, dg.top_k, d.lp,
                             d.lp_scratch, s, m_.head().rows);
            if (tree) {
                const int tn = (int) std::min<int64_t>({(int64_t) m_.tree_nodes(), (int64_t) kTreeNodes, m_.context() - pos[b.slot]});
                bk::candidate_tree(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, depth,
                                   tn, ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes, d.pairs);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
            } else {
                bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, depth, ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
                cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
            }
        }
    }
    cudaEventRecord(sh.draft_done, s);
    for (size_t a = 1; a < act.size(); ++a) cudaStreamWaitEvent(ss[act[a].slot]->stream_, sh.draft_done, 0);
    std::string err;
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    for (const Block& b : act) {
        DraftState& ds = *ss[b.slot]->ds_;
        ds.pending = b.drafts;
        ds.tree_ready = tree;
    }
    return {};
}

void Session::batch_commit(const model::BatchView& v) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    DraftScratch& d = sh_->draft;
    const cudaStream_t s = v.stream;
    const int R = v.w.rows, E = g_.n_embd;
    wg::norm_pack(d.dacc, w.hidden_norm, dg.eps, E, R, d.dact, nullptr, s);
    DraftOps ops{w, g_, d.dact, nullptr, sh_->ws, s};
    const spec::dflash2::Shape sh = draft_shape(g_);
    kernels::PrepSegs ps;
    ps.n = v.n;
    for (int i = 0; i < v.n; ++i) {
        ps.row0[i] = v.w.segs[(size_t) i].row0;
        ps.cell0[i] = x_->io + x_->R + ps.row0[i];
    }
    ps.row0[v.n] = R;
    for (int l = 0; l < dg.layers; ++l) {
        ops.kv(l, d.dact, d.dk, d.dv, R);
        for (int i = 0; i < v.n; ++i) {
            DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
            ps.kc[i] = ds.dk[(size_t) l];
            ps.vc[i] = ds.dv[(size_t) l];
        }
        kernels::attn_qk_prepare_segs(nullptr, d.dk, d.dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, d.cpos, 0, sh.n_kv, nullptr, ps, s,
                                      sh.head_dim, false, ds_->cells);
    }
}

}  // namespace basalt::models::museglimmer
