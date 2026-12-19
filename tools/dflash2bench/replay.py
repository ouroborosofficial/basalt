"""Offline DFlash2 acceptance measurement for mistral5 (NemoChonk) on Basalt tap dumps.

Replicates the engine's exact drafting semantics (qwen4exp Dflash2Drafter):
  - single forward pass per round: row 0 = anchor embedding, rows 1..B-1 = mask embedding
  - context K/V = projections of fc+norm'd taps at positions strictly before the anchor, sliding-window gated
  - conv-4 dynamic depthwise convolution, prepare/finish pairs per sublayer, in-block predecessors only
  - NeoX rope fp32 theta 10000, no rope on the full-attention layer
  - head = target output.weight; candidate path: unary logprob + selector pair score, argmax walk
Then the chain simulation: accept the matching prefix, bonus token, advance, repeat.
"""
import argparse
import json
import struct
import sys
import time

import numpy as np
import torch

torch.set_grad_enabled(False)

E = 3072
NSLOTS = 5
REC_TAP = 4 + NSLOTS * E * 4
BLK = 16
D1 = BLK - 1


def read_dump(tap_path):
    """Split the tap and token dumps into generations at the (-1) boundary sentinels."""
    gens_taps = []
    taps = {}
    with open(tap_path, 'rb') as f:
        data = f.read()
    n = len(data) // REC_TAP
    assert len(data) % REC_TAP == 0, f'tap dump size {len(data)} not a multiple of {REC_TAP}'
    for i in range(n):
        pos = struct.unpack_from('<i', data, i * REC_TAP)[0]
        if pos == -1:
            gens_taps.append(taps)
            taps = {}
            continue
        arr = np.frombuffer(data, dtype=np.float32, count=NSLOTS * E, offset=i * REC_TAP + 4).reshape(NSLOTS, E).copy()
        if pos in taps:
            print(f'WARN: duplicate tap pos {pos}', file=sys.stderr)
        taps[pos] = arr
    gens_taps.append(taps)

    gens_toks = []
    toks = {}
    with open(tap_path + '.tokens', 'rb') as f:
        raw = f.read()
    m = len(raw) // 16
    assert len(raw) % 16 == 0
    for i in range(m):
        pos, tok = struct.unpack_from('<qq', raw, i * 16)
        if pos == -1:
            gens_toks.append(toks)
            toks = {}
            continue
        if pos in toks and toks[pos] != tok:
            print(f'WARN: token conflict at pos {pos}: {toks[pos]} vs {tok}', file=sys.stderr)
        toks[pos] = tok
    gens_toks.append(toks)

    out = []
    for i in range(max(len(gens_taps), len(gens_toks))):
        t = gens_taps[i] if i < len(gens_taps) else {}
        tk = gens_toks[i] if i < len(gens_toks) else {}
        if t or tk:
            out.append((t, tk))
    return out


class ShardTable:
    """A [V, E] bf16 table inside one of the consolidated shards, lazy rows or full fp32."""

    def __init__(self, files, key):
        self.key = key
        self.meta = None
        for path in files:
            with open(path, 'rb') as f:
                ln = struct.unpack('<Q', f.read(8))[0]
                hdr = json.loads(f.read(ln))
            if key in hdr:
                self.meta = (path, ln, hdr[key]['data_offsets'], hdr[key]['shape'])
                break
        assert self.meta is not None, f'{key} not found in {files}'

    def rows(self, ids):
        path, ln, (o0, _), shape = self.meta
        width = shape[1]
        out = torch.empty((len(ids), width), dtype=torch.bfloat16)
        start = 8 + ln + o0
        with open(path, 'rb') as f:
            for i, tid in enumerate(ids):
                f.seek(start + int(tid) * width * 2)
                out[i] = torch.frombuffer(bytearray(f.read(width * 2)), dtype=torch.bfloat16)
        return out

    def full_fp32(self):
        path, ln, (o0, o1), shape = self.meta
        with open(path, 'rb') as f:
            f.seek(8 + ln + o0)
            raw = f.read(o1 - o0)
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).float()


def rmsnorm(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


class Drafter:
    def __init__(self, drafter_path, cfg):
        self.cfg = cfg
        sd = {}
        with open(drafter_path, 'rb') as f:
            ln = struct.unpack('<Q', f.read(8))[0]
            hdr = json.loads(f.read(ln))
            base = 8 + ln
            for k, info in hdr.items():
                if k == '__metadata__':
                    continue
                f.seek(base + info['data_offsets'][0])
                raw = f.read(info['data_offsets'][1] - info['data_offsets'][0])
                sd[k] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(info['shape']).float()
        self.sd = sd
        d = cfg['dflash_config']
        self.block = d['block_size']
        self.conv_k = d['conv_kernel_size']
        self.conv_group = d['conv_group_size']
        self.mask_id = d['mask_token_id']
        self.rank = d['selector_rank']
        self.top_k = d['selector_top_k']
        self.layers = cfg['num_hidden_layers']
        self.heads = cfg['num_attention_heads']
        self.kv = cfg['num_key_value_heads']
        self.hd = cfg['head_dim']
        self.window = cfg['sliding_window']
        self.no_rope = set(cfg.get('no_rope_layers', []))
        self.full_attn = set(i for i, t in enumerate(cfg['layer_types']) if t == 'full_attention')
        self.groups = E // self.conv_group
        self.eps = cfg['rms_norm_eps']
        self.expand = self.heads // self.kv

    def rope(self, positions):
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        fr = positions.float()[:, None] * inv[None, :]
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos(), emb.sin()

    def apply_rope(self, x, cos, sin):
        c = cos[:, None, :]
        s = sin[:, None, :]
        return x * c + rotate_half(x) * s

    def conv_op(self, x, dyn, base):
        # x [B, H], dyn [B, taps, groups], base [taps, H]; in-block predecessors, zeros before offset 0
        B, H = x.shape
        bs = self.block
        nblocks = B // bs
        xb = x.reshape(nblocks, bs, self.groups, self.conv_group)
        dynb = dyn.reshape(nblocks, bs, self.conv_k, self.groups, 1)
        baseb = base.reshape(self.conv_k, self.groups, self.conv_group)
        out = torch.zeros_like(xb)
        for t in range(self.conv_k):
            if t == 0:
                shifted = xb
            else:
                shifted = torch.zeros_like(xb)
                shifted[:, t:] = xb[:, :-t]
            k = baseb[t][None, None] + dynb[:, :, t]
            out = out + shifted * k
        return out.reshape(B, H)

    def project_ctx(self, taps):
        # taps [P, 5, E] fp32 -> ctx [P, E]
        flat = taps.reshape(taps.shape[0], NSLOTS * E)
        return rmsnorm(flat @ self.sd['fc.weight'].t(), self.sd['hidden_norm.weight'], self.eps)

    def forward_block(self, noise_emb, positions_noise, ctx_lk, ctx_lv, ctx_pos, anchor_pos):
        """One draft pass. noise_emb [B,E]; ctx_lk/ctx_lv [P,kv,hd] per layer list; ctx_pos LongTensor [P].
        Returns final-normed hidden [B, E]."""
        B = noise_emb.shape[0]
        P = ctx_pos.shape[0]
        h = noise_emb
        cos_n, sin_n = self.rope(positions_noise)
        neg = torch.tensor(torch.finfo(torch.float32).min)
        for l in range(self.layers):
            pfx = f'layers.{l}.'
            hn = rmsnorm(h, self.sd[pfx + 'input_layernorm.weight'], self.eps)
            dyn = hn @ self.sd[pfx + 'attention_conv.kernel_projection.weight'].t()
            dyn = dyn.reshape(B, 2, self.conv_k, self.groups)
            conv_in = self.conv_op(hn, dyn[:, 0], self.sd[pfx + 'attention_conv.base_kernel'][0])
            q = (conv_in @ self.sd[pfx + 'self_attn.q_proj.weight'].t()).reshape(B, self.heads, self.hd)
            k_n = (conv_in @ self.sd[pfx + 'self_attn.k_proj.weight'].t()).reshape(B, self.kv, self.hd)
            v_n = (conv_in @ self.sd[pfx + 'self_attn.v_proj.weight'].t()).reshape(B, self.kv, self.hd)
            q = rmsnorm(q, self.sd[pfx + 'self_attn.q_norm.weight'], self.eps)
            k_n = rmsnorm(k_n, self.sd[pfx + 'self_attn.k_norm.weight'], self.eps)
            k_c, v_c = ctx_lk[l], ctx_lv[l]
            k = torch.cat([k_c, k_n], dim=0) if P else k_n
            v = torch.cat([v_c, v_n], dim=0) if P else v_n
            kv_pos = torch.cat([ctx_pos, positions_noise]) if P else positions_noise.clone()
            if l not in self.no_rope:
                cos_k, sin_k = self.rope(kv_pos)
                q = self.apply_rope(q, cos_n, sin_n)
                k = self.apply_rope(k, cos_k, sin_k)
            KV = P + B
            kge = k.repeat_interleave(self.expand, dim=1)  # [KV, heads, hd]
            vge = v.repeat_interleave(self.expand, dim=1)
            qf = q.permute(1, 0, 2)          # [heads, B, hd]
            kf = kge.permute(1, 2, 0)        # [heads, hd, KV]
            sc = torch.bmm(qf, kf) * (self.hd ** -0.5)   # [heads, B, KV]
            # visibility mask [B, KV]
            o = torch.arange(B)[:, None]
            kv_idx = torch.arange(KV)[None, :]
            is_ctx = kv_idx < P
            ctx_vis = (kv_pos[None, :] < anchor_pos)
            if l not in self.full_attn:
                ctx_vis = ctx_vis & (((anchor_pos + o) - kv_pos[None, :]) < self.window)
            vis = torch.where(is_ctx, ctx_vis, torch.ones_like(ctx_vis))
            sc = torch.where(vis[:, None, :].expand(B, self.heads, KV).permute(1, 0, 2), sc, neg)
            att = torch.softmax(sc, dim=-1)              # [heads, B, KV]
            vf = vge.permute(1, 0, 2)                    # [heads, KV, hd]
            out = torch.bmm(att, vf).permute(1, 0, 2).reshape(B, self.heads * self.hd)
            attn_out = out @ self.sd[pfx + 'self_attn.o_proj.weight'].t()
            fin = self.conv_op(attn_out, dyn[:, 1], self.sd[pfx + 'attention_conv.base_kernel'][1])
            h = h + fin
            # MLP side
            hn = rmsnorm(h, self.sd[pfx + 'post_attention_layernorm.weight'], self.eps)
            dyn = hn @ self.sd[pfx + 'mlp_conv.kernel_projection.weight'].t()
            dyn = dyn.reshape(B, 2, self.conv_k, self.groups)
            conv_in = self.conv_op(hn, dyn[:, 0], self.sd[pfx + 'mlp_conv.base_kernel'][0])
            mm = torch.nn.functional.silu(conv_in @ self.sd[pfx + 'mlp.gate_proj.weight'].t()) * (
                conv_in @ self.sd[pfx + 'mlp.up_proj.weight'].t())
            mm = mm @ self.sd[pfx + 'mlp.down_proj.weight'].t()
            fin = self.conv_op(mm, dyn[:, 1], self.sd[pfx + 'mlp_conv.base_kernel'][1])
            h = h + fin
        return rmsnorm(h, self.sd['norm.weight'], self.eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--drafter', default='C:/models/nemochonk-gguf/dflash2-st/model.safetensors')
    ap.add_argument('--config', default='C:/models/nemochonk-gguf/dflash2-st/config.json')
    ap.add_argument('--shards', default='D:/nemochonk-work/weights')
    ap.add_argument('--meta', default='', help='json with per-generation prompt lengths (boundary positions)')
    ap.add_argument('--max-rounds', type=int, default=0)
    ap.add_argument('--gen', type=int, default=-1)
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    print('loading drafter...', flush=True)
    dr = Drafter(args.drafter, cfg)
    print('reading dump...', flush=True)
    gens = read_dump(args.dump)
    print(f'{len(gens)} generation(s) in dump', flush=True)
    files = [f'{args.shards}/consolidated-0000{i}-of-00004.safetensors' for i in range(1, 5)]
    emb = ShardTable(files, 'tok_embeddings.weight')
    head = ShardTable(files, 'output.weight')
    print('loading head fp32...', flush=True)
    W_head = head.full_fp32()
    mask_row = emb.rows([dr.mask_id]).float()
    prompt_lens = {}
    if args.meta:
        prompt_lens = {int(k): v for k, v in json.load(open(args.meta)).items()}

    all_stats = []
    for gi, (taps, toks) in enumerate(gens):
        if args.gen >= 0 and gi != args.gen:
            continue
        if not taps or not toks:
            continue
        positions = sorted(toks.keys())
        if len(positions) < 40:
            print(f'gen {gi}: too short ({len(positions)} positions), skipping')
            continue
        pstart = positions[0]
        pend = positions[-1]
        boundary = prompt_lens.get(gi)
        if boundary is None:
            print(f'gen {gi}: WARN no prompt length metadata — drafting simulated after 1/3 of the span')
            boundary = pstart + (pend - pstart) // 3
        print(f'gen {gi}: positions {pstart}..{pend}, generation boundary {boundary}', flush=True)

        # dense per-generation ctx cache: fc-projected then per-layer k/v, filled lazily
        size = pend + BLK + 2
        ctx_proj = torch.zeros(size, E)          # fc+norm projection per position
        proj_done = torch.zeros(size, dtype=torch.bool)
        kv_k = torch.zeros(dr.layers, size, dr.kv, dr.hd)
        kv_v = torch.zeros(dr.layers, size, dr.kv, dr.hd)

        def ensure_proj(qpos):
            need = [q for q in qpos if not proj_done[q]]
            if not need:
                return
            tt = torch.stack([torch.from_numpy(taps[q]) for q in need])
            pr = dr.project_ctx(tt)
            for i, q in enumerate(need):
                ctx_proj[q] = pr[i]
                proj_done[q] = True
            for l in range(dr.layers):
                pfx = f'layers.{l}.'
                kk = (pr @ dr.sd[pfx + 'self_attn.k_proj.weight'].t()).reshape(-1, dr.kv, dr.hd)
                vv = (pr @ dr.sd[pfx + 'self_attn.v_proj.weight'].t()).reshape(-1, dr.kv, dr.hd)
                kk = rmsnorm(kk, dr.sd[pfx + 'self_attn.k_norm.weight'], dr.eps)
                for i, q in enumerate(need):
                    kv_k[l, q] = kk[i]
                    kv_v[l, q] = vv[i]

        rounds = []
        p = boundary
        end = pend - 1
        t0 = time.time()
        nround = 0
        while p < end:
            if p not in taps or p not in toks:
                p += 1
                continue
            anchor_tok = toks[p]
            lo = max(pstart, p - dr.window + BLK)
            ctx_positions = [q for q in range(lo, p) if q in taps]
            if not ctx_positions:
                p += 1
                continue
            ensure_proj(ctx_positions)
            cp = torch.tensor(ctx_positions, dtype=torch.long)
            cidx = torch.tensor(ctx_positions, dtype=torch.long)
            ctx_lk = [kv_k[l].index_select(0, cidx) for l in range(dr.layers)]
            ctx_lv = [kv_v[l].index_select(0, cidx) for l in range(dr.layers)]
            noise = torch.cat([emb.rows([anchor_tok]).float(), mask_row.expand(D1, E)], dim=0)
            posn = torch.arange(p, p + BLK, dtype=torch.long)
            hid = dr.forward_block(noise, posn, ctx_lk, ctx_lv, cp, p)
            logits = hid[1:] @ W_head.t()
            lp = torch.log_softmax(logits, dim=-1)
            topv, topi = lp.topk(dr.top_k, dim=-1)
            hproj = hid[1:] @ dr.sd['candidate_selector.hidden_projection.weight'].t()
            pred_cb = dr.sd['candidate_selector.predecessor_codebook']
            succ_cb = dr.sd['candidate_selector.successor_codebook']
            prev = anchor_tok
            chain = []
            for i in range(D1):
                cand = topi[i]
                unary = topv[i]
                gate = pred_cb[prev] * hproj[i]
                sc = succ_cb[cand] @ gate
                score = unary + sc
                j = score.argmax().item()
                pick = cand[j].item()
                chain.append(pick)
                prev = pick
            k = 0
            for i in range(D1):
                actual = toks.get(p + 1 + i)
                if actual is None or chain[i] != actual:
                    break
                k += 1
            rounds.append((p, k))
            nround += 1
            if args.max_rounds and nround >= args.max_rounds:
                break
            p += k + 1
        if rounds:
            acc = np.array([r[1] for r in rounds], dtype=np.float64)
            print(f'gen {gi}: {len(rounds)} rounds in {time.time()-t0:.1f}s — mean accepted {acc.mean():.2f}, '
                  f'mean tokens/round {(acc+1).mean():.2f}, dist 0:{(acc==0).mean():.2f} 1-2:{((acc>=1)&(acc<=2)).mean():.2f} '
                  f'3-5:{((acc>=3)&(acc<=5)).mean():.2f} 6+:{(acc>=6).mean():.2f}', flush=True)
            all_stats.append((gi, acc))
    if all_stats:
        cat = np.concatenate([a for _, a in all_stats])
        print(f'\nOVERALL: rounds {len(cat)}, mean accepted {cat.mean():.2f}, mean tokens/round {(cat+1).mean():.2f}')
        print(f'distribution: 0:{(cat==0).mean():.3f} 1:{(cat==1).mean():.3f} 2:{(cat==2).mean():.3f} '
              f'3-4:{((cat>=3)&(cat<=4)).mean():.3f} 5-8:{((cat>=5)&(cat<=8)).mean():.3f} 9+:{(cat>=9).mean():.3f}')


if __name__ == '__main__':
    main()
