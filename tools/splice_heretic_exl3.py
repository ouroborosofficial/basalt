#!/usr/bin/env python3
"""Splice L3Digital/synthetic0x Heretic's verified `gguf` trunk onto a Mistral 5 Nano EXL3 `.basalt` pack.

Why this works:
  synthetic0x/NemoChonk-Nano-95B-A7B-Heretic modifies only 53 dense write-back matrices in blocks 11..31,
  leaving all 512x28 routed experts, embeddings, lm_head, MTP drafter, and Pixtral vision encoder untouched.
  Instead of downloading the full 55.15 GiB MXFP4 pack, this script:
    1. Fetches only the 64 KiB header, 9.4 MiB meta, and 8.899 GiB `gguf` section via parallel HTTP Range requests.
    2. Verifies SHA-256 bit-for-bit against the remote pack header.
    3. Audits all 1,048 dense/vision/MTP tensors against your base EXL3 pack (proving 995 bit-identical,
       53 modified dense trunk tensors, and 0 modifications to vision/MTP/embeddings/lm_head).
    4. Writes a new 41.84 GiB spliced `.basalt` pack keeping your EXL3 type-166 experts intact.

Usage:
  python tools/splice_heretic_exl3.py --base Mistral-5-Nano-Preview-EXL3.basalt --out Mistral-5-Nano-Heretic-EXL3.basalt
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_file as MF  # noqa: E402

DEFAULT_URL = (
    "https://huggingface.co/L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt/"
    "resolve/main/NemoChonk-Nano-95B-A7B-Heretic-MXFP4.basalt"
)
SECTIONS_BEFORE = [
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/tokenizer.json",
    "tokenizer/vocab.json",
    "experts",
    "experts.layout",
]


def fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "basalt-heretic-splice/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                if len(data) != (end - start + 1):
                    raise IOError(f"short read {len(data)} != {end - start + 1}")
                return data
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def download_heretic_sections(url: str, gguf_path: str, workers: int, chunk_mib: int) -> dict:
    hdr = fetch_range(url, 0, 65535)
    magic, _ver, n_sec, _fbytes, _part, _extra, _pad, _pid = MF.HEADER.unpack_from(hdr, 0)
    if magic != MF.MAGIC:
        raise RuntimeError(f"unexpected magic {magic!r}")
    secs = {}
    pos = MF.HEADER.size
    for _ in range(n_sec):
        raw_name, off, nb, sha, _sp, _p2 = MF.ENTRY.unpack_from(hdr, pos)
        pos += MF.ENTRY.size
        secs[raw_name.split(b"\0", 1)[0].decode("utf-8")] = (off, nb, sha.hex())

    moff, mnb, msha = secs["meta"]
    mdata = fetch_range(url, moff, moff + mnb - 1)
    if hashlib.sha256(mdata).hexdigest() != msha:
        raise RuntimeError("remote meta SHA-256 mismatch")
    hmeta = json.loads(mdata.decode("utf-8"))
    print(f"Verified remote meta ({mnb:,} bytes)", flush=True)

    goff, gnb, gsha = secs["gguf"]
    if os.path.exists(gguf_path) and os.path.getsize(gguf_path) == gnb:
        if sha256_file(gguf_path) == gsha:
            print(f"Reusing verified cached gguf: {gguf_path}", flush=True)
            return hmeta

    chunk = chunk_mib << 20
    print(f"Downloading Heretic gguf section ({gnb / (1 << 30):.3f} GiB) with {workers} streams...", flush=True)
    t0 = time.time()
    with open(gguf_path, "wb") as f:
        f.truncate(gnb)

    tasks = [(rel, goff + rel, goff + rel + min(chunk, gnb - rel) - 1) for rel in range(0, gnb, chunk)]
    done = 0
    last = t0

    def worker(item):
        rel, s, e = item
        data = fetch_range(url, s, e)
        with open(gguf_path, "r+b") as f:
            f.seek(rel)
            f.write(data)
        return len(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for n in ex.map(worker, tasks):
            done += n
            now = time.time()
            if now - last >= 10 or done == gnb:
                mbps = (done / (1 << 20)) / max(0.01, now - t0)
                print(f"  {100.0 * done / gnb:5.1f}%  {done / (1 << 30):.2f}/{gnb / (1 << 30):.2f} GiB  ({mbps:.1f} MiB/s)", flush=True)
                last = now

    print("Verifying SHA-256 of downloaded gguf section...", flush=True)
    got = sha256_file(gguf_path)
    if got != gsha:
        raise RuntimeError(f"gguf SHA-256 mismatch: {got} != {gsha}")
    print(f"Verified gguf SHA-256 ({got[:16]}...) in {time.time() - t0:.1f}s", flush=True)
    return hmeta


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(64 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit_tensors(base_path: str, loc: MF.ModelFile, gguf_path: str, hmeta: dict) -> list[str]:
    lmeta = json.loads(loc.read("meta").decode("utf-8"))
    if lmeta["tensors"] != hmeta["tensors"]:
        raise RuntimeError("Tensor layout/offset/type mismatch between base pack and Heretic pack!")
    goff, gnb = loc.section("gguf")
    if os.path.getsize(gguf_path) != gnb:
        raise RuntimeError("gguf section size mismatch")

    changed = []
    same = 0
    tensors = sorted(hmeta["tensors"].items(), key=lambda kv: kv[1]["offset"])
    with open(base_path, "rb") as fl, open(gguf_path, "rb") as fh:
        for name, info in tensors:
            fl.seek(goff + info["offset"])
            fh.seek(info["offset"])
            left = info["bytes"]
            diff = False
            while left > 0:
                sz = min(8 << 20, left)
                if fl.read(sz) != fh.read(sz):
                    diff = True
                    break
                left -= sz
            if diff:
                changed.append(name)
            else:
                same += 1

    print(f"Tensor audit: {same} bit-identical, {len(changed)} modified", flush=True)
    bad = [n for n in changed if n.startswith("v.") or n.startswith("mtp.") or n in ("token_embd", "output")]
    if bad:
        raise RuntimeError(f"Unexpected changes outside trunk write-backs: {bad}")
    print("Audit PASSED: vision (v.*), MTP (mtp.*), token_embd, and lm_head are 100% bit-identical.", flush=True)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Splice L3Digital Heretic gguf trunk onto a Mistral 5 EXL3 pack.")
    ap.add_argument("--base", required=True, help="Path to existing Mistral-5-Nano EXL3 .basalt pack")
    ap.add_argument("--out", required=True, help="Output path for spliced Heretic EXL3 .basalt pack")
    ap.add_argument("--url", default=DEFAULT_URL, help="Remote Heretic MXFP4 .basalt pack URL")
    ap.add_argument("--cache-gguf", default="", help="Optional path to keep/reuse the downloaded 8.9 GiB gguf blob")
    ap.add_argument("--workers", type=int, default=8, help="Parallel HTTP range workers (default 8)")
    ap.add_argument("--chunk-mib", type=int, default=16, help="Range request chunk size in MiB (default 16)")
    args = ap.parse_args()

    t0 = time.time()
    cleanup = not bool(args.cache_gguf)
    gguf_path = args.cache_gguf or os.path.join(tempfile.gettempdir(), "heretic_mistral5_gguf.bin")

    try:
        hmeta = download_heretic_sections(args.url, gguf_path, args.workers, args.chunk_mib)
        loc = MF.ModelFile(args.base)
        changed = audit_tensors(args.base, loc, gguf_path, hmeta)

        if os.path.exists(args.out):
            os.remove(args.out)
        print(f"Writing spliced pack: {args.out}", flush=True)
        w = MF.ModelWriter(args.out)
        for name in SECTIONS_BEFORE:
            off, nb = loc.section(name)
            print(f"  copy {name:<28} {nb / (1 << 30):.3f} GiB", flush=True)
            w.add_file(name, args.base, off, nb)

        gnb = os.path.getsize(gguf_path)
        print(f"  copy {'gguf (Heretic)':<28} {gnb / (1 << 30):.3f} GiB", flush=True)
        w.add_file("gguf", gguf_path, 0, gnb)

        hmeta["name"] = "Mistral-5-Nano-Heretic EXL3 (spliced)"
        if isinstance(hmeta.get("gguf_kv"), dict):
            hmeta["gguf_kv"]["general.name"] = "Mistral-5-Nano-Heretic EXL3"
        hmeta["quant_recipe"] = {
            "experts": "exl3-mul1-3bpw type 166 (spliced byte-verbatim from base EXL3 pack)",
            "dense": "L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt (synthetic0x subspace-protected Heretic)",
            "modified_dense_tensors": len(changed),
            "splice_tool": "tools/splice_heretic_exl3.py",
        }
        w.add_bytes("meta", json.dumps(hmeta).encode("utf-8"))
        w.close()
        sz = os.path.getsize(args.out)
        print(f"Done: {args.out} ({sz / (1 << 30):.3f} GiB) in {time.time() - t0:.1f}s", flush=True)
    finally:
        if cleanup and os.path.exists(gguf_path):
            os.remove(gguf_path)


if __name__ == "__main__":
    main()
