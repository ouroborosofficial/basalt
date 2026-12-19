"""Validate extraction correctness: tap[4] (final normed state) @ output.weight.T argmax
should equal the ACTUAL token generated at position+1 (greedy decode). Also compares
against top-5 agreement. If this validates, the taps are bit-correct pre-head states."""
import json
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, 'D:/tools/src/basalt-upstream/tools/dflash2bench')
from replay import read_dump, ShardTable, E

torch.set_grad_enabled(False)

files = [f'D:/nemochonk-work/weights/consolidated-0000{i}-of-00004.safetensors' for i in range(1, 5)]
head = ShardTable(files, 'output.weight')
print('loading head...', flush=True)
W = head.full_fp32()

gens = read_dump('D:/tools/src/basalt-upstream/tools/dflash2bench/taps.bin')
meta = json.load(open('D:/tools/src/basalt-upstream/tools/dflash2bench/meta.json'))

for gi, (taps, toks) in enumerate(gens):
    boundary = meta.get(str(gi))
    if boundary is None:
        continue
    positions = sorted(taps.keys())
    gen_positions = [p for p in positions if boundary <= p < positions[-1] and (p + 1) in toks]
    if not gen_positions:
        continue
    # sample up to 60 positions spread over the generation
    step = max(1, len(gen_positions) // 60)
    sample = gen_positions[::step]
    correct1 = correct5 = n = 0
    for p in sample:
        t4 = torch.from_numpy(taps[p][4]).float()
        logits = W @ t4
        top = logits.topk(5).indices.tolist()
        actual = toks[p + 1]
        correct1 += int(top[0] == actual)
        correct5 += int(actual in top)
        n += 1
    print(f'gen {gi}: tap4@head reproduces next token — top1 {correct1}/{n} ({correct1/n*100:.0f}%), '
          f'top5 {correct5/n*100:.0f}%', flush=True)
print('DONE')
