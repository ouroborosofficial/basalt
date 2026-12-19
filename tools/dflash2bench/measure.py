"""Drive the measurement generations against the upstream server running with BASALT_M5_TAPDUMP.

Sequential greedy requests, diverse content shapes. Captures usage.prompt_tokens per generation
into meta.json (the generation boundary positions for the replay harness).
"""
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8093
OUT = sys.argv[2] if len(sys.argv) > 2 else 'D:/tools/src/basalt-upstream/tools/dflash2bench/meta.json'

PROMPTS = [
    # 0: agentic tool-call shaped output (the production workload class)
    ('agentic-json', 'You are an API backend. Output ONLY a JSON object (no prose) describing a deployment plan for a '
     'web service: include fields service, region, replicas, steps (array of objects with name, command, timeout), '
     'and rollback. Make it realistic and complete.', 512),
    # 1: code
    ('code-python', 'Write a Python class implementing a LRU cache with TTL expiry, including type hints, docstrings, '
     'and a small usage example in a comment at the end.', 512),
    # 2: prose explanation
    ('prose-explain', 'Explain in detail how database indexes work, covering B-trees, write amplification, and when '
     'indexes hurt performance.', 512),
    # 3: repetitive structured markdown
    ('markdown-table', 'Produce a markdown table comparing 12 programming languages across columns: typing, paradigm, '
     'performance tier, and typical use. Then add a one-line summary per language as a bullet list.', 512),
    # 4: creative prose (the stochastic end even at greedy)
    ('creative-story', 'Write a short atmospheric story about a lighthouse keeper who discovers something unusual in '
     'the fog. About 400 words.', 512),
]


def chat(prompt, max_tokens):
    body = json.dumps({
        'model': 'mistral5',
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.0,
        'max_tokens': max_tokens,
        'stream': False,
    }).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    meta = {}
    for gi, (tag, prompt, maxtok) in enumerate(PROMPTS):
        t0 = time.time()
        try:
            resp = chat(prompt, maxtok)
        except Exception as e:
            print(f'gen {gi} ({tag}): REQUEST FAILED {e}', flush=True)
            continue
        usage = resp.get('usage', {})
        pt = usage.get('prompt_tokens', 0)
        ct = usage.get('completion_tokens', 0)
        meta[str(gi)] = pt - 1  # anchor position of the generation start (last prompt position)
        dt = time.time() - t0
        print(f'gen {gi} ({tag}): prompt {pt}tok, completion {ct}tok in {dt:.1f}s '
              f'({ct/max(dt,0.01):.1f} tok/s), boundary {pt-1}', flush=True)
        # small pause so the dump flushes settle
        time.sleep(1.0)
    with open(OUT, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'meta written to {OUT}', flush=True)


if __name__ == '__main__':
    main()
