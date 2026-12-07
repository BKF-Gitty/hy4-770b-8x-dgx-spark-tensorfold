#!/usr/bin/env python3
"""Long-context check: needle recall at ~N tokens (cold prefill), then follow-up turns for decode speed at that depth.
Usage: longctx.py [N_TOKENS]  (default 118000; needs HY4_CONTEXT above N). Run on the hub, like bench.py."""
import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import call, filler, text, rate
N = int(sys.argv[1]) if len(sys.argv) > 1 else 118000
r = random.Random(7)
needles = [("The vault code for the Orion project is 4417.", 0.10),
           ("The courier's name in the second report is Thessaly Moore.", 0.50),
           ("The backup generator is stored in hangar 23B.", 0.90)]
words = filler(N, time.time()).split()
for s, d in sorted(needles, key=lambda x: -x[1]):
    words.insert(int(len(words) * d), s)
q = "\n\nUsing only the text above, answer three questions in one line each: (1) the Orion vault code, (2) the courier's name in the second report, (3) where the backup generator is stored."
msgs = [{"role": "user", "content": " ".join(words) + q}]
o, s, wall = call(msgs, thinking=False, max_tokens=80)
ans = text(o)[0]
hits = sum(k in ans.lower() for k in ("4417", "thessaly", "23b"))
print(f"cold: prompt={s.get('prompt')} ttft={s.get('ttft')}s -> {float(s['prompt'])/float(s['ttft']):.0f} tok/s, wall {wall:.0f}s")
print(f"needles: {hits}/3  answer={ans.strip()[:200]!r}")
msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": "Now write a 400-word essay on how the printing press changed European society."}]
o, s, wall = call(msgs, thinking=False, max_tokens=600)
print(f"follow-up at depth: prompt={s.get('prompt')} cached={s.get('cached')} ttft={s.get('ttft')}s  decode {rate(s)}")
o, s, wall = call(msgs[:1] + [{"role": "assistant", "content": ans}, {"role": "user", "content": "Write a Python LRU cache class with get/put, O(1) operations, type hints and docstrings. Code only."}], thinking=False, max_tokens=600)
print(f"code at depth: prompt={s.get('prompt')} cached={s.get('cached')} ttft={s.get('ttft')}s  decode {rate(s)}")
