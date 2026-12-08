#!/usr/bin/env python3
"""Decode A/B: fixed prompts (seeded), so output hashes compare across builds. Short code/prose/json, then follow-ups
at ~30K and ~118K depth. Prints prompt, tokens, rounds, decode tok/s, ms/round and the output sha per request.
Run on the hub, like bench.py, after a restart with the build and switches under test (needs 128K context)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import call, filler
CODE = "Write a Python LRU cache class with get/put, O(1) operations, type hints and docstrings. Code only."
PROSE = "Write a 400-word essay on how the printing press changed European society."
JSON = "Output a JSON array of 15 objects for fictional employees with fields id, name, department, salary, start_date, skills (array). JSON only."
def run(label, msgs, mt=600):
    o, s, wall = call(msgs, thinking=False, max_tokens=mt)
    if not s: print(f"{label:14s} ERROR {o}", flush=True); return
    r, d, t = int(s["rounds"]), float(s["decode"]), int(s["tokens"])
    print(f"{label:14s} prompt={s['prompt']:>6s} tok={t:4d} rounds={r:4d} {t/d:5.1f} tok/s {1000*d/max(r,1):6.1f} ms/round "
          f"acc={s.get('accepted')} ttft={s.get('ttft')} sha={s.get('sha')}", flush=True)
call([{"role": "user", "content": CODE}], thinking=False, max_tokens=600)  # warm
for k, p in (("code", CODE), ("prose", PROSE), ("json", JSON)): run(k, [{"role": "user", "content": p}])
for n in (30000, 118000):
    doc = filler(n, 11) + "\n\nIgnore the list above. Reply with exactly: OK"
    base = [{"role": "user", "content": doc}, {"role": "assistant", "content": "OK"}]
    o, s, _ = call([{"role": "user", "content": doc}], thinking=False, max_tokens=4)
    print(f"prefill {n//1000}K    prompt={s.get('prompt')} ttft={s.get('ttft')}", flush=True)
    run(f"{n//1000}K code", base + [{"role": "user", "content": CODE}])
    run(f"{n//1000}K prose", base + [{"role": "user", "content": PROSE}])
    run(f"{n//1000}K json", base + [{"role": "user", "content": JSON}])
