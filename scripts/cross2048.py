#!/usr/bin/env python3
"""Regression for the DFly drafter crash when a request crosses 2048 context tokens (CUDA_ERROR_ILLEGAL_ADDRESS before
the fix in docs/CHANGES.md), plus draft acceptance past 2048. Run on the hub, like bench.py. Exit 0 = all passed."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import call
r = random.Random(5); words = "the river carried old stones past the mill where the miller counted sacks of grain each morning".split()
text = " ".join(r.choice(words) for _ in range(1500))
lp = ("A company has 3 warehouses with capacities 120, 80 and 100 units and 4 stores needing 70, 90, 60 and 80 units. "
      "Shipping costs per unit (warehouse x store): W1: 4,6,9,5; W2: 7,3,4,8; W3: 6,5,7,3. Find a minimum-cost shipping plan and its total cost.")
cases = [("short prompt, crosses 2048 while answering (thinking off)", text + "\n\nContinue this text in the same style for a while.", dict(thinking=False, max_tokens=400)),
         ("tiny prompt, long thinking (thinking on, crosses 2048)", lp, dict(max_tokens=6000)),
         ("30K prompt, decode past 2048 (acceptance)", " ".join(r.choice(words) for _ in range(22000)) + "\n\nWrite a 400-word essay on how the printing press changed European society.", dict(thinking=False, max_tokens=600))]
ok = True
for name, prompt, kw in cases:
    o, s, _ = call([{"role": "user", "content": prompt}], **kw)
    if s is None: ok = False; print(f"FAIL {name}: HTTP {o.get('error')} {o.get('body', '')[:120]}"); break
    acc = s.get("accepted", "0/0").split("/")
    print(f"ok   {name}: prompt={s.get('prompt')} tokens={s.get('tokens')} finish={s.get('finish')} accepted={s.get('accepted')}"
          f" ({100*int(acc[0])/max(1,int(acc[1])):.0f}%) tok/s={int(s['tokens'])/max(1e-9,float(s['decode'])):.1f}")
print("ALL PASS" if ok else "CRASH/FAIL"); sys.exit(0 if ok else 1)
