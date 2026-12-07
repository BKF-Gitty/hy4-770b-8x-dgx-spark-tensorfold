#!/usr/bin/env python3
"""Thinking-budget check: the same reasoning task with a tiny per-request budget, then with the server default
(HY4_THINK_BUDGET). The first must stop thinking early and still answer. Run on the hub, like bench.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import call
q = ("A company has 3 warehouses with capacities 120, 80 and 100 units and 4 stores needing 70, 90, 60 and 80 units. "
     "Shipping costs per unit (warehouse x store): W1: 4,6,9,5; W2: 7,3,4,8; W3: 6,5,7,3. Find a minimum-cost shipping "
     "plan and its total cost. Show the plan as a table.")
for label, extra in [("thinking_budget=300 (per request)", {"thinking_budget": 300}), ("server default", {})]:
    o, s, wall = call([{"role": "user", "content": q}], max_tokens=20000, **extra)
    if s is None: print(f"{label}: HTTP {o.get('error')}"); continue
    c = o["choices"][0]; m = c["message"]
    print(f"{label}: tokens={s.get('tokens')} finish={c.get('finish_reason')} wall={wall:.0f}s "
          f"reasoning_chars={len(m.get('reasoning_content') or '')} content_chars={len(m.get('content') or '')}")
    print("   content head:", repr((m.get("content") or "")[:160]))
