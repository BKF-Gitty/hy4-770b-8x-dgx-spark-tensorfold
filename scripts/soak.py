#!/usr/bin/env python3
"""30-minute mixed soak (text only): soak.py [seconds]. Logs each request; summary at end. Same env as bench.py.
Every 10 minutes it sends a ~60K-token prompt (cold prefill)."""
import sys, time, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import bench
T = float(sys.argv[1]) if len(sys.argv) > 1 else 1800
tool = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
jobs = [("code", dict(messages=[{"role": "user", "content": "Write a Python function that parses ISO-8601 durations, with tests."}], thinking=False, max_tokens=600)),
        ("prose", dict(messages=[{"role": "user", "content": "Explain how undersea cables are repaired, in about 300 words."}], thinking=False, max_tokens=500)),
        ("tool", dict(messages=[{"role": "user", "content": "Is it raining in Oslo?"}], tools=tool, tool_choice="auto", thinking=False, max_tokens=200)),
        ("think", dict(messages=[{"role": "user", "content": "Prove that the square root of 2 is irrational."}], thinking=True, reasoning_effort="high", max_tokens=1200))]
start = time.time(); n = errs = 0; last_long = 0; i = 0
while time.time() - start < T:
    if time.time() - last_long > 600:
        name, kw = "long60k", dict(messages=[{"role": "user", "content": bench.filler(60000, time.time()) + "\n\nReply with exactly: OK"}], thinking=False, max_tokens=8); last_long = time.time()
    else:
        name, kw = jobs[i % len(jobs)]; i += 1
    o, s, wall = bench.call(**kw)
    n += 1; bad = "error" in o
    errs += bad
    print(f"{time.strftime('%H:%M:%S')} {name:8s} {'ERR '+str(o)[:150] if bad else bench.rate(s)} wall={wall:.1f}s", flush=True)
print(f"SOAK DONE: {n} requests, {errs} errors, {time.time()-start:.0f}s")
