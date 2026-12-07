#!/usr/bin/env python3
"""Hy4 TP8 checks: quality, decode speed by prompt type, cold prefill, tools, JSON, image.
Usage: bench.py [quality|speed|prefill|features|all]. Run on the hub (rank 0's node).
Timings come from rank 0's own 'done' log lines (decode tok/s excludes prefill). Env: HY4_PORT (default 8895),
HY4_RANK0_LOG (default ~/hy4/run/rank0.log)."""
import json, os, random, re, struct, sys, time, urllib.request, zlib, base64
URL = "http://127.0.0.1:%s/v1/chat/completions" % os.environ.get("HY4_PORT", "8895")
LOG = os.path.expanduser(os.environ.get("HY4_RANK0_LOG", "~/hy4/run/rank0.log"))

def call(messages, **kw):
    body = {"model": "hy4", "messages": messages, "temperature": 0, **kw}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r: out = json.load(r)
    except urllib.error.HTTPError as e: return {"error": e.code, "body": e.read().decode()[:300]}, None, time.time() - t
    time.sleep(0.3)
    done = [l for l in open(LOG, errors="replace") if " done chatcmpl-" in l]
    stats = dict(re.findall(r"(\w+)=([\w./]+)", done[-1])) if done else {}
    return out, stats, time.time() - t

def rate(s):
    try: return f"{int(s['tokens'])/float(s['decode']):.1f} tok/s ({s['tokens']} tok, ttft {s['ttft']}s, accepted {s.get('accepted')})"
    except Exception: return str(s)

def text(o): 
    m = o.get("choices", [{}])[0].get("message", {}) if "choices" in o else {}
    return (m.get("content") or "") , m

def quality():
    qs = [("What is 17 * 23? Answer with just the number.", "391"),
          ("What is the capital of Australia? One word.", "canberra"),
          ("How many times does the letter r appear in 'strawberry'? Just the number.", "3"),
          ("In which year did the Berlin Wall fall? Just the year.", "1989"),
          ("What is the chemical symbol for tungsten? Just the symbol.", "w"),
          ("If a train travels 120 km in 1.5 hours, what is its average speed in km/h? Just the number.", "80")]
    ok = 0
    for q, a in qs:
        o, s, _ = call([{"role": "user", "content": q}], thinking=False, max_tokens=64)
        t = text(o)[0].strip().lower(); hit = a in re.sub(r"[^\w.]", " ", t).split() or t.rstrip(".") == a
        ok += hit; print(f"  [{'ok' if hit else 'XX'}] {q[:60]!r} -> {t[:80]!r}")
    print(f"quality: {ok}/{len(qs)}")

def speed():
    ps = {"code": "Write a Python LRU cache class with get/put, O(1) operations, type hints and docstrings. Code only.",
          "prose": "Write a 400-word essay on how the printing press changed European society.",
          "json": "Output a JSON array of 15 objects for fictional employees with fields id, name, department, salary, start_date, skills (array). JSON only."}
    for k, p in ps.items():
        o, s, _ = call([{"role": "user", "content": p}], thinking=False, max_tokens=700)
        print(f"  {k:6s} no-think: {rate(s)}")
    o, s, _ = call([{"role": "user", "content": "A farmer has 17 sheep; all but 9 run away. Then he buys twice as many as remain. How many now? Explain."}], thinking=True, reasoning_effort="high", max_tokens=1500)
    print(f"  think  high    : {rate(s)}")

def filler(n_tokens, seed):
    r = random.Random(seed); words = "river stone ledger amber falcon quartz meadow cipher lantern harbor velvet summit orchid tundra beacon".split()
    return " ".join(f"{r.choice(words)}{r.randint(0,9999)}" for _ in range(int(n_tokens / 3.3)))

def prefill():
    for n in (8000, 60000):
        p = filler(n, time.time()) + "\n\nIgnore the list above. Reply with exactly: OK"
        o, s, wall = call([{"role": "user", "content": p}], thinking=False, max_tokens=8)
        pt = (s or {}).get("prompt"); print(f"  ~{n//1000}K cold prefill: prompt={pt} ttft={s.get('ttft')}s -> {float(pt)/float(s['ttft']):.0f} tok/s, wall {wall:.1f}s, reply {text(o)[0][:20]!r}" if s else f"  {n}: {o}")

def png(w=64, h=64, rgb=(220, 30, 30)):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")

def features():
    tool = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    m = [{"role": "user", "content": "What's the weather in Lisbon right now?"}]
    for choice in ("auto", "required"):
        o, s, _ = call(m, tools=tool, tool_choice=choice, thinking=False, max_tokens=200)
        tc = text(o)[1].get("tool_calls") if "choices" in o else None
        print(f"  tools {choice:8s}: {'ok ' + json.dumps(tc[0]['function']) if tc else 'FAIL ' + json.dumps(o)[:200]}")
    sch = {"type": "json_schema", "json_schema": {"name": "p", "strict": True, "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}}}
    o, s, _ = call([{"role": "user", "content": "Invent a person."}], response_format=sch, thinking=False, max_tokens=100)
    t = text(o)[0] if "choices" in o else "HTTP " + json.dumps(o)
    try: json.loads(t); print(f"  json_schema   : ok {t[:80]}")
    except Exception: print(f"  json_schema   : FAIL {t[:200]}")
    img = "data:image/png;base64," + base64.b64encode(png()).decode()
    o, s, _ = call([{"role": "user", "content": [{"type": "text", "text": "What single colour fills this image? One word."}, {"type": "image_url", "image_url": {"url": img}}]}], thinking=False, max_tokens=20)
    print(f"  image         : {text(o)[0][:60]!r}" if "choices" in o else f"  image         : FAIL {json.dumps(o)[:200]}")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in ("quality", "speed", "prefill", "features"):
        if what in (name, "all"): print(f"== {name}"); globals()[name](); sys.stdout.flush()
