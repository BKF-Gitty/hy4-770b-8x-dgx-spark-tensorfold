import re,sys
# per request: decode ms per round and tokens per round, from rank0 "done chatcmpl-" lines
for l in open(sys.argv[1]):
    if "done chatcmpl-" not in l: continue
    f=dict(re.findall(r"(\w+)=([\w.]+)",l))
    try:
        t=int(f["tokens"]); r=int(f["rounds"]); d=float(f["decode"].rstrip("s"))
    except Exception: continue
    if r<20: continue
    print(f"    rounds={r} tok/round={t/r:.2f} ms/round={1000*d/r:.1f} tok={t}")
