#!/usr/bin/env python3
"""Split tencent/Hy4-FP8 into 8 download lists, one per node: weights/make-part-lists.py [outdir] [repo]

Each list (part-K.sha256, `sha256  path` lines, as `sha256sum -c` reads them) holds the config/tokenizer files every
part needs plus a contiguous eighth of the 245 model-*.safetensors shards. LFS files carry their sha256 from the
Hugging Face API; small non-LFS files get "-" (pull-part.sh downloads them without a checksum).
Uses the public HF API (standard library only). If the repo is gated, accept its license on the website and set
HF_TOKEN in the environment; the token is sent only to huggingface.co and never printed.
"""
import json
import os
import sys
import urllib.request

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
REPO = sys.argv[2] if len(sys.argv) > 2 else "tencent/Hy4-FP8"
PARTS = 8
META = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")

req = urllib.request.Request("https://huggingface.co/api/models/%s/tree/main?recursive=true" % REPO)
if os.environ.get("HF_TOKEN"):
    req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
with urllib.request.urlopen(req, timeout=60) as r:
    tree = json.load(r)
files = {e["path"]: e for e in tree if e.get("type") == "file"}
shards = sorted(p for p in files if p.startswith("model-") and p.endswith(".safetensors"))
missing = [m for m in META if m not in files]
if len(shards) != 245 or missing:
    sys.exit("unexpected repo layout: %d shards (want 245), missing %s" % (len(shards), missing))


def line(p):
    lfs = files[p].get("lfs") or {}
    return "%s  %s\n" % (lfs.get("oid") or lfs.get("sha256") or "-", p)


os.makedirs(OUT, exist_ok=True)
for k in range(PARTS):
    mine = shards[k * len(shards) // PARTS:(k + 1) * len(shards) // PARTS]
    with open(os.path.join(OUT, "part-%d.sha256" % k), "w") as f:
        f.writelines(line(p) for p in META + tuple(mine))
    print("part-%d.sha256: %d shards (%s .. %s)" % (k, len(mine), mine[0], mine[-1]))
