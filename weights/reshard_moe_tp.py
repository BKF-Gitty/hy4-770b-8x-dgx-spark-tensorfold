#!/usr/bin/env python3
"""EP -> TP routed-expert resharder for Hy4 NVFP4 at TP8 (Python 3 standard library only, no numpy/torch).

Runs ON the hub only: rank 0's node, NODE_NAMES[0] in cluster.env. Nodes come ONLY from cluster.env (NODE_IPS,
NODE_USERS, NODE_NAMES, SSH_OPTS; rank r = node r), which must list exactly 8 well-formed, distinct entries, or the
tool refuses. No host is ever taken from the command line. Every node-to-node copy is relayed through the hub
(`tar | (hub) | tar`), so only the hub needs ssh access to the other seven. Each worker checks that it runs on the
host cluster.env names for its rank.

Source (read-only, never written, opened O_RDONLY): $HY4_EP_MODEL/rank{r}
Destination (new files only, O_EXCL; refuses to start if it exists): $HY4_MODEL/rank{r}
The two roots must be distinct absolute paths, neither inside the other.

Output contract (what TF_HY4_MOE_TP loads): every rank dir holds ALL 256 routed experts of
all 77 MoE layers under the original names, cut to this rank's 1/8 of moe_intermediate (lo = 256 * rank):
  model.layers.{L}.mlp.experts.{E}.gate_proj.weight        U8      [256, 3072]  rows lo..lo+256 of [2048, 3072]
  model.layers.{L}.mlp.experts.{E}.gate_proj.weight_scale  F8_E4M3 [256, 384]   rows lo..lo+256 of [2048, 384]
  model.layers.{L}.mlp.experts.{E}.gate_proj.weight_scale_2 F32    []           unchanged (per expert, per proj)
  up_proj: same as gate_proj
  model.layers.{L}.mlp.experts.{E}.down_proj.weight        U8      [6144, 128]  bytes lo/2..(lo+256)/2 of each row
  model.layers.{L}.mlp.experts.{E}.down_proj.weight_scale  F8_E4M3 [6144, 16]   bytes lo/16..(lo+256)/16 of each row
  model.layers.{L}.mlp.experts.{E}.down_proj.weight_scale_2 F32    []           unchanged
This is byte-for-byte the cut weights.zig's Loader.experts makes for the (already TP) shared expert at load.
Everything else (common-*.safetensors, config, tokenizer, ...) is the source rank's, copied (default) or
symlinked (--common symlink). model.safetensors.index.json is rebuilt.

Stages (run `plan` first; `run --yes` does all four):
  slice     each node, in parallel, no network: its 32 experts -> 8 staged per-destination slices
            (.stage-from{s}/to{j}/), sha256 recorded while writing; common files copied into rank{s}/.
  transfer  56 tar pipes s -> hub -> j into rank{j}/.incoming/ (permutation steps, --jobs at once).
  finalize  each node: verify every received file's sha256 against its sender's manifest, check every header
            (77 x 256 x 9 tensors, dtypes, shapes), re-slice a sample of its own experts from the source and
            compare bytes, move files in, write model.safetensors.index.json.
  cleanup   remove .stage-from{s} and rank{j}/.incoming (guarded: only paths under the destination root).
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

WORLD = 8
# Set from cluster.env on the hub (Config) and passed to every worker on its command line (configure()).
SRC_ROOT = ""
DST_ROOT = ""
NODE_NAME = ""  # the host this worker's rank must run on
INDEX = "model.safetensors.index.json"
HOST_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.:-]*[A-Za-z0-9])?$")
USER_RE = re.compile(r"^[a-z_][a-z0-9_.-]{0,31}$")
PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]+$")
INCOMING = ".incoming"
PROJS = ("gate_proj", "up_proj", "down_proj")
LEAVES = ("weight", "weight_scale", "weight_scale_2")
EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)$")
DSIZE = {"F32": 4, "U8": 1, "F8_E4M3": 1, "BF16": 2, "F16": 2, "I32": 4, "I64": 8, "F64": 8, "I8": 1, "BOOL": 1}
FLUSH_BYTES = 256 << 20
SPOT_CHECKS = 24


def src_dir(r: int) -> str:
    return "%s/rank%d" % (SRC_ROOT, r)


def dst_dir(r: int) -> str:
    return "%s/rank%d" % (DST_ROOT, r)


def stage_dir(r: int) -> str:
    return "%s/.stage-from%d" % (DST_ROOT, r)


def die(msg: str) -> None:
    raise SystemExit("reshard_moe_tp: " + msg)


def fadvise_dontneed(fd: int, off: int = 0, length: int = 0) -> None:
    try:
        os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


# ---------------------------------------------------------------------------------------------------------------
# safetensors, read-only source side
# ---------------------------------------------------------------------------------------------------------------
class SrcFile:
    """A source shard opened O_RDONLY; tensors are pread (never mmapped for write, never written)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        size = os.fstat(self.fd).st_size
        n = struct.unpack("<Q", self.pread(8, 0))[0]
        if n <= 0 or 8 + n > size:
            die("%s: bad safetensors header length %d" % (path, n))
        hdr = json.loads(self.pread(n, 8).decode("utf-8"))
        hdr.pop("__metadata__", None)
        self.tensors = hdr
        self.base = 8 + n
        self.size = size

    def pread(self, n: int, off: int) -> bytes:
        parts = []
        got = 0
        while got < n:
            b = os.pread(self.fd, n - got, off + got)
            if not b:
                die("%s: short read at %d" % (self.path, off + got))
            parts.append(b)
            got += len(b)
        return b"".join(parts)

    def info(self, name: str):
        t = self.tensors[name]
        dtype = str(t["dtype"])
        shape = [int(x) for x in t["shape"]]
        b, e = int(t["data_offsets"][0]), int(t["data_offsets"][1])
        want = DSIZE[dtype]
        for x in shape:
            want *= x
        if e - b != want or self.base + e > self.size:
            die("%s: %s has %d bytes, %s %s needs %d" % (self.path, name, e - b, dtype, shape, want))
        return dtype, shape, b, e

    def read(self, name: str):
        dtype, shape, b, e = self.info(name)
        raw = self.pread(e - b, self.base + b)
        fadvise_dontneed(self.fd, self.base + b, e - b)
        return dtype, shape, raw

    def close(self) -> None:
        fadvise_dontneed(self.fd)
        os.close(self.fd)


def read_header(path: str):
    f = SrcFile(path)
    try:
        return f.tensors, f.size
    finally:
        os.close(f.fd)


def header_bytes(entries) -> bytes:
    """entries: [(name, dtype, shape, nbytes)] in file order -> 8-byte-padded header (no __metadata__, like the source)."""
    obj = {}
    off = 0
    for name, dtype, shape, nbytes in entries:
        obj[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    return struct.pack("<Q", len(raw)) + raw


class Writer:
    """A new file written as .name.part (O_EXCL: never an existing path) then renamed; sha256 while writing."""

    def __init__(self, path: str, expect_bytes: int) -> None:
        self.final = path
        self.tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".part")
        self.fd = os.open(self.tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o600)
        self.h = hashlib.sha256()
        self.n = 0
        self.dirty = 0
        self.expect = expect_bytes

    def write(self, data) -> None:
        mv = memoryview(data).cast("B")
        self.h.update(mv)
        while len(mv):
            k = os.write(self.fd, mv)
            mv = mv[k:]
            self.n += k
            self.dirty += k
        if self.dirty >= FLUSH_BYTES:  # bound dirty page cache (GB10 memory is shared with the GPU)
            os.fdatasync(self.fd)
            fadvise_dontneed(self.fd)
            self.dirty = 0

    def close(self) -> dict:
        os.fdatasync(self.fd)
        fadvise_dontneed(self.fd)
        os.close(self.fd)
        if self.n != self.expect:
            os.unlink(self.tmp)
            die("%s: wrote %d bytes, expected %d" % (self.final, self.n, self.expect))
        if os.path.lexists(self.final):
            die("%s exists; refusing to replace" % self.final)
        os.rename(self.tmp, self.final)
        return {"bytes": self.n, "sha256": self.h.hexdigest()}


def copy_file(src: str, dst: str) -> int:
    fi = os.open(src, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        size = os.fstat(fi).st_size
        w = Writer(dst, size)
        off = 0
        while off < size:
            b = os.pread(fi, min(64 << 20, size - off), off)
            if not b:
                die("%s: short read" % src)
            fadvise_dontneed(fi, off, len(b))
            w.write(b)
            off += len(b)
        w.close()
        return size
    finally:
        os.close(fi)


# ---------------------------------------------------------------------------------------------------------------
# the cut
# ---------------------------------------------------------------------------------------------------------------
def _code_for(chunk: int):
    for size, code in ((8, "Q"), (4, "I"), (2, "H"), (1, "B")):
        if chunk % size == 0 and array.array(code).itemsize == size:
            return size, code
    return 1, "B"


def split_rows(raw: bytes, rows: int, row_bytes: int, world: int):
    """[rows][row_bytes] -> world contiguous row blocks (gate/up weight and scales)."""
    if len(raw) != rows * row_bytes or rows % world:
        die("split_rows: %d bytes is not %d x %d / %d" % (len(raw), rows, row_bytes, world))
    step = rows // world * row_bytes
    mv = memoryview(raw)
    return [mv[j * step:(j + 1) * step] for j in range(world)]


def split_cols(raw: bytes, rows: int, row_bytes: int, world: int):
    """[rows][row_bytes] -> world column blocks [rows][row_bytes/world] (down weight and scales), strided copies."""
    if len(raw) != rows * row_bytes or row_bytes % world:
        die("split_cols: %d bytes is not %d x %d / %d" % (len(raw), rows, row_bytes, world))
    chunk = row_bytes // world
    size, code = _code_for(chunk)
    src = array.array(code)
    src.frombytes(raw)
    rw, cw = row_bytes // size, chunk // size
    outs = []
    for j in range(world):
        out = array.array(code, bytes(rows * chunk))
        for c in range(cw):
            out[c::cw] = src[j * cw + c::rw]
        outs.append(memoryview(out).cast("B"))
    return outs


def split_cols_ref(raw: bytes, rows: int, row_bytes: int, world: int):
    chunk = row_bytes // world
    return [b"".join(raw[r * row_bytes + j * chunk:r * row_bytes + (j + 1) * chunk] for r in range(rows)) for j in range(world)]


def cut_shape(proj: str, leaf: str, dtype: str, shape, inter: int, d: int, world: int):
    """(dtype, sliced shape) of one routed tensor, after checking the source dtype and shape."""
    ni = inter // world
    if leaf == "weight_scale_2":
        if dtype != "F32" or list(shape) != []:
            die("%s.%s: expected F32 [], got %s %s" % (proj, leaf, dtype, shape))
        return "F32", []
    if proj in ("gate_proj", "up_proj"):
        want = {"weight": ("U8", [inter, d // 2], [ni, d // 2]), "weight_scale": ("F8_E4M3", [inter, d // 16], [ni, d // 16])}
    else:
        want = {"weight": ("U8", [d, inter // 2], [d, ni // 2]), "weight_scale": ("F8_E4M3", [d, inter // 16], [d, ni // 16])}
    if leaf not in want:
        die("unexpected routed tensor leaf %s.%s" % (proj, leaf))
    wd, ws, out = want[leaf]
    if dtype != wd or list(shape) != ws:
        die("%s.%s: expected %s %s, got %s %s" % (proj, leaf, wd, ws, dtype, shape))
    return wd, out


def cut(proj: str, leaf: str, dtype: str, shape, raw: bytes, inter: int, d: int, world: int):
    """The world pieces of one routed tensor, piece j for TP rank j (intermediate rows/cols j*ni .. (j+1)*ni)."""
    cut_shape(proj, leaf, dtype, shape, inter, d, world)
    if leaf == "weight_scale_2":
        return [memoryview(raw)] * world
    if proj in ("gate_proj", "up_proj"):
        return split_rows(raw, shape[0], shape[1], world)
    return split_cols(raw, shape[0], shape[1], world)


# ---------------------------------------------------------------------------------------------------------------
# geometry and the source index
# ---------------------------------------------------------------------------------------------------------------
def geometry(sdir: str) -> dict:
    cfg = json.load(open(os.path.join(sdir, "config.json"), encoding="utf-8"))
    tc = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg
    layers = int(tc["num_hidden_layers"])
    types = tc.get("mlp_layer_types")
    first = int(tc.get("first_k_dense_replace", 1))
    moe = [i for i in range(layers) if (types[i] == "sparse" if isinstance(types, list) else i >= first)]
    d = int(tc.get("routed_expert_hidden_size") or tc["hidden_size"])
    g = {"layers": layers, "moe": moe, "d": d, "experts": int(tc["n_routed_experts"]), "inter": int(tc["moe_intermediate_size"])}
    if g["experts"] % WORLD or g["inter"] % (32 * WORLD) or d % 32:
        die("geometry %s does not cut 8 ways into 32-column NVFP4 blocks" % g)
    return g


def source_index(r: int):
    """(index json, geometry, {expert tensor: file}, {common tensor: file}) of source rank r, fully validated."""
    sdir = src_dir(r)
    idx = json.load(open(os.path.join(sdir, INDEX), encoding="utf-8"))
    meta = idx.get("metadata") or {}
    if meta.get("rank") not in (r, str(r)) or meta.get("world") not in (WORLD, str(WORLD)):
        die("%s: index metadata %s is not rank %d of %d" % (sdir, meta, r, WORLD))
    g = geometry(sdir)
    eo = g["experts"] // WORLD
    own = set(range(r * eo, (r + 1) * eo))
    ex, common = {}, {}
    seen = {}
    for name, f in idx["weight_map"].items():
        m = EXPERT_RE.match(name)
        if not m:
            common[name] = f
            continue
        L, e, proj, leaf = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        if e not in own or L not in g["moe"] or leaf not in LEAVES:
            die("%s: unexpected routed tensor %s (rank %d holds experts %d..%d)" % (sdir, name, r, r * eo, (r + 1) * eo - 1))
        ex[name] = f
        seen.setdefault((L, e), set()).add((proj, leaf))
    full = {(p, lf) for p in PROJS for lf in LEAVES}
    for L in g["moe"]:
        for e in own:
            if seen.get((L, e)) != full:
                die("%s: layer %d expert %d incomplete: %s" % (sdir, L, e, sorted(full - seen.get((L, e), set()))))
    if set(ex.values()) & set(common.values()):
        die("%s: a shard mixes routed experts and other tensors; this tool does not split mixed shards" % sdir)
    return idx, g, ex, common


def batches(moe, parts: int):
    parts = max(1, min(parts, len(moe)))
    return [moe[p * len(moe) // parts:(p + 1) * len(moe) // parts] for p in range(parts)]


def shard_name(dst: int, src: int, part: int) -> str:
    return "moe-tp-rank%d-from%d-part%02d.safetensors" % (dst, src, part)


def ordered(names):
    """safetensors' own order (as the source shards): F32 scalars first, then by name."""
    def key(n):
        m = EXPERT_RE.match(n)
        return (0 if m.group(4) == "weight_scale_2" else 1, n)
    return sorted(names, key=key)


def check_roots(src: str, dst: str) -> None:
    """Source and destination roots: absolute, plain characters, normalized, distinct, neither inside the other."""
    for p in (src, dst):
        if not PATH_RE.match(p) or os.path.normpath(p) != p or p == "/" or "/../" in p + "/" or "/./" in p + "/":
            die("bad model root %r: need a normalized absolute path of plain characters" % p)
    if src == dst or dst.startswith(src + "/") or src.startswith(dst + "/"):
        die("source %s and destination %s must be distinct and neither inside the other" % (src, dst))


def configure(src: str, dst: str, node_name: str) -> None:
    global SRC_ROOT, DST_ROOT, NODE_NAME
    check_roots(src, dst)
    if not HOST_RE.match(node_name):
        die("bad node name %r" % node_name)
    SRC_ROOT, DST_ROOT, NODE_NAME = src, dst, node_name


def check_node(r: int) -> None:
    name = socket.gethostname().split(".")[0]
    if name != NODE_NAME:
        die("rank %d must run on %s (cluster.env NODE_NAMES[%d]), this is %s" % (r, NODE_NAME, r, name))


# ---------------------------------------------------------------------------------------------------------------
# workers (run on the node that owns rank r; the hub sends this file on stdin)
# ---------------------------------------------------------------------------------------------------------------
def w_probe(r: int) -> dict:
    check_node(r)
    idx, g, ex, common = source_index(r)
    st = os.statvfs(os.path.dirname(DST_ROOT))
    ex_bytes = sum(os.path.getsize(os.path.join(src_dir(r), f)) for f in set(ex.values()))
    co_bytes = sum(os.path.getsize(os.path.join(src_dir(r), f)) for f in os.listdir(src_dir(r))
                   if f != INDEX and f not in set(ex.values()) and os.path.isfile(os.path.join(src_dir(r), f)))
    return {"rank": r, "host": socket.gethostname(), "moe_layers": len(g["moe"]), "own_experts": len({EXPERT_RE.match(n).group(2) for n in ex}),
            "expert_tensors": len(ex), "common_tensors": len(common), "expert_gb": round(ex_bytes / 1e9, 2), "common_gb": round(co_bytes / 1e9, 2),
            "free_gb": round(st.f_bavail * st.f_frsize / 1e9, 1), "writable": os.access(os.path.dirname(DST_ROOT), os.W_OK),
            "dst_exists": os.path.lexists(dst_dir(r)), "stage_exists": os.path.lexists(stage_dir(r)), "python": sys.version.split()[0]}


def w_slice(r: int, parts: int, common_mode: str, min_free_gb: float) -> dict:
    check_node(r)
    t0 = time.monotonic()
    idx, g, ex, common = source_index(r)
    for p in (dst_dir(r), stage_dir(r)):
        if os.path.lexists(p):
            die("%s already exists: remove it by hand (only this new path) to start over" % p)
    os.makedirs(DST_ROOT, exist_ok=True)
    st = os.statvfs(DST_ROOT)
    if st.f_bavail * st.f_frsize / 1e9 < min_free_gb:
        die("rank %d: %.1f GB free under %s, need %.1f" % (r, st.f_bavail * st.f_frsize / 1e9, DST_ROOT, min_free_gb))
    sdir, ddir, gdir = src_dir(r), dst_dir(r), stage_dir(r)
    os.mkdir(ddir)
    os.mkdir(gdir)
    for j in range(WORLD):
        os.mkdir(os.path.join(gdir, "to%d" % j))
    # 1. everything that is not a routed expert: small files copied, common shards copied (or symlinked)
    expert_files = set(ex.values())
    common_files = set(common.values())
    copied = linked = 0
    for name in sorted(os.listdir(sdir)):
        sp = os.path.join(sdir, name)
        if name == INDEX or name in expert_files or not os.path.isfile(sp):
            continue
        if name.endswith(".safetensors") and name not in common_files:
            die("%s: %s is in no index entry" % (sdir, name))
        if name.endswith(".safetensors") and common_mode == "symlink":
            os.symlink(sp, os.path.join(ddir, name))
            linked += 1
        else:
            copied += copy_file(sp, os.path.join(ddir, name))
    # 2. the routed experts: each source tensor read once, cut 8 ways, piece j to to{j}
    inter, d = g["inter"], g["d"]
    files = {}
    srcs = {}
    manifests = [{"src": r, "dst": j, "world": WORLD, "files": {}} for j in range(WORLD)]
    try:
        for p, layers in enumerate(batches(g["moe"], parts)):
            lay = set(layers)
            names = ordered(n for n in ex if int(EXPERT_RE.match(n).group(1)) in lay)
            entries = []
            for n in names:
                f = srcs.get(ex[n]) or srcs.setdefault(ex[n], SrcFile(os.path.join(sdir, ex[n])))
                dtype, shape, b, e = f.info(n)
                m = EXPERT_RE.match(n)
                od, oshape = cut_shape(m.group(3), m.group(4), dtype, shape, inter, d, WORLD)
                nbytes = DSIZE[od]
                for x in oshape:
                    nbytes *= x
                entries.append((n, od, oshape, nbytes))
            hdr = header_bytes(entries)
            total = len(hdr) + sum(e[3] for e in entries)
            ws = [Writer(os.path.join(gdir, "to%d" % j, shard_name(j, r, p)), total) for j in range(WORLD)]
            for w in ws:
                w.write(hdr)
            for (n, od, oshape, nbytes) in entries:
                m = EXPERT_RE.match(n)
                dtype, shape, raw = srcs[ex[n]].read(n)
                pieces = cut(m.group(3), m.group(4), dtype, shape, raw, inter, d, WORLD)
                for j in range(WORLD):
                    if len(pieces[j]) != nbytes:
                        die("%s piece %d: %d bytes, header says %d" % (n, j, len(pieces[j]), nbytes))
                    ws[j].write(pieces[j])
            for j in range(WORLD):
                manifests[j]["files"][shard_name(j, r, p)] = ws[j].close()
    finally:
        for f in srcs.values():
            f.close()
    for j in range(WORLD):
        mpath = os.path.join(gdir, "to%d" % j, "manifest-from%d.json" % r)
        with open(mpath + ".part", "x", encoding="utf-8") as fh:
            json.dump(manifests[j], fh, indent=1)
        os.rename(mpath + ".part", mpath)
    staged = sum(v["bytes"] for m in manifests for v in m["files"].values())
    return {"rank": r, "staged_gb": round(staged / 1e9, 2), "common_copied_gb": round(copied / 1e9, 2), "common_symlinked": linked,
            "parts": parts, "seconds": round(time.monotonic() - t0, 1)}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while True:
            b = os.pread(fd, 64 << 20, off)
            if not b:
                break
            h.update(b)
            fadvise_dontneed(fd, off, len(b))
            off += len(b)
    finally:
        os.close(fd)
    return h.hexdigest()


def w_finalize(r: int) -> dict:
    check_node(r)
    t0 = time.monotonic()
    idx, g, ex, common = source_index(r)
    ddir = dst_dir(r)
    if not os.path.isdir(ddir) or os.path.lexists(os.path.join(ddir, INDEX)):
        die("%s: missing, or already finalized" % ddir)
    where = {}
    for s in range(WORLD):
        mdir = os.path.join(stage_dir(r), "to%d" % r) if s == r else os.path.join(ddir, INCOMING, "to%d" % r)
        mp = os.path.join(mdir, "manifest-from%d.json" % s)
        if not os.path.isfile(mp):
            die("rank %d: no manifest from rank %d at %s (transfer incomplete?)" % (r, s, mp))
        man = json.load(open(mp, encoding="utf-8"))
        if man.get("src") != s or man.get("dst") != r or man.get("world") != WORLD:
            die("%s: manifest is for %s" % (mp, {k: man.get(k) for k in ("src", "dst", "world")}))
        for fname, v in man["files"].items():
            where[fname] = (os.path.join(mdir, fname), v)
    # 1. transfer integrity: sizes and sha256 against the sender's manifest
    def one(item):
        fname, (path, v) = item
        if os.path.getsize(path) != v["bytes"]:
            return "%s: %d bytes, sender wrote %d" % (fname, os.path.getsize(path), v["bytes"])
        got = _sha256(path)
        return None if got == v["sha256"] else "%s: sha256 %s != sender's %s" % (fname, got, v["sha256"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        bad = [x for x in pool.map(one, sorted(where.items())) if x]
    if bad:
        die("rank %d: %d corrupt files, e.g. %s" % (r, len(bad), bad[:3]))
    # 2. headers: every routed tensor of every layer and expert, this rank's cut shapes, once
    inter, d = g["inter"], g["d"]
    ni = inter // WORLD
    want = {("gate_proj", "weight"): ("U8", [ni, d // 2]), ("gate_proj", "weight_scale"): ("F8_E4M3", [ni, d // 16]),
            ("up_proj", "weight"): ("U8", [ni, d // 2]), ("up_proj", "weight_scale"): ("F8_E4M3", [ni, d // 16]),
            ("down_proj", "weight"): ("U8", [d, ni // 2]), ("down_proj", "weight_scale"): ("F8_E4M3", [d, ni // 16])}
    wmap = {}
    for fname, (path, _) in where.items():
        tensors, _ = read_header(path)
        for n, t in tensors.items():
            m = EXPERT_RE.match(n)
            if not m or n in wmap:
                die("%s: unexpected or duplicate tensor %s" % (fname, n))
            leaf = m.group(4)
            exp = ("F32", []) if leaf == "weight_scale_2" else want.get((m.group(3), leaf))
            if exp is None or (t["dtype"], list(t["shape"])) != exp:
                die("%s: %s is %s %s, expected %s" % (fname, n, t["dtype"], t["shape"], exp))
            wmap[n] = fname
    missing = [(L, e, p, lf) for L in g["moe"] for e in range(g["experts"]) for p in PROJS for lf in LEAVES
               if "model.layers.%d.mlp.experts.%d.%s.%s" % (L, e, p, lf) not in wmap]
    if missing or len(wmap) != len(g["moe"]) * g["experts"] * 9:
        die("rank %d: %d routed tensors missing, e.g. %s" % (r, len(missing), missing[:3]))
    # 3. the cut itself, end to end: a sample of this rank's own experts re-cut from the source, bytes compared
    rng = random.Random(1234 + r)
    sample = rng.sample(sorted(ex), min(SPOT_CHECKS, len(ex)))
    for n in sample:
        f = SrcFile(os.path.join(src_dir(r), ex[n]))
        try:
            dtype, shape, raw = f.read(n)
        finally:
            f.close()
        m = EXPERT_RE.match(n)
        piece = bytes(cut(m.group(3), m.group(4), dtype, shape, raw, inter, d, WORLD)[r])
        o = SrcFile(where[wmap[n]][0])
        try:
            _, _, got = o.read(n)
        finally:
            o.close()
        if got != piece:
            die("rank %d: %s in %s differs from the source's cut" % (r, n, wmap[n]))
    # 4. common tensors: present in this dir as the source has them
    for n, fname in common.items():
        p = os.path.join(ddir, fname)
        if not os.path.exists(p):
            die("rank %d: %s (for %s) missing in %s" % (r, fname, n, ddir))
        wmap[n] = fname
    # 5. move the slices in, write the index last (its presence marks a finished dir)
    for fname, (path, _) in sorted(where.items()):
        dst = os.path.join(ddir, fname)
        if os.path.lexists(dst):
            die("%s exists" % dst)
        os.rename(path, dst)
    stray = [f for f in os.listdir(ddir) if f.endswith(".safetensors") and f not in set(wmap.values())]
    if stray:
        die("rank %d: stray shards in %s: %s" % (r, ddir, stray[:5]))
    total = sum(os.path.getsize(os.path.join(ddir, f)) for f in set(wmap.values()))
    meta = dict(idx.get("metadata") or {})
    meta.update({"total_size": total, "moe_layout": "tp", "moe_intermediate_local": ni, "source": src_dir(r)})
    ip = os.path.join(ddir, INDEX)
    with open(ip + ".part", "x", encoding="utf-8") as fh:
        json.dump({"metadata": meta, "weight_map": dict(sorted(wmap.items()))}, fh, indent=2)
        fh.write("\n")
    os.rename(ip + ".part", ip)
    return {"rank": r, "routed_tensors": len(wmap) - len(common), "common_tensors": len(common), "shards": len(set(wmap.values())),
            "total_gb": round(total / 1e9, 2), "spot_checked": len(sample), "seconds": round(time.monotonic() - t0, 1)}


def safe_rmtree(path: str) -> bool:
    real = os.path.realpath(path)
    base = os.path.basename(real)
    if not real.startswith(DST_ROOT + "/") or real.startswith(SRC_ROOT + "/") or not (base.startswith(".stage-from") or base == INCOMING):
        die("refusing to remove %s" % real)
    if not os.path.lexists(real):
        return False
    shutil.rmtree(real)
    return True


def w_cleanup(r: int) -> dict:
    check_node(r)
    if not os.path.isfile(os.path.join(dst_dir(r), INDEX)):
        die("rank %d is not finalized; not cleaning" % r)
    return {"rank": r, "stage_removed": safe_rmtree(stage_dir(r)), "incoming_removed": safe_rmtree(os.path.join(dst_dir(r), INCOMING))}


# ---------------------------------------------------------------------------------------------------------------
# the hub (rank 0's node)
# ---------------------------------------------------------------------------------------------------------------
class Hosts:
    """The 8 nodes and both model roots, read ONLY from cluster.env (sourced by bash, nothing else is executed)."""

    KEYS = ("NODE_IPS", "NODE_USERS", "NODE_NAMES", "SSH_OPTS", "HY4_EP_MODEL", "HY4_MODEL")

    def __init__(self, cluster_env: str) -> None:
        if not os.path.isfile(cluster_env):
            die("no cluster config at %s (cp cluster.env.example cluster.env)" % cluster_env)
        st = os.stat(cluster_env)
        if st.st_uid != os.getuid() or st.st_mode & 0o022:
            die("%s must be owned by you and not group/world-writable (hosts come only from it)" % cluster_env)
        script = 'set -u; source "$1"; printf "%s\\n" "${NODE_IPS[*]}" "${NODE_USERS[*]}" "${NODE_NAMES[*]}" "$SSH_OPTS" "$HY4_EP_MODEL" "$HY4_MODEL"'
        out = subprocess.run(["bash", "-c", script, "_", cluster_env], check=True, capture_output=True, text=True).stdout.splitlines()
        if len(out) != len(self.KEYS):
            die("could not read %s from %s" % (", ".join(self.KEYS), cluster_env))
        self.ips, self.users, self.names = out[0].split(), out[1].split(), out[2].split()
        self.sshopt = shlex.split(out[3])
        self.src, self.dst = out[4].rstrip("/"), out[5].rstrip("/")
        for label, vals, rx in (("NODE_IPS", self.ips, HOST_RE), ("NODE_USERS", self.users, USER_RE), ("NODE_NAMES", self.names, HOST_RE)):
            if len(vals) != WORLD:
                die("%s: %s has %d entries, need exactly %d" % (cluster_env, label, len(vals), WORLD))
            bad = [v for v in vals if not rx.match(v)]
            if bad:
                die("%s: malformed %s entries %s" % (cluster_env, label, bad))
        if len(set(self.ips)) != WORLD or len(set(self.names)) != WORLD:
            die("%s: NODE_IPS and NODE_NAMES must be %d distinct entries" % (cluster_env, WORLD))
        check_roots(self.src, self.dst)

    def argv(self, r: int, shell_cmd: str):
        """run_on: local bash for rank 0 (the hub), else ssh to NODE_USERS[r]@NODE_IPS[r] with SSH_OPTS."""
        if r == 0:
            return ["bash", "-c", shell_cmd]
        return ["ssh", *self.sshopt, "%s@%s" % (self.users[r], self.ips[r]), shell_cmd]

    def worker_args(self, r: int):
        """The leading worker arguments: rank, source root, destination root, the host rank r must run on."""
        return [r, self.src, self.dst, self.names[r]]


def call_worker(hosts: Hosts, r: int, args) -> dict:
    script = open(os.path.abspath(__file__), "rb").read()
    args = [args[0], *hosts.worker_args(r), *args[2:]]  # args[1] (the rank) is replaced by the full worker header
    cmd = "python3 -I - " + " ".join(shlex.quote(str(a)) for a in args)
    p = subprocess.run(hosts.argv(r, cmd), input=script, capture_output=True)
    out = p.stdout.decode(errors="replace").strip().splitlines()
    if p.returncode != 0 or not out:
        raise RuntimeError("rank %d %s failed (rc=%d): %s %s" % (r, args[0], p.returncode, p.stderr.decode(errors="replace").strip()[-2000:], out[-3:]))
    return json.loads(out[-1])


def all_ranks(hosts: Hosts, args_of, label: str):
    with ThreadPoolExecutor(max_workers=WORLD) as pool:
        futs = {r: pool.submit(call_worker, hosts, r, args_of(r)) for r in range(WORLD)}
        res, errs = {}, []
        for r, f in futs.items():
            try:
                res[r] = f.result()
            except Exception as e:  # report every rank before stopping
                errs.append(str(e))
    for r in sorted(res):
        print("[%s] %s" % (label, json.dumps(res[r])), flush=True)
    if errs:
        die("%s failed:\n  " % label + "\n  ".join(errs))
    return res


def pipe(hosts: Hosts, s: int, j: int) -> float:
    """tar to{j} of stage s on node s -> through the hub -> extract under rank{j}/.incoming on node j."""
    t0 = time.monotonic()
    send = hosts.argv(s, "tar -C %s -cf - to%d" % (shlex.quote(stage_dir(s)), j))
    inc = os.path.join(dst_dir(j), INCOMING)
    recv = hosts.argv(j, "set -e; test -d %s; mkdir -p %s; tar -C %s --no-same-owner -xf -" % (shlex.quote(dst_dir(j)), shlex.quote(inc), shlex.quote(inc)))
    a = subprocess.Popen(send, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    b = subprocess.Popen(recv, stdin=a.stdout, stderr=subprocess.PIPE)
    a.stdout.close()
    eb = b.communicate()[1]
    ea = a.stderr.read()
    ra = a.wait()
    if ra or b.returncode:
        raise RuntimeError("pipe %d -> %d failed (send rc=%d %s, recv rc=%d %s)" % (s, j, ra, ea.decode(errors="replace")[-500:], b.returncode, eb.decode(errors="replace")[-500:]))
    return time.monotonic() - t0


def transfer(hosts: Hosts, jobs: int) -> None:
    for step in range(1, WORLD):  # a permutation each step: every node sends once and receives once
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {(s, (s + step) % WORLD): pool.submit(pipe, hosts, s, (s + step) % WORLD) for s in range(WORLD)}
            errs = []
            for k, f in futs.items():
                try:
                    f.result()
                except Exception as e:
                    errs.append(str(e))
        if errs:
            die("transfer step %d failed:\n  %s" % (step, "\n  ".join(errs)))
        print("[transfer] step %d of %d done in %.0f s" % (step, WORLD - 1, time.monotonic() - t0), flush=True)


def hub(args) -> None:
    hosts = Hosts(os.path.expanduser(args.cluster_env))
    configure(hosts.src, hosts.dst, hosts.names[0])
    if socket.gethostname().split(".")[0] != hosts.names[0]:
        die("run this on the hub %s (NODE_NAMES[0], rank 0's node, which reaches the other seven)" % hosts.names[0])
    print("nodes (from %s only): %s" % (args.cluster_env, ", ".join("rank%d=%s@%s(%s)" % (r, hosts.users[r], hosts.ips[r], hosts.names[r]) for r in range(WORLD))), flush=True)
    print("source (read-only): %s/rank*   destination (new): %s/rank*" % (SRC_ROOT, DST_ROOT), flush=True)
    probes = all_ranks(hosts, lambda r: ["_probe", r], "probe")
    exg = max(p["expert_gb"] for p in probes.values())
    cog = max(p["common_gb"] for p in probes.values()) if args.common == "copy" else 0.0
    need = exg + exg * (WORLD - 1) / WORLD + cog + 10.0  # stage + incoming + common copy + slack (GB)
    for r, p in probes.items():
        if not p["writable"] or p["free_gb"] < need:
            die("rank %d: writable=%s free=%.0f GB, need %.0f GB" % (r, p["writable"], p["free_gb"], need))
    print("plan: parts=%d (~%.2f GB a shard, %d shards a rank), common=%s, jobs=%d, peak disk ~%.0f GB/node, final ~%.0f GB/node, "
          "network %.0f GB through the hub" % (args.parts, exg / WORLD / args.parts, WORLD * args.parts, args.common, args.jobs, need - 10.0,
                                                exg + cog, exg * (WORLD - 1)), flush=True)
    if args.cmd == "plan":
        print("plan only: nothing written. Run `run --yes` to reshard.")
        return
    if not args.yes:
        die("`run` needs --yes")
    stages = args.stages.split(",")
    t0 = time.monotonic()
    if "slice" in stages:
        if any(p["dst_exists"] or p["stage_exists"] for p in probes.values()):
            die("a destination or stage dir already exists on some rank: %s" % {r: (p["dst_exists"], p["stage_exists"]) for r, p in probes.items()})
        all_ranks(hosts, lambda r: ["_slice", r, args.parts, args.common, need], "slice")
    if "transfer" in stages:
        transfer(hosts, args.jobs)
    if "finalize" in stages:
        all_ranks(hosts, lambda r: ["_finalize", r], "finalize")
    if "cleanup" in stages:
        all_ranks(hosts, lambda r: ["_cleanup", r], "cleanup")
    print("done in %.0f s" % (time.monotonic() - t0))


# ---------------------------------------------------------------------------------------------------------------
# self test (no writes): the cut against a byte-by-byte reference and NVFP4 dequantization
# ---------------------------------------------------------------------------------------------------------------
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e4m3(b: int) -> float:
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    if e == 15 and m == 7:
        return float("nan")
    return s * (m / 8.0) * 2.0 ** -6 if e == 0 else s * (1 + m / 8.0) * 2.0 ** (e - 7)


def deq(codes: bytes, scales: bytes, g2: float, rows, cols: int, k_cols):
    """W[r, k] = e2m1(code) * e4m3(scale[r, k // 16]) * g2 for the given rows and k columns (codes low nibble first)."""
    out = []
    for r in rows:
        row = []
        for k in k_cols:
            byte = codes[r * (cols // 2) + k // 2]
            c = byte & 0xF if k % 2 == 0 else byte >> 4
            v = E2M1[c & 7] * (-1.0 if c & 8 else 1.0)
            row.append(v * e4m3(scales[r * (cols // 16) + k // 16]) * g2)
        out.append(row)
    return out


def selftest(args) -> None:
    rng = random.Random(7)
    for rows, rb in ((6144, 1024), (6144, 128), (96, 64), (16, 8)):
        raw = bytes(rng.getrandbits(8) for _ in range(rows * rb))
        got = [bytes(x) for x in split_cols(raw, rows, rb, WORLD)]
        if got != split_cols_ref(raw, rows, rb, WORLD):
            die("split_cols differs from the reference at %d x %d" % (rows, rb))
        if b"".join(got[j][r * (rb // WORLD):(r + 1) * (rb // WORLD)] for r in range(rows) for j in range(WORLD)) != raw:
            die("split_cols pieces do not reassemble the input")
    print("synthetic: split_cols == reference and reassembles, 4 shapes")
    if not args.real:
        return
    global SRC_ROOT
    if not args.src_root or not PATH_RE.match(args.src_root):
        die("selftest --real needs --src-root <absolute EP checkpoint root>")
    SRC_ROOT = os.path.normpath(args.src_root)
    r = args.rank
    idx, g, ex, common = source_index(r)
    eo = g["experts"] // WORLD
    e = args.expert if args.expert is not None else r * eo
    L = args.layer
    inter, d = g["inter"], g["d"]
    ni = inter // WORLD
    base = "model.layers.%d.mlp.experts.%d." % (L, e)
    t = {}
    for p in PROJS:
        for lf in LEAVES:
            n = base + p + "." + lf
            f = SrcFile(os.path.join(src_dir(r), ex[n]))
            try:
                t[(p, lf)] = f.read(n)
            finally:
                f.close()
    pieces = {k: cut(k[0], k[1], v[0], v[1], v[2], inter, d, WORLD) for k, v in t.items()}
    for k, v in t.items():
        if k[1] == "weight_scale_2":
            continue
        if k[0] == "down_proj":
            ref = split_cols_ref(v[2], v[1][0], v[1][1], WORLD)
            if [bytes(x) for x in pieces[k]] != ref:
                die("%s: cut differs from the byte reference" % (k,))
        elif b"".join(bytes(x) for x in pieces[k]) != v[2]:
            die("%s: row blocks do not reassemble" % (k,))
    print("real %s: bytes of all 6 cut tensors match the reference cut and reassemble" % base)
    prng = random.Random(11)
    for p in PROJS:
        codes, scales, g2 = t[(p, "weight")][2], t[(p, "weight_scale")][2], struct.unpack("<f", t[(p, "weight_scale_2")][2])[0]
        for j in range(WORLD):
            pc, ps = bytes(pieces[(p, "weight")][j]), bytes(pieces[(p, "weight_scale")][j])
            if p == "down_proj":  # [d][inter]: rows all of d, k = j*ni .. (j+1)*ni
                rows = prng.sample(range(d), 24)
                ks = prng.sample(range(ni), 48)
                full = deq(codes, scales, g2, rows, inter, [j * ni + k for k in ks])
                part = deq(pc, ps, g2, rows, ni, ks)
            else:  # [inter][d]: rows j*ni .. (j+1)*ni, all k
                rr = prng.sample(range(ni), 12)
                ks = prng.sample(range(d), 96)
                full = deq(codes, scales, g2, [j * ni + x for x in rr], d, ks)
                part = deq(pc, ps, g2, rr, d, ks)
            if full != part:
                die("%s piece %d: dequantized slice != slice of dequantized" % (p, j))
            if not all(v == v for row in part for v in row):
                die("%s piece %d: NaN in dequantized values" % (p, j))
    mags = deq(t[("gate_proj", "weight")][2], t[("gate_proj", "weight_scale")][2], struct.unpack("<f", t[("gate_proj", "weight_scale_2")][2])[0], range(4), d, range(64))
    print("real: dequant(cut) == cut(dequant) for gate/up/down, all 8 pieces, sampled rows/cols; gate[0, :4] =", [round(x, 5) for x in mags[0][:4]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--cluster-env", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cluster.env"),
                       help="the cluster config (default: cluster.env at the repo root)")
        p.add_argument("--parts", type=int, default=7, help="layer batches per (source, destination) pair: 7 -> 11 layers, ~0.93 GB a shard")
        p.add_argument("--common", choices=("copy", "symlink"), default="copy", help="non-expert shards: copy (default, no aliasing of the source) or symlink")
        p.add_argument("--jobs", type=int, default=4, help="tar pipes through the hub at once (each pipe: ssh in + ssh out on the hub)")
        p.add_argument("--stages", default="slice,transfer,finalize,cleanup")
        p.add_argument("--yes", action="store_true")
    st = sub.add_parser("selftest", help="no writes: the cut vs a reference; --real also on one expert of a local source rank")
    st.add_argument("--real", action="store_true")
    st.add_argument("--rank", type=int, default=0)
    st.add_argument("--layer", type=int, default=1)
    st.add_argument("--expert", type=int, default=None)
    st.add_argument("--src-root", default=None, help="with --real: the EP checkpoint root holding rank<R> on this node")

    def worker(name):  # workers are started only by the hub, with the header from Hosts.worker_args
        w = sub.add_parser(name)
        w.add_argument("rank", type=int)
        w.add_argument("src_root")
        w.add_argument("dst_root")
        w.add_argument("node_name")
        return w
    for name in ("_probe", "_finalize", "_cleanup"):
        worker(name)
    sl = worker("_slice")
    sl.add_argument("parts", type=int)
    sl.add_argument("common", choices=("copy", "symlink"))
    sl.add_argument("min_free_gb", type=float)
    a = ap.parse_args(argv)
    if a.cmd in ("plan", "run"):
        if not 1 <= a.parts <= 77 or not 1 <= a.jobs <= WORLD:
            die("--parts must be 1..77 and --jobs 1..8")
        hub(a)
    elif a.cmd == "selftest":
        selftest(a)
    else:
        if not 0 <= a.rank < WORLD:
            die("rank must be 0..7")
        configure(a.src_root, a.dst_root, a.node_name)
        out = {"_probe": lambda: w_probe(a.rank), "_finalize": lambda: w_finalize(a.rank), "_cleanup": lambda: w_cleanup(a.rank),
               "_slice": lambda: w_slice(a.rank, a.parts, a.common, a.min_free_gb)}[a.cmd]()
        print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
