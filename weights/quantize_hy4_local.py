#!/usr/bin/env python3
"""Local, N-rank version of spn259's quantize_hy4.py.

Derived from scripts/quantize_hy4.py in https://github.com/spn259/hy4-770b-4x-dgx-spark-tensorfold
(commit cba92aa, by Steven Nichols). The NVFP4 math is upstream's, imported unchanged from quantize_hy4.py, which
must sit next to this file (scripts/fetch-upstream.sh fetches it; weights/push-tools.sh copies both to the nodes).
Changes from upstream:
  * reads tencent/Hy4-FP8 shards from a local folder (--src) instead of Hugging Face;
    only the shards present there are converted, so each node converts its own part;
  * splits routed experts into --world buckets (default 8): rank r gets experts
    [r*256/world, (r+1)*256/world), matching TensorFold's `l.rank * eo` expert slices;
  * copies config/tokenizer files from --src;
  * writes out/<part>/{common,meta,rank0..N-1}/ plus progress.json; `merge` builds the
    per-rank model folders (for world 8, or for world 4 by joining rank pairs);
  * torch/safetensors are imported only by `convert`, so `merge` runs on a plain python3.

Usage on each node (see weights/convert-part.sh and weights/swap-parts.sh):
  python3 quantize_hy4_local.py convert --src <Hy4-FP8 dir> --out <parts dir>/part-K [--verify]
Then, once every part is on every node that needs it:
  python3 quantize_hy4_local.py merge --link --parts <parts dir> --world 8 --rank R --dest <EP model dir>/rankR
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

N_EXPERTS = 256
META = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')


def process_shard(shard_name, shard_path, out_dir, device, midpoints, world, verify=False):
    """Upstream process_shard with the hard-coded 4 ranks / `exp_i // 64` made world-sized."""
    import torch
    from safetensors.torch import load_file, save_file
    from quantize_hy4 import E2M1_LUT, EXPERT_RE, SHARED_OR_DENSE_RE, dequant_block_fp8, dequant_nvfp4_check, quantize_nvfp4
    per_rank = N_EXPERTS // world
    tensors = load_file(str(shard_path), device='cpu')
    scales, weights = {}, {}
    for k, v in tensors.items():
        if k.startswith('vit.'):
            continue
        if k.endswith('.weight_scale'):
            scales[k[:-len('.weight_scale')]] = v
        else:
            weights[k] = v

    rank_buckets = {r: {} for r in range(world)}
    common_bucket = {}
    cos_list = []

    def nvfp4(base, v, is_fp8):
        w_f32 = dequant_block_fp8(v.to(device), scales[base].to(device)) if is_fp8 else v.to(device, dtype=torch.float32)
        wp, ws, ws2 = quantize_nvfp4(w_f32, midpoints)
        if verify and len(cos_list) < 4:
            rec = dequant_nvfp4_check(wp, ws, ws2, E2M1_LUT.to(device))
            cos_list.append((base, torch.nn.functional.cosine_similarity(w_f32.flatten(), rec.flatten(), dim=0).item()))
        return {f'{base}.weight': wp.cpu(), f'{base}.weight_scale': ws.cpu(), f'{base}.weight_scale_2': ws2.cpu()}

    for k, v in weights.items():
        base = k[:-len('.weight')] if k.endswith('.weight') else None
        is_fp8 = (v.dtype == torch.float8_e4m3fn) and (base in scales)
        m_exp = EXPERT_RE.match(k)
        if m_exp:
            rank_buckets[int(m_exp.group(2)) // per_rank].update(nvfp4(base, v, is_fp8))
            continue
        if SHARED_OR_DENSE_RE.match(k):
            common_bucket.update(nvfp4(base, v, is_fp8))
            continue
        if is_fp8:
            common_bucket[k] = dequant_block_fp8(v.to(device), scales[base].to(device)).to(torch.bfloat16).cpu()
        else:
            common_bucket[k] = v

    stem = shard_name.replace('.safetensors', '')
    written = {'common': {}, 'ranks': {str(r): {} for r in range(world)}}
    if common_bucket:
        fname = f'common-{stem}.safetensors'
        save_file(common_bucket, str(out_dir / 'common' / fname))
        written['common'] = {tk: fname for tk in common_bucket}
    for r in range(world):
        if rank_buckets[r]:
            fname = f'rank{r}-{stem}.safetensors'
            save_file(rank_buckets[r], str(out_dir / f'rank{r}' / fname))
            written['ranks'][str(r)] = {tk: fname for tk in rank_buckets[r]}
    return written, cos_list


def convert(a):
    import torch
    from quantize_hy4 import E2M1_MIDPOINTS
    src, out = Path(a.src), Path(a.out)
    for d in ['common', 'meta'] + [f'rank{r}' for r in range(a.world)]:
        (out / d).mkdir(parents=True, exist_ok=True)
    for mf in META:
        shutil.copy2(src / mf, out / 'meta' / mf)
    cfg = json.loads((out / 'meta' / 'config.json').read_text())
    qcfg = {'quant_method': 'modelopt', 'quant_algo': 'NVFP4', 'group_size': 16}
    cfg['quantization_config'] = qcfg
    if isinstance(cfg.get('text_config'), dict):
        cfg['text_config']['quantization_config'] = qcfg
    (out / 'meta' / 'config.json').write_text(json.dumps(cfg, indent=2))

    prog_path = out / 'progress.json'
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {
        'world': a.world, 'done': {}, 'common_map': {}, 'rank_maps': {str(r): {} for r in range(a.world)}}
    assert prog['world'] == a.world, 'progress.json was written for another --world'
    shards = sorted(p.name for p in src.glob('model-*-of-00245.safetensors'))
    todo = [s for s in shards if s not in prog['done']]
    print(f'{len(shards)} local shards, {len(todo)} to convert, world={a.world}', flush=True)
    device = torch.device('cuda')
    midpoints = E2M1_MIDPOINTS.to(device)
    t_start = time.time()
    for i, s in enumerate(todo):
        t0 = time.time()
        written, cos_list = process_shard(s, src / s, out, device, midpoints, a.world, verify=a.verify)
        prog['common_map'].update(written['common'])
        for r in range(a.world):
            prog['rank_maps'][str(r)].update(written['ranks'][str(r)])
        prog['done'][s] = True
        prog_path.write_text(json.dumps(prog))
        eta = (time.time() - t_start) / (i + 1) * (len(todo) - i - 1) / 60
        print(f'[{i+1}/{len(todo)}] {s}: {time.time()-t0:.1f}s eta={eta:.1f}m', flush=True)
        for ck, cv in cos_list:
            print(f'  verify {ck}: cos_sim={cv:.6f}', flush=True)
    print('convert done', flush=True)


def merge(a):
    """Build one rank's model folder from every part: meta + all common files + its expert files.
    For --world 4 from 8-way parts, rank R takes 8-way buckets 2R and 2R+1."""
    parts = sorted(p for p in Path(a.parts).iterdir() if (p / 'progress.json').exists())
    progs = [json.loads((p / 'progress.json').read_text()) for p in parts]
    src_world = progs[0]['world']
    assert all(pr['world'] == src_world for pr in progs) and src_world % a.world == 0
    group = src_world // a.world
    buckets = [a.rank * group + g for g in range(group)]
    done = sum(len(pr['done']) for pr in progs)
    assert done == 245, f'only {done} of 245 shards converted across {len(parts)} parts'
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    wmap = {}

    def place(srcfile, name):
        target = dest / name
        if not target.exists():
            os.link(srcfile, target) if a.link else shutil.copy2(srcfile, target)

    for p, pr in zip(parts, progs):
        for tk, fn in pr['common_map'].items():
            wmap[tk] = fn
        for fn in set(pr['common_map'].values()):
            place(p / 'common' / fn, fn)
        for b in buckets:
            for tk, fn in pr['rank_maps'][str(b)].items():
                wmap[tk] = fn
            for fn in set(pr['rank_maps'][str(b)].values()):
                place(p / f'rank{b}' / fn, fn)
    for mf in META:
        place(parts[0] / 'meta' / mf, mf)
    idx = {'metadata': {'format': 'nvfp4-rank-sharded', 'rank': a.rank, 'world': a.world}, 'weight_map': wmap}
    (dest / 'model.safetensors.index.json').write_text(json.dumps(idx, indent=2))
    print(f'rank {a.rank}/{a.world}: {len(wmap)} tensors, {len(set(wmap.values()))} files in {dest}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('convert')
    c.add_argument('--src', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--world', type=int, default=8)
    c.add_argument('--verify', action='store_true')
    m = sub.add_parser('merge')
    m.add_argument('--parts', required=True)
    m.add_argument('--world', type=int, required=True)
    m.add_argument('--rank', type=int, required=True)
    m.add_argument('--dest', required=True)
    m.add_argument('--link', action='store_true', help='hard-link instead of copy (same disk)')
    a = ap.parse_args()
    convert(a) if a.cmd == 'convert' else merge(a)
