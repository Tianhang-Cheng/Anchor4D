#!/usr/bin/env python3
"""Build the generator training cache from animated meshes with rendered videos.

Input: a clip list (JSON array), one entry per clip; relative paths are resolved against the list's folder:
  {"name": "clip_0001",                 unique id
   "mesh": "clips/clip_0001/mesh.npz",  vertices [T, V, 3] float (world coordinates, fixed topology, welded), faces [F, 3]
   "frames": "clips/clip_0001/frames",  T square RGBA frames (png / webp), frame i shows mesh frame i
   "camera": "clips/clip_0001/camera.json",  static camera, NeRF-synthetic convention (as scripts/infer.py)
   "split": "train",                    train | eval (default train)
   "weight": 1.0,                       sampling weight of the clip, shared by its windows (default 1)
   "seed": 0,                           optional (default 0)
   "length": 64,                        optional: frame count (needed only for restricted clips, see below)
   "restricted": false}                 optional: true for clips whose mesh you rebuild yourself (DeformingThings4D)

Steps:
  python train/generator/prepare.py encode --clips clips.json --out data/gen_cache [--shard 0/4] [--no-wan]
      per clip and 16-frame window (start every --stride frames): the VAE latent of the window (encoder mean,
      reference = the window's first frame, normalized by its own bounding box), the reference-only static latent,
      the anchor positions, the camera projector and the Wan2.2 features of the 16 frames -> <out>/parts/<name>.npz
      (run one shard per GPU; finished clips are skipped; --no-wan leaves the video features to the `wan` step)
  python train/generator/prepare.py finalize --out data/gen_cache
      -> windows.jsonl, columns.npy, wan.npy (if encoded with features), normalization.pt, clips.json (data.py)
  python train/generator/prepare.py wan --cache data/gen_cache [--shard 0/4]
  python train/generator/prepare.py wan-merge --cache data/gen_cache
      Wan2.2 features for a finished cache without them (e.g. the downloaded one): per clip -> <cache>/wan_parts/,
      then merged into <cache>/wan.npy in window order.

Restricted clips (`"restricted": true`) whose mesh file does not exist yet are skipped by `encode`; `finalize` keeps
their windows as rows marked "restricted" with empty columns, which the trainer skips until
train/rebuild_dt4d.py fills them in.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from data import WINDOW, columns_dtype, frame_paths, load_clip, load_frames, projector, resolve_clips  # noqa: E402


def read_clips(path):
    path = Path(path)
    clips = resolve_clips(json.loads(path.read_text()), path.parent)
    names = set()
    for c in clips:
        assert c['name'] not in names, f'duplicate clip name {c["name"]}'
        names.add(c['name'])
        c.setdefault('split', 'train')
        c.setdefault('weight', 1.)
        c.setdefault('seed', 0)
        c.setdefault('restricted', False)
        assert c['split'] in ('train', 'eval'), c['split']
    return clips


def window_starts(T, stride):
    return list(range(0, T - WINDOW + 1, stride))


def available(c):
    return not c['restricted'] or Path(c['mesh']).exists()


def encode_clip(codec, c, stride):
    """-> (starts, seeds, columns) of one clip; columns as data.columns_dtype."""
    import torch
    vertices, faces, campos, tan, frame_files = load_clip(c)
    starts = window_starts(len(vertices), stride)
    K, C = codec.config['anchors'], codec.config['latent_dim']
    rec = np.zeros(len(starts), columns_dtype(K, C))
    seeds = []
    torch.set_float32_matmul_precision('highest')   # latents are encoded without TF32
    torch.backends.cudnn.allow_tf32 = False
    for i, s in enumerate(starts):
        seed = (int(c['seed']) + s) % 2 ** 32
        ref = vertices[s]
        codec.begin(ref)
        z = codec.encode(ref, vertices[s + 1:s + WINDOW], faces, seed)
        static = codec.static(ref, faces, seed)
        tf, item = codec.geometry(ref, faces)
        rec[i]['motion'] = z.reshape(K, C)
        rec[i]['static'] = static.reshape(K, C)
        rec[i]['xyz'] = item['vertices'][0, item['anchors'][:K]].float().cpu().numpy()
        rec[i]['proj'] = projector(tf, campos, tan)
        seeds.append(seed)
    return starts, seeds, rec, frame_files


def wan_clip(wan, frame_files, starts):
    """Wan2.2 features [n, 256, 3072] (bf16 bits as uint16) of the windows starting at `starts`."""
    import torch
    frames = load_frames(frame_files)
    feats = []
    for lo in range(0, len(starts), 8):
        feats.append(wan([frames[s:s + WINDOW] for s in starts[lo:lo + 8]]).cpu().view(torch.int16).numpy().view(np.uint16))
    return np.concatenate(feats)


def encode(a):
    from vae.codec import Codec
    clips = read_clips(a.clips)
    k, n = map(int, a.shard.split('/'))
    out = Path(a.out)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    (out / 'prepare.json').write_text(json.dumps(dict(clips=str(Path(a.clips).resolve()), stride=a.stride), indent=1))
    todo = [c for c in clips[k::n] if available(c) and not (out / 'parts' / f'{c["name"]}.npz').exists()]
    if not todo:
        return
    weights = Path(a.weights)
    codec = Codec(weights / 'anchor4d_vae.pt')
    wan = None
    if not a.no_wan:
        from wan import WanFeatures
        wan = WanFeatures(a.wan, weights / 'wan_context_null.pt')
    for c in todo:
        if len(np.load(c['mesh'], mmap_mode='r')['vertices']) < WINDOW:
            print('skip (fewer than 16 frames):', c['name'], flush=True)
            continue
        starts, seeds, rec, frame_files = encode_clip(codec, c, a.stride)
        arrays = dict(starts=np.asarray(starts), seeds=np.asarray(seeds, np.int64), columns=rec)
        if wan is not None:
            arrays['wan'] = wan_clip(wan, frame_files, starts)
        tmp = out / 'parts' / f'{c["name"]}.tmp.npz'
        np.savez(tmp, **arrays)
        os.replace(tmp, out / 'parts' / f'{c["name"]}.npz')
        print(c['name'], f'{len(starts)} windows', flush=True)


def relative_clips(clips, folder):
    """Clip list with paths relative to `folder` (the cache stays valid when moved together with the clips)."""
    out = []
    for c in clips:
        c = dict(c)
        for key in ('mesh', 'frames', 'camera'):
            c[key] = os.path.relpath(c[key], folder)
        out.append(c)
    return out


def finalize(a):
    import torch
    out = Path(a.out)
    meta = json.loads((out / 'prepare.json').read_text())
    clips = read_clips(meta['clips'])
    stride = int(meta['stride'])
    parts, restricted, missing = [], [], []
    for c in clips:
        p = out / 'parts' / f'{c["name"]}.npz'
        if p.exists():
            parts.append((c, p))
        elif c['restricted'] and c.get('length'):
            restricted.append(c)
        else:
            missing.append(c['name'])
    if missing:
        print(f'{len(missing)} clips without windows (not encoded yet or too short): {missing[:10]}')
    sizes, with_wan = [], True
    for c, p in parts:
        with np.load(p) as z:
            sizes.append(len(z['starts']))
            dtype = z['columns'].dtype
            if 'wan' in z.files:
                wshape = z['wan'].shape[1:]
            else:
                with_wan = False
    sizes += [len(window_starts(int(c['length']), stride)) for c in restricted]
    N = sum(sizes)
    columns = np.lib.format.open_memmap(out / 'columns.npy', 'w+', dtype, (N,))
    wan = np.lib.format.open_memmap(out / 'wan.npy', 'w+', np.uint16, (N,) + wshape) if with_wan else None
    rows, i = [], 0
    acc = {g: [0., 0., 0] for g in ('motion', 'static')}
    for (c, p), size in zip(parts, sizes):
        with np.load(p) as z:
            columns[i:i + size] = z['columns']
            if wan is not None:
                wan[i:i + size] = z['wan']
            for j, (s, seed) in enumerate(zip(z['starts'].tolist(), z['seeds'].tolist())):
                rows.append(dict(id=i + j, clip=c['name'], start=s, seed=seed, split=c['split'], weight=float(c['weight']) / size))
            if c['split'] == 'train':
                for g in acc:
                    x = z['columns'][g].astype(np.float64).reshape(-1, z['columns'][g].shape[-1])
                    acc[g][0] += x.sum(0)
                    acc[g][1] += (x * x).sum(0)
                    acc[g][2] += len(x)
        i += size
    for c, size in zip(restricted, sizes[len(parts):]):   # rows filled later by train/rebuild_dt4d.py
        for j, s in enumerate(window_starts(int(c['length']), stride)):
            rows.append(dict(id=i + j, clip=c['name'], start=s, seed=(int(c['seed']) + s) % 2 ** 32, split=c['split'],
                             weight=float(c['weight']) / size, restricted=True))
        i += size
    columns.flush()
    if wan is not None:
        wan.flush()
    norm = {}
    for g, (s, sq, cnt) in acc.items():
        assert cnt, 'no training windows'
        mean = s / cnt
        norm[g] = dict(mean=torch.tensor(mean, dtype=torch.float32), std=torch.tensor(np.sqrt(np.maximum(0, sq / cnt - mean * mean)), dtype=torch.float32))
    torch.save(norm, out / 'normalization.pt')
    (out / 'windows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    kept = [c for c, _ in parts] + restricted
    (out / 'clips.json').write_text(json.dumps(relative_clips(kept, out), indent=1))
    print(f'{N} windows ({sum(r["split"] == "train" for r in rows)} train, {sum(bool(r.get("restricted")) for r in rows)} '
          f'restricted) from {len(kept)} clips{"" if with_wan else "; no Wan features (run the wan step)"}')


def cache_rows(cache):
    rows = [json.loads(s) for s in (Path(cache) / 'windows.jsonl').read_text().splitlines() if s.strip()]
    by = {}
    for r in rows:
        by.setdefault(r['clip'], []).append(r)
    return rows, by


def wan_step(a):
    from wan import WanFeatures
    cache = Path(a.cache)
    clips = resolve_clips(json.loads((cache / 'clips.json').read_text()), cache)
    _, by = cache_rows(cache)
    k, n = map(int, a.shard.split('/'))
    (cache / 'wan_parts').mkdir(exist_ok=True)
    todo = [c for c in clips[k::n] if c['name'] in by and not any(r.get('restricted') for r in by[c['name']])
            and not (cache / 'wan_parts' / f'{c["name"]}.npy').exists()]
    if not todo:
        return
    wan = WanFeatures(a.wan, Path(a.weights) / 'wan_context_null.pt')
    for c in todo:
        rows = sorted(by[c['name']], key=lambda r: r['id'])
        feats = wan_clip(wan, frame_paths(c['frames']), [int(r['start']) for r in rows])
        tmp = cache / 'wan_parts' / f'{c["name"]}.tmp.npy'
        np.save(tmp, feats)
        os.replace(tmp, cache / 'wan_parts' / f'{c["name"]}.npy')
        print(c['name'], f'{len(rows)} windows', flush=True)


def wan_merge(a):
    cache = Path(a.cache)
    rows, by = cache_rows(cache)
    wan = None
    missing = []
    for name, rs in by.items():
        p = cache / 'wan_parts' / f'{name}.npy'
        if not p.exists():
            missing.append(name)
            continue
        x = np.load(p)
        if wan is None:
            wan = np.lib.format.open_memmap(cache / 'wan.npy', 'w+', np.uint16, (len(rows),) + x.shape[1:])
        for r, f in zip(sorted(rs, key=lambda r: r['id']), x):
            wan[int(r['id'])] = f
    assert wan is not None, 'no wan_parts; run the wan step first'
    wan.flush()
    print(f'wan.npy: {len(by) - len(missing)} clips; {len(missing)} without features (restricted or not computed): {missing[:5]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('encode')
    e.add_argument('--clips', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--weights', default='checkpoints/anchor4d')
    e.add_argument('--wan', default='checkpoints/Wan2.2-TI2V-5B')
    e.add_argument('--stride', type=int, default=8)
    e.add_argument('--shard', default='0/1')
    e.add_argument('--no-wan', action='store_true', help='latents only; compute the video features later with `wan`')
    f = sub.add_parser('finalize')
    f.add_argument('--out', required=True)
    w = sub.add_parser('wan')
    w.add_argument('--cache', required=True)
    w.add_argument('--weights', default='checkpoints/anchor4d')
    w.add_argument('--wan', default='checkpoints/Wan2.2-TI2V-5B')
    w.add_argument('--shard', default='0/1')
    m = sub.add_parser('wan-merge')
    m.add_argument('--cache', required=True)
    a = ap.parse_args()
    dict(encode=encode, finalize=finalize, wan=wan_step)[a.cmd](a) if a.cmd != 'wan-merge' else wan_merge(a)


if __name__ == '__main__':
    main()
