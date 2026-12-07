#!/usr/bin/env python3
"""Remove duplicate clips after export.py (and render.py): re-uploads of one asset, the same model with the same
texture, untextured copies, and the same motion on many characters. Marks clips, never deletes files.

  python train/preprocess/dedup.py --root data/my4d [--apply] [--workers 32]

Tier 1, exact copies: clips with the same topology (frames, vertices, faces) whose trajectories match (8-frame x
512-vertex sketch, then the full trajectory: RMS < --rms in the normalized space, half extent 0.5).
Tier 2, across assets: candidate pairs with the same motion, from the per-frame bounding boxes only (no vertex
correspondence needed), among clips of the same frame count, take length, first frame and frame rate (a motion
library applied to different characters shares all four): relative distance d / (|a| + |b|) < --motion of the
descriptor [bbox-centre offset, log bbox-size ratio] w.r.t. frame 0. For each pair:
  same model    Chamfer distance of 4096 vertices at frames 0 and T/2 < --geo
  same texture  hue x saturation histogram (12 x 4) of view_000 (4 frames) differs by < --color (total variation);
                clips without renders count as the same texture
Decisions (kept clip of a group: textured, then train, then by name):
  same model + same texture -> keep one; same model, one copy untextured -> drop the untextured one; same model,
  different textures -> keep all; different models with the same motion -> at most --cap clips per motion cluster
  (distinct assets first); --drop-eval-cross-split also drops eval clips whose motion appears in train.
Writes <root>/dedup.json (dropped clips, reason, kept clip). --apply sets "duplicate_of" and "rejected" in their
meta.json (build_lists.py and render.py skip them); run without it first to see the counts.
"""
import argparse
import collections
import hashlib
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_json  # noqa: E402

SKETCH_FRAMES, SKETCH_VERTS = 8, 512


def union_find(n, edges):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for x, y in edges:
        parent[find(x)] = find(y)
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def keeper(c):
    return (not c['textured'], c['split'] != 'train', c['name'])


def features(clip):
    meta = json.loads((clip / 'meta.json').read_text())
    z = np.load(clip / 'mesh.npz')
    v, f = z['vertices'], z['faces']
    T, V = v.shape[:2]
    fi = np.linspace(0, T - 1, SKETCH_FRAMES).round().astype(int)
    vi = np.linspace(0, V - 1, min(V, SKETCH_VERTS)).round().astype(int)
    lo, hi = v.min(1).astype(np.float32), v.max(1).astype(np.float32)
    c, e = (lo + hi) / 2, np.maximum(hi - lo, 1e-3)
    # the centre offset enters twice, as in the descriptor our thresholds were set with
    desc = np.concatenate([c - c[:1], np.log(e / e[:1]), c - c[:1]], 1)
    rng = np.random.default_rng(0)
    pts = [v[t].astype(np.float32)[rng.choice(V, min(4096, V), replace=False)] for t in (0, T // 2)]
    return dict(name=meta['name'], dir=str(clip), asset=meta['asset_id'], split=meta['split'], textured=meta['textured'],
                topo=(T, V, len(f), hashlib.sha1(f.tobytes()).hexdigest()[:16]), sketch=v[fi][:, vi].astype(np.float32),
                block=(T, meta['native_frame_count'], meta['source_frames'][0], round(float(meta['fps']), 2)),
                desc=desc.reshape(-1), points=pts, color=colour_histogram(clip))


def colour_histogram(clip):
    frames = sorted((clip / 'view_000' / 'frames').glob('*.webp'))
    if not frames:
        return None
    from PIL import Image
    H = np.zeros((12, 4))
    n = len(frames)
    for k in (0, n // 3, 2 * n // 3, n - 1):
        im = np.asarray(Image.open(frames[k]).convert('RGBA').resize((256, 256)), np.float32) / 255
        m = im[..., 3] > 0.5
        if not m.any():
            continue
        rgb = im[..., :3][m]
        mx, mn = rgb.max(1), rgb.min(1)
        ch = mx - mn
        s = np.where(mx > 1e-6, ch / np.maximum(mx, 1e-6), 0)
        r, g, b = rgb.T
        cc = np.maximum(ch, 1e-6)
        h = np.where(ch < 1e-6, 0, np.where(mx == r, ((g - b) / cc) % 6, np.where(mx == g, (b - r) / cc + 2, (r - g) / cc + 4))) / 6
        np.add.at(H, (np.minimum((h * 12).astype(int), 11), np.minimum((s * 4).astype(int), 3)), 1)
    return H / max(H.sum(), 1)


def full_rms(pair):
    a, b = (np.load(Path(d) / 'mesh.npz')['vertices'].astype(np.float32) for d in pair)
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def chamfer(p, q):
    from scipy.spatial import cKDTree
    return float((cKDTree(q).query(p)[0].mean() + cKDTree(p).query(q)[0].mean()) / 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--rms', type=float, default=1e-2, help='tier 1: full-trajectory RMS of duplicates')
    ap.add_argument('--sketch-gate', type=float, default=2e-2)
    ap.add_argument('--motion', type=float, default=0.05, help='tier 2: relative motion distance of a candidate pair')
    ap.add_argument('--geo', type=float, default=0.006, help='tier 2: Chamfer distance below which two clips are one model')
    ap.add_argument('--color', type=float, default=0.22, help='tier 2: histogram distance below which textures match')
    ap.add_argument('--cap', type=int, default=5, help='max clips per same-motion cluster (0 = no cap)')
    ap.add_argument('--drop-eval-cross-split', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()
    clips = []
    for m in sorted((a.root / 'clips').glob('*/meta.json')):
        meta = json.loads(m.read_text())
        if not meta.get('rejected') and not meta.get('render_error'):
            clips.append(m.parent)
    with Pool(a.workers) as p:
        F = p.map(features, clips, chunksize=16)
    print(f'{len(F)} clips', flush=True)
    drop = {}

    # tier 1
    buckets = collections.defaultdict(list)
    for i, x in enumerate(F):
        buckets[x['topo']].append(i)
    cand = []
    for b in buckets.values():
        S = np.stack([F[i]['sketch'].reshape(-1, 3) for i in b])
        for k in range(len(b) - 1):
            d = np.sqrt(((S[k + 1:] - S[k]) ** 2).sum(-1).mean(-1))
            cand += [(b[k], b[k + 1 + o]) for o in np.nonzero(d < a.sketch_gate)[0]]
    with Pool(a.workers) as p:
        rms = p.map(full_rms, [(F[i]['dir'], F[j]['dir']) for i, j in cand], chunksize=8)
    for g in union_find(len(F), [pair for pair, r in zip(cand, rms) if r < a.rms]):
        k = min(g, key=lambda i: keeper(F[i]))
        drop.update({i: (f'exact copy (tier 1: trajectory RMS < {a.rms:g})', k) for i in g if i != k})
    print(f'tier 1: {len(drop)} exact copies', flush=True)

    # tier 2: same-motion candidates across assets
    blocks = collections.defaultdict(list)
    for i, x in enumerate(F):
        if i not in drop:
            blocks[x['block']].append(i)
    pairs = []
    for b in blocks.values():
        if len(b) < 2:
            continue
        X = np.stack([F[i]['desc'] for i in b]).astype(np.float32)
        norm, sq = np.sqrt((X ** 2).mean(1)), (X ** 2).sum(1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0) / X.shape[1])
        R = D / (norm[:, None] + norm[None] + 1e-6)
        ia, ib = np.nonzero(np.triu(R < a.motion, 1))
        pairs += [(b[x], b[y]) for x, y in zip(ia, ib) if F[b[x]]['asset'] != F[b[y]]['asset']]

    def label(pair):
        i, j = pair
        geo = max(chamfer(F[i]['points'][t], F[j]['points'][t]) for t in (0, 1))
        hi, hj = F[i]['color'], F[j]['color']
        col = float('nan') if hi is None or hj is None else float(np.abs(hi - hj).sum() / 2)
        return i, j, geo, col

    labelled = [label(p) for p in pairs]
    same_tex = lambda col: math.isnan(col) or col < a.color  # noqa: E731
    for g in union_find(len(F), [(i, j) for i, j, geo, col in labelled
                                 if geo < a.geo and same_tex(col) and F[i]['textured'] == F[j]['textured']]):
        k = min(g, key=lambda i: keeper(F[i]))
        drop.update({i: ('same model + same texture (tier 2)', k) for i in g if i != k})
    for i, j, geo, col in labelled:
        if geo < a.geo and F[i]['textured'] != F[j]['textured']:
            u, t = (i, j) if not F[i]['textured'] else (j, i)
            drop.setdefault(u, ('untextured copy of a textured model (tier 2)', t))
    alive = lambda i: i not in drop  # noqa: E731
    for c in union_find(len(F), [(i, j) for i, j, geo, _ in labelled if geo >= a.geo and alive(i) and alive(j)]):
        c = [i for i in c if alive(i)]
        if a.drop_eval_cross_split and {F[i]['split'] for i in c} >= {'train', 'eval'}:
            ref = next(i for i in c if F[i]['split'] == 'train')
            drop.update({i: ('eval clip whose motion is also in train (tier 2)', ref) for i in c if F[i]['split'] == 'eval'})
            c = [i for i in c if alive(i)]
        if a.cap and len(c) > a.cap:
            order = sorted(c, key=lambda i: (not F[i]['textured'], hashlib.sha1(F[i]['name'].encode()).hexdigest()))
            keep, seen = [], set()
            for i in order:
                if F[i]['asset'] not in seen and len(keep) < a.cap:
                    keep.append(i)
                    seen.add(F[i]['asset'])
            keep += [i for i in order if i not in keep][:a.cap - len(keep)]
            drop.update({i: (f'same motion as {a.cap} kept clips (tier 2)', keep[0]) for i in c if i not in keep})

    rows = [dict(name=F[i]['name'], split=F[i]['split'], reason=r, kept=F[k]['name']) for i, (r, k) in sorted(drop.items())]
    write_json(a.root / 'dedup.json', rows)
    print('dropped:', dict(collections.Counter(r['reason'] for r in rows)), f'total {len(rows)} of {len(F)}', flush=True)
    if a.apply:
        for i, (r, k) in drop.items():
            path = Path(F[i]['dir']) / 'meta.json'
            meta = json.loads(path.read_text())
            meta.update(duplicate_of=F[k]['name'], rejected=True,
                        rejection_reasons=list(meta.get('rejection_reasons') or []) + [r])
            write_json(path, meta)
        print(f'marked {len(drop)} clips in their meta.json', flush=True)


if __name__ == '__main__':
    main()
