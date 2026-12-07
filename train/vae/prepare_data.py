#!/usr/bin/env python3
"""Build VAE training records from animated meshes.

  python train/vae/prepare_data.py --inputs data/clips/*.npz --out data/vae [--eval-fraction 0.01]

Input: one .npz per clip with
  vertices [T, V, 3]   per-frame vertex positions, the same vertex order in every frame (T >= 16), any scale
  faces    [F, 3]      one triangulation for all frames
  (optional) rotations [n, 3, 3]   view rotations: training draws one per sample and uses x @ rotation (default:
                       identity). Use the camera-aligned frames of the renders when the clips come with videos.
--key / --faces-key name other arrays (e.g. --key gt for the released evaluation clips).

Per clip: vertices that coincide in every frame are merged (UV / normal seams split them in most exported meshes, and
the VAE reads connectivity), degenerate faces are dropped, and clips with non-finite values, fewer than 16 frames,
more than --max-vertices vertices, or more than 1 % zero-area faces at frame 0 are skipped.
Output (--out): trajectories/<name>.npz (vertices float32, faces int64) and records.jsonl (one JSON line per clip, see
train/vae/data.py). Geodesics, anchors and surface samples are computed by the data loader for every window.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np


def weld_sequence(vertices, faces):
    """Merge vertices equal in every frame. Returns (vertices [T, V', 3], faces [F', 3])."""
    T, V, _ = vertices.shape
    key = np.ascontiguousarray(vertices.transpose(1, 0, 2).reshape(V, -1))
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    index = rank[inverse]
    faces = index[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    return vertices[:, first[order]], faces


def degenerate_share(vertices0, faces):
    tri = vertices0[faces].astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    edge = np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2).max(1)
    return float(np.mean(area <= 1e-12 * np.maximum(edge, 1e-30) ** 2 + 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', nargs='+', required=True, help='.npz files or glob patterns')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--key', default='vertices')
    ap.add_argument('--faces-key', default='faces')
    ap.add_argument('--eval-fraction', type=float, default=0.01, help='share of clips held out for validation')
    ap.add_argument('--eval-names', type=Path, help='file with clip names to hold out (overrides --eval-fraction)')
    ap.add_argument('--max-vertices', type=int, default=200000)
    ap.add_argument('--weight', type=float, default=1.0, help='sampling_weight of these clips')
    ap.add_argument('--no-weld', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    paths = sorted({p for pattern in a.inputs for p in (glob.glob(pattern) or [pattern])})
    (a.out / 'trajectories').mkdir(parents=True, exist_ok=True)
    held = set(a.eval_names.read_text().split()) if a.eval_names else None
    rng = np.random.default_rng(a.seed)
    records, skipped = [], {}
    for path in paths:
        name = Path(path).stem
        with np.load(path) as z:
            vertices = np.asarray(z[a.key], np.float32)
            faces = np.asarray(z[a.faces_key], np.int64)
            rotations = np.asarray(z['rotations'], np.float64) if 'rotations' in z.files else None
        reason = None
        if vertices.ndim != 3 or vertices.shape[0] < 16:
            reason = 'fewer than 16 frames'
        elif not np.isfinite(vertices).all():
            reason = 'non-finite vertices'
        elif faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= vertices.shape[1]:
            reason = 'bad faces'
        if reason is None:
            if not a.no_weld:
                vertices, faces = weld_sequence(vertices, faces)
            if vertices.shape[1] > a.max_vertices:
                reason = 'too many vertices'
            elif degenerate_share(vertices[0], faces) > 0.01:
                reason = 'degenerate frame 0'
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        out = a.out / 'trajectories' / f'{name}.npz'
        np.savez(out, vertices=vertices, faces=faces)
        split = ('eval' if name in held else 'train') if held is not None else \
            ('eval' if rng.random() < a.eval_fraction else 'train')
        rec = dict(name=name, trajectory=str(out.resolve()), split=split, frames=int(vertices.shape[0]),
                   vertices=int(vertices.shape[1]), sampling_weight=a.weight)
        if rotations is not None:
            rec['views'] = [dict(rotation=r.tolist(), scale=1.0) for r in rotations]
        records.append(rec)
    with (a.out / 'records.jsonl').open('w') as f:
        for rec in records:
            f.write(json.dumps(rec) + '\n')
    print(json.dumps(dict(records=len(records), train=sum(r['split'] == 'train' for r in records),
                          eval=sum(r['split'] == 'eval' for r in records), skipped=skipped)))


if __name__ == '__main__':
    main()
