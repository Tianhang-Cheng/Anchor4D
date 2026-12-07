#!/usr/bin/env python3
"""Add the DeformingThings4D clips to the downloaded training data, from your own copy of DeformingThings4D.

DeformingThings4D may not be redistributed: the dataset ships, per clip, only a recipe (animation name, frame
indices, our normalization and vertex welding; dt4d/recipes/<name>.{json,npz}) and our renderings. After your access
to DeformingThings4D has been approved (https://github.com/rabbityl/DeformingThings4D) and the data is downloaded:

  python train/rebuild_dt4d.py --data data/anchor4d_train --dt4d <DeformingThings4D root (contains animals/, humanoids/)>

This writes clips/<name>/mesh.npz (bit-identical to ours; checked against the recipe's checksum), enables the
clips in vae/records.jsonl, encodes their windows with the VAE into latents/ (GPU; --no-encode skips this) and enables
them in latents/windows.jsonl. Run it before the Wan step (train/generator/prepare.py wan); if you already ran that
step, run `wan` and `wan-merge` again (only the new clips are computed).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'train' / 'generator'), str(ROOT), str(ROOT / 'scripts' / 'eval')]

from rebuild_restricted import dt4d_trajectory  # noqa: E402


def rebuild_meshes(data, dt4d):
    done = []
    for path in sorted((data / 'dt4d' / 'recipes').glob('*.json')):
        r = json.loads(path.read_text())
        with np.load(path.with_suffix('.npz')) as z:
            w = {k: z[k] for k in z.files}
        vertices, faces = dt4d_trajectory(dt4d, r, w)
        digest = hashlib.sha256(np.ascontiguousarray(vertices).tobytes()).hexdigest()
        if digest != r['vertices_sha256']:
            raise ValueError(f'{r["name"]}: rebuilt vertices differ from ours (not the official DeformingThings4D files?)')
        out = data / 'clips' / r['name']
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / 'mesh.npz', vertices=vertices, faces=faces.astype(np.int32))
        done.append(r['name'])
    print(f'{len(done)} DeformingThings4D meshes written to {data / "clips"}', flush=True)
    return set(done)


def enable_records(path, available):
    """Clear the "restricted" mark of records / rows whose mesh exists now."""
    lines, n = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get('restricted') and available(rec):
            rec['restricted'] = False
            n += 1
        lines.append(json.dumps(rec))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(s + '\n' for s in lines))
    tmp.replace(path)
    return n


def encode_latents(cache, weights):
    from data import resolve_clips
    from prepare import encode_clip
    from vae.codec import Codec
    clips = {c['name']: c for c in resolve_clips(json.loads((cache / 'clips.json').read_text()), cache)}
    stride = int(json.loads((cache / 'prepare.json').read_text())['stride'])
    rows = [json.loads(s) for s in (cache / 'windows.jsonl').read_text().splitlines() if s.strip()]
    todo = {}
    for r in rows:
        if r.get('restricted') and Path(clips[r['clip']]['mesh']).exists():
            todo.setdefault(r['clip'], []).append(r)
    if not todo:
        return 0
    codec = Codec(Path(weights) / 'anchor4d_vae.pt')
    columns = np.load(cache / 'columns.npy', mmap_mode='r+')
    for i, (name, rs) in enumerate(todo.items()):
        rs = sorted(rs, key=lambda r: r['id'])
        c = dict(clips[name], seed=clips[name].get('seed', 0))
        starts, _, rec, _ = encode_clip(codec, c, stride)
        assert starts == [int(r['start']) for r in rs], (name, starts)
        for r, x in zip(rs, rec):
            columns[int(r['id'])] = x
        print(f'[{i + 1}/{len(todo)}] {name}: {len(rs)} windows', flush=True)
    columns.flush()
    return sum(len(v) for v in todo.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='the downloaded Anchor4D-Train folder (clips unpacked)')
    ap.add_argument('--dt4d', required=True, help='DeformingThings4D root, containing animals/ and humanoids/')
    ap.add_argument('--weights', default='checkpoints/anchor4d', help='folder with anchor4d_vae.pt (for latents/)')
    ap.add_argument('--no-encode', action='store_true', help='only write the meshes and enable the VAE records')
    a = ap.parse_args()
    data = Path(a.data)
    rebuild_meshes(data, a.dt4d)
    records = data / 'vae' / 'records.jsonl'
    if records.exists():
        n = enable_records(records, lambda r: (records.parent / r['trajectory']).exists())
        print(f'{records}: {n} records enabled')
    cache = data / 'latents'
    if not a.no_encode and (cache / 'windows.jsonl').exists():
        n = encode_latents(cache, a.weights)
        clips = {c['name']: c for c in json.loads((cache / 'clips.json').read_text())}
        enabled = enable_records(cache / 'windows.jsonl', lambda r: (cache / clips[r['clip']]['mesh']).exists())
        print(f'{cache}: {n} windows encoded, {enabled} enabled')


if __name__ == '__main__':
    main()
