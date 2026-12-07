#!/usr/bin/env python3
"""Training lists of a preprocessed folder, in the layout of Anchor4D-Train:

  python train/preprocess/build_lists.py --root data/my4d

  <root>/clips.json         generator clip list (train/generator/prepare.py encode --clips): one entry per clip and
                            rendered view (mesh, frames, camera, split)
  <root>/vae/records.jsonl  VAE records (train/vae/train.py --records): one per clip; "views" = the camera rotations
                            of its renders with the scale that fits the rotated clip into half extent 0.5, so VAE
                            training sees the clips in the same camera-aligned frames as the generator
Clips that were rejected (render filters, dedup.py --apply) or failed to render are left out; so are clips with more
than --max-vertices vertices, fewer than 16 frames, or faces that have zero area at frame 0 but open later covering
more than 1 % of the surface. Clips without renders still go into the VAE records (identity view).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HALF_EXTENT  # noqa: E402


def opening_degenerate_share(vertices, faces):
    """Area share (at each face's largest area over the clip) of the faces that have zero area at frame 0 but open
    later: the frame-0 mesh cannot describe them."""
    tri = vertices[:, faces].astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0]), axis=-1)
    top = area.max(0)
    bad = (area[0] < 1e-9 * max(float(top.max()), 1e-12)) & (top > 1e-6)
    return float(top[bad].sum() / max(float(top.sum()), 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--max-vertices', type=int, default=200_000)
    a = ap.parse_args()
    clips, records, skipped = [], [], {}
    for m in sorted((a.root / 'clips').glob('*/meta.json')):
        meta = json.loads(m.read_text())
        reason = 'rejected' if meta.get('rejected') else 'render failed' if meta.get('render_error') else None
        if reason is None:
            z = np.load(m.parent / 'mesh.npz')
            v, f = z['vertices'].astype(np.float32), z['faces'].astype(np.int64)
            if v.shape[1] > a.max_vertices:
                reason = 'too many vertices'
            elif v.shape[0] < 16:
                reason = 'fewer than 16 frames'
            elif opening_degenerate_share(v, f) > 0.01:
                reason = 'degenerate frame 0'
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        name, rel = meta['name'], f'clips/{meta["name"]}'
        views = []
        for view in meta.get('views', []):
            camera = json.loads((m.parent / view['view_id'] / 'camera.json').read_text())
            R = np.asarray(camera['transform_matrix'], np.float64)[:3, :3]
            views.append(dict(rotation=R.tolist(), scale=float(HALF_EXTENT / np.abs(v.astype(np.float64) @ R).max())))
            clips.append(dict(name=f'{name}_{view["view_id"]}', mesh=f'{rel}/mesh.npz', frames=f'{rel}/{view["view_id"]}/frames',
                              camera=f'{rel}/{view["view_id"]}/camera.json', split=meta['split'], weight=1.0))
        records.append(dict(name=name, trajectory=f'../{rel}/mesh.npz', split=meta['split'], frames=int(v.shape[0]),
                            vertices=int(v.shape[1]), sampling_weight=1.0, views=views))
    (a.root / 'clips.json').write_text(json.dumps(clips, indent=1) + '\n')
    (a.root / 'vae').mkdir(exist_ok=True)
    with (a.root / 'vae' / 'records.jsonl').open('w') as f:
        f.writelines(json.dumps(r) + '\n' for r in records)
    print(json.dumps(dict(vae_records=len(records), generator_clips=len(clips),
                          eval=sum(r['split'] == 'eval' for r in records), skipped=skipped)))


if __name__ == '__main__':
    main()
