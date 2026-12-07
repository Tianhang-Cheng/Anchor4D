#!/usr/bin/env python3
"""Turn a few clips of the evaluation package into training clips (mesh.npz + frames + camera.json) and a clip list,
to try the training pipeline end to end. The package stores ground truth in its protocol frame; it is mapped back
to the camera-aligned view frame the frames were rendered in (camera at `campos`, looking down -z).

  python train/generator/demo_clips.py --package data/anchor4d_eval/gen --out data/gen_demo \
      --train eval500_463 eval500_150 eval500_400 --eval eval500_085
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.package import EvalPackage  # noqa: E402


def protocol_to_view(p, t):
    if t['kind'] == 'identity':
        return p.astype(np.float32)
    v = ((p.astype(np.float64) * t['extent']) @ np.linalg.inv(t['rotation']) + t['center']) @ np.linalg.inv(t['R'].T) * t['mesh_scale']
    return v.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train', nargs='+', required=True)
    ap.add_argument('--eval', nargs='*', default=[])
    a = ap.parse_args()
    pkg = EvalPackage(a.package)
    out = Path(a.out)
    entries = []
    for split, ids in (('train', a.train), ('eval', a.eval)):
        for cid in ids:
            d = pkg.load(cid)
            view = protocol_to_view(d['gt'], d['v2p'])
            err = float(np.abs(view[0] - d['vertices0']).max())
            assert err < 1e-3, f'{cid}: frame 0 does not match the package mesh ({err})'
            view[0] = d['vertices0']
            folder = out / cid
            (folder / 'frames').mkdir(parents=True, exist_ok=True)
            np.savez(folder / 'mesh.npz', vertices=view, faces=d['faces'])
            for p in sorted((Path(a.package) / 'frames' / cid).iterdir()):
                shutil.copyfile(p, folder / 'frames' / p.name)
            c2w = np.eye(4)
            c2w[:3, 3] = d['campos']
            (folder / 'camera.json').write_text(json.dumps(dict(camera_angle_x=2 * math.atan(float(d['tan'])), transform_matrix=c2w.tolist())))
            entries.append(dict(name=cid, mesh=f'{cid}/mesh.npz', frames=f'{cid}/frames', camera=f'{cid}/camera.json', split=split,
                                weight=1., seed=int(d['seed'])))
            print(cid, split, view.shape, flush=True)
    (out / 'clips.json').write_text(json.dumps(entries, indent=1))


if __name__ == '__main__':
    main()
