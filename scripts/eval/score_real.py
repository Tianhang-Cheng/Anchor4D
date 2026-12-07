#!/usr/bin/env python3
"""Score predictions on the real-video package (DAVIS 21 / DyCheck 6 / PhysTwin 22 clips).

    python scripts/eval/score_real.py --package data/anchor4d_eval/real --pred outputs/real

A prediction is <pred>/<source>/<clip>/pred.npz with `view` [T, V, 3] (what scripts/realvideo/generate.py writes:
vertices in the generator frame, frame 0 = the given mesh); `vertices` in the same frame is read too. Metrics:
  track2d (all clips)  dense 2D tracks of the input video (made once with an off-the-shelf tracker, CoWTracker, and
                       shipped in eval.npz). Each track starts on the frame-0 mesh surface (ray cast); the predicted
                       surface point is projected with the input camera and compared with the track where the tracker
                       marks it visible. Error in % of the frame-0 mask-box diagonal; PCK@5% / @10%; silhouette IoU of
                       the projected mesh vs. the input alpha.
  disp3d (DyCheck, PhysTwin)  3D displacement error in mm, ||(p_t - p_0) - (g_t - g_0)|| over valid points and frames
                       1..T-1, against ground-truth 3D tracks: DyCheck = the visible 2D tracks lifted with the iPhone
                       LiDAR depth; PhysTwin = the dataset's multi-view 3D point tracks. The frame-0 mesh is aligned to
                       the GT once per clip (stored in eval.npz); each GT point follows its closest frame-0 surface point.
The paper reports DAVIS track2d and DyCheck / PhysTwin disp3d.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.metrics import iou, silhouettes  # noqa: E402

W = 512


def load_pred(path):
    with np.load(path) as z:
        return (z['view'] if 'view' in z else z['vertices']).astype(np.float64)


def score(e, V):
    T = len(e['track'])
    V = V[:T]
    f, campos, tan = e['faces'], e['campos'], float(e['tan'])
    hit = e['hit']
    P = (V[:, f[e['tri'][hit]]] * e['bary'][hit][None, :, :, None]).sum(2)
    d = P - campos
    z = np.maximum(-d[..., 2], 1e-6)
    px = (np.stack([d[..., 0] / z / tan, -d[..., 1] / z / tan], -1) + 1) / 2 * W
    err = np.full((T, len(hit)), np.nan)
    err[:, hit] = np.linalg.norm(px - e['track'][:, hit], axis=-1) / float(e['diag'])
    valid = (e['vis'][1:].astype(np.float32) > 0.5) & hit[None]
    ev = err[1:][valid]
    cam = dict(type='perspective', A=np.eye(3), b=-campos, tan=tan)
    out = dict(track2d=float(ev.mean() * 100), pck05=float((ev < .05).mean() * 100), pck10=float((ev < .10).mean() * 100),
               iou=float(iou(silhouettes(V[1:], f, cam), e['alpha'][1:]).mean() * 100))
    if 'G' in e:
        Wd = float(e['sim_s']) * V.reshape(-1, 3) @ e['sim_R'].T + e['sim_t']
        P3 = (Wd.reshape(V.shape)[:, f[e['tri3']]] * e['bary3'][None, :, :, None]).sum(2)
        G = e['G']
        disp = np.linalg.norm((P3[1:] - P3[:1]) - (G[1:] - G[:1]), axis=-1)[e['valid'][1:]]
        out['disp3d'] = float(disp.mean() * 1000)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out', default=None, help='per-clip json (default <pred>/scores_real.json)')
    a = ap.parse_args()
    pkg, pred = Path(a.package), Path(a.pred)
    rows = []
    for c in json.loads((pkg / 'index.json').read_text())['clips']:
        p = pred / c['id'] / 'pred.npz'
        if not p.exists():
            print(f'{c["id"]}: no prediction', flush=True)
            continue
        with np.load(pkg / c['id'] / 'eval.npz') as z:
            e = {k: z[k] for k in z.files}
        rows.append(dict(id=c['id'], source=c['source']['dataset'], **score(e, load_pred(p))))
    Path(a.out or pred / 'scores_real.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(f'{"source":10s} {"n":>3s} {"track2d %":>10s} {"PCK@5":>6s} {"PCK@10":>7s} {"IoU":>5s} {"disp3d mm":>10s}')
    for s in ('davis', 'dycheck', 'phystwin'):
        r = [x for x in rows if x['source'] == s]
        if not r:
            continue
        m = lambda k: np.mean([x[k] for x in r])  # noqa: E731
        d3 = f'{m("disp3d"):10.1f}' if 'disp3d' in r[0] else f'{"-":>10s}'
        print(f'{s:10s} {len(r):3d} {m("track2d"):10.2f} {m("pck05"):6.1f} {m("pck10"):7.1f} {m("iou"):5.1f} {d3}')


if __name__ == '__main__':
    main()
