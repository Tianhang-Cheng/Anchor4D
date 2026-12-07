#!/usr/bin/env python3
"""Camera for scripts/infer.py when the video comes without one: find the static camera that puts the frame-0 mesh
onto the object mask of the first frame (silhouette IoU, Nelder-Mead from several starts).

    python scripts/fit_camera.py --mesh mesh.obj --frames frames/ --out camera.json [--up y] [--fov 0.69]

- --mesh must show the object in the pose of the first frame (e.g. a mesh reconstructed from that frame).
- --frames: the RGBA frames given to infer.py (the alpha of the first one is the mask), or --mask: a mask image
  (white = object, or the alpha channel of an RGBA image). Square, as the frames.
- --up: the up axis of the mesh (y for most obj / glb exports, z for Blender-style worlds). It fixes the roll of the
  camera, which a silhouette alone cannot.
- Fitted: azimuth and elevation around the mesh, distance, field of view (unless --fov is given), and a shift of the
  look-at point. Writes camera.json (NeRF-synthetic convention, see the main README) and camera_overlay.png
  (blue = mask only, orange = mesh only, white = both). Check the overlay: a symmetric object can fit as well from
  behind; give --az to start near the right side.
Needs nvdiffrast (pip install git+https://github.com/NVlabs/nvdiffrast --no-build-isolation).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mesh_io as io  # noqa: E402

RES = 512
Y_UP_TO_Z_UP = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])   # (x, y, z) -> (x, -z, y): +z front -> -y side


def eye_axes(az_deg, elev_deg):
    """z-up world: az 0 = camera on the -y side, +az toward +x. Camera axes as columns (x right, y up, z back)."""
    a, e = math.radians(az_deg), math.radians(elev_deg)
    d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])   # target -> eye
    x = np.cross([0., 0., 1.], d)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d], 1)


class Fit:
    def __init__(self, vertices, faces, mask, fov=None):
        import nvdiffrast.torch as dr
        self.dr, self.ctx = dr, dr.RasterizeCudaContext()
        self.v = vertices
        self.faces = torch.tensor(faces, dtype=torch.int32, device='cuda')
        self.center = (vertices.min(0) + vertices.max(0)) / 2
        self.size = float(np.ptp(vertices, 0).max())
        self.mask = torch.tensor(mask, device='cuda')
        self.fov = fov

    def full(self, p):
        return np.append(p, self.fov) if self.fov is not None else np.asarray(p, float)

    def camera(self, p):
        """p = (az, elev, dist in mesh sizes, look-at shift right / up in mesh sizes[, fov]) -> axes, look-at, dist, fov."""
        az, el, dist, dx, dy, fov = self.full(p)
        R = eye_axes(az, el)
        return R, self.center + (R[:, 0] * dx + R[:, 1] * dy) * self.size, dist, fov

    def silhouette(self, p):
        R, look, dist, fov = self.camera(p)
        q = (self.v - look) @ R / self.size - [0, 0, dist]
        f = 1 / math.tan(fov / 2)
        x, y = f * q[:, 0] / -q[:, 2], f * q[:, 1] / -q[:, 2]
        clip = np.stack([x, y, np.full_like(x, .5), np.ones_like(x)], 1)[None]
        r, _ = self.dr.rasterize(self.ctx, torch.tensor(clip, dtype=torch.float32, device='cuda'), self.faces, (RES, RES))
        return (r[0, ..., 3] > 0).flip(0)                                 # row 0 = top

    def iou(self, p):
        full = self.full(p)
        if full[2] < 0.8 or not 0.15 < full[5] < 1.6:
            return 0.
        s = self.silhouette(p)
        return float((s & self.mask).sum() / (s | self.mask).sum())

    def init(self, p):
        """Match the silhouette's box to the mask's: shift the look-at in the image plane, scale the distance."""
        def box(m):
            ys, xs = torch.where(m.any(1))[0], torch.where(m.any(0))[0]
            return float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])
        p = np.array(p, float)
        tx0, tx1, ty0, ty1 = box(self.mask)
        for _ in range(12):
            s = self.silhouette(p)
            if not s.any():
                p[2] *= 1.5
                continue
            x0, x1, y0, y1 = box(s)
            f = RES / 2 / math.tan(self.full(p)[5] / 2)
            p[2] *= (y1 - y0) / (ty1 - ty0)
            p[3] += ((x0 + x1) / 2 - (tx0 + tx1) / 2) / f * p[2]
            p[4] -= ((y0 + y1) / 2 - (ty0 + ty1) / 2) / f * p[2]
        return p


def load_mask(a):
    if a.frames:
        path = sorted(p for p in Path(a.frames).iterdir() if p.suffix.lower() in io.FRAME_SUFFIXES)[0]
        im = Image.open(path).convert('RGBA').getchannel('A')
    else:
        im = Image.open(a.mask)
        im = im.getchannel('A') if im.mode in ('RGBA', 'LA') else im.convert('L')
    if im.size[0] != im.size[1]:
        raise SystemExit('the mask / frames must be square')
    return np.asarray(im.resize((RES, RES), Image.BILINEAR)) > 127


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mesh', required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--frames', help='RGBA frames (the alpha of the first one is used)')
    src.add_argument('--mask', help='mask of the first frame')
    ap.add_argument('--out', required=True, help='camera.json')
    ap.add_argument('--up', choices=['y', 'z'], default='y', help='up axis of the mesh')
    ap.add_argument('--fov', type=float, default=None, help='horizontal field of view in radians, if known')
    ap.add_argument('--az', type=float, nargs='*', default=[-90, -60, -30, 0, 30, 60, 90],
                    help='start azimuths in degrees (0 = the +z side of a y-up mesh, the -y side of a z-up mesh)')
    a = ap.parse_args()

    vertices, faces = io.load_mesh(a.mesh)
    M = Y_UP_TO_Z_UP if a.up == 'y' else np.eye(3)
    fit = Fit(vertices @ M.T, faces, load_mask(a), a.fov)
    best = None
    for fov in ([a.fov] if a.fov is not None else [0.35, 0.6911, 1.0]):
        for az in a.az:
            for el in (0, 10):
                p0 = [az, el, 1.2 / math.tan(fov / 2), 0, 0] + ([] if a.fov is not None else [fov])
                p0 = fit.init(p0)
                steps = [10, 5, .1 * p0[2], .03, .03, .08][:len(p0)]
                simplex = np.array([p0] + [p0 + d for d in np.diag(steps)])
                r = minimize(lambda p: -fit.iou(p), p0, method='Nelder-Mead',
                             options=dict(maxiter=2000, xatol=1e-4, fatol=1e-5, initial_simplex=simplex))
                r = minimize(lambda p: -fit.iou(p), r.x, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-4, fatol=1e-5))
                print(f'start az {az:+.0f} elev {el} fov {fov:.3f}: IoU {-r.fun:.4f}', flush=True)
                if best is None or r.fun < best.fun:
                    best = r
    R, look, dist, fov = fit.camera(best.x)
    c2w = np.eye(4)
    c2w[:3, :3] = M.T @ R
    c2w[:3, 3] = M.T @ (look + R[:, 2] * dist * fit.size)
    full = fit.full(best.x)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(camera_angle_x=float(fov), transform_matrix=c2w.tolist(),
                                   fit=dict(iou=round(-float(best.fun), 4), az=float(full[0]), elev=float(full[1]),
                                            dist=float(dist), up=a.up)), indent=1) + '\n')
    s, t = fit.silhouette(best.x).cpu().numpy(), fit.mask.cpu().numpy()
    vis = np.zeros((RES, RES, 3), np.uint8)
    vis[t], vis[s], vis[s & t] = [0, 160, 255], [255, 120, 0], [230, 230, 230]
    Image.fromarray(vis).save(out.with_name(out.stem + '_overlay.png'))
    print(f'IoU {-best.fun:.4f}: az {full[0]:.1f} elev {full[1]:.1f} fov {fov:.3f} -> {out}', flush=True)


if __name__ == '__main__':
    main()
