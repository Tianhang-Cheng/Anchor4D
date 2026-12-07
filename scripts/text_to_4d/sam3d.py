#!/usr/bin/env python3
"""Textured mesh from the cut-out with SAM 3D Objects (https://github.com/facebookresearch/sam-3d-objects); run in its
environment. The mesh is turned so that the view of the image is its front (-z forward, y up, like the Hunyuan3D
route), centred, scaled to a longest side of 1.9, reduced to its largest connected piece (the others are hidden inner
shells), decimated, and its vertex colours are baked into a texture (xatlas + nvdiffrast, both in the SAM 3D
environment).

    python scripts/text_to_4d/sam3d.py work/cat/mesh/input_rgba.png --repo third_party/sam-3d-objects \
        --out work/cat/mesh/textured [--seed 42]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

M_GLB = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)  # SAM 3D GLB (y up) -> its pose frame (z up)


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def look_at(ray):
    """Rows = axes of an OpenCV camera (x right, y down, z forward) that looks along ray."""
    z = ray / np.linalg.norm(ray)
    x = np.cross([0., 1., 0.], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def bake(v, f, col, res=2048):
    import cv2
    import nvdiffrast.torch as dr
    import torch
    import xatlas
    vmap, fi, uv = xatlas.parametrize(v.astype(np.float32), f.astype(np.uint32))
    pos = torch.from_numpy(np.c_[uv * 2 - 1, np.zeros(len(uv)), np.ones(len(uv))].astype(np.float32)).cuda()[None]
    tri = torch.from_numpy(fi.astype(np.int32)).cuda()
    rast, _ = dr.rasterize(dr.RasterizeCudaContext(), pos, tri, (res, res))
    img, _ = dr.interpolate(torch.from_numpy(col[vmap].astype(np.float32) / 255.).cuda()[None], rast, tri)
    u8 = (np.clip(img[0].cpu().numpy(), 0, 1) * 255).astype(np.uint8)
    empty = (rast[0, ..., 3] == 0).cpu().numpy()
    if empty.any():  # fill the gutters so that texture lookups near seams do not pick up black
        u8 = cv2.inpaint(u8, empty.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return v[vmap], fi, uv, u8[::-1]  # rasterizer row 0 = v 0 -> image rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image', help='RGBA cut-out (cutout.py)')
    ap.add_argument('--out', required=True, help='folder for textured.obj / .mtl / .jpg')
    ap.add_argument('--repo', required=True, help='sam-3d-objects checkout with checkpoints/hf/pipeline.yaml')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--faces', type=int, default=150000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rgba = np.asarray(Image.open(a.image).convert('RGBA'))
    repo = Path(a.repo).resolve()
    sys.path[:0] = [str(repo), str(repo / 'notebook')]
    os.environ.setdefault('LIDRA_SKIP_INIT', '1')
    cwd = os.getcwd()
    os.chdir(repo)
    from inference import Inference
    model = Inference(str(repo / 'checkpoints' / 'hf' / 'pipeline.yaml'), compile=False)
    os.chdir(cwd)
    t0 = time.time()
    res = model(rgba[..., :3].copy(), rgba[..., 3] > 127, seed=a.seed)
    sec = time.time() - t0

    glb = res['glb']
    s = res['scale'].detach().float().cpu().numpy().reshape(-1, 3)[0]
    q = res['rotation'].detach().float().cpu().numpy().reshape(-1)
    t = res['translation'].detach().float().cpu().numpy().reshape(-1)
    v = ((np.asarray(glb.vertices, np.float64) @ M_GLB.T * s) @ quat_to_R(q) + t) * np.array([-1., -1., 1.])  # OpenCV camera
    c = 0.5 * (v.min(0) + v.max(0))
    v = ((v - c) @ look_at(c).T) * np.array([1., -1., -1.])  # camera through the centre -> x right, y up, +z to the camera
    v = (v - 0.5 * (v.min(0) + v.max(0))) * (1.9 / np.ptp(v, 0).max())
    m = trimesh.Trimesh(v, np.asarray(glb.faces), vertex_colors=np.asarray(glb.visual.vertex_colors)[:, :3])
    parts = m.split(only_watertight=False)
    m = max(parts, key=lambda p: len(p.faces))
    print(f'[sam3d] {len(parts)} pieces, kept the largest ({len(m.faces)} faces)', flush=True)

    import open3d as o3d
    om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
    om.vertex_colors = o3d.utility.Vector3dVector(np.asarray(m.visual.vertex_colors)[:, :3] / 255.)
    if len(m.faces) > a.faces:
        om = om.simplify_quadric_decimation(a.faces)
    om.remove_unreferenced_vertices()
    col = (np.asarray(om.vertex_colors) * 255).round().astype(np.uint8)
    vv, ff, uv, tex = bake(np.asarray(om.vertices), np.asarray(om.triangles), col)
    Image.fromarray(tex).save(out / 'textured.jpg', quality=95)
    with open(out / 'textured.obj', 'w') as fo:
        fo.write('mtllib textured.mtl\nusemtl material_0\n')
        fo.write(''.join(f'v {x:.6f} {y:.6f} {z:.6f}\n' for x, y, z in vv))
        fo.write(''.join(f'vt {x:.6f} {y:.6f}\n' for x, y in uv))
        fo.write(''.join(f'f {i}/{i} {j}/{j} {k}/{k}\n' for i, j, k in ff + 1))
    (out / 'textured.mtl').write_text('newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd textured.jpg\n')
    (out / 'sam3d.json').write_text(json.dumps(dict(seed=a.seed, seconds=round(sec, 1), faces=int(len(ff))), indent=1) + '\n')
    print(f'[sam3d] {len(ff)} faces in {sec:.0f} s -> {out}/textured.obj', flush=True)


if __name__ == '__main__':
    main()
