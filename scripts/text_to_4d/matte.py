#!/usr/bin/env python3
"""Video frames on a white background -> RGBA frames for scripts/infer.py.

    python scripts/text_to_4d/matte.py --frames work/fan/video --out work/fan/frames [--count 64] [--masks mask_dir]

Alpha: pixels darker than white by more than --threshold in any channel, closed, holes filled, blobs smaller than
200 pixels removed (the videos are generated on pure white). For white or very light objects pass --masks: one mask
per video frame (matched in sorted order, white = object), e.g. from scripts/realvideo/matte_birefnet.py.
With --mesh and --camera, reports the share of frame-0 mesh vertices that project inside the frame-0 alpha (close
to 1 when the video starts from the render of that mesh).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd


def white_alpha(rgb, threshold=20, min_blob=200):
    m = (255 - rgb.astype(np.int16)).max(-1) > threshold
    m = nd.binary_fill_holes(nd.binary_closing(m, iterations=2))
    lab, n = nd.label(m)
    if n:
        sizes = nd.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.where(sizes > min_blob)[0])
    return m


def frame0_hit(mesh, camera, alpha):
    """share of mesh vertices projecting inside the alpha (NeRF-synthetic camera, square image)."""
    import trimesh
    v = np.asarray(trimesh.load(mesh, process=False).vertices, np.float64)
    cam = json.loads(Path(camera).read_text())
    c2w = np.asarray(cam['transform_matrix'], np.float64)
    q = (v - c2w[:3, 3]) @ c2w[:3, :3]              # camera coordinates, OpenGL axes
    S = alpha.shape[0]
    f = S / 2 / math.tan(cam['camera_angle_x'] / 2)
    u = f * q[:, 0] / -q[:, 2] + S / 2
    w = -f * q[:, 1] / -q[:, 2] + S / 2
    return float(alpha[np.clip(w.astype(int), 0, S - 1), np.clip(u.astype(int), 0, S - 1)].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True, help='folder of RGB frames (png / jpg, sorted by name)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, default=0, help='first frame used')
    ap.add_argument('--count', type=int, default=64, help='number of frames used (>= 16)')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--size', type=int, default=512, help='output resolution (square)')
    ap.add_argument('--threshold', type=int, default=20)
    ap.add_argument('--masks', default=None, help='folder of masks, one per video frame (matched in sorted order)')
    ap.add_argument('--mesh', default=None)
    ap.add_argument('--camera', default=None)
    a = ap.parse_args()
    src = sorted(p for p in Path(a.frames).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'))
    masks = sorted(p for p in Path(a.masks).iterdir() if p.suffix.lower() == '.png') if a.masks else None
    if masks is not None and len(masks) != len(src):
        raise SystemExit(f'{len(masks)} masks for {len(src)} frames')
    pick = list(range(len(src)))[a.start::a.stride][:a.count]
    src = [src[i] for i in pick]
    if len(src) < max(16, a.count):
        raise SystemExit(f'need {a.count} frames, found {len(src)}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(src):
        img = Image.open(p).convert('RGB')
        if img.width != img.height:
            raise SystemExit(f'{p}: frames must be square')
        rgb = np.asarray(img)
        if a.masks:
            m = np.asarray(Image.open(masks[pick[i]]).convert('L').resize(img.size, Image.Resampling.BILINEAR)) > 127
        else:
            m = white_alpha(rgb, a.threshold)
        rgba = np.dstack([rgb, m.astype(np.uint8) * 255])
        Image.fromarray(rgba, 'RGBA').resize((a.size, a.size), Image.Resampling.LANCZOS).save(out / f'{i:04d}.png')
    msg = f'[matte] {len(src)} frames -> {out}'
    if a.mesh and a.camera:
        alpha = np.asarray(Image.open(out / '0000.png'))[..., 3] > 127
        msg += f'; frame-0 vertices inside the alpha: {frame0_hit(a.mesh, a.camera, alpha):.3f}'
    print(msg, flush=True)


if __name__ == '__main__':
    main()
