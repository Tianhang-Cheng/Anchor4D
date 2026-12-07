#!/usr/bin/env python3
"""Refine the coarse shape with Hi3D v1.0 (https://github.com/hi3d-official/Hi3Dv1.0), conditioned on the cut-out;
run in the Hi3D environment.

    python scripts/text_to_4d/refine.py work/cat/mesh/input_rgba.png work/cat/mesh/coarse.glb \
        --out work/cat/mesh/refined.glb --checkpoint checkpoints/Hi3Dv1.0
"""
import argparse

import trimesh
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image')
    ap.add_argument('coarse')
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--resolution', type=int, default=1024, choices=[512, 1024, 1536])
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    from sparc3d import Sparc3DPipeline
    pipe = Sparc3DPipeline.from_pretrained(a.checkpoint).to('cuda')
    m = trimesh.load(a.coarse, force='mesh', process=False)
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)   # drop UVs / normals and weld: seams break the voxelisation
    res = pipe(Image.open(a.image).convert('RGBA'), m, resolution=a.resolution, num_inference_steps=a.steps, seed=a.seed)
    res.mesh.export(a.out)
    print(f'[refine] {len(res.mesh.faces)} faces -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
