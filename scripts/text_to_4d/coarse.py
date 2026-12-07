#!/usr/bin/env python3
"""Coarse shape from the cut-out with Hunyuan3D-2 (https://github.com/Tencent-Hunyuan/Hunyuan3D-2, model
tencent/Hunyuan3D-2, hunyuan3d-dit-v2-0); run in its environment.

    python scripts/text_to_4d/coarse.py work/cat/mesh/input_rgba.png --out work/cat/mesh/coarse.glb [--seed 0]
"""
import argparse

import torch
from PIL import Image
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0, help='other seeds give other shapes')
    a = ap.parse_args()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2', subfolder='hunyuan3d-dit-v2-0')
    mesh = pipe(image=Image.open(a.image), num_inference_steps=50, octree_resolution=380,
                generator=torch.manual_seed(a.seed), output_type='trimesh')[0]
    mesh.export(a.out)
    print(f'[coarse] {len(mesh.vertices)} vertices -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
