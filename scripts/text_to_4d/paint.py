#!/usr/bin/env python3
"""Texture the refined mesh from the cut-out with Hunyuan3D-2.1 Paint (https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1,
folder hy3dpaint, with its checkpoints and RealESRGAN_x4plus.pth); run in its environment.

    python scripts/text_to_4d/paint.py work/cat/mesh/input_rgba.png work/cat/mesh/refined.glb \
        --out work/cat/mesh/textured --hy3dpaint third_party/Hunyuan3D-2.1/hy3dpaint [--seed 0]
Writes <out>/textured.{obj,mtl,jpg} (the mesh is first decimated to 200K faces; no remeshing).
"""
import argparse
import inspect
import os
import sys
import textwrap
import types
from pathlib import Path

import pymeshlab
import trimesh


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image')
    ap.add_argument('mesh')
    ap.add_argument('--out', required=True)
    ap.add_argument('--hy3dpaint', required=True, help='the hy3dpaint folder of Hunyuan3D-2.1')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--faces', type=int, default=200000)
    a = ap.parse_args()
    out, image, root = Path(a.out).resolve(), str(Path(a.image).resolve()), str(Path(a.hy3dpaint).resolve())
    out.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(a.mesh, force='mesh', process=False)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(m.vertices, m.faces))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=a.faces, preservenormal=True, qualitythr=0.5)
    d = ms.current_mesh()
    trimesh.Trimesh(d.vertex_matrix(), d.face_matrix()).export(out / 'mesh_decimated.obj')

    sys.modules.setdefault('bpy', types.ModuleType('bpy'))   # imported by the pipeline, only used for remeshing
    sys.path.insert(0, root)
    from utils.torchvision_fix import apply_fix
    apply_fix()
    import textureGenPipeline as T
    import utils.multiview_utils as MU
    # the pipeline fixes the multiview diffusion seed to 0; make it --seed
    src = textwrap.dedent(inspect.getsource(MU.multiviewDiffusionNet.forward_one))
    src = src.replace('seed_everything(0)', f'seed_everything({a.seed})').replace('manual_seed(0)', f'manual_seed({a.seed})')
    ns = {}
    exec(compile(src, MU.__file__, 'exec'), MU.__dict__, ns)
    MU.multiviewDiffusionNet.forward_one = ns['forward_one']
    os.chdir(os.path.dirname(root))
    cfg = T.Hunyuan3DPaintConfig(8, 768)
    cfg.realesrgan_ckpt_path = os.path.join(root, 'ckpt', 'RealESRGAN_x4plus.pth')
    pipe = T.Hunyuan3DPaintPipeline(cfg)
    pipe(mesh_path=str(out / 'mesh_decimated.obj'), image_path=image, output_mesh_path=str(out / 'textured.obj'),
         use_remesh=False, save_glb=False)
    print(f'[paint] -> {out}/textured.obj', flush=True)


if __name__ == '__main__':
    main()
