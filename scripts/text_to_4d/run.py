#!/usr/bin/env python3
"""Text / image / 3D asset + text -> 4D: a video model (MiniMax-H3) makes the driving video from a render of the
mesh, then Anchor4D animates the mesh with it. Each stage runs in the environment of the project it calls.

    # 3D asset + text
    python scripts/text_to_4d/run.py --asset fan.glb --describe "A white ceiling fan with four wooden blades." \
        --action "The fan blades slowly spin." --out work/fan --config my_config.json
    # image + text: the photo is turned into a textured mesh first
    python scripts/text_to_4d/run.py --image cat.jpg --describe "..." --action "..." --out work/cat --config my_config.json
    # text: a text-to-video clip gives the first image, then as image + text
    python scripts/text_to_4d/run.py --text "A corgi standing on a white background, ..." --describe "..." \
        --action "The dog wags its tail." --out work/corgi --config my_config.json

Stages (rerun a range with --from / --to; outputs of earlier stages are reused):
  t2v      (text)   H3 text -> video; its first frame is the image          -> <out>/t2v/
  cutout   (image)  BiRefNet cut-out of the image                           -> <out>/mesh/input_rgba.png
  coarse   (image)  Hunyuan3D-2 shape                                       -> <out>/mesh/coarse.glb
  refine   (image)  Hi3D v1.0 refinement                                    -> <out>/mesh/refined.glb
  paint    (image)  Hunyuan3D-2.1 Paint texture                             -> <out>/mesh/textured/textured.obj
  sam3d    (image, --mesh sam3d instead of coarse/refine/paint) SAM 3D Objects -> <out>/mesh/textured/textured.obj
  render   all      weld, decimate, render frame 0 from the front camera    -> <out>/asset/
  video    all      H3 first frame + text -> driving video                  -> <out>/video/
  masks    (--masks birefnet) BiRefNet masks of the video frames         -> <out>/video_masks/
  matte    all      RGBA frames (white background or the masks)            -> <out>/frames/
  animate  all      scripts/infer.py                                        -> <out>/gen/animation.npz
"""
import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STAGES = ['t2v', 'cutout', 'sam3d', 'coarse', 'refine', 'paint', 'render', 'video', 'masks', 'matte', 'animate']
sys.path.insert(0, str(HERE))
from h3 import full_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--asset', help='3D asset (obj with mtl / textures, glb, ...)')
    src.add_argument('--image', help='photo or drawing of the object')
    src.add_argument('--text', help='text-to-video prompt whose first frame shows the object (on white)')
    ap.add_argument('--describe', default='', help='one or two sentences describing the object (video prompt)')
    ap.add_argument('--action', default='', help='what happens in the video (video prompt)')
    ap.add_argument('--keep', default='', help='optional sentence on framing, e.g. "It stays fully in frame."')
    ap.add_argument('--prompt', default=None, help='full video prompt (instead of --describe / --action / --keep)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', required=True, help='json with the python of each environment and model paths')
    ap.add_argument('--seed', type=int, default=42, help='video seed')
    ap.add_argument('--length', type=int, default=73, help='video frames (4k + 1); 141 for 128 used frames')
    ap.add_argument('--count', type=int, default=64, help='frames given to Anchor4D (from frame 0)')
    ap.add_argument('--stride', type=int, default=1, help='use every n-th video frame')
    ap.add_argument('--t2v-seed', type=int, default=42)
    ap.add_argument('--mesh', choices=['hunyuan', 'sam3d'], default='hunyuan',
                    help='image -> mesh: Hunyuan3D-2 + Hi3D + Hunyuan3D-2.1 Paint (default, used for all examples), '
                         'or SAM 3D Objects (one environment, faster, blurrier texture)')
    ap.add_argument('--shape-seed', type=int, default=None,
                    help='seed of the shape model (another seed, another shape; default 42 for sam3d, 0 for hunyuan)')
    ap.add_argument('--paint-seed', type=int, default=0, help='Hunyuan3D-2.1 Paint seed')
    ap.add_argument('--az', type=float, default=0.0, help='camera azimuth (deg); 0 = the front of the image / asset')
    ap.add_argument('--elev', type=float, default=8.0)
    ap.add_argument('--dist', type=float, default=1.75)
    ap.add_argument('--faces', type=int, default=20000)
    ap.add_argument('--flat', action='store_true', help='flat shading in the render (low-poly / CAD)')
    ap.add_argument('--masks', choices=['white', 'birefnet'], default='white',
                    help='alpha of the video frames; birefnet for white or very light objects')
    ap.add_argument('--anchor4d-seed', type=int, default=None, help='seed of scripts/infer.py (default: its own)')
    ap.add_argument('--from', dest='first', default=None, choices=STAGES)
    ap.add_argument('--to', dest='last', default='animate', choices=STAGES)
    a = ap.parse_args()
    c = json.loads(Path(a.config).read_text())
    py = c['python']
    aa = py.get('anchor4d', sys.executable)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    url = c.get('comfyui_url', 'http://127.0.0.1:8188')
    prompt = a.prompt or full_prompt(a.describe, a.action, a.keep)
    if not prompt.strip():
        raise SystemExit('give --prompt or --describe / --action')

    m = out / 'mesh'
    shape_seed = a.shape_seed if a.shape_seed is not None else (0 if a.mesh == 'hunyuan' else 42)
    asset = a.asset and str(Path(a.asset).resolve())
    image = a.image and str(Path(a.image).resolve())
    if a.text:
        image = str(out / 't2v' / '0000.png')
    if not a.asset:
        asset = str(m / 'textured' / 'textured.obj')
    h3 = [aa, str(HERE / 'h3.py'), '--url', url]
    cmds = {
        't2v': h3 + ['--prompt', a.text or '', '--out', str(out / 't2v'), '--seed', str(a.t2v_seed)],
        'cutout': [py.get('matting', ''), str(HERE / 'cutout.py'), image or '', '--out', str(m / 'input_rgba.png')],
        'sam3d': [py.get('sam3d', ''), str(HERE / 'sam3d.py'), str(m / 'input_rgba.png'), '--out', str(m / 'textured'),
                  '--repo', c.get('sam3d_repo', ''), '--seed', str(shape_seed)],
        'coarse': [py.get('hunyuan3d2', ''), str(HERE / 'coarse.py'), str(m / 'input_rgba.png'), '--out', str(m / 'coarse.glb'),
                   '--seed', str(shape_seed)],
        'refine': [py.get('hi3d', ''), str(HERE / 'refine.py'), str(m / 'input_rgba.png'), str(m / 'coarse.glb'),
                   '--out', str(m / 'refined.glb'), '--checkpoint', c.get('hi3d_checkpoint', '')],
        'paint': [py.get('hunyuan3d21', ''), str(HERE / 'paint.py'), str(m / 'input_rgba.png'), str(m / 'refined.glb'),
                  '--out', str(m / 'textured'), '--hy3dpaint', c.get('hy3dpaint', ''), '--seed', str(a.paint_seed)],
        'render': [py.get('blender', aa), str(HERE / 'render_asset.py'), '--asset', asset, '--out', str(out / 'asset'),
                   '--az', str(a.az), '--elev', str(a.elev), '--dist', str(a.dist), '--faces', str(a.faces)]
                  + (['--flat'] if a.flat else []),
        'video': h3 + ['--prompt', prompt, '--image', str(out / 'asset' / 'first_frame.png'), '--out', str(out / 'video'),
                       '--seed', str(a.seed), '--length', str(a.length)],
        'masks': [py.get('matting', ''), str(ROOT / 'scripts' / 'realvideo' / 'matte_birefnet.py'),
                  str(out / 'video' / '%04d.png'), '--out', str(out / 'video_masks')],
        'matte': [aa, str(HERE / 'matte.py'), '--frames', str(out / 'video'), '--out', str(out / 'frames'),
                  '--count', str(a.count), '--stride', str(a.stride), '--mesh', str(out / 'asset' / 'mesh.obj'),
                  '--camera', str(out / 'asset' / 'camera.json')]
                 + (['--masks', str(out / 'video_masks')] if a.masks == 'birefnet' else []),
        'animate': [aa, str(ROOT / 'scripts' / 'infer.py'), '--mesh', str(out / 'asset' / 'mesh.obj'),
                    '--frames', str(out / 'frames'), '--camera', str(out / 'asset' / 'camera.json'), '--out', str(out / 'gen'),
                    '--weights', c.get('anchor4d_weights', 'checkpoints/anchor4d'), '--wan', c.get('wan', 'checkpoints/Wan2.2-TI2V-5B')]
                   + (['--seed', str(a.anchor4d_seed)] if a.anchor4d_seed is not None else []),
    }
    to_mesh = ['cutout'] + (['coarse', 'refine', 'paint'] if a.mesh == 'hunyuan' else ['sam3d'])
    route = (['t2v'] if a.text else []) + (to_mesh if not a.asset else []) \
        + ['render', 'video'] + (['masks'] if a.masks == 'birefnet' else []) + ['matte', 'animate']
    first = a.first or route[0]
    lo, hi = STAGES.index(first), STAGES.index(a.last)
    todo = [s for s in route if lo <= STAGES.index(s) <= hi]
    for s in todo:
        if not cmds[s][0]:
            key = {'coarse': 'hunyuan3d2', 'refine': 'hi3d', 'paint': 'hunyuan3d21', 'cutout': 'matting', 'masks': 'matting'}.get(s, s)
            raise SystemExit(f'[run] stage {s}: set python.{key} in {a.config} (see README.md, Setup)')
    (out / 'logs').mkdir(exist_ok=True)
    (out / 'run.json').write_text(json.dumps(dict(args=vars(a), prompt=prompt), indent=1) + '\n')
    times = {}
    for s in todo:
        t0 = time.time()
        print(f'[run] {s}', flush=True)
        with open(out / 'logs' / f'{s}.log', 'w') as log:
            log.write('$ ' + shlex.join(cmds[s]) + '\n')
            log.flush()
            code = subprocess.call(cmds[s], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        times[s] = round(time.time() - t0, 1)
        if code:
            raise SystemExit(f'[run] {s} failed (exit {code}), see {out}/logs/{s}.log')
        print(f'[run] {s} done in {times[s]} s', flush=True)
    (out / 'logs' / 'times.json').write_text(json.dumps(times, indent=1) + '\n')


if __name__ == '__main__':
    main()
