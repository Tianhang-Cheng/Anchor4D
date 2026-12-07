#!/usr/bin/env python3
"""Render the clips written by export.py: RGBA videos from static cameras (Blender Cycles), as in Anchor4D-Train.
Same Python / Blender as export.py; needs an NVIDIA GPU for reasonable speed (OptiX, else CUDA, else CPU).

  python train/preprocess/render.py --root data/my4d [--views 2] [--workers 4] [--gpus 0,1,2,3]

Per clip and view (the asset is imported again, the take replayed on the exported frames, the scene normalized like
the exported mesh):
- camera: one static camera per view, field of view 10-70 deg, the union of all frames filling 85-95 % of the image.
  view_000 looks at the front (yaw within +-35 deg of --front-yaw-deg; a <asset stem>.front.json next to the asset,
  {"front_yaw_deg": ...}, overrides it), view_001 at a side (+-25 deg around front +-90 deg), elevation 0-25 deg, no
  roll. Inside those ranges the orientation maximises the mean on-screen area of the per-frame bounding boxes, then
  distance and look-at point are solved so that no frame is cut (common.best_orientation / solve_radius).
- light: key + fill (+ rim 35 % of the time) point lights placed relative to the camera, plus a white world.
- Cycles: 1024 x 1024, 32 samples, 1 diffuse / glossy bounce, box filter, OptiX (or OpenImageDenoise) denoising,
  Filmic, transparent film -> WebP quality 95.
- rejected (meta.json "rejected": true + reasons, renders kept): the object's largest frame is under
  --min-frame-extent-ratio of the clip's on-screen footprint (it flies across a large region and ends up tiny), or
  the silhouette covers less than --min-alpha-coverage of the image on average (invisible geometry).
Output per clip: <view>/frames/0000.webp ... and <view>/camera.json (camera_angle_x, transform_matrix: camera-to-world
in the clip's normalized Blender z-up space, the space of mesh.npz), plus meta.json["views"].
"""
import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from common import (SEED, AssetSkip, best_orientation, camera_basis, extreme_subsample, hash_seed, prepare_source,  # noqa: E402
                    sample_view_fov, solve_radius, worker_argv, write_json)


def add_render_args(ap):
    ap.add_argument('--views', type=int, default=2)
    ap.add_argument('--resolution', type=int, default=1024)
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--fill-range', type=float, nargs=2, default=(0.85, 0.95))
    ap.add_argument('--front-yaw-deg', type=float, default=-90.0, help='front of the assets (-90: glTF +z front)')
    ap.add_argument('--min-frame-extent-ratio', type=float, default=0.2)
    ap.add_argument('--min-alpha-coverage', type=float, default=0.02)
    ap.add_argument('--seed', type=int, default=SEED)


# ================================================================================================ worker (bpy)
def configure_cycles(bpy, a):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    c = scene.cycles
    c.samples = a.samples
    c.filter_type, c.filter_width = 'BOX', 1.0
    c.diffuse_bounces = c.glossy_bounces = 1
    c.transparent_max_bounces, c.transmission_bounces = 32, 3
    prefs = bpy.context.preferences.addons['cycles'].preferences
    device = 'NONE'
    for kind in ('OPTIX', 'CUDA'):
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            device = kind
            break
    c.device = 'GPU' if device != 'NONE' else 'CPU'
    c.use_denoising = True
    c.denoiser = 'OPTIX' if device == 'OPTIX' else 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, 'denoising_use_gpu'):
        c.denoising_use_gpu = True
    r = scene.render
    r.use_persistent_data = True
    r.resolution_x = r.resolution_y = a.resolution
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.quality = 'WEBP', 'RGBA', 95
    r.film_transparent = True
    scene.view_settings.view_transform = 'Filmic'
    print(f'[render] Cycles on {c.device} ({device}), denoiser {c.denoiser}', flush=True)
    data = bpy.data.cameras.new('A4D_Camera')
    data.sensor_width = data.sensor_height = 32
    cam = bpy.data.objects.new('A4D_Camera', data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def place_camera(bpy, cam, view):
    from mathutils import Quaternion, Vector
    d = Vector((math.cos(view['yaw']) * math.cos(view['pitch']), math.sin(view['yaw']) * math.cos(view['pitch']),
                math.sin(view['pitch'])))
    cam.location = Vector(view['look_at']) + d * view['radius']
    q = (-d).to_track_quat('-Z', 'Y')
    if view['roll']:
        q = q @ Quaternion((0.0, 0.0, 1.0), view['roll'])
    cam.rotation_euler = q.to_euler()
    cam.data.lens = 16 / math.tan(view['fov'] / 2)
    bpy.context.view_layer.update()
    return np.array(cam.matrix_world, np.float64)


def setup_lighting(bpy, rng, camera_dir):
    """Key light 20-60 deg off the camera axis and 15-50 deg up, fill on the other side, sometimes a weak rim light
    behind, and a white world at 0.3-0.7 (front-lit, like real footage)."""
    for obj in [o for o in bpy.data.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new('World')
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    cam = camera_dir / np.linalg.norm(camera_dir)
    right = np.cross([0., 0., 1.], cam)
    right /= max(np.linalg.norm(right), 1e-6)
    up = np.cross(cam, right)

    def direction(az, el):
        d = math.cos(el) * (math.cos(az) * cam + math.sin(az) * right) + math.sin(el) * up
        return d / np.linalg.norm(d)

    side = 1.0 if rng.random() < 0.5 else -1.0
    specs = [('key', direction(side * math.radians(rng.uniform(20, 60)), math.radians(rng.uniform(15, 50))), rng.uniform(1.0, 1.6)),
             ('fill', direction(-side * math.radians(rng.uniform(30, 70)), math.radians(rng.uniform(0, 30))), rng.uniform(0.25, 0.6))]
    if rng.random() < 0.35:
        specs.append(('rim', direction(math.radians(rng.uniform(120, 240)), math.radians(rng.uniform(20, 60))), rng.uniform(0.2, 0.6)))
    for name, d, strength in specs:
        dist = float(rng.uniform(4.0, 8.0))
        data = bpy.data.lights.new(f'A4D_Light_{name}', type='POINT')
        data.energy = float(strength) * dist ** 2 * 31.4
        data.shadow_soft_size = float(rng.uniform(0.3, 1.0))
        light = bpy.data.objects.new(f'A4D_Light_{name}', data)
        scene.collection.objects.link(light)
        light.location = tuple(float(v) for v in d * dist)
    bg = nodes.new('ShaderNodeBackground')
    bg.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs['Strength'].default_value = float(rng.uniform(0.3, 0.7))
    links.new(bg.outputs['Background'], nodes.new('ShaderNodeOutputWorld').inputs['Surface'])


def alpha_coverage(bpy, path):
    image = bpy.data.images.load(str(path))
    try:
        w, h = image.size
        px = np.empty(w * h * 4, np.float32)
        image.pixels.foreach_get(px)
        return float((px[3::4] > 0.5).mean())
    finally:
        bpy.data.images.remove(image)


def render_clip(bpy, scene, a, cam, clip, meta, front_yaw):
    root = scene.normalize(meta['normalization']['center'], meta['normalization']['scale'])
    try:
        v = np.load(clip / 'mesh.npz')['vertices'].astype(np.float64)
        lo, hi = v.min(1), v.max(1)
        corners = np.stack([np.stack([np.where([i & 1, i & 2, i & 4], lo[t], hi[t]) for i in range(8)]) for t in range(len(v))])
        prng = np.random.default_rng(hash_seed(a.seed, meta['asset_id'], meta['clip_id'], 'camera_points'))
        points = np.concatenate([extreme_subsample(f, prng, 50_000) for f in v])
        views, rejected, dirs = [], [], []
        for k in range(a.views):
            rng = np.random.default_rng(hash_seed(a.seed, meta['asset_id'], meta['clip_id'], k))
            view = sample_view_fov(rng, a.fill_range)
            front = math.radians(front_yaw)
            if k == 0:
                s = math.radians(35)
                windows = [(front - s, front + s)]
            else:
                s = math.radians(25)
                windows = [(front + math.pi / 2 - s, front + math.pi / 2 + s), (front - math.pi / 2 - s, front - math.pi / 2 + s)]
            view.update(best_orientation(corners, view['fov'], view['fill_target'], rng, exclude=dirs, yaw_windows=windows))
            dirs.append(view.pop('direction'))
            role = 'front' if k == 0 else 'side'
            if view['frame_extent_ratio_max'] < a.min_frame_extent_ratio:
                rejected.append(f'object too small on screen in the {role} view: largest frame is '
                                f'{view["frame_extent_ratio_max"]:.3f} of the clip footprint')
                break
            view['radius'], view['look_at'] = solve_radius(points, view['yaw'], view['pitch'], view['fov'],
                                                           view['fill_target'], roll=view['roll'])
            setup_lighting(bpy, rng, np.array(dirs[-1]))
            c2w = place_camera(bpy, cam, view)
            _, x_ref, y_ref = camera_basis(view['yaw'], view['pitch'], view['roll'])
            if np.abs(c2w[:3, 0] - x_ref).max() > 1e-3 or np.abs(c2w[:3, 1] - y_ref).max() > 1e-3:
                raise RuntimeError('Blender camera basis differs from the solver')
            vdir = clip / f'view_{k:03d}'
            if vdir.exists():
                shutil.rmtree(vdir)
            (vdir / 'frames').mkdir(parents=True)
            cover = []
            for i, f in enumerate(meta['source_frames']):
                scene.set_frame(f)
                path = vdir / 'frames' / f'{i:04d}.webp'
                bpy.context.scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                cover.append(alpha_coverage(bpy, path))
            write_json(vdir / 'camera.json', dict(camera_angle_x=view['fov'], transform_matrix=c2w.tolist()))
            views.append(dict(view_id=vdir.name, role=role, alpha_coverage_mean=float(np.mean(cover)),
                              **{key: view[key] for key in ('fov', 'fill_target', 'yaw', 'pitch', 'roll', 'radius', 'look_at',
                                                            'area_score', 'frame_extent_ratio_max', 'frame_extent_ratio_min')}))
            if np.mean(cover) < a.min_alpha_coverage:
                rejected.append(f'object nearly invisible in the {role} view: silhouette covers {np.mean(cover):.4f} of the image')
                break
        return views, rejected
    finally:
        scene.denormalize(root)


def run_worker(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', nargs='+', required=True, help='clip folders of one asset')
    add_render_args(ap)
    a = ap.parse_args(argv)
    import bpy
    import scene
    clips = [Path(c) for c in a.clips]
    metas = [json.loads((c / 'meta.json').read_text()) for c in clips]
    source = Path(metas[0]['source'])
    front_yaw = a.front_yaw_deg
    sidecar = source.with_name(source.stem + '.front.json')
    if sidecar.exists():
        front_yaw = float(json.loads(sidecar.read_text())['front_yaw_deg'])
    work = Path(tempfile.mkdtemp(prefix='a4d_render_'))
    try:
        mesh, tex_dirs = prepare_source(source, work)
        scene.import_asset(mesh, tex_dirs)
        takes, _ = scene.discover_takes(metas[0]['discovery_window'])
        base = scene._snapshot()
        scene.restrict_render_to_exported()
        cam = configure_cycles(bpy, a)
        for clip, meta in sorted(zip(clips, metas), key=lambda x: x[1]['take_index']):
            try:
                take = takes[meta['take_index']]
                if take['name'] != meta['take_name']:
                    raise RuntimeError(f'take {meta["take_index"]} is {take["name"]!r} now, meta.json says {meta["take_name"]!r}')
                scene._restore(base)
                scene.activate(take)
                views, rejected = render_clip(bpy, scene, a, cam, clip, meta, front_yaw)
                meta['views'] = views
                meta['rejected'] = bool(rejected)
                meta['rejection_reasons'] = rejected
                meta.pop('render_error', None)
                print(f'{"REJECTED" if rejected else "RENDERED"} {meta["name"]} {rejected[:1]}', flush=True)
            except (AssetSkip, Exception) as e:  # noqa: BLE001
                meta['render_error'] = repr(e)
                print(f'FAILED {meta["name"]}: {traceback.format_exc()}', flush=True)
            write_json(clip / 'meta.json', meta)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ================================================================================================ driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True, help='--out of export.py')
    ap.add_argument('--workers', type=int, default=1, help='Blender processes at a time (spread over --gpus)')
    ap.add_argument('--gpus', default=None, help='comma-separated GPU ids for the workers (default: all visible)')
    ap.add_argument('--timeout', type=int, default=7200, help='seconds per asset')
    ap.add_argument('--blender', default=None, help='Blender binary for the workers (default: this Python with bpy)')
    ap.add_argument('--overwrite', action='store_true', help='render clips that already have views again')
    add_render_args(ap)
    a = ap.parse_args()
    by_asset = {}
    for m in sorted((a.root / 'clips').glob('*/meta.json')):
        meta = json.loads(m.read_text())
        if meta.get('duplicate_of') or (('views' in meta) and not a.overwrite):
            continue
        by_asset.setdefault(meta['asset_id'], []).append(m.parent)
    print(f'{sum(map(len, by_asset.values()))} clips of {len(by_asset)} assets to render', flush=True)
    passthrough = ['--views', str(a.views), '--resolution', str(a.resolution), '--samples', str(a.samples),
                   '--fill-range', *map(str, a.fill_range), '--front-yaw-deg', str(a.front_yaw_deg),
                   '--min-frame-extent-ratio', str(a.min_frame_extent_ratio), '--min-alpha-coverage', str(a.min_alpha_coverage),
                   '--seed', str(a.seed)]
    slots = queue.Queue()
    gpus = a.gpus.split(',') if a.gpus else [None]
    for k in range(a.workers):
        slots.put(gpus[k % len(gpus)])
    log_dir = a.root / 'logs'
    log_dir.mkdir(exist_ok=True)
    done, t0 = [0], time.time()
    items = sorted(by_asset.items())

    def one(job):
        asset, clips = job
        gpu = slots.get()
        env = dict(os.environ)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = gpu
        args = ['--clips', *map(str, clips)] + passthrough
        cmd = ([a.blender, '-b', '--python-exit-code', '1', '-P', __file__, '--'] if a.blender else [sys.executable, __file__, '--worker']) + args
        with open(log_dir / f'render_{asset}.log', 'w') as log:
            try:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout, env=env)
            except subprocess.TimeoutExpired:
                print(f'timeout: {asset}', flush=True)
        slots.put(gpu)
        done[0] += 1
        print(f'[{done[0]}/{len(items)}] {asset} ({time.time() - t0:.0f} s)', flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))


if __name__ == '__main__':
    if '--worker' in sys.argv or '--' in sys.argv:
        run_worker([x for x in worker_argv(sys.argv) if x != '--worker'])
    else:
        main()
