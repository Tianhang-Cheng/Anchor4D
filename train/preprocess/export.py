#!/usr/bin/env python3
"""Animated assets (.glb / .gltf / .fbx / .dae, or TexVerse-style .zip) -> fixed-topology mesh clips, the first step of
building training data like Anchor4D-Train. Run it with a Python that has the `bpy` module (pip install bpy==4.2.0,
Python 3.11), or give --blender to use a Blender 4.x binary for the per-asset workers.

  python train/preprocess/export.py --assets data/raw/objaverse_xl --out data/my4d \
      --black-list train/preprocess/black_list/objaverse_xl.tsv [--frames 64 --fill-frames 32] [--workers 16]

Per asset (one Blender process each, killed after --timeout s):
- skipped: ids (file stems) in a --black-list file; unsupported formats, ASCII FBX; takes longer than 100,000 frames
  (corrupt key times); more than --max-faces triangles.
- takes: every animation take (active actions, NLA strips, unassigned actions grouped by take name); takes that repeat
  an earlier take's motion are dropped (scene.discover_takes).
- windows: non-overlapping windows of --frames native frames per take (no resampling; the remainder is dropped). At
  most --per-take windows per take and --per-asset per asset, round-robin over the takes, spread evenly over a take;
  a window lost to a filter is replaced by another window of the same take.
- --fill-frames F: also F-frame windows where the long windows leave nothing: takes shorter than --frames (or whose
  long windows were all filtered out) get ordinary F-frame windows (same caps, counted separately), and a take with
  long clips whose remainder is at least F frames gets the F-frame window right after its last long window. Our data:
  --frames 64 --fill-frames 32.
- per window: the evaluated world-space mesh of every renderable object at each frame; skipped if the vertex count
  changes or more than 5 % of frame 0's triangles change (quads re-triangulated by the deformation flip a few
  diagonals; faces are taken from frame 0). Normalized by the window's union bounding box (half extent 0.5), stored as
  float16, then welded (vertices equal in every frame merged). Rejected if static: motion_score < --min-motion
  (common.motion_score).
Output: <out>/clips/<asset>_<take>_w<k>/mesh.npz (vertices [T, V, 3] float16, faces [F, 3] int32, Blender z-up
normalized space) + meta.json (source, take, frames, normalization, split by asset-id hash: 2 % eval);
<out>/status/<asset>.json per asset (clips written, skipped takes / windows and why). Finished assets are skipped
when run again. Next: render.py (videos + cameras), dedup.py, build_lists.py.
"""
import argparse
import json
import math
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

from common import (HALF_EXTENT, AssetSkip, default_workers, face_change_fraction, find_assets, load_black_list,  # noqa: E402
                    motion_score, prepare_source, safe_name, spread_order, split_for_asset, weld, window_quota,
                    worker_argv, write_json)


def add_clip_args(ap):
    ap.add_argument('--frames', type=int, default=64, help='frames per clip (native frames, no resampling)')
    ap.add_argument('--fill-frames', type=int, default=0, help='shorter windows where the long ones leave nothing (0 = off)')
    ap.add_argument('--per-take', type=int, default=4, help='max windows per take (0 = all)')
    ap.add_argument('--per-asset', type=int, default=8, help='max windows per asset (0 = all)')
    ap.add_argument('--min-motion', type=float, default=0.05)
    ap.add_argument('--max-faces', type=int, default=1_000_000)
    ap.add_argument('--max-face-change', type=float, default=0.05)


# ================================================================================================ worker (bpy)
def schedule(windows, per_take, per_asset, ok):
    """Windows in export order: planned round-robin quotas, then refill rounds for quota a take could not use.
    ok[take] counts the clips written so far (updated by the caller)."""
    by_take = {}
    for w in windows:
        by_take.setdefault(w['take'], []).append(w)
    takes = list(by_take)
    quota = window_quota([len(by_take[t]) for t in takes], per_take, per_asset)
    pending = {t: spread_order(len(by_take[t]), per_take) for t in takes}
    room = {t: len(by_take[t]) if per_take <= 0 else min(len(by_take[t]), per_take) for t in takes}
    rounds = [dict(zip(takes, quota))] + [{t: min(room[t], level) for t in takes}
                                          for level in range(1, max(room.values(), default=0) + 1)]
    for targets in rounds:
        for t in takes:
            while pending[t] and ok.get(t, 0) < targets[t]:
                if per_asset and sum(ok.values()) >= per_asset:
                    return
                yield by_take[t][pending[t].pop(0)]


def export_window(scene, a, asset_id, take, ti, w, frames, out_root, fps, info):
    clip_id = f'{ti:03d}_{safe_name(take["name"])}_w{w:03d}'
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for f in frames:                                    # pass 1: the window's union bounding box
        scene.set_frame(f)
        v, _ = scene.evaluated_mesh(a.max_faces)
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    extent = float((hi - lo).max())
    if not math.isfinite(extent) or extent <= 1e-9:
        raise AssetSkip('degenerate bounding box')
    center, scale = (lo + hi) / 2, 2 * HALF_EXTENT / extent
    root = scene.normalize(center.tolist(), scale)      # pass 2: in the normalized scene (as render.py sees it)
    try:
        raw, faces0 = [], None
        for f in frames:
            scene.set_frame(f)
            v, faces = scene.evaluated_mesh(a.max_faces)
            if faces0 is None:
                faces0 = faces
            elif len(v) != len(raw[0]):
                raise AssetSkip('vertex count changes within the clip')
            elif len(faces) != len(faces0) or not np.array_equal(faces, faces0):
                changed = face_change_fraction(faces0, faces, len(v))
                if changed > a.max_face_change:
                    raise AssetSkip(f'topology changes ({changed:.1%} of the faces differ from frame 0)')
            raw.append(v)
    finally:
        scene.denormalize(root)
    raw = np.stack(raw)
    score = motion_score(raw)
    if score < a.min_motion:
        raise AssetSkip(f'static: motion_score {score:.3g} < {a.min_motion}')
    v16 = raw.astype(np.float16)
    representatives, inverse = weld(v16)
    vertices, faces = v16[:, representatives], inverse[faces0].astype(np.int32)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    faces = faces[np.sort(np.unique(faces, axis=0, return_index=True)[1])]     # exact repeats of a triangle
    name = f'{asset_id}_{clip_id}'
    clip = out_root / 'clips' / name
    if clip.exists():
        shutil.rmtree(clip)
    clip.mkdir(parents=True)
    np.savez_compressed(clip / 'mesh.npz', vertices=vertices, faces=faces)
    first = math.ceil(take['start'])
    write_json(clip / 'meta.json', dict(
        name=name, asset_id=asset_id, clip_id=clip_id, source=str(Path(a.asset).resolve()), split=split_for_asset(asset_id),
        take_index=ti, take_name=take['name'], window_index=w, window=len(frames), discovery_window=a.frames,
        source_frames=[float(f) for f in frames], native_frame_count=math.floor(take['end']) - first + 1,
        take_start=first, fps=fps, normalization=dict(center=center.tolist(), scale=scale, half_extent=HALF_EXTENT),
        textured=bool(info['textured']), motion_score=score, raw_vertices=int(raw.shape[1]),
        vertices=int(vertices.shape[1]), faces=int(len(faces))))
    return name


def run_worker(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asset', required=True)
    ap.add_argument('--out', type=Path, required=True)
    add_clip_args(ap)
    a = ap.parse_args(argv)
    import scene                                       # needs bpy
    asset = Path(a.asset)
    asset_id = asset.stem
    status = dict(asset=str(asset), clips=[], skipped=[], errors=[])
    work = Path(tempfile.mkdtemp(prefix='a4d_export_'))
    try:
        mesh, tex_dirs = prepare_source(asset, work)
        info = scene.import_asset(mesh, tex_dirs)
        fps = scene.scene_fps()
        takes, skipped = scene.discover_takes(a.frames, a.max_faces)
        status['skipped'] += skipped
        base = scene._snapshot()
        ok_long, tried_long = {}, set()
        for L in [a.frames] + ([a.fill_frames] if a.fill_frames else []):
            windows = []
            for ti, take in enumerate(takes):
                first = math.ceil(take['start'])
                n = math.floor(take['end']) - first + 1
                starts = range(n // L)
                if L != a.frames:                       # fill pass
                    if ok_long.get(ti):                 # the window right after the last long one, if it fits
                        starts = [w for w in starts if w * L >= a.frames * (n // a.frames)]
                    elif n >= a.frames and ti not in tried_long:
                        starts = []                     # long windows left out by the asset cap: nothing to fill
                windows += [dict(take=ti, w=w, frames=[float(first + w * L + i) for i in range(L)]) for w in starts]
                if n < L and (L != a.frames or not a.fill_frames):
                    status['skipped'].append({'take': safe_name(take['name']), 'reason': f'{n} native frames (< {L})'})
            ok, current = {}, None
            for win in schedule(windows, a.per_take, a.per_asset, ok):
                ti = win['take']
                if L == a.frames:
                    tried_long.add(ti)
                try:
                    if current != ti:
                        scene._restore(base)
                        scene.activate(takes[ti])
                        current = ti
                    name = export_window(scene, a, asset_id, takes[ti], ti, win['w'], win['frames'], a.out, fps, info)
                    ok[ti] = ok.get(ti, 0) + 1
                    status['clips'].append(name)
                    print(f'CLIP {name}', flush=True)
                except AssetSkip as e:
                    status['skipped'].append({'take': safe_name(takes[ti]['name']), 'window': win['w'], 'frames': L, 'reason': str(e)})
                except Exception as e:  # noqa: BLE001
                    status['errors'].append({'take': ti, 'window': win['w'], 'error': repr(e), 'traceback': traceback.format_exc()})
            if L == a.frames:
                ok_long = ok
    except AssetSkip as e:
        status['skipped'].append({'reason': str(e)})
    except Exception as e:  # noqa: BLE001
        status['errors'].append({'error': repr(e), 'traceback': traceback.format_exc()})
    finally:
        shutil.rmtree(work, ignore_errors=True)
    write_json(a.out / 'status' / f'{asset_id}.json', status)


# ================================================================================================ driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--assets', nargs='+', required=True, help='asset files and / or folders (searched recursively)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--black-list', nargs='*', default=[], help='.tsv files with the ids to skip (see black_list/)')
    ap.add_argument('--workers', type=int, default=default_workers())
    ap.add_argument('--timeout', type=int, default=1800, help='seconds per asset')
    ap.add_argument('--blender', default=None, help='Blender binary for the workers (default: this Python with bpy)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true')
    add_clip_args(ap)
    a = ap.parse_args()
    black = load_black_list(a.black_list)
    assets = [p for p in find_assets(a.assets) if p.stem not in black]
    (a.out / 'status').mkdir(parents=True, exist_ok=True)
    todo = [p for p in assets if a.overwrite or not (a.out / 'status' / f'{p.stem}.json').exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(assets)} assets ({len(black)} black-listed ids), {len(todo)} to export', flush=True)
    passthrough = ['--out', str(a.out), '--frames', str(a.frames), '--fill-frames', str(a.fill_frames),
                   '--per-take', str(a.per_take), '--per-asset', str(a.per_asset), '--min-motion', str(a.min_motion),
                   '--max-faces', str(a.max_faces), '--max-face-change', str(a.max_face_change)]
    log_dir = a.out / 'logs'
    log_dir.mkdir(exist_ok=True)
    counts = dict(clips=0, done=0, failed=0)
    t0 = time.time()

    def one(path):
        args = ['--asset', str(path)] + passthrough
        cmd = ([a.blender, '-b', '--python-exit-code', '1', '-P', __file__, '--'] if a.blender else [sys.executable, __file__, '--worker']) + args
        with open(log_dir / f'export_{path.stem}.log', 'w') as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        st = a.out / 'status' / f'{path.stem}.json'
        if rc != 0 and not st.exists():
            write_json(st, dict(asset=str(path), clips=[], skipped=[], errors=[{'error': f'worker exit {rc}'}]))
        s = json.loads(st.read_text())
        counts['clips'] += len(s['clips'])
        counts['done'] += 1
        counts['failed'] += bool(s['errors'] and not s['clips'])
        print(f'[{counts["done"]}/{len(todo)}] {path.stem}: {len(s["clips"])} clips '
              f'({counts["clips"]} total, {counts["failed"]} failed assets, {time.time() - t0:.0f} s)', flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


if __name__ == '__main__':
    if '--worker' in sys.argv or 'bpy' in sys.modules or '--' in sys.argv:
        run_worker([x for x in worker_argv(sys.argv) if x != '--worker'])
    else:
        main()
