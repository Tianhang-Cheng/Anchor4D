"""Pure-numpy helpers of the preprocessing scripts (no bpy): sources, black lists, windows, welding, cameras."""
import csv
import hashlib
import json
import math
import os
import re
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MESH_SUFFIXES = ('.glb', '.gltf', '.fbx')
ASSET_SUFFIXES = ('.glb', '.gltf', '.fbx', '.dae', '.zip')
HALF_EXTENT = 0.499995          # clips are normalized into [-0.5, 0.5]^3 (union over the window's frames)
CORRUPT_FRAMES = 100_000        # a take longer than this has garbage key times (hours to years): skip the asset
EVAL_PERMILLE = 200             # of 10,000: 2 % of the assets are held out (by a hash of the asset id)
SEED = 20260905
FOV_RANGE_DEG = (10.0, 70.0)


class AssetSkip(Exception):
    """An asset or clip that is unusable for a known reason; recorded, not an error."""


def hash_seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(str(p) for p in parts).encode()).digest()[:8], 'little')


def split_for_asset(asset_id):
    return 'eval' if int(hashlib.sha256(asset_id.encode()).hexdigest()[:8], 16) % 10_000 < EVAL_PERMILLE else 'train'


def safe_name(name, fallback='clip'):
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', str(name)).strip('._')
    return name[:64] or fallback


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.replace(path)


# ----------------------------------------------------------------------------------------------- sources
def load_black_list(paths):
    """Asset ids (file stems) listed in the given .tsv files (columns id, reason; '#' lines are comments)."""
    ids = set()
    for path in paths:
        with open(path) as f:
            ids |= {r['id'] for r in csv.DictReader((l for l in f if not l.startswith('#')), delimiter='\t')}
    return ids


def is_ascii_fbx(path):
    with open(path, 'rb') as f:
        return not f.read(20).startswith(b'Kaydara FBX Binary')


def prepare_source(path, work_dir):
    """(mesh file, folders to search for missing textures) of one asset; a .zip (TexVerse layout: source/ + textures/)
    is extracted into work_dir."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in ASSET_SUFFIXES:
        raise AssetSkip(f'unsupported format {suffix!r}')
    if suffix != '.zip':
        if suffix == '.fbx' and is_ascii_fbx(path):
            raise AssetSkip('ASCII FBX (Blender cannot import it)')
        return path, [path.parent]
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        z.extractall(work_dir)
    files = [p for p in work_dir.rglob('*') if p.is_file()]
    for s in MESH_SUFFIXES:
        hits = [p for p in files if p.suffix.lower() == s]
        if hits:
            mesh = max(hits, key=lambda p: p.stat().st_size)
            break
    else:
        raise AssetSkip(f'no glb / gltf / fbx in the zip ({sorted({p.suffix for p in files})[:6]})')
    if mesh.suffix.lower() == '.fbx' and is_ascii_fbx(mesh):
        raise AssetSkip('ASCII FBX (Blender cannot import it)')
    return mesh, [work_dir]


def find_assets(inputs):
    out = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            out += sorted(q for q in p.rglob('*') if q.is_file() and q.suffix.lower() in ASSET_SUFFIXES)
        else:
            out.append(p)
    return out


# ----------------------------------------------------------------------------------------------- windows
def spread_order(n, k):
    """Order in which to try the n windows of one take: k evenly spaced ones first (both ends included), then the rest
    farthest-first, so a window lost to a filter is replaced by one that keeps the picks spread over the take."""
    if n <= 1 or k <= 0:
        return list(range(n))
    order = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    rest = [i for i in range(n) if i not in order]
    while rest:
        best = max(rest, key=lambda i: (min(abs(i - j) for j in order), -i))
        order.append(best)
        rest.remove(best)
    return order


def window_quota(take_sizes, per_take, per_asset):
    """Round-robin quotas over the takes: at most per_take each and per_asset in total (0 = no limit)."""
    caps = [n if per_take <= 0 else min(n, per_take) for n in take_sizes]
    if per_asset <= 0:
        return caps
    quota, total, changed = [0] * len(caps), 0, True
    while changed and total < per_asset:
        changed = False
        for t, cap in enumerate(caps):
            if total < per_asset and quota[t] < cap:
                quota[t] += 1
                total += 1
                changed = True
    return quota


def face_change_fraction(faces0, faces, num_vertices):
    """Share of frame 0's triangles (unordered vertex triples) missing from faces. Quads are re-triangulated from the
    deformed shape every frame, so a few flipped diagonals are normal; vertex correspondence is what matters."""
    def keys(f):
        f = np.sort(np.asarray(f, np.int64), axis=1)
        n = np.int64(num_vertices)
        return np.unique((f[:, 0] * n + f[:, 1]) * n + f[:, 2])
    k0 = keys(faces0)
    return 1.0 - len(np.intersect1d(k0, keys(faces), assume_unique=True)) / max(len(k0), 1)


def weld(vertices):
    """Merge the vertices that are equal in every frame (UV / normal seams split them in exported meshes; the VAE reads
    connectivity). Exact: no distance threshold, so touching parts stay apart unless they coincide in all frames.
    vertices [T, V, 3] -> (representative raw vertex per welded vertex [V'], raw -> welded index [V])."""
    group = np.zeros(vertices.shape[1], np.int64)
    for frame in vertices:
        _, group = np.unique(np.column_stack((group, frame.astype(np.float64))), axis=0, return_inverse=True)
        group = group.reshape(-1)
    _, representatives, inverse = np.unique(group, return_index=True, return_inverse=True)
    return representatives, inverse.reshape(-1)


def motion_score(vertices):
    """Motion of a clip relative to its size: mean displacement from frame 0 of the most-moving max(32, 1 %) vertices
    (one jittering vertex does not count, a small moving part such as a lid does), or the bbox-centre translation if
    larger, divided by the largest single-frame extent."""
    v = vertices.astype(np.float32)
    per_vertex = np.linalg.norm(v - v[:1], axis=-1).max(0)
    top = max(32, len(per_vertex) // 100)
    lo, hi = v.min(1), v.max(1)
    centres = (lo + hi) / 2
    translation = float(np.linalg.norm(centres - centres[:1], axis=-1).max())
    extent = float((hi - lo).max())
    return max(float(np.sort(per_vertex)[-top:].mean()), translation) / max(extent, 1e-6)


# ----------------------------------------------------------------------------------------------- cameras
def sample_view_fov(rng, fill_range):
    """Field of view (uniform in 1/r^2 over the radius at which the unit cube fits the frame) and target fill."""
    fov_min, fov_max = (math.radians(v) for v in FOV_RANGE_DEG)
    r_min, r_max = math.sqrt(3) / 2 / math.sin(fov_max / 2), math.sqrt(3) / 2 / math.sin(fov_min / 2)
    k = float(rng.uniform(1 / r_max ** 2, 1 / r_min ** 2))
    return {'fov': 2 * math.asin(math.sqrt(3) / 2 * math.sqrt(k)), 'fill_target': float(rng.uniform(*fill_range))}


def camera_basis(yaw, pitch, roll=0.0):
    """Blender camera at direction (yaw, pitch) from the look-at point (z up), tracking it with -Z and up Y, rolled
    about its optical axis. Returns (direction d, right x, up y), [..., 3] each; the camera looks along -d."""
    yaw, pitch, roll = (np.asarray(v, np.float64) for v in (yaw, pitch, roll))
    d = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)], -1)
    fwd = -d
    up = np.array([0., 0., 1.])
    y = up - (fwd @ up)[..., None] * fwd
    fallback = np.array([0., 1., 0.]) - (fwd @ np.array([0., 1., 0.]))[..., None] * fwd
    y = np.where(np.linalg.norm(y, axis=-1, keepdims=True) < 1e-6, fallback, y)
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    x = np.cross(fwd, y)
    c, s = np.cos(roll)[..., None], np.sin(roll)[..., None]
    return d, c * x + s * y, -s * x + c * y


def _projected_extents(points, radius, d, x, y):
    """Per-frame projected bbox side (tan units) for cameras at radius * d: points [F, P, 3], bases [K, 3] -> [K, F]."""
    depth = radius[:, None, None] - np.einsum('fpc,kc->kfp', points, d)
    u = np.einsum('fpc,kc->kfp', points, x) / depth
    v = np.einsum('fpc,kc->kfp', points, y) / depth
    return np.maximum(u.max(-1) - u.min(-1), v.max(-1) - v.min(-1))


def _union_extents(points, radius, d, x, y):
    return _projected_extents(points.reshape(1, -1, 3), radius, d, x, y)[:, 0]


def _area_fractions(points, radius, d, tan_half):
    """Per-frame share of the image covered by the frame's bbox (orthographic at its centre depth): [K, F]. Edge-on
    views of flat objects score low."""
    lo, hi = points.min(1), points.max(1)
    e = hi - lo
    centre = (lo + hi) / 2
    ad = np.abs(d)
    area = (e[:, 0] * e[:, 1])[None] * ad[:, 2:3] + (e[:, 1] * e[:, 2])[None] * ad[:, 0:1] + (e[:, 0] * e[:, 2])[None] * ad[:, 1:2]
    depth = radius[:, None] - d @ centre.T
    return np.clip(area / (2 * depth * tan_half) ** 2, 0, 1)


def _solve_radius_batch(points, d, x, y, tan_half, fill, min_depth=0.05, iterations=40):
    near = (points.reshape(-1, 3) @ d.T).max(0) + min_depth
    low, high = near.copy(), near + 2 * math.sqrt(3) / tan_half + 10
    target = fill * 2 * tan_half
    for _ in range(iterations):
        mid = (low + high) / 2
        big = _union_extents(points, mid, d, x, y) > target
        low, high = np.where(big, mid, low), np.where(big, high, mid)
    return np.where(_union_extents(points, near, d, x, y) <= target, near, high)


def best_orientation(corners, fov, fill, rng, candidates=512, roll_limit=0.0, exclude=(), min_angle=math.radians(40),
                     pitch_range=(0.0, math.radians(25)), yaw_windows=None):
    """The clip has one static camera: pick the orientation (among random candidates inside the yaw windows and pitch
    range) that maximises the mean per-frame visible bbox area, each candidate at the distance where the union of all
    frames fills `fill` of the image. corners [F, 8, 3]: bbox corners of every frame. Candidates closer than min_angle
    to a direction in `exclude` (the clip's earlier views) are dropped."""
    pitch = rng.uniform(pitch_range[0], pitch_range[1], candidates)
    if yaw_windows:
        which = rng.integers(0, len(yaw_windows), candidates)
        yaw = rng.uniform(np.array([w[0] for w in yaw_windows])[which], np.array([w[1] for w in yaw_windows])[which])
    else:
        yaw = rng.random(candidates) * 2 * math.pi
    roll = rng.uniform(-roll_limit, roll_limit, candidates)
    d, x, y = camera_basis(yaw, pitch, roll)
    keep = np.ones(candidates, bool)
    for other in exclude:
        keep &= np.arccos(np.clip(d @ np.asarray(other), -1, 1)) >= min_angle
    if keep.sum() < 8:
        keep[:] = True
    yaw, pitch, roll, d, x, y = yaw[keep], pitch[keep], roll[keep], d[keep], x[keep], y[keep]
    tan_half = math.tan(fov / 2)
    radius = _solve_radius_batch(corners, d, x, y, tan_half, fill)
    ratio = _projected_extents(corners, radius, d, x, y) / _union_extents(corners, radius, d, x, y)[:, None]
    score = _area_fractions(corners, radius, d, tan_half).mean(1)
    b = int(np.argmax(score))
    return {'yaw': float(yaw[b]), 'pitch': float(pitch[b]), 'roll': float(roll[b]), 'area_score': float(score[b]),
            'frame_extent_ratio_max': float(ratio[b].max()), 'frame_extent_ratio_min': float(ratio[b].min()),
            'direction': d[b].tolist()}


def solve_radius(points, yaw, pitch, fov, fill, roll=0.0, min_depth=0.05, iterations=40, recentre_steps=4):
    """Distance and look-at point at which the projected box of all points spans `fill` of the image and is centred
    (under perspective the screen-space union is not centred on the 3-D centre, so the look-at point is shifted in the
    image plane, then the distance grown until no frame is cut). The camera sits at look_at + radius * d."""
    d, x_c, y_c = camera_basis(yaw, pitch, roll)
    tan_half = math.tan(fov / 2)
    look_at = np.zeros(3)

    def local():
        p = points - look_at
        return p @ d, p @ x_c, p @ y_c

    def extent_at(z, x, y, r):
        depth = r - z
        u, v = x / depth, y / depth
        return max(float(u.max() - u.min()), float(v.max() - v.min())) / (2 * tan_half)

    def distance(z, x, y):
        near = float(z.max()) + min_depth
        if extent_at(z, x, y, near) <= fill:
            return near
        lo, hi = near, near + 2 * math.sqrt(3) / tan_half + 10
        for _ in range(iterations):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if extent_at(z, x, y, mid) > fill else (lo, mid)
        return hi

    def span(z, x, y, r):
        depth = r - z
        return max(float(np.abs(x / depth).max()), float(np.abs(y / depth).max())) / tan_half

    for _ in range(recentre_steps):
        z, x, y = local()
        r = distance(z, x, y)
        u, v = x / (r - z), y / (r - z)
        look_at = look_at + ((u.max() + u.min()) / 2 * x_c + (v.max() + v.min()) / 2 * y_c) * r
    z, x, y = local()
    r = distance(z, x, y)
    if span(z, x, y, r) > fill:
        lo, hi = r, r + 2 * math.sqrt(3) / tan_half + 10
        for _ in range(iterations):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if span(z, x, y, mid) > fill else (lo, mid)
        r = hi
    return float(r), [float(c) for c in look_at]


def extreme_subsample(vertices, rng, max_points):
    """Random subsample plus the extreme vertices along 26 directions (keeps the silhouette bounds)."""
    dirs = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)], np.float32)
    keep = set(np.argmax(vertices @ dirs.T, axis=0).tolist())
    keep.update(rng.choice(len(vertices), max_points, replace=False).tolist() if len(vertices) > max_points else range(len(vertices)))
    return vertices[sorted(keep)]


def worker_argv(argv):
    """Arguments of a worker started as `blender -b -P script.py -- ...` or `python script.py ...`."""
    return argv[argv.index('--') + 1:] if '--' in argv else argv[1:]


def default_workers():
    return max(1, (os.cpu_count() or 2) // 2)
