"""Training windows for the anchor VAE.

A record (one line of records.jsonl, see prepare_data.py) describes one animated mesh clip:
  name             unique clip name
  trajectory       path (absolute or relative to records.jsonl) of an .npz with vertices [T, V, 3] (float) and faces [F, 3] (int); one fixed triangulation
                   with per-vertex correspondence across frames, already welded (vertices at the same position merged)
  split            'train' or 'eval'
  frames, vertices clip length T and vertex count V
  sampling_weight  relative draw probability (optional, default 1)
  restricted       optional; true = skipped (a clip you rebuild yourself, see train/rebuild_dt4d.py)
  views            optional list of {"rotation": 3x3, "scale": s}: coordinates are used as (x @ rotation) * scale, one
                   view drawn per sample (e.g. the camera-aligned frames the clip was rendered from); default identity

One training sample = one clip drawn with its weight; a stride s in --strides (drawn so that every stride gives the same
share of windows) and a length L in --clip-lengths (multiples of 16) that fit; the clip's frames r0, r0 + s, ...,
r0 + (L - 1) s are cut into L / 16 windows of 16 frames. Window k is [reference] + 16 target frames, with reference =
frame 16k - 1 (frame 0 for k = 0, whose 16 targets are frames 1..15 and frame 15 again) -- the GT version of the
chained inference windows. Every window is centred on its reference's bounding box and scaled so that the clip's first
frame has a longest bounding-box edge of --frame0-edge. Per window: 8192 tracked surface samples (75 % area-weighted,
25 % on vertices; the same samples in every window of the clip), and the reference-mesh topology of vae.topology
(edges, components, geodesic landmarks, 512 anchors, vertex-to-anchor geodesics).
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from vae.topology import topology

WINDOW = 16


def read_records(path):
    """Records of records.jsonl; relative trajectory paths are resolved against its folder. Records marked
    "restricted" (DeformingThings4D clips not rebuilt yet, see train/rebuild_dt4d.py) are skipped."""
    folder = Path(path).absolute().parent
    records, skipped = [], 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get('restricted'):
                skipped += 1
                continue
            p = Path(rec['trajectory'])
            rec['trajectory'] = os.path.normpath(p if p.is_absolute() else folder / p)
            records.append(rec)
    if skipped:
        print(f'{path}: skipped {skipped} restricted records (run train/rebuild_dt4d.py to add them)', file=sys.stderr)
    return records


def draw_order(records, seed, count):
    """Clip indices of `count` weighted draws with replacement (uniform weights: integers stream)."""
    weights = np.asarray([r.get('sampling_weight', 1.) for r in records], dtype=np.float64)
    if not len(weights) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('sampling weights must be finite and positive')
    rng = np.random.default_rng(seed)
    if np.all(weights == weights[0]):
        return rng.integers(len(records), size=count)
    return rng.choice(len(records), size=count, replace=True, p=weights / weights.sum())


def face_areas(vertices, faces):
    tri = vertices[faces]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def sample_surface(vertices_t, faces, num_points, rng, vertex_mix=0.25):
    """Face ids + barycentric weights: (1 - vertex_mix) area-weighted (area = max over a few frames), vertex_mix exactly
    on uniformly chosen vertices."""
    T = vertices_t.shape[0]
    area = np.stack([face_areas(vertices_t[t], faces) for t in range(0, T, max(1, T // 6))]).max(0)
    area = np.nan_to_num(area, nan=0.0, posinf=0.0, neginf=0.0)
    total = float(area.sum())
    if not (np.isfinite(total) and total > 0.0):
        prob = np.full(len(faces), 1.0 / len(faces))
    else:
        prob = area / total
        prob /= prob.sum()
    n_area = int(round(num_points * (1.0 - vertex_mix)))
    face_ids = rng.choice(len(faces), size=n_area, p=prob)
    u, v = rng.random(n_area), rng.random(n_area)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    bary = np.stack([1.0 - u - v, u, v], axis=1)
    n_vert = num_points - n_area
    if n_vert > 0:
        vert_ids = rng.integers(0, len(vertices_t[0]), size=n_vert)
        first_face = np.full(len(vertices_t[0]), -1, dtype=np.int64)
        for corner in range(3):
            col = faces[:, corner]
            unset = first_face[col] < 0
            first_face[col[unset]] = np.nonzero(unset)[0]
        f_ids = first_face[vert_ids]
        corner = np.argmax(faces[f_ids] == vert_ids[:, None], axis=1)
        b = np.zeros((n_vert, 3))
        b[np.arange(n_vert), corner] = 1.0
        face_ids = np.concatenate([face_ids, f_ids])
        bary = np.concatenate([bary, b])
    return face_ids, bary.astype(np.float32)


def track_points(vertices_t, faces, face_ids, bary):
    tri = vertices_t[:, faces[face_ids]]
    return np.einsum('tmkc,mk->tmc', tri, bary).astype(np.float32)


class WindowDataset(torch.utils.data.Dataset):
    """dataset[(index, draw)] -> list of windows of one clip draw (see module doc); dataset[(index, draw, ks)] -> only
    windows ks (multi-GPU load balancing)."""

    def __init__(self, records, split='train', seed=0, strides=(1, 2, 3, 4), clip_lengths=(16, 32, 48, 64),
                 frame0_edge=1.0, num_points=8192, vertex_mix=0.25, landmarks=128, anchors=512):
        self.records = [r for r in records if r['split'] == split]
        self.seed, self.strides, self.clip_lengths = seed, tuple(strides), tuple(clip_lengths)
        self.frame0_edge, self.num_points, self.vertex_mix = frame0_edge, num_points, vertex_mix
        self.landmarks, self.anchors = landmarks, anchors
        if any(L % WINDOW for L in self.clip_lengths):
            raise ValueError('clip lengths must be multiples of 16')
        # every stride gets the same share of windows: P(s) ~ 1 / E[#windows | s]
        totals = [r['frames'] for r in self.records]
        self.stride_weights = []
        for s in self.strides:
            segs = [np.mean([L // WINDOW for L in self.clip_lengths if (L - 1) * s <= t - 1])
                    for t in totals if (WINDOW - 1) * s <= t - 1]
            self.stride_weights.append(1 / np.mean(segs) if segs else 0.)

    def __len__(self):
        return len(self.records)

    def _draw(self, rng, index):
        total = self.records[index]['frames']
        s = rng.choices(self.strides, self.stride_weights)[0]
        while (WINDOW - 1) * s > total - 1:
            index = rng.randrange(len(self.records))
            total = self.records[index]['frames']
        lengths = [L for L in self.clip_lengths if (L - 1) * s <= total - 1] or [WINDOW]
        L = lengths[rng.randrange(len(lengths))]
        return index, s, L, total

    def cost(self, index, draw):
        """(#windows, vertex count) of dataset[(index, draw)] without loading it."""
        rng = random.Random(self.seed + draw * 1000003 + index)
        index, s, L, _ = self._draw(rng, index)
        return L // WINDOW, self.records[index]['vertices']

    def __getitem__(self, key):
        index, draw, subset = key if len(key) == 3 else (*key, None)
        rng = random.Random(self.seed + draw * 1000003 + index)
        index, s, L, total = self._draw(rng, index)
        r0 = rng.randrange(max(1, total - (L - 1) * s))
        state = rng.getstate()
        wanted = range(L // WINDOW) if subset is None else [k for k in subset if k < L // WINDOW]
        windows = []
        for k in wanted:
            rng.setstate(state)                       # same view and surface samples in every window of the clip
            if k == 0:
                ref, js = 0, [*range(1, WINDOW), WINDOW - 1]
            else:
                ref, js = WINDOW * k - 1, range(WINDOW * k, WINDOW * k + WINDOW)
            frames = [r0 + ref * s] + [r0 + j * s for j in js]
            item = self.window(index, frames, r0, rng)
            if item is None:
                break
            windows.append(dict(item, window=k, windows=L // WINDOW, stride=s))
        if len(windows) == len(wanted):
            return windows
        return self[(rng.randrange(len(self.records)), rng.randrange(2 ** 30))]

    def window(self, index, frames, scale_frame, rng):
        rec = self.records[index]
        views = rec.get('views') or [dict(rotation=np.eye(3).tolist(), scale=1.)]
        view = views[rng.randrange(len(views))]
        rotation, scale = np.asarray(view['rotation'], dtype=np.float64), float(view.get('scale', 1.))
        surface_seed = rng.randrange(2 ** 31)
        total = rec['frames']
        frames = [min(int(f), total - 1) for f in frames]
        with np.load(rec['trajectory']) as z:
            raw = z['vertices']
            vertices_t = ((raw[frames].astype(np.float64) @ rotation) * scale).astype(np.float32)
            scale_vertices = ((raw[int(scale_frame)].astype(np.float64) @ rotation) * scale).astype(np.float32)
            faces = z['faces'].astype(np.int64)
        if not np.isfinite(vertices_t).all():
            print(f"[data] non-finite vertices in {rec['name']}; resampling", file=sys.stderr, flush=True)
            return None
        v0 = vertices_t[0].astype(np.float64)
        lo, hi = v0.min(0), v0.max(0)
        extent = float(np.ptp(scale_vertices.astype(np.float64), axis=0).max())
        if not extent > 1e-8:
            raise ValueError(f"degenerate first frame in {rec['name']}")
        vertices_t = ((vertices_t - (lo + hi) / 2) * (self.frame0_edge / extent)).astype(np.float32)
        face_ids, bary = sample_surface(vertices_t, faces, self.num_points, np.random.default_rng(surface_seed),
                                        self.vertex_mix)
        item = dict(name=rec['name'], frames=frames,
                    vertices=torch.from_numpy(vertices_t), faces=torch.from_numpy(faces),
                    points=torch.from_numpy(track_points(vertices_t, faces, face_ids, bary)),
                    corners=torch.from_numpy(faces[face_ids]), bary=torch.from_numpy(bary))
        item.update(topology(vertices_t[0], faces, self.landmarks, self.anchors))
        return item


def identity_collate(item):
    return item


def to_device(item, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in item.items()}
