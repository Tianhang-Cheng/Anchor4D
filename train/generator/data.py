"""Training data of the generator: the window cache written by prepare.py, a step-seeded weighted batch sampler and,
for the correlation stage, the per-window inputs of the correlation reader (tracker frames, reference geometry for
the frozen VAE decoder, query / loss vertices with their ground-truth window coordinates).

Cache layout (prepare.py):
  windows.jsonl     one row per 16-frame window: id, clip, start, seed, split, weight
  columns.npy       structured [N]: motion f16 [K, C] (VAE latent of the window), static f32 [K, C] (reference-only
                    static latent), xyz f32 [K, 3] (anchor positions, window coordinates), proj f32 [3, 4] (camera)
  wan.npy           uint16 [N, 256, 3072]: Wan2.2 features of the window's 16 frames (bf16 bits)
  normalization.pt  per-channel mean / std of motion and static over the training windows
  clips.json        the clip list the cache was built from (mesh / frames / camera paths, relative to the cache)
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from generator.corr import QUERIES, screen, tracker_pixels
from vae.codec import Normalization, bounds
from vae.topology import topology

SEED = 20261024
WINDOW = 16
LOSS_VERTICES = 512
HALF_EXTENT = .5
FRAME_SUFFIXES = ('.png', '.webp')


def columns_dtype(anchors=512, channels=32):
    return np.dtype([('motion', '<f2', (anchors, channels)), ('static', '<f4', (anchors, channels)),
                     ('xyz', '<f4', (anchors, 3)), ('proj', '<f4', (3, 4))])


def load_rows(cache, split):
    """Windows of one split; rows marked "restricted" (not rebuilt yet, see train/rebuild_dt4d.py) are skipped."""
    rows = [json.loads(s) for s in (Path(cache) / 'windows.jsonl').read_text().splitlines() if s.strip()]
    return [r for r in rows if r['split'] == split and not r.get('restricted')]


def resolve_clips(clips, folder):
    """Clip list entries with mesh / frames / camera paths resolved against `folder` (relative paths allowed)."""
    out = []
    for c in clips:
        c = dict(c)
        for k in ('mesh', 'frames', 'camera'):
            p = Path(c[k])
            c[k] = os.path.normpath(p if p.is_absolute() else Path(folder).absolute() / p)   # symlinks kept
        out.append(c)
    return out


def frame_paths(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in FRAME_SUFFIXES)


def load_frames(paths):
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(im.convert('RGBA'))
    return out


def load_clip(spec):
    """Clip spec (clips.json entry) -> (vertices [T, V, 3] in the camera-aligned view frame, faces [F, 3],
    camera position in the view frame [3], tan(fov / 2), frame paths)."""
    with np.load(spec['mesh']) as z:
        vertices, faces = z['vertices'].astype(np.float64), z['faces'].astype(np.int64)
    meta = json.loads(Path(spec['camera']).read_text())
    c2w = np.asarray(meta['transform_matrix'], np.float64)
    R, t = c2w[:3, :3], c2w[:3, 3]
    frames = frame_paths(spec['frames'])
    if len(frames) != len(vertices):
        raise ValueError(f'{spec["name"]}: {len(frames)} frames but {len(vertices)} mesh frames')
    return (vertices @ R).astype(np.float32), faces, t @ R, float(np.tan(meta['camera_angle_x'] / 2)), frames


def window_normalization(reference):
    """Window coordinates: the reference mesh's bounding-box centre, scaled by its own longest extent (= the
    inference codec with begin() on the reference)."""
    center, extent = bounds(reference)
    return Normalization(center, extent, HALF_EXTENT)


def projector(tf, campos, tan):
    """Window coordinates -> (u right, v down) in [-1, 1] and depth, [3, 4] (= pipeline.Anchor4D.projector)."""
    v0 = tf.apply(np.zeros((1, 3))).astype(np.float64)[0]
    s = float(tf.apply(np.ones((1, 3))).astype(np.float64)[0, 0] - v0[0])
    e = 1 / s
    A = np.eye(4)
    A[:3, :3] *= e
    A[:3, 3] = -v0 * e - campos
    f = 1 / tan
    K = np.array([[f, 0, 0, 0], [0, -f, 0, 0], [0, 0, -1, 0.]])
    return K @ A


class WindowDataset(torch.utils.data.Dataset):
    """Items: z (normalized motion latent), static (normalized), xyz, wan [256, 3072] bf16, proj [3, 4], id.
    With corr=True also: pixels [16, 256, 256, 3] uint8, item (reference geometry for the VAE, CPU), vlist
    [QUERIES + LOSS_VERTICES], gt [16, QUERIES + LOSS_VERTICES, 3] window coordinates, uv0, qgap, qvis.
    Query vertices prefer ones visible in the reference frame; train=True draws fresh vertex subsets every time,
    train=False draws them from the window id (fixed evaluation)."""

    def __init__(self, cache, rows, norm, corr=False, train=True, landmarks=128):
        self.cache = Path(cache)
        self.rows, self.norm, self.corr, self.train, self.landmarks = rows, norm, corr, train, landmarks
        self.columns = self.wan = self.clips = None

    def __len__(self):
        return len(self.rows)

    def _open(self):
        self.columns = np.load(self.cache / 'columns.npy', mmap_mode='r')
        self.wan = np.load(self.cache / 'wan.npy', mmap_mode='r')
        self.clips = {c['name']: c for c in resolve_clips(json.loads((self.cache / 'clips.json').read_text()), self.cache)}

    @lru_cache(maxsize=4)
    def clip(self, name):
        return load_clip(self.clips[name])

    def __getitem__(self, i):
        if self.columns is None:
            self._open()
        row = self.rows[i]
        rid = int(row['id'])
        raw = self.columns[rid]
        n = self.norm
        out = dict(z=(torch.from_numpy(raw['motion'].copy()).float() - n['motion']['mean']) / n['motion']['std'].clamp_min(1e-4),
                   static=(torch.from_numpy(raw['static'].copy()).float() - n['static']['mean']) / n['static']['std'].clamp_min(.01),
                   xyz=torch.from_numpy(raw['xyz'].copy()).float(),
                   wan=torch.from_numpy(np.asarray(self.wan[rid]).copy()).view(torch.bfloat16),
                   proj=torch.from_numpy(raw['proj'].astype(np.float64)).float(), id=torch.tensor(rid))
        if self.corr:
            out.update(self.correlation_inputs(row, raw))
        return out

    def correlation_inputs(self, row, raw):
        vertices, faces, campos, tan, frames = self.clip(row['clip'])
        s = int(row['start'])
        tf = window_normalization(vertices[s])
        v = tf.apply(vertices[s:s + WINDOW]).astype(np.float32)
        P = projector(tf, campos, tan)
        topo = topology(v[0], faces, self.landmarks, len(raw['xyz']))
        err = float(np.abs(v[0][topo['anchors'].numpy()] - raw['xyz']).max())
        assert err < 1e-5, f'window {row["id"]}: anchors differ from the cache ({err})'
        uv, gap, vis = screen(v[0], P)
        rng = np.random.default_rng(None if self.train else int(row['id']))
        V = len(v[0])
        pool = np.flatnonzero(vis) if vis.any() else np.arange(V)
        q = rng.choice(pool, QUERIES, replace=len(pool) < QUERIES)
        loss = rng.choice(V, LOSS_VERTICES, replace=V < LOSS_VERTICES)
        vl = np.concatenate([q, loss])
        item = dict(vertices=torch.from_numpy(v[0]), faces=torch.from_numpy(faces), **topo)
        return dict(pixels=torch.from_numpy(tracker_pixels(load_frames(frames[s:s + WINDOW]))), item=item,
                    vlist=torch.from_numpy(vl), gt=torch.from_numpy(v[:, vl]), uv0=torch.from_numpy(uv[q]).float(),
                    qgap=torch.from_numpy(np.clip(gap[q], 0, 1)), qvis=torch.from_numpy(vis[q]))


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if k != 'item'}
    if 'item' in items[0]:
        out['item'] = [it['item'] for it in items]
    return out


def to_device(batch, device='cuda'):
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != 'item'}
    if 'item' in batch:
        out['item'] = [{k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in it.items()}
                       for it in batch['item']]
    return out


class Batches:
    """Per step a weighted draw (with replacement) of `batch` windows seeded by (seed, step), split over ranks and
    micro-batches. Deterministic in the step, so a resumed run sees the same batches."""

    def __init__(self, rows, rank, world, micro, batch, start, stop, seed):
        w = np.array([r['weight'] for r in rows], dtype=np.float64)
        self.cdf = np.cumsum(w / w.sum())
        self.cdf[-1] = 1
        self.rank, self.world, self.micro, self.batch, self.start, self.stop, self.seed = rank, world, micro, batch, start, stop, seed

    def __iter__(self):
        per = self.batch // self.world
        for step in range(self.start, self.stop):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
            ids = np.searchsorted(self.cdf, rng.random(self.batch))[self.rank * per:(self.rank + 1) * per]
            for lo in range(0, len(ids), self.micro):
                yield ids[lo:lo + self.micro].tolist()

    def __len__(self):
        return (self.stop - self.start) * (self.batch // self.world // self.micro)
