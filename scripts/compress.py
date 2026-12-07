#!/usr/bin/env python3
"""Compress a mesh sequence (fixed topology: the same vertices and faces in every frame, only positions change) into
Anchor4D VAE latents, and decode it back.

    python scripts/compress.py encode --input clip.npz --out clip.a4d.npz [--recon recon_obj/]
    python scripts/compress.py encode --input obj_frames/ --out clip.a4d.npz
    python scripts/compress.py decode --input clip.a4d.npz --out decoded_obj/ [--npz decoded.npz]

Input: a .npz with vertices [T, V, 3] and faces [F, 3], or a folder of .obj files (sorted by name; one per frame,
same vertex order). Frame 0 is stored as it is (the mesh); every following window of 16 frames becomes one latent of
512 x 32 float16 values (32 KB), whatever the vertex count. Each window is encoded against the previous decoded frame,
as in the reconstruction benchmark (scripts/eval/run_reconstruction.py), so decode() gives exactly the reconstruction
that encode() reports. Vertices at the same position are welded before encoding (the VAE reads connectivity; split
UV seams would cut the surface) and unwelded after decoding. Sequences whose length is not a multiple of 16 are
padded with their last frame; decode returns the original number of frames.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mesh_io as io  # noqa: E402
from vae.codec import Codec, reconstruct  # noqa: E402

WINDOW = 16


def load_sequence(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob('*.obj'))
        if not files:
            raise SystemExit(f'no .obj files in {path}')
        frames = [io.load_mesh(f) for f in files]
        faces = frames[0][1]
        if any(len(v) != len(frames[0][0]) or not np.array_equal(f, faces) for v, f in frames):
            raise SystemExit('all frames need the same vertices (count and order) and faces')
        return np.stack([v for v, _ in frames]), faces
    d = np.load(path)
    return np.asarray(d['vertices'], np.float64), np.asarray(d['faces'], np.int64)


def unweld(vertices, index):
    return vertices[:, index]


def encode(a):
    vertices, faces = load_sequence(a.input)
    count = len(vertices)
    if count < 2:
        raise SystemExit('need at least 2 frames')
    if a.no_weld:
        index = np.arange(vertices.shape[1])
        wfaces = faces
        welded = vertices
    else:
        _, wfaces, index = io.weld(vertices[0], faces, a.weld_eps)
        member = np.zeros(index.max() + 1, np.int64)
        member[index] = np.arange(len(index))       # one input vertex per welded vertex
        welded = vertices[:, member]
    padded = -(-count // WINDOW) * WINDOW
    welded = np.concatenate([welded, np.repeat(welded[-1:], padded - count, axis=0)]).astype(np.float32)
    codec = Codec(Path(a.weights) / 'anchor4d_vae.pt')
    start = time.time()
    rec, latents = reconstruct(codec, welded, wfaces.astype(np.int64), a.seed)
    seconds = time.time() - start
    rec = unweld(rec[:count], index)
    np.savez_compressed(a.out, latents=latents, frame0=welded[0], faces=wfaces.astype(np.int64), index=index,
                        input_faces=faces, frames=np.int64(count), seed=np.int64(a.seed))
    err = np.linalg.norm(rec - vertices, axis=-1)
    extent = float(np.ptp(vertices[0], axis=0).max())
    raw = (count - 1) * vertices.shape[1] * 3 * 4
    print(f'{count} frames, {vertices.shape[1]} vertices ({welded.shape[1]} welded): '
          f'{len(latents)} latents, {latents.nbytes / 1024:.0f} KB for frames 1-{count - 1} '
          f'(float32 positions: {raw / 1024:.0f} KB, {raw / latents.nbytes:.0f}x) + frame 0; {seconds:.1f} s', flush=True)
    print(f'reconstruction error: mean {err.mean():.4g}, max {err.max():.4g} '
          f'({100 * err.mean() / extent:.3f}% / {100 * err.max() / extent:.2f}% of the frame-0 size) -> {a.out}', flush=True)
    if a.recon:
        io.save_obj_sequence(a.recon, rec, faces)


def decode(a):
    d = np.load(a.input)
    frame0, faces, latents = d['frame0'], d['faces'], d['latents']
    count, seed = int(d['frames']), int(d['seed'])
    codec = Codec(Path(a.weights) / 'anchor4d_vae.pt')
    codec.begin(frame0)
    pieces = [frame0[None]]
    for k, z in enumerate(latents):
        pred, _ = codec.decode(pieces[-1][-1], faces, z, WINDOW - 1 if k == 0 else WINDOW, seed + k)
        pieces.append(pred)
    rec = unweld(np.concatenate(pieces)[:count], d['index'])
    if a.npz:
        np.savez_compressed(a.npz, vertices=rec, faces=d['input_faces'])
    if a.out:
        io.save_obj_sequence(a.out, rec, d['input_faces'])
    print(f'{count} frames, {rec.shape[1]} vertices -> {a.out or a.npz}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('encode', help='mesh sequence -> latents')
    e.add_argument('--input', required=True, help='.npz (vertices [T, V, 3], faces) or folder of .obj frames')
    e.add_argument('--out', required=True, help='output .npz')
    e.add_argument('--recon', default=None, help='also write the decoded sequence as .obj frames here')
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--weld-eps', type=float, default=0., help='merge vertices closer than this (0 = exact duplicates)')
    e.add_argument('--no-weld', action='store_true')
    d = sub.add_parser('decode', help='latents -> mesh sequence')
    d.add_argument('--input', required=True, help='.npz written by encode')
    d.add_argument('--out', default=None, help='folder for .obj frames')
    d.add_argument('--npz', default=None, help='.npz with vertices [T, V, 3] and faces')
    for p in (e, d):
        p.add_argument('--weights', default='checkpoints/anchor4d')
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if a.cmd == 'decode' and not (a.out or a.npz):
        raise SystemExit('give --out and / or --npz')
    encode(a) if a.cmd == 'encode' else decode(a)


if __name__ == '__main__':
    main()
