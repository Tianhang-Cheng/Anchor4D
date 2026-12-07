#!/usr/bin/env python3
"""Run Anchor4D on every clip of the real-video package (real/ of Anchor4D-Eval: DAVIS, DyCheck, PhysTwin) with
scripts/realvideo/generate.py, from the inputs the paper used (completed RGBA video, camera, frame-0 mesh).
Writes <out>/<source>/<clip>/pred.npz (+ gen.json, rgba/).

    python scripts/eval/run_real.py --package data/anchor4d_eval/real --out outputs/real [--shard 0/4]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'realvideo'))
import generate  # noqa: E402
from pipeline import DEFAULT_SEED, Anchor4D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default='checkpoints/anchor4d')
    ap.add_argument('--wan', default='checkpoints/Wan2.2-TI2V-5B')
    ap.add_argument('--only', nargs='*', help='clip ids, e.g. davis/bear')
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args()
    k, n = map(int, a.shard.split('/'))
    pkg = Path(a.package)
    clips = [c for c in json.loads((pkg / 'index.json').read_text())['clips'] if not a.only or c['id'] in a.only][k::n]
    model = Anchor4D(a.weights, a.wan)
    for c in clips:
        out = Path(a.out) / c['id']
        if (out / 'pred.npz').exists():
            continue
        d = pkg / c['id'] / 'input'
        generate.run(SimpleNamespace(rgb=d / 'rgb', alpha=d / 'alpha', camera=d / 'camera.npz', mesh0=d / 'mesh0.npz',
                                     out=out, seed=DEFAULT_SEED), model)
        print(c['id'], flush=True)


if __name__ == '__main__':
    main()
