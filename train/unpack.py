#!/usr/bin/env python3
"""Extract the clip shards of the downloaded training data (clips/part_NNNN.tar) in place.

  python train/unpack.py data/anchor4d_train [--keep]

Each shard holds whole clip folders (clips/<name>/mesh.npz, clips/<name>/<view>/frames/, camera.json); extracted
shards are deleted unless --keep is given. Running it again only extracts shards that are still there.
"""
import argparse
import tarfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root')
    ap.add_argument('--keep', action='store_true', help='keep the .tar files')
    a = ap.parse_args()
    root = Path(a.root)
    shards = sorted((root / 'clips').glob('part_*.tar'))
    if not shards:
        print(f'no shards in {root / "clips"}')
    for i, shard in enumerate(shards):
        with tarfile.open(shard) as t:
            t.extractall(root, filter='data')
        if not a.keep:
            shard.unlink()
        print(f'[{i + 1}/{len(shards)}] {shard.name}', flush=True)


if __name__ == '__main__':
    main()
