# Training the anchor VAE

The VAE maps one window of a mesh sequence (a reference mesh + the 16 following frames) to 512 anchor latents of
32 channels and back. This folder trains it; the model itself is `vae/model.py` (inference), extended for batched
training in `train/vae/model.py` with exactly the same parameters.

| file | content |
|---|---|
| `prepare_data.py` | animated meshes (`.npz`: `vertices [T, V, 3]`, `faces [F, 3]`) -> `records.jsonl` + welded trajectories |
| `data.py` | clip draws, 16-frame windows, normalization, surface samples, reference-mesh topology |
| `model.py` | batched encoder / decoder, posterior sampling, KL |
| `losses.py` | reconstruction, KL, edge-length, anchor-parameter and latent-continuity losses |
| `train.py` | training loop (one GPU or `torchrun`), EMA, checkpoints, validation |
| `configs/finetune.json` | the final training stage of the released VAE |
| `configs/scratch.json` | the schedule from random initialization |

## Data

Any set of animated triangle meshes with per-vertex correspondence over time works: skinned characters, articulated
objects, simulations. One `.npz` per clip:

- `vertices` `[T, V, 3]`: positions per frame, the same vertex order in every frame, `T >= 16`, any scale or units;
- `faces` `[F, 3]`: one triangulation for all frames;
- `rotations` `[n, 3, 3]` (optional): view rotations; training draws one per sample and uses `x @ rotation`. We used
  the camera-aligned frames of the views each clip was rendered from, so that the VAE sees the coordinates the
  generator works in. Without it the clip is used in its own frame.

```bash
python train/vae/prepare_data.py --inputs "data/clips/*.npz" --out data/vae --eval-fraction 0.01
```

This merges vertices that coincide in every frame (exported meshes split them at UV / normal seams; the VAE reads mesh
connectivity), drops degenerate faces, skips unusable clips, and writes `data/vae/trajectories/*.npz` plus
`data/vae/records.jsonl`. One record:

```json
{"name": "clip_0001", "trajectory": "/abs/path/trajectories/clip_0001.npz", "split": "train",
 "frames": 64, "vertices": 6595, "sampling_weight": 1.0,
 "views": [{"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "scale": 1.0}]}
```

`sampling_weight` sets how often a clip is drawn (we used 5 for a small set of hand-made clips, 1 otherwise).
Everything else is computed on the fly by the data loader, for every window: the window frames, the normalization,
8192 tracked surface samples, and the topology of the window's reference mesh (`vae/topology.py`: connected
components, 128 geodesic landmarks, 512 anchors, exact in-component vertex-to-anchor geodesics). The geodesics take a
few seconds for large meshes, hence the many loader workers (`--workers`, 20 by default).

### Windows

One sample is one clip draw: a frame stride `s` in {1, 2, 3, 4} (drawn so that every stride gives the same share of
windows) and a length `L` in {16, 32, 48, 64} that fits the clip; frames `r0, r0 + s, ..., r0 + (L - 1) s` are cut
into `L / 16` windows. Window `k` is a reference frame plus 16 targets: frame 0 + frames 1..15 (and 15 again) for
`k = 0`, frame `16k - 1` + frames `16k .. 16k + 15` after that, i.e. the ground-truth version of the chained windows
used at inference. Each window is centred on its reference's bounding box and scaled so that the clip's first sampled
frame has a longest bounding-box edge of 1. Our training set had 204K clips of 32 to 240 frames (most 64).

## Training

Fine-tune from the released weights with the recipe of the paper model's final training stage:

```bash
hf download TianhangCheng7/Anchor4D --include "anchor4d/*" --local-dir checkpoints
python train/vae/train.py --config train/vae/configs/finetune.json --records data/vae/records.jsonl \
    --init checkpoints/anchor4d/anchor4d_vae.pt --out runs/vae_finetune --compile
```

From random initialization (200K steps: 150K at lr 5e-5, then a linear decay to 0):

```bash
python train/vae/train.py --config train/vae/configs/scratch.json --records data/vae/records.jsonl \
    --out runs/vae_scratch --compile
```

Several GPUs: `torchrun --standalone --nproc_per_node N train/vae/train.py ... --grad-accum 12/N` keeps the global
batch (12 clip draws per step); each step's windows are dealt to the GPUs by estimated cost and the gradient is the
mean over all windows of the step. Continue an interrupted run with the same command plus `--resume`.

Recipe (`configs/finetune.json`): AdamW (lr 2e-5, weight decay 0.01; the geodesic-bias scalars lr 1e-3, no decay),
100 warm-up steps, gradient clipping at 1, EMA 0.99, 12 clip draws per step packed into sub-batches of at most 128K
padded vertices, bf16 autocast. Loss per window = sample reconstruction (mean Euclidean distance) + 5e-5 KL
+ 0.2 edge-length log ratio + 0.5 anchor translation + 0.04 anchor linear part + 0.15 latent continuity
(`losses.py`). 31K steps take about 16 h on one 96 GB RTX PRO 6000 (about 1.9 s per step with `--compile`); peak memory
is about 46 GB with meshes of up to 200K vertices (lower `--batch-budget` on smaller GPUs).

Outputs in `--out`: `metrics.jsonl` (losses every `--log-every` steps), `eval.jsonl` (validation vertex error on the
first window of up to `--val-clips` held-out clips, in the normalized units, every `--eval-every` steps),
`checkpoint.pt` (latest, for `--resume`), `checkpoint_sNNNNNN.pt` / `_ema.pt` every `--keep-every` steps, and at the
end `vae_ema.pt`, the EMA weights in the format of the released `anchor4d_vae.pt` (load it with `vae.codec.Codec`).

### How the released VAE was trained

The released weights come from several consecutive stages, each warm-started from the previous one's weights, while
the architecture and losses were developed (in order: the base model, then polar-decomposed anchor rotations, the
Laplace geodesic bias, the geodesic bias in the decoder trunk, and finally the edge-length and latent-continuity
losses), about 135K steps in total. `configs/finetune.json` is the last stage (31K steps). `configs/scratch.json`
trains the final architecture and losses from random initialization in one run (about 18 h on six 96 GB RTX PRO 6000
GPUs, `--grad-accum 2`). Results on the 464-clip reconstruction benchmark
(`scripts/eval/run_reconstruction.py` + `score.py --task recon`; positions x100 of the frame-0 bounding-box longest
edge, Normal in degrees):

| VAE | EPE | EPE-Max | Normal | Edge |
|---|---|---|---|---|
| Released `anchor4d_vae.pt` | 0.405 | 1.95 | 3.74 | 2.35 |
| `configs/scratch.json` | 0.373 | 1.92 | 3.87 | 2.39 |

The `configs/scratch.json` VAE of this table is released as `reproduced/vae_and_generator/anchor4d_vae.pt`; the generator
trained on it is compared in [`../README.md`](../README.md#reproduction).

## Demo

```bash
hf download --repo-type dataset TianhangCheng7/Anchor4D-Eval --include "gen/clips/eval500_00*" --local-dir data/anchor4d_eval
python train/vae/prepare_data.py --inputs "data/anchor4d_eval/gen/clips/eval500_00*.npz" --key gt --out data/vae_demo \
    --eval-fraction 0.2
python train/vae/train.py --config train/vae/configs/finetune.json --records data/vae_demo/records.jsonl \
    --init checkpoints/anchor4d/anchor4d_vae.pt --out runs/vae_demo --steps 20 --eval-every 10 --workers 4
```
