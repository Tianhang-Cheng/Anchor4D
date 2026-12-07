# Training the generator

The generator is a video-conditioned flow transformer over the 512 x 32 anchor latents of one 16-frame window
(`generator/model.py`). It is trained in two stages on latents of the frozen VAE (`anchor4d_vae.pt`):

| stage | what is trained | batch | lr (warmup, then constant) | EMA | steps |
|---|---|---|---|---|---|
| `flow` | x0 flow matching, no correlation reader | 512 | 1e-4 (500) | .9995 | 110k (from R-DMesh) |
| `corr` | adds the correlation reader; half of the windows are trained as the second sampling step | 128 | 1e-4 (300) | .999 | 5k |

Objective: `x_t = t x0 + (1 - t) noise`, the network predicts `x0`, loss = plain MSE in the normalized latent space.
Training draws `t = 0` for 15% of the windows (pure noise, only the video is informative), else
`t = sigmoid(N(-1, 1.5))`; the Wan features are zeroed for 10% of the windows. In the correlation stage a window is,
with probability 0.5 (and only if its video is kept), turned into the exact second step of inference: the current
model predicts `x0_1` from pure noise (no gradient), `x0_1` is decoded by the frozen VAE at 512 query vertices, the
point-tracking correlations around the pixels where those vertices project are read, and the model is trained at
`x_t1 = noise + t1 (x0_1 - noise)`, `t1 = 0.269`, with these correlation tokens. AdamW (weight decay 0.01), gradient
clipping at 1, FP32 weights with TF32 matmuls.

All commands run from the repository root with the inference environment (`aa`).

## 1. Data

One entry per clip in a JSON list (relative paths are resolved against the list's folder):

```json
[{"name": "clip_0001", "mesh": "clip_0001/mesh.npz", "frames": "clip_0001/frames", "camera": "clip_0001/camera.json",
  "split": "train", "weight": 1.0, "seed": 0}]
```

- `mesh.npz`: `vertices` [T, V, 3] (world coordinates, fixed topology) and `faces` [F, 3]. Weld the mesh first
  (`mesh_io.weld`): the VAE reads connectivity, and UV seams would cut the surface into pieces.
- `frames/`: T square RGBA images (png / webp), the object over a transparent background; frame i shows mesh frame i.
- `camera.json`: static camera in the NeRF-synthetic convention, as for `scripts/infer.py`.
- `split`: `train` or `eval`; `weight`: sampling weight of the clip, shared by its windows.

Our processed training clips are in this format on Hugging Face (see [`../README.md`](../README.md)). To try the
pipeline on a few clips, `demo_clips.py` converts clips of the evaluation set
(`hf download TianhangCheng7/Anchor4D-Eval --repo-type dataset --local-dir data/anchor4d_eval`) into this format:

```bash
python train/generator/demo_clips.py --package data/anchor4d_eval/gen --out data/gen_demo \
    --train eval500_000 eval500_092 eval500_401 --eval eval500_085
```

## 2. Cache

```bash
python train/generator/prepare.py encode --clips data/gen_demo/clips.json --out data/gen_cache [--shard 0/4]
python train/generator/prepare.py finalize --out data/gen_cache
```

(`encode --no-wan` stores latents only; add the video features later with `prepare.py wan` + `wan-merge`, as for the
downloaded cache.) `encode` cuts every clip into 16-frame windows starting every 8 frames and stores per window the VAE latent
(reference = the window's first frame, normalized by its own bounding box; encoder mean), the reference-only static
latent, the anchor positions, the camera projector and the Wan2.2 features of the 16 frames (`parts/<clip>.npz`;
run one shard per GPU, finished clips are skipped). `finalize` merges them into `columns.npy`, `wan.npy` (1.5 MB per
window), `windows.jsonl`, `normalization.pt` (per-channel statistics of the training windows) and `clips.json`
(see `data.py`). The correlation stage additionally reads the meshes and frames of the clips while training (query
vertices, ground truth, tracker frames), so keep them in place.

## 3. Train

The generator is fine-tuned from the released [R-DMesh](https://github.com/Tencent-Hunyuan/R-DMesh) DiT
(`ckpts/rf_model/rdmeshdit/rf_epoch_f.pth`): its 12 blocks are expanded to 24 with function-preserving inserted blocks
(`initialize.py`). First the `flow` stage, then the `corr` stage from its last checkpoint:

```bash
torchrun --standalone --nproc_per_node 2 train/generator/train.py --stage flow --cache data/gen_cache \
    --init rdmesh --init-path checkpoints/R-DMesh/rf_epoch_f.pth --out runs/gen_flow --steps 110000
torchrun --standalone --nproc_per_node 2 train/generator/train.py --stage corr --cache data/gen_cache \
    --init checkpoint --init-path runs/gen_flow/checkpoint_s110000.pt --out runs/gen_corr --steps 5000
```

With your own VAE (for example `vae_ema.pt` from [`../vae`](../vae/README.md)), make a folder with it renamed to
`anchor4d_vae.pt`, the released `anchor4d_generator.pt` (only its point-tracker weights are read) and
`wan_context_null.pt`, and pass that folder as `--weights` to `prepare.py encode` and to both stages.

The correlation stage writes `anchor4d_generator.pt` (EMA weights, same format as the release) at the end; put it next
to `anchor4d_vae.pt` and `wan_context_null.pt` to use it with `scripts/infer.py --weights`.

Options: `--batch / --micro` (global batch and per-GPU micro-batch; gradient accumulation fills the difference),
`--lr`, `--warmup`, `--ema`, `--steps`, `--workers`, `--eval-limit`, `--resume` (continues from `latest.pt`),
`--norm cache` (use the cache's latent statistics instead of the initial weights'; always the case for `rdmesh`).
Each run writes `config.json`, `curve.jsonl`, `status.json`, `eval_s*.json`, `checkpoint_s*.pt` and `latest.pt`.
Evaluation (EMA weights, fixed noise per window): latent MSE of the one-step and the Euler-4 sample in the flow stage;
endpoint error at 512 vertices of the one-step sample and of the second step without / with correlation in the
correlation stage.

Memory and time (RTX PRO 6000, 2 GPUs): flow stage, micro-batch 64: 43 GB per GPU, 1.6 s per step (110k steps take
about 49 h on 2 GPUs, 25 h on 4, 14 h on 8); correlation stage, micro-batch 16: 19 GB per GPU, 2.2 s per step plus data loading (the correlation inputs need the
reference geometry of every window, computed on the CPU by the loader workers; use 12-24 workers per GPU).

## Notes

- The released weights were fine-tuned from the same R-DMesh DiT with this recipe, along a longer chain of development
  stages of about the same total budget. Results of single runs of the two stages above (on the released VAE and on a
  VAE trained from scratch) are in [`../README.md`](../README.md#reproduction).
- The paper runs also trained a small auxiliary head on the detached last hidden state (it never influenced the
  generator's prediction and is not part of the released model). Its gradient counted in the gradient-norm clipping,
  so removing it changes the clipping factor on the steps where the norm exceeds 1 (about 10% of the flow-stage steps
  of the paper run); training without it is therefore close to, but not bit-identical with, the paper run.
- Data loading for the correlation stage draws a fresh set of query and loss vertices every time a window is used.
