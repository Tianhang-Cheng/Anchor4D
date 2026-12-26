# Training

Anchor4D has two trained parts; train them in this order:

1. **VAE** ([`vae/`](vae/README.md)): compresses a 16-frame window of a mesh sequence into 512 anchor latents of 32
   channels. Input: animated meshes with fixed topology.
2. **Generator** ([`generator/`](generator/README.md)): predicts those latents from the video, the camera and
   point-tracking correlations, on top of the frozen VAE. Two stages: `flow` (flow matching) then `corr` (adds the
   correlation reader). Input: the same animated meshes plus RGBA renderings and the camera.

The generator is fine-tuned from the released R-DMesh DiT (`flow` 110k steps, then `corr` 5k steps). The VAE trainer
fine-tunes from the released VAE weights (the recipe of the paper model's final stage) or starts from random
initialization (details in its README). [Reproduction](#reproduction) compares models trained with this code to the
released weights.

Our processed training data, in the input format of the two trainers below, is on Hugging Face:
[TianhangCheng7/Anchor4D-Train](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Train). Each README shows how to build that format from your own animated meshes, and a demo
that runs on a few clips of the evaluation set ([Anchor4D-Eval](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Eval)).
To build the same kind of data from your own animated assets (.glb / .fbx ...), use
[`preprocess/`](preprocess/README.md): the scripts that made Anchor4D-Train (take extraction and windowing, welding,
filters, black lists, deduplication, Blender rendering).

## Using the processed training data

Accept the agreement on the dataset page once and run `hf auth login` first.

```bash
hf download TianhangCheng7/Anchor4D-Train --repo-type dataset --local-dir data/anchor4d_train
python train/unpack.py data/anchor4d_train
# optional, after your DeformingThings4D access is approved:
python train/rebuild_dt4d.py --data data/anchor4d_train --dt4d <DeformingThings4D root>
# Wan2.2 video features for the generator (not included; one shard per GPU, then merge):
python train/generator/prepare.py wan --cache data/anchor4d_train/latents --shard 0/4   # ... 3/4
python train/generator/prepare.py wan-merge --cache data/anchor4d_train/latents
```

Then pass `--records data/anchor4d_train/vae/records.jsonl` to the VAE trainer and
`--cache data/anchor4d_train/latents` to both generator stages.

| | steps | global batch | GPUs | time |
|---|---|---|---|---|
| VAE (`configs/finetune.json`) | 31K | 12 clip draws | 1 | about 16 h |
| generator `flow` (from R-DMesh) | 110K | 512 windows | 2 / 4 | about 49 h / 25 h |
| generator `corr` | 5K | 128 windows | 2 / 4 | about 3.1 h / 2.1 h |

## Reproduction

To verify the release, we trained two models ourselves with exactly this code and the downloadable training data, and
release their weights in the
[model repo](https://huggingface.co/TianhangCheng7/Anchor4D) under `reproduced/`:

| folder | VAE | generator |
|---|---|---|
| `reproduced/generator_only/` | released `anchor4d_vae.pt` | `flow` 110k + `corr` 5k on the latents of the released VAE |
| `reproduced/vae_and_generator/` | `vae/configs/scratch.json` (random initialization, 200k steps) | the same two stages on the latents of this VAE |

Both generators start from the R-DMesh DiT and use the same schedule; they differ only in the VAE. The first is what
you get by training the generator on the downloaded latents (which are encoded with the released VAE). The second
also retrains the VAE, so the latents are re-encoded with it (`prepare.py encode --weights <folder with your VAE>`)
before the generator stages. Each folder is a complete weights folder (`anchor4d_vae.pt`, `anchor4d_generator.pt`,
`wan_context_null.pt`): pass it as `--weights` to `scripts/infer.py` or `scripts/eval/run_benchmark.py`.

Video-to-4D benchmark (all 500 clips, `scripts/eval/run_benchmark.py` + `score.py`, Euler 4 steps + correlation;
units as in the main README; the DeformingThings4D and ARCTIC clips are rebuilt from the official downloads with
`scripts/eval/rebuild_restricted.py`):

| | EPE | EPE-2D | Normal | Accel | CD | IoU (novel view) |
|---|---|---|---|---|---|---|
| Released `anchor4d/` | 5.01 | 9.3 | 12.1 | 0.333 | 2.20 | 76.3 |
| `reproduced/generator_only/` | 4.94 | 9.2 | 12.0 | 0.337 | 2.17 | 76.7 |
| `reproduced/vae_and_generator/` | 4.99 | 9.5 | 12.6 | 0.340 | 2.12 | 76.2 |

VAE reconstruction of the `vae_and_generator` VAE: see [`vae/README.md`](vae/README.md#how-the-released-vae-was-trained).
