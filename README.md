# Anchor4D: Geodesic-Aware Attention for Video-Driven Mesh Animation

<p align="center">
  <a href="https://arxiv.org/abs/2612.01125"><img src="https://img.shields.io/badge/arXiv-2612.01125-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://tianhang-cheng.github.io/Anchor4D/"><img src="https://img.shields.io/badge/Project-Page-1f72b8?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/TianhangCheng7/Anchor4D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Anchor4D-ffc107" alt="Weights"></a>
  <a href="https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Eval"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-Eval-ff9800" alt="Evaluation data"></a>
  <a href="https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Train"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-Train-ff9800" alt="Training data"></a>
  <a href="https://tianhang-cheng.github.io/Anchor4D/data/"><img src="https://img.shields.io/badge/Anchor4D--Syn-Data%20Preview-c0532b" alt="Anchor4D-Syn data preview"></a>
</p>

![Anchor4D](assets/teaser.jpg)

Anchor4D animates a given triangle mesh from a video: the topology stays fixed, the output is the position of every
vertex in every frame. A mesh-sequence VAE compresses each 16-frame window into 512 anchor latents with geodesic-aware
attention; a video-conditioned flow transformer generates these latents from Wan2.2 video features, the camera and
point-tracking correlations.

## Contents

| Task | Input | Entry point |
|---|---|---|
| [Video-driven mesh animation](#animate-a-mesh-with-a-video) | mesh, RGBA video, camera (or fit one: `scripts/fit_camera.py`) | `scripts/infer.py` |
| [Real video → 4D](#real-video--4d) | casual video (moving camera allowed) | `scripts/realvideo/` |
| [Text / image / 3D asset → 4D](#text--image--3d-asset--text--4d) | text, image or 3D asset + text prompt | `scripts/text_to_4d/` |
| [Mesh sequence compression](#compress-a-mesh-sequence) | mesh sequence with fixed topology | `scripts/compress.py` |
| [Evaluation](#evaluation) / [Training](#training) | benchmark / training data | `scripts/eval/`, `train/` |
| [Training data preprocessing](train/preprocess/README.md) | animated 3D assets (glb / gltf / fbx) | `train/preprocess/` |

## Quick start

```bash
conda env create -f environment.yml && conda activate aa       # Python 3.11, PyTorch 2.7, CUDA 12.8 wheels
hf download TianhangCheng7/Anchor4D --include "anchor4d/*" --local-dir checkpoints   # 0.8 GB
python scripts/download_wan.py --out checkpoints/Wan2.2-TI2V-5B                      # 12.6 GB
hf download TianhangCheng7/Anchor4D --include "examples/*" --local-dir .
bash -c "$(cat examples/penguin_girl/command.txt)"                                   # -> outputs/penguin_girl
```

- Without conda: `uv venv --python 3.11 && uv pip install -r requirements.txt --index-strategy unsafe-best-match`.
  For another CUDA version, install the matching `torch==2.7.0` / `torchvision==0.22.0` wheels first.
- Only the VAE encoder and the first 11 transformer blocks of Wan2.2-TI2V-5B are used (a frozen video encoder);
  `download_wan.py` downloads just the files that hold them.
- Inference needs about 10 GB of GPU memory for a 120K-vertex mesh and takes a few seconds per 64-frame clip.

## Animate a mesh with a video

```bash
python scripts/infer.py --mesh mesh.obj --frames frames/ --camera camera.json --out outputs/my_clip [--obj]
```

- `--mesh`: the object at frame 0 (obj / ply / glb, ...), in world coordinates. Vertices at the same position are
  welded (UV seams split them in most exported meshes); `--weld-eps` merges near-duplicates.
- `--frames`: at least 16 square RGBA frames (png / webp), the object over a transparent background. Clips of any length
  are processed in overlapping 16-frame windows.
- `--camera`: a static camera in the NeRF-synthetic convention,
  `{"camera_angle_x": <horizontal FOV, radians>, "transform_matrix": <4x4 camera-to-world, OpenGL axes>}`.
  No camera? `scripts/fit_camera.py` fits one from the mesh and the first frame's mask (the mesh must be in the pose
  of the first frame):

  ```bash
  python scripts/fit_camera.py --mesh mesh.obj --frames frames/ --out camera.json [--up y] [--fov 0.69]
  ```

  It needs [nvdiffrast](https://github.com/NVlabs/nvdiffrast) and also writes `camera_overlay.png` (mesh silhouette
  over the mask) to check the fit. On three examples the fitted
  camera was within 0.2–2° of the true one, and the animation moved by 0.2–1.0% of the object size.
- Output: `animation.npz` with `vertices` [T, V, 3] (world coordinates, input vertex order) and `faces`; `--obj` also
  writes one .obj per frame.
- Sampling uses 4 Euler steps; `--seed` changes the sample.

## Examples

33 examples, each with the frame-0 mesh, the RGBA video, the camera, the exact command (`command.txt`), the expected
output (`reference.npz`; ours match it exactly) and credits. GIFs: input video (left) and our output from the input
camera with camera-space normal shading (right); long clips are subsampled to 64 frames (`mannequin_dancer`: its first
256 frames).

| example | frames | input | input video / our output |
|---|---|---|---|
| `penguin_girl` | 128 | image -> mesh, generated dance video | <img src="assets/examples/penguin_girl.gif" width="360"> |
| `calico_cat_mug` | 64 | text -> generated video -> frame-0 mesh (two objects) | <img src="assets/examples/calico_cat_mug.gif" width="360"> |
| `robot_backflip` | 128 | 3D asset + generated video (slow backflip) | <img src="assets/examples/robot_backflip.gif" width="360"> |
| `mannequin_dancer` | 512 | video -> frame-0 mesh | <img src="assets/examples/mannequin_dancer.gif" width="360"> |
| `slot_machine` | 64 | synthetic: articulated object (Articraft) | <img src="assets/examples/slot_machine.gif" width="360"> |
| `skeleton_warrior` | 64 | synthetic: skinned character (Objaverse) | <img src="assets/examples/skeleton_warrior.gif" width="360"> |
| `peasant_girl` | 64 | synthetic: skinned character (TexVerse) | <img src="assets/examples/peasant_girl.gif" width="360"> |
| `domino_chain` | 64 | synthetic: multi-body simulation (Anchor4D-Syn) | <img src="assets/examples/domino_chain.gif" width="360"> |


The synthetic examples come from the evaluation set and also include `ground_truth.npz`; their commands use the clip's
seed and `--no-weld` (dataset meshes keep intentionally separate vertices), as in the benchmark.

The 29 applications of the [project page](https://tianhang-cheng.github.io/Anchor4D/) are examples too, with their
raw inputs in `input/` (image, text or 3D asset, MiniMax-H3 first frame and video, `prompt.json`) for
[`scripts/text_to_4d`](scripts/text_to_4d/README.md).

<details>
<summary>List of the 29 application examples</summary>

| example | input | frames | what happens |
|---|---|---|---|
| `knight_strike` | 3D asset + text | 64 | The knight raises his sword and strikes down |
| `robot_backflip` | 3D asset + text | 128 | The robot does a slow backflip |
| `ceiling_fan` | 3D asset + text | 128 | The fan blades slowly spin |
| `enamel_pot` | 3D asset + text | 64 | The lid lifts off the pot |
| `castle_door` | 3D asset + text | 64 | Both doors swing open |
| `penguin_girl` | image + text | 128 | The girl twists, raises her flippers, bends and points |
| `car_crash` | image + text | 128 | The red car drives into the blue car |
| `astronaut_horse` | image + text | 128 | The horse walks forward as the astronaut waves |
| `paper_crane` | image + text | 64 | A paper crane flaps its wings |
| `robot_spider` | image + text | 128 | The spider steps in place and turns to its side |
| `flag_wave` | image + text | 64 | A flag waves in the wind |
| `monstera_sway` | image + text | 128 | The monstera leaves sway in a breeze |
| `yellow_flower` | image + text | 128 | A yellow flower slowly closes into a bud |
| `jump_shot` | image + text | 128 | A player releases a jump shot |
| `plush_hiphop` | image + text | 128 | A plush toy does a hip-hop dance in place |
| `calico_cat_mug` | text | 64 | A cat taps a mug and tips it over |
| `corgi_wag` | text | 64 | A corgi wags its tail and turns its head |
| `rabbit_sit_up` | text | 64 | A rabbit sits up and twitches its ears |
| `goldfish_tail` | text | 64 | A goldfish swishes its tail |
| `dog_shake` | text | 64 | A dog sits, then lifts a front paw to shake hands |
| `robot_arm_pick` | text | 128 | A robot arm picks up the red cube and places it on the green mat |
| `mannequin_dancer` | video | 512 | A mannequin dances |
| `basketball_dribble` | video | 256 | A man dribbles a basketball |
| `sunglasses_fold` | video | 48 | One temple arm of the sunglasses folds in |
| `waffle_maker` | video | 48 | The lid of a waffle maker closes |
| `whale_sweater_girl` | video | 16 | A girl in a whale sweater sways and wags her tail |
| `desk_lamp` | video | 16 | A desk lamp turns its head toward the camera |
| `wipes_lid` | video | 48 | The lid of a wipes canister closes |
| `crocodile_boxes` | video | 80 | A crocodile walks toward the camera carrying two boxes |

</details>

## Applications

### Text / image / 3D asset + text → 4D

`scripts/text_to_4d/` renders a mesh (a 3D asset, or a textured mesh built from an image or from the first frame of
a text-to-video clip) from a front camera on white, lets [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
animate this first frame from a text prompt, and runs Anchor4D on the video. See
[scripts/text_to_4d/README.md](scripts/text_to_4d/README.md).

### Real video → 4D

`scripts/realvideo/` turns a real video (moving camera allowed) into the inputs above: camera estimation, object masks,
completion of occluded object parts, frame-0 mesh reconstruction (Hi3D), and then runs Anchor4D in a virtual camera.
Each stage uses the upstream project's own environment. See [scripts/realvideo/README.md](scripts/realvideo/README.md).

### Compress a mesh sequence

The VAE alone compresses a mesh sequence (same vertices and faces in every frame): frame 0 is kept as it is, every
following 16-frame window becomes one 32 KB latent (512 × 32 float16), whatever the vertex count.

```bash
python scripts/compress.py encode --input clip.npz --out clip.a4d.npz   # or --input a folder of .obj frames
python scripts/compress.py decode --input clip.a4d.npz --out decoded_obj/ [--npz decoded.npz]
```

`encode` prints the size and the reconstruction error; `decode` gives exactly this reconstruction (each window is
decoded from the previous decoded frame, as in the [VAE reconstruction](#vae-reconstruction) benchmark).

## Evaluation

The evaluation data is on [TianhangCheng7/Anchor4D-Eval](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Eval).
Log in to Hugging Face and accept the agreement on the dataset page once, then run `hf auth login` before downloading.
Each clip holds the frame-0 mesh, the RGBA video, the camera, the per-clip seed, the ground-truth vertices, surface
samples and the two scoring cameras. DeformingThings4D and ARCTIC may not be redistributed: for their clips the
dataset has a recipe, and `scripts/eval/rebuild_restricted.py` rebuilds the identical clips from your own official
download (for ARCTIC the input videos too: the dataset holds only the pixels a video model completed).

Inference is deterministic for a given input, seed and GPU software stack. The benchmark feeds each clip exactly as in
the paper; rescaling or re-exporting the inputs changes floating-point rounding and gives a slightly different sample.

### Video → 4D

500 clips from seven sources (Articraft, Objaverse, TexVerse, DeformingThings4D, our simulated Anchor4D-Syn,
4DCodeBench, ARCTIC):

```bash
python scripts/eval/run_benchmark.py --package data/anchor4d_eval/gen --out outputs/eval   # --shard i/n to split over GPUs
python scripts/eval/score.py --package data/anchor4d_eval/gen --pred outputs/eval
```

| | EPE | EPE-2D | Normal | Accel | CD | IoU (novel view) | Time (s) |
|---|---|---|---|---|---|---|---|
| Anchor4D (released, `anchor4d/`) | 5.01 | 9.3 | 12.1 | 0.333 | 2.20 | 76.3 | 4.4 |
| Reproduced, generator only (`reproduced/generator_only/`) | 4.94 | 9.2 | 12.0 | 0.337 | 2.17 | 76.7 | same |
| Reproduced, VAE + generator (`reproduced/vae_and_generator/`) | 4.99 | 9.5 | 12.6 | 0.340 | 2.12 | 76.2 | same |

The two "Reproduced" rows are models we trained ourselves with the released training code ([`train/`](train/README.md))
and training data (Anchor4D-Train), to check that the release reproduces our results: both are on par with the
released model (EPE 4.94 / 4.99 vs 5.01).

<details>
<summary>Metrics and the reproduced weights</summary>

Metrics are clip means; positions in units of the frame-0 bounding-box longest edge: EPE (x100), EPE-2D (pixels at
512), Normal (degrees), Accel (x100), Chamfer (x100), silhouette IoU in the input and in a held-out view (%). All 500
clips (DeformingThings4D and ARCTIC rebuilt as above).

The `reproduced/` weights are on the [weights page](https://huggingface.co/TianhangCheng7/Anchor4D), trained with the
code in [`train/`](train/README.md); same architecture and speed as the released model.
`reproduced/generator_only/` = the released VAE + a generator trained on its latents (`flow` 110k + `corr` 5k from
the R-DMesh DiT); `reproduced/vae_and_generator/` = a VAE trained from random initialization + the same generator
schedule on its latents.

</details>

### VAE reconstruction

464 clips; each 16-frame window is encoded from the ground truth and decoded from the previous decoded frame, only
frame 0 is given:

```bash
python scripts/eval/run_reconstruction.py --package data/anchor4d_eval/recon --out outputs/recon
python scripts/eval/score.py --task recon --package data/anchor4d_eval/recon --pred outputs/recon
```

| | EPE | Last | EPE-Max | Normal | Edge | CD-L1 | IoU (novel view) | CTE |
|---|---|---|---|---|---|---|---|---|
| Anchor4D (C=32, released) | 0.405 | 0.661 | 1.95 | 3.74 | 2.35 | 0.286 | 95.9 | 0.287 |
| Reproduced VAE, trained from scratch (the VAE of `reproduced/vae_and_generator/`) | 0.373 | 0.812 | 1.92 | 3.87 | 2.39 | 0.245 | 96.3 | 0.317 |

The reproduced VAE was trained by us from random initialization with the released training code and data (`train/vae/configs/scratch.json`), as a check of the release. Only the VAE is used here; `reproduced/generator_only/` has no VAE of its own (it uses the released one).

### Real videos

49 real videos: 21 from DAVIS, 6 from the DyCheck iPhone set and 22 from PhysTwin (`real/` of the evaluation data).
Each clip holds the inputs the paper used (the completed RGBA video, the camera of every frame and the frame-0 mesh,
made by [`scripts/realvideo`](scripts/realvideo/README.md)) and the measured ground truth: dense 2D tracks of the input
video, and 3D point tracks for DyCheck (lifted with the iPhone LiDAR depth) and PhysTwin (multi-view).

```bash
python scripts/eval/run_real.py --package data/anchor4d_eval/real --out outputs/real   # --shard i/n
python scripts/eval/score_real.py --package data/anchor4d_eval/real --pred outputs/real
```

| | track error (%) | PCK@5 | IoU | 3D displacement error (mm) |
|---|---|---|---|---|
| DAVIS (21) | 3.75 | 84.2 | 69.9 | – |
| DyCheck (6) | 3.27 | 83.1 | 80.2 | 52.9 |
| PhysTwin (22) | 1.38 | 95.7 | 80.1 | 32.0 |

<details>
<summary>Metrics</summary>

Track error: each 2D track starts on the frame-0 mesh surface; the predicted surface point is projected with the input
camera and compared with the track where the tracker marks it visible, in % of the frame-0 mask-box diagonal (PCK@5:
share within 5%). IoU: silhouette of the projected mesh vs. the input alpha (%). 3D displacement error:
||(p_t - p_0) - (g_t - g_0)|| against the GT 3D tracks, after a fixed alignment of the frame-0 mesh to the frame-0 GT.
The paper's real-video table reports DAVIS track error on 20 of these clips (3.9), DyCheck 53.5 mm and PhysTwin
32.0 mm, computed with the model before release; the released weights give the numbers above.

</details>

### R-DMesh fine-tuned

The R-DMesh† baseline: `rdmesh_finetuned/` on the weights page uses the layout of the official
[R-DMesh](https://github.com/Tencent-Hunyuan/R-DMesh) `ckpts` folder; replace the two weight files and run their
inference code.

## Training

See [`train/README.md`](train/README.md): the VAE (`train/vae/`) and the two generator stages (`train/generator/`),
with data preparation scripts and small demos on clips of the evaluation set. The processed training data (204K clips,
VAE latents) is on [TianhangCheng7/Anchor4D-Train](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Train).
The preprocessing code that built it from animated 3D assets (take extraction, windowing, welding, filtering, black
lists, deduplication and Blender rendering) is in [`train/preprocess/`](train/preprocess/README.md).

### Anchor4D-Syn

Our simulated scenes, with 128-frame RGBA videos, cameras, meshes, captions and object ids, are in `anchor4d_syn/` of
[Anchor4D-Train](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Train) (730 training scenes and 411 extra scenes that the paper
does not use) and [Anchor4D-Eval](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Eval) (203 evaluation scenes).
[Preview all scenes](https://tianhang-cheng.github.io/Anchor4D/data/). To get only this part of the training data:

```bash
hf download TianhangCheng7/Anchor4D-Train --repo-type dataset --include "anchor4d_syn/*" --local-dir data/anchor4d_train
```

## Release history

- 2026-12-25: Anchor4D-Syn videos, cameras, captions, object ids and 411 extra scenes; data preview page
- 2026-12-07: full training dataset; text / image / 3D asset + text → 4D (`scripts/text_to_4d`) with the 29
  project-page applications as examples; `scripts/compress.py`; `scripts/fit_camera.py`; real-video
  evaluation (DAVIS, DyCheck, PhysTwin); data preprocessing code (`train/preprocess/`: animated assets → clips,
  black lists, deduplication, rendering)
- 2026-12-06: training code
- 2026-11-23: inference code, weights and examples; evaluation code and data (video → 4D, VAE reconstruction);
  real-video pipeline; R-DMesh fine-tuned weights

## License

The code in this repository is released under the Apache License 2.0 (see [LICENSE](LICENSE)); third-party parts keep
their licenses, listed in [NOTICE](NOTICE). The weights have their own terms, listed on the
[weights page](https://huggingface.co/TianhangCheng7/Anchor4D): copyright of R-DMesh (its architecture and released
weights, which initialize our generator) belongs to the R-DMesh authors.

## Acknowledgements

We build on [R-DMesh](https://github.com/Tencent-Hunyuan/R-DMesh), [AnimateAnyMesh](https://github.com/JarrentWu1031/AnimateAnyMesh),
[Wan2.2](https://github.com/Wan-Video/Wan2.2) and [AllTracker](https://github.com/aharley/alltracker).
The text / image / 3D asset applications use [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (via
[ComfyUI](https://github.com/Comfy-Org/ComfyUI)), [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2),
[Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), [Hi3D](https://github.com/hi3d-official/Hi3Dv1.0),
[BiRefNet](https://github.com/ZhengPeng7/BiRefNet) and, optionally, [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects).

This project is supported by NSF Awards #2331878, #2340254, #2312102, #2414227, and #2404385. We greatly appreciate
the NCSA for providing computing resources.

## Citation

```bibtex
@article{cheng2026anchor4d,
  title={Anchor4D: Geodesic-Aware Attention for Video-Driven Mesh Animation},
  author={Cheng, Tianhang and Wang, Shenlong},
  journal={arXiv preprint arXiv:2612.01125},
  year={2026}
}
```
