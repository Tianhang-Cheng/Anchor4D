# Text / image / 3D asset + text → 4D

A video model makes the driving video, Anchor4D animates the mesh with it. All three inputs end in the same steps:
the mesh is rendered from a known front camera on white, [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
turns this first frame and a text prompt into a video, and `scripts/infer.py` animates the mesh with the video and
that camera. Each stage is one script and runs in the environment of the project it calls; `run.py` chains them.

| input | stages |
|---|---|
| 3D asset + text | render → video → matte → animate |
| image + text | cutout → coarse → refine → paint (or `sam3d` with `--mesh sam3d`) → render → video → matte → animate |
| text | t2v → (its first frame as the image) cutout → … → animate |

| stage | script | environment / model |
|---|---|---|
| t2v | `h3.py` (no first frame) | a ComfyUI server with MiniMax-H3 (below) |
| cutout | `cutout.py` | [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) (transformers + kornia + timm) |
| coarse | `coarse.py` | [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) (`tencent/Hunyuan3D-2`, dit-v2-0) |
| refine | `refine.py` | [Hi3D v1.0](https://github.com/hi3d-official/Hi3Dv1.0) |
| paint | `paint.py` | [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) `hy3dpaint` |
| sam3d (`--mesh sam3d`, instead of coarse / refine / paint) | `sam3d.py` | [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) |
| render | `render_asset.py` | `bpy` (`pip install bpy`, Python 3.11; Cycles on the GPU) |
| video | `h3.py` (first frame = the render) | ComfyUI + MiniMax-H3 |
| masks | `../realvideo/matte_birefnet.py` (only with `--masks birefnet`) | BiRefNet |
| matte | `matte.py` | Anchor4D |
| animate | `../infer.py` | Anchor4D (weights + Wan2.2, see the main README) |

## Setup

**MiniMax-H3.** Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (its MiniMax-H3 nodes are built in) and put
these files in its `models/` folder:

```bash
hf download Comfy-Org/MiniMax-H3 diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
    text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors vae/minimax_h3_video_vae_fp16.safetensors \
    --local-dir ComfyUI/models
hf download drbaph/MiniMax-H3-Turbo-Lora-ComfyUI experimental/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors \
    --local-dir /tmp/h3lora && mkdir -p ComfyUI/models/loras && \
    mv /tmp/h3lora/experimental/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors ComfyUI/models/loras/
python ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-pinned-memory   # keep it running
```

One 141-frame 768² video takes about 55 s on an RTX PRO 6000. The models are 42 GB on disk; ComfyUI keeps on the GPU
what fits and streams the rest, so a smaller GPU works too (tested down to a 10.5 GB peak, a few seconds slower).
`--disable-pinned-memory` keeps the server at about 5 GB of CPU memory (without it: 45 GB, no faster). Streamed
weights are read from the file system cache; with little free RAM they come from disk, which is slower. After each
video `h3.py` asks the server to unload the models, so it can share the GPU with the other stages (`--keep-loaded`
skips this). Videos made with part of the model streamed differ slightly from fully loaded ones (mean 1–4 / 255).

**Other stages.** Only the 3D asset route needs nothing else than `bpy` in the Anchor4D environment. For images and
text, install BiRefNet, Hunyuan3D-2, Hi3D and Hunyuan3D-2.1 as their READMEs say (one environment each; the Hi3D and
BiRefNet environments of `scripts/realvideo` can be reused) and fill in `config.example.json`. This is how all
examples were made.

Optional, `--mesh sam3d`: [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) replaces Hunyuan3D-2,
Hi3D and Hunyuan3D-2.1 with one environment (install it only if you use it; its checkpoints are gated on Hugging Face).
About 1 min and 24 GB of GPU memory per image instead of about 4 min; the shape is fine, the texture blurrier. Set
`python.sam3d` and `sam3d_repo` in the config.

## Run

```bash
# 3D asset + text
python scripts/text_to_4d/run.py --asset ceiling_fan.obj --elev -30 --dist 1.6 \
    --describe "A black ceiling fan with four long curved black blades and a round frosted glass light in the center, seen from slightly below." \
    --action "The four fan blades slowly rotate together around the vertical center axis at a steady, slow speed." \
    --length 141 --count 128 --out work/fan --config my_config.json

# image + text
python scripts/text_to_4d/run.py --image plush.png --describe "A plush toy ..." --action "It does a hip-hop dance in place." \
    --out work/plush --config my_config.json

# text: the text-to-video prompt should show the whole object on white in a neutral pose
python scripts/text_to_4d/run.py --text "A calico cat sitting next to a white mug, plain white background, ..." \
    --describe "..." --action "The cat taps the mug and tips it over." --out work/cat --config my_config.json
```

- The video prompt is `"Static locked-off camera, fixed framing, plain pure white studio background." + --describe +
  --action + --keep + "Clean and simple: no dust, ... No camera movement, no zoom, no cuts."` (`h3.full_prompt`);
  `--prompt` replaces it. Locked camera and white background are what the next stages assume.
- `--length 73 --count 64` (default) or `--length 141 --count 128`; `--seed` changes the video. Slow motions
  ("In smooth slow motion, ...") and 128 frames work better for fast whole-body motions.
- Camera: `--az` (0 = the front of the image / asset, i.e. the -y side of an asset exported with -z forward and y
  up), `--elev`, `--dist` (times the longest bounding-box side). For an image, the front is the view of the image.
- `--masks birefnet` for white or very light objects (the default alpha takes everything that is not white).
- `--shape-seed`, `--paint-seed`: other shapes / textures for the image routes.
- `--mesh sam3d`: SAM 3D Objects instead of Hunyuan3D-2 + Hi3D + Hunyuan3D-2.1 (see Setup).
- `--from` / `--to`: rerun a range of stages, e.g. `--from video` to try another video seed on the same mesh.

Output: `<out>/gen/animation.npz` (`vertices` [T, V, 3] in the asset's world coordinates, `faces`); the animated
mesh is `<out>/asset/mesh.obj` (welded, decimated to `--faces` triangles), the camera `<out>/asset/camera.json`,
the video `<out>/video/`, the RGBA frames `<out>/frames/`. `logs/` has one log per stage (with the exact command)
and `times.json`; `matte.log` reports the share of frame-0 vertices inside the frame-0 alpha (close to 1 if the
video starts from the render, as it should).

## The examples

The 29 application examples (`hf download TianhangCheng7/Anchor4D --include "examples/*" --local-dir .`, list in the
main README) hold what each stage got: `input/prompt.json` (video prompt, seed, length, frames used, render camera,
and for text examples the text-to-video prompt and seed), `input/first_frame.png`, `input/video.mp4`, and
`input/asset/asset.obj` (3D asset examples), `input/image.*` (image examples) or `input/t2v_frame0.png` (text examples).
`mesh.obj`, `frames/` and `camera.json` are the exact inputs of the result on the project page; `command.txt` reproduces
it. To change a stage, e.g. a new video for the same mesh:

```bash
python scripts/text_to_4d/h3.py --image examples/ceiling_fan/input/first_frame.png \
    --prompt "$(python -c "import json; print(json.load(open('examples/ceiling_fan/input/prompt.json'))['video']['prompt'])")" \
    --seed 7 --length 141 --out work/fan_s7/video
python scripts/text_to_4d/matte.py --frames work/fan_s7/video --out work/fan_s7/frames --count 128
python scripts/infer.py --mesh examples/ceiling_fan/mesh.obj --frames work/fan_s7/frames \
    --camera examples/ceiling_fan/camera.json --out work/fan_s7/gen
```

(`mesh.obj` / `camera.json` of the examples are in a normalized frame; the camera looks at the mesh like the render.)
The whole route from the raw input: `run.py --asset examples/ceiling_fan/input/asset/asset.obj` with the `render`
values of `prompt.json` as `--az / --elev / --dist`, or `run.py --image examples/paper_crane/input/image.png`. The image
and text routes regenerate the mesh, so their results differ from the page. The video examples come from real clips:
run them with [`scripts/realvideo`](../realvideo/README.md) on `input/video.mp4`.

Notes
- H3 reproduces a video exactly only on the same GPU and software stack; the examples therefore ship the video
  (`examples/<name>/frames`) next to the raw inputs (`examples/<name>/input/`).
- Image to mesh is generative: the shape and texture differ between seeds, and objects that touch in the image come
  out as one connected piece (which Anchor4D can still animate, but not pull apart).
