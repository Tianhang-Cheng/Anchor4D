# Preprocessing: animated assets → training clips

The code that built [Anchor4D-Train](https://huggingface.co/datasets/TianhangCheng7/Anchor4D-Train) from animated
3D assets (Objaverse, Objaverse-XL, TexVerse, Articraft). It turns `.glb` / `.gltf` / `.fbx` / `.dae` files (or TexVerse `.zip`
archives) into the input format of the two trainers: fixed-topology mesh clips, RGBA videos and cameras.

```bash
pip install bpy==4.2.0          # Blender as a Python module (Python 3.11); or pass --blender <Blender 4.x binary>
pip install scipy pillow        # dedup.py

python train/preprocess/export.py --assets <asset files / folders> --out data/my4d --frames 64 --fill-frames 32 \
    --black-list train/preprocess/black_list/objaverse_xl.tsv
python train/preprocess/render.py --root data/my4d --workers 4 --gpus 0,1,2,3
python train/preprocess/dedup.py --root data/my4d --apply
python train/preprocess/build_lists.py --root data/my4d
```

Then train with `--records data/my4d/vae/records.jsonl` (VAE) and
`train/generator/prepare.py encode --clips data/my4d/clips.json` (generator), as with the downloaded data.
Finished assets / clips are skipped when a step is run again. Each script's docstring lists all options.

| step | what it does |
|---|---|
| `export.py` | Imports each asset in its own Blender process. Finds every animation take and drops repeated takes. Cuts each take into non-overlapping windows of `--frames` native frames (no resampling), at most 4 per take and 8 per asset, spread over the take; `--fill-frames 32` adds 32-frame windows where the long windows leave nothing (short takes, the remainder after the last long window). Reads the evaluated world-space mesh of every rendered object per frame, normalizes the window into [-0.5, 0.5]³ and welds vertices that coincide in every frame. |
| `render.py` | Replays each clip in Blender and renders it with Cycles from two static cameras (front and side; field of view, distance and orientation chosen per clip so that every frame stays in view) under randomized key / fill lighting. 1024², 32 samples, WebP. |
| `dedup.py` | Exact copies (same topology and trajectory), the same model with the same texture uploaded twice, untextured copies of textured models, and the same motion on many characters (at most 5 clips per motion). |
| `build_lists.py` | `clips.json` (generator, one entry per clip and view) and `vae/records.jsonl` (VAE, with the camera-aligned views). |

**Filters.** Assets: ids in a black list, unsupported formats (ASCII FBX), takes over 100,000 frames (corrupt key
times), over 1M triangles. Clips: the vertex count changes or more than 5 % of the triangles change (no vertex
correspondence), nearly static (`--min-motion 0.05`, motion relative to the object size), the object too small on
screen because it travels far (`--min-frame-extent-ratio 0.2`), nearly invisible in the render (silhouette under 2 %
of the image), more than 1 % of the surface in triangles that are collapsed at frame 0 and open later.

**Black lists** (`black_list/<dataset>.tsv`, column `id` = file stem; Objaverse-XL: the `sha256` of the file, with its
`fileIdentifier`): the assets we excluded. `corrupt_keytime`: key times spanning hours to years; `audit_reject` /
`audit_review`: level-of-detail stacks, collision meshes, shadow / proxy / rig-helper geometry found by name;
`alpha_invisible` / `alpha_semi` / `alpha_unknown`: much of the surface is transparent or its alpha texture is
missing; `render_timeout`: renders that never finish (thousands of fracture pieces). Name the downloaded files by these
ids for `--black-list` to apply.

**Output** (the layout of Anchor4D-Train):

```
data/my4d/clips/<asset>_<take>_w<k>/mesh.npz          vertices [T, V, 3] float16, faces [F, 3]
                                    meta.json         source, take, frames, normalization, split, filters
                                    view_000/frames/  0000.webp ...  (RGBA, frame i shows mesh frame i)
                                    view_000/camera.json   camera_angle_x, transform_matrix (camera to world)
                                    view_001/...
data/my4d/clips.json, data/my4d/vae/records.jsonl
```

Coordinates are Blender's (z up), in the clip's normalized space; `transform_matrix` uses the same space (NeRF
synthetic convention, as `scripts/infer.py`). The split (2 % eval) is a hash of the asset id, so all clips of an asset
share it.

**Check.** On 7 Objaverse / TexVerse assets, `export.py` reproduces our training clips exactly (16 of 16 clips: the
same windows, bitwise-equal vertices, the same triangles, the same motion scores and 32-frame fill windows), and
`render.py` the same cameras (field of view equal, pose within 3e-4) and images (silhouette IoU above 0.999, colour
within 1-4 / 255 from denoising noise). This pipeline made 98 % of the VAE clips and 99.6 % of the generator clips
(Objaverse, Objaverse-XL, TexVerse, and Articraft after converting its URDF objects into animated GLB files with a
`.front.json`). DeformingThings4D may not be redistributed: its clips are rebuilt bit-identically from the official
download with [`train/rebuild_dt4d.py`](../rebuild_dt4d.py) (and, for the evaluation set,
`scripts/eval/rebuild_restricted.py`). The ClothTF and simulated clips came from dataset-specific converters that are
not included; the processed clips are in Anchor4D-Train.
