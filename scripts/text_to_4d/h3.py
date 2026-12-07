#!/usr/bin/env python3
"""Driving video with MiniMax-H3 through a running ComfyUI server (text -> video, or first frame + text -> video).

    python scripts/text_to_4d/h3.py --prompt "..." --out work/dog/video [--image first_frame.png] [--seed 42]

Without --image: text to video. With --image: the image is the first frame (it is uploaded to the server).
Writes <out>/NNNN.png (RGB frames) and <out>/h3.json (the full request: prompt, seed, size, length, weights).
The ComfyUI server needs the MiniMax-H3 nodes (part of ComfyUI) and these files in its models folder:
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors   Comfy-Org/MiniMax-H3
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors           Comfy-Org/MiniMax-H3
  vae/minimax_h3_video_vae_fp16.safetensors                            Comfy-Org/MiniMax-H3
  loras/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors           drbaph/MiniMax-H3-Turbo-Lora-ComfyUI (experimental/)
Start the server with --disable-pinned-memory (5 GB of CPU memory instead of 45 GB, same speed). ComfyUI keeps on the
GPU what fits and streams the rest. After the video the server is asked to unload the models (--keep-loaded to skip),
so that the next stages have the GPU.
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

UNET = 'minimax_h3_ref2va_pruned_int8_convrot.safetensors'
CLIP = 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'
VAE = 'minimax_h3_video_vae_fp16.safetensors'
TURBO = 'minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors'

# prompt parts used for all examples: the object on white, a locked camera, no effects (they would become mask noise)
PREFIX = 'Static locked-off camera, fixed framing, plain pure white studio background.'
SUFFIX = ('Clean and simple: no dust, no debris, no particles, no sparkles, no motion trails, no shadows, no visual effects. '
          'No camera movement, no zoom, no cuts.')


def full_prompt(describe, action, keep=''):
    """PREFIX + object description + action + optional framing sentence + SUFFIX (the prompt layout of the examples)."""
    return ' '.join(s.strip() for s in (PREFIX, describe, action, keep, SUFFIX) if s and s.strip())


def graph(prompt, image, seed, size, length, steps):
    g = {}

    def node(i, kind, **inputs):
        g[str(i)] = dict(class_type=kind, inputs=inputs)
        return [str(i), 0]
    model = node(1, 'UNETLoader', unet_name=UNET, weight_dtype='default')
    clip = node(2, 'CLIPLoader', clip_name=CLIP, type='minimax', device='default')
    vae = node(3, 'VAELoader', vae_name=VAE)
    if steps <= 8:
        model = node(5, 'LoraLoaderModelOnly', model=model, lora_name=TURBO, strength_model=1.0)
    model = node(6, 'MiniMaxH3SigmaShift', model=model, shift_video=12.0, shift_audio=3.0)
    extra = {}
    if image is not None:
        extra['first_frame'] = node(10, 'LoadImage', image=image)
    node(20, 'MiniMaxH3ImageToVideo', clip=clip, vae=vae, prompt=prompt, width=size, height=size, length=length, **extra)
    guider = node(22, 'BasicGuider', model=model, conditioning=['20', 0])
    sampler = node(23, 'KSamplerSelect', sampler_name='res_multistep')
    sigmas = node(24, 'BasicScheduler', model=model, scheduler='simple', steps=steps, denoise=1.0)
    noise = node(25, 'RandomNoise', noise_seed=seed)
    latent = node(26, 'SamplerCustomAdvanced', noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                  latent_image=['20', 1])
    frames = node(27, 'VAEDecode', samples=latent, vae=vae)
    node(28, 'SaveImage', images=frames, filename_prefix=f'anchor4d_{uuid.uuid4().hex[:8]}/f')
    return g


def request(url, path, data=None, headers=None):
    req = urllib.request.Request(url + path, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def upload(url, image):
    """multipart upload to ComfyUI's input folder; returns the stored name."""
    boundary = uuid.uuid4().hex
    name = f'anchor4d_{uuid.uuid4().hex[:8]}{Path(image).suffix}'
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode() + Path(image).read_bytes() + \
           f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{boundary}--\r\n'.encode()
    r = json.loads(request(url, '/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={boundary}'}))
    return r['name'] if not r.get('subfolder') else f"{r['subfolder']}/{r['name']}"


def free(url):
    """ask the server to unload the models and release their GPU memory."""
    request(url, '/free', json.dumps({'unload_models': True, 'free_memory': True}).encode(), {'Content-Type': 'application/json'})


def generate(prompt, out, image=None, seed=42, size=768, length=73, steps=8, url='http://127.0.0.1:8188'):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stored = upload(url, image) if image else None
    g = graph(prompt, stored, seed, size, length, steps)
    t0 = time.time()
    pid = json.loads(request(url, '/prompt', json.dumps({'prompt': g}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
    while True:
        h = json.loads(request(url, f'/history/{pid}'))
        if pid in h:
            break
        time.sleep(3)
    status = h[pid]['status']
    if status.get('status_str') != 'success':
        raise SystemExit(f'[h3] failed: {json.dumps(status.get("messages"))[:3000]}')
    images = [im for o in h[pid]['outputs'].values() for im in o.get('images', [])]
    images.sort(key=lambda im: im['filename'])
    for i, im in enumerate(images):
        q = urllib.parse.urlencode(dict(filename=im['filename'], subfolder=im['subfolder'], type=im['type']))
        (out / f'{i:04d}.png').write_bytes(request(url, f'/view?{q}'))
    info = dict(prompt=prompt, image=str(image) if image else None, seed=seed, size=size, length=length, steps=steps,
                weights=dict(unet=UNET, text_encoder=CLIP, vae=VAE, lora=TURBO if steps <= 8 else None),
                frames=len(images), seconds=round(time.time() - t0, 1))
    (out / 'h3.json').write_text(json.dumps(info, indent=1) + '\n')
    print(f'[h3] {len(images)} frames -> {out} ({info["seconds"]} s)', flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prompt', required=True, help='full prompt (see full_prompt() for the layout of the examples)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--image', default=None, help='first frame (png / jpg); omit for text to video')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--size', type=int, default=768)
    ap.add_argument('--length', type=int, default=73, help='frames; 4k + 1 (73 = 3 s at 24 fps, 141 for 128-frame clips)')
    ap.add_argument('--steps', type=int, default=8, help='8 with the turbo LoRA; more steps run the base model')
    ap.add_argument('--url', default='http://127.0.0.1:8188', help='ComfyUI server')
    ap.add_argument('--keep-loaded', action='store_true', help='keep the models on the GPU (faster next video)')
    a = ap.parse_args()
    generate(a.prompt, a.out, a.image, a.seed, a.size, a.length, a.steps, a.url)
    if not a.keep_loaded:
        free(a.url)


if __name__ == '__main__':
    main()
