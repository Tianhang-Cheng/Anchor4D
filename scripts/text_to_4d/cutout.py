#!/usr/bin/env python3
"""Cut the object out of a photo with BiRefNet -> square RGBA, object centred (run in an environment with
transformers + kornia + timm, e.g. the matting environment of scripts/realvideo).

    python scripts/text_to_4d/cutout.py photo.jpg --out work/cat/mesh/input_rgba.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='ZhengPeng7/BiRefNet')
    ap.add_argument('--margin', type=float, default=1.08, help='square side = margin x longest side of the object box')
    ap.add_argument('--size', type=int, default=1024)
    a = ap.parse_args()
    model = AutoModelForImageSegmentation.from_pretrained(a.model, trust_remote_code=True).cuda().eval()
    im = Image.open(a.image)
    if im.mode == 'RGBA' and np.asarray(im)[..., 3].min() < 255:   # already cut out
        rgba = np.asarray(im)
    else:
        im = im.convert('RGB')
        tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        with torch.no_grad():
            p = model(tf(im)[None].cuda())[-1].sigmoid()[0, 0].cpu()
        alpha = transforms.functional.resize(p[None], im.size[::-1])[0].numpy()
        rgba = np.dstack([np.asarray(im), (alpha * 255).astype(np.uint8)])
    ys, xs = np.where(rgba[..., 3] > 127)
    crop = Image.fromarray(rgba).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s = int(max(crop.size) * a.margin)
    out = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    out.paste(crop, ((s - crop.size[0]) // 2, (s - crop.size[1]) // 2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.resize((a.size, a.size), Image.Resampling.LANCZOS).save(a.out)
    print(f'[cutout] object {crop.size} -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
