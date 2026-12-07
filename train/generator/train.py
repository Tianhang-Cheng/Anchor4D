#!/usr/bin/env python3
"""Train the Anchor4D generator (video-conditioned flow transformer over the VAE anchor latents).

Two stages (README.md):
  flow   x0 flow matching without the correlation reader (batch 512, lr 1e-4, warmup 500, EMA .9995)
  corr   adds the correlation reader; half of the windows are trained as the second sampling step with correlation
         tokens read at the current model's own first-step estimate (batch 128, lr 1e-4, warmup 300, EMA .999)

  torchrun --standalone --nproc_per_node 2 train/generator/train.py --stage corr --cache data/gen_cache \
      --init checkpoint --init-path runs/flow/checkpoint_s010000.pt --out runs/corr --steps 5000
"""
import argparse
import contextlib
import copy
import datetime
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

from data import SEED, Batches, WindowDataset, collate, load_rows, to_device  # noqa: E402
from flow import T1, CorrelationInputs, corrupt, loss_x0, sample_noise, subset  # noqa: E402
from generator.corr import QUERIES  # noqa: E402
from generator.model import CORR, FRAMES, time_grid  # noqa: E402
from initialize import build  # noqa: E402

STAGE_DEFAULTS = dict(
    flow=dict(steps=10000, batch=512, micro=64, lr=1e-4, warmup=500, ema=.9995, eval_every=1000, latest_every=50, checkpoint_every=2000),
    corr=dict(steps=5000, batch=128, micro=16, lr=1e-4, warmup=300, ema=.999, eval_every=500, latest_every=250, checkpoint_every=1000))
SAMPLER_SEED = dict(flow=SEED, corr=SEED + 57)
NOISE_SEED = dict(flow=SEED, corr=SEED + 58)


def atomic_json(path, obj):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def atomic_save(path, obj):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def spread(rows, n):
    return rows if not n or n >= len(rows) else [rows[i] for i in np.linspace(0, len(rows) - 1, n).round().astype(int)]


def main(a):
    rank, world, local = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = a.stage == 'flow'
    kw = dict(device_id=torch.device('cuda', local)) if a.backend == 'nccl' else {}
    dist.init_process_group(a.backend, timeout=datetime.timedelta(minutes=30), **kw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corr_stage = a.stage == 'corr'
    assert a.batch % (world * a.micro) == 0, 'batch must be a multiple of world size x micro'
    accum = a.batch // world // a.micro

    m, norm, _, init_info = build(a.stage, a.init, a.init_path)
    if norm is None or a.norm == 'cache':
        norm = torch.load(Path(a.cache) / 'normalization.pt', map_location='cpu', weights_only=False)
    norm = {g: {k: norm[g][k].float() for k in ('mean', 'std')} for g in ('motion', 'static')}
    m = m.cuda()
    weights = Path(a.weights)
    tracker_state = torch.load(weights / 'anchor4d_generator.pt', map_location='cpu', weights_only=False)['tracker']
    C = CorrelationInputs(weights / 'anchor4d_vae.pt', tracker_state, norm) if corr_stage else None
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=.01, fused=True)
    config = dict(stage=a.stage, init=init_info, steps=a.steps, batch=a.batch, micro=a.micro, accumulation=accum, world=world,
                  lr=a.lr, warmup=a.warmup, ema=a.ema, p_corr=a.p_corr if corr_stage else None, t1=T1 if corr_stage else None,
                  cache=str(a.cache), parameters=sum(p.numel() for p in m.parameters()))
    start = 0
    ema = copy.deepcopy(m).requires_grad_(False).eval()
    if a.resume and (out / 'latest.pt').exists():
        ck = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optimizer'])
        start = ck['step']
        del ck
    if rank == 0:
        atomic_json(out / 'config.json', config)
    ema_params, live_params = list(ema.parameters()), list(m.parameters())
    net = DDP(m, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=64)

    train_rows, eval_rows = load_rows(a.cache, 'train'), spread(load_rows(a.cache, 'eval'), a.eval_limit)
    assert train_rows, 'no training windows in the cache'

    def checkpoint(step, keep):
        if rank == 0:
            path = out / (f'checkpoint_s{step:06d}.pt' if keep else 'recovery.pt')
            atomic_save(path, dict(step=step, model=m.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                                   config=config, norm=norm))
            tmp = out / 'latest.tmp'
            if tmp.exists():
                tmp.unlink()
            os.link(path, tmp)
            os.replace(tmp, out / 'latest.pt')
            if corr_stage and step == a.steps:
                atomic_save(out / 'anchor4d_generator.pt', dict(model=ema.state_dict(), norm=norm, tracker=tracker_state,
                                                                config=dict(latent=32, width=512, heads=8, blocks=24, sampler='euler', steps=4, window=16)))
        dist.barrier()

    @torch.no_grad()
    def evaluate(step):
        """EMA weights, deterministic noise per window. flow: latent MSE of the one-step x0 and of an Euler sampler
        (no correlation). corr: endpoint error at the loss vertices of [one step, Euler 2 without, Euler 2 with
        correlation] (the training-time second step)."""
        if not eval_rows:
            return
        work = eval_rows[rank::world]
        loader = torch.utils.data.DataLoader(WindowDataset(a.cache, work, norm, corr=corr_stage, train=False), batch_size=a.micro,
                                             num_workers=min(4, a.workers), collate_fn=collate, multiprocessing_context='spawn', timeout=600)
        recs, t0 = [], time.time()
        for b in loader:
            d = to_device(b)
            ids = d['id'].tolist()
            B = len(ids)
            e = sample_noise(ids, d['z'].shape[1:], SEED, 'cuda')
            ctx = ema.context(d['wan'])
            zero = torch.zeros(B, device='cuda')
            x1 = ema.predict(d['static'], d['xyz'], e, zero, ctx, d['proj']).float()
            if corr_stage:
                C.prepare(d)
                xt = e + T1 * (x1 - e)
                tt = torch.full((B,), T1, device='cuda')
                plain = ema.predict(d['static'], d['xyz'], xt, tt, ctx, d['proj']).float()
                withc = ema.predict(d['static'], d['xyz'], xt, tt, ctx, d['proj'],
                                    C.tokens(d, x1, torch.ones(B, dtype=torch.bool, device='cuda'))).float()
                cols = [C.epe(d, z) for z in (x1, plain, withc)]
            else:
                ts = time_grid(a.eval_steps, 'cpu').tolist()
                x, z = e.clone(), None
                for i in range(a.eval_steps):
                    z = ema.predict(d['static'], d['xyz'], x, torch.full((B,), ts[i], device='cuda'), ctx, d['proj']).float()
                    if i < a.eval_steps - 1:
                        x = x + (ts[i + 1] - ts[i]) * (z - x) / max(1 - ts[i], 1e-4)
                cols = [(y - d['z']).square().mean((1, 2)) for y in (x1, z)]
            for i, rid in enumerate(ids):
                recs.append([rid] + [float(c[i]) for c in cols])
        parts = [None] * world
        dist.all_gather_object(parts, recs)
        if rank == 0:
            rows = sorted({r[0]: r for p in parts for r in p}.values())
            names = ['epe onestep', 'epe euler2', 'epe euler2 + corr'] if corr_stage else ['latent mse onestep', f'latent mse euler{a.eval_steps}']
            res = dict(step=step, windows=len(rows), seconds=time.time() - t0, **{n: float(np.mean([r[1 + j] for r in rows])) for j, n in enumerate(names)})
            atomic_json(out / f'eval_s{step:06d}.json', res)
            print(json.dumps(res), flush=True)
        dist.barrier()

    if not a.resume and not a.no_eval_first:
        evaluate(start)
    dataset = WindowDataset(a.cache, train_rows, norm, corr=corr_stage, train=True)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=Batches(train_rows, rank, world, a.micro, a.batch, start, a.steps, SAMPLER_SEED[a.stage]),
                                         num_workers=a.workers, collate_fn=collate, pin_memory=True, multiprocessing_context='spawn',
                                         timeout=600, persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None)
    it = iter(loader)
    begun = time.time()
    for step in range(start + 1, a.steps + 1):
        tick, wait = time.time(), 0.
        lr = a.lr * min(1., step / a.warmup) if a.warmup else a.lr
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        tot = torch.zeros(3, device='cuda')
        for micro in range(accum):
            t = time.time()
            d = to_device(next(it))
            wait += time.time() - t
            seed = NOISE_SEED[a.stage] + step * 1009 + rank * 17 + micro
            xt, tf, keep = corrupt(d['z'], seed)
            corr = None
            if corr_stage:
                xt, tf, corr, use = corr_sample(m, C, d, xt, tf, keep, seed, a.p_corr)
            with net.no_sync() if micro < accum - 1 else contextlib.nullcontext():
                pred = net(d['static'], d['xyz'], d['wan'] * keep[:, None, None].to(d['wan'].dtype), xt, tf, d['proj'], corr)
                loss = loss_x0(pred, d['z'])
                assert torch.isfinite(loss)
                (loss / accum).backward()
            with torch.no_grad():
                u = use.float() if corr_stage else torch.zeros(len(xt), device='cuda')
                se = (pred.float() - d['z']).square().mean((1, 2))
                tot += torch.stack([loss.detach(), (se * u).sum() / u.sum().clamp_min(1), u.mean()]) / accum
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(ema_params, live_params, 1 - a.ema)
        dist.all_reduce(tot)
        tot = (tot / world).tolist()
        status = dict(step=step, loss=tot[0], lr=lr, grad=float(grad), seconds=time.time() - tick, loader_wait=wait,
                      elapsed=time.time() - begun, peak_GiB=torch.cuda.max_memory_allocated() / 2 ** 30)
        if corr_stage:
            status.update(corr_sample_mse=tot[1], corr_fraction=tot[2])
        if rank == 0:
            atomic_json(out / 'status.json', status)
            with (out / 'curve.jsonl').open('a') as f:
                f.write(json.dumps(status) + '\n')
            if step % a.log_every == 0 or step == start + 1:
                print(json.dumps(status), flush=True)
        if step % a.checkpoint_every == 0 or step == a.steps:
            checkpoint(step, True)
        elif step % a.latest_every == 0:
            checkpoint(step, False)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step)
    if rank == 0:
        atomic_json(out / 'completed.json', dict(steps=a.steps, time=time.time()))
    dist.destroy_process_group()


def corr_sample(m, C, d, xt, tf, keep, seed, p_corr):
    """Turn a random subset of the micro-batch (p_corr, video kept) into second-step samples with correlation."""
    gen = torch.Generator(device='cuda').manual_seed(seed + 1)
    use = (torch.rand(len(xt), device='cuda', generator=gen) < p_corr) & keep
    with torch.no_grad():
        e = torch.randn(d['z'].shape, device='cuda', generator=gen)
        idx = use.nonzero()[:, 0]
        x1 = torch.zeros_like(d['z'], dtype=torch.float32)
        feats = None
        if len(idx):   # first step, decode and tracker only for the selected windows
            ds = C.prepare(subset(d, idx))
            x1[idx] = m.predict(ds['static'], ds['xyz'], e[idx], torch.zeros(len(idx), device='cuda'), m.context(ds['wan']), ds['proj']).float()
            fs = C.tokens(ds, x1[idx], use[idx])[0]
            feats = fs.new_zeros(len(use), *fs.shape[1:])
            feats[idx] = fs
        if feats is None:   # keeps the reader in the graph (DDP); its output is multiplied by use = 0
            feats = torch.zeros(len(use), QUERIES, FRAMES, CORR + 4, device='cuda')
        corr = (feats, d['gt'][:, 0, :QUERIES], use)
    xt = torch.where(use[:, None, None], e + T1 * (x1 - e), xt)
    tf = torch.where(use, torch.full_like(tf, T1), tf)
    return xt, tf, corr, use


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=['flow', 'corr'])
    ap.add_argument('--cache', required=True, help='window cache from prepare.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', required=True, choices=['released', 'checkpoint', 'rdmesh'])
    ap.add_argument('--init-path', required=True, help='anchor4d_generator.pt / a train.py checkpoint / the R-DMesh DiT .pth')
    ap.add_argument('--weights', default='checkpoints/anchor4d', help='folder with anchor4d_vae.pt and anchor4d_generator.pt '
                    '(frozen VAE decoder and tracker features of the correlation stage)')
    ap.add_argument('--norm', default='init', choices=['init', 'cache'], help='latent normalization: of the initial weights '
                    '(released / checkpoint), or the cache statistics (always used for rdmesh)')
    for k in ('steps', 'batch', 'micro', 'warmup', 'eval_every', 'latest_every', 'checkpoint_every'):
        ap.add_argument('--' + k.replace('_', '-'), type=int)
    ap.add_argument('--lr', type=float)
    ap.add_argument('--ema', type=float)
    ap.add_argument('--p-corr', type=float, default=.5)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--eval-limit', type=int, default=100, help='evaluation windows (evenly spread; 0 = all)')
    ap.add_argument('--eval-steps', type=int, default=4)
    ap.add_argument('--no-eval-first', action='store_true')
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--backend', default='nccl', choices=['nccl', 'gloo'])
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(argv)
    for k, v in STAGE_DEFAULTS[a.stage].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


if __name__ == '__main__':
    main(parse())
