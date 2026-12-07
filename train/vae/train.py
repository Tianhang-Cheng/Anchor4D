#!/usr/bin/env python3
"""Train the anchor VAE (mesh-sequence window <-> 512 x 32 anchor latents).

  # fine-tune from the released weights (the recipe of the final training stage of the paper model)
  python train/vae/train.py --config train/vae/configs/finetune.json --records data/vae/records.jsonl \
      --init checkpoints/anchor4d/anchor4d_vae.pt --out runs/vae_finetune
  # from scratch (simplified schedule, see README)
  python train/vae/train.py --config train/vae/configs/scratch.json --records data/vae/records.jsonl --out runs/vae_scratch
  # several GPUs: torchrun --standalone --nproc_per_node N train/vae/train.py ... (same global batch; set
  # --grad-accum to the per-GPU share, e.g. 12 on one GPU = 4 on three)
  # resume: the same command with --resume

One optimizer step = grad_accum clip draws per GPU, each cut into 16-frame windows (train/vae/data.py); the windows are
packed into sub-batches of at most --batch-budget padded vertices; the step loss is the mean over all windows:
  recon + kl_weight KL + edge_log_weight edge-log + param_t_weight t + param_b_weight B + mcr_weight MCR
  (+ normal_weight face-normal angle, off by default)
(train/vae/losses.py). AdamW, linear warm-up, gradient clipping at 1 (the TV-strength head clipped on its own), the
geodesic-bias scalars with their own learning rate and no weight decay, and an EMA of the weights.
Outputs in --out: checkpoint.pt (latest, resumable), checkpoint_sNNNNNN[_ema].pt every --keep-every steps,
metrics.jsonl, eval.jsonl and vae_ema.pt (the final EMA weights in the inference format of vae.codec.Codec).
"""
import argparse
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
if sys.path[0] == str(Path(__file__).resolve().parent):
    sys.path[0] = str(ROOT)   # run as a script: this folder's train.py would shadow the `train` package
elif str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vae.model import DEFAULT_CONFIG  # noqa: E402
from train.vae.data import WindowDataset, draw_order, identity_collate, read_records, to_device  # noqa: E402
from train.vae.losses import edge_log_loss, mcr_loss, normal_loss, param_loss, recon_loss  # noqa: E402
from train.vae.model import TrainableAnchorVAE, autocast, scratch_init  # noqa: E402

BIAS_PARAMETERS = ('bias_rho_sigma', 'bias_lambda', 'trunk_rho_sigma', 'trunk_lambda')
RANK_COST = dict(group=0.041, segment=0.0134, vertices=0.0176e-4)   # measured seconds per packed group / window / vertex


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, help='JSON file of argument defaults (train/vae/configs/*.json)')
    p.add_argument('--records', type=Path, help='records.jsonl from train/vae/prepare_data.py')
    p.add_argument('--out', type=Path)
    p.add_argument('--init', type=Path, help='weights to start from: the released anchor4d_vae.pt or a checkpoint here')
    p.add_argument('--resume', action='store_true', help='continue --out/checkpoint.pt')
    # schedule
    p.add_argument('--steps', type=int, default=31000)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--bias-lr', type=float, default=1e-3, help='geodesic-bias scalars (sigma, lambda), no weight decay')
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-steps', type=int, default=100)
    p.add_argument('--stop-step', type=int, default=0, help='stop (and save) at this step; the LR schedule still follows --steps')
    p.add_argument('--decay-frac', type=float, default=0., help='linear decay to 0 over the last fraction of --steps')
    p.add_argument('--ema-decay', type=float, default=0.99)
    p.add_argument('--grad-accum', type=int, default=12, help='clip draws per optimizer step and GPU')
    p.add_argument('--batch-budget', type=int, default=128000, help='max (windows x largest vertex count) per sub-batch')
    p.add_argument('--seed', type=int, default=0)
    # data
    p.add_argument('--strides', type=int, nargs='+', default=[1, 2, 3, 4])
    p.add_argument('--clip-lengths', type=int, nargs='+', default=[16, 32, 48, 64])
    p.add_argument('--frame0-edge', type=float, default=1.0)
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--prefetch', type=int, default=4)
    # losses
    p.add_argument('--kl-weight', type=float, default=5e-5)
    p.add_argument('--edge-log-weight', type=float, default=0.2)
    p.add_argument('--edge-log-edges', type=int, default=4096)
    p.add_argument('--edge-log-eps', type=float, default=0.1)
    p.add_argument('--edge-log-min', type=float, default=0.01)
    p.add_argument('--param-t-weight', type=float, default=0.5)
    p.add_argument('--param-b-weight', type=float, default=0.04)
    p.add_argument('--mcr-weight', type=float, default=0.15)
    p.add_argument('--mcr-alpha', type=float, nargs=2, default=[0.1, 0.3])
    p.add_argument('--normal-weight', type=float, default=0., help='face-normal angle vs GT (radians), frames 1..T-1')
    p.add_argument('--normal-faces', type=int, default=4096)
    # system
    p.add_argument('--compile', action='store_true', help='torch.compile the trunks and the final cross-attention')
    p.add_argument('--checkpointing', action='store_true', help='activation checkpointing (less memory, slower)')
    p.add_argument('--no-tf32', dest='tf32', action='store_false')
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--keep-every', type=int, default=2500)
    p.add_argument('--val-clips', type=int, default=32)
    p.add_argument('--backend', default='nccl', choices=['nccl', 'gloo'], help='torch.distributed backend for several GPUs')
    pre, _ = p.parse_known_args(argv)
    if pre.config:
        cfg = json.loads(pre.config.read_text())
        known = {a.dest for a in p._actions}
        unknown = [k for k in cfg if k not in known and not k.startswith('_')]
        if unknown:
            raise ValueError(f'unknown keys in {pre.config}: {unknown}')
        p.set_defaults(**{k: v for k, v in cfg.items() if not k.startswith('_')})
    a = p.parse_args(argv)
    if a.records is None or a.out is None:
        p.error('--records and --out are required')
    return a


def batch_groups(items, budget):
    """Sub-batches of one step's windows: sorted by vertex count, packed while windows x largest V <= budget."""
    order = sorted(range(len(items)), key=lambda i: items[i]['vertices'].shape[1])
    groups, current = [], []
    for i in order:
        n = items[i]['vertices'].shape[1]
        if current and (len(current) + 1) * n > budget:
            groups.append(current)
            current = []
        current.append(i)
    groups.append(current)
    return [[items[i] for i in g] for g in groups]


def rank_cost(clips, budget):
    vs = sorted(v for n, v in clips for _ in range(n))
    groups, current = 0, 0
    for v in vs:
        if current and (current + 1) * v > budget:
            groups, current = groups + 1, 0
        current += 1
    return RANK_COST['group'] * (groups + 1) + RANK_COST['segment'] * len(vs) + RANK_COST['vertices'] * sum(vs)


def balance_windows(clips, world, budget, iters=40):
    """Deal the windows of one step's clips [(#windows, V)] to `world` GPUs (at least one each) minimizing the slowest
    GPU's estimated time: longest-first, then the best move / swap out of the slowest GPU. -> per GPU (clip, window)."""
    units = [(k, j, v) for k, (n, v) in enumerate(clips) for j in range(n)]
    cost = lambda g: rank_cost([(1, units[u][2]) for u in g], budget) if g else 0.
    groups, loads = [[] for _ in range(world)], [0.] * world
    for u in sorted(range(len(units)), key=lambda u: -units[u][2]):
        g = min(range(world), key=lambda g: (len(groups[g]) > 0, cost(groups[g] + [u])))
        groups[g].append(u)
        loads[g] = cost(groups[g])
    for _ in range(iters):
        hi = max(range(world), key=lambda g: loads[g])
        best = (loads[hi], None)
        for lo in range(world):
            if lo == hi:
                continue
            candidates = [(groups[hi][:x] + groups[hi][x + 1:], groups[lo] + [groups[hi][x]])
                          for x in range(len(groups[hi]))] if len(groups[hi]) > 1 else []
            for x in range(len(groups[hi])):
                for y in range(len(groups[lo])):
                    gh, gl = groups[hi][:], groups[lo][:]
                    gh[x], gl[y] = gl[y], gh[x]
                    candidates.append((gh, gl))
            for gh, gl in candidates:
                m = max(cost(gh), cost(gl))
                if m < best[0] - 1e-6:
                    best = (m, (lo, gh, gl))
        if best[1] is None:
            break
        lo, groups[hi], groups[lo] = best[1]
        loads[hi], loads[lo] = cost(groups[hi]), cost(groups[lo])
    return [[units[u][:2] for u in g] for g in groups]


def build_model(device, init=None, scratch=False):
    model = TrainableAnchorVAE(**DEFAULT_CONFIG)
    if scratch:
        scratch_init(model)
    if init is not None:
        source = torch.load(init, map_location='cpu', weights_only=False)['model']
        own = model.state_dict()
        missing = [k for k in own if k not in source]
        ignored = [k for k in source if k not in own]
        if missing:
            raise ValueError(f'--init {init}: missing {missing}')
        model.load_state_dict({k: source[k] for k in own})
        print(json.dumps(dict(event='init', path=str(init), ignored=ignored)), flush=True)
    model.trunk_lap_alpha.fill_(1.)
    return model.to(device)


def make_optimizer(model, a):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [dict(params=[p for n, p in named if n not in BIAS_PARAMETERS], lr=a.lr),
              dict(params=[p for n, p in named if n in BIAS_PARAMETERS], lr=a.bias_lr, weight_decay=0.)]
    return torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)


def train_step(model, items, a, step, rank, stats, scale_by_windows):
    """Forward + backward of one step's windows (gradients accumulate). scale_by_windows: loss summed over windows
    (multi-GPU: divided by the step's total window count after the all-reduce), else averaged."""
    for gi, group in enumerate(batch_groups(items, a.batch_budget)):
        torch.manual_seed(a.seed + step * a.grad_accum + gi + rank * 1000003)
        frac = len(group) / len(items)
        with autocast():
            pred, state = model.forward_batch(group, sample=True)
        rec = recon_loss(pred, group)
        loss = rec + a.kl_weight * state['kl']
        terms = dict(recon=rec, kl=state['kl'], post_std=state['post_std'])
        if a.normal_weight:   # own stream (offset 11)
            gen = torch.Generator().manual_seed(a.seed + step * a.grad_accum + gi + rank * 1000003 + 11)
            nrm = normal_loss(model, state, group, a.normal_faces, gen)
            loss = loss + a.normal_weight * nrm
            terms.update(normal=nrm)
        if a.edge_log_weight:
            gen = torch.Generator().manual_seed(a.seed + 17 * (step * a.grad_accum + gi) + rank * 1000003 + 424242)
            el, el_signed = edge_log_loss(model, state, group, a.edge_log_edges, gen, a.edge_log_eps, a.edge_log_min)
            loss = loss + a.edge_log_weight * el
            terms.update(edge_log=el, edge_log_signed=el_signed)
        if a.param_t_weight or a.param_b_weight:
            pt, pb = param_loss(model, state, group)
            loss = loss + a.param_t_weight * pt + a.param_b_weight * pb
            terms.update(param_t=pt, param_b=pb)
        if a.mcr_weight:
            gen = torch.Generator().manual_seed(a.seed + 13 * (step * a.grad_accum + gi) + rank * 1000003)
            mcr, first = mcr_loss(model, state, pred, group, a.mcr_alpha, gen)
            loss = loss + a.mcr_weight * mcr
            terms.update(mcr=mcr, mcr_first=first)
        (loss * (len(group) if scale_by_windows else frac)).backward()
        for k, v in terms.items():
            stats[k] = stats.get(k, 0.) + v.detach().float() * frac
    stats['windows'] = len(items)


def clip_and_step(model, opt, base_lrs, lr_scale):
    named = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    grad = torch.nn.utils.clip_grad_norm_([p for n, p in named if not n.startswith('tv_')], 1.0, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_([p for n, p in named if n.startswith('tv_')], 1.0, error_if_nonfinite=True)
    for group, base in zip(opt.param_groups, base_lrs):
        group['lr'] = base * lr_scale
    opt.step()
    return grad


@torch.no_grad()
def evaluate(model, windows, device):
    """Mean vertex EPE (frames 1..16, all vertices, posterior mean) over fixed validation windows."""
    model.eval()
    errors = []
    for w in windows:
        item = to_device(w, device)
        with autocast():
            state = model.encode(item)
            pred = model.decode(state, item)
        errors.append(float((pred[1:].float() - item['vertices'][1:]).norm(dim=-1).mean()))
    model.train()
    return float(np.mean(errors)) if errors else float('nan')


def main(argv=None):
    a = parse_args(argv)
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    main_proc = rank == 0
    device = torch.device(f'cuda:{os.environ.get("LOCAL_RANK", 0)}')
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high' if a.tf32 else 'highest')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if main_proc and (a.out / 'args.json').exists() and not a.resume:
        raise FileExistsError(f'{a.out} has a run; use a new --out or --resume')
    a.out.mkdir(parents=True, exist_ok=True)

    records = read_records(a.records)
    data = dict(seed=a.seed, strides=a.strides, clip_lengths=a.clip_lengths, frame0_edge=a.frame0_edge,
                landmarks=DEFAULT_CONFIG['landmarks'], anchors=DEFAULT_CONFIG['anchors'])
    train = WindowDataset(records, 'train', **data)
    val = WindowDataset(records, 'eval', **data)
    model = build_model(device, None if a.resume else a.init, scratch=a.init is None and not a.resume)
    model.use_compile, model.use_checkpoint = a.compile, a.checkpointing
    if a.compile:
        torch._dynamo.config.cache_size_limit = 64   # train / eval x grad modes x chunk shapes per compiled function (as the paper trainer)
    opt = make_optimizer(model, a)
    base_lrs = [g['lr'] for g in opt.param_groups]
    step, ema = 0, None
    if a.resume:
        ck = torch.load(a.out / 'checkpoint.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['torch_rng'].cpu())
        torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
        step, ema = ck['step'], (ck.get('ema') if main_proc else None)   # EMA lives on the main process only
    elif main_proc:
        (a.out / 'args.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                                    indent=2))

    # the global draw stream: G = grad_accum x world clips per step, the same for any GPU count
    G = a.grad_accum * world
    order = draw_order(train.records, a.seed, a.steps * G)
    step_items = None
    if world == 1:
        sampler = [(int(order[i]), i) for i in range(step * G, len(order))]
    else:
        sampler, step_items = [], []
        for start in range(step * G, len(order), G):
            draws = [(int(order[i]), i) for i in range(start, start + G)]
            deal = balance_windows([train.cost(*d) for d in draws], world, a.batch_budget)[rank]
            mine = {}
            for k, j in deal:
                mine.setdefault(k, []).append(j)
            sampler += [(*draws[k], tuple(sorted(js))) for k, js in sorted(mine.items())]
            step_items.append(len(mine))
    loader = torch.utils.data.DataLoader(train, batch_size=None, sampler=sampler, collate_fn=identity_collate,
                                         pin_memory=True, num_workers=a.workers,
                                         **({'prefetch_factor': a.prefetch} if a.workers else {}))
    val_windows = [val[(i, 0)][0] for i in range(min(a.val_clips, len(val)))] if main_proc else []   # 1st window per clip
    iterator = iter(loader)
    if world > 1:   # after the DataLoader workers are forked
        dist.init_process_group(a.backend, timeout=datetime.timedelta(minutes=60),
                                **({'device_id': device} if a.backend == 'nccl' else {}))
    if main_proc and a.ema_decay:
        live = model.state_dict()
        ema = {k: (ema[k] if ema is not None else v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
               .to(device) for k, v in live.items()}
        ema_keys = [k for k, v in live.items() if v.is_floating_point()]
        ema_float = [ema[k] for k in ema_keys]
        ema_other = [k for k in live if k not in set(ema_keys)]
    print(json.dumps(dict(event='started', step=step, world=world, train_clips=len(train), val_clips=len(val),
                          parameters=sum(p.numel() for p in model.parameters()))), flush=True)
    model.train()
    first, started = step + 1, time.perf_counter()
    last = a.stop_step or a.steps
    for step in range(step + 1, last + 1):
        opt.zero_grad(set_to_none=True)
        count = a.grad_accum if step_items is None else step_items[step - first]
        items = [to_device(w, device) for _ in range(count) for w in next(iterator)]
        stats = {}
        train_step(model, items, a, step, rank, stats, scale_by_windows=step_items is not None)
        if world > 1:   # mean over the step's windows on all GPUs
            params = [p for p in model.parameters() if p.requires_grad]
            has = torch.tensor([p.grad is not None for p in params] + [len(items)], device=device, dtype=torch.int32)
            dist.all_reduce(has)
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            flat = torch._utils._flatten_dense_tensors([p.grad for p in params])
            dist.all_reduce(flat)
            has = has.tolist()
            flat /= has[-1]
            for p, g, h in zip(params, torch._utils._unflatten_dense_tensors(flat, [p.grad for p in params]), has[:-1]):
                p.grad = g.view_as(p) if h else None
        warm = min(1., step / a.warmup_steps) if a.warmup_steps else 1.
        decay_start = a.steps * (1 - a.decay_frac)
        decay = min(1., (a.steps - step) / (a.steps - decay_start)) if a.decay_frac and step > decay_start else 1.
        grad = clip_and_step(model, opt, base_lrs, warm * decay)
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema_float, [live[k].float() for k in ema_keys], 1 - a.ema_decay)
                for k in ema_other:
                    ema[k].copy_(live[k])
        if main_proc and (step == first or step % a.log_every == 0):
            row = dict(step=step, **{k: float(v) for k, v in stats.items()}, grad_norm=float(grad),
                       lr=opt.param_groups[0]['lr'], elapsed=time.perf_counter() - started,
                       peak_gb=torch.cuda.max_memory_allocated(device) / 1e9)
            with (a.out / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        if main_proc and (step % a.eval_every == 0 or step == last):
            tmp = a.out / 'checkpoint.tmp'
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), args=vars(a), step=step,
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), ema=ema), tmp)
            os.replace(tmp, a.out / 'checkpoint.pt')
            if step % a.keep_every == 0 or step == last:
                shutil.copy2(a.out / 'checkpoint.pt', a.out / f'checkpoint_s{step:06d}.pt')
                if ema is not None:
                    torch.save(dict(model={k: v.to(live[k].dtype) for k, v in ema.items()}, step=step),
                               a.out / f'checkpoint_s{step:06d}_ema.pt')
            row = dict(step=step, val_epe=evaluate(model, val_windows, device))
            with (a.out / 'eval.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
    if main_proc:
        final = {k: v.to(live[k].dtype) for k, v in ema.items()} if ema is not None else model.state_dict()
        torch.save(dict(model={k: v.cpu() for k, v in final.items()}, config=DEFAULT_CONFIG), a.out / 'vae_ema.pt')
        (a.out / 'completed.json').write_text(json.dumps(dict(step=step, elapsed=time.perf_counter() - started)))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
