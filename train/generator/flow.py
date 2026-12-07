"""Flow-matching objective of the generator and its frozen correlation inputs.

Objective (x0 prediction): x_t = t x0 + (1 - t) noise, t in [0, 1] (noise -> data). Training draws t = 0 with
probability T_ZERO (pure noise: only the video is informative), else t = sigmoid(N(T_MEAN, T_STD)); the Wan video
features are zeroed for COND_DROP of the windows; loss = plain x0 MSE in the normalized latent space.

Correlation stage: with probability p_corr (and only if the video is kept) a window is trained as the second sampling
step exactly as at inference: noise e -> x0_1 = model(e, t = 0) with the current weights (no gradient) ->
x_t1 = e + t1 (x0_1 - e) at t1 = time_grid(2)[1] -> correlation tokens read around the pixels where the decoded x0_1
projects -> target x0. All other windows are plain flow samples without correlation.
"""
import math

import torch
from torch import nn

from generator.corr import CELL, QUERIES, lookup, project, volume
from generator.model import CORR, FRAMES, WIDTH, AnchorGenerator, CorrReader, time_grid
from generator.tracker import TrackerFeatures
from vae.model import AnchorVAE, DEFAULT_CONFIG

T_ZERO, T_MEAN, T_STD = .15, -1., 1.5
COND_DROP = .1
T1 = float(time_grid(2, 'cpu')[1])
CORR_SEED = 20261103


class Generator(AnchorGenerator):
    """AnchorGenerator with a forward() for DistributedDataParallel (same parameters and state_dict keys)."""

    def forward(self, static, xyz, video, xt, t, proj, corr=None):
        return self.predict(static, xyz, xt, t, self.context(video), proj, corr)


def corrupt(x0, seed):
    """-> (x_t, t, keep): keep is False for the windows whose video is dropped."""
    g = torch.Generator(device=x0.device).manual_seed(seed)
    t = (torch.randn((len(x0),), device=x0.device, generator=g) * T_STD + T_MEAN).sigmoid()
    t = torch.where(torch.rand((len(x0),), device=x0.device, generator=g) < T_ZERO, torch.zeros_like(t), t)
    noise = torch.randn(x0.shape, device=x0.device, generator=g)
    keep = torch.rand((len(x0),), device=x0.device, generator=g) >= COND_DROP
    return t[:, None, None] * x0 + (1 - t[:, None, None]) * noise, t, keep


def loss_x0(pred, target):
    return (pred.float() - target.float()).square().mean()


def sample_noise(ids, shape, seed, device):
    """Deterministic evaluation noise per window id."""
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(seed + int(i) * 17 + 333))
                        for i in ids]).to(device)


def fresh_corr_reader():
    """A new correlation reader with its training initialization: frame embedding N(0, .02^2), distance scales
    log-spaced from .02 to .2, zero output layer (adding it leaves the model unchanged)."""
    torch.manual_seed(CORR_SEED)
    frame = nn.Sequential(nn.Linear(CORR + 4, 128), nn.GELU(), nn.Linear(128, 128))
    frame_embed = torch.randn(FRAMES, 128) * .02
    track, qpos, apos = nn.Linear(FRAMES * 128, WIDTH), nn.Linear(63, WIDTH), nn.Linear(63, WIDTH)
    attn = nn.MultiheadAttention(WIDTH, 8, batch_first=True)
    log_sigma = torch.linspace(math.log(.02), math.log(.2), 8)
    reader = CorrReader()
    state = {f'frame.{k}': v for k, v in frame.state_dict().items()}
    state.update({f'track.{k}': v for k, v in track.state_dict().items()}, **{f'qpos.{k}': v for k, v in qpos.state_dict().items()},
                 **{f'apos.{k}': v for k, v in apos.state_dict().items()}, **{f'attn.{k}': v for k, v in attn.state_dict().items()},
                 frame_embed=frame_embed, log_sigma=log_sigma)
    for name in ('nq', 'nk', 'nv'):
        state.update({f'{name}.weight': torch.ones(WIDTH), f'{name}.bias': torch.zeros(WIDTH)})
    state.update({'out.weight': torch.zeros(WIDTH, WIDTH), 'out.bias': torch.zeros(WIDTH)})
    reader.load_state_dict(state, strict=True)
    return reader


def decode_vertices(model, state, item, z, vertices):
    """AnchorVAE.decode restricted to the vertex ids `vertices`: [T, n, 3] (frame 0 = the reference)."""
    b = model.base
    x, y = b.proj_x0(state['static']), b.proj_xt(z.to(state['static'].dtype))
    idx, d, same, mask = state['idx'], state['d'], state['same'], state['mask']
    logm = mask[1][None, None, None]
    if not bool((logm > 0).any()):
        logm = None
    x, y = model.decoder_trunk(x, y, d[idx][None], same[idx][None], logm)
    p0 = item['vertices'][:1, vertices]
    Tm, B = model.anchor_motion(y)
    Tm, B = Tm[0].flatten(1), B[0]
    B = torch.cat([torch.zeros_like(B[:, :1]), B[:, 1:]], 1)
    center = item['vertices'][0, idx].float()
    with torch.autocast('cuda', enabled=False):
        BP = torch.einsum('ktij,kj->kti', B, center)
    out = model.final_chunk(state['h'][:, vertices], x, y, d[vertices], same[vertices], p0[0], B.flatten(1), BP.flatten(1), Tm, mask)
    return p0 + out.reshape(1, -1, model.T, 3).permute(0, 2, 1, 3)[0]


class CorrelationInputs:
    """Frozen VAE decoder + point-tracking features -> correlation tokens at the decoded positions of a latent."""

    def __init__(self, vae_checkpoint, tracker_state, norm, device='cuda'):
        ck = torch.load(vae_checkpoint, map_location='cpu', weights_only=False)
        self.vae = AnchorVAE(**dict(DEFAULT_CONFIG, **ck.get('config', {}))).to(device).eval().requires_grad_(False)
        own = self.vae.state_dict()
        # VAE weight files downloaded before 2026-12 carry extra entries the model does not use
        self.vae.load_state_dict({k: v for k, v in ck['model'].items() if k in own}, strict=True)
        self.tracker = TrackerFeatures()
        self.tracker.encoder.load_state_dict(tracker_state, strict=True)
        self.tracker = self.tracker.to(device).eval().requires_grad_(False)
        self.mean, self.std = norm['motion']['mean'].to(device), norm['motion']['std'].clamp_min(1e-4).to(device)

    def raw(self, z):
        return z.float() * self.std + self.mean

    @torch.no_grad()
    def prepare(self, d):
        """Reference-only VAE encoding per window and the tracker correlation volumes of the query pixels."""
        states = []
        for it in d['item']:
            if it['vertices'].dim() == 2:   # reference [V, 3] -> the codec's reference-only window [T, V, 3]
                it['vertices'] = it['vertices'][None].repeat(self.vae.T, 1, 1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                states.append(self.vae.encode(it))
        d['state'] = states
        d['vols'] = volume(self.tracker(d['pixels']), d['uv0'])
        return d

    @torch.no_grad()
    def decode(self, d, z, which=slice(None)):
        """Normalized latents [B, K, C] -> positions [B, T, n, 3] at the window's vertex list (slice `which`)."""
        out = []
        for st, it, zz, vl in zip(d['state'], d['item'], self.raw(z), d['vlist']):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out.append(decode_vertices(self.vae, st, it, zz[None], vl[which]).float())
        return torch.stack(out)

    @torch.no_grad()
    def tokens(self, d, x0, use):
        """-> (features [B, QUERIES, 16, CORR + 4], query positions [B, QUERIES, 3], use [B]) for CorrReader."""
        pos = self.decode(d, x0, slice(0, QUERIES))[:, :FRAMES]
        uv = project(pos, d['proj'])
        B, Tn, N = uv.shape[:3]
        extra = torch.stack([d['qgap'], d['qvis'].float()], -1)[:, None].expand(B, Tn, N, 2)
        feats = torch.cat([lookup(d['vols'], uv), (uv - d['uv0'][:, None]) / CELL, extra], -1).permute(0, 2, 1, 3).float()
        return feats, d['gt'][:, 0, :QUERIES], use

    @torch.no_grad()
    def epe(self, d, x0):
        """Mean endpoint error over frames 1..15 at the loss vertices (window coordinates)."""
        p = self.decode(d, x0, slice(QUERIES, None))
        g = d['gt'][:, :, QUERIES:]
        return (p[:, 1:FRAMES] - g[:, 1:FRAMES]).norm(dim=-1).mean((1, 2))


def subset(d, idx):
    return {k: (v[idx] if torch.is_tensor(v) else [v[i] for i in idx.tolist()]) for k, v in d.items()}
