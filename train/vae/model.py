"""Training-side anchor VAE: batched encode / decode over packed clips, on top of the inference model vae.model.AnchorVAE.

The parameters are exactly AnchorVAE's (a training checkpoint loads into AnchorVAE and back). What training adds:
  - several windows per forward (each with its own mesh, padded to the largest vertex count in the encoder),
  - posterior sampling z = mu + sigma eps and the KL term,
  - the decoder evaluated at tracked surface samples (barycentric blend of the decoded face corners),
  - the polar rotation of I + B by scaled Newton iterations (smooth gradients; inference uses the SVD),
  - optional activation checkpointing and torch.compile of the trunks.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from vae.model import AnchorVAE, sync_attention


def autocast():
    return torch.autocast('cuda', dtype=torch.bfloat16)


def neighbor_attention(module, x, edges, chunk=65536):
    """vae.model.neighbor_attention with the edge logits recomputed in the backward pass (memory)."""
    a = module.fn
    q = a.to_q(module.norm_q(x))[0]
    k = a.to_k(module.norm_k(x))[0]
    v = a.to_v(module.norm_v(x))[0]
    dst, src = edges
    if dst.numel() == 0:
        return a.to_out(torch.zeros_like(v))[None]

    def logits(q, k, d, s):
        return (q[d].float() * k[s].float()).sum(-1) * a.scale
    score = torch.cat([checkpoint(logits, q, k, dst[i:i + chunk], src[i:i + chunk], use_reentrant=False)
                       for i in range(0, len(dst), chunk)])
    counts = torch.bincount(dst, minlength=x.shape[1])
    maxima = torch.segment_reduce(score.detach(), 'max', lengths=counts)
    weight = (score - maxima[dst]).exp()
    denom = torch.segment_reduce(weight, 'sum', lengths=counts)
    weight = weight / denom[dst].clamp_min(1e-20)
    out = torch.segment_reduce(v[src] * weight[:, None].to(v.dtype), 'sum', lengths=counts)
    return a.to_out(out)[None]


def scratch_init(model):
    """Initialization for training from scratch: zero output layers of the attention / neighbor modules and of the
    affine head (the decoder starts at zero motion), sharp posterior, open time gates, small TV."""
    b = model.base
    with torch.no_grad():
        nn.init.zeros_(b.decoder_final_ca.fn.to_out.weight)
        nn.init.zeros_(b.decoder_final_ca.fn.to_out.bias)
        for layer in b.neighbor_layers:
            nn.init.zeros_(layer.fn.to_out.weight)
            nn.init.zeros_(layer.fn.to_out.bias)
        nn.init.zeros_(model.affine_head[-1].weight)
        nn.init.zeros_(model.affine_head[-1].bias)
        nn.init.zeros_(b.logvar_fc_xt.weight)
        nn.init.constant_(b.logvar_fc_xt.bias, -6.)
        nn.init.zeros_(model.time_gate[-1].weight)
        nn.init.constant_(model.time_gate[-1].bias, 4.)
        nn.init.zeros_(model.tv_gate[-1].weight)
        nn.init.constant_(model.tv_gate[-1].bias, -4.)


class TrainableAnchorVAE(AnchorVAE):
    use_checkpoint = False
    use_compile = False

    # ----- helpers -----
    def compiled(self, name):
        fn = getattr(self, name)
        if not self.use_compile:
            return fn
        cache = self.__dict__.setdefault('_compiled', {})
        if name not in cache:
            cache[name] = torch.compile(fn)
        return cache[name]

    def ckpt(self, fn, *args):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def embed(self, module, values, chunk=8192):
        return torch.cat([self.ckpt(module, values[:, i:i + chunk]) for i in range(0, values.shape[1], chunk)], 1)

    @staticmethod
    def newton_polar_rotation(A, iters=10):
        """Rotation factor of A [..., 3, 3] by scaled Newton iterations X <- (g X + (g X)^-T) / 2 (Higham);
        near-singular or reflecting A (det <= 1e-3) falls back to the identity."""
        good = torch.linalg.det(A) > 1e-3
        I3 = torch.eye(3, device=A.device, dtype=A.dtype)
        X = torch.where(good[..., None, None], A, I3.expand_as(A))
        for _ in range(iters):
            Xi = torch.linalg.inv(X)
            g = (Xi.flatten(-2).norm(dim=-1) / X.flatten(-2).norm(dim=-1)).sqrt()[..., None, None]
            X = 0.5 * (g * X + Xi.transpose(-1, -2) / g)
        return X

    def rotation_part(self, B):
        """= AnchorVAE.rotation_part, with the Newton polar rotation in training (smooth gradients)."""
        if not self.training:
            return super().rotation_part(B)
        with torch.autocast('cuda', enabled=False):
            I3 = torch.eye(3, device=B.device)
            R = self.newton_polar_rotation(I3 + B.float()) - I3
            return torch.where(torch.isfinite(R), R, B)

    def anchor_motion(self, y):
        """= AnchorVAE.anchor_motion, with the TV prox through compiled()."""
        n, K = y.shape[:2]
        b = self.base
        module = b.decoder_final_ca
        a = module.fn
        t = b.to_outputs(a.to_out(a.to_v(module.norm_v(y)))).float().reshape(n, K, self.T, 3)
        B = self.affine_head(y).float().reshape(n, K, self.T, 9)
        P = torch.cat([t, B], -1)
        gate = torch.sigmoid(self.time_gate(y).float())[..., None]
        P = torch.cat([torch.zeros_like(P[:, :, :1]), (gate * P.diff(dim=2)).cumsum(2)], 2)
        lam = self.tv_lambda * torch.sigmoid(self.tv_gate(y).float())
        lam = lam.expand(n, K, self.T - 1)[..., None]
        with torch.autocast('cuda', enabled=False):
            P = self.compiled('tv_prox')(P.float(), lam.float())
        return P[..., :3].contiguous(), self.rotation_part(P[..., 3:].reshape(n, K, self.T, 3, 3))

    # ----- encoder -----
    def encode_batch(self, items, sample=True):
        """items: list of windows (see train/vae/data.py). Returns the latent state of the batch."""
        b = self.base
        sizes = [it['vertices'].shape[1] for it in items]
        starts = [0]
        for n in sizes[:-1]:
            starts.append(starts[-1] + n)
        verts0 = torch.cat([it['vertices'][:1] for it in items], 1)
        edges = torch.cat([it['edges'] + s for it, s in zip(items, starts)], 1)
        h = self.embed(b.point_embed, verts0)
        for layer in b.neighbor_layers:
            h = h + self.ckpt(lambda x, e, layer=layer: neighbor_attention(layer, x, e), h, edges)
        hs = [h[:, s:s + n] for s, n in zip(starts, sizes)]
        idxs, ds, sames, masks = [], [], [], []
        with torch.no_grad():
            for it in items:
                idx = it['anchors'][:self.anchors].to(h.device)
                d, same = self.distances(it, idx)
                idxs.append(idx); ds.append(d); sames.append(same); masks.append(self.anchor_mask(idx))
        trajectory = torch.cat([(it['vertices'] - it['vertices'][:1]).permute(1, 0, 2).flatten(1) for it in items])
        v = self.embed(b.traj_embed, trajectory[None])
        vs = [v[:, s:s + n] for s, n in zip(starts, sizes)]
        x = torch.cat([hi[:, i] for hi, i in zip(hs, idxs)])
        y = torch.cat([vi[:, i] for vi, i in zip(vs, idxs)])
        vmax = max(sizes)

        def pad(t):
            return F.pad(t, (0, 0, 0, vmax - t.shape[1]))
        hp = torch.cat([pad(hi) for hi in hs])
        vp = torch.cat([pad(vi) for vi in vs])
        dT = torch.stack([F.pad(d.T, (0, vmax - d.shape[0])) for d in ds])                  # [B, K, Vmax]
        sameT = torch.stack([F.pad(s.T, (0, vmax - s.shape[0]), value=False) for s in sames])
        valid = torch.stack([torch.arange(vmax, device=h.device) < n for n in sizes])        # [B, Vmax]
        x, y = self.compiled('encoder_trunk_batch')(x, y, hp, vp, dT, sameT, valid)
        static, mu = b.mean_fc_x0(x), b.mean_fc_xt(y)
        logvar = b.logvar_fc_xt(y).float().clamp(-30, 20)
        std = (0.5 * logvar).exp()
        z = mu + std * torch.randn_like(mu) if sample else mu
        mask = torch.stack(masks)[:, None]                                                   # [B, 1, 2, K]
        keep = (mask[..., 1, :] == 0).reshape(mu.shape[0], -1, 1)                            # [B, K, 1]
        term = 0.5 * (mu.float().square() + logvar.exp() - 1 - logvar)
        kl = (term * keep).sum() / (keep.sum() * term.shape[-1])
        mu, z = mu * keep.to(mu.dtype), z * keep.to(z.dtype)
        return dict(static=static, z=z, mu=mu, kl=kl, post_std=std.mean(), posterior_std=std,
                    hs=hs, idxs=idxs, ds=ds, sames=sames, mask=mask)

    def encoder_trunk_batch(self, x, y, h, v, dT, sameT, valid):
        for layer, (attn, ffn) in enumerate(self.base.enc_blocks):
            def block(x, y, h, v, attn=attn, ffn=ffn, layer=layer):
                bias = self.bias(dT, sameT, layer)[0, 0][:, None]                              # [B, 1, K, Vmax]
                bias = bias.masked_fill(~valid[:, None, None], float('-inf')).to(x.dtype)
                a, c = sync_attention(attn, x, h, h, v, bias)
                x, y = x + a, y + c
                a, c = ffn(x, y)
                return x + a, y + c
            x, y = self.ckpt(block, x, y, h, v)
        return x, y

    # ----- decoder -----
    def decoder_trunk_batch(self, x, y, d, same, logm=None):
        for layer, (attn, ffn) in enumerate(self.base.dec_blocks):
            def block(x, y, attn=attn, ffn=ffn, layer=layer):
                bias = self.trunk_layer_bias(d, same, layer, logm)
                a, c = sync_attention(attn, x, x, x, y, bias, fp32=bias is not None)
                x, y = x + a, y + c
                a, c = ffn(x, y)
                return x + a, y + c
            x, y = self.ckpt(block, x, y)
        return x, y

    def trunk(self, state):
        """Decoder anchor trunk of the batch -> (x, y) [B, K, D]."""
        b = self.base
        x, y = b.proj_x0(state['static']), b.proj_xt(state['z'].to(state['static'].dtype))
        d = torch.stack([di[i] for di, i in zip(state['ds'], state['idxs'])])                 # [B, K, K]
        same = torch.stack([si[i] for si, i in zip(state['sames'], state['idxs'])])
        logm = state['mask'][:, :, 1, None, :]                                                # [B, 1, 1, K]
        if not bool((logm > 0).any()):
            logm = None                                    # no repeated anchor slot in the batch: unmasked path
        return self.compiled('decoder_trunk_batch')(x, y, d, same, logm)

    def anchor_params(self, y, items, idxs):
        """Per-anchor translations Tm [B, K, T*3], linear parts B [B, K, T, 3, 3] and B_a p_a [B, K, T, 3]."""
        Tm, Bm = self.anchor_motion(y)
        center = torch.stack([it['vertices'][0, i].float() for it, i in zip(items, idxs)])
        with torch.autocast('cuda', enabled=False):
            BP = torch.einsum('bktij,bkj->bkti', Bm, center)
        return Tm.flatten(2), Bm, BP

    def final_batch(self, hq, x, d, same, pq, Tm, B, BP, mask):
        """Queries hq [B, N, D] -> displacement [B, N, T*3] = sum_a w_a (t_a + B_a (p - p_a))."""
        b = self.base
        module = b.decoder_final_ca
        a = module.fn
        q = a.to_q(module.norm_q(b.fc_query(hq)))
        k = a.to_k(module.norm_k(x))
        with torch.autocast('cuda', enabled=False):
            logits = q.float() @ k.float().transpose(1, 2) / math.sqrt(q.shape[-1])
            w = (logits + self.bias(d, same, len(b.enc_blocks), mask)[0, 0].float()).softmax(-1)   # [B, N, K]
            wt, wB, wBP = (w @ torch.cat([Tm.float(), B.float(), BP.float()], -1)).split(
                [Tm.shape[-1], B.shape[-1], BP.shape[-1]], -1)
            WB = wB.reshape(*w.shape[:2], self.T, 3, 3)
            lever = torch.einsum('bntij,bnj->bnti', WB, pq.float()) - wBP.reshape(*w.shape[:2], self.T, 3)
        return wt.float() + lever.flatten(2)

    def decode_at(self, state, items, vertex_lists, x, y, compiled=True):
        """Decoded absolute positions [B, T, n, 3] at the given vertex ids of each window (same count per window).
        compiled=False runs the final cross-attention eagerly (the auxiliary edge loss, as in the released training)."""
        hq = torch.cat([hi[:, v] for hi, v in zip(state['hs'], vertex_lists)])
        d = torch.stack([di[v] for di, v in zip(state['ds'], vertex_lists)])
        same = torch.stack([si[v] for si, v in zip(state['sames'], vertex_lists)])
        p0 = torch.stack([it['vertices'][0, v].float() for it, v in zip(items, vertex_lists)])
        Tm, Bm, BP = self.anchor_params(y, items, state['idxs'])
        out = (self.compiled('final_batch') if compiled else self.final_batch)(hq, x, d, same, p0, Tm, Bm.flatten(2), BP.flatten(2),
                                                                             state['mask'])
        B, n = p0.shape[:2]
        return p0[:, None] + out.reshape(B, n, self.T, 3).permute(0, 2, 1, 3)

    def decode_samples(self, state, items):
        """Prediction at the tracked samples [B, T, S, 3] (barycentric blend of the decoded face corners), plus the
        trunk tokens (x, y)."""
        x, y = self.trunk(state)
        corners = [it['corners'].reshape(-1) for it in items]
        pred = self.decode_at(state, items, corners, x, y)                                  # [B, T, 3S, 3]
        B = pred.shape[0]
        bary = torch.stack([it['bary'] for it in items]).to(pred.dtype)                       # [B, S, 3]
        pred = (pred.reshape(B, self.T, -1, 3, 3) * bary[:, None, :, :, None]).sum(3)
        return pred, (x, y)

    def forward_batch(self, items, sample=True):
        state = self.encode_batch(items, sample)
        pred, (x, y) = self.decode_samples(state, items)
        return pred, dict(state, trunk_x=x, trunk_y=y)
