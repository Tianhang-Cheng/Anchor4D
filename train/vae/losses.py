"""Training losses of the anchor VAE (all on one packed sub-batch of windows).

  recon     mean Euclidean distance at the tracked surface samples, frames 0..T-1
  kl        posterior KL per latent element (repeated anchor slots excluded), weight --kl-weight
  edge_log  |log(l_pred + eps) - log(l_gt + eps)| on random face edges (wrinkles / stretch), weight --edge-log-weight
  param     per-anchor translation t_a vs the GT displacement of the anchor vertex, and linear part B_a vs the GT
            per-vertex deformation gradient - I, weights --param-t-weight / --param-b-weight
  mcr       latent local continuity: decodes of z + a rms(mu) n for two noise levels a stay close, weight --mcr-weight
  normal    per-frame face-normal angle of the prediction vs GT (radians, frames 1..T-1) on random non-degenerate faces,
            GT frame-0 area weighted, weight --normal-weight (off by default)
"""

import torch

from .model import autocast


def recon_loss(pred, items):
    target = torch.stack([it['points'] for it in items])
    return (pred.float() - target).norm(dim=-1).mean()


def edge_log_loss(model, state, items, edges, gen, eps_rel=0.1, min_rel=0.01):
    """Per window `edges` random face edges (faces drawn with replacement), decoded from the final latents at their
    end points; frames 1..T-1. eps = eps_rel x the window's median GT edge; GT edges shorter than min_rel x median are
    masked. Returns (loss, signed mean log ratio, detached)."""
    ends = []
    for it in items:
        f = it['faces'][torch.randint(len(it['faces']), ((edges + 2) // 3,), generator=gen).to(it['faces'].device)]
        e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])[:edges]
        ends.append(torch.cat([e[:, 0], e[:, 1]]))
    with autocast():
        pos = model.decode_at(state, items, ends, state['trunk_x'], state['trunk_y'], compiled=False)   # [B, T, 2E, 3]
    T = items[0]['vertices'].shape[0]
    pos = pos[:, 1:T].float()
    gt = torch.stack([it['vertices'][1:T, v].float() for it, v in zip(items, ends)])
    lp = (pos[:, :, :edges] - pos[:, :, edges:]).norm(dim=-1)
    lg = (gt[:, :, :edges] - gt[:, :, edges:]).norm(dim=-1)
    med = lg.flatten(1).median(1).values[:, None, None]
    ok = (lg > min_rel * med).float()
    eps = (eps_rel * med).clamp_min(1e-12)
    r = torch.log(lp + eps) - torch.log(lg + eps)
    n = ok.sum().clamp_min(1)
    return (r.abs() * ok).sum() / n, ((r * ok).sum() / n).detach()


def normal_loss(model, state, items, count, gen):
    """Per window `count` random non-sliver faces (with replacement when fewer), decoded from the final latents at their
    corners; angle between predicted and GT face normals on frames 1..T-1, GT frame-0 area weighted; mean over windows."""
    picks = []
    for it in items:
        faces, gt0 = it['faces'], it['vertices'][0].float()
        a, b, c = gt0[faces[:, 0]], gt0[faces[:, 1]], gt0[faces[:, 2]]
        area2 = torch.cross(b - a, c - a, dim=-1).norm(dim=-1)
        longest = torch.stack([(b - a).norm(dim=-1), (c - a).norm(dim=-1), (c - b).norm(dim=-1)], -1).amax(-1)
        ok = torch.nonzero(area2 > 1e-3 * longest.square().clamp_min(1e-20)).flatten()
        if len(ok) == 0:   # every rest face degenerate: take all, the area weight zeroes them
            ok = torch.arange(len(faces), device=faces.device)
        r = torch.randint(len(ok), (count,), generator=gen) if len(ok) < count else torch.randperm(len(ok), generator=gen)[:count]
        picks.append(ok[r.to(ok.device)])
    corners = [it['faces'][f].flatten() for it, f in zip(items, picks)]                  # [3F] each
    with autocast():
        pred = model.decode_at(state, items, corners, state['trunk_x'], state['trunk_y'], compiled=False)   # [B, T, 3F, 3]
    pred = pred.float()
    gt = torch.stack([it['vertices'][:, v].float() for it, v in zip(items, corners)])

    def normals(x):
        x = x.reshape(*x.shape[:2], -1, 3, 3)
        return torch.cross(x[..., 1, :] - x[..., 0, :], x[..., 2, :] - x[..., 0, :], dim=-1)
    T = gt.shape[1]
    n_pred, n_gt = normals(pred[:, 1:T]), normals(gt[:, 1:])
    area0 = normals(gt[:, :1])[:, 0].norm(dim=-1)                                         # [B, F]
    valid = (n_gt.norm(dim=-1) > 1e-3 * area0[:, None]) & (area0[:, None] > 0)            # GT-collapsed faces masked
    cross = torch.cross(n_pred, n_gt, dim=-1).square().sum(-1).add(1e-24).sqrt()         # smoothed: finite gradient at 0
    angle = torch.atan2(cross, (n_pred * n_gt).sum(-1)) * valid
    weight = area0[:, None] * valid
    return ((angle * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-20)).mean()


def vertex_deformation_gradients(V, faces):
    """V [T, N, 3], faces [F, 3] -> per-vertex deformation gradient [T, N, 3, 3] (area-weighted mean over the incident
    non-sliver faces, F_f = M_t M_0^-1 with M = [e1, e2, n / sqrt|n|]) and valid [N]."""
    V = V.double()
    e1 = V[:, faces[:, 1]] - V[:, faces[:, 0]]
    e2 = V[:, faces[:, 2]] - V[:, faces[:, 0]]
    n = torch.cross(e1, e2, dim=-1)
    nn_ = n.norm(dim=-1, keepdim=True)
    M = torch.stack([e1, e2, n / nn_.clamp_min(1e-20).sqrt()], -1)
    area0 = 0.5 * nn_[0, :, 0]
    longest = torch.stack([e1[0].norm(dim=-1), e2[0].norm(dim=-1), (e2[0] - e1[0]).norm(dim=-1)], -1).amax(-1)
    ok = area0 > 1e-3 * longest.square()
    eye = torch.eye(3, dtype=M.dtype, device=M.device)
    Ff = M @ torch.linalg.inv(torch.where(ok[:, None, None], M[0], eye))[None]
    weight = area0 * ok
    N = V.shape[1]
    acc = torch.zeros(V.shape[0], N, 9, dtype=V.dtype, device=V.device)
    mass = torch.zeros(N, dtype=V.dtype, device=V.device)
    acc.index_add_(1, faces.reshape(-1), (Ff.reshape(*Ff.shape[:2], 1, 9) * weight[None, :, None, None])
                   .expand(-1, -1, 3, -1).reshape(V.shape[0], -1, 9))
    mass.index_add_(0, faces.reshape(-1), weight[:, None].expand(-1, 3).reshape(-1))
    valid = mass > 0
    Fv = acc / mass.clamp_min(1e-30)[None, :, None]
    Fv[:, ~valid] = eye.reshape(9)
    return Fv.reshape(V.shape[0], N, 3, 3).float(), valid


def param_loss(model, state, items):
    """(mean |t_a - t_a*| over anchors x frames 1.., masked mean |B_a - B_a*|_F), averaged over windows."""
    with autocast():
        Tm, Bm = model.anchor_motion(state['trunk_y'])
    lt, lb = [], []
    for i, (it, idx) in enumerate(zip(items, state['idxs'])):
        V = it['vertices'].float()
        with torch.no_grad():
            Fv, valid = vertex_deformation_gradients(V, it['faces'].long())
            t_gt = (V[:, idx] - V[:1, idx]).permute(1, 0, 2)
            B_gt = (Fv[:, idx] - torch.eye(3, device=V.device)).permute(1, 0, 2, 3)
            m = (valid[idx].float()[:, None] * torch.isfinite(B_gt).all(-1).all(-1).float())[:, 1:]
            B_gt = torch.nan_to_num(B_gt).clamp(-10, 10)
        lt.append((Tm[i, :, 1:].float() - t_gt[:, 1:]).norm(dim=-1).mean())
        lb.append(((Bm[i, :, 1:].float() - B_gt[:, 1:]).flatten(-2).norm(dim=-1) * m).sum() / m.sum().clamp_min(1))
    return torch.stack(lt).mean(), torch.stack(lb).mean()


def mcr_loss(model, state, pred, items, alphas, gen):
    """z_m = z + a_m rms(mu) n, z_l = z + a_l rms(mu) n (one noise direction n per window, masked slots stay zero, rms
    per window detached); loss = |D(z_m) - sg(D(z))| + |D(z_l) - sg(D(z_m))| at the tracked samples.
    Returns (loss, first term detached)."""
    mu, z = state['mu'].float(), state['z'].float()
    keep = (mu.abs().sum(-1, keepdim=True) > 0).float()
    rms = (mu.square() * keep).sum((1, 2), keepdim=True).div(
        keep.sum((1, 2), keepdim=True).clamp_min(1) * mu.shape[-1]).sqrt().detach()
    n = torch.randn(z.shape, generator=gen).to(z.device) * keep * rms
    with autocast():
        pm = model.decode_samples(dict(state, z=z + alphas[0] * n), items)[0]
        pl = model.decode_samples(dict(state, z=z + alphas[1] * n), items)[0]
    first = (pm.float() - pred.detach().float()).norm(dim=-1).mean()
    return first + (pl.float() - pm.detach().float()).norm(dim=-1).mean(), first.detach()
