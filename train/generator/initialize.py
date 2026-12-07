"""Initial weights of a generator training run.

  released     the released generator (anchor4d_generator.pt): fine-tuning
  checkpoint   a checkpoint of train.py (its EMA weights), e.g. the end of the flow stage for the correlation stage
  rdmesh       the released R-DMesh DiT (12 blocks, width 512): every block is followed by an inserted copy whose
               residual gate alpha starts at 0, so the 24-block network computes the same function as the 12-block one;
               input projection freshly initialized, output projection zero (x0 starts at the latent mean), time
               gate 1, camera branch zero output

The flow stage has no correlation reader. The correlation stage loads it from the initial weights when present,
else adds a fresh reader with a zero output layer (the model is unchanged at step 0).
"""
import re

import torch

from flow import Generator, fresh_corr_reader

INIT_SEED = 20261024


def _zero_camera(model):
    with torch.no_grad():
        for layer in (model.camera.coord, model.camera.pix):
            layer.weight.zero_()
            layer.bias.zero_()


def from_rdmesh(path):
    released = torch.load(path, map_location='cpu', weights_only=False)
    released = released.get('model_state_dict', released)
    state = {}
    for k, v in released.items():
        m = re.match(r'backbone\.resblocks\.(\d+)\.(.*)', k)
        if m:
            i, rest = int(m.group(1)), m.group(2)
            state[f'dit.backbone.resblocks.{2 * i}.{rest}'] = v
            state[f'dit.backbone.resblocks.{2 * i + 1}.block.{rest}'] = v.clone()
        elif not k.startswith(('input_proj.', 'output_proj.')):
            state[f'dit.{k}'] = v
    model = Generator()
    model.corr = None
    result = model.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    expected = {'dit.input_proj.weight', 'dit.input_proj.bias', 'dit.output_proj.weight', 'dit.output_proj.bias',
                'global_condition', 'stream_embed', 'time_gate'}
    missing = {k for k in result.missing_keys if not k.startswith('camera.') and not k.endswith('.alpha')}
    assert missing == expected, missing ^ expected
    torch.manual_seed(INIT_SEED)
    with torch.no_grad():
        model.dit.input_proj.reset_parameters()
        model.dit.output_proj.weight.zero_()
        model.dit.output_proj.bias.zero_()
        for k in range(1, len(model.dit.backbone.resblocks), 2):
            model.dit.backbone.resblocks[k].alpha.zero_()
        model.global_condition.zero_()
        model.stream_embed.zero_()
        model.time_gate.fill_(1.)
        model.camera.pix_norm.reset_parameters()
    _zero_camera(model)
    return model


def build(stage, init, path):
    """-> (Generator, normalization or None, tracker state or None, description)."""
    assert stage in ('flow', 'corr') and init in ('released', 'checkpoint', 'rdmesh')
    norm = tracker = None
    if init == 'rdmesh':
        model = from_rdmesh(path)
    else:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        state = ck['model'] if init == 'released' else ck['ema']
        norm, tracker = ck.get('norm'), ck.get('tracker')
        model = Generator()
        has_corr = any(k.startswith('corr.') for k in state)
        if not has_corr:
            model.corr = None
        model.load_state_dict(state, strict=True)
        del ck, state
    if stage == 'flow':
        model.corr = None
    elif model.corr is None:
        model.corr = fresh_corr_reader()
    return model, norm, tracker, dict(init=init, path=str(path))
