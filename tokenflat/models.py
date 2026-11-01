"""Backbones, their paper settings, and how T-flat is attached to them."""
from contextlib import contextmanager

import torch

# repo, sampling arguments, T-flat rho, alphas shown in the paper figures
MODELS = {
    'flux2k':      dict(repo='black-forest-labs/FLUX.2-klein-9B',
                        call=dict(num_inference_steps=4, guidance_scale=1.0),
                        rho=0.9, alphas=[-0.02, 0, 0.01, 0.02, 0.03]),
    'flux2k_base': dict(repo='black-forest-labs/FLUX.2-klein-base-9B',
                        call=dict(num_inference_steps=25, guidance_scale=4.0),
                        rho=0.7, alphas=[-0.003, 0, 0.0015, 0.003, 0.0045]),
    'qwen':        dict(repo='Qwen/Qwen-Image',
                        call=dict(num_inference_steps=25, true_cfg_scale=4.0, negative_prompt=' '),
                        rho=0.8, alphas=[-0.1, 0, 0.05, 0.1, 0.15]),
}


def load_pipeline(model: str, device='cuda', offload=False):
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(MODELS[model]['repo'], torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload(device=device) if offload else pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _sites(pipe):
    """The norm layers whose input is flattened, and whether text tokens precede the image tokens there.

    The norm feeds the residual branch only, so T-flat changes each block's update and leaves the
    residual stream itself untouched.
    FLUX.2 Klein: the 24 single-stream blocks, where the text tokens come first in the sequence.
    Qwen-Image: the image stream of the last 40 of its 60 double-stream blocks.
    """
    t = pipe.transformer
    if hasattr(t, 'single_transformer_blocks'):
        return [b.norm for b in t.single_transformer_blocks], True
    return [b.img_norm1 for b in t.transformer_blocks[20:]], False


@contextmanager
def apply_tokenflat(pipe, tokenflat):
    """Run `pipe` with T-flat inside this context. Only the conditional branch is changed.

    With CFG the pipelines call the transformer twice per step, conditional first, at the same
    timestep; so the conditional call is the one whose timestep differs from the previous call.
    """
    if not tokenflat.alpha:
        yield pipe
        return
    norms, text_first = _sites(pipe)
    state = dict(t=None, cond=False, n_text=0)

    def on_transformer(module, args, kwargs):
        t = float(pipe.current_timestep)
        state.update(cond=t != state['t'], t=t, n_text=kwargs['encoder_hidden_states'].shape[1])

    def on_norm(module, args):
        if not state['cond']:
            return None
        h, sigma = args[0], state['t'] / 1000
        if text_first:
            n = state['n_text']
            h = torch.cat((h[:, :n], tokenflat(h[:, n:], sigma)), dim=1)
        else:
            h = tokenflat(h, sigma)
        return (h, *args[1:])

    hooks = [pipe.transformer.register_forward_pre_hook(on_transformer, with_kwargs=True)]
    hooks += [m.register_forward_pre_hook(on_norm) for m in norms]
    try:
        yield pipe
    finally:
        for h in hooks:
            h.remove()
