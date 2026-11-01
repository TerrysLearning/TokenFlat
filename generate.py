"""Generate images with T-flat at several detail strengths alpha (alpha = 0 is the baseline).

    python generate.py --model flux2k
    python generate.py --model qwen --prompts "A slime monster." --alphas 0 0.1

Images go to <out_dir>/p{prompt_id:03d}/alpha_{alpha}.png, the settings to <out_dir>/config.json.
Every alpha starts from the same initial noise, so the images differ only by T-flat.
"""
import argparse
import json
import os

import torch

from tokenflat import MODELS, TokenFlat, apply_tokenflat, load_pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='flux2k', choices=list(MODELS),
                   help='flux2k = FLUX.2-klein-9B, flux2k_base = FLUX.2-klein-base-9B, qwen = Qwen-Image')
    p.add_argument('--prompts', default='assets/example_prompts.json', help='.json list of prompts, or a single prompt')
    p.add_argument('--alphas', type=float, nargs='+', default=None, help='detail strengths; default: the paper figures')
    p.add_argument('--rho', type=float, default=None, help='peak of the scheduler; default: flux2k 0.9, flux2k_base 0.7, qwen 0.8')
    p.add_argument('--kappa', type=float, default=40.0, help='sharpness of the scheduler peak')
    p.add_argument('--resolution', type=int, default=768)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', default=None, help='default: outputs/<model>')
    p.add_argument('--offload', action='store_true', help='CPU offload, for GPUs with less memory')
    args = p.parse_args()
    cfg = MODELS[args.model]
    args.alphas = args.alphas if args.alphas is not None else cfg['alphas']
    args.rho = args.rho or cfg['rho']
    args.out_dir = args.out_dir or f'outputs/{args.model}'

    if args.prompts.endswith('.json'):
        with open(args.prompts) as f:
            prompts = json.load(f)
    else:
        prompts = [args.prompts]
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    pipe = load_pipeline(args.model, offload=args.offload)
    for pid, prompt in enumerate(prompts):
        d = os.path.join(args.out_dir, f'p{pid:03d}')
        os.makedirs(d, exist_ok=True)
        for alpha in args.alphas:
            with apply_tokenflat(pipe, TokenFlat(alpha=alpha, rho=args.rho, kappa=args.kappa)):
                image = pipe(prompt=prompt, height=args.resolution, width=args.resolution,
                             generator=torch.Generator().manual_seed(args.seed), **cfg['call']).images[0]
            image.save(os.path.join(d, f'alpha_{alpha:g}.png'))
        print(f'p{pid:03d} {prompt!r}', flush=True)


if __name__ == '__main__':
    main()
