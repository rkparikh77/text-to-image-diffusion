"""DDPM noise schedule, training loss, and two samplers with classifier-free guidance.

Forward process: x_t = sqrt(a_t) x_0 + sqrt(1 - a_t) e, with a cosine schedule over T = 1000
steps (Nichol & Dhariwal, 2021). The network learns to predict e.

Sampling, from pure noise:
  ddpm  the original stochastic sampler, one network call per step (T calls)
  ddim  deterministic and can skip steps, so 20-50 calls are enough (Song et al., 2021)

Classifier-free guidance (Ho & Salimans, 2022): during training the prompt is dropped 10%
of the time, so one network predicts both with and without it. At sampling time,
e = e_uncond + w (e_cond - e_uncond); w > 1 pushes harder toward the prompt.
"""
from __future__ import annotations

import math

import torch

T = 1000


def cosine_alphas_cumprod(T=T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    a = (f / f[0]).clamp(1e-5, 1.0)
    betas = (1 - a[1:] / a[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


ABAR = cosine_alphas_cumprod()


def q_sample(x0, t, noise):
    a = ABAR.to(x0.device)[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


def guided_eps(model, x, t, emb, w):
    """One batched call for the conditional and unconditional predictions."""
    if w == 1.0:
        return model(x, t, emb)
    both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([emb, torch.zeros_like(emb)]))
    cond, uncond = both.chunk(2)
    return uncond + w * (cond - uncond)


@torch.no_grad()
def ddim_sample(model, emb, w=3.0, steps=50, x=None, seed=0, eta=0.0, return_path=False):
    """emb: (B, 384). Returns images in [-1, 1] (and optionally the predicted x0 at each step)."""
    dev = emb.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    if x is None:
        x = torch.randn((len(emb), 1, 28, 28), generator=g).to(dev)
    ts = torch.linspace(T - 1, 0, steps).round().long()
    abar = ABAR.to(dev)
    path = []
    for i, t in enumerate(ts):
        tt = torch.full((len(x),), int(t), device=dev, dtype=torch.long)
        eps = guided_eps(model, x, tt, emb, w)
        a = abar[t]
        x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()   # keep eps consistent with the clipped x0, or the error compounds every step
        if return_path:
            path.append(x0.cpu())
        a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
        sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).sqrt()
        noise = torch.randn(x.shape, generator=g).to(dev) if eta > 0 else 0.0
        x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * noise
    return (x, path) if return_path else x


@torch.no_grad()
def ddpm_sample(model, emb, w=3.0, seed=0):
    """Ancestral sampling through all T steps (equivalent to DDIM with eta = 1 and every step)."""
    return ddim_sample(model, emb, w=w, steps=T, seed=seed, eta=1.0)
