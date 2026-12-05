"""A small text-conditioned U-Net that predicts the noise in a 28x28 image.

Conditioning: the timestep (sinusoidal) and the 384-number sentence embedding are mixed
into one vector, which scales and shifts the features inside every residual block (FiLM).
Self-attention runs at the 7x7 level, where every position can see the whole garment.
An all-zero embedding means "no prompt": that is what classifier-free guidance compares against.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TEXT_DIM = 384


def timestep_embedding(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.film = nn.Linear(cond, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(c)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + scale) + shift
        return self.skip(x) + self.c2(F.silu(h))


class SelfAttention(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm, self.attn = nn.GroupNorm(8, ch), nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)
        return x + self.attn(h, h, h, need_weights=False)[0].transpose(1, 2).view(B, C, H, W)


class UNet(nn.Module):
    def __init__(self, ch=64, cond=256):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(ch, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.txt = nn.Sequential(nn.Linear(TEXT_DIM, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.ch = ch
        c1, c2, c3 = ch, 2 * ch, 4 * ch
        self.inp = nn.Conv2d(1, c1, 3, padding=1)
        self.d1 = nn.ModuleList([ResBlock(c1, c1, cond), ResBlock(c1, c1, cond)])
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)                       # 28 -> 14
        self.d2 = nn.ModuleList([ResBlock(c2, c2, cond), ResBlock(c2, c2, cond)])
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)                       # 14 -> 7
        self.mid = nn.ModuleList([ResBlock(c3, c3, cond), ResBlock(c3, c3, cond)])
        self.mid_attn = SelfAttention(c3)
        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.u2 = nn.ModuleList([ResBlock(2 * c2, c2, cond), ResBlock(c2, c2, cond)])
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.u1 = nn.ModuleList([ResBlock(2 * c1, c1, cond), ResBlock(c1, c1, cond)])
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, text):
        c = self.t_mlp(timestep_embedding(t, self.ch)) + self.txt(text)
        h = self.inp(x)
        for b in self.d1:
            h = b(h, c)
        s1 = h
        h = self.down1(h)
        for b in self.d2:
            h = b(h, c)
        s2 = h
        h = self.down2(h)
        for b in self.mid:
            h = b(h, c)
        h = self.mid_attn(h)
        h = self.up2(F.interpolate(h, size=s2.shape[-2:], mode="nearest"))
        h = self.u2[1](self.u2[0](torch.cat([h, s2], 1), c), c)
        h = self.up1(F.interpolate(h, size=s1.shape[-2:], mode="nearest"))
        h = self.u1[1](self.u1[0](torch.cat([h, s1], 1), c), c)
        return self.out(h)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
