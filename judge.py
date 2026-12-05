"""A separate classifier trained on real Fashion-MNIST, used only to grade generated images.

"Does typing 'sneaker' produce a sneaker?" becomes a number: the fraction of generations this
classifier labels as the intended class. Its penultimate-layer features also give a
Frechet distance between real and generated images (an FID computed with this classifier's
features, not Inception's, so it is only comparable within this project).
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 49, 256), nn.ReLU())
        self.head = nn.Linear(256, 10)

    def forward(self, x, features=False):
        h = self.f(x)
        return h if features else self.head(h)


def train_judge(dev, path="ckpt/judge.pt", epochs=12):
    from train import fashion
    m = Judge().to(dev)
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=dev))
        return m.eval()
    x, y = fashion(True)
    xt, yt = fashion(False)
    x, y = x.to(dev), y.to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(x) // 256))
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(x), device=dev)
        for b in range(len(x) // 256):
            i = perm[b * 256:(b + 1) * 256]
            xb = x[i]
            if torch.rand(1).item() < 0.5:
                xb = xb.flip(-1)
            loss = F.cross_entropy(m(xb), y[i], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(m.state_dict(), path)
    print(f"judge test accuracy {accuracy(m, xt.to(dev), yt.to(dev)):.4f}")
    return m


@torch.no_grad()
def accuracy(m, x, y):
    return float(torch.cat([m(xb).argmax(1) for xb in x.split(1000)]).eq(y).float().mean())


@torch.no_grad()
def feats(m, x):
    return torch.cat([m(xb, features=True) for xb in x.split(1000)]).cpu().double().numpy()


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))
