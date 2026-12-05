"""Train the text-conditioned diffusion model on Fashion-MNIST.

    python train.py --epochs 40

Each training image gets a random phrasing of its class (from text.TRAIN), embedded by
MiniLM. 10% of the time the embedding is zeroed, so the model also learns to generate
with no prompt, which classifier-free guidance needs. A small amount of noise is added to
the embedding so the model does not depend on the exact vectors of 60 phrases.
An exponential moving average (EMA) of the weights is kept and used for sampling.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import torch
import torch.nn.functional as F
import torchvision

from diffusion import T, q_sample
from model import UNet, n_params
from text import prompt_bank

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def fashion(train=True):
    ds = torchvision.datasets.FashionMNIST("data", train=train, download=True)
    x = ds.data.float().div(127.5).sub(1).unsqueeze(1)                  # [-1, 1]
    return x, ds.targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--emb_noise", type=float, default=0.02)
    ap.add_argument("--out", default="ckpt/unet.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    x, y = fashion(True)
    bank = prompt_bank()
    tr = bank["split"] == "train"
    E = torch.from_numpy(bank["emb"][tr]).to(dev)
    L = torch.from_numpy(bank["label"][tr])
    by_class = [torch.nonzero(L == c).flatten().to(dev) for c in range(10)]
    counts = torch.tensor([len(b) for b in by_class], device=dev)
    starts = torch.cumsum(torch.cat([torch.zeros(1, device=dev, dtype=torch.long), counts[:-1]]), 0)
    order = torch.cat(by_class)                                              # phrase ids grouped by class

    x, y = x.to(dev), y.to(dev)
    model = UNet().to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = a.epochs * (len(x) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.03)
    print(f"{n_params(model)/1e6:.2f}M params, {steps} steps, device={dev}", flush=True)
    log, t0, step = [], time.time(), 0
    for ep in range(a.epochs):
        perm = torch.randperm(len(x), device=dev)
        tot = 0.0
        for b in range(len(x) // a.bs):
            idx = perm[b * a.bs:(b + 1) * a.bs]
            x0, c = x[idx], y[idx]
            pick = starts[c] + (torch.rand(len(c), device=dev) * counts[c]).long()  # random phrasing of the class
            emb = E[order[pick]]
            emb = emb + a.emb_noise * torch.randn_like(emb)
            emb = torch.where((torch.rand(len(c), 1, device=dev) < a.p_uncond), torch.zeros_like(emb), emb)
            t = torch.randint(0, T, (len(c),), device=dev)
            noise = torch.randn_like(x0)
            loss = F.mse_loss(model(q_sample(x0, t, noise), t, emb), noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                d = min(0.999, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - d)
            tot += loss.item()
        log.append({"epoch": ep + 1, "loss": tot / (len(x) // a.bs), "minutes": (time.time() - t0) / 60})
        print(log[-1], flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        torch.save(ema.state_dict(), a.out)
    json.dump({"params": n_params(model), "epochs": a.epochs, "log": log}, open(a.out.replace(".pt", ".json"), "w"), indent=2)


if __name__ == "__main__":
    main()
