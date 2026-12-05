"""Every number and figure in the README.

    python evaluate.py

1. Guidance sweep: for each guidance strength w, generate 100 images per class from the
   training phrasings and grade them (judge accuracy, Frechet distance to real test images).
2. Held-out phrasings: the same, from wordings the model never saw ("tennis shoes",
   "a heavy parka"), compared with matching those wordings to a class by text alone.
3. Steps sweep: DDIM with 10..250 network calls vs DDPM with all 1,000.
4. Figures: a sample grid, a prompt-interpolation strip, and a denoising GIF.
"""
from __future__ import annotations

import json
import os
import time

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from diffusion import ddim_sample, ddpm_sample
from judge import accuracy, feats, frechet, train_judge
from model import UNet
from text import CLASSES, Encoder, prompt_bank
from train import dev, fashion

PER_CLASS = 100


def load_model():
    m = UNet().to(dev)
    m.load_state_dict(torch.load("ckpt/unet.pt", map_location=dev))
    return m.eval()


def gen(model, emb, w, steps=50, seed=0, sampler="ddim", bs=500):
    out = []
    for i in range(0, len(emb), bs):
        e = emb[i:i + bs]
        if sampler == "ddpm":
            out.append(ddpm_sample(model, e, w=w, seed=seed + i))
        else:
            out.append(ddim_sample(model, e, w=w, steps=steps, seed=seed + i))
    return torch.cat(out)


def prompts_for(bank, split, per_class):
    """per_class prompts per class, cycling through that class's phrasings."""
    E, L = [], []
    for c in range(10):
        rows = np.nonzero((bank["split"] == split) & (bank["label"] == c))[0]
        pick = rows[np.arange(per_class) % len(rows)]
        E.append(bank["emb"][pick]); L += [c] * per_class
    return torch.from_numpy(np.concatenate(E)).to(dev), torch.tensor(L, device=dev)


def grade(judge, x, y, real_feats):
    return {"prompt_accuracy": accuracy(judge, x, y), "frechet": frechet(feats(judge, x), real_feats)}


def main():
    os.makedirs("results", exist_ok=True)
    model, judge, bank = load_model(), train_judge(dev), prompt_bank()
    xt, yt = fashion(False)
    real = feats(judge, xt.to(dev))
    res = {"judge_test_accuracy": accuracy(judge, xt.to(dev), yt.to(dev))}
    print("judge", res, flush=True)

    emb, lab = prompts_for(bank, "train", PER_CLASS)
    res["guidance"] = []
    for w in (0.0, 1.0, 2.0, 3.0, 5.0, 8.0):
        x = gen(model, emb, w)
        r = {"w": w, **grade(judge, x, lab, real)}
        res["guidance"].append(r); print(r, flush=True)

    best_w = 3.0
    hemb, hlab = prompts_for(bank, "held_out", PER_CLASS)
    tr = bank["split"] == "train"
    cent = np.stack([bank["emb"][tr & (bank["label"] == c)].mean(0) for c in range(10)])
    ho = ~tr
    res["held_out"] = {"diffusion": grade(judge, gen(model, hemb, best_w), hlab, real),
                       "text_nearest_class": float(((bank["emb"][ho] @ cent.T).argmax(1) == bank["label"][ho]).mean()),
                       "per_prompt": {}}
    for i in np.nonzero(ho)[0]:
        e = torch.from_numpy(np.repeat(bank["emb"][i:i + 1], 50, 0)).to(dev)
        x = gen(model, e, best_w, seed=int(i))
        pred = torch.cat([judge(xb).argmax(1) for xb in x.split(1000)]).cpu().numpy()
        res["held_out"]["per_prompt"][str(bank["text"][i])] = {
            "class": CLASSES[bank["label"][i]], "hit_rate": float((pred == bank["label"][i]).mean()),
            "most_common": CLASSES[int(np.bincount(pred, minlength=10).argmax())]}
    print("held out", {k: v for k, v in res["held_out"].items() if k != "per_prompt"}, flush=True)

    res["steps"] = []
    sub_e, sub_l = prompts_for(bank, "train", 30)
    for steps, sampler in ((10, "ddim"), (20, "ddim"), (50, "ddim"), (100, "ddim"), (250, "ddim"), (1000, "ddpm")):
        t0 = time.time()
        x = gen(model, sub_e, best_w, steps=steps, sampler=sampler)
        if dev.type == "mps":
            torch.mps.synchronize()
        r = {"sampler": sampler, "network_calls": steps, "seconds_per_image": (time.time() - t0) / len(x), **grade(judge, x, sub_l, real)}
        res["steps"].append(r); print(r, flush=True)
    json.dump(res, open("results/results.json", "w"), indent=2)
    figures(model, bank)


def figures(model, bank):
    enc = Encoder()
    prompts = ["a sneaker", "a handbag", "a winter coat", "a summer dress", "trousers", "an ankle boot", "tennis shoes", "a heavy parka"]
    emb = torch.from_numpy(np.repeat(enc(prompts), 8, 0)).to(dev)
    x = ddim_sample(model, emb, w=3.0, steps=50, seed=7)
    fig, axes = plt.subplots(len(prompts), 8, figsize=(8, len(prompts) * 1.05))
    for i, p in enumerate(prompts):
        for j in range(8):
            axes[i, j].imshow(x[i * 8 + j, 0].cpu(), cmap="gray_r", vmin=-1, vmax=1)
            axes[i, j].axis("off")
        axes[i, 0].set_title(f'"{p}"' + ("  (never seen)" if p in ("tennis shoes", "a heavy parka") else ""),
                             fontsize=9, loc="left", pad=3)
    fig.tight_layout(h_pad=0.6)
    fig.savefig("results/samples.png", dpi=170)

    # interpolation between two prompts with a fixed starting noise
    a, b = enc(["a sneaker", "an ankle boot"])
    ts = np.linspace(0, 1, 9)
    mix = np.stack([(1 - t) * a + t * b for t in ts])
    mix /= np.linalg.norm(mix, axis=1, keepdims=True)
    noise = torch.randn((1, 1, 28, 28), generator=torch.Generator().manual_seed(3)).repeat(9, 1, 1, 1).to(dev)
    xi = ddim_sample(model, torch.from_numpy(mix).float().to(dev), w=3.0, steps=50, x=noise)
    fig, axes = plt.subplots(1, 9, figsize=(9, 1.3))
    for j in range(9):
        axes[j].imshow(xi[j, 0].cpu(), cmap="gray_r", vmin=-1, vmax=1); axes[j].axis("off")
    axes[0].set_title('"a sneaker"', fontsize=8, loc="left"); axes[-1].set_title('"an ankle boot"', fontsize=8, loc="right")
    fig.tight_layout()
    fig.savefig("results/interpolation.png", dpi=170)

    # denoising GIF: what the model thinks the final image is, at each of 50 steps
    emb = torch.from_numpy(enc(["a sneaker", "a handbag", "a dress", "a coat"])).to(dev)
    _, path = ddim_sample(model, emb, w=3.0, steps=50, seed=11, return_path=True)
    frames = []
    for p in path + [path[-1]] * 12:
        row = np.concatenate([np.kron(((1 - p[i, 0].numpy()) / 2 * 255).clip(0, 255), np.ones((6, 6))) for i in range(4)], 1)
        frames.append(np.pad(row, 6, constant_values=255).astype(np.uint8))
    imageio.mimsave("results/denoise.gif", frames, duration=0.06, loop=0)


if __name__ == "__main__":
    main()
