"""Export the U-Net and the noise schedule for the browser demo, and check the export.

    python export_onnx.py      # ckpt/unet.pt -> web/unet.onnx, web/schedule.json, web/embeddings.json
"""
from __future__ import annotations

import json
import os

import numpy as np
import onnxruntime as ort
import torch

from diffusion import ABAR
from model import UNet
from text import Encoder

EXAMPLES = ["a sneaker", "a handbag", "a winter coat", "a summer dress", "a pair of trousers", "an ankle boot",
            "a sandal", "a t-shirt", "a wool sweater", "a collared shirt", "tennis shoes", "a heavy parka"]

if __name__ == "__main__":
    m = UNet()
    m.load_state_dict(torch.load("ckpt/unet.pt", map_location="cpu"))
    m.eval()
    os.makedirs("web", exist_ok=True)
    x, t, e = torch.randn(2, 1, 28, 28), torch.tensor([500, 500]), torch.randn(2, 384)
    torch.onnx.export(m, (x, t, e), "web/unet.onnx", input_names=["x", "t", "text"], output_names=["eps"],
                      dynamic_axes={"x": {0: "b"}, "t": {0: "b"}, "text": {0: "b"}, "eps": {0: "b"}},
                      opset_version=17, dynamo=False)
    json.dump([round(float(a), 8) for a in ABAR], open("web/schedule.json", "w"))
    # Python-side embeddings of the example prompts, so the page (and a parity test) can compare
    json.dump({p: [round(float(v), 6) for v in vec] for p, vec in zip(EXAMPLES, Encoder()(EXAMPLES))},
              open("web/embeddings.json", "w"))
    sess = ort.InferenceSession("web/unet.onnx", providers=["CPUExecutionProvider"])
    worst = 0.0
    for _ in range(5):
        x, t, e = torch.randn(2, 1, 28, 28), torch.randint(0, 1000, (2,)), torch.randn(2, 384)
        with torch.no_grad():
            ref = m(x, t, e).numpy()
        got = sess.run(None, {"x": x.numpy(), "t": t.numpy(), "text": e.numpy()})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    print(f"web/unet.onnx {os.path.getsize('web/unet.onnx')/1e6:.1f} MB; max |onnx - torch| = {worst:.2e}")
