"""Prompts and the text encoder.

The model is conditioned on a real sentence embedding, not a class number, so it can be
given any wording. The encoder is all-MiniLM-L6-v2 in the exact 8-bit ONNX file the
browser demo loads through Transformers.js, so training and the browser see the same
vectors: mean-pooled over tokens, then L2-normalized (384 numbers).

Each class has phrasings used for training and *held-out* phrasings the model never sees,
to test whether it understood the words or memorized ten strings.
"""
from __future__ import annotations

import os

import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

TRAIN = {
    0: ["t-shirt", "a t-shirt", "a tee", "a short-sleeved top", "a plain t-shirt", "a t-shirt top"],
    1: ["trousers", "a pair of trousers", "pants", "a pair of pants", "slacks", "long pants"],
    2: ["a pullover", "a sweater", "a jumper", "a knitted pullover", "a wool sweater", "a long-sleeved sweater"],
    3: ["a dress", "a summer dress", "a long dress", "a woman's dress", "a sleeveless dress", "a gown"],
    4: ["a coat", "a jacket", "a winter coat", "an overcoat", "a long coat", "a warm jacket"],
    5: ["a sandal", "sandals", "a pair of sandals", "an open-toe sandal", "a flip-flop", "a summer sandal"],
    6: ["a shirt", "a button-up shirt", "a collared shirt", "a dress shirt", "a long-sleeved shirt", "a blouse"],
    7: ["a sneaker", "sneakers", "a running shoe", "a trainer", "an athletic shoe", "a canvas sneaker"],
    8: ["a bag", "a handbag", "a purse", "a tote bag", "a shoulder bag", "a leather bag"],
    9: ["an ankle boot", "ankle boots", "a short boot", "a chelsea boot", "a leather boot", "a heeled boot"],
}
HELD_OUT = {
    0: ["a basic cotton tee shirt", "short sleeve top for summer"],
    1: ["jeans", "a pair of chinos"],
    2: ["a cozy knit jumper for winter", "a crewneck sweatshirt"],
    3: ["an evening frock", "a cocktail dress"],
    4: ["a raincoat", "a heavy parka"],
    5: ["beach footwear with straps", "slides"],
    6: ["an oxford shirt", "a formal top with buttons"],
    7: ["tennis shoes", "kicks for the gym"],
    8: ["a backpack", "a clutch for the evening"],
    9: ["a booties", "boots that stop at the ankle"],
}

REPO = "Xenova/all-MiniLM-L6-v2"
ONNX_FILE = "onnx/model_quantized.onnx"           # what Transformers.js loads for dtype "q8"


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json"))
        self.sess = ort.InferenceSession(hf_hub_download(REPO, ONNX_FILE), providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            enc = self.tok.encode(t)
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            h = self.sess.run(None, {k: feed[k] for k in self.inputs})[0][0]           # (tokens, 384)
            v = (h * mask[0, :, None]).sum(0) / mask.sum()
            out.append(v / np.linalg.norm(v))
        return np.stack(out).astype(np.float32)


def prompt_bank(cache="data/prompts.npz"):
    """Embeddings of every training and held-out phrasing, cached."""
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    enc = Encoder()
    rows = []
    for split, table in (("train", TRAIN), ("held_out", HELD_OUT)):
        for c, phrases in table.items():
            rows += [(split, c, p) for p in phrases]
    emb = enc([r[2] for r in rows])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    bank = {"split": np.array([r[0] for r in rows]), "label": np.array([r[1] for r in rows]),
            "text": np.array([r[2] for r in rows]), "emb": emb}
    np.savez(cache, **bank)
    return bank
