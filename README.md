# text-to-image-diffusion: Text-to-Image Diffusion Model from Scratch (DDIM + Classifier-Free Guidance)

**A generative AI pipeline built end to end in PyTorch: a text-conditioned denoising diffusion model (U-Net with FiLM and self-attention) steered by sentence embeddings, sampled with DDIM and classifier-free guidance, running fully on-device in the browser.**

A text-to-image diffusion model built from scratch in PyTorch: a 6M-parameter U-Net trained to turn noise into clothing images (Fashion-MNIST), steered by a sentence encoder so you can type a prompt. It runs entirely in the browser.

**[Try it in your browser](https://rkparikh77.github.io/text-to-image-diffusion/)**: type "a sneaker", watch it denoise, and morph between two prompts.

## Highlights

- **Prompt fidelity:** 99.7% of generations match the prompt, graded by an independent classifier; 65.9% for wordings never seen in training.
- **Classifier-free guidance trade-off, measured:** prompt accuracy 7.8% to 100% from w = 0 to 8, while a Frechet (FID-style) distance to real images is best at w = 1.
- **Fast sampling:** DDIM reaches 99.7% in 10 network calls (9 ms per image); 50-step DDIM matches 1,000-step DDPM with 20x fewer calls.
- **Sampler numerics:** root-caused a bug where quality fell as steps rose (noise estimate not re-derived after x0 clipping); fixed with a regression test.
- **On-device inference:** U-Net exported to ONNX (4e-6 parity with PyTorch), MiniLM text encoder via Transformers.js, DDIM loop in JavaScript.

## Results

Graded by a separate classifier (94.5% accurate on real test images) that checks whether each generated image is the class the prompt asked for. 50 DDIM steps, guidance 3, 1,000 images per row (100 per class).

| Prompt wording | Generations matching the prompt |
|---|---|
| Wordings used in training ("a sneaker", "a winter coat") | **99.7%** |
| Wordings never seen in training ("jeans", "a crewneck sweatshirt") | 65.9% |

Matching the unseen wordings to a class by text embedding alone gets 70%, so most of the gap is the small sentence encoder, not the image model. Per wording it is all or nothing: "jeans", "tennis shoes" and "a raincoat" hit 98-100%, while "a pair of chinos", "an evening frock" and "a heavy parka" hit 0% (they come out as sandals or boots).

**Guidance trades prompt accuracy for realism**, the classic classifier-free guidance curve. Fréchet distance is computed on the judge's features against real test images (an FID with an in-domain feature extractor; lower is closer to real):

| Guidance w | 0 | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|---|
| Prompt accuracy | 7.8% | 87.1% | 97.7% | 99.7% | 99.9% | 100% |
| Fréchet distance | 66.5 | **13.5** | 26.0 | 57.5 | 111.8 | 159.0 |

w = 0 ignores the prompt (7.8%, near the 10% of chance); w = 1 gives the most realistic images; the demo uses w = 3 for reliable prompt following.

**Steps: 10 DDIM calls are enough.** Guidance 3, 300 images per row, Apple M-series GPU:

| Sampler | Network calls | Prompt accuracy | Fréchet | ms per image |
|---|---|---|---|---|
| DDIM | 10 | 99.7% | 72.1 | 9 |
| DDIM | 20 | 100% | 66.3 | 18 |
| DDIM | 50 | 99.7% | 62.2 | 45 |
| DDIM | 250 | 99.3% | 59.7 | 229 |
| DDPM | 1,000 | 99.7% | 75.0 | 891 |

DDIM at 50 steps matches DDPM's accuracy with 20x fewer network calls and a lower Fréchet distance.

![Samples, including two wordings never seen in training](results/samples.png)
![Morphing from "a sneaker" to "an ankle boot"](results/interpolation.png)

**A sampler bug worth knowing about.** The first evaluation got *worse* with more sampling steps (27% at 50 steps, 14% at 250), the opposite of how diffusion should behave. The sampler clipped its estimate of the clean image to the valid pixel range but kept using the old noise estimate, which no longer matched it; the mismatch compounded every step. Re-deriving the noise from the clipped image fixed it (99.7% at 50 steps, 99.3% at 250). `tests/test_diffusion.py` has a regression test that fails on the old code.

## How it works

- **Text** (`text.py`): prompts are embedded with all-MiniLM-L6-v2 (the same quantized ONNX file in Python and in the browser, so training and the demo see identical vectors). Each training image gets a random phrasing of its class.
- **Model** (`model.py`): a U-Net with FiLM conditioning on the timestep and text, and self-attention at 7x7.
- **Diffusion** (`diffusion.py`): cosine noise schedule over 1,000 steps, noise-prediction loss, DDIM sampling with classifier-free guidance (the prompt is dropped 10% of the time in training so one network learns both conditional and unconditional prediction).
- **Training** (`train.py`): 40 epochs, AdamW, one-cycle schedule, EMA weights; 76 minutes on an M-series Mac.
- **Browser** (`web/`): the U-Net exported to ONNX (matches PyTorch to 4e-6), the DDIM loop written in JavaScript, MiniLM via Transformers.js.

## Run it

```bash
pip install -r requirements.txt
python train.py --epochs 40
python evaluate.py          # guidance sweep, held-out wordings, steps sweep, figures
python export_onnx.py       # web/unet.onnx
python -m pytest tests -q
```

## Caveats

- 28x28 grayscale clothing in ten classes. The model cannot draw anything outside those classes: "a red car" still comes out as clothing.
- One training seed; the 28x28 Fréchet numbers are not comparable to published FID scores.

## References

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020)
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (Song et al., 2021)
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) (Ho & Salimans, 2022)
- [Improved DDPM](https://arxiv.org/abs/2102.09672) (cosine schedule)

Project idea from Volkan's "5 AI projects I'd build if I was actually serious".
