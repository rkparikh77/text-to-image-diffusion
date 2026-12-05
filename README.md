# text-to-image-diffusion

A text-to-image diffusion model built from scratch in PyTorch: a 6M-parameter U-Net trained to turn noise into clothing images (Fashion-MNIST), steered by a sentence encoder so you can type a prompt. It runs entirely in the browser.

**[Try it in your browser](https://rkparikh77.github.io/text-to-image-diffusion/)**: type "a sneaker", watch it denoise, and morph between two prompts.

## Results

Graded by a separate classifier (94.5% accurate on real test images) that checks whether each generated image is the class the prompt asked for. 50 DDIM steps, guidance 3, 500 images per row.

| Prompt wording | Generations matching the prompt |
|---|---|
| Wordings used in training ("a sneaker", "a winter coat") | **99.2%** |
| Wordings never seen in training ("jeans", "a crewneck sweatshirt") | 64.6% |

Matching the unseen wordings to a class by text embedding alone gets 70%, so most of the gap is the small sentence encoder, not the image model.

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
- One training seed. The full guidance and steps sweeps are being rerun with the fixed sampler.

## References

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020)
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (Song et al., 2021)
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) (Ho & Salimans, 2022)
- [Improved DDPM](https://arxiv.org/abs/2102.09672) (cosine schedule)

Project idea from Volkan's "5 AI projects I'd build if I was actually serious".
