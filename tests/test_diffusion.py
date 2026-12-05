import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import ABAR, T, ddim_sample, guided_eps, q_sample
from judge import frechet
from model import UNet
from text import HELD_OUT, TRAIN


def test_schedule_runs_from_clean_to_pure_noise():
    assert ABAR.shape == (T,) and ABAR[0] > 0.999 and ABAR[-1] < 1e-3
    assert torch.all(ABAR[1:] <= ABAR[:-1])


def test_q_sample_matches_the_formula():
    x0, n = torch.randn(4, 1, 28, 28), torch.randn(4, 1, 28, 28)
    t = torch.tensor([0, 10, 500, 999])
    a = ABAR[t].view(-1, 1, 1, 1)
    assert torch.allclose(q_sample(x0, t, n), a.sqrt() * x0 + (1 - a).sqrt() * n)


def test_ddim_inverts_a_perfect_noise_predictor():
    """If the network returned the true noise, DDIM must land exactly on the clean image."""
    x0 = torch.rand(2, 1, 28, 28) * 2 - 1
    noise = torch.randn_like(x0)

    class Oracle(torch.nn.Module):
        def forward(self, x, t, e):
            a = ABAR[t].view(-1, 1, 1, 1)
            return (x - a.sqrt() * x0.repeat(len(x) // 2, 1, 1, 1)) / (1 - a).sqrt()

    xT = q_sample(x0, torch.full((2,), T - 1), noise)
    out = ddim_sample(Oracle(), torch.zeros(2, 384), w=1.0, steps=20, x=xT)
    assert torch.allclose(out, x0, atol=1e-3)


def test_guidance_formula():
    m = UNet().eval()
    x, t, e = torch.randn(2, 1, 28, 28), torch.tensor([100, 100]), torch.randn(2, 384)
    with torch.no_grad():
        cond, unc = m(x, t, e), m(x, t, torch.zeros_like(e))
        assert torch.allclose(guided_eps(m, x, t, e, 3.0), unc + 3.0 * (cond - unc), atol=1e-5)
        assert torch.allclose(guided_eps(m, x, t, e, 0.0), unc, atol=1e-5)


def test_frechet_is_zero_for_identical_sets_and_grows_with_shift():
    a = np.random.default_rng(0).normal(size=(500, 8))
    assert frechet(a, a) < 1e-6
    assert frechet(a, a + 1.0) > 7.9


def test_held_out_wordings_never_appear_in_training():
    train = {p for ps in TRAIN.values() for p in ps}
    assert not train & {p for ps in HELD_OUT.values() for p in ps}


def test_ddim_clipping_keeps_eps_consistent():
    """Regression: a model that always predicts x0 = 3 gets clipped to x0 = 1. With eps re-derived
    from the clipped x0, DDIM must then follow the exact path x_t = sqrt(a_t) * 1 + sqrt(1 - a_t) * e
    for the starting noise e. Before the fix, x drifted toward 3 a little more at every step."""
    from diffusion import ABAR, ddim_sample

    seen = []

    class Overshoot(torch.nn.Module):
        def forward(self, x, t, text):
            seen.append((x.clone(), int(t[0])))
            a = ABAR[t].view(-1, 1, 1, 1)
            return (x - a.sqrt() * 3.0) / (1 - a).sqrt()

    ddim_sample(Overshoot(), torch.zeros(2, 384), w=1.0, steps=50)
    x_T, t_T = seen[0]
    e = (x_T - ABAR[t_T].sqrt()) / (1 - ABAR[t_T]).sqrt()
    for x, t in seen[1:]:
        assert torch.allclose(x, ABAR[t].sqrt() + (1 - ABAR[t]).sqrt() * e, atol=1e-4)
