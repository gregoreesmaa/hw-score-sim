"""Unit tests for StridelessStrokeRefiner and light MTF/JPEG realism pass."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from hw_score_sim.neural_stroke_refiner import (
    StridelessStrokeRefiner,
    apply_light_mtf_jpeg_pass,
    edge_moment_loss,
    spectral_power_loss,
    structural_ink_loss,
)


def test_strideless_architecture_invariants() -> None:
    model = StridelessStrokeRefiner(base_ch=16, dilations=(1, 2, 4, 2, 1))
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            assert m.stride == (1, 1), f"Expected stride=(1,1), got {m.stride}"
        assert not isinstance(m, (nn.ConvTranspose2d, nn.PixelShuffle, nn.Upsample))


def test_zero_init_identity_and_shape_parity() -> None:
    model = StridelessStrokeRefiner(base_ch=16, dilations=(1, 2, 4, 2, 1), ink_gate=True)
    model.eval()
    x = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-6), "Zero-initialized refiner must be exact identity"


def test_bounded_residual_and_numpy_helper_cpu() -> None:
    model = StridelessStrokeRefiner(base_ch=12, dilations=(1, 2, 1), max_delta=0.20, ink_gate=True)
    # Perturb output weights so delta is non-zero
    with torch.no_grad():
        model.out_conv.weight.fill_(0.5)
        model.out_conv.bias.fill_(0.2)

    img = np.full((64, 64), 0.92, dtype=np.float32)
    img[20:24, 8:56] = 0.15  # synthetic staff line
    out1 = model.refine_grayscale_array(img, seed=7)
    out2 = model.refine_grayscale_array(img, seed=7)

    assert out1.shape == img.shape
    assert out1.dtype == np.float32
    assert np.allclose(out1, out2, atol=1e-6), "Seeded CPU refinement must be deterministic"
    assert float(out1.min()) >= 0.0 and float(out1.max()) <= 1.0
    assert float(np.max(np.abs(out1 - img))) <= 0.20 + 1e-4


def test_losses_and_light_mtf_jpeg_pass() -> None:
    x = torch.rand(4, 1, 64, 64, requires_grad=True)
    r = torch.rand(4, 1, 64, 64)
    loss = structural_ink_loss(x, r) + edge_moment_loss(x, r) + spectral_power_loss(x, r)
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    rng = np.random.default_rng(123)
    patch = np.full((64, 64), 0.90, dtype=np.float32)
    patch[30:33, 5:59] = 0.12
    out = apply_light_mtf_jpeg_pass(patch, rng=rng, psf_sigma=0.42, grain_std=0.008, jpeg_quality=88)
    assert out.shape == patch.shape
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
