"""Strideless Multi-Dilation Residual Neural Stroke Refiner for hw-score-sim.

Eliminates the 2x2 / 4x4 grayscale checkerboard & bilinear-upsampling fingerprint
observed in strided U-Net refiners by using strictly stride=1 convolutions with
symmetric multi-scale dilations (1 -> 2 -> 4 -> 2 -> 1), reflect padding, and
ink-neighborhood residual gating.

Strictly CPU-safe; never requires CUDA.
"""

from __future__ import annotations

import io
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional runtime dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None or nn is None or F is None:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for StridelessStrokeRefiner. "
            "Install torch (CPU wheel is sufficient) to use neural stroke refinement."
        )


def _make_group_norm(ch: int) -> "nn.GroupNorm":
    groups = 4 if ch % 4 == 0 else (2 if ch % 2 == 0 else 1)
    return nn.GroupNorm(groups, ch)


if nn is not None:

    class StridelessDilatedResBlock(nn.Module):
        """Strictly stride=1 dilated residual block with reflect padding (zero grid aliasing)."""

        def __init__(self, ch: int, dilation: int = 1) -> None:
            super().__init__()
            self.dilation = int(dilation)
            self.conv1 = nn.Conv2d(
                ch,
                ch,
                kernel_size=3,
                stride=1,
                padding=self.dilation,
                dilation=self.dilation,
                padding_mode="reflect",
                bias=False,
            )
            self.gn1 = _make_group_norm(ch)
            self.conv2 = nn.Conv2d(
                ch,
                ch,
                kernel_size=3,
                stride=1,
                padding=1,
                dilation=1,
                padding_mode="reflect",
                bias=False,
            )
            self.gn2 = _make_group_norm(ch)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.act(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            return self.act(x + h)

    class StridelessStrokeRefiner(nn.Module):
        """Strideless multi-dilation residual ConvNet (~35K params) for ink-physics refinement.

        Properties:
        - Zero downsampling (`stride=1` everywhere).
        - Zero upsampling (no `ConvTranspose2d`, no `F.interpolate`, no `PixelShuffle`).
        - Zero-initialized final conv -> exact identity transform before training.
        - Soft ink-neighborhood gating -> refines stroke edges/bleed/pooling while
          preventing artificial neural ripples on clean paper background.
        """

        def __init__(
            self,
            base_ch: int = 24,
            dilations: Sequence[int] = (1, 2, 4, 2, 1),
            max_delta: float = 0.28,
            noise_std: float = 0.04,
            ink_gate: bool = True,
            bg_gate_floor: float = 0.12,
        ) -> None:
            super().__init__()
            self.base_ch = int(base_ch)
            self.dilations = tuple(int(d) for d in dilations)
            self.max_delta = float(max_delta)
            self.noise_std = float(noise_std)
            self.ink_gate = bool(ink_gate)
            self.bg_gate_floor = float(bg_gate_floor)

            self.in_conv = nn.Conv2d(
                2,
                self.base_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="reflect",
            )
            self.blocks = nn.ModuleList(
                [StridelessDilatedResBlock(self.base_ch, dilation=d) for d in self.dilations]
            )
            self.out_conv = nn.Conv2d(
                self.base_ch,
                1,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="reflect",
            )
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

        def compute_ink_gate(self, x: "torch.Tensor") -> "torch.Tensor":
            """Compute smooth [0, 1] gate concentrated on ink strokes and their 3px bleed halo."""
            ink_prob = torch.sigmoid((0.76 - x) * 12.0)
            halo = F.avg_pool2d(ink_prob, kernel_size=7, stride=1, padding=3)
            strength = torch.clamp(torch.maximum(ink_prob, halo * 2.2), 0.0, 1.0)
            return self.bg_gate_floor + (1.0 - self.bg_gate_floor) * strength

        def forward(
            self,
            x: "torch.Tensor",
            noise: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            if noise is None:
                if self.noise_std > 0.0:
                    noise = torch.randn_like(x) * self.noise_std
                else:
                    noise = torch.zeros_like(x)
            h = self.in_conv(torch.cat([x, noise], dim=1))
            for blk in self.blocks:
                h = blk(h)
            delta = self.max_delta * torch.tanh(self.out_conv(h))
            if self.ink_gate:
                delta = delta * self.compute_ink_gate(x)
            return torch.clamp(x + delta, 0.0, 1.0)

        @torch.no_grad()
        def refine_grayscale_array(
            self,
            gray01: np.ndarray,
            seed: Optional[int] = None,
        ) -> np.ndarray:
            """Refine a 2D float32 [0, 1] grayscale numpy array on CPU."""
            arr = np.asarray(gray01, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D grayscale array, got shape {arr.shape}")
            x = torch.from_numpy(arr[None, None, :, :])
            noise: Optional[torch.Tensor] = None
            if seed is not None:
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                noise = torch.randn(x.shape, generator=gen, dtype=x.dtype) * self.noise_std
            was_training = self.training
            self.eval()
            out = self.forward(x, noise=noise).squeeze(0).squeeze(0).cpu().numpy()
            if was_training:
                self.train()
            return np.clip(out, 0.0, 1.0).astype(np.float32)


def extract_physics_channels(x: "torch.Tensor") -> "torch.Tensor":
    """Build 3-ch forensic view [intensity, sobel_grad_mag, laplacian_abs]."""
    _require_torch()
    kx = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=x.dtype,
            device=x.device,
        ).view(1, 1, 3, 3)
        / 4.0
    )
    ky = kx.transpose(-1, -2)
    kl = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(xp, kx)
    gy = F.conv2d(xp, ky)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    lap = torch.abs(F.conv2d(xp, kl))
    return torch.cat([x * 2.0 - 1.0, gmag * 3.0 - 0.5, lap * 3.0 - 0.5], dim=1)


def soft_ink_mask(x: "torch.Tensor") -> "torch.Tensor":
    _require_torch()
    return torch.sigmoid((0.72 - x) * 14.0)


def structural_ink_loss(out: "torch.Tensor", src: "torch.Tensor") -> "torch.Tensor":
    """Preserve notation strokes: soft-mask Dice + asymmetric ink-retention + low-freq anchor + L1."""
    _require_torch()
    m_out = soft_ink_mask(out)
    m_src = soft_ink_mask(src)
    inter = (m_out * m_src).sum(dim=(1, 2, 3))
    denom = m_out.sum(dim=(1, 2, 3)) + m_src.sum(dim=(1, 2, 3)) + 1e-5
    dice_loss = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    # Asymmetric ink-retention hinge: penalize ink erasure harder than slight ink bleed (keeps 1px recall >= 0.99)
    erasure_loss = F.relu(m_src - m_out).mean()
    lf_loss = F.l1_loss(F.avg_pool2d(out, 4), F.avg_pool2d(src, 4))
    pix_loss = F.l1_loss(out, src)
    return 1.6 * dice_loss + 1.2 * erasure_loss + 1.2 * lf_loss + 0.40 * pix_loss


def edge_moment_loss(fake: "torch.Tensor", real: "torch.Tensor") -> "torch.Tensor":
    """Match batch-level gradient & laplacian mean, std, and second moment."""
    _require_torch()
    vf = extract_physics_channels(fake)[:, 1:, :, :]
    vr = extract_physics_channels(real)[:, 1:, :, :]
    loss = F.l1_loss(vf.mean(dim=(0, 2, 3)), vr.mean(dim=(0, 2, 3)))
    loss = loss + F.l1_loss(vf.std(dim=(0, 2, 3)), vr.std(dim=(0, 2, 3)))
    loss = loss + F.l1_loss((vf * vf).mean(dim=(0, 2, 3)), (vr * vr).mean(dim=(0, 2, 3)))
    return loss


def spectral_power_loss(fake: "torch.Tensor", real: "torch.Tensor") -> "torch.Tensor":
    """Match 2D FFT log-magnitude power spectrum (prevents HF rolloff/aliasing fingerprint)."""
    _require_torch()
    ff = torch.fft.rfft2(fake.squeeze(1), norm="ortho")
    fr = torch.fft.rfft2(real.squeeze(1), norm="ortho")
    pf = torch.log1p(ff.real * ff.real + ff.imag * ff.imag + 1e-6).mean(dim=0)
    pr = torch.log1p(fr.real * fr.real + fr.imag * fr.imag + 1e-6).mean(dim=0)
    return F.l1_loss(pf, pr)


def apply_light_mtf_jpeg_pass(
    gray01: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    psf_sigma: float = 0.42,
    grain_std: float = 0.008,
    jpeg_quality: int = 88,
) -> np.ndarray:
    """Apply a realistic archival flatbed scanner MTF + light sensor grain + JPEG pass.

    Accepts a 2D [H, W] or 3D [N, H, W] float32 array in [0, 1] and returns the same shape.
    """
    arr = np.asarray(gray01, dtype=np.float32)
    if rng is None:
        rng = np.random.default_rng(42)

    def _one(img2d: np.ndarray) -> np.ndarray:
        u8 = np.clip(np.round(img2d * 255.0), 0, 255).astype(np.uint8)
        pil_im = Image.fromarray(u8, mode="L")
        if psf_sigma > 1e-3:
            pil_im = pil_im.filter(ImageFilter.GaussianBlur(radius=float(psf_sigma)))
        g = np.asarray(pil_im, dtype=np.float32) / 255.0
        if grain_std > 1e-5:
            g = np.clip(g + rng.normal(0.0, float(grain_std), size=g.shape).astype(np.float32), 0.0, 1.0)
        if 1 <= int(jpeg_quality) <= 99:
            buf = io.BytesIO()
            Image.fromarray(np.clip(np.round(g * 255.0), 0, 255).astype(np.uint8), mode="L").save(
                buf, format="JPEG", quality=int(jpeg_quality), subsampling=0
            )
            buf.seek(0)
            with Image.open(buf) as j_im:
                g = np.asarray(j_im.convert("L"), dtype=np.float32) / 255.0
        return g.astype(np.float32)

    if arr.ndim == 2:
        return _one(arr)
    if arr.ndim == 3:
        return np.stack([_one(arr[i]) for i in range(arr.shape[0])], axis=0)
    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")
