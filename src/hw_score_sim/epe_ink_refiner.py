"""Pixel-Space G-Buffer + Exemplar-Style Ink/Paper Refiner (EPE-style) for hw-score-sim.

Implements a compact (~6-12M param), zero-VAE, pixel-locked Residual Ink/Paper
Refiner (`EpeInkRefiner`) conditioned on:
  1. Multi-channel 2D Music G-Buffer (`[stroke_mask, foreground_sdf]` by default,
     with optional `[staff_mask, micro_glyph_mask]` semantic channels).
  2. 64-D Real-HW Exemplar Style Code (`StyleEncoder(ref_rgb)`) injected via
     FiLM/AdaIN so one synthetic page can render in 100+ real scribe styles
     (18c quill, 19c ink, 20c-21c ballpoint/pencil).

Hard Zero-Hallucination Locks by Construction:
  - Zero spatial warp: strictly pixel-locked coordinates (no flow/grid_sample,
    no latent VAE bottleneck, no ConvTranspose2d checkerboard artifacts).
  - Foreground ink-alpha recall floor on `stroke_mask > 0.5`: guarantees every
    foreground stroke pixel (including 1px flats, dots, ledger lines) retains
    ink opacity >= `fg_alpha_floor` and darker contrast than surrounding paper.
  - Background contrast cap outside `dilate(stroke_mask, halo_radius)`: hard-
    zeros ink alpha outside the stroke halo and caps paper texture variation to
    `[-bg_contrast_cap, +bg_contrast_cap]`, making phantom noteheads/dots in
    open staff space mathematically impossible.

Losses included:
  - `FLSeSimLoss`: spatially-correlative self-similarity structure loss.
  - `SupervisedInkPaperLoss`: L1/Charbonnier + multi-scale perceptual/gradient
    (and optional LPIPS) reconstruction loss for pseudo-paired real HW crops.
  - `MultiScalePatchDiscriminator`: 2-scale spectral-normalized PatchGAN.
  - `FrozenOMRConsistencyLoss`: hinge-margin frozen-OMR feature consistency hook.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt
except ImportError:  # pragma: no cover
    _scipy_edt = None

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
            "PyTorch is required for EpeInkRefiner. "
            "Install torch to use neural ink/paper refinement."
        )


def _make_group_norm(ch: int, max_groups: int = 8) -> "nn.GroupNorm":
    for g in (max_groups, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


# ---------------------------------------------------------------------------
# 2D Music G-Buffer Utilities
# ---------------------------------------------------------------------------


def compute_foreground_sdf_np(
    stroke_mask: np.ndarray,
    radius: float = 16.0,
    threshold: float = 0.5,
) -> np.ndarray:
    """Compute signed distance field in [-1, 1] from a 2D [H, W] stroke mask.

    Positive values lie inside foreground ink (`stroke_mask >= threshold`),
    negative values lie in background paper, normalized by `radius` and
    clipped to `[-1, 1]`.
    """
    m = np.asarray(stroke_mask, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D stroke_mask, got shape {m.shape}")
    fg = m >= float(threshold)
    r = max(float(radius), 1.0)
    if _scipy_edt is not None:
        if not np.any(fg):
            return np.full_like(m, -1.0, dtype=np.float32)
        if np.all(fg):
            return np.full_like(m, 1.0, dtype=np.float32)
        dist_in = _scipy_edt(fg).astype(np.float32)
        dist_out = _scipy_edt(~fg).astype(np.float32)
        sdf = np.where(fg, dist_in, -dist_out)
        return np.clip(sdf / r, -1.0, 1.0).astype(np.float32)

    # Pure-numpy fallback if scipy is unavailable
    return np.clip((m - 0.5) * 2.0, -1.0, 1.0).astype(np.float32)


def inverse_binarize_real_hw_np(
    rgb_or_gray01: np.ndarray,
    window: int = 25,
    k: float = 0.18,
    r: float = 0.5,
) -> np.ndarray:
    """Inverse-binarize a real HW crop [H, W] or [H, W, 3] in [0, 1] -> stroke_mask [H, W].

    Returns float32 mask in [0, 1] where 1.0 = ink foreground, 0.0 = paper.
    Uses local Sauvola thresholding for uneven archival lighting robustness.
    """
    arr = np.asarray(rgb_or_gray01, dtype=np.float32)
    if arr.ndim == 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")

    p1 = float(np.percentile(gray, 1.0))
    p95 = float(np.percentile(gray, 95.0))
    gn = np.clip((gray - p1) / max(p95 - p1, 1e-3), 0.0, 1.0)

    win = max(3, int(window) | 1)
    pad = win // 2
    padded = np.pad(gn.astype(np.float64), pad, mode="reflect")
    ii = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    ii2 = np.pad(padded * padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    area = float(win * win)
    s1 = ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]
    s2 = ii2[win:, win:] - ii2[:-win, win:] - ii2[win:, :-win] + ii2[:-win, :-win]
    mean = s1 / area
    std = np.sqrt(np.maximum(s2 / area - mean * mean, 0.0))
    thresh = mean * (1.0 + float(k) * (std / float(r) - 1.0))
    # Soft-clamped transition around threshold preserves thin hairlines
    ink_strength = np.clip((thresh - gn) / 0.12 + 0.5, 0.0, 1.0)
    return (ink_strength >= 0.5).astype(np.float32)


def build_music_gbuffer_np(
    stroke_mask: np.ndarray,
    foreground_sdf: Optional[np.ndarray] = None,
    staff_mask: Optional[np.ndarray] = None,
    micro_glyph_mask: Optional[np.ndarray] = None,
    sdf_radius: float = 16.0,
    include_semantic: bool = False,
) -> np.ndarray:
    """Build [C, H, W] float32 Music G-Buffer from numpy arrays.

    Channel layout:
      - ch 0: `stroke_mask` in [0, 1] (1 = ink, 0 = paper)
      - ch 1: `foreground_sdf` in [-1, 1]
      - ch 2 (optional): `staff_mask` in [0, 1]
      - ch 3 (optional): `micro_glyph_mask` in [0, 1]
    """
    m = np.clip(np.asarray(stroke_mask, dtype=np.float32), 0.0, 1.0)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D stroke_mask, got shape {m.shape}")
    if foreground_sdf is None:
        sdf = compute_foreground_sdf_np(m, radius=sdf_radius)
    else:
        sdf = np.clip(np.asarray(foreground_sdf, dtype=np.float32), -1.0, 1.0)

    chans = [m, sdf]
    if include_semantic or staff_mask is not None or micro_glyph_mask is not None:
        st = (
            np.zeros_like(m, dtype=np.float32)
            if staff_mask is None
            else np.clip(np.asarray(staff_mask, dtype=np.float32), 0.0, 1.0)
        )
        mg = (
            np.zeros_like(m, dtype=np.float32)
            if micro_glyph_mask is None
            else np.clip(np.asarray(micro_glyph_mask, dtype=np.float32), 0.0, 1.0)
        )
        chans.extend([st, mg])
    return np.stack(chans, axis=0).astype(np.float32)


def build_music_gbuffer_tensor(
    stroke_mask: "torch.Tensor",
    foreground_sdf: Optional["torch.Tensor"] = None,
    staff_mask: Optional["torch.Tensor"] = None,
    micro_glyph_mask: Optional["torch.Tensor"] = None,
    sdf_radius: float = 16.0,
    include_semantic: bool = False,
) -> "torch.Tensor":
    """Build [B, C, H, W] float32 Music G-Buffer tensor."""
    _require_torch()
    if stroke_mask.ndim == 3:
        stroke_mask = stroke_mask.unsqueeze(1)
    m = stroke_mask.clamp(0.0, 1.0)
    if foreground_sdf is None:
        sdfs = [
            compute_foreground_sdf_np(m[b, 0].detach().cpu().numpy(), radius=sdf_radius)
            for b in range(m.shape[0])
        ]
        sdf = torch.from_numpy(np.stack(sdfs, axis=0)).unsqueeze(1).to(device=m.device, dtype=m.dtype)
    else:
        sdf = foreground_sdf.clamp(-1.0, 1.0).to(device=m.device, dtype=m.dtype)
        if sdf.ndim == 3:
            sdf = sdf.unsqueeze(1)

    chans = [m, sdf]
    if include_semantic or staff_mask is not None or micro_glyph_mask is not None:
        st = torch.zeros_like(m) if staff_mask is None else staff_mask.clamp(0.0, 1.0).to(m.device, m.dtype)
        mg = (
            torch.zeros_like(m)
            if micro_glyph_mask is None
            else micro_glyph_mask.clamp(0.0, 1.0).to(m.device, m.dtype)
        )
        chans.extend([st, mg])
    return torch.cat(chans, dim=1)


# ---------------------------------------------------------------------------
# Neural Architecture: StyleEncoder + FiLM-NAFNet Residual Refiner
# ---------------------------------------------------------------------------


@dataclass
class EpeInkRefinerConfig:
    """Serializable configuration for EpeInkRefiner."""

    in_channels: int = 2
    base_ch: int = 152
    style_dim: int = 64
    enc_blocks: int = 3
    mid_blocks: int = 6
    dec_blocks: int = 3
    mid_dilations: Tuple[int, ...] = (1, 2, 4, 2, 1, 1)
    noise_std: float = 0.04
    halo_radius: int = 3
    fg_alpha_floor: float = 0.72
    halo_bleed_cap: float = 0.65
    bg_contrast_cap: float = 0.08
    min_ink_contrast: float = 0.24
    paper_min: float = 0.62


if nn is not None:

    class StyleEncoder(nn.Module):
        """64-D Real-HW Exemplar Style Encoder (`ref_rgb` -> `style_code [B, 64]`).

        Uses global mean + std pooling across spatial locations so arbitrary
        reference crop sizes produce a style embedding capturing paper tint,
        ink chromaticity, contrast, and grain/bleed character.
        """

        def __init__(self, style_dim: int = 64, base_ch: int = 48) -> None:
            super().__init__()
            self.style_dim = int(style_dim)
            c1 = int(base_ch)
            c2 = c1 * 2
            c3 = c1 * 4
            self.net = nn.Sequential(
                nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
                _make_group_norm(c1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
                _make_group_norm(c2),
                nn.SiLU(inplace=True),
                nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
                _make_group_norm(c3),
                nn.SiLU(inplace=True),
                nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
                _make_group_norm(c3),
                nn.SiLU(inplace=True),
            )
            self.mlp = nn.Sequential(
                nn.Linear(c3 * 2 + 6, c3),
                nn.SiLU(inplace=True),
                nn.Linear(c3, self.style_dim),
                nn.LayerNorm(self.style_dim),
            )

        def forward(self, ref_rgb: "torch.Tensor") -> "torch.Tensor":
            if ref_rgb.ndim != 4 or ref_rgb.shape[1] != 3:
                raise ValueError(f"Expected ref_rgb [B, 3, H, W], got {tuple(ref_rgb.shape)}")
            # Direct low-order RGB color statistics (mean + std) give immediate
            # sensitivity to paper warmth/brightness and ink contrast.
            rgb_mean = ref_rgb.mean(dim=(2, 3))
            rgb_std = ref_rgb.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()

            feat = self.net(ref_rgb)
            f_mean = feat.mean(dim=(2, 3))
            f_std = feat.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
            pooled = torch.cat([f_mean, f_std, rgb_mean, rgb_std], dim=1)
            return self.mlp(pooled)

    class SimpleGate(nn.Module):
        """NAFNet SimpleGate: splits channels in half and multiplies elementwise."""

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x1, x2 = x.chunk(2, dim=1)
            return x1 * x2

    class FiLMNAFBlock(nn.Module):
        """Pixel-locked NAFNet Residual Block with FiLM/AdaIN style modulation."""

        def __init__(self, ch: int, style_dim: int = 64, dilation: int = 1, ffn_expand: int = 2) -> None:
            super().__init__()
            self.ch = int(ch)
            self.dilation = int(dilation)
            dw_ch = self.ch * 2

            self.norm1 = _make_group_norm(self.ch)
            self.film1 = nn.Linear(style_dim, self.ch * 2)
            self.pw1 = nn.Conv2d(self.ch, dw_ch, kernel_size=1)
            self.dw = nn.Conv2d(
                dw_ch,
                dw_ch,
                kernel_size=3,
                stride=1,
                padding=self.dilation,
                dilation=self.dilation,
                groups=dw_ch,
                padding_mode="reflect",
            )
            self.sg1 = SimpleGate()
            self.sca = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(self.ch, self.ch, kernel_size=1),
            )
            self.pw2 = nn.Conv2d(self.ch, self.ch, kernel_size=1)

            ffn_ch = self.ch * int(ffn_expand)
            self.norm2 = _make_group_norm(self.ch)
            self.film2 = nn.Linear(style_dim, self.ch * 2)
            self.ffn1 = nn.Conv2d(self.ch, ffn_ch, kernel_size=1)
            self.sg2 = SimpleGate()
            self.ffn2 = nn.Conv2d(ffn_ch // 2, self.ch, kernel_size=1)

            # Learnable residual scales initialized small for stable deep residual training
            self.beta = nn.Parameter(torch.full((1, self.ch, 1, 1), 0.1))
            self.gamma = nn.Parameter(torch.full((1, self.ch, 1, 1), 0.1))

        def _apply_film(self, h: "torch.Tensor", film_layer: nn.Linear, style: "torch.Tensor") -> "torch.Tensor":
            gb = film_layer(style).unsqueeze(-1).unsqueeze(-1)
            scale, shift = gb.chunk(2, dim=1)
            return h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * torch.tanh(shift)

        def forward(self, x: "torch.Tensor", style: "torch.Tensor") -> "torch.Tensor":
            h = self._apply_film(self.norm1(x), self.film1, style)
            h = self.sg1(self.dw(self.pw1(h)))
            h = h * self.sca(h)
            h = self.pw2(h)
            x = x + h * self.beta

            h2 = self._apply_film(self.norm2(x), self.film2, style)
            h2 = self.ffn2(self.sg2(self.ffn1(h2)))
            return x + h2 * self.gamma

    class EpeInkRefiner(nn.Module):
        """Compact (~8-10M param default) pixel-space, zero-VAE Residual Ink/Paper Refiner.

        Architecture:
          - 2-scale shallow Residual FiLM-NAFNet (1x full-res + 1/2x half-res,
            max stride = 2, bilinear upsample + 3x3 conv -> zero checkerboard).
          - Accepts multi-channel 2D Music G-Buffer (`[B, in_channels, H, W]`,
            where ch0 is `stroke_mask` in `[0, 1]`, ch1 is `foreground_sdf` in
            `[-1, 1]`, and optional ch2/ch3 are `staff_mask`/`micro_glyph_mask`).
          - Injects 64-D real-HW `StyleEncoder(ref_rgb)` via FiLM at every block
            and directly into global paper/ink palette heads.
          - Enforces Hard Zero-Hallucination Locks by construction:
              1. Zero spatial warp (pixel-locked to input coordinates).
              2. Foreground ink-alpha recall floor on `stroke_mask > 0.5`.
              3. Background contrast cap & zero ink alpha outside
                 `dilate(stroke_mask, halo_radius)`.
        """

        def __init__(self, config: Optional[EpeInkRefinerConfig] = None, **kwargs: object) -> None:
            super().__init__()
            if config is None:
                config = EpeInkRefinerConfig(**kwargs)  # type: ignore[arg-type]
            self.cfg = config

            c = int(config.base_ch)
            c2 = c * 2
            sdim = int(config.style_dim)

            self.style_encoder = StyleEncoder(style_dim=sdim, base_ch=max(32, c // 2))

            # Full-res input stem (+1 channel for stochastic grain seed)
            self.in_conv = nn.Conv2d(
                int(config.in_channels) + 1,
                c,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="reflect",
            )
            self.enc_blocks = nn.ModuleList(
                [FiLMNAFBlock(c, style_dim=sdim, dilation=1) for _ in range(int(config.enc_blocks))]
            )

            # Single 2x downsample (max stride = 2)
            self.down = nn.Conv2d(c, c2, kernel_size=3, stride=2, padding=1, padding_mode="reflect")

            dils = list(config.mid_dilations)
            while len(dils) < int(config.mid_blocks):
                dils.append(1)
            self.mid_blocks = nn.ModuleList(
                [
                    FiLMNAFBlock(c2, style_dim=sdim, dilation=int(dils[i]))
                    for i in range(int(config.mid_blocks))
                ]
            )

            # Anti-aliased bilinear upsample + 3x3 conv (no ConvTranspose2d)
            self.up_conv = nn.Conv2d(c2, c, kernel_size=3, stride=1, padding=1, padding_mode="reflect")
            self.skip_fuse = nn.Conv2d(c * 2, c, kernel_size=1)

            self.dec_blocks = nn.ModuleList(
                [FiLMNAFBlock(c, style_dim=sdim, dilation=1) for _ in range(int(config.dec_blocks))]
            )
            self.out_norm = _make_group_norm(c)

            # Style-conditioned global paper & ink base palettes
            self.paper_tint_head = nn.Sequential(
                nn.Linear(sdim, sdim),
                nn.SiLU(inplace=True),
                nn.Linear(sdim, 3),
            )
            self.ink_tint_head = nn.Sequential(
                nn.Linear(sdim, sdim),
                nn.SiLU(inplace=True),
                nn.Linear(sdim, 3),
            )

            # Pixel-locked spatial heads:
            #   - paper_tex: local paper grain/variation (clamped to [-bg_contrast_cap, +bg_contrast_cap])
            #   - ink_var:   local ink pooling/chromaticity variation
            #   - alpha_head: ink alpha modulation (hard-locked by stroke_mask & halo)
            self.paper_tex_head = nn.Conv2d(c, 3, kernel_size=3, stride=1, padding=1, padding_mode="reflect")
            self.ink_var_head = nn.Conv2d(c, 3, kernel_size=3, stride=1, padding=1, padding_mode="reflect")
            self.alpha_head = nn.Conv2d(c, 1, kernel_size=3, stride=1, padding=1, padding_mode="reflect")

            # Gentle initialization so untrained model starts near clean paper + dark ink
            nn.init.zeros_(self.paper_tex_head.weight)
            nn.init.zeros_(self.paper_tex_head.bias)
            nn.init.zeros_(self.ink_var_head.weight)
            nn.init.zeros_(self.ink_var_head.bias)

        def encode_style(self, ref_rgb: "torch.Tensor") -> "torch.Tensor":
            return self.style_encoder(ref_rgb)

        def compute_halo_mask(self, stroke_mask: "torch.Tensor") -> "torch.Tensor":
            """Binary-compatible dilation of `stroke_mask` by `halo_radius` pixels."""
            r = int(self.cfg.halo_radius)
            if r <= 0:
                return stroke_mask.clamp(0.0, 1.0)
            k = 2 * r + 1
            return F.max_pool2d(stroke_mask.clamp(0.0, 1.0), kernel_size=k, stride=1, padding=r)

        def _prepare_gbuffer(self, gbuffer: "torch.Tensor") -> "torch.Tensor":
            c_in = gbuffer.shape[1]
            expected = int(self.cfg.in_channels)
            if c_in == expected:
                return gbuffer
            if c_in < expected:
                pad = torch.zeros(
                    (gbuffer.shape[0], expected - c_in, gbuffer.shape[2], gbuffer.shape[3]),
                    device=gbuffer.device,
                    dtype=gbuffer.dtype,
                )
                return torch.cat([gbuffer, pad], dim=1)
            return gbuffer[:, :expected]

        def forward(
            self,
            gbuffer: "torch.Tensor",
            ref_rgb: Optional["torch.Tensor"] = None,
            style_code: Optional["torch.Tensor"] = None,
            noise: Optional["torch.Tensor"] = None,
            return_aux: bool = False,
        ) -> "torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]":
            if style_code is None:
                if ref_rgb is None:
                    raise ValueError("Provide either `ref_rgb` or `style_code`.")
                style_code = self.encode_style(ref_rgb)

            gb = self._prepare_gbuffer(gbuffer)
            stroke_mask = gb[:, 0:1].clamp(0.0, 1.0)
            b, _, h, w = stroke_mask.shape

            if noise is None:
                if self.cfg.noise_std > 0.0:
                    noise = torch.randn((b, 1, h, w), device=gb.device, dtype=gb.dtype) * float(self.cfg.noise_std)
                else:
                    noise = torch.zeros((b, 1, h, w), device=gb.device, dtype=gb.dtype)

            # Full-res encoder
            x = self.in_conv(torch.cat([gb, noise], dim=1))
            for blk in self.enc_blocks:
                x = blk(x, style_code)
            skip = x

            # Pad to even dimensions before 2x downsample so odd H/W never drift
            pad_h = h % 2
            pad_w = w % 2
            x_down_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x
            h_mid = self.down(x_down_in)
            for blk in self.mid_blocks:
                h_mid = blk(h_mid, style_code)

            # Upsample back to exact (h, w)
            h_up = F.interpolate(h_mid, size=(h + pad_h, w + pad_w), mode="bilinear", align_corners=False)
            if pad_h or pad_w:
                h_up = h_up[:, :, :h, :w]
            h_up = self.up_conv(h_up)

            # Full-res decoder with pixel-locked skip connection
            h_dec = self.skip_fuse(torch.cat([h_up, skip], dim=1))
            for blk in self.dec_blocks:
                h_dec = blk(h_dec, style_code)
            h_dec = F.silu(self.out_norm(h_dec))

            # --- Hard Zero-Hallucination Locks by Construction ---
            # 1. Global paper tint in [paper_min, 0.99] + strictly bounded local paper texture
            p_min = float(self.cfg.paper_min)
            paper_tint = p_min + (0.99 - p_min) * torch.sigmoid(
                self.paper_tint_head(style_code) + 1.1
            ).unsqueeze(-1).unsqueeze(-1)
            bg_cap = float(self.cfg.bg_contrast_cap)
            paper_tex = bg_cap * torch.tanh(self.paper_tex_head(h_dec))
            paper_local = torch.clamp(paper_tint + paper_tex, min=max(0.0, p_min - bg_cap), max=1.0)

            # 2. Ink color strictly darker than paper_local by at least `min_ink_contrast` pointwise
            ink_base = 0.55 * torch.sigmoid(self.ink_tint_head(style_code) - 1.0).unsqueeze(-1).unsqueeze(-1)
            ink_var = 0.12 * torch.tanh(self.ink_var_head(h_dec))
            max_allowed_ink = torch.clamp(paper_local - float(self.cfg.min_ink_contrast), min=0.02, max=0.75)
            ink_local = torch.clamp(torch.minimum(ink_base + ink_var, max_allowed_ink), 0.0, 1.0)

            # 3. Hard-locked ink alpha:
            #    - On foreground (`stroke_mask > 0.5`): alpha >= fg_alpha_floor (cannot erase dots/flats/ledgers)
            #    - On halo (`dilate(stroke_mask) \ fg`): alpha <= halo_bleed_cap (natural capillary bleed only)
            #    - Outside halo: alpha == 0.0 identically (cannot crystallize phantom blobs in open staff space)
            halo = self.compute_halo_mask(stroke_mask)
            fg_hard = (stroke_mask > 0.5).to(dtype=gb.dtype)
            alpha_pred = torch.sigmoid(self.alpha_head(h_dec))

            fg_floor = float(self.cfg.fg_alpha_floor)
            alpha_fg = fg_floor + (1.0 - fg_floor) * alpha_pred
            alpha_halo = float(self.cfg.halo_bleed_cap) * alpha_pred * halo
            alpha = fg_hard * alpha_fg + (1.0 - fg_hard) * alpha_halo

            out_rgb = torch.clamp((1.0 - alpha) * paper_local + alpha * ink_local, 0.0, 1.0)

            if return_aux:
                return out_rgb, {
                    "style_code": style_code,
                    "alpha": alpha,
                    "halo": halo,
                    "paper_tint": paper_tint,
                    "paper_local": paper_local,
                    "ink_local": ink_local,
                }
            return out_rgb

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        @torch.no_grad()
        def refine_numpy(
            self,
            stroke_mask: np.ndarray,
            ref_rgb: np.ndarray,
            foreground_sdf: Optional[np.ndarray] = None,
            staff_mask: Optional[np.ndarray] = None,
            micro_glyph_mask: Optional[np.ndarray] = None,
            seed: Optional[int] = None,
        ) -> np.ndarray:
            """Refine a 2D [H, W] stroke mask using an [H_r, W_r, 3] RGB exemplar on current device."""
            device = next(self.parameters()).device
            dtype = next(self.parameters()).dtype
            include_sem = self.cfg.in_channels > 2
            gb_np = build_music_gbuffer_np(
                stroke_mask=stroke_mask,
                foreground_sdf=foreground_sdf,
                staff_mask=staff_mask,
                micro_glyph_mask=micro_glyph_mask,
                include_semantic=include_sem,
            )
            ref = np.asarray(ref_rgb, dtype=np.float32)
            if ref.ndim == 2:
                ref = np.repeat(ref[..., None], 3, axis=-1)
            if ref.max() > 1.5:
                ref = ref / 255.0
            ref_t = torch.from_numpy(ref.transpose(2, 0, 1)[None]).to(device=device, dtype=dtype)
            gb_t = torch.from_numpy(gb_np[None]).to(device=device, dtype=dtype)

            noise: Optional[torch.Tensor] = None
            if seed is not None:
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                noise = (
                    torch.randn((1, 1, gb_np.shape[1], gb_np.shape[2]), generator=gen, dtype=torch.float32)
                    * float(self.cfg.noise_std)
                ).to(device=device, dtype=dtype)

            was_training = self.training
            self.eval()
            out = self.forward(gb_t, ref_rgb=ref_t, noise=noise)
            if was_training:
                self.train()
            out_np = out[0].detach().float().cpu().numpy().transpose(1, 2, 0)
            return np.clip(out_np, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Losses: F-LSeSim, Supervised Pixel/Perceptual, Multi-Scale PatchGAN, OMR Hook
# ---------------------------------------------------------------------------

if nn is not None:

    class _FixedMultiScaleFeatureBank(nn.Module):
        """Offline-safe deterministic multi-scale edge/orientation feature bank for F-LSeSim & perceptual loss."""

        def __init__(self) -> None:
            super().__init__()
            # 8 oriented Gabor-like / Sobel / Laplacian 3x3 kernels applied per-channel
            kernels = torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],  # identity
                    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],  # sobel x
                    [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],  # sobel y
                    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],  # laplacian
                    [[-2.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]],  # diag 45
                    [[0.0, -1.0, -2.0], [1.0, 0.0, -1.0], [2.0, 1.0, 0.0]],  # diag 135
                    [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],  # gaussian
                    [[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]],  # horiz bar (staff-sensitive)
                ],
                dtype=torch.float32,
            )
            norms = kernels.abs().sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
            kernels = kernels / norms
            # Repeat across 3 input channels -> 24 output channels via grouped conv
            weight = kernels.unsqueeze(1).repeat(3, 1, 1, 1)  # [24, 1, 3, 3]
            self.register_buffer("weight", weight)

        def forward(self, x: "torch.Tensor") -> List["torch.Tensor"]:
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            w = self.weight.to(device=x.device, dtype=x.dtype)
            feats: List[torch.Tensor] = []
            cur = x
            for _ in range(3):
                xp = F.pad(cur, (1, 1, 1, 1), mode="reflect")
                f = F.conv2d(xp, w, groups=3)
                feats.append(f)
                if cur.shape[-2] >= 16 and cur.shape[-1] >= 16:
                    cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
                else:
                    break
            return feats

    class FLSeSimLoss(nn.Module):
        """Spatially-Correlative Self-Similarity Loss (F-LSeSim).

        Compares local spatial self-similarity matrices between the structural
        source (e.g. `1 - stroke_mask` or raw sim) and the refined RGB output
        at multiple scales. Invariant to global ink/paper color shifts while
        strongly penalizing geometric drift, missing dots, or spurious strokes.
        """

        def __init__(
            self,
            patch_size: int = 5,
            num_samples: int = 64,
            temperature: float = 0.15,
        ) -> None:
            super().__init__()
            self.patch_size = int(patch_size)
            self.num_samples = int(num_samples)
            self.temperature = float(temperature)
            self.feat_bank = _FixedMultiScaleFeatureBank()

        def _self_sim_loss_at_scale(
            self,
            f_src: "torch.Tensor",
            f_out: "torch.Tensor",
        ) -> "torch.Tensor":
            b, c, h, w = f_src.shape
            ps = min(self.patch_size, h, w)
            if ps < 3:
                return F.l1_loss(F.normalize(f_out, dim=1), F.normalize(f_src, dim=1))
            pad = ps // 2

            # Normalize channel vectors per spatial location
            src_n = F.normalize(f_src, p=2, dim=1, eps=1e-6)
            out_n = F.normalize(f_out, p=2, dim=1, eps=1e-6)

            # Unfold local ps x ps neighborhoods: [B, C*ps*ps, H*W]
            src_unf = F.unfold(F.pad(src_n, (pad, pad, pad, pad), mode="reflect"), kernel_size=ps)
            out_unf = F.unfold(F.pad(out_n, (pad, pad, pad, pad), mode="reflect"), kernel_size=ps)
            n_loc = src_unf.shape[-1]

            # Deterministic-stride or random spatial subsample for low memory
            k_samp = min(self.num_samples, n_loc)
            if k_samp < n_loc:
                idx = torch.randperm(n_loc, device=f_src.device)[:k_samp]
                src_unf = src_unf[:, :, idx]
                out_unf = out_unf[:, :, idx]
                src_q = src_n.flatten(2)[:, :, idx]  # [B, C, K]
                out_q = out_n.flatten(2)[:, :, idx]
            else:
                src_q = src_n.flatten(2)
                out_q = out_n.flatten(2)

            # Reshape neighborhoods to [B, C, ps*ps, K] and compute cosine similarity with center query
            src_nb = src_unf.view(b, c, ps * ps, k_samp)
            out_nb = out_unf.view(b, c, ps * ps, k_samp)

            sim_src = (src_nb * src_q.unsqueeze(2)).sum(dim=1)  # [B, ps*ps, K]
            sim_out = (out_nb * out_q.unsqueeze(2)).sum(dim=1)

            # Temperature-scaled correlation distribution match + direct cosine L1
            p_src = F.softmax(sim_src / self.temperature, dim=1)
            log_p_out = F.log_softmax(sim_out / self.temperature, dim=1)
            kl = F.kl_div(log_p_out, p_src, reduction="batchmean") / float(max(k_samp, 1))
            return F.l1_loss(sim_out, sim_src) + 0.25 * kl

        def forward(self, src_struct: "torch.Tensor", out_rgb: "torch.Tensor") -> "torch.Tensor":
            # Convert 1-ch stroke_mask (1=ink) into light-paper/dark-ink polarity if needed
            if src_struct.shape[1] == 1:
                src_vis = (1.0 - src_struct.clamp(0.0, 1.0)).repeat(1, 3, 1, 1)
            else:
                src_vis = src_struct
            feats_src = self.feat_bank(src_vis.detach())
            feats_out = self.feat_bank(out_rgb)
            losses = [self._self_sim_loss_at_scale(fs, fo) for fs, fo in zip(feats_src, feats_out)]
            return sum(losses) / float(len(losses))

    class SupervisedInkPaperLoss(nn.Module):
        """Supervised pixel (Charbonnier L1) + multi-scale perceptual (optional LPIPS) loss."""

        def __init__(self, use_lpips: bool = False, perceptual_weight: float = 0.25) -> None:
            super().__init__()
            self.perceptual_weight = float(perceptual_weight)
            self.feat_bank = _FixedMultiScaleFeatureBank()
            self._lpips_fn = None
            if use_lpips:
                try:
                    import lpips  # type: ignore[import-not-found]

                    self._lpips_fn = lpips.LPIPS(net="vgg").eval()
                    for p in self._lpips_fn.parameters():
                        p.requires_grad_(False)
                except Exception:
                    self._lpips_fn = None

        def forward(
            self,
            pred_rgb: "torch.Tensor",
            target_rgb: "torch.Tensor",
        ) -> Tuple["torch.Tensor", Dict[str, float]]:
            diff = pred_rgb - target_rgb
            charb = torch.sqrt(diff * diff + 1e-6).mean()

            fp = self.feat_bank(pred_rgb)
            ft = self.feat_bank(target_rgb)
            percep = sum(F.l1_loss(a, b) for a, b in zip(fp, ft)) / float(len(fp))

            if self._lpips_fn is not None:
                lp = self._lpips_fn(pred_rgb * 2.0 - 1.0, target_rgb * 2.0 - 1.0).mean()
                percep = 0.5 * percep + 0.5 * lp

            total = charb + self.perceptual_weight * percep
            return total, {
                "recon_charb": float(charb.detach().item()),
                "recon_percep": float(percep.detach().item()),
            }

    class _SingleScalePatchDisc(nn.Module):
        def __init__(self, in_ch: int = 3, base_ch: int = 48) -> None:
            super().__init__()
            sn = nn.utils.spectral_norm
            self.l1 = nn.Sequential(
                sn(nn.Conv2d(in_ch, base_ch, 4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.l2 = nn.Sequential(
                sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.l3 = nn.Sequential(
                sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.l4 = nn.Sequential(
                sn(nn.Conv2d(base_ch * 4, base_ch * 4, 3, stride=1, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.head = sn(nn.Conv2d(base_ch * 4, 1, 3, stride=1, padding=1))

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", List["torch.Tensor"]]:
            f1 = self.l1(x)
            f2 = self.l2(f1)
            f3 = self.l3(f2)
            f4 = self.l4(f3)
            return self.head(f4), [f1, f2, f3, f4]

    class MultiScalePatchDiscriminator(nn.Module):
        """2-scale spectral-normalized PatchGAN discriminator (full-res + half-res)."""

        def __init__(self, in_ch: int = 3, base_ch: int = 48, num_scales: int = 2) -> None:
            super().__init__()
            self.scales = nn.ModuleList(
                [_SingleScalePatchDisc(in_ch=in_ch, base_ch=base_ch) for _ in range(int(num_scales))]
            )

        def forward(self, x: "torch.Tensor") -> Tuple[List["torch.Tensor"], List[List["torch.Tensor"]]]:
            logits: List[torch.Tensor] = []
            feats: List[List[torch.Tensor]] = []
            cur = x
            for i, disc in enumerate(self.scales):
                if i > 0 and cur.shape[-2] >= 32 and cur.shape[-1] >= 32:
                    cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
                lg, ft = disc(cur)
                logits.append(lg)
                feats.append(ft)
            return logits, feats

    def hinge_d_loss(
        real_logits: Sequence["torch.Tensor"],
        fake_logits: Sequence["torch.Tensor"],
    ) -> "torch.Tensor":
        _require_torch()
        losses = [
            0.5 * (F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean())
            for r, f in zip(real_logits, fake_logits)
        ]
        return sum(losses) / float(len(losses))

    def hinge_g_loss(fake_logits: Sequence["torch.Tensor"]) -> "torch.Tensor":
        _require_torch()
        losses = [-f.mean() for f in fake_logits]
        return sum(losses) / float(len(losses))

    def feature_matching_loss(
        real_feats: Sequence[Sequence["torch.Tensor"]],
        fake_feats: Sequence[Sequence["torch.Tensor"]],
    ) -> "torch.Tensor":
        _require_torch()
        total = None
        count = 0
        for r_scale, f_scale in zip(real_feats, fake_feats):
            for rf, ff in zip(r_scale, f_scale):
                term = F.l1_loss(ff, rf.detach())
                total = term if total is None else (total + term)
                count += 1
        assert total is not None and count > 0
        return total / float(count)

    class FrozenOMRConsistencyLoss(nn.Module):
        """Optional hinge-margin frozen-OMR semantic consistency hook.

        Wraps any frozen OMR encoder/logit callable `omr_fn(rgb) -> Tensor`.
        Penalizes only semantic drift exceeding `margin`, allowing free visual
        style changes (paper tint, sepia ink, grain) within the margin.
        """

        def __init__(
            self,
            omr_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
            margin: float = 0.05,
        ) -> None:
            super().__init__()
            self.omr_fn = omr_fn
            self.margin = float(margin)

        def forward(
            self,
            raw_rgb: "torch.Tensor",
            refined_rgb: "torch.Tensor",
        ) -> "torch.Tensor":
            if self.omr_fn is None:
                return refined_rgb.new_zeros(())
            with torch.no_grad():
                f_raw = self.omr_fn(raw_rgb)
            f_ref = self.omr_fn(refined_rgb)
            # Cosine distance per sample, hinge-clamped at margin
            a = F.normalize(f_raw.flatten(1), p=2, dim=1, eps=1e-6)
            b = F.normalize(f_ref.flatten(1), p=2, dim=1, eps=1e-6)
            drift = 1.0 - (a * b).sum(dim=1)
            return F.relu(drift - self.margin).mean()
