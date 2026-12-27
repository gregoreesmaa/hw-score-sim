"""Manuscript paper synthesis, human-like horizontal spacing, and curved-staff geometry.

Pure NumPy implementation driven exclusively by a caller-provided
``numpy.random.Generator`` so every page is reproducible from its seed.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

PAPER_TYPES: tuple[str, ...] = (
    "aged_rag",
    "bright_white",
    "cream_manuscript",
    "spiral_notebook",
    "ozalid_blue",
    "soviet_green_tint",
)

PAPER_BINDING_MODES: tuple[str, ...] = (
    "none",
    "three_hole_punch",
    "two_hole_euro",
    "wire_spiral_left",
    "wire_spiral_top",
    "book_gutter_shadow_left",
    "book_gutter_shadow_right",
    "binder_rings_with_donuts",
    "torn_punch_holes",
    "taped_spine_hinge",
    "scotch_tape_edge_repair",
)

_PAPER_TYPE_TINTS: dict[str, tuple[float, float, float]] = {
    "aged_rag": (0.855, 0.78, 0.66),
    "bright_white": (0.968, 0.960, 0.948),
    "cream_manuscript": (0.95, 0.882, 0.785),
    "spiral_notebook": (0.962, 0.964, 0.960),
    "ozalid_blue": (0.85, 0.89, 0.95),
    "soviet_green_tint": (0.85, 0.92, 0.85),
}


def _bilinear_upsample(grid: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinearly upsample a 2D float32 array to (out_h, out_w) via Pillow float32 resize."""
    in_h, in_w = grid.shape
    if in_h == 1 and in_w == 1:
        return np.full((out_h, out_w), float(grid[0, 0]), dtype=np.float32)
    pil_in = Image.fromarray(np.ascontiguousarray(grid, dtype=np.float32), mode="F")
    pil_out = pil_in.resize((int(out_w), int(out_h)), Image.BILINEAR)
    return np.asarray(pil_out, dtype=np.float32)


def make_manuscript_paper(
    width: int,
    height: int,
    style: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize realistic float32 RGB manuscript paper in ``[0.0, 1.0]``.

    Includes laid-paper horizontal grain, multi-scale foxing/mottling,
    aged edge darkening, subtle reverse-side bleed-through ghosting,
    and optional faint eraser smudges.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Paper dimensions must be positive, got ({width}, {height})")

    base_rgb = np.asarray(style.get("paper_rgb", (0.94, 0.91, 0.85)), dtype=np.float32)
    ink_rgb = np.asarray(style.get("ink_rgb", (0.15, 0.13, 0.11)), dtype=np.float32)
    paper_grain = float(style.get("paper_grain", 0.06))
    paper_mottle = float(style.get("paper_mottle", 0.08))
    bleed_through = float(style.get("bleed_through", 0.06))
    eraser_smudge_prob = float(style.get("eraser_smudge_prob", 0.05))
    paper_type = style.get("paper_type")
    stain_prob = float(style.get("stain_prob", 0.0))

    if paper_type in _PAPER_TYPE_TINTS:
        tint = np.asarray(_PAPER_TYPE_TINTS[str(paper_type)], dtype=np.float32)
        # Blend strongly toward the paper_type base tint while respecting subtle style hue.
        base_rgb = np.clip(0.80 * tint + 0.20 * base_rgb, 0.05, 0.99)
        if paper_type == "aged_rag":
            paper_grain = max(paper_grain, 0.10)
            paper_mottle = max(paper_mottle, 0.18)
        elif paper_type == "bright_white":
            paper_mottle = min(paper_mottle, 0.03)

    # Subtle per-page paper tone drift
    tone_shift = rng.normal(0.0, 0.012, size=3).astype(np.float32)
    page_rgb = np.clip(base_rgb + tone_shift, 0.05, 0.99)
    sepia_chroma_cfg = style.get("sepia_paper_chroma")
    if sepia_chroma_cfg is not None and float(sepia_chroma_cfg) > 0.0:
        # Enforce warm aged-sepia paper tint (R > G > B) with controlled chroma (R - B)
        c_tgt = float(np.clip(sepia_chroma_cfg, 0.06, 0.24))
        r_s = float(np.clip(page_rgb[0], 0.80, 0.96))
        b_s = float(np.clip(r_s - c_tgt, 0.56, 0.88))
        r_s = float(np.clip(b_s + c_tgt, 0.72, 0.96))
        g_ratio = float(rng.uniform(0.53, 0.56))
        g_s = float(b_s + g_ratio * (r_s - b_s))
        page_rgb = np.array([r_s, g_s, b_s], dtype=np.float32)
    img = np.empty((height, width, 3), dtype=np.float32)
    img[:, :, 0] = page_rgb[0]
    img[:, :, 1] = page_rgb[1]
    img[:, :, 2] = page_rgb[2]

    # 1. Balanced woven/laid-paper fiber grain (isotropic rag micro-tooth + gentle laid wire ribs)
    mottle_lum_scale = float(np.clip(style.get("paper_mottle_lum_scale", 1.0), 0.0, 2.0))
    flatbed_lowf_scale = float(0.25 + 0.75 * min(mottle_lum_scale, 1.0))
    if paper_grain > 0.0:
        # Isotropic pixel-scale rag micro-tooth (prevents artificial flat-spectrum or overly steep HF rolloff)
        fine_noise = rng.standard_normal((height, width), dtype=np.float32)
        fine_noise *= np.float32(paper_grain * 0.145)
        # Isotropic medium-fine cotton/linen rag tooth (balances H vs V paper gradients)
        iso_h = max(24, height // 4)
        iso_w = max(24, width // 4)
        iso_rag = _bilinear_upsample(
            rng.standard_normal((iso_h, iso_w)).astype(np.float32),
            height,
            width,
        )
        fine_noise += iso_rag * np.float32(paper_grain * 0.15 * flatbed_lowf_scale)
        # Laid/wove paper fiber orientation: "horizontal" (folio default), "vertical" (quarto), or "isotropic" (wove)
        laid_orient = str(style.get("paper_laid_orientation") or "horizontal").strip().lower()
        if laid_orient == "isotropic":
            laid_h = max(24, height // 3)
            laid_w = max(24, width // 3)
            laid_fibers = _bilinear_upsample(
                rng.standard_normal((laid_h, laid_w)).astype(np.float32),
                height,
                width,
            )
            fine_noise += laid_fibers * np.float32(paper_grain * 0.145 * flatbed_lowf_scale)
        elif laid_orient == "vertical":
            laid_h = max(20, height // 4)
            laid_w = max(32, width // 2)
            laid_fibers = _bilinear_upsample(
                rng.standard_normal((laid_h, laid_w)).astype(np.float32),
                height,
                width,
            )
            fine_noise += laid_fibers * np.float32(paper_grain * 0.175 * flatbed_lowf_scale)
            laid_period = float(rng.uniform(4.2, 7.6))
            laid_phase = float(rng.uniform(0.0, 2.0 * np.pi))
            x_idx = np.arange(width, dtype=np.float32)
            n_ctrl = max(6, height // 180)
            y_drift_ctrl = rng.standard_normal(n_ctrl).astype(np.float32) * np.float32(0.38)
            y_phase = np.interp(
                np.linspace(0.0, float(n_ctrl - 1), height, dtype=np.float32),
                np.arange(n_ctrl, dtype=np.float32),
                y_drift_ctrl,
            ).astype(np.float32)
            theta = np.float32(2.0 * np.pi / laid_period) * x_idx[None, :] + np.float32(laid_phase) + y_phase[:, None]
            laid_wave = (
                np.float32(0.78) * np.sin(theta)
                + np.float32(0.22) * np.sin(np.float32(2.0) * theta + np.float32(0.7 * laid_phase))
            )
            laid_2d = (laid_wave * np.float32(paper_grain * 0.088 * (0.55 + 0.45 * flatbed_lowf_scale))).astype(np.float32)
            fine_noise += laid_2d
            chain_period = float(rng.uniform(40.0, 68.0))
            y_idx = np.arange(height, dtype=np.float32)
            chain_wave = np.cos(2.0 * np.pi * y_idx / chain_period + float(rng.uniform(0.0, 2.0 * np.pi)))
            chain_1d = (np.power(np.clip(chain_wave, 0.0, 1.0), 6.0) * (paper_grain * 0.042 * flatbed_lowf_scale)).astype(np.float32)
            fine_noise -= chain_1d[:, None]
        else:
            # Horizontal laid rag-fiber bundles (folio sheet)
            laid_h = max(32, height // 2)
            laid_w = max(20, width // 4)
            laid_fibers = _bilinear_upsample(
                rng.standard_normal((laid_h, laid_w)).astype(np.float32),
                height,
                width,
            )
            fine_noise += laid_fibers * np.float32(paper_grain * 0.148 * flatbed_lowf_scale)
            # Balanced multi-harmonic horizontal laid-wire ribs with organic handmade phase jitter
            laid_period = float(rng.uniform(4.2, 7.6))
            laid_phase = float(rng.uniform(0.0, 2.0 * np.pi))
            y_idx = np.arange(height, dtype=np.float32)
            n_ctrl = max(6, width // 180)
            x_drift_ctrl = rng.standard_normal(n_ctrl).astype(np.float32) * np.float32(0.38)
            x_phase = np.interp(
                np.linspace(0.0, float(n_ctrl - 1), width, dtype=np.float32),
                np.arange(n_ctrl, dtype=np.float32),
                x_drift_ctrl,
            ).astype(np.float32)
            theta = np.float32(2.0 * np.pi / laid_period) * y_idx[:, None] + np.float32(laid_phase) + x_phase[None, :]
            laid_wave = (
                np.float32(0.78) * np.sin(theta)
                + np.float32(0.22) * np.sin(np.float32(2.0) * theta + np.float32(0.7 * laid_phase))
            )
            laid_2d = (laid_wave * np.float32(paper_grain * 0.070 * (0.55 + 0.45 * flatbed_lowf_scale))).astype(np.float32)
            fine_noise += laid_2d
            # Faint vertical chain-line ribs perpendicular to laid wires (damped in flatbed archival scan mode)
            chain_period = float(rng.uniform(40.0, 68.0))
            x_idx = np.arange(width, dtype=np.float32)
            chain_wave = np.cos(2.0 * np.pi * x_idx / chain_period + float(rng.uniform(0.0, 2.0 * np.pi)))
            chain_1d = (np.power(np.clip(chain_wave, 0.0, 1.0), 6.0) * (paper_grain * 0.042 * flatbed_lowf_scale)).astype(np.float32)
            fine_noise -= chain_1d[None, :]
        # Medium-scale rag-paper fiber streaks (near-isotropic)
        fiber_h = max(16, height // 10)
        fiber_w = max(24, width // 8)
        fiber = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(fiber_h, fiber_w)).astype(np.float32),
            height,
            width,
        )
        fine_noise += fiber * np.float32(paper_grain * 0.11 * flatbed_lowf_scale)
        # Round 26/27/33: isotropic 1-2 px paper-tooth micro-grain (historical archival_micro_grain OR
        # modern achromatic neutral bond-paper modern_paper_micro_grain; zero-mean, 0% color shift!)
        amg = float(np.clip(style.get("archival_micro_grain", 0.0) or 0.0, 0.0, 0.12))
        mpmg = float(np.clip(style.get("modern_paper_micro_grain", 0.0) or 0.0, 0.0, 0.06))
        eff_mg = max(amg, mpmg)
        if eff_mg > 1e-4:
            hf_1px = rng.standard_normal((height, width)).astype(np.float32)
            hf_2px = _bilinear_upsample(
                rng.standard_normal((max(16, height // 2), max(16, width // 2))).astype(np.float32),
                height,
                width,
            )
            fine_noise += hf_1px * np.float32(eff_mg * 0.55) + hf_2px * np.float32(eff_mg * 0.75)

        # Round 27 (Historical-ONLY): soft flatbed-scan outer 4-6% margin/gutter patina
        # (smoothly fades to 0 before notation margins; never a hard frame)
        abp = float(np.clip(style.get("archival_border_patina", 0.0) or 0.0, 0.0, 0.45))
        if abp > 1e-4:
            ef = float(rng.uniform(0.042, 0.062))
            u_x = np.linspace(0.0, 1.0, width, dtype=np.float32)
            u_y = np.linspace(0.0, 1.0, height, dtype=np.float32)
            d_l = np.clip((ef - u_x) / ef, 0.0, 1.0) ** 2
            d_r = np.clip((ef - (1.0 - u_x)) / ef, 0.0, 1.0) ** 2
            d_t = np.clip((ef - u_y) / ef, 0.0, 1.0) ** 2
            d_b = np.clip((ef - (1.0 - u_y)) / ef, 0.0, 1.0) ** 2
            # Stronger patina on one binding-gutter side (left or right folio edge)
            if float(rng.random()) < 0.5:
                d_l = d_l * np.float32(1.45)
            else:
                d_r = d_r * np.float32(1.45)
            border_ramp = np.clip(np.maximum(d_l + d_r, (d_t + d_b)[:, None]), 0.0, 1.45)
            fine_noise -= (border_ramp * np.float32(abp)).astype(np.float32)
        img += fine_noise[:, :, None]

    # 2. Subtle archival paper aging & mid-scale rag mottling (~16-24 px at 1024 px canonical scale)
    mottle_lum_scale = float(np.clip(style.get("paper_mottle_lum_scale", 1.0), 0.0, 2.0))
    if paper_mottle > 0.0:
        # Very gentle large-scale page warmth gradient (never heavy brown camouflage blotches)
        grad_h = max(3, min(6, height // 256 + 3))
        grad_w = max(3, min(6, width // 256 + 3))
        # Mid-scale rag paper mottling (~28-36 px at 2200 px -> ~14-18 px at 1024 px)
        mid_h = max(20, min(96, height // 28 + 6))
        mid_w = max(20, min(96, width // 28 + 6))
        fine_h = max(28, min(144, height // 14 + 8))
        fine_w = max(28, min(144, width // 14 + 8))

        gentle_tone = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(grad_h, grad_w)).astype(np.float32),
            height,
            width,
        )
        mid_rag = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(mid_h, mid_w)).astype(np.float32),
            height,
            width,
        )
        fine_rag = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(fine_h, fine_w)).astype(np.float32),
            height,
            width,
        )
        gentle_w = float(0.42 * (0.30 + 0.70 * min(mottle_lum_scale, 1.0)))
        mid_w_f = float(0.58 * (0.35 + 0.65 * min(mottle_lum_scale, 1.0)))
        rag_w = float(0.40 * (0.35 + 0.65 * min(mottle_lum_scale, 1.0)))
        mottle = (
            np.float32(gentle_w) * gentle_tone
            + np.float32(mid_w_f) * mid_rag
            + np.float32(rag_w) * fine_rag
        ) * np.float32(min(paper_mottle, 0.25) * 0.155)
        # Decompose warm parchment mottling (0.76, 0.95, 1.26) into luminance + zero-lum chroma
        # so flatbed archival scans control luminance mottling while keeping warm rag chroma variation.
        lum_part = np.float32(0.92853 * 0.55 * mottle_lum_scale)
        img[:, :, 0] += mottle * (lum_part + np.float32(-0.16853))
        img[:, :, 1] += mottle * (lum_part + np.float32(0.02147))
        img[:, :, 2] += mottle * (lum_part + np.float32(0.33147))
        # Subtle zero-luminance yellow-brown rag fiber chroma variation (authentic archival paper patina)
        yb_page_gain = float(rng.uniform(0.42, 1.85))
        chroma_rag = (
            np.float32(0.55) * mid_rag + np.float32(0.45) * fine_rag
        ) * np.float32(min(paper_mottle, 0.25) * 0.25 * yb_page_gain)
        img[:, :, 0] += chroma_rag * np.float32(0.18)
        img[:, :, 1] += chroma_rag * np.float32(0.08)
        img[:, :, 2] -= chroma_rag * np.float32(0.88)

        # Independent zero-luminance warm/rose-sepia R-G rag-fiber chroma mottle (archival RGB patina)
        rg_page_gain = float(rng.uniform(0.32, 1.48))
        rg_mid = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(mid_h, mid_w)).astype(np.float32),
            height,
            width,
        )
        rg_fine = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(fine_h, fine_w)).astype(np.float32),
            height,
            width,
        )
        rg_iso = _bilinear_upsample(
            rng.normal(0.0, 1.0, size=(max(24, height // 4), max(24, width // 4))).astype(np.float32),
            height,
            width,
        )
        rg_chroma = (
            np.float32(0.45) * rg_mid + np.float32(0.35) * rg_fine + np.float32(0.20) * rg_iso
        ) * np.float32(min(paper_mottle, 0.25) * 0.23 * rg_page_gain)
        # Zero-luminance R-G opponent vector: 0.299*(+0.6625) + 0.587*(-0.3375) + 0.114*(0.0) = 0.0
        img[:, :, 0] += rg_chroma * np.float32(0.6625)
        img[:, :, 1] -= rg_chroma * np.float32(0.3375)

        # Occasional small, delicate warm-brown foxing specks on aged paper
        if paper_mottle >= 0.08:
            n_spots = int(rng.integers(2, max(3, int(14 * min(paper_mottle, 0.25)) + 3)))
            yy, xx = np.ogrid[:height, :width]
            for _ in range(n_spots):
                cy = float(rng.uniform(0.0, height))
                cx = float(rng.uniform(0.0, width))
                rad = float(rng.uniform(2.0, max(3.5, min(height, width) * 0.010)))
                y0 = max(0, int(cy - rad * 2.5))
                y1 = min(height, int(cy + rad * 2.5) + 1)
                x0 = max(0, int(cx - rad * 2.5))
                x1 = min(width, int(cx + rad * 2.5) + 1)
                if y1 <= y0 or x1 <= x0:
                    continue
                dy = (yy[y0:y1, :] - cy).astype(np.float32)
                dx = (xx[:, x0:x1] - cx).astype(np.float32)
                dist2 = (dy * dy + dx * dx) / (rad * rad + 1e-6)
                spot = (
                    np.exp(-0.5 * dist2)
                    * float(rng.uniform(0.02, 0.07) * min(paper_mottle, 0.25) * 2.2 * (0.30 + 0.70 * min(mottle_lum_scale, 1.0)))
                )
                img[y0:y1, x0:x1, 0] -= spot * 0.55
                img[y0:y1, x0:x1, 1] -= spot * 0.85
                img[y0:y1, x0:x1, 2] -= spot * 1.15

    # 3. Aged sepia edge darkening + optional copy-stand directional illumination falloff
    vignette_scale = float(np.clip(style.get("paper_vignette_scale", 1.0), 0.0, 2.0))
    edge_strength = float(0.015 + 0.16 * min(paper_mottle, 0.25)) * vignette_scale
    yn = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xn = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = np.clip(0.5 * (xn * xn + yn * yn), 0.0, 1.0)
    vignette = (r2 * r2) * edge_strength
    img[:, :, 0] -= vignette * 0.72
    img[:, :, 1] -= vignette * 0.92
    img[:, :, 2] -= vignette * 1.18
    raw_illum_grad = style.get("paper_illum_grad")
    if raw_illum_grad is None:
        # Respect flatbed damping (vignette_scale) when paper_illum_grad is not explicitly set
        illum_grad = 0.0
    else:
        illum_grad = float(np.clip(raw_illum_grad, 0.0, 0.15))
    if illum_grad > 1e-5:
        phi_g = float(rng.uniform(0.0, 2.0 * np.pi))
        dir_field = (np.float32(np.cos(phi_g)) * xn + np.float32(np.sin(phi_g)) * yn) * np.float32(illum_grad)
        # Add subtle low-frequency 2D folio-curvature bow so macro paper gradient matches real scans
        bow_amp = np.float32(illum_grad * (0.35 if paper_type in ("bright_white", "spiral_notebook") else 0.55))
        bow_field = bow_amp * ((xn * xn - np.float32(0.33)) + np.float32(0.65) * (yn * yn - np.float32(0.33)))
        macro_field = dir_field - bow_field
        img[:, :, 0] += macro_field * np.float32(0.95)
        img[:, :, 1] += macro_field * np.float32(1.00)
        img[:, :, 2] += macro_field * np.float32(1.08)

    # 4. Reverse-side bleed-through ghosting (horizontally-mirrored [and optionally inverted] verso staves, noteheads, stems, beams & barlines)
    verso_alpha_cfg = style.get("verso_bleed_alpha")
    verso_invert = bool(style.get("verso_bleed_invert", False))
    verso_staves_cfg = style.get("verso_bleed_staves")
    has_explicit_verso = verso_alpha_cfg is not None and float(verso_alpha_cfg) > 0.005
    if bleed_through > 0.01 or has_explicit_verso:
        sh, sw = max(64, height // 2), max(64, width // 2)
        ghost_half = np.zeros((sh, sw), dtype=np.float32)
        if verso_staves_cfg is not None:
            n_staves = int(np.clip(int(verso_staves_cfg), 3, 14))
        elif bool(style.get("dense_landscape", False)):
            n_staves = int(np.clip(int(style.get("target_staves_per_page", 12)), 4, 14))
        else:
            n_staves = max(3, min(10, sh // 95))
        sp_ghost = max(2.8, sh / (n_staves * (9.0 if n_staves >= 10 else 13.5)))
        margin_x = int(sw * 0.075)
        span_x = max(16, sw - 2 * margin_x)
        yy_g, xx_g = np.ogrid[:sh, :sw]
        for s in range(n_staves):
            y_base = (s + 0.62) * (sh / (n_staves + 0.30)) + float(rng.uniform(-sp_ghost * 0.8, sp_ghost * 0.8))
            # Faint verso 5-line staff
            for li in range(-2, 3):
                yl = int(round(y_base + li * sp_ghost))
                if 1 <= yl < sh - 1:
                    ghost_half[yl, margin_x : sw - margin_x] = np.maximum(
                        ghost_half[yl, margin_x : sw - margin_x], 0.38
                    )
            # Faint verso barlines (5-7 bars per system)
            n_bars = int(rng.integers(5, 8))
            for bx in np.linspace(margin_x, sw - margin_x, n_bars + 1):
                ix = int(np.clip(round(bx), 1, sw - 2))
                y0_b = max(0, int(round(y_base - 2.0 * sp_ghost)))
                y1_b = min(sh, int(round(y_base + 2.0 * sp_ghost)) + 1)
                ghost_half[y0_b:y1_b, ix] = np.maximum(ghost_half[y0_b:y1_b, ix], 0.50)
            # Elliptical verso noteheads + thin stems + occasional beams
            n_notes = int(rng.integers(14, 28))
            note_xs = np.sort(rng.uniform(margin_x + sp_ghost * 1.5, sw - margin_x - sp_ghost * 1.5, size=n_notes))
            rx = max(1.4, sp_ghost * 0.52)
            ry = max(1.0, sp_ghost * 0.36)
            stem_h = max(4, int(round(sp_ghost * 2.9)))
            prev_tip: Optional[tuple[int, int]] = None
            for ni, nxf in enumerate(note_xs):
                nyf = float(np.clip(y_base + rng.uniform(-2.4, 2.4) * sp_ghost, 4.0, sh - 5.0))
                nx_i, ny_i = int(round(nxf)), int(round(nyf))
                y0_n, y1_n = max(0, int(nyf - ry - 1)), min(sh, int(nyf + ry + 2))
                x0_n, x1_n = max(0, int(nxf - rx - 1)), min(sw, int(nxf + rx + 2))
                if y1_n > y0_n and x1_n > x0_n:
                    d2 = ((yy_g[y0_n:y1_n, :] - nyf) / (ry + 1e-6)) ** 2 + ((xx_g[:, x0_n:x1_n] - nxf) / (rx + 1e-6)) ** 2
                    blob = np.clip(1.2 - d2, 0.0, 1.0).astype(np.float32) * 0.85
                    ghost_half[y0_n:y1_n, x0_n:x1_n] = np.maximum(ghost_half[y0_n:y1_n, x0_n:x1_n], blob)
                if nyf > y_base:
                    sx_i = min(sw - 1, nx_i + int(round(rx * 0.8)))
                    ty_i = max(0, ny_i - stem_h)
                    ghost_half[ty_i:ny_i, sx_i] = np.maximum(ghost_half[ty_i:ny_i, sx_i], 0.65)
                else:
                    sx_i = max(0, nx_i - int(round(rx * 0.8)))
                    ty_i = min(sh - 1, ny_i + stem_h)
                    ghost_half[ny_i:ty_i, sx_i] = np.maximum(ghost_half[ny_i:ty_i, sx_i], 0.65)
                # Connect pairs into faint verso beams
                if prev_tip is not None and (ni % 2 == 1) and abs(sx_i - prev_tip[0]) < span_x * 0.12 and abs(ty_i - prev_tip[1]) < sp_ghost * 2.5:
                    x_a, y_a = prev_tip
                    n_steps = max(2, abs(sx_i - x_a) + 1)
                    bxs = np.linspace(x_a, sx_i, n_steps).astype(np.int32)
                    bys = np.linspace(y_a, ty_i, n_steps).astype(np.int32)
                    for bx_i, by_i in zip(bxs, bys):
                        if 1 <= by_i < sh - 1 and 0 <= bx_i < sw:
                            ghost_half[by_i - 1 : by_i + 1, bx_i] = np.maximum(ghost_half[by_i - 1 : by_i + 1, bx_i], 0.72)
                    prev_tip = None
                else:
                    prev_tip = (sx_i, ty_i)
        # Mirror horizontally (verso side shows through reversed!) and optionally invert vertically
        ghost_flipped = ghost_half[::-1, ::-1] if verso_invert else ghost_half[:, ::-1]
        if verso_invert:
            # Subtle vertical phase shift so verso staves sit slightly offset from recto staves
            v_shift = int(round(float(rng.uniform(0.30, 0.55)) * (sh / max(1, n_staves))))
            if 0 < v_shift < sh:
                ghost_flipped = np.roll(ghost_flipped, shift=v_shift, axis=0)
        ghost_u8 = np.ascontiguousarray(np.clip(ghost_flipped, 0.0, 1.0) * 255.0, dtype=np.uint8)
        from PIL import ImageFilter
        verso_blur_cfg = style.get("verso_bleed_blur_px")
        if verso_blur_cfg is not None:
            blur_r = float(np.clip(float(verso_blur_cfg), 0.5, 4.0))
            pil_g = Image.fromarray(ghost_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=blur_r))
        else:
            pil_g = Image.fromarray(ghost_u8, mode="L").filter(ImageFilter.BoxBlur(1.2))
        ghost = np.asarray(pil_g.resize((int(width), int(height)), Image.BILINEAR), dtype=np.float32) * np.float32(1.0 / 255.0)
        verso_rgb = np.clip(ink_rgb * 0.65 + np.array([0.24, 0.20, 0.15], dtype=np.float32), 0.0, 1.0)
        if has_explicit_verso:
            eff_alpha = float(np.clip(verso_alpha_cfg, 0.0, 0.22))
        elif bool(style.get("historical_era", False)):
            u_vb = float(rng.random())
            if u_vb < 0.65:
                eff_alpha = 0.0
            elif u_vb < 0.90:
                eff_alpha = float(rng.uniform(0.04, 0.11))
            else:
                eff_alpha = float(rng.uniform(0.12, 0.19))
        else:
            eff_alpha = min(bleed_through, 0.20) * 0.28
        if eff_alpha > 1e-4:
            alpha = (np.clip(ghost, 0.0, 1.0) * eff_alpha)[:, :, None]
            # Subtractive Beer-Lambert absorption preserves recto paper mottle while adding verso bleed density
            img = np.clip(img - alpha * np.maximum(np.float32(0.05), np.float32(0.92) - verso_rgb[None, None, :]), np.float32(0.0), np.float32(1.0))

    # 5. Optional faint eraser smudges
    if eraser_smudge_prob > 0.0 and float(rng.random()) < eraser_smudge_prob:
        n_smudges = int(rng.integers(1, 5))
        yy, xx = np.ogrid[:height, :width]
        for _ in range(n_smudges):
            cy = float(rng.uniform(height * 0.12, height * 0.88))
            cx = float(rng.uniform(width * 0.10, width * 0.90))
            ry = float(rng.uniform(max(8.0, height * 0.015), max(16.0, height * 0.045)))
            rx = float(rng.uniform(max(18.0, width * 0.03), max(36.0, width * 0.10)))
            y0 = max(0, int(cy - ry * 2.5))
            y1 = min(height, int(cy + ry * 2.5) + 1)
            x0 = max(0, int(cx - rx * 2.5))
            x1 = min(width, int(cx + rx * 2.5) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            dy = (yy[y0:y1, :] - cy).astype(np.float32) / (ry + 1e-6)
            dx = (xx[:, x0:x1] - cx).astype(np.float32) / (rx + 1e-6)
            r2_s = dx * dx + dy * dy
            # Lightened abraded core + faint smudged graphite/ink halo
            core = np.exp(-1.4 * r2_s) * float(rng.uniform(0.025, 0.065))
            halo = np.exp(-0.45 * r2_s) * float(rng.uniform(0.015, 0.035))
            img[y0:y1, x0:x1, :] += core[:, :, None]
            img[y0:y1, x0:x1, :] -= halo[:, :, None] * (1.0 - ink_rgb[None, None, :]) * 0.55

    # 6. Optional spiral-notebook ruled lines & left margin line
    if paper_type == "spiral_notebook":
        rule_spacing = max(14, int(round(height / 32.0)))
        rule_rgb = np.array([0.62, 0.78, 0.94], dtype=np.float32)
        for yr in range(rule_spacing, height - rule_spacing // 2, rule_spacing):
            img[yr : min(height, yr + 1), :, :] = (
                img[yr : min(height, yr + 1), :, :] * 0.72 + rule_rgb[None, None, :] * 0.28
            )
        margin_x = max(8, int(round(width * 0.095)))
        if margin_x + 1 < width:
            margin_rgb = np.array([0.92, 0.56, 0.58], dtype=np.float32)
            img[:, margin_x : margin_x + 2, :] = (
                img[:, margin_x : margin_x + 2, :] * 0.68 + margin_rgb[None, None, :] * 0.32
            )
        # Subtle spiral-binding punch holes along far-left edge
        # (skip when paper_binding_mode already renders left-edge punch/ring/spine hardware below)
        if str(style.get("paper_binding_mode") or "none").strip().lower() not in (
            "wire_spiral_left",
            "binder_rings_with_donuts",
            "torn_punch_holes",
            "taped_spine_hinge",
            "three_hole_punch",
            "two_hole_euro",
        ):
            hole_x = max(4, int(round(width * 0.025)))
            hole_r = max(2.5, min(width, height) * 0.012)
            hole_step = max(18, int(round(height / 18.0)))
            yy_h, xx_h = np.ogrid[:height, :width]
            for yh in range(hole_step // 2, height - hole_step // 2, hole_step):
                y0 = max(0, int(yh - hole_r - 2))
                y1 = min(height, int(yh + hole_r + 3))
                x0 = max(0, int(hole_x - hole_r - 2))
                x1 = min(width, int(hole_x + hole_r + 3))
                if y1 > y0 and x1 > x0:
                    d = np.hypot((yy_h[y0:y1, :] - yh).astype(np.float32), (xx_h[:, x0:x1] - hole_x).astype(np.float32))
                    mask = np.clip(hole_r + 0.5 - d, 0.0, 1.0)[..., None]
                    img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - 0.72 * mask) + np.float32(0.22) * (0.72 * mask)

    # 7. Optional coffee / water ring stain (capillary darker rim + faint tinted interior)
    if stain_prob > 0.0 and float(rng.random()) < stain_prob:
        n_stains = int(rng.integers(1, 3))
        yy_s, xx_s = np.ogrid[:height, :width]
        for _ in range(n_stains):
            cy = float(rng.uniform(height * 0.08, height * 0.92))
            cx = float(rng.uniform(width * 0.08, width * 0.92))
            rad = float(rng.uniform(max(14.0, min(height, width) * 0.045), max(28.0, min(height, width) * 0.14)))
            ring_w = max(2.0, rad * float(rng.uniform(0.08, 0.16)))
            y0 = max(0, int(cy - rad * 1.45))
            y1 = min(height, int(cy + rad * 1.45) + 1)
            x0 = max(0, int(cx - rad * 1.45))
            x1 = min(width, int(cx + rad * 1.45) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            dy = (yy_s[y0:y1, :] - cy).astype(np.float32)
            dx = (xx_s[:, x0:x1] - cx).astype(np.float32)
            r_px = np.hypot(dx, dy)
            phi = np.arctan2(dy, dx)
            # Organic uneven coffee-cup perimeter
            p1, p2 = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
            r_eff = rad * (1.0 + 0.06 * np.cos(2.0 * phi + p1) + 0.04 * np.cos(3.0 * phi + p2))
            # Capillary rim peak + soft interior wash
            rim = np.exp(-0.5 * ((r_px - r_eff) / (ring_w + 1e-6)) ** 2)
            interior = np.clip((r_eff - r_px) / max(ring_w * 1.5, 1.0), 0.0, 1.0) * 0.25
            strength = float(rng.uniform(0.14, 0.34))
            alpha = np.clip((rim + interior) * strength, 0.0, 0.55)[..., None]
            # Coffee brown vs fainter water-ring sepia
            is_coffee = float(rng.random()) < 0.70
            stain_rgb = np.array([0.46, 0.30, 0.15] if is_coffee else [0.68, 0.62, 0.50], dtype=np.float32)
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - alpha) + stain_rgb[None, None, :] * alpha

    # 8. Extended v0.3.0 substrate structures: background grids, borders, binding hardware
    grid_mode = str(style.get("paper_background_grid") or "none").strip().lower()
    if grid_mode == "heavy_laid_chainlines":
        chain_step = int(round(rng.uniform(90.0, 130.0)))
        for xc in range(chain_step // 2, width, chain_step):
            img[:, xc : min(width, xc + 2), :] *= np.float32(0.965)
    elif grid_mode == "graph_5mm":
        step = max(14, int(round(min(width, height) / 48.0)))
        g_rgb = np.array([0.74, 0.88, 0.82], dtype=np.float32)
        for i_y, yr in enumerate(range(0, height, step)):
            a = np.float32(0.42 if i_y % 5 == 0 else 0.22)
            img[yr : min(height, yr + 1), :, :] = img[yr : min(height, yr + 1), :, :] * (1.0 - a) + g_rgb * a
        for i_x, xr in enumerate(range(0, width, step)):
            a = np.float32(0.42 if i_x % 5 == 0 else 0.22)
            img[:, xr : min(width, xr + 1), :] = img[:, xr : min(width, xr + 1), :] * (1.0 - a) + g_rgb * a
    elif grid_mode in ("green_pad_grid", "cyan_pad_grid"):
        # 20c-21c green/cyan engineering & music manuscript pad with 5mm/quadrille ruling
        pad_tint = (
            np.array([0.90, 0.945, 0.885], dtype=np.float32)
            if grid_mode == "green_pad_grid"
            else np.array([0.885, 0.938, 0.955], dtype=np.float32)
        )
        img = img * np.float32(0.45) + pad_tint[None, None, :] * np.float32(0.55)
        step = max(14, int(round(min(width, height) / 44.0)))
        g_rgb = (
            np.array([0.62, 0.80, 0.68], dtype=np.float32)
            if grid_mode == "green_pad_grid"
            else np.array([0.58, 0.78, 0.86], dtype=np.float32)
        )
        for i_y, yr in enumerate(range(0, height, step)):
            a = np.float32(0.36 if i_y % 5 == 0 else 0.18)
            img[yr : min(height, yr + 1), :, :] = img[yr : min(height, yr + 1), :, :] * (1.0 - a) + g_rgb * a
        for i_x, xr in enumerate(range(0, width, step)):
            a = np.float32(0.36 if i_x % 5 == 0 else 0.18)
            img[:, xr : min(width, xr + 1), :] = img[:, xr : min(width, xr + 1), :] * (1.0 - a) + g_rgb * a
    elif grid_mode == "faint_gray_lined":
        # 20c-21c faint-gray ruled composition/manuscript pad
        step = max(18, int(round(height / 36.0)))
        rule_rgb = np.array([0.74, 0.75, 0.77], dtype=np.float32)
        for yr in range(step * 2, height - step, step):
            img[yr : min(height, yr + 1), :, :] = img[yr : min(height, yr + 1), :, :] * 0.78 + rule_rgb * 0.22
    elif grid_mode == "freehand_ruled_pad":
        # Subtle 20c-21c blank/ivory pad with faint hand-drawn top/margin guide lines
        guide_rgb = np.array([0.72, 0.73, 0.75], dtype=np.float32)
        mx = max(14, int(round(width * float(rng.uniform(0.055, 0.085)))))
        img[:, mx : min(width, mx + 1), :] = img[:, mx : min(width, mx + 1), :] * 0.82 + guide_rgb * 0.18
        hy = max(20, int(round(height * float(rng.uniform(0.055, 0.085)))))
        img[hy : min(height, hy + 1), :, :] = img[hy : min(height, hy + 1), :, :] * 0.82 + guide_rgb * 0.18
    elif grid_mode == "yellow_legal_pad":
        legal_tint = np.array([0.97, 0.93, 0.68], dtype=np.float32)
        img = img * np.float32(0.25) + legal_tint[None, None, :] * np.float32(0.75)
        step = max(18, int(round(height / 34.0)))
        rule_rgb = np.array([0.62, 0.78, 0.90], dtype=np.float32)
        for yr in range(step * 2, height - step, step):
            img[yr : min(height, yr + 1), :, :] = img[yr : min(height, yr + 1), :, :] * 0.72 + rule_rgb * 0.28
        mx = max(10, int(round(width * 0.095)))
        red_rgb = np.array([0.90, 0.48, 0.50], dtype=np.float32)
        for off in (0, 5):
            if mx + off + 1 < width:
                img[:, mx + off : mx + off + 2, :] = img[:, mx + off : mx + off + 2, :] * 0.62 + red_rgb * 0.38
    elif grid_mode == "ozalid_cyan_streaks":
        s_noise = rng.normal(0.0, 0.018, size=(height, 1)).astype(np.float32)
        img[:, :, 0] -= s_noise * 0.4
        img[:, :, 2] += s_noise * 0.8

    apply_pre_ruled_music_frame(img, style, ink_rgb)

    binding_mode = str(style.get("paper_binding_mode") or "none").strip().lower()
    if binding_mode in ("three_hole_punch", "two_hole_euro"):
        fracs = (0.14, 0.50, 0.86) if binding_mode == "three_hole_punch" else (0.35, 0.65)
        hx = max(12.0, width * 0.032)
        hr = max(6.0, min(width, height) * 0.016)
        yy_b, xx_b = np.ogrid[:height, :width]
        for yf in fracs:
            yh = height * yf
            y0, y1 = max(0, int(yh - hr * 1.6)), min(height, int(yh + hr * 1.6) + 1)
            x0, x1 = max(0, int(hx - hr * 1.6)), min(width, int(hx + hr * 1.6) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            d = np.hypot((yy_b[y0:y1, :] - yh).astype(np.float32), (xx_b[:, x0:x1] - hx).astype(np.float32))
            hole = np.clip(hr + 0.5 - d, 0.0, 1.0)[..., None]
            rim = np.exp(-0.5 * ((d - hr) / max(1.5, hr * 0.14)) ** 2)[..., None] * np.float32(0.28)
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - rim) * (1.0 - hole) + np.float32(0.18) * hole
    elif binding_mode == "wire_spiral_left":
        hx = max(10.0, width * 0.030)
        hr = max(4.0, min(width, height) * 0.011)
        step = max(24, int(round(height / 18.0)))
        yy_b, xx_b = np.ogrid[:height, :width]
        for yh in range(step // 2, height - step // 2, step):
            y0, y1 = max(0, int(yh - hr * 1.5)), min(height, int(yh + hr * 1.5) + 1)
            x0, x1 = 0, min(width, int(hx + hr * 1.6) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            d = np.hypot((yy_b[y0:y1, :] - yh).astype(np.float32), (xx_b[:, x0:x1] - hx).astype(np.float32))
            hole = np.clip(hr + 0.5 - d, 0.0, 1.0)[..., None]
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - 0.82 * hole) + np.float32(0.14) * (0.82 * hole)
            # Metallic wire loop from page edge into hole
            wy0, wy1 = max(0, int(yh - hr * 0.45)), min(height, int(yh + hr * 0.45) + 1)
            wx1 = min(width, int(hx + 2))
            if wy1 > wy0 and wx1 > 0:
                img[wy0:wy1, 0:wx1, :] = np.float32(0.32)
    elif binding_mode == "wire_spiral_top":
        hy = max(10.0, height * 0.026)
        hr = max(4.0, min(width, height) * 0.011)
        step = max(24, int(round(width / 16.0)))
        yy_b, xx_b = np.ogrid[:height, :width]
        for xh in range(step // 2, width - step // 2, step):
            x0, x1 = max(0, int(xh - hr * 1.5)), min(width, int(xh + hr * 1.5) + 1)
            y0, y1 = 0, min(height, int(hy + hr * 1.6) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            d = np.hypot((yy_b[y0:y1, :] - hy).astype(np.float32), (xx_b[:, x0:x1] - xh).astype(np.float32))
            hole = np.clip(hr + 0.5 - d, 0.0, 1.0)[..., None]
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - 0.82 * hole) + np.float32(0.14) * (0.82 * hole)
            # Metallic wire loop from top edge into hole
            wx0, wx1 = max(0, int(xh - hr * 0.45)), min(width, int(xh + hr * 0.45) + 1)
            wy1 = min(height, int(hy + 2))
            if wx1 > wx0 and wy1 > 0:
                img[0:wy1, wx0:wx1, :] = np.float32(0.32)
    elif binding_mode in ("book_gutter_shadow_left", "book_gutter_shadow_right"):
        xs_g = np.arange(width, dtype=np.float32)
        dist_edge = xs_g if binding_mode == "book_gutter_shadow_left" else (width - 1.0 - xs_g)
        shadow = np.exp(-dist_edge / max(24.0, width * 0.065)) * np.float32(0.30)
        img *= (1.0 - shadow[None, :, None])
    elif binding_mode == "binder_rings_with_donuts":
        # 3-ring binder punches with bright white adhesive reinforcement donuts + chrome binder ring arcs (margin-only)
        fracs = (0.14, 0.50, 0.86)
        hx = min(width * 0.036, max(12.0, width * 0.032))
        hr = min(width * 0.014, max(5.0, min(width, height) * 0.014))
        donut_outer = hr * 1.92
        yy_b, xx_b = np.ogrid[:height, :width]
        donut_rgb = np.array([0.975, 0.972, 0.960], dtype=np.float32)
        for yf in fracs:
            yh = height * yf
            y0 = max(0, int(yh - donut_outer * 1.35))
            y1 = min(height, int(yh + donut_outer * 1.35) + 1)
            x0 = 0
            x1 = min(width, int(hx + donut_outer * 1.35) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            dy = (yy_b[y0:y1, :] - yh).astype(np.float32)
            dx = (xx_b[:, x0:x1] - hx).astype(np.float32)
            d = np.hypot(dy, dx)
            # Matte adhesive reinforcement donut ring around the punch hole
            outer_m = np.clip(donut_outer + 0.6 - d, 0.0, 1.0)
            inner_m = np.clip(d - (hr - 0.3), 0.0, 1.0)
            donut_m = (outer_m * inner_m)[..., None] * np.float32(0.88)
            outer_shadow = np.exp(-0.5 * ((d - donut_outer) / max(1.0, hr * 0.14)) ** 2)[..., None] * np.float32(0.18)
            img[y0:y1, x0:x1, :] = (
                img[y0:y1, x0:x1, :] * (1.0 - outer_shadow) * (1.0 - donut_m)
                + donut_rgb[None, None, :] * donut_m
            )
            # Dark punched hole cutout
            hole = np.clip(hr + 0.5 - d, 0.0, 1.0)[..., None]
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - 0.88 * hole) + np.float32(0.15) * (0.88 * hole)
            # Metallic chrome binder ring bar entering from far-left edge into the hole
            ring_hw = max(2.0, hr * 0.42)
            ring_y = np.exp(-0.5 * (dy / ring_hw) ** 2)
            in_ring_x = (xx_b[:, x0:x1] <= hx + hr * 0.35).astype(np.float32)
            ring_m = (ring_y * in_ring_x)[..., None]
            # Specular highlight ridge along ring centerline
            spec = np.exp(-0.5 * ((dy + ring_hw * 0.28) / max(0.8, ring_hw * 0.30)) ** 2) * in_ring_x
            chrome_val = np.clip(np.float32(0.42) + np.float32(0.46) * spec, 0.0, 0.96)[..., None]
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - 0.92 * ring_m) + chrome_val * (0.92 * ring_m)
    elif binding_mode == "torn_punch_holes":
        # 3-hole left-margin punches where 1-2 holes are ripped through to the left paper edge (margin-only)
        fracs = (0.14, 0.50, 0.86)
        hx = min(width * 0.036, max(12.0, width * 0.032))
        hr = min(width * 0.015, max(5.5, min(width, height) * 0.015))
        # Guarantee at least 1 torn hole (usually 1-2)
        n_torn = int(rng.integers(1, 3))
        torn_set = set(int(i) for i in rng.choice(len(fracs), size=n_torn, replace=False))
        yy_b, xx_b = np.ogrid[:height, :width]
        for idx_f, yf in enumerate(fracs):
            yh = height * yf
            y0 = max(0, int(yh - hr * 2.1))
            y1 = min(height, int(yh + hr * 2.1) + 1)
            x0 = 0
            x1 = min(width, int(hx + hr * 1.8) + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            dy = (yy_b[y0:y1, :] - yh).astype(np.float32)
            dx = (xx_b[:, x0:x1] - hx).astype(np.float32)
            d = np.hypot(dy, dx)
            cutout = np.clip(hr + 0.5 - d, 0.0, 1.0)
            if idx_f in torn_set:
                # Jagged V-notch rip from hole center out to x=0
                xs_loc = xx_b[:, x0:x1].astype(np.float32)
                frac_x = np.clip(1.0 - xs_loc / max(1.0, hx), 0.0, 1.0)
                rip_half_h = hr * (0.72 + 0.55 * frac_x)
                jagged = (
                    np.sin(xs_loc * 0.45 + float(rng.uniform(0.0, 6.28))) * (hr * 0.14)
                    + np.cos(xs_loc * 1.15 + float(rng.uniform(0.0, 6.28))) * (hr * 0.08)
                )
                in_rip = np.where(
                    xs_loc <= hx + 0.5,
                    np.clip((rip_half_h + jagged - np.abs(dy)) * 0.85 + 0.5, 0.0, 1.0),
                    0.0,
                ).astype(np.float32)
                cutout = np.maximum(cutout, in_rip)
                # Ragged lighter torn-paper fiber fringe right around the rip perimeter
                fringe = np.clip(
                    np.exp(-0.5 * ((np.abs(dy) - (rip_half_h + jagged)) / max(1.0, hr * 0.18)) ** 2)
                    * (xs_loc <= hx + hr * 0.6).astype(np.float32)
                    * (1.0 - cutout),
                    0.0,
                    1.0,
                )[..., None] * np.float32(0.24)
                img[y0:y1, x0:x1, :] = np.clip(img[y0:y1, x0:x1, :] + fringe * np.float32(0.14), 0.0, 1.0)
            hole_m = cutout[..., None]
            rim = np.exp(-0.5 * ((d - hr) / max(1.2, hr * 0.14)) ** 2)[..., None] * np.float32(0.24) * (1.0 - hole_m)
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - rim) * (1.0 - 0.88 * hole_m) + np.float32(0.17) * (0.88 * hole_m)
    elif binding_mode == "taped_spine_hinge":
        # Cloth/linen archival book-binding tape strip along left or right spine edge (strictly <= 4.5% margin)
        on_left = bool(rng.random() < 0.82)
        tape_w = max(8, int(round(width * float(rng.uniform(0.024, 0.042)))))
        tape_w = min(tape_w, max(8, int(width * 0.045)))
        is_black_cloth = bool(rng.random() < 0.65)
        tape_rgb = (
            np.array([0.14, 0.14, 0.15], dtype=np.float32)
            if is_black_cloth
            else np.array([0.74, 0.69, 0.58], dtype=np.float32)
        )
        y_idx = np.arange(height, dtype=np.float32)
        edge_wob = (
            float(rng.uniform(0.5, 1.6)) * np.sin(2.0 * np.pi * y_idx / max(60.0, height * 0.45) + float(rng.uniform(0, 6.28)))
            + float(rng.uniform(0.2, 0.8)) * np.sin(2.0 * np.pi * y_idx / max(24.0, height * 0.14) + float(rng.uniform(0, 6.28)))
        )
        pad_w = min(width, tape_w + 6)
        xs_loc = np.arange(pad_w, dtype=np.float32)[None, :]
        dist_from_edge = xs_loc if on_left else (pad_w - 1.0 - xs_loc)
        edge_pos = np.float32(tape_w) + edge_wob[:, None]
        tape_m = np.clip(edge_pos - dist_from_edge + np.float32(0.5), 0.0, 1.0)
        # Fine woven-cloth cross-hatch texture
        weave = (
            np.sin(y_idx[:, None] * 1.45) * np.float32(0.018)
            + np.sin(xs_loc * 1.65) * np.float32(0.018)
        )
        # Subtle inner adhesive/thickness shadow right next to the tape edge
        seam_shadow = (
            np.exp(-0.5 * ((dist_from_edge - edge_pos - np.float32(1.4)) / np.float32(1.4)) ** 2)
            * (1.0 - tape_m)
            * np.float32(0.18)
        )
        x0, x1 = (0, pad_w) if on_left else (width - pad_w, width)
        patch = img[:, x0:x1, :]
        t_col = np.clip(tape_rgb[None, None, :] + weave[:, :, None], 0.04, 0.96)
        img[:, x0:x1, :] = (
            patch * (1.0 - seam_shadow[:, :, None]) * (1.0 - 0.94 * tape_m[:, :, None])
            + t_col * (0.94 * tape_m[:, :, None])
        )
    elif binding_mode == "scotch_tape_edge_repair":
        # 1-3 translucent glossy/aged-amber cellophane tape repair strips strictly within outer <=5% margins
        n_strips = int(rng.integers(1, 4))
        edges = list(rng.choice(["left", "right", "top", "bottom"], size=n_strips, replace=True))
        tape_rgb = np.array([0.95, 0.90, 0.72], dtype=np.float32)
        for edge in edges:
            alpha_t = float(rng.uniform(0.24, 0.36))
            if edge in ("left", "right"):
                tw = max(8, int(round(width * float(rng.uniform(0.026, 0.046)))))
                th = max(24, int(round(height * float(rng.uniform(0.06, 0.14)))))
                cy = int(round(height * float(rng.uniform(0.14, 0.86))))
                y0 = max(0, cy - th // 2)
                y1 = min(height, cy + th // 2)
                x0, x1 = (0, min(width, tw)) if edge == "left" else (max(0, width - tw), width)
                if y1 <= y0 + 4 or x1 <= x0 + 4:
                    continue
                yy_t, xx_t = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                # Serrated dispenser-cut inner vertical edge
                serr = np.abs(((yy_t - y0) % 6.0) - 3.0) * 0.55
                if edge == "left":
                    inside = np.clip((float(x1) - 2.0 - serr - xx_t) * 1.2 + 0.5, 0.0, 1.0)
                else:
                    inside = np.clip((xx_t - (float(x0) + 2.0 + serr)) * 1.2 + 0.5, 0.0, 1.0)
                # Subtle edge-border dust/adhesive rim
                rim_y = np.exp(-0.5 * ((np.minimum(yy_t - y0, y1 - 1 - yy_t)) / 1.2) ** 2) * 0.10
                # Faint tear hairline under the tape
                tear_y = np.exp(-0.5 * ((yy_t - cy) / 0.8) ** 2) * 0.12 * inside
            else:
                th = max(8, int(round(height * float(rng.uniform(0.022, 0.042)))))
                tw = max(28, int(round(width * float(rng.uniform(0.07, 0.15)))))
                cx = int(round(width * float(rng.uniform(0.14, 0.86))))
                x0 = max(0, cx - tw // 2)
                x1 = min(width, cx + tw // 2)
                y0, y1 = (0, min(height, th)) if edge == "top" else (max(0, height - th), height)
                if y1 <= y0 + 4 or x1 <= x0 + 4:
                    continue
                yy_t, xx_t = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                serr = np.abs(((xx_t - x0) % 6.0) - 3.0) * 0.55
                if edge == "top":
                    inside = np.clip((float(y1) - 2.0 - serr - yy_t) * 1.2 + 0.5, 0.0, 1.0)
                else:
                    inside = np.clip((yy_t - (float(y0) + 2.0 + serr)) * 1.2 + 0.5, 0.0, 1.0)
                rim_y = np.exp(-0.5 * ((np.minimum(xx_t - x0, x1 - 1 - xx_t)) / 1.2) ** 2) * 0.10
                tear_y = np.exp(-0.5 * ((xx_t - cx) / 0.8) ** 2) * 0.12 * inside
            m_t = (inside * np.float32(alpha_t))[..., None]
            patch = img[y0:y1, x0:x1, :]
            patch = patch * (1.0 - tear_y[..., None]) * (1.0 - rim_y[..., None] * inside[..., None])
            img[y0:y1, x0:x1, :] = np.clip(patch * (1.0 - m_t) + tape_rgb[None, None, :] * m_t, 0.0, 1.0)

    # 9. Optional archival scanner-bed margins & edge borders (subtle/asymmetric dark or parchment mount)
    border_style = str(style.get("scanner_border_mode") or "none").strip().lower()
    max_scan = 0.08 if border_style != "none" else 0.05
    scan_frac = float(np.clip(style.get("scanner_margin_frac", 0.0), 0.0, max_scan))
    if scan_frac >= 0.005:
        if border_style in ("subtle_edge", "asymmetric_dark", "parchment_mount"):
            # Pick active edges asymmetrically (1-4 sides) like real flatbed/copy-stand scans
            if border_style == "subtle_edge":
                edge_sets = (
                    (False, False, True, True),
                    (False, False, True, False),
                    (False, False, False, True),
                    (True, True, True, True),
                    (False, True, True, True),
                    (True, False, True, True),
                    (False, True, False, True),
                    (True, False, True, False),
                )
                active_l, active_r, active_t, active_b = edge_sets[int(rng.integers(0, len(edge_sets)))]
                mx_l = max(2, int(round(width * scan_frac * float(rng.uniform(0.45, 0.95))))) if active_l else 0
                mx_r = max(2, int(round(width * scan_frac * float(rng.uniform(0.45, 0.95))))) if active_r else 0
                my_t = max(2, int(round(height * scan_frac * float(rng.uniform(0.65, 1.25))))) if active_t else 0
                my_b = max(2, int(round(height * scan_frac * float(rng.uniform(0.65, 1.25))))) if active_b else 0
                bed_val = float(rng.uniform(0.10, 0.22))
                bed_rgb = np.array([bed_val, bed_val * 0.97, bed_val * 0.93], dtype=np.float32)
            elif border_style == "parchment_mount":
                mx_l = max(2, int(round(width * scan_frac * float(rng.uniform(0.55, 1.15)))))
                mx_r = max(2, int(round(width * scan_frac * float(rng.uniform(0.55, 1.15)))))
                my_t = max(2, int(round(height * scan_frac * float(rng.uniform(0.45, 1.05)))))
                my_b = max(2, int(round(height * scan_frac * float(rng.uniform(0.55, 1.20)))))
                base_p = float(rng.uniform(0.56, 0.72))
                bed_rgb = np.array([base_p, base_p * 0.94, base_p * 0.84], dtype=np.float32)
            else:
                # asymmetric_dark: 2-4 edges with natural top/bottom archival scanner framing bias
                dom = int(rng.choice([0, 1, 2, 2, 3, 3]))
                scales = [float(rng.uniform(0.35, 0.95)) for _ in range(4)]
                scales[dom] = float(rng.uniform(1.05, 1.45))
                if float(rng.random()) < 0.45:
                    scales[(dom + 2) % 4] = 0.0
                mx_l = max(2, int(round(width * scan_frac * scales[0]))) if scales[0] > 0.0 else 0
                mx_r = max(2, int(round(width * scan_frac * scales[1]))) if scales[1] > 0.0 else 0
                my_t = max(2, int(round(height * scan_frac * scales[2]))) if scales[2] > 0.0 else 0
                my_b = max(2, int(round(height * scan_frac * scales[3]))) if scales[3] > 0.0 else 0
                bed_val = float(rng.uniform(0.06, 0.14))
                bed_rgb = np.array([bed_val, bed_val * 0.98, bed_val * 0.95], dtype=np.float32)

            sh_w = max(3, int(round(min(width, height) * 0.004)))
            y_in0, y_in1 = my_t, height - my_b
            x_in0, x_in1 = mx_l, width - mx_r
            if y_in0 + sh_w < y_in1 and x_in0 + sh_w < x_in1:
                for k in range(sh_w):
                    fade = float(np.exp(-0.7 * (k + 1))) * (0.16 if border_style == "parchment_mount" else 0.22)
                    if my_t > 0:
                        img[my_t + k, x_in0:x_in1, :] *= np.float32(1.0 - fade)
                    if my_b > 0:
                        img[height - my_b - 1 - k, x_in0:x_in1, :] *= np.float32(1.0 - fade)
                    if mx_l > 0:
                        img[y_in0:y_in1, mx_l + k, :] *= np.float32(1.0 - fade)
                    if mx_r > 0:
                        img[y_in0:y_in1, width - mx_r - 1 - k, :] *= np.float32(1.0 - fade)
            noise_sd = 0.018 if border_style == "parchment_mount" else 0.012
            # Organic hand-cut / slightly uneven paper-edge contour (avoids razor-sharp digital 1px box tells)
            if my_t > 0:
                tx = np.linspace(0.0, 1.0, width, dtype=np.float32)
                wob = (
                    float(rng.uniform(0.6, 2.2)) * np.sin(2.0 * np.pi * tx * float(rng.uniform(0.7, 2.2)) + float(rng.uniform(0, 6.28)))
                    + float(rng.uniform(0.4, 1.4)) * np.sin(2.0 * np.pi * tx * float(rng.uniform(2.5, 5.5)) + float(rng.uniform(0, 6.28)))
                )
                edge_y = np.clip(np.float32(my_t) + wob, np.float32(1.0), np.float32(max(2, my_t + 4)))
                ys_e = np.arange(min(height, my_t + 6), dtype=np.float32)[:, None]
                alpha_e = np.clip((edge_y[None, :] - ys_e) * np.float32(0.55) + np.float32(0.5), np.float32(0.0), np.float32(1.0))[..., None]
                bed_patch = bed_rgb[None, None, :] + rng.normal(0.0, noise_sd, size=(ys_e.shape[0], width, 1)).astype(np.float32)
                img[: ys_e.shape[0], :, :] = img[: ys_e.shape[0], :, :] * (np.float32(1.0) - alpha_e) + bed_patch * alpha_e
            if my_b > 0:
                tx = np.linspace(0.0, 1.0, width, dtype=np.float32)
                wob = (
                    float(rng.uniform(0.6, 2.2)) * np.sin(2.0 * np.pi * tx * float(rng.uniform(0.7, 2.2)) + float(rng.uniform(0, 6.28)))
                    + float(rng.uniform(0.4, 1.4)) * np.sin(2.0 * np.pi * tx * float(rng.uniform(2.5, 5.5)) + float(rng.uniform(0, 6.28)))
                )
                n_rows = min(height, my_b + 6)
                edge_d = np.clip(np.float32(my_b) + wob, np.float32(1.0), np.float32(max(2, my_b + 4)))
                ds_e = np.arange(n_rows - 1, -1, -1, dtype=np.float32)[:, None]
                alpha_e = np.clip((edge_d[None, :] - ds_e) * np.float32(0.55) + np.float32(0.5), np.float32(0.0), np.float32(1.0))[..., None]
                bed_patch = bed_rgb[None, None, :] + rng.normal(0.0, noise_sd, size=(n_rows, width, 1)).astype(np.float32)
                img[height - n_rows :, :, :] = img[height - n_rows :, :, :] * (np.float32(1.0) - alpha_e) + bed_patch * alpha_e
            if mx_l > 0:
                ty = np.linspace(0.0, 1.0, height, dtype=np.float32)
                wob = (
                    float(rng.uniform(0.6, 2.4)) * np.sin(2.0 * np.pi * ty * float(rng.uniform(0.7, 2.2)) + float(rng.uniform(0, 6.28)))
                    + float(rng.uniform(0.4, 1.5)) * np.sin(2.0 * np.pi * ty * float(rng.uniform(2.5, 5.5)) + float(rng.uniform(0, 6.28)))
                )
                n_cols = min(width, mx_l + 6)
                edge_x = np.clip(np.float32(mx_l) + wob, np.float32(1.0), np.float32(max(2, mx_l + 4)))
                xs_e = np.arange(n_cols, dtype=np.float32)[None, :]
                alpha_e = np.clip((edge_x[:, None] - xs_e) * np.float32(0.55) + np.float32(0.5), np.float32(0.0), np.float32(1.0))[..., None]
                bed_patch = bed_rgb[None, None, :] + rng.normal(0.0, noise_sd, size=(height, n_cols, 1)).astype(np.float32)
                img[:, :n_cols, :] = img[:, :n_cols, :] * (np.float32(1.0) - alpha_e) + bed_patch * alpha_e
            if mx_r > 0:
                ty = np.linspace(0.0, 1.0, height, dtype=np.float32)
                wob = (
                    float(rng.uniform(0.6, 2.4)) * np.sin(2.0 * np.pi * ty * float(rng.uniform(0.7, 2.2)) + float(rng.uniform(0, 6.28)))
                    + float(rng.uniform(0.4, 1.5)) * np.sin(2.0 * np.pi * ty * float(rng.uniform(2.5, 5.5)) + float(rng.uniform(0, 6.28)))
                )
                n_cols = min(width, mx_r + 6)
                edge_d = np.clip(np.float32(mx_r) + wob, np.float32(1.0), np.float32(max(2, mx_r + 4)))
                ds_e = np.arange(n_cols - 1, -1, -1, dtype=np.float32)[None, :]
                alpha_e = np.clip((edge_d[:, None] - ds_e) * np.float32(0.55) + np.float32(0.5), np.float32(0.0), np.float32(1.0))[..., None]
                bed_patch = bed_rgb[None, None, :] + rng.normal(0.0, noise_sd, size=(height, n_cols, 1)).astype(np.float32)
                img[:, width - n_cols :, :] = img[:, width - n_cols :, :] * (np.float32(1.0) - alpha_e) + bed_patch * alpha_e
        else:
            mx_l = max(2, int(round(width * scan_frac * float(rng.uniform(0.70, 1.25)))))
            mx_r = max(2, int(round(width * scan_frac * float(rng.uniform(0.70, 1.25)))))
            my_t = max(2, int(round(height * scan_frac * float(rng.uniform(0.70, 1.25)))))
            my_b = max(2, int(round(height * scan_frac * float(rng.uniform(0.70, 1.25)))))
            bed_val = float(rng.uniform(0.08, 0.14))
            bed_rgb = np.array([bed_val, bed_val * 0.98, bed_val * 0.95], dtype=np.float32)
            # Soft paper-edge drop shadow (3-6px inside the sheet)
            sh_w = max(3, int(round(min(width, height) * 0.004)))
            if my_t + sh_w < height - my_b and mx_l + sh_w < width - mx_r:
                for k in range(sh_w):
                    fade = float(np.exp(-0.7 * (k + 1))) * 0.22
                    img[my_t + k, mx_l : width - mx_r, :] *= np.float32(1.0 - fade)
                    img[height - my_b - 1 - k, mx_l : width - mx_r, :] *= np.float32(1.0 - fade)
                    img[my_t : height - my_b, mx_l + k, :] *= np.float32(1.0 - fade)
                    img[my_t : height - my_b, width - mx_r - 1 - k, :] *= np.float32(1.0 - fade)
            # Fill outer scanner-bed margins with dark matte texture
            bed_noise_t = rng.normal(0.0, 0.012, size=(my_t, width, 1)).astype(np.float32)
            bed_noise_b = rng.normal(0.0, 0.012, size=(my_b, width, 1)).astype(np.float32)
            bed_noise_l = rng.normal(0.0, 0.012, size=(height, mx_l, 1)).astype(np.float32)
            bed_noise_r = rng.normal(0.0, 0.012, size=(height, mx_r, 1)).astype(np.float32)
            img[:my_t, :, :] = bed_rgb[None, None, :] + bed_noise_t
            img[height - my_b :, :, :] = bed_rgb[None, None, :] + bed_noise_b
            img[:, :mx_l, :] = bed_rgb[None, None, :] + bed_noise_l
            img[:, width - mx_r :, :] = bed_rgb[None, None, :] + bed_noise_r

    # 11. Balanced 2-5 px isotropic cotton-fiber tooth (fills mid-to-HF spectrum cleanly without blur)
    if paper_mottle > 0.0 or paper_grain > 0.0:
        tooth_scale = float(min(paper_mottle, 0.25) * (0.55 + 0.45 * min(mottle_lum_scale, 1.0)))
        tooth_amp = float(0.150 * tooth_scale + 0.092 * paper_grain)
        if tooth_amp > 1e-6:
            tooth_seed = (
                int(round(float(page_rgb[0]) * 1_000_000.0))
                ^ (int(round(float(page_rgb[1]) * 1_000_000.0)) * 2654435761)
                ^ (int(round(float(page_rgb[2]) * 1_000_000.0)) * 2246822519)
                ^ (height * 131 + width * 17)
            ) & 0x7FFFFFFF
            tooth_rng = np.random.default_rng(tooth_seed)
            t2_h, t2_w = max(32, height // 2), max(32, width // 2)
            t3_h, t3_w = max(24, height // 3), max(24, width // 3)
            t5_h, t5_w = max(16, height // 5), max(16, width // 5)
            t8_h, t8_w = max(12, height // 8), max(12, width // 8)
            tooth_2px = _bilinear_upsample(
                tooth_rng.standard_normal((t2_h, t2_w)).astype(np.float32),
                height,
                width,
            )
            tooth_3px = _bilinear_upsample(
                tooth_rng.standard_normal((t3_h, t3_w)).astype(np.float32),
                height,
                width,
            )
            tooth_5px = _bilinear_upsample(
                tooth_rng.standard_normal((t5_h, t5_w)).astype(np.float32),
                height,
                width,
            )
            tooth_8px = _bilinear_upsample(
                tooth_rng.standard_normal((t8_h, t8_w)).astype(np.float32),
                height,
                width,
            )
            tooth_1px = tooth_rng.standard_normal((height, width)).astype(np.float32)
            cotton_tooth = (
                np.float32(0.05) * tooth_1px
                + np.float32(0.38) * tooth_2px
                + np.float32(0.27) * tooth_3px
                + np.float32(0.18) * tooth_5px
                + np.float32(0.12) * tooth_8px
            )
            cotton_tooth -= np.float32(cotton_tooth.mean())
            img += (cotton_tooth * np.float32(tooth_amp))[:, :, None]

    # 12. Optional subtle quill/pen-lift micro ink-spatter specks (1-2.5 px, <=0.015% area, GT-safe)
    apply_ink_spatter_specks(img, style, ink_rgb, rng)

    return np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)


def apply_pre_ruled_music_frame(
    img: np.ndarray,
    style: dict[str, Any],
    ink_rgb: Sequence[float] | np.ndarray,
) -> None:
    """Draw pre-ruled music-paper border frames (`single_rule_frame`, `double_engraved_frame`, `pre_ruled_header_box`).

    Operates in-place on a float32 `(H, W, 3)` buffer. Shared by both `make_manuscript_paper`
    (`standalone`) and `clean_for_degrade` so scribe/stationery pre-ruled music frames stay in `hw-score-sim`.
    """
    border_mode = str(style.get("paper_border_mode") or "none").strip().lower()
    if border_mode not in ("single_rule_frame", "double_engraved_frame", "pre_ruled_header_box"):
        return
    height, width = int(img.shape[0]), int(img.shape[1])
    ink_arr = np.asarray(ink_rgb, dtype=np.float32).reshape(3)
    if float(np.max(ink_arr)) > 1.0:
        ink_arr = ink_arr / np.float32(255.0)
    if border_mode in ("single_rule_frame", "double_engraved_frame"):
        bx0 = max(12, int(round(width * 0.032)))
        bx1 = min(width - 12, int(round(width * 0.968)))
        by0 = max(12, int(round(height * 0.028)))
        by1 = min(height - 12, int(round(height * 0.972)))
        frame_rgb = ink_arr * np.float32(0.65) + np.float32(0.25)
        img[by0 : by0 + 2, bx0:bx1, :] = img[by0 : by0 + 2, bx0:bx1, :] * 0.45 + frame_rgb * 0.55
        img[by1 - 2 : by1, bx0:bx1, :] = img[by1 - 2 : by1, bx0:bx1, :] * 0.45 + frame_rgb * 0.55
        img[by0:by1, bx0 : bx0 + 2, :] = img[by0:by1, bx0 : bx0 + 2, :] * 0.45 + frame_rgb * 0.55
        img[by0:by1, bx1 - 2 : bx1, :] = img[by0:by1, bx1 - 2 : bx1, :] * 0.45 + frame_rgb * 0.55
        if border_mode == "double_engraved_frame":
            pad = 7
            img[by0 + pad : by0 + pad + 1, bx0 + pad : bx1 - pad, :] = img[by0 + pad : by0 + pad + 1, bx0 + pad : bx1 - pad, :] * 0.55 + frame_rgb * 0.45
            img[by1 - pad - 1 : by1 - pad, bx0 + pad : bx1 - pad, :] = img[by1 - pad - 1 : by1 - pad, bx0 + pad : bx1 - pad, :] * 0.55 + frame_rgb * 0.45
            img[by0 + pad : by1 - pad, bx0 + pad : bx0 + pad + 1, :] = img[by0 + pad : by1 - pad, bx0 + pad : bx0 + pad + 1, :] * 0.55 + frame_rgb * 0.45
            img[by0 + pad : by1 - pad, bx1 - pad - 1 : bx1 - pad, :] = img[by0 + pad : by1 - pad, bx1 - pad - 1 : bx1 - pad, :] * 0.55 + frame_rgb * 0.45
    elif border_mode == "pre_ruled_header_box":
        hy = max(24, int(round(height * 0.095)))
        hx0, hx1 = int(width * 0.05), int(width * 0.95)
        img[hy : hy + 2, hx0:hx1, :] = img[hy : hy + 2, hx0:hx1, :] * 0.65 + ink_arr * 0.35


def apply_ink_spatter_specks(
    img: np.ndarray,
    style: dict[str, Any],
    ink_rgb: Sequence[float] | np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Apply subtle quill/pen-lift micro ink-spatter specks in-place on a float32 `(H, W, 3)` buffer.

    Shared by both `make_manuscript_paper` (`standalone`) and `clean_for_degrade` so scribe-time
    pen/quill ink spatter stays 100% in `hw-score-sim`.
    """
    height, width = int(img.shape[0]), int(img.shape[1])
    n_spatter = int(np.clip(style.get("ink_spatter_specks", 0) or 0, 0, 200))
    if n_spatter <= 0 or height < 64 or width < 64:
        return
    ink_arr = np.asarray(ink_rgb, dtype=np.float32).reshape(3)
    if float(np.max(ink_arr)) > 1.0:
        ink_arr = ink_arr / np.float32(255.0)
    yy_s, xx_s = np.ogrid[:height, :width]
    for _ in range(n_spatter):
        cy = float(rng.uniform(height * 0.04, height * 0.96))
        cx = float(rng.uniform(width * 0.04, width * 0.96))
        rad = float(rng.uniform(0.65, 1.85))
        alpha_s = float(rng.uniform(0.32, 0.78))
        y0 = max(0, int(cy - rad - 1.5))
        y1 = min(height, int(cy + rad + 2.0))
        x0 = max(0, int(cx - rad - 1.5))
        x1 = min(width, int(cx + rad + 2.0))
        if y1 <= y0 or x1 <= x0:
            continue
        d2 = (yy_s[y0:y1, :] - cy) ** 2 + (xx_s[:, x0:x1] - cx) ** 2
        mask = np.clip(1.0 - d2 / (rad * rad + 1e-6), 0.0, 1.0).astype(np.float32) * np.float32(alpha_s)
        img[y0:y1, x0:x1, :] = (
            img[y0:y1, x0:x1, :] * (np.float32(1.0) - mask[:, :, None])
            + ink_arr[None, None, :] * mask[:, :, None]
        )


def draw_margin_annotations(
    canvas: Any,
    style: dict[str, Any],
    rng: np.random.Generator,
    staff_ys: Optional[Sequence[float]] = None,
    sp: float = 12.0,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Draw optional handwritten rehearsal marks (boxed letters) and margin scratches.

    Returns a list of annotation metadata dicts describing what was drawn.
    When ``prose_boxes`` is provided, records rendered boxed rehearsal marks as
    ``section_header`` entries.
    """
    from .stroke_engine import draw_calligraphic_polyline

    w = int(canvas.width)
    h = int(canvas.height)
    ink_rgb = style.get("ink_rgb", (0.15, 0.13, 0.11))
    stroke_w = max(0.95, float(sp) * 0.14)
    drawn: list[dict[str, Any]] = []

    if staff_ys is not None and len(staff_ys) > 0:
        anchor_ys = [float(y) for y in staff_ys]
    else:
        anchor_ys = [float(h * frac) for frac in (0.16, 0.42, 0.68)]

    # 1. Boxed rehearsal letter mark (e.g. [A], [B], [C]) above a staff or in upper margin.
    y_ref = anchor_ys[0]
    rx = float(rng.uniform(max(18.0, w * 0.06), max(28.0, min(w - 28.0, w * 0.24))))
    ry = float(np.clip(y_ref - 2.6 * sp, 16.0, max(18.0, h - 20.0)))
    box_r = max(6.0, sp * 0.95)
    box = np.array([
        [rx - box_r, ry - box_r],
        [rx + box_r, ry - box_r],
        [rx + box_r, ry + box_r],
        [rx - box_r, ry + box_r],
        [rx - box_r, ry - box_r],
    ], dtype=np.float64) + rng.normal(0.0, 0.06 * sp, size=(5, 2))
    box_lw = stroke_w * 0.95
    draw_calligraphic_polyline(canvas, box, ink_rgb, box_lw, style, kind="annotation")
    # Stylized 'A', 'B', or 'C' rehearsal glyph inside the box
    letter = str(rng.choice(["A", "B", "C"]))
    s = box_r * 0.58
    if letter == "A":
        draw_calligraphic_polyline(canvas, np.array([[rx - s, ry + s], [rx, ry - s], [rx + s, ry + s]]), ink_rgb, stroke_w, style, kind="annotation")
        draw_calligraphic_polyline(canvas, np.array([[rx - 0.55 * s, ry + 0.15 * s], [rx + 0.55 * s, ry + 0.10 * s]]), ink_rgb, stroke_w * 0.85, style, kind="annotation")
    elif letter == "B":
        draw_calligraphic_polyline(canvas, np.array([[rx - 0.5 * s, ry - s], [rx - 0.5 * s, ry + s]]), ink_rgb, stroke_w, style, kind="annotation")
        draw_calligraphic_polyline(canvas, np.array([[rx - 0.5 * s, ry - s], [rx + 0.5 * s, ry - 0.55 * s], [rx - 0.45 * s, ry], [rx + 0.6 * s, ry + 0.55 * s], [rx - 0.5 * s, ry + s]]), ink_rgb, stroke_w * 0.95, style, kind="annotation")
    else:
        draw_calligraphic_polyline(canvas, np.array([[rx + 0.6 * s, ry - 0.7 * s], [rx - 0.1 * s, ry - s], [rx - 0.6 * s, ry], [rx - 0.1 * s, ry + s], [rx + 0.6 * s, ry + 0.7 * s]]), ink_rgb, stroke_w, style, kind="annotation")
    pad_hw = 0.5 * box_lw
    bx0 = max(0.0, min(float(w), float(np.min(box[:, 0])) - pad_hw))
    by0 = max(0.0, min(float(h), float(np.min(box[:, 1])) - pad_hw))
    bx1 = max(0.0, min(float(w), float(np.max(box[:, 0])) + pad_hw))
    by1 = max(0.0, min(float(h), float(np.max(box[:, 1])) + pad_hw))
    drawn.append({
        "kind": "rehearsal_box",
        "label": letter,
        "x": rx,
        "y": ry,
        "bbox_xyxy": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
    })
    if prose_boxes is not None and bx1 > bx0 and by1 > by0:
        prose_boxes.append(
            {
                "x0": round(bx0, 2),
                "y0": round(by0, 2),
                "x1": round(bx1, 2),
                "y1": round(by1, 2),
                "class_name": "section_header",
                "orientation_deg": 0.0,
                "text": letter,
            }
        )

    # 2. Quick conductor/copyist margin cue (check mark, asterisk, or marginal slash) in left/right margin.
    y_cue = anchor_ys[min(1, len(anchor_ys) - 1)]
    on_left = bool(rng.random() < 0.6)
    cx = float(rng.uniform(8.0, max(12.0, w * 0.07))) if on_left else float(rng.uniform(min(w - 12.0, w * 0.93), max(14.0, w - 8.0)))
    cy = float(np.clip(y_cue + rng.normal(0.0, sp), 12.0, max(14.0, h - 12.0)))
    cue_kind = str(rng.choice(["check", "asterisk", "slashes"]))
    if cue_kind == "check":
        pts = np.array([[cx - 0.5 * sp, cy], [cx - 0.1 * sp, cy + 0.45 * sp], [cx + 0.7 * sp, cy - 0.6 * sp]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, pts, ink_rgb, stroke_w * 1.1, style, kind="annotation")
    elif cue_kind == "asterisk":
        r_a = 0.55 * sp
        for ang_deg in (0.0, 60.0, 120.0):
            rad = np.deg2rad(ang_deg)
            p0 = np.array([cx - r_a * np.cos(rad), cy - r_a * np.sin(rad)])
            p1 = np.array([cx + r_a * np.cos(rad), cy + r_a * np.sin(rad)])
            draw_calligraphic_polyline(canvas, np.vstack((p0, p1)), ink_rgb, stroke_w * 0.9, style, kind="annotation")
    else:
        for k_s in range(2):
            off = (k_s - 0.5) * 0.35 * sp
            pts = np.array([[cx + off - 0.3 * sp, cy + 0.5 * sp], [cx + off + 0.3 * sp, cy - 0.5 * sp]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, pts, ink_rgb, stroke_w * 1.05, style, kind="annotation")
    drawn.append({"kind": f"margin_{cue_kind}", "x": cx, "y": cy})

    return drawn


NONPROP_ELASTIC_SPACING_MODES: tuple[str, ...] = (
    "quasi_uniform_elastic",
    "measure_cramped_elastic",
    "density_driven",
)


def compute_quirky_note_positions(
    beat_offsets: Sequence[float],
    bar_x0: float,
    bar_x1: float,
    sp: float,
    style: dict[str, Any],
    rng: np.random.Generator,
    durations: Optional[Sequence[float]] = None,
    event_counts: Optional[Sequence[int]] = None,
) -> list[float]:
    """Compute human-like non-uniform horizontal note positions within a measure.

    Supports both duration-proportional spacing (``"duration"``, default) and
    non-proportional column-elastic spacing modes (``"quasi_uniform_elastic"``,
    ``"measure_cramped_elastic"``, ``"density_driven"``).

    Applies duration-power spacing (``duration_spacing_gamma``) in ``"duration"``
    mode, or Smashcima column-elastic log-normal width multipliers in non-proportional
    modes, plus right-barline cramming (``end_bar_cram``), piecewise late-bar panic
    elbow (``bar_end_panic_strength``), and per-note jitter while strictly preserving
    monotonic order (``x[i] + min_gap <= x[i+1]``) inside ``[bar_x0, bar_x1]``.
    """
    from .styles import resolve_ductus_param

    n = len(beat_offsets)
    if n == 0:
        return []
    if bar_x1 <= bar_x0:
        raise ValueError(f"bar_x1 ({bar_x1}) must be greater than bar_x0 ({bar_x0})")

    bar_w = float(bar_x1 - bar_x0)
    is_tablet = bool(style.get("is_tablet_stylus", False)) or (
        str(style.get("substrate") or "").strip().lower() == "tablet_dark"
    )
    raw_spacing_mode = str(style.get("hw_spacing_mode") or style.get("spacing_mode") or "duration").strip().lower()
    hw_spacing_mode = "duration" if is_tablet else raw_spacing_mode
    is_nonprop_elastic = hw_spacing_mode in NONPROP_ELASTIC_SPACING_MODES

    spacing_jitter = float(np.clip(style.get("spacing_jitter", 0.20), 0.0, 0.80))
    end_bar_cram = float(np.clip(style.get("end_bar_cram", 0.15), 0.0, 0.80))
    gamma = float(np.clip(resolve_ductus_param(style, "duration_spacing_gamma", 1.0), 0.12, 1.35))
    panic_start = float(np.clip(resolve_ductus_param(style, "bar_end_panic_start", 0.68), 0.45, 0.90))
    panic_str = float(np.clip(resolve_ductus_param(style, "bar_end_panic_strength", 0.0), 0.0, 0.85))
    downbeat_boost = float(np.clip(resolve_ductus_param(style, "downbeat_weight_boost", 0.0), 0.0, 0.42))

    if hw_spacing_mode == "measure_cramped_elastic":
        left_pad = min(max(0.45 * sp, 1.0), 0.12 * bar_w)
        right_pad = min(max(0.30 * sp, 1.0), 0.10 * bar_w)
    else:
        left_pad = min(max(0.8 * sp, 1.0), 0.14 * bar_w)
        right_pad = min(max(0.7 * sp, 1.0), 0.12 * bar_w)
    x_min = float(bar_x0 + left_pad)
    x_max = float(bar_x1 - right_pad)
    usable_w = max(x_max - x_min, 1e-3)

    if n == 1:
        center = x_min + usable_w * float(np.clip(0.22 + rng.normal(0.0, 0.08 + 0.12 * spacing_jitter), 0.05, 0.65))
        return [float(np.clip(center, x_min, x_max))]

    beats = np.asarray(beat_offsets, dtype=np.float64)
    b_min = float(beats[0])
    b_max = float(beats[-1])
    span = b_max - b_min

    if is_nonprop_elastic:
        # Ignore rhythmic dt/duration scaling (R^2(dx, dt) -> 0): build base u purely
        # from column index or local sliding-window note density (arXiv:2610.28899),
        # then apply column-elastic warping.
        if hw_spacing_mode == "density_driven":
            win_r = int(rng.integers(2, 4))  # +/- 2..3 events sliding window
            if event_counts is not None and len(event_counts) == n:
                raw_cnts = np.maximum(1.0, np.asarray(event_counts, dtype=np.float64))
                ev_load = 1.0 + np.log1p(np.maximum(0.0, raw_cnts - 1.0))
            else:
                ev_load = np.ones(n, dtype=np.float64)
            du_base = np.ones(n - 1, dtype=np.float64)
            for i_win in range(n - 1):
                w_lo = max(0, i_win - win_r)
                w_hi = min(n - 1, i_win + 1 + win_r)
                w_mass = float(np.sum(ev_load[w_lo : w_hi + 1]))
                w_cols = float(w_hi - w_lo + 1)
                w_mult = w_mass / max(w_cols, 1.0)
                if span > 1e-9:
                    w_beats = max(float(beats[w_hi] - beats[w_lo]), 0.25)
                    w_rate = w_mass / w_beats
                    # Subtle window-rate term keeps single-interval R^2(dx, dt) near zero
                    # while modulating spacing by local sliding-window note density.
                    rate_term = 0.08 * float(np.log1p(w_rate))
                else:
                    rate_term = 0.0
                du_base[i_win] = 1.0 + 0.55 * max(0.0, w_mult - 1.0) + rate_term
        elif event_counts is not None and len(event_counts) == n:
            cnts = np.minimum(3.0, np.maximum(0.0, np.asarray(event_counts[:-1], dtype=np.float64)))
            du_base = 1.0 + 0.15 * cnts
        else:
            du_base = np.ones(n - 1, dtype=np.float64)
        u = np.concatenate(([0.0], np.cumsum(du_base)))
        u /= max(u[-1], 1e-9)
    elif span <= 1e-9:
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    elif abs(gamma - 1.0) > 1e-3 or downbeat_boost > 1e-4 or (durations is not None and len(durations) == n):
        dt = np.maximum(np.diff(beats), 1e-4)
        if durations is not None and len(durations) == n:
            dur_arr = np.maximum(np.asarray(durations[:-1], dtype=np.float64), 1e-3)
            dt = 0.5 * dt + 0.5 * dur_arr
        du_raw = np.power(dt, gamma)
        if downbeat_boost > 0.0 and len(du_raw) >= 1 and beats[0] <= 0.125:
            du_raw[0] *= (1.0 + 0.55 * downbeat_boost)
        u = np.concatenate(([0.0], np.cumsum(du_raw)))
        u /= max(u[-1], 1e-9)
    else:
        u = (beats - b_min) / span
        for i in range(1, n):
            if u[i] <= u[i - 1]:
                u[i] = u[i - 1] + 1e-4
        u = (u - u[0]) / max(u[-1] - u[0], 1e-9)

    # 1. Right-barline cramming + piecewise late-bar panic elbow
    # Smoothly attenuate from 1.0 down to a 0.35 floor as usable_w / (n * sp) drops from 2.0 to 1.25
    # so dense beamed runs still exhibit human burst-crowding while min_gap preserves core separation.
    _density_ratio = usable_w / max(1.0, float(n) * max(1e-3, float(sp)))
    _cram_atten = float(np.clip(0.35 + 0.65 * (_density_ratio - 1.25) / 0.75, 0.35, 1.0))

    if hw_spacing_mode == "measure_cramped_elastic":
        # Wide opening beats + strong collision pressure pushing terminal notes toward the barline.
        eff_end_bar_cram = max(end_bar_cram, 0.62) * max(_cram_atten, 0.65)
        eff_panic_str = max(panic_str, 0.55) * max(_cram_atten, 0.60)
        panic_start = min(panic_start, 0.62)
    elif hw_spacing_mode == "quasi_uniform_elastic":
        # Keep quasi_uniform_elastic centered without systematic bar-end skew.
        eff_end_bar_cram = 0.0
        eff_panic_str = 0.0
    else:
        eff_end_bar_cram = end_bar_cram * _cram_atten
        eff_panic_str = panic_str * _cram_atten

    if eff_end_bar_cram > 0.0:
        if hw_spacing_mode == "measure_cramped_elastic":
            cram_amt = float(rng.uniform(0.65, 1.0)) * eff_end_bar_cram
        else:
            cram_amt = float(rng.uniform(0.35, 1.0)) * eff_end_bar_cram
        power = 1.0 / (1.0 + 1.8 * cram_amt)
        u_warped = np.power(np.clip(u, 0.0, 1.0), power)
    else:
        u_warped = u.copy()

    if eff_panic_str > 0.0:
        p_amt = (
            float(rng.uniform(0.65, 1.0)) * eff_panic_str
            if hw_spacing_mode == "measure_cramped_elastic"
            else float(rng.uniform(0.45, 1.0)) * eff_panic_str
        )
        tail = np.maximum(0.0, u_warped - panic_start) / max(1.0 - panic_start, 1e-4)
        elbow_compress = 1.0 - 0.62 * p_amt
        u_warped = np.where(
            u_warped <= panic_start,
            u_warped * (1.0 + 0.25 * p_amt),
            panic_start * (1.0 + 0.25 * p_amt)
            + (1.0 - panic_start) * np.power(tail, 1.0 / (1.0 + 2.4 * p_amt)) * elbow_compress,
        )
        u_warped = (u_warped - u_warped[0]) / max(u_warped[-1] - u_warped[0], 1e-9)

    # 2. Organic per-interval stretch/compression (hierarchical Smashcima column-elastic
    #    log-normal multipliers in non-proportional modes)
    du = np.diff(u_warped)
    du = np.maximum(du, 1e-4)
    if is_nonprop_elastic:
        raw_sigma_col = style.get("column_elastic_sigma")
        if raw_sigma_col is not None:
            sigma_col = float(np.clip(float(raw_sigma_col), 0.10, 0.70))
        elif hw_spacing_mode == "density_driven":
            sigma_col = float(rng.uniform(0.26, 0.36))
        else:
            sigma_col = float(rng.uniform(0.28, 0.48))
        log_scale = rng.normal(0.0, sigma_col, size=n - 1)
        scale = np.clip(np.exp(log_scale), 0.30, 3.20)
        du = du * scale
    elif spacing_jitter > 0.0:
        log_scale = rng.normal(0.0, spacing_jitter, size=n - 1)
        scale = np.clip(np.exp(log_scale), 0.35, 2.50)
        du = du * scale

    cum = np.concatenate(([0.0], np.cumsum(du)))
    cum /= max(cum[-1], 1e-9)

    # Slight random left/right margin utilization inside the bar
    start_frac = float(np.clip(rng.uniform(0.0, 0.06 + 0.06 * spacing_jitter), 0.0, 0.15))
    if hw_spacing_mode == "measure_cramped_elastic":
        end_frac = float(np.clip(1.0 - rng.uniform(0.0, 0.04), 0.94, 1.0))
    else:
        end_frac = float(np.clip(1.0 - rng.uniform(0.0, 0.06 + 0.08 * (1.0 - eff_end_bar_cram)), 0.78, 1.0))
    xs = x_min + (start_frac + cum * (end_frac - start_frac)) * usable_w

    # 3. Small per-note horizontal jitter
    if spacing_jitter > 0.0:
        avg_gap = usable_w / max(n - 1, 1)
        xs = xs + rng.normal(0.0, 0.14 * spacing_jitter * avg_gap, size=n)

    # 4. Enforce strict monotonicity with non-overlapping min_gap inside [x_min, x_max]
    min_gap_sp = 0.90 if is_nonprop_elastic else 0.85
    max_feasible_gap = (usable_w * 0.92) / max(n - 1, 1)
    min_gap = float(min(max(min_gap_sp * sp, 1e-3), max_feasible_gap))

    xs[0] = max(xs[0], x_min)
    for i in range(1, n):
        if xs[i] < xs[i - 1] + min_gap:
            xs[i] = xs[i - 1] + min_gap

    xs[-1] = min(xs[-1], x_max)
    for i in range(n - 2, -1, -1):
        if xs[i] > xs[i + 1] - min_gap:
            xs[i] = xs[i + 1] - min_gap

    # Final safety clamp if left edge was pushed slightly below x_min
    if xs[0] < x_min:
        xs = np.linspace(x_min, x_max, n, dtype=np.float64)

    return [float(v) for v in xs]


def build_curved_staff_y(
    x0: float,
    x1: float,
    y_center: float,
    sp: float,
    style: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[Callable[[float | np.ndarray, int], float | np.ndarray], np.ndarray, float]:
    """Build a hand-drawn curved staff y-evaluator and exact cubic Bezier centerline.

    Returns ``(y_fn, ctrl_pts, sp_out)`` where:
      - ``y_fn(x, line_idx)`` evaluates the y-coordinate at horizontal position ``x``
        for staff line ``line_idx`` in ``[-2, -1, 0, 1, 2]`` (and supports ledger lines
        outside that range). For ``line_idx == 0``, ``y_fn(x, 0)`` matches the cubic
        Bezier centerline defined by ``ctrl_pts`` exactly.
      - ``ctrl_pts`` is a ``(4, 2)`` float64 array of exact cubic Bezier control points
        ``[P0, P1, P2, P3]`` for Bezier staff-curve ground truth.
      - ``sp_out`` is the effective inter-line staff spacing ``sp``.
    """
    if x1 <= x0:
        raise ValueError(f"x1 ({x1}) must be greater than x0 ({x0})")
    if sp <= 0.0:
        raise ValueError(f"sp must be positive, got {sp}")

    span_x = float(x1 - x0)
    curve_px = abs(float(style.get("staff_curve_px", 3.5)))
    slope_cfg = float(style.get("staff_slope_deg", 0.6))
    sp_jitter_frac = float(np.clip(style.get("sp_jitter_frac", 0.025), 0.0, 0.15))

    # Global slight staff slope preserving configured sign (e.g. left-handed downward slope)
    if slope_cfg != 0.0:
        mean_slope = slope_cfg * 0.65
        spread = abs(slope_cfg) * 0.35
        slope_deg = float(np.clip(rng.uniform(mean_slope - spread, mean_slope + spread), -2.5, 2.5))
    else:
        slope_deg = 0.0
    dy_slope = span_x * float(np.tan(np.deg2rad(slope_deg)))

    y0 = float(y_center - 0.5 * dy_slope)
    y3 = float(y_center + 0.5 * dy_slope)

    # Smooth quadratic arch + damped cubic S-wave hand-drawn curve (damped S-wave prevents fake cross-system slope swings)
    arch = float(rng.uniform(-curve_px, curve_px)) if curve_px > 0.0 else 0.0
    scurve = float(rng.uniform(-0.14 * curve_px, 0.14 * curve_px)) if curve_px > 0.0 else 0.0

    y1 = y0 + dy_slope / 3.0 + arch + scurve
    y2 = y0 + 2.0 * dy_slope / 3.0 + arch - scurve

    # Uniformly spaced x control points make B_x(t) = x0 + t * (x1 - x0) exact
    ctrl_pts = np.array(
        [
            [float(x0), y0],
            [float(x0 + span_x / 3.0), y1],
            [float(x0 + 2.0 * span_x / 3.0), y2],
            [float(x1), y3],
        ],
        dtype=np.float64,
    )

    # Subtle per-line sp jitter + optional non-parallel rastrum curvature for the 5 staff lines [-2, -1, 0, 1, 2]
    # Center line (0) has zero offset so y_fn(x, 0) == exact Bezier centerline.
    rastrum_curve_var = float(np.clip(style.get("rastrum_curve_var", 0.0), 0.0, 0.35))
    max_line_shift = 0.22 * sp
    line_offsets: dict[int, float] = {0: 0.0}
    line_drifts: dict[int, float] = {0: 0.0}
    line_bows: dict[int, float] = {0: 0.0}
    for k in (-2, -1, 1, 2):
        raw_off = float(rng.normal(0.0, sp * sp_jitter_frac))
        raw_drift = float(rng.normal(0.0, sp * sp_jitter_frac * 0.6))
        line_offsets[k] = float(np.clip(raw_off, -max_line_shift, max_line_shift))
        line_drifts[k] = float(np.clip(raw_drift, -0.5 * max_line_shift, 0.5 * max_line_shift))
        if rastrum_curve_var > 1e-4:
            raw_bow = float(rng.normal(0.0, sp * rastrum_curve_var * 0.45))
            line_bows[k] = float(np.clip(raw_bow, -0.18 * sp, 0.18 * sp))
        else:
            line_bows[k] = 0.0

    cy0, cy1, cy2, cy3 = float(y0), float(y1), float(y2), float(y3)
    inv_span = 1.0 / span_x
    sp_out = float(sp)

    bspline_offset_fn: Optional[Callable[[float | np.ndarray], float | np.ndarray]] = None
    if bool(style.get("use_bspline_staff", False)):
        from .mung_conditional_sampler import build_bspline_staff_evaluator

        n_knots = max(2, int(round(float(style.get("staff_bspline_knots", 5)))))
        amp_sp = float(style.get("staff_bspline_amp_sp", 0.45))
        bspline_offset_fn = build_bspline_staff_evaluator(
            x0=float(x0),
            x1=float(x1),
            y_base=0.0,
            sp=sp_out,
            rng=rng,
            n_knots=n_knots,
            amplitude_sp=amp_sp,
        )

    def y_fn(x: float | np.ndarray, line_idx: int | float = 0) -> float | np.ndarray:
        is_scalar = np.ndim(x) == 0
        x_arr = np.asarray(x, dtype=np.float64)
        t = (x_arr - x0) * inv_span
        omt = 1.0 - t
        y_mid = (
            (omt * omt * omt) * cy0
            + 3.0 * (omt * omt) * t * cy1
            + 3.0 * omt * (t * t) * cy2
            + (t * t * t) * cy3
        )
        if bspline_offset_fn is not None:
            y_mid = y_mid + np.asarray(bspline_offset_fn(x_arr), dtype=np.float64)
        li_f = float(line_idx)
        idx = int(round(li_f))
        offset = line_offsets.get(idx, 0.0)
        drift = line_drifts.get(idx, 0.0)
        bow = line_bows.get(idx, 0.0)
        y_val = y_mid + li_f * sp_out + offset + drift * (t - 0.5)
        if bow != 0.0:
            y_val = y_val + bow * (4.0 * t * omt)
        if is_scalar:
            return float(y_val)
        return y_val

    return y_fn, ctrl_pts, sp_out


def apply_iron_gall_corrosion_pinholes(
    canvas: Any,
    style: Dict[str, Any],
    rng: np.random.Generator,
) -> int:
    """Apply subtle archival iron-gall corrosion halos & micro-pinholes (<=10% archival cap).

    Places 4-12 tiny warm-rust haloed micro-pinholes near dense dark ink pixels so
    historical manuscripts exhibit authentic iron-gall oxidation without damaging legibility.
    Returns the number of corrosion sites drawn.
    """
    prob = float(np.clip(style.get("iron_gall_corrosion_prob", 0.0), 0.0, 0.10))
    if prob <= 0.0 or float(rng.random()) >= prob:
        return 0

    img = canvas.buf
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < 64 or w < 64:
        return 0

    lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    margin_y = max(12, int(h * 0.05))
    margin_x = max(12, int(w * 0.05))
    sub = lum[margin_y : h - margin_y, margin_x : w - margin_x]
    ys, xs = np.where(sub < 0.42)
    if ys.size < 20:
        return 0

    n_sites = int(rng.integers(4, 13))
    halo_rgb = np.array([0.48, 0.31, 0.17], dtype=np.float32)
    pinhole_rgb = np.array([0.14, 0.10, 0.07], dtype=np.float32)
    drawn = 0

    for _ in range(n_sites):
        idx = int(rng.integers(0, ys.size))
        cy = int(ys[idx]) + margin_y
        cx = int(xs[idx]) + margin_x
        r_core = float(rng.uniform(0.9, 2.0))
        r_halo = r_core * float(rng.uniform(2.2, 3.4))
        pad = int(np.ceil(r_halo)) + 1
        y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
        x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d = np.hypot((yy - cy).astype(np.float32), (xx - cx).astype(np.float32))
        halo_a = np.clip(np.exp(-0.5 * ((d - r_core * 1.1) / max(0.8, r_halo * 0.42)) ** 2) * 0.24, 0.0, 0.30)[..., None]
        core_a = np.clip((r_core - d) / max(0.6, r_core), 0.0, 1.0)[..., None] * np.float32(0.55)
        patch = img[y0:y1, x0:x1, :]
        patch = patch * (1.0 - halo_a) + halo_rgb[None, None, :] * halo_a
        patch = patch * (1.0 - core_a) + pinhole_rgb[None, None, :] * core_a
        img[y0:y1, x0:x1, :] = np.clip(patch, 0.0, 1.0)
        drawn += 1

    return drawn
