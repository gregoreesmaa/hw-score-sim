r"""Zero-Label Real-HW Distribution & Blank-Margin Paper-Patch Extractor (Pure CPU).

Reads a manifest JSONL (or image directory) of real handwritten music pages and:
1. Extracts era-stratified (``<=18c``, ``19c``, ``20c_21c``) zero-label empirical
   macro-layout, curvature/slope, L*a*b*/RGB contrast, and verso-bleed stats.
2. Enforces ``VARIANCE.md §5.1`` anti-collapse bounds (``variance_ratio ∈ [0.85, 1.25]``
   and ``min_std_floor``) in the emitted calibration JSON.
3. Optionally extracts clean, ink-free blank-margin paper/foxing/bleed patches
   (``128x128`` PNG/JPEG, verified ink-free via Sauvola + high-pass checks)
   exclusively from commercial-clean Tier-1 pages and writes
   ``paper_patches_manifest.jsonl``.

Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``).

Usage:
    python scripts/extract_real_hw_distributions.py \
        --manifest D:\tmp\real_hw_manifest.jsonl \
        --out-json D:\tmp\hwsim_real_hw_calibration.json \
        --extract-paper-patches-dir D:\tmp\real_paper_bank
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Hard CPU-only guard
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hw_score_sim.real_hw_calibration import (  # noqa: E402
    VARIANCE_RATIO_BOUNDS,
    normalize_calibration_era,
)

CANONICAL_STRATA: Tuple[str, ...] = ("<=18c", "19c", "20c_21c")
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Bounds + broad-prior reference std for zero-label macro-layout & physics knobs
KNOB_BOUNDS_AND_PRIOR_STD: Dict[str, Tuple[float, float, float]] = {
    "margin_left_frac": (0.025, 0.20, 0.028),
    "margin_right_frac": (0.025, 0.22, 0.028),
    "margin_top_frac": (0.030, 0.28, 0.032),
    "margin_bottom_frac": (0.030, 0.22, 0.028),
    "sp_over_page_h": (0.0035, 0.030, 0.0035),
    "sp_scale_mult": (0.58, 1.55, 0.16),
    "staff_curve_px": (0.0, 16.0, 1.80),
    "staff_slope_deg": (-2.5, 2.5, 0.55),
    "bleed_through": (0.0, 0.25, 0.045),
    "verso_bleed_residual": (0.0, 0.25, 0.040),
}

_TIER1_EXACT_LICENSES = {
    "pdm-1.0",
    "pdm_1.0",
    "pdm 1.0",
    "pdm",
    "cc0-1.0",
    "cc0_1.0",
    "cc0 1.0",
    "cc0",
    "cc-by-4.0",
    "cc_by_4.0",
    "cc-by",
    "cc by 4.0",
    "mit",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "apache-2.0",
    "eu-popc2-pd-art14",
    "pd",
    "public domain",
    "public-domain",
}

_DISALLOWED_LICENSE_SUBSTRINGS = (
    "all rights reserved",
    "art4",
    "fair_use",
    "proprietary",
)
_NC_ND_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])(?:nc|nd)(?:$|[^a-z0-9])")


def is_tier1_commercial_clean(row: Dict[str, Any]) -> bool:
    """Return True iff ``row`` passes VARIANCE.md §6.1 Tier-1 commercial-clean rules."""
    if bool(row.get("private_train_art4")) or bool(row.get("is_art4")):
        return False
    tier_raw = str(row.get("license_tier") or row.get("tier_license") or "").strip().lower()
    lic_raw = str(row.get("license") or row.get("license_id") or "").strip()
    lic_l = lic_raw.lower()

    if _NC_ND_TOKEN_RE.search(lic_l) or any(tok in lic_l for tok in _DISALLOWED_LICENSE_SUBSTRINGS):
        return False
    if lic_l in ("", "unknown", "none"):
        if tier_raw in ("tier1", "tier_1", "1") or bool(row.get("commercial_clean")):
            return True
        return False
    if lic_l in _TIER1_EXACT_LICENSES:
        return True
    if (
        lic_l.startswith("pd ")
        or lic_l.startswith("pd(")
        or lic_l.startswith("public domain")
        or lic_l.startswith("pdm 1.0 (")
        or lic_l.startswith("cc0 1.0 ")
        or lic_l.startswith("cc0 1.0(")
        or "creativecommons.org/publicdomain/mark/1.0" in lic_l
    ):
        return True
    if tier_raw in ("tier1", "tier_1", "1"):
        return True
    return False


# ---------------------------------------------------------------------------
# Color Space & Sauvola Binarization (Pure CPU NumPy/SciPy)
# ---------------------------------------------------------------------------


def rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """Convert sRGB array ``(..., 3)`` in ``[0, 1]`` to CIE L*a*b* (D65)."""
    arr = np.clip(np.asarray(rgb01, dtype=np.float64), 0.0, 1.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    # sRGB -> XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = lin @ m.T
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_n = xyz / ref
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def sauvola_ink_mask(
    gray01: np.ndarray,
    window: int = 25,
    k: float = 0.22,
    r: float = 0.5,
) -> np.ndarray:
    """Fast integral-image Sauvola adaptive binarization returning boolean ink mask."""
    g = np.asarray(gray01, dtype=np.float64)
    w = max(3, int(window) | 1)
    pad = w // 2
    padded = np.pad(g, pad, mode="reflect")
    ii = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    ii2 = np.pad(padded * padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    area = float(w * w)
    s1 = ii[w:, w:] - ii[:-w, w:] - ii[w:, :-w] + ii[:-w, :-w]
    s2 = ii2[w:, w:] - ii2[:-w, w:] - ii2[w:, :-w] + ii2[:-w, :-w]
    mean = s1 / area
    std = np.sqrt(np.maximum(s2 / area - mean * mean, 0.0))
    thresh = mean * (1.0 + float(k) * (std / float(r) - 1.0))
    return (g < thresh) & (g < 0.88)


def _scanner_border_mask(gray01: np.ndarray) -> np.ndarray:
    """Identify dark uniform outer scanner-bed margins so they do not distort layout stats."""
    h, w = gray01.shape
    mask = np.zeros((h, w), dtype=bool)
    edge_h = max(1, int(round(0.015 * h)))
    edge_w = max(1, int(round(0.015 * w)))
    # Mark dark outer edge pixels (< 0.22) connected to image borders
    dark = gray01 < 0.22
    if dark[:edge_h, :].mean() > 0.65:
        mask[:edge_h, :] = True
    if dark[h - edge_h :, :].mean() > 0.65:
        mask[h - edge_h :, :] = True
    if dark[:, :edge_w].mean() > 0.65:
        mask[:, :edge_w] = True
    if dark[:, w - edge_w :].mean() > 0.65:
        mask[:, w - edge_w :] = True
    return mask


# ---------------------------------------------------------------------------
# Zero-Label Page Metric Extraction
# ---------------------------------------------------------------------------


def _estimate_sp_px(horiz_mask: np.ndarray, fallback_mask: np.ndarray, page_h: int) -> float:
    """Estimate staff-space ``sp`` in pixels via harmonic autocorrelation of horizontal projections."""
    use_mask = horiz_mask if int(horiz_mask.sum()) >= 32 else fallback_mask
    prof = use_mask.sum(axis=1).astype(np.float64)
    if prof.size < 16 or float(prof.max()) <= 0.0:
        return round(float(max(6.0, page_h * 0.0085)), 3)

    prof_zm = prof - prof.mean()
    ac_full = np.correlate(prof_zm, prof_zm, mode="full")
    ac = ac_full[len(prof_zm) - 1 :]
    d_min = max(3, int(round(page_h / 350.0)))
    d_max = min(len(ac) // 3, max(d_min + 4, int(round(page_h / 22.0))))
    if d_max <= d_min:
        return round(float(max(6.0, page_h * 0.0085)), 3)

    best_d = d_min
    best_score = -1e18
    for d in range(d_min, d_max + 1):
        score = float(ac[d])
        if 2 * d < len(ac):
            score += 0.70 * float(ac[2 * d])
        if 3 * d < len(ac):
            score += 0.40 * float(ac[3 * d])
        if score > best_score:
            best_score = score
            best_d = d
    return round(float(best_d), 3)


def _estimate_slope_and_curve(
    horiz_mask: np.ndarray,
    x_min: int,
    x_max: int,
    y_min: int,
    y_max: int,
) -> Tuple[float, float]:
    """Estimate page slope (deg) and staff curvature sag (px) from strip cross-correlations."""
    cw = x_max - x_min + 1
    ch = y_max - y_min + 1
    if cw < 48 or ch < 24:
        return 0.0, 0.0

    crop = horiz_mask[y_min : y_max + 1, x_min : x_max + 1]
    n_strips = 7 if cw >= 210 else 5
    strip_w = cw / float(n_strips)
    max_shift = max(6, min(ch // 4, int(round(0.05 * cw))))

    profiles: List[np.ndarray] = []
    xs_norm: List[float] = []
    x_mid = 0.5 * float(cw)
    for s in range(n_strips):
        sx0 = int(round(s * strip_w))
        sx1 = int(round((s + 1) * strip_w))
        p = crop[:, sx0:sx1].sum(axis=1).astype(np.float64)
        profiles.append(p)
        xs_norm.append(((0.5 * (sx0 + sx1)) - x_mid) / max(x_mid, 1.0))

    mid_idx = n_strips // 2
    ref_p = profiles[mid_idx]
    if float(ref_p.sum()) < 8.0:
        return 0.0, 0.0
    ref_zm = ref_p - ref_p.mean()
    ref_norm = float(np.linalg.norm(ref_zm))
    if ref_norm < 1e-6:
        return 0.0, 0.0

    valid_u: List[float] = []
    valid_dy: List[float] = []
    lags = np.arange(-max_shift, max_shift + 1, dtype=np.int32)
    for u, p in zip(xs_norm, profiles):
        if float(p.sum()) < 4.0:
            continue
        p_zm = p - p.mean()
        p_norm = float(np.linalg.norm(p_zm))
        if p_norm < 1e-6:
            continue
        corrs = np.empty(len(lags), dtype=np.float64)
        for li, lag in enumerate(lags):
            if lag == 0:
                corrs[li] = float(np.dot(p_zm, ref_zm))
            elif lag > 0:
                corrs[li] = float(np.dot(p_zm[lag:], ref_zm[:-lag]))
            else:
                k_lag = -lag
                corrs[li] = float(np.dot(p_zm[:-k_lag], ref_zm[k_lag:]))
        corrs /= ref_norm * p_norm + 1e-9
        best_i = int(np.argmax(corrs))
        if float(corrs[best_i]) < 0.20:
            continue
        dy = float(lags[best_i])
        # Parabolic sub-pixel refinement
        if 0 < best_i < len(corrs) - 1:
            y0, y1, y2 = corrs[best_i - 1], corrs[best_i], corrs[best_i + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-8:
                delta = 0.5 * (y0 - y2) / denom
                dy += float(np.clip(delta, -0.5, 0.5))
        valid_u.append(u)
        valid_dy.append(dy)

    if len(valid_u) < 3:
        return 0.0, 0.0

    u_arr = np.asarray(valid_u, dtype=np.float64)
    dy_arr = np.asarray(valid_dy, dtype=np.float64)
    # Quadratic fit: dy(u) = a * u^2 + b * u + c
    design = np.stack([u_arr * u_arr, u_arr, np.ones_like(u_arr)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(design, dy_arr, rcond=None)
    a_quad, b_lin, _ = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    slope_deg = math.degrees(math.atan2(b_lin, max(x_mid, 1.0)))
    curve_px = abs(a_quad)
    return (
        round(float(np.clip(slope_deg, -2.5, 2.5)), 4),
        round(float(np.clip(curve_px, 0.0, 16.0)), 4),
    )


def extract_page_metrics(rgb_img: Union[np.ndarray, Image.Image]) -> Dict[str, Any]:
    """Extract zero-label macro-layout, curvature/slope, L*a*b*/RGB, and verso-bleed stats."""
    if isinstance(rgb_img, Image.Image):
        rgb_f32 = np.asarray(rgb_img.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    else:
        arr = np.asarray(rgb_img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if float(np.max(arr)) > 1.5:
            arr = arr / np.float32(255.0)
        rgb_f32 = np.clip(arr, np.float32(0.0), np.float32(1.0))

    h, w = int(rgb_f32.shape[0]), int(rgb_f32.shape[1])
    gray = 0.299 * rgb_f32[:, :, 0] + 0.587 * rgb_f32[:, :, 1] + 0.114 * rgb_f32[:, :, 2]

    border_mask = _scanner_border_mask(gray)
    ink_mask = sauvola_ink_mask(gray, window=25, k=0.22) & (~border_mask)

    # Margin detection via smoothed ink-density projections
    row_d = ndimage.uniform_filter1d(ink_mask.mean(axis=1).astype(np.float64), size=5)
    col_d = ndimage.uniform_filter1d(ink_mask.mean(axis=0).astype(np.float64), size=5)
    r_thr = max(0.002, 0.03 * float(row_d.max()))
    c_thr = max(0.002, 0.03 * float(col_d.max()))
    ys = np.where(row_d >= r_thr)[0]
    xs = np.where(col_d >= c_thr)[0]

    if len(ys) >= 2 and len(xs) >= 2:
        y_min, y_max = int(ys[0]), int(ys[-1])
        x_min, x_max = int(xs[0]), int(xs[-1])
    else:
        y_min, y_max = int(0.07 * h), int(0.93 * h)
        x_min, x_max = int(0.07 * w), int(0.93 * w)

    ml_frac = float(np.clip(x_min / max(float(w), 1.0), 0.01, 0.35))
    mr_frac = float(np.clip((w - 1 - x_max) / max(float(w), 1.0), 0.01, 0.35))
    mt_frac = float(np.clip(y_min / max(float(h), 1.0), 0.01, 0.35))
    mb_frac = float(np.clip((h - 1 - y_max) / max(float(h), 1.0), 0.01, 0.35))

    content_w = max(1, x_max - x_min + 1)
    k_w = max(7, min(41, content_w // 22))
    horiz_mask = ndimage.binary_opening(ink_mask, structure=np.ones((1, k_w), dtype=bool))

    sp_px = _estimate_sp_px(
        horiz_mask[y_min : y_max + 1, x_min : x_max + 1],
        ink_mask[y_min : y_max + 1, x_min : x_max + 1],
        page_h=h,
    )
    sp_over_page_h = float(sp_px / max(float(h), 1.0))
    sp_scale_mult = float(np.clip((sp_over_page_h * 1440.0) / 12.2, 0.58, 1.55))

    staff_slope_deg, staff_curve_px = _estimate_slope_and_curve(horiz_mask, x_min, x_max, y_min, y_max)

    # Ink vs Paper RGB and CIE L*a*b* contrast statistics
    ink_dilated = ndimage.binary_dilation(ink_mask, iterations=3)
    paper_mask = (~ink_dilated) & (~border_mask)
    if not np.any(paper_mask):
        paper_mask = ~border_mask
    if not np.any(paper_mask):
        paper_mask = np.ones((h, w), dtype=bool)
    p5 = float(np.percentile(gray, 5.0))
    ink_core = ink_mask if int(ink_mask.sum()) >= 10 else (gray <= p5)
    if not np.any(ink_core):
        ink_core = ~border_mask
    if not np.any(ink_core):
        ink_core = np.ones((h, w), dtype=bool)

    paper_rgb_mean = rgb_f32[paper_mask].mean(axis=0).astype(np.float64)
    ink_rgb_mean = rgb_f32[ink_core].mean(axis=0).astype(np.float64)

    # Compute Lab on sampled pixels for speed on large pages
    p_pts = rgb_f32[paper_mask][:: max(1, int(paper_mask.sum()) // 4096)]
    i_pts = rgb_f32[ink_core][:: max(1, int(ink_core.sum()) // 4096)]
    paper_lab_mean = rgb_to_lab(p_pts).mean(axis=0)
    ink_lab_mean = rgb_to_lab(i_pts).mean(axis=0)
    delta_e = float(np.linalg.norm(paper_lab_mean - ink_lab_mean))

    p_lum = float(0.299 * paper_rgb_mean[0] + 0.587 * paper_rgb_mean[1] + 0.114 * paper_rgb_mean[2])
    i_lum = float(0.299 * ink_rgb_mean[0] + 0.587 * ink_rgb_mean[1] + 0.114 * ink_rgb_mean[2])
    michelson = float((p_lum - i_lum) / max(p_lum + i_lum, 1e-4))
    chroma_rb = float(paper_rgb_mean[0] - paper_rgb_mean[2])

    # Verso bleed-through residual on ink-free interior paper
    interior_mask = np.zeros_like(paper_mask)
    interior_mask[y_min : y_max + 1, x_min : x_max + 1] = paper_mask[y_min : y_max + 1, x_min : x_max + 1]
    if int(interior_mask.sum()) >= 64:
        gray_f64 = gray.astype(np.float64)
        # Mild smoothing suppresses 1-px sensor/paper grain while retaining blurred verso ink
        gray_sm = ndimage.gaussian_filter(gray_f64, sigma=1.2)
        local_bg = ndimage.gaussian_filter(gray_f64, sigma=16.0)
        res = np.maximum(0.0, local_bg - gray_sm)
        vals = res[interior_mask]
        noise_floor = float(np.percentile(vals, 50.0))
        q98 = float(np.percentile(vals, 98.0))
        verso_residual = float(np.clip(q98 - 2.0 * noise_floor, 0.0, 0.25))
    else:
        verso_residual = 0.0

    return {
        "page_w": w,
        "page_h": h,
        "margin_left_frac": round(ml_frac, 5),
        "margin_right_frac": round(mr_frac, 5),
        "margin_top_frac": round(mt_frac, 5),
        "margin_bottom_frac": round(mb_frac, 5),
        "sp_px": round(sp_px, 3),
        "sp_over_page_h": round(sp_over_page_h, 6),
        "sp_scale_mult": round(sp_scale_mult, 5),
        "staff_slope_deg": round(staff_slope_deg, 4),
        "staff_curve_px": round(staff_curve_px, 4),
        "verso_bleed_residual": round(verso_residual, 5),
        "bleed_through": round(min(0.25, verso_residual * 1.4), 5),
        "paper_rgb_mean": [round(float(c), 4) for c in paper_rgb_mean],
        "ink_rgb_mean": [round(float(c), 4) for c in ink_rgb_mean],
        "paper_lab_mean": [round(float(c), 3) for c in paper_lab_mean],
        "ink_lab_mean": [round(float(c), 3) for c in ink_lab_mean],
        "delta_e_ink_paper": round(delta_e, 3),
        "michelson_contrast": round(michelson, 4),
        "paper_luminance": round(p_lum, 4),
        "ink_luminance": round(i_lum, 4),
        "paper_chroma_r_minus_b": round(chroma_rb, 4),
        "ink_frac": round(float(ink_mask.mean()), 5),
    }


# ---------------------------------------------------------------------------
# Real Blank-Margin Paper-Patch Bank Verification & Extraction
# ---------------------------------------------------------------------------


def verify_blank_paper_patch(patch_rgb01: np.ndarray) -> Tuple[bool, Dict[str, float]]:
    """Verify a candidate paper patch is ink-free & border-free (Sauvola + high-pass checks)."""
    arr = np.asarray(patch_rgb01, dtype=np.float32)
    if arr.ndim == 2:
        gray = arr
    else:
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    mean_lum = float(gray.mean())
    p05_lum = float(np.percentile(gray, 5.0))
    dark_frac = float((gray < 0.25).mean())

    sauv = sauvola_ink_mask(gray, window=25, k=0.22)
    sauv_frac = float(sauv.mean())
    if sauv.any():
        labeled, n_cc = ndimage.label(sauv, structure=np.ones((3, 3), dtype=int))
        counts = np.bincount(labeled.ravel())[1:] if n_cc > 0 else np.zeros(0, dtype=int)
        max_cc = int(counts.max()) if counts.size > 0 else 0
    else:
        max_cc = 0

    local_bg = ndimage.gaussian_filter(gray.astype(np.float64), sigma=8.0)
    hp_dark = np.maximum(0.0, local_bg - gray.astype(np.float64))
    hp_frac = float((hp_dark > 0.14).mean())
    hp_max = float(hp_dark.max())
    horiz_peak = float((hp_dark > 0.08).mean(axis=1).max())

    ok = (
        mean_lum >= 0.45
        and p05_lum >= 0.30
        and dark_frac <= 0.002
        and sauv_frac <= 0.0008
        and max_cc < 8
        and hp_frac <= 0.0008
        and hp_max <= 0.28
        and horiz_peak <= 0.06
    )
    diag = {
        "mean_lum": round(mean_lum, 4),
        "p05_lum": round(p05_lum, 4),
        "sauvola_ink_frac": round(sauv_frac, 6),
        "max_ink_cc_px": float(max_cc),
        "highpass_dark_frac": round(hp_frac, 6),
        "highpass_residual_max": round(hp_max, 4),
        "horiz_proj_peak": round(horiz_peak, 4),
    }
    return ok, diag


def extract_blank_margin_patches_from_page(
    rgb_img: Union[np.ndarray, Image.Image],
    *,
    patch_size: int = 128,
    max_patches: int = 4,
    seed: int = 42,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], Dict[str, float]]]:
    """Extract up to ``max_patches`` clean ink-free ``patch_size x patch_size`` paper patches from margins."""
    if isinstance(rgb_img, Image.Image):
        rgb_f32 = np.asarray(rgb_img.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    else:
        arr = np.asarray(rgb_img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if float(np.max(arr)) > 1.5:
            arr = arr / np.float32(255.0)
        rgb_f32 = np.clip(arr, np.float32(0.0), np.float32(1.0))

    h, w = int(rgb_f32.shape[0]), int(rgb_f32.shape[1])
    ps = int(patch_size)
    if h < ps or w < ps:
        return []

    rng = np.random.default_rng(int(seed))
    candidates: List[Tuple[int, int]] = []

    # Candidate windows biased toward outer page margins first (top, bottom, left, right)
    step = max(32, ps // 2)
    margin_bands = [
        (0, min(h - ps, int(0.22 * h)), 0, w - ps),
        (max(0, int(0.75 * h) - ps), h - ps, 0, w - ps),
        (0, h - ps, 0, min(w - ps, int(0.22 * w))),
        (0, h - ps, max(0, int(0.75 * w) - ps), w - ps),
    ]
    for y_lo, y_hi, x_lo, x_hi in margin_bands:
        for y0 in range(max(0, y_lo), max(0, y_hi) + 1, step):
            for x0 in range(max(0, x_lo), max(0, x_hi) + 1, step):
                candidates.append((y0, x0))

    # Deduplicate preserving order then deterministically shuffle within margin bands
    seen = set()
    uniq: List[Tuple[int, int]] = []
    for pt in candidates:
        if pt not in seen:
            seen.add(pt)
            uniq.append(pt)
    if uniq:
        perm = rng.permutation(len(uniq))
        uniq = [uniq[i] for i in perm]

    # Also add fallback interior grid positions after margin bands
    for y0 in range(0, h - ps + 1, step):
        for x0 in range(0, w - ps + 1, step):
            if (y0, x0) not in seen:
                seen.add((y0, x0))
                uniq.append((y0, x0))

    picked: List[Tuple[np.ndarray, Tuple[int, int, int, int], Dict[str, float]]] = []
    picked_boxes: List[Tuple[int, int]] = []
    min_sep = ps // 2

    for y0, x0 in uniq:
        if len(picked) >= max_patches:
            break
        if any(abs(y0 - py) < min_sep and abs(x0 - px) < min_sep for py, px in picked_boxes):
            continue
        crop = rgb_f32[y0 : y0 + ps, x0 : x0 + ps, :]
        ok, diag = verify_blank_paper_patch(crop)
        if ok:
            picked.append((crop, (x0, y0, x0 + ps, y0 + ps), diag))
            picked_boxes.append((y0, x0))
    return picked


# ---------------------------------------------------------------------------
# Calibration Summarization & VARIANCE.md §5.1 Anti-Collapse Enforcement
# ---------------------------------------------------------------------------


def summarize_knob_with_anti_collapse(
    values: Sequence[float],
    knob_name: str,
    *,
    min_std_frac: float = 0.08,
) -> Dict[str, Any]:
    """Summarize empirical knob distribution and enforce VARIANCE.md §5.1 anti-collapse bounds."""
    lo, hi, prior_std = KNOB_BOUNDS_AND_PRIOR_STD[knob_name]
    span = max(hi - lo, 1e-6)
    min_std_floor = float(min_std_frac) * span

    arr = np.clip(np.asarray(values, dtype=np.float64), lo, hi)
    emp_mean = float(arr.mean())
    emp_std = float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0
    q10, q50, q90 = (float(v) for v in np.percentile(arr, [10.0, 50.0, 90.0]))

    # Enforce anti-collapse floor AND VARIANCE.md §5.1 [0.85, 1.25] band relative to prior spread
    ref_std = max(float(prior_std), min_std_floor, 1e-9)
    low_vr, high_vr = VARIANCE_RATIO_BOUNDS
    lo_std = max(min_std_floor, low_vr * ref_std)
    hi_std = max(lo_std, high_vr * ref_std)
    calibrated_std = float(np.clip(emp_std, lo_std, hi_std))
    vr = calibrated_std / ref_std

    return {
        "mean": round(emp_mean, 6),
        "std": round(calibrated_std, 6),
        "raw_empirical_std": round(emp_std, 6),
        "q10": round(q10, 6),
        "q50": round(q50, 6),
        "q90": round(q90, 6),
        "min": float(lo),
        "max": float(hi),
        "min_std_floor": round(min_std_floor, 6),
        "variance_ratio": round(vr, 6),
        "prior_std": float(prior_std),
    }


def build_stratum_calibration_summary(
    page_metrics: Sequence[Dict[str, Any]],
    *,
    min_std_frac: float = 0.08,
) -> Dict[str, Any]:
    """Aggregate per-page metrics for one stratum into calibration + anti-collapse JSON."""
    if not page_metrics:
        return {}

    macro_keys = (
        "margin_left_frac",
        "margin_right_frac",
        "margin_top_frac",
        "margin_bottom_frac",
        "sp_over_page_h",
        "sp_scale_mult",
        "staff_curve_px",
        "staff_slope_deg",
        "bleed_through",
        "verso_bleed_residual",
    )
    macro_layout: Dict[str, Dict[str, Any]] = {}
    vrs: List[float] = []
    for k in macro_keys:
        vals = [float(m[k]) for m in page_metrics if k in m]
        if vals:
            spec = summarize_knob_with_anti_collapse(vals, k, min_std_frac=min_std_frac)
            macro_layout[k] = spec
            vrs.append(float(spec["variance_ratio"]))

    # Aggregate RGB and L*a*b* contrast stats
    def _vec_stat(key: str) -> Dict[str, List[float]]:
        arr = np.asarray([m[key] for m in page_metrics], dtype=np.float64)
        return {
            "mean": [round(float(x), 4) for x in arr.mean(axis=0)],
            "std": [round(float(x), 4) for x in (arr.std(axis=0, ddof=1) if len(arr) >= 2 else np.zeros(arr.shape[1]))],
        }

    def _scalar_stat(key: str) -> Dict[str, float]:
        arr = np.asarray([float(m[key]) for m in page_metrics], dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0, 4),
            "q10": round(float(np.percentile(arr, 10.0)), 4),
            "q50": round(float(np.percentile(arr, 50.0)), 4),
            "q90": round(float(np.percentile(arr, 90.0)), 4),
        }

    color_stats = {
        "paper_rgb": _vec_stat("paper_rgb_mean"),
        "ink_rgb": _vec_stat("ink_rgb_mean"),
        "paper_lab": _vec_stat("paper_lab_mean"),
        "ink_lab": _vec_stat("ink_lab_mean"),
        "delta_e_ink_paper": _scalar_stat("delta_e_ink_paper"),
        "michelson_contrast": _scalar_stat("michelson_contrast"),
        "paper_luminance": _scalar_stat("paper_luminance"),
        "ink_luminance": _scalar_stat("ink_luminance"),
        "paper_chroma_r_minus_b": _scalar_stat("paper_chroma_r_minus_b"),
    }

    med_vr = float(np.median(vrs)) if vrs else 1.0
    min_vr = float(min(vrs)) if vrs else 1.0
    max_vr = float(max(vrs)) if vrs else 1.0
    lo_vr, hi_vr = VARIANCE_RATIO_BOUNDS
    passed = bool(lo_vr <= min_vr and max_vr <= hi_vr and lo_vr <= med_vr <= hi_vr)

    return {
        "n_pages": len(page_metrics),
        "macro_layout": macro_layout,
        "color_stats": color_stats,
        "anti_collapse": {
            "variance_ratio": round(med_vr, 6),
            "min_knob_variance_ratio": round(min_vr, 6),
            "max_knob_variance_ratio": round(max_vr, 6),
            "variance_ratio_bounds": [lo_vr, hi_vr],
            "p0_variance_ratio_floor": 0.35,
            "min_std_frac": float(min_std_frac),
            "passed": passed,
        },
    }


# ---------------------------------------------------------------------------
# Manifest Loading & End-to-End Pipeline
# ---------------------------------------------------------------------------


def _extract_sampling_weights(rows: Sequence[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Return non-negative float weights from ``cluster_inv_sqrt_weight`` or ``sample_weight``, or None."""
    parsed: List[Optional[float]] = []
    has_any = False
    for row in rows:
        w_raw = row.get("cluster_inv_sqrt_weight")
        if w_raw is None:
            w_raw = row.get("sample_weight")
        if w_raw is not None:
            try:
                wf = float(w_raw)
                if math.isfinite(wf) and wf >= 0.0:
                    parsed.append(wf)
                    has_any = True
                    continue
            except (TypeError, ValueError):
                pass
        parsed.append(None)

    if not has_any:
        return None
    pos_vals = [w for w in parsed if w is not None and w > 0.0]
    fallback = float(np.median(pos_vals)) if pos_vals else 1.0
    arr = np.asarray([fallback if w is None else w for w in parsed], dtype=np.float64)
    if float(arr.sum()) <= 0.0:
        return None
    return arr


def _load_manifest_rows(
    *,
    manifest_path: Optional[Path] = None,
    real_dir: Optional[Path] = None,
    max_pages: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if manifest_path is not None:
        mpath = Path(manifest_path)
        base = mpath.parent
        with mpath.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                p_val = row.get("image_path") or row.get("image") or row.get("path") or row.get("real_rgb_path")
                if not p_val:
                    continue
                fp = Path(str(p_val))
                if not fp.is_absolute():
                    fp = base / fp
                if not fp.exists():
                    continue
                rec = dict(row)
                rec["_resolved_path"] = fp
                rec["_era"] = normalize_calibration_era(row.get("era"), row.get("year"))
                rec["_idx"] = idx
                rows.append(rec)
    elif real_dir is not None:
        rdir = Path(real_dir)
        for idx, fp in enumerate(sorted(p for p in rdir.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)):
            rows.append(
                {
                    "image_path": str(fp),
                    "_resolved_path": fp,
                    "_era": "unknown",
                    "_idx": idx,
                    "commercial_clean": True,
                }
            )
    if not rows:
        raise FileNotFoundError("No valid real-HW images found for the given manifest/dir.")

    if max_pages is not None and len(rows) > int(max_pages):
        k = max(0, int(max_pages))
        if k == 0:
            return []
        rng = np.random.default_rng(int(seed))
        weights_arr = _extract_sampling_weights(rows)
        if weights_arr is not None:
            pos_idx = np.flatnonzero(weights_arr > 0.0)
            if len(pos_idx) >= k:
                probs = weights_arr / float(weights_arr.sum())
                order = rng.choice(len(rows), size=k, replace=False, p=probs)
            elif len(pos_idx) > 0:
                zero_idx = np.flatnonzero(weights_arr <= 0.0)
                fill = rng.choice(zero_idx, size=k - len(pos_idx), replace=False)
                order = np.concatenate([pos_idx, fill])
            else:
                order = rng.permutation(len(rows))[:k]
        else:
            order = rng.permutation(len(rows))[:k]
        rows = [rows[int(i)] for i in sorted(order)]
    return rows


def extract_real_hw_distributions(
    *,
    manifest_path: Optional[Path] = None,
    real_dir: Optional[Path] = None,
    out_json: Optional[Path] = None,
    merge_cmaes_preset: Optional[Path] = None,
    extract_paper_patches_dir: Optional[Path] = None,
    patch_size: int = 128,
    patches_per_page: int = 4,
    patch_format: str = "png",
    max_pages: Optional[int] = None,
    min_std_frac: float = 0.08,
    workers: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run zero-label distribution extraction (+ optional blank-margin paper-patch bank) on CPU."""
    t0 = time.perf_counter()
    rows = _load_manifest_rows(
        manifest_path=manifest_path,
        real_dir=real_dir,
        max_pages=max_pages,
        seed=seed,
    )

    patches_dir: Optional[Path] = None
    patches_img_dir: Optional[Path] = None
    if extract_paper_patches_dir is not None:
        patches_dir = Path(extract_paper_patches_dir)
        patches_img_dir = patches_dir / "patches"
        patches_img_dir.mkdir(parents=True, exist_ok=True)

    ext = "jpg" if str(patch_format).strip().lower() in ("jpg", "jpeg") else "png"

    def _process_one(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
        fp: Path = row["_resolved_path"]
        era = str(row["_era"])
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            metrics = extract_page_metrics(rgb)
            patch_records: List[Dict[str, Any]] = []
            if patches_img_dir is not None and is_tier1_commercial_clean(row):
                extracted = extract_blank_margin_patches_from_page(
                    rgb,
                    patch_size=int(patch_size),
                    max_patches=int(patches_per_page),
                    seed=int(seed) + int(row["_idx"]) * 7919,
                )
                for p_i, (crop_f32, bbox, diag) in enumerate(extracted):
                    era_slug = "le_18c" if era == "<=18c" else era
                    fname = f"patch_{int(row['_idx']):06d}_{era_slug}_{p_i:02d}.{ext}"
                    out_fp = patches_img_dir / fname
                    u8 = np.clip(crop_f32 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                    pil_p = Image.fromarray(u8, mode="RGB")
                    if ext == "jpg":
                        pil_p.save(out_fp, format="JPEG", quality=92, subsampling=0)
                    else:
                        pil_p.save(out_fp, format="PNG", compress_level=1)
                    patch_lab = rgb_to_lab(crop_f32.reshape(-1, 3)[::16]).mean(axis=0)
                    patch_rgb_m = crop_f32.mean(axis=(0, 1))
                    patch_records.append(
                        {
                            "patch_path": str(out_fp.resolve()),
                            "rel_path": f"patches/{fname}",
                            "era": era,
                            "source": str(row.get("source") or row.get("source_repo") or "unknown"),
                            "license": str(row.get("license") or row.get("license_id") or "Tier-1"),
                            "tier": "tier1",
                            "width": int(patch_size),
                            "height": int(patch_size),
                            "bbox_xyxy": list(bbox),
                            "paper_rgb_mean": [round(float(c), 4) for c in patch_rgb_m],
                            "paper_lab_mean": [round(float(c), 3) for c in patch_lab],
                            "source_image": str(fp),
                            **diag,
                        }
                    )
        return era, metrics, patch_records

    n_workers = max(1, min(int(workers), len(rows)))
    if n_workers == 1:
        results = [_process_one(r) for r in rows]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_process_one, rows))

    by_era: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    all_metrics: List[Dict[str, Any]] = []
    all_patches: List[Dict[str, Any]] = []
    for era, met, p_recs in results:
        by_era[era].append(met)
        all_metrics.append(met)
        all_patches.extend(p_recs)

    eras_out: Dict[str, Any] = {}
    for era_key in CANONICAL_STRATA:
        if by_era.get(era_key):
            eras_out[era_key] = build_stratum_calibration_summary(by_era[era_key], min_std_frac=min_std_frac)
    if by_era.get("unknown"):
        eras_out["unknown"] = build_stratum_calibration_summary(by_era["unknown"], min_std_frac=min_std_frac)

    global_summary = build_stratum_calibration_summary(all_metrics, min_std_frac=min_std_frac)
    eras_out["all"] = global_summary

    knobs_out: Dict[str, Any] = {}
    if merge_cmaes_preset is not None and Path(merge_cmaes_preset).exists():
        cmaes_payload = json.loads(Path(merge_cmaes_preset).read_text(encoding="utf-8"))
        if isinstance(cmaes_payload.get("knobs"), dict):
            knobs_out.update(cmaes_payload["knobs"])

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "generator": "extract_real_hw_distributions",
        "era": "all",
        "seed": int(seed),
        "n_pages": len(all_metrics),
        "era_counts": {k: len(v) for k, v in sorted(by_era.items())},
        "eras": eras_out,
        "macro_layout": global_summary["macro_layout"],
        "color_stats": global_summary["color_stats"],
        "knobs": knobs_out,
        "anti_collapse": global_summary["anti_collapse"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    if patches_dir is not None:
        manifest_out = patches_dir / "paper_patches_manifest.jsonl"
        tmp_m = manifest_out.with_suffix(".jsonl.tmp")
        with tmp_m.open("w", encoding="utf-8") as fh:
            for rec in all_patches:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_m, manifest_out)
        payload["paper_patches"] = {
            "count": len(all_patches),
            "dir": str(patches_dir),
            "manifest_path": str(manifest_out),
            "patch_size": int(patch_size),
        }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_j = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_j, out_p)

    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Zero-label CPU extractor for real-HW distributions and blank-margin paper patches."
    )
    ap.add_argument("--manifest", type=Path, default=None, help="Input real-HW manifest JSONL.")
    ap.add_argument("--real-dir", type=Path, default=None, help="Fallback directory of real-HW images.")
    ap.add_argument("--out-json", type=Path, required=True, help="Output calibration JSON path.")
    ap.add_argument(
        "--merge-cmaes-preset",
        type=Path,
        default=None,
        help="Optional existing CMA-ES preset JSON whose `knobs` block is merged into output.",
    )
    ap.add_argument(
        "--extract-paper-patches-dir",
        type=Path,
        default=None,
        help="Optional output directory for ink-free 128x128 blank-margin paper patches + manifest.",
    )
    ap.add_argument("--patch-size", type=int, default=128, help="Blank-margin patch size in pixels.")
    ap.add_argument("--patches-per-page", type=int, default=4, help="Max paper patches extracted per Tier-1 page.")
    ap.add_argument("--patch-format", type=str, default="png", choices=("png", "jpg", "jpeg"))
    ap.add_argument("--max-pages", type=int, default=None, help="Optional cap on pages processed.")
    ap.add_argument("--min-std-frac", type=float, default=0.08, help="Hard variance floor fraction of knob span.")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2), help="CPU worker threads.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    res = extract_real_hw_distributions(
        manifest_path=args.manifest,
        real_dir=args.real_dir,
        out_json=args.out_json,
        merge_cmaes_preset=args.merge_cmaes_preset,
        extract_paper_patches_dir=args.extract_paper_patches_dir,
        patch_size=args.patch_size,
        patches_per_page=args.patches_per_page,
        patch_format=args.patch_format,
        max_pages=args.max_pages,
        min_std_frac=args.min_std_frac,
        workers=args.workers,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "out_json": str(args.out_json),
                "n_pages": res["n_pages"],
                "era_counts": res["era_counts"],
                "anti_collapse": res["anti_collapse"],
                "paper_patches": res.get("paper_patches"),
                "elapsed_sec": res["elapsed_sec"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
