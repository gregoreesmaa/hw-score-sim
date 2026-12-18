r"""Era-Stratified Black-Box CMA-ES Tuner for `hw-score-sim` Macro Knobs (CPU-only).

Optimizes `hw-score-sim`'s continuous geometry, stroke, spacing, and paper
distribution parameters (``mean`` + ``std`` per knob, with an explicit hard
variance floor AND an empirical feature variance-ratio entropy penalty so
diversity can NEVER collapse) against target real-HW crop statistics:

- Multi-scale patch texture (Sobel gradient & Laplacian moments at 1x and 2x scales)
- Stroke-weight IQR (foreground Euclidean distance transform stroke widths)
- 2D FFT radial power spectrum (LF / MF / HF bands + HF/MF ratio)
- Ink-density & intensity histogram (global + local block ink density + 8-bin hist)

Objective: unbiased multi-bandwidth RBF MMD^2 (plus polynomial KID & Patch-16
linear classifier ROC-AUC logged before and after optimization), all in pure
CPU NumPy / SciPy / scikit-learn.

Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``).

Usage:
    python scripts/cmaes_tune_hwsim.py \
        --real-manifest D:\tmp\invbin_pairs_1k\manifest.jsonl \
        --era all \
        --iterations 25 \
        --pop-size 10 \
        --samples-per-eval 6 \
        --out-preset D:\tmp\hwsim_calibrated_preset.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Hard CPU-only guard
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hw_score_sim.ml_export import render_sample
from hw_score_sim.styles import _NUMERIC_CLAMP_BOUNDS, sample_random_scribe

try:
    from examples._sample_score import SAMPLE_SCORE_MUSICXML
except Exception:  # pragma: no cover
    SAMPLE_SCORE_MUSICXML = None


# 12 core continuous macro knobs governing stroke physics, spacing, and paper texture.
DEFAULT_MACRO_KNOBS: Tuple[str, ...] = (
    "stroke_scale",
    "nib_min_ratio",
    "wobble_px",
    "tremor_px",
    "ink_dropout",
    "grain_strength",
    "ink_var",
    "ink_pooling",
    "ink_feather",
    "spacing_jitter",
    "staff_line_width_ratio",
    "paper_grain",
)

# Default initial (mean, std) priors in physical parameter units.
DEFAULT_KNOB_PRIORS: Dict[str, Tuple[float, float]] = {
    "stroke_scale": (1.05, 0.25),
    "nib_min_ratio": (0.45, 0.20),
    "wobble_px": (1.10, 0.55),
    "tremor_px": (0.35, 0.28),
    "ink_dropout": (0.12, 0.08),
    "grain_strength": (0.18, 0.12),
    "ink_var": (0.20, 0.10),
    "ink_pooling": (0.24, 0.14),
    "ink_feather": (0.18, 0.14),
    "spacing_jitter": (0.18, 0.07),
    "staff_line_width_ratio": (0.085, 0.022),
    "paper_grain": (0.08, 0.045),
}


# ---------------------------------------------------------------------------
# Pure-CPU Crop Feature Extraction (Texture, Stroke-Weight IQR, FFT, Ink Hist)
# ---------------------------------------------------------------------------


def _normalize_gray01(gray01: np.ndarray) -> np.ndarray:
    p1 = float(np.percentile(gray01, 1.0))
    p92 = float(np.percentile(gray01, 92.0))
    denom = max(p92 - p1, 1e-3)
    return np.clip((gray01 - p1) / denom, 0.0, 1.0).astype(np.float32)


def _sauvola_binary_ink(gn: np.ndarray, window: int = 25, k: float = 0.22, r: float = 0.5) -> np.ndarray:
    w = int(window) | 1
    pad = w // 2
    padded = np.pad(gn.astype(np.float64), pad, mode="reflect")
    ii = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    ii2 = np.pad(padded * padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    area = float(w * w)
    s1 = ii[w:, w:] - ii[:-w, w:] - ii[w:, :-w] + ii[:-w, :-w]
    s2 = ii2[w:, w:] - ii2[:-w, w:] - ii2[w:, :-w] + ii2[:-w, :-w]
    mean = s1 / area
    std = np.sqrt(np.maximum(s2 / area - mean * mean, 0.0))
    thresh = mean * (1.0 + float(k) * (std / float(r) - 1.0))
    return (gn < thresh) & (gn < 0.88)


def _grad_lap_moments(img: np.ndarray) -> List[float]:
    gx = ndimage.sobel(img, axis=1, mode="reflect")
    gy = ndimage.sobel(img, axis=0, mode="reflect")
    gmag = np.sqrt(gx * gx + gy * gy + 1e-12)
    lap = np.abs(ndimage.laplace(img, mode="reflect"))
    return [
        float(gmag.mean()),
        float(gmag.std()),
        float(np.percentile(gmag, 90.0)),
        float(lap.mean()),
        float(lap.std()),
        float(np.percentile(lap, 90.0)),
    ]


def extract_crop_features(gray01: np.ndarray) -> np.ndarray:
    """Extract a 32-D pure-CPU statistical descriptor from a grayscale [0, 1] crop.

    Groups:
    - Multi-scale patch texture (12D): Sobel grad + Laplacian moments at 1x and 2x
    - Stroke-weight IQR (4D): EDT stroke diameter q25, q50, q75, IQR
    - FFT radial power spectrum (7D): 6 radial log-power bands + HF/MF ratio
    - Ink-density & intensity histogram (9D): global ink frac, block ink mean/std/q90,
      plus 5-bin intensity histogram
    """
    g = np.asarray(gray01, dtype=np.float32)
    if g.ndim == 3:
        g = 0.299 * g[:, :, 0] + 0.587 * g[:, :, 1] + 0.114 * g[:, :, 2]
    if g.max() > 1.5:
        g = g / 255.0
    gn = _normalize_gray01(g)

    feats: List[float] = []

    # 1. Multi-scale texture (1x and 2x downsampled) -> 12D
    feats.extend(_grad_lap_moments(gn))
    h, w = gn.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    gn2 = gn[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
    feats.extend(_grad_lap_moments(gn2))

    # 2. Stroke-weight IQR via Euclidean distance transform -> 4D
    ink = _sauvola_binary_ink(gn, window=25, k=0.22)
    if ink.any():
        dist_in = ndimage.distance_transform_edt(ink)
        # Approximate local stroke width as 2 * distance on interior pixels.
        widths = 2.0 * dist_in[ink]
        q25, q50, q75 = np.percentile(widths, [25.0, 50.0, 75.0])
        iqr = float(q75 - q25)
        feats.extend([float(q25), float(q50), float(q75), iqr])
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    # 3. 2D FFT radial log-power spectrum (LF -> MF -> HF) -> 7D
    gn_zm = gn - float(gn.mean())
    fft2 = np.fft.rfft2(gn_zm, norm="ortho")
    power = np.log1p(fft2.real * fft2.real + fft2.imag * fft2.imag)
    fy = np.fft.fftfreq(gn.shape[0])[:, None]
    fx = np.fft.rfftfreq(gn.shape[1])[None, :]
    rad = np.sqrt(fy * fy + fx * fx)
    edges = np.linspace(0.0, 0.5, 7)
    band_vals: List[float] = []
    for b in range(6):
        mask = (rad >= edges[b]) & (rad < edges[b + 1])
        band_vals.append(float(power[mask].mean()) if mask.any() else 0.0)
    mf_power = 0.5 * (band_vals[2] + band_vals[3]) + 1e-6
    hf_power = 0.5 * (band_vals[4] + band_vals[5])
    feats.extend(band_vals)
    feats.append(float(hf_power / mf_power))

    # 4. Ink-density & intensity histogram -> 9D
    global_ink = float(ink.mean())
    bh = max(1, ink.shape[0] // 4)
    bw = max(1, ink.shape[1] // 4)
    blk_inks = [
        float(ink[iy * bh : (iy + 1) * bh, ix * bw : (ix + 1) * bw].mean())
        for iy in range(4)
        for ix in range(4)
    ]
    feats.extend([
        global_ink,
        float(np.mean(blk_inks)),
        float(np.std(blk_inks)),
        float(np.percentile(blk_inks, 90.0)),
    ])
    hist, _ = np.histogram(gn, bins=5, range=(0.0, 1.0), density=False)
    hist_f = hist.astype(np.float64) / max(float(gn.size), 1.0)
    feats.extend([float(v) for v in hist_f])

    return np.asarray(feats, dtype=np.float64)


# ---------------------------------------------------------------------------
# Distribution Distances (RBF MMD^2, Polynomial KID, Patch-16 Classifier AUC)
# ---------------------------------------------------------------------------


def standardize_features(
    x_sim: np.ndarray,
    x_real: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize sim & real features using real mean and std."""
    mu = x_real.mean(axis=0, keepdims=True)
    sd = x_real.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-5, 1.0, sd)
    return (x_sim - mu) / sd, (x_real - mu) / sd


def compute_rbf_mmd2(
    x_sim: np.ndarray,
    x_real: np.ndarray,
    sigmas: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> float:
    """Multi-bandwidth unbiased RBF MMD^2 (clamped >= 0) on standardized features."""
    xs, xr = standardize_features(x_sim, x_real)
    n, m = len(xs), len(xr)
    if n < 2 or m < 2:
        # Fallback to squared mean difference when batch size is 1.
        return float(np.mean((xs.mean(axis=0) - xr.mean(axis=0)) ** 2))

    d_xx = np.sum((xs[:, None, :] - xs[None, :, :]) ** 2, axis=-1)
    d_yy = np.sum((xr[:, None, :] - xr[None, :, :]) ** 2, axis=-1)
    d_xy = np.sum((xs[:, None, :] - xr[None, :, :]) ** 2, axis=-1)

    dim = float(max(xs.shape[1], 1))
    total = 0.0
    for s in sigmas:
        gamma = 1.0 / (2.0 * float(s) * float(s) * dim)
        k_xx = np.exp(-gamma * d_xx)
        k_yy = np.exp(-gamma * d_yy)
        k_xy = np.exp(-gamma * d_xy)
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        mmd2 = (
            k_xx.sum() / (n * (n - 1))
            + k_yy.sum() / (m * (m - 1))
            - 2.0 * k_xy.mean()
        )
        total += float(mmd2)
    return max(0.0, total / float(len(sigmas)))


def compute_poly_kid(x_sim: np.ndarray, x_real: np.ndarray, degree: int = 3) -> float:
    """Polynomial Kernel Inception Distance (KID) on standardized features."""
    xs, xr = standardize_features(x_sim, x_real)
    n, m = len(xs), len(xr)
    if n < 2 or m < 2:
        return float(np.mean((xs.mean(axis=0) - xr.mean(axis=0)) ** 2))
    d = float(max(xs.shape[1], 1))
    k_xx = ((xs @ xs.T) / d + 1.0) ** degree
    k_yy = ((xr @ xr.T) / d + 1.0) ** degree
    k_xy = ((xs @ xr.T) / d + 1.0) ** degree
    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)
    kid = k_xx.sum() / (n * (n - 1)) + k_yy.sum() / (m * (m - 1)) - 2.0 * k_xy.mean()
    return max(0.0, float(kid))


def compute_variance_ratio(x_sim: np.ndarray, x_real: np.ndarray) -> float:
    """Median ratio of sim feature std to real feature std (VARIANCE.md anti-collapse check)."""
    if len(x_sim) < 2 or len(x_real) < 2:
        return 1.0
    sr = x_real.std(axis=0)
    ss = x_sim.std(axis=0)
    valid = sr > 1e-5
    if not np.any(valid):
        return 1.0
    ratios = ss[valid] / sr[valid]
    return float(np.median(ratios))


def compute_variance_penalty(
    x_sim: np.ndarray,
    x_real: np.ndarray,
    low_floor: float = 0.85,
    high_ceil: float = 1.35,
) -> float:
    """Smooth quadratic penalty when sim feature spread collapses below low_floor."""
    if len(x_sim) < 2 or len(x_real) < 2:
        return 0.0
    sr = x_real.std(axis=0)
    ss = x_sim.std(axis=0)
    valid = sr > 1e-5
    if not np.any(valid):
        return 0.0
    ratios = ss[valid] / sr[valid]
    under = np.maximum(0.0, float(low_floor) - ratios)
    over = np.maximum(0.0, ratios - float(high_ceil))
    return float(np.mean(under * under) + 0.25 * np.mean(over * over))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = ys[order]
    i = 0
    n = len(ys)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    u = float(ranks[yt == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _sample_patch16_vectors(
    crops: Sequence[np.ndarray],
    patches_per_crop: int,
    rng: np.random.Generator,
) -> np.ndarray:
    vecs: List[np.ndarray] = []
    for c in crops:
        gn = _normalize_gray01(c)
        h, w = gn.shape
        if h < 16 or w < 16:
            continue
        found = 0
        for _ in range(patches_per_crop * 10):
            if found >= patches_per_crop:
                break
            y0 = int(rng.integers(0, h - 15))
            x0 = int(rng.integers(0, w - 15))
            p = gn[y0 : y0 + 16, x0 : x0 + 16]
            if float(p.std()) < 0.04:
                continue
            vecs.append(p.ravel().astype(np.float32))
            found += 1
        # Fallback if crop is very sparse.
        if found == 0:
            y0 = max(0, (h - 16) // 2)
            x0 = max(0, (w - 16) // 2)
            vecs.append(gn[y0 : y0 + 16, x0 : x0 + 16].ravel().astype(np.float32))
    if not vecs:
        return np.zeros((0, 256), dtype=np.float32)
    return np.stack(vecs, axis=0)


def compute_patch16_auc(
    sim_crops: Sequence[np.ndarray],
    real_crops: Sequence[np.ndarray],
    *,
    patches_per_crop: int = 16,
    seed: int = 42,
) -> float:
    """Compute 3-fold CV ROC-AUC of a linear Patch-16 (sim vs real) classifier."""
    rng = np.random.default_rng(int(seed))
    x_sim = _sample_patch16_vectors(sim_crops, patches_per_crop, rng)
    x_real = _sample_patch16_vectors(real_crops, patches_per_crop, rng)
    if len(x_sim) < 6 or len(x_real) < 6:
        return 0.5

    x = np.vstack([x_sim, x_real]).astype(np.float64)
    y = np.concatenate([np.ones(len(x_sim), dtype=np.int64), np.zeros(len(x_real), dtype=np.int64)])

    n_splits = min(3, int(min(len(x_sim), len(x_real))))
    if n_splits < 2:
        return 0.5

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in skf.split(x, y):
        mu = x[tr_idx].mean(axis=0, keepdims=True)
        sd = x[tr_idx].std(axis=0, keepdims=True) + 1e-5
        x_tr = (x[tr_idx] - mu) / sd
        x_va = (x[va_idx] - mu) / sd
        clf = LogisticRegression(C=0.25, max_iter=200, random_state=int(seed))
        clf.fit(x_tr, y[tr_idx])
        oof[va_idx] = clf.predict_proba(x_va)[:, 1]
    return round(_roc_auc(y, oof), 6)


# ---------------------------------------------------------------------------
# Knob Distribution Parameterization (Mean + Std with Hard Variance Floor)
# ---------------------------------------------------------------------------


class KnobDistributionCodec:
    """Maps a normalized [0, 1]^(2K) vector <-> physical (mean, std) per knob.

    Enforces a hard variance floor ``std_i >= min_std_frac * (hi_i - lo_i)``
    so CMA-ES can never collapse diversity.
    """

    def __init__(
        self,
        knob_names: Sequence[str] = DEFAULT_MACRO_KNOBS,
        min_std_frac: float = 0.08,
        max_std_frac: float = 0.35,
    ) -> None:
        self.knob_names = tuple(knob_names)
        self.min_std_frac = float(min_std_frac)
        self.max_std_frac = float(max(max_std_frac, min_std_frac + 0.05))
        self.bounds: List[Tuple[float, float]] = []
        for k in self.knob_names:
            if k not in _NUMERIC_CLAMP_BOUNDS:
                raise KeyError(f"Unknown hw-score-sim knob: {k}")
            lo, hi = _NUMERIC_CLAMP_BOUNDS[k]
            self.bounds.append((float(lo), float(hi)))

    @property
    def dim(self) -> int:
        return 2 * len(self.knob_names)

    def default_vector(self) -> np.ndarray:
        """Encode DEFAULT_KNOB_PRIORS into normalized [0, 1]^(2K) vector."""
        vec = np.zeros(self.dim, dtype=np.float64)
        for i, (k, (lo, hi)) in enumerate(zip(self.knob_names, self.bounds)):
            span = max(hi - lo, 1e-6)
            prior_mean, prior_std = DEFAULT_KNOB_PRIORS.get(k, (0.5 * (lo + hi), 0.15 * span))
            u_mean = np.clip((prior_mean - lo) / span, 0.05, 0.95)
            std_frac = np.clip(prior_std / span, self.min_std_frac, self.max_std_frac)
            u_std = (std_frac - self.min_std_frac) / (self.max_std_frac - self.min_std_frac)
            vec[2 * i] = float(u_mean)
            vec[2 * i + 1] = float(np.clip(u_std, 0.0, 1.0))
        return vec

    def decode(self, u: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Decode [0, 1]^(2K) vector into physical knob specs with guaranteed std floor."""
        u_clip = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        out: Dict[str, Dict[str, float]] = {}
        for i, (k, (lo, hi)) in enumerate(zip(self.knob_names, self.bounds)):
            span = hi - lo
            mean_val = lo + (0.05 + 0.90 * float(u_clip[2 * i])) * span
            std_frac = self.min_std_frac + (self.max_std_frac - self.min_std_frac) * float(u_clip[2 * i + 1])
            std_val = std_frac * span
            out[k] = {
                "mean": round(float(mean_val), 6),
                "std": round(float(std_val), 6),
                "min": float(lo),
                "max": float(hi),
                "min_std_floor": round(float(self.min_std_frac * span), 6),
            }
        return out

    def sample_style_overrides(
        self,
        knob_specs: Dict[str, Dict[str, float]],
        rng: np.random.Generator,
    ) -> Dict[str, float]:
        """Draw one concrete parameter set from Normal(mean, std) clamped to bounds."""
        overrides: Dict[str, float] = {}
        for k, spec in knob_specs.items():
            val = float(rng.normal(spec["mean"], spec["std"]))
            overrides[k] = float(np.clip(val, spec["min"], spec["max"]))
        return overrides


# ---------------------------------------------------------------------------
# Pure-NumPy CMA-ES Optimizer (Hansen 2016)
# ---------------------------------------------------------------------------


class PureNumpyCMAES:
    """Self-contained (mu, lambda) CMA-ES over [0, 1]^D in pure NumPy."""

    def __init__(
        self,
        x0: np.ndarray,
        sigma0: float = 0.20,
        pop_size: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.dim = int(len(x0))
        self.mean = np.clip(np.asarray(x0, dtype=np.float64).copy(), 0.0, 1.0)
        self.sigma = float(sigma0)
        self.rng = np.random.default_rng(int(seed))

        self.lam = int(pop_size) if pop_size is not None else int(4 + math.floor(3 * math.log(max(self.dim, 2))))
        self.lam = max(4, self.lam)
        self.mu = max(2, self.lam // 2)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / raw_w.sum()
        self.mueff = float(1.0 / np.sum(self.weights * self.weights))

        n = float(self.dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.invsqrtC = np.eye(self.dim, dtype=np.float64)
        self.gen = 0

    def ask(self) -> List[np.ndarray]:
        candidates: List[np.ndarray] = []
        for _ in range(self.lam):
            z = self.rng.standard_normal(self.dim)
            y = self.B @ (self.D * z)
            x = np.clip(self.mean + self.sigma * y, 0.0, 1.0)
            candidates.append(x)
        return candidates

    def tell(self, candidates: Sequence[np.ndarray], losses: Sequence[float]) -> None:
        self.gen += 1
        order = np.argsort(np.asarray(losses, dtype=np.float64))
        x_sel = np.stack([candidates[i] for i in order[: self.mu]], axis=0)

        old_mean = self.mean.copy()
        self.mean = np.clip(self.weights @ x_sel, 0.0, 1.0)

        y_w = (self.mean - old_mean) / max(self.sigma, 1e-8)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (
            self.invsqrtC @ y_w
        )
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if ps_norm / math.sqrt(max(1.0 - (1.0 - self.cs) ** (2 * self.gen), 1e-12)) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        artmp = (x_sel - old_mean) / max(self.sigma, 1e-8)
        rank_mu = (artmp.T * self.weights) @ artmp
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.015, 0.45))

        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-10)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrtC = self.B @ np.diag(1.0 / self.D) @ self.B.T


# ---------------------------------------------------------------------------
# Synthetic Rendering & Real Crop Loading
# ---------------------------------------------------------------------------


def load_real_crops(
    *,
    real_manifest: Optional[Path] = None,
    real_dir: Optional[Path] = None,
    era: str = "all",
    max_crops: int = 120,
    crop_size: int = 256,
    seed: int = 42,
) -> List[np.ndarray]:
    """Load real-HW grayscale crops [0, 1] from a manifest JSONL or image directory."""
    rng = np.random.default_rng(int(seed))
    paths: List[Path] = []

    if real_manifest is not None and Path(real_manifest).exists():
        mpath = Path(real_manifest)
        with mpath.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if era != "all" and str(row.get("era", "unknown")) != era:
                    continue
                p_str = row.get("real_rgb_path") or row.get("image_path") or row.get("image")
                if not p_str:
                    continue
                p = Path(p_str)
                if not p.is_absolute():
                    p = mpath.parent / p
                if p.exists():
                    paths.append(p)
    elif real_dir is not None and Path(real_dir).exists():
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        paths = sorted(p for p in Path(real_dir).rglob("*") if p.is_file() and p.suffix.lower() in exts)

    if not paths:
        raise FileNotFoundError("No real-HW crop images found for the given manifest/dir/era.")

    order = rng.permutation(len(paths))
    chosen = [paths[i] for i in order[: min(len(paths), int(max_crops))]]

    crops: List[np.ndarray] = []
    for p in chosen:
        with Image.open(p) as im:
            g = im.convert("L")
            if g.size != (crop_size, crop_size):
                g = g.resize((crop_size, crop_size), Image.BILINEAR)
            crops.append(np.asarray(g, dtype=np.float32) / 255.0)
    return crops


def render_sim_crops_for_knobs(
    knob_specs: Dict[str, Dict[str, float]],
    codec: KnobDistributionCodec,
    *,
    n_samples: int = 6,
    crop_size: int = 256,
    page_w: int = 768,
    page_h: int = 1024,
    seed: int = 100,
    score_xmls: Optional[Sequence[str]] = None,
    workers: int = 4,
) -> List[np.ndarray]:
    """Render synthetic `hw-score-sim` pages from a knob distribution and extract ink crops."""
    xml_pool = list(score_xmls) if score_xmls else ([SAMPLE_SCORE_MUSICXML] if SAMPLE_SCORE_MUSICXML else [])
    if not xml_pool:
        raise RuntimeError("No MusicXML score available for rendering.")

    def _render_one(idx: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed) + idx * 7919)
        base_style = sample_random_scribe(rng)
        overrides = codec.sample_style_overrides(knob_specs, rng)
        base_style.update(overrides)
        xml_str = xml_pool[idx % len(xml_pool)]
        sample = render_sample(
            xml_str,
            base_style,
            seed=int(seed) + idx * 104729,
            page_w=int(page_w),
            page_h=int(page_h),
            include_musicxml=False,
        )
        g = np.asarray(sample.image.convert("L"), dtype=np.float32) / 255.0
        h, w = g.shape
        if h <= crop_size or w <= crop_size:
            resized = sample.image.convert("L").resize((crop_size, crop_size), Image.BILINEAR)
            return np.asarray(resized, dtype=np.float32) / 255.0

        # Pick an ink-bearing crop from the rendered page.
        best_crop = g[(h - crop_size) // 2 : (h + crop_size) // 2, (w - crop_size) // 2 : (w + crop_size) // 2]
        best_score = -1.0
        for _ in range(10):
            y0 = int(rng.integers(int(h * 0.08), max(int(h * 0.08) + 1, int(h * 0.92) - crop_size)))
            x0 = int(rng.integers(int(w * 0.08), max(int(w * 0.08) + 1, int(w * 0.92) - crop_size)))
            cand = g[y0 : y0 + crop_size, x0 : x0 + crop_size]
            ink_est = float((cand < 0.72).mean())
            sc = -abs(ink_est - 0.14)
            if sc > best_score:
                best_score = sc
                best_crop = cand
        return best_crop

    n_workers = max(1, min(int(workers), int(n_samples)))
    if n_workers == 1:
        return [_render_one(i) for i in range(n_samples)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        return list(ex.map(_render_one, range(n_samples)))


# ---------------------------------------------------------------------------
# Main Tuning Loop
# ---------------------------------------------------------------------------


def tune_macro_knobs(
    real_crops: Sequence[np.ndarray],
    *,
    knob_names: Sequence[str] = DEFAULT_MACRO_KNOBS,
    era: str = "all",
    iterations: int = 15,
    pop_size: int = 8,
    samples_per_eval: int = 6,
    min_std_frac: float = 0.08,
    max_std_frac: float = 0.35,
    variance_penalty_weight: float = 0.50,
    crop_size: int = 256,
    page_w: int = 768,
    page_h: int = 1024,
    seed: int = 42,
    workers: int = 4,
    score_xmls: Optional[Sequence[str]] = None,
    sim_crop_generator: Optional[Callable[[Dict[str, Dict[str, float]], KnobDistributionCodec, int], List[np.ndarray]]] = None,
    out_preset: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run CMA-ES macro-knob tuning against ``real_crops`` with strict variance floor."""
    t0 = time.perf_counter()
    codec = KnobDistributionCodec(
        knob_names=knob_names,
        min_std_frac=min_std_frac,
        max_std_frac=max_std_frac,
    )
    x_real = np.stack([extract_crop_features(c) for c in real_crops], axis=0)

    def _gen_crops(specs: Dict[str, Dict[str, float]], eval_seed: int) -> List[np.ndarray]:
        if sim_crop_generator is not None:
            return sim_crop_generator(specs, codec, eval_seed)
        return render_sim_crops_for_knobs(
            specs,
            codec,
            n_samples=samples_per_eval,
            crop_size=crop_size,
            page_w=page_w,
            page_h=page_h,
            seed=eval_seed,
            score_xmls=score_xmls,
            workers=workers,
        )

    def _evaluate_vec(u: np.ndarray, eval_seed: int, compute_auc: bool = False) -> Tuple[float, Dict[str, float]]:
        specs = codec.decode(u)
        sim_crops = _gen_crops(specs, eval_seed)
        x_sim = np.stack([extract_crop_features(c) for c in sim_crops], axis=0)
        mmd2 = compute_rbf_mmd2(x_sim, x_real)
        kid = compute_poly_kid(x_sim, x_real)
        var_ratio = compute_variance_ratio(x_sim, x_real)
        var_pen = compute_variance_penalty(x_sim, x_real)
        obj = float(mmd2 + variance_penalty_weight * var_pen)
        metrics: Dict[str, float] = {
            "objective": round(obj, 6),
            "mmd2": round(mmd2, 6),
            "kid": round(kid, 6),
            "variance_ratio": round(var_ratio, 6),
            "variance_penalty": round(var_pen, 6),
        }
        if compute_auc:
            metrics["patch16_auc"] = compute_patch16_auc(sim_crops, real_crops, seed=eval_seed)
        return obj, metrics

    # Baseline evaluation (BEFORE) on fixed eval seed.
    eval_seed_fixed = int(seed) + 1000
    x0 = codec.default_vector()
    best_obj, metrics_before = _evaluate_vec(x0, eval_seed=eval_seed_fixed, compute_auc=True)
    best_u = x0.copy()
    best_metrics = dict(metrics_before)

    opt = PureNumpyCMAES(x0=x0, sigma0=0.22, pop_size=pop_size, seed=seed)
    history: List[Dict[str, Any]] = []

    for it in range(int(iterations)):
        cands = opt.ask()
        losses: List[float] = []
        mmd2s: List[float] = []
        for idx, cand in enumerate(cands):
            # Shared eval seed per generation reduces MC noise (common random numbers).
            obj, met = _evaluate_vec(cand, eval_seed=eval_seed_fixed, compute_auc=False)
            losses.append(obj)
            mmd2s.append(met["mmd2"])
            if obj < best_obj:
                best_obj = obj
                best_u = cand.copy()
                best_metrics = dict(met)
        opt.tell(cands, losses)
        history.append(
            {
                "iter": it + 1,
                "best_objective": round(best_obj, 6),
                "iter_min_objective": round(float(min(losses)), 6),
                "iter_median_objective": round(float(np.median(losses)), 6),
                "iter_min_mmd2": round(float(min(mmd2s)), 6),
                "sigma": round(opt.sigma, 6),
            }
        )

    # Final evaluation (AFTER) on the exact same fixed eval seed with Patch-16 AUC.
    _, metrics_after = _evaluate_vec(best_u, eval_seed=eval_seed_fixed, compute_auc=True)

    preset = {
        "schema_version": "1.0",
        "era": era,
        "seed": int(seed),
        "min_std_frac": float(min_std_frac),
        "max_std_frac": float(max_std_frac),
        "iterations": int(iterations),
        "pop_size": int(pop_size),
        "samples_per_eval": int(samples_per_eval),
        "n_real_crops": len(real_crops),
        "knobs": codec.decode(best_u),
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    if out_preset is not None:
        out_path = Path(out_preset)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(preset, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out_path)

    return preset


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Era-stratified CPU-only CMA-ES tuner for hw-score-sim macro knobs."
    )
    ap.add_argument("--real-manifest", type=Path, default=None, help="Manifest JSONL from build_invbin_pairs.py.")
    ap.add_argument("--real-dir", type=Path, default=None, help="Directory of real-HW crop images (alternative to --real-manifest).")
    ap.add_argument("--era", type=str, default="all", choices=("all", "le_18c", "19c", "20c_21c", "unknown"))
    ap.add_argument("--max-real-crops", type=int, default=120, help="Maximum real crops for target distribution.")
    ap.add_argument("--iterations", type=int, default=20, help="CMA-ES generations.")
    ap.add_argument("--pop-size", type=int, default=8, help="CMA-ES population size per generation.")
    ap.add_argument("--samples-per-eval", type=int, default=6, help="Synthetic renders per candidate evaluation.")
    ap.add_argument("--min-std-frac", type=float, default=0.08, help="Hard diversity floor as fraction of knob span.")
    ap.add_argument("--max-std-frac", type=float, default=0.35, help="Upper bound on std as fraction of knob span.")
    ap.add_argument("--crop-size", type=int, default=256, help="Analysis crop size in pixels.")
    ap.add_argument("--page-w", type=int, default=768, help="Synthetic render page width.")
    ap.add_argument("--page-h", type=int, default=1024, help="Synthetic render page height.")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2), help="CPU worker threads.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    ap.add_argument("--out-preset", type=Path, required=True, help="Output calibrated JSON preset path.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    real_crops = load_real_crops(
        real_manifest=args.real_manifest,
        real_dir=args.real_dir,
        era=args.era,
        max_crops=args.max_real_crops,
        crop_size=args.crop_size,
        seed=args.seed,
    )
    preset = tune_macro_knobs(
        real_crops=real_crops,
        era=args.era,
        iterations=args.iterations,
        pop_size=args.pop_size,
        samples_per_eval=args.samples_per_eval,
        min_std_frac=args.min_std_frac,
        max_std_frac=args.max_std_frac,
        crop_size=args.crop_size,
        page_w=args.page_w,
        page_h=args.page_h,
        seed=args.seed,
        workers=args.workers,
        out_preset=args.out_preset,
    )
    print(
        json.dumps(
            {
                "out_preset": str(args.out_preset),
                "era": preset["era"],
                "metrics_before": preset["metrics_before"],
                "metrics_after": preset["metrics_after"],
                "elapsed_sec": preset["elapsed_sec"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
