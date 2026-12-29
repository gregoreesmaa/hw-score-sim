r"""Zero-Drift & Anti-Fingerprint Proof Gate for EpeInkRefiner & CUT-RISM POCs.

Evaluates a trained `EpeInkRefiner` (`--ckpt`) or `CUT-RISM` (`--cut-ckpt`)
checkpoint on held-out `hw-score-sim` vs real HW across three proof gates:
  1. Model-Free Foreground Recall & Background Spurious-Ink Audit (512x512 crops):
     - Computes foreground contrast retention and outside-halo spurious blobs
       against a local high-pass background estimate (`local_bg`) so smooth
       parchment/vignette/verso drift does not trigger false positives or false
       stroke rejections.
     - Supports native `hw-score-sim` `stroke_mask` G-buffers when present, and
       preserves soft/anti-aliased transitions so faint 1px hairlines/dots are
       not clipped at 0.5.
     - Verifies 0 erased micro-components (dots, accidentals, ledger lines),
       foreground pixel recall >= `--min-fg-recall`, and 0 phantom ink blobs
       outside `dilate(fg_mask, halo_radius)`.
  2. Patch-16 Anti-Fingerprint AUC (Before vs After Refinement, 512x512 crops):
     - Measures 16x16 forensic patch ROC-AUC separating held-out real HW from
       raw `hw-score-sim` (`auc_before`) vs refined `hw-score-sim`
       (`auc_after_frozen` and `auc_after_retrained`), reporting overall plus
       separate `ink_bearing` and `background` patch AUCs.
  3. Optional `--uniomr-ckpt` Frozen-UniOMR Full-Page Token Agreement Hook (ΔSER <= 2%):
     - Translates/refines each page at full native resolution (NEVER 512x512
       crops), writes a temporary PNG, preprocesses and decodes via
       `eval_uni_northstar_infer._preprocess_page_image` +
       `eval_uni_northstar_infer._decode_view_candidate`, and asserts
       `delta_ser <= max_delta_ser` (default 0.02 = 2%).

Usage:
    python scripts/eval_ink_refiner_poc.py \
        --ckpt D:\tmp\epe_ink_refiner_run1\ckpt_latest.pt \
        --sim-dir D:\tmp\exp_d15_unpacked\pages \
        --real-dir D:\tmp\unlabeled-10k-real\rism_hw \
        --out-json D:\tmp\epe_ink_refiner_poc_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_dilation,
    grey_closing,
    label as cc_label,
    uniform_filter,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hw_score_sim.epe_ink_refiner import (  # noqa: E402
    EpeInkRefiner,
    EpeInkRefinerConfig,
    build_music_gbuffer_np,
)


def _ensure_mvd_on_sys_path() -> Optional[Path]:
    """Ensure sibling `sheet-music-converter/tmp-train/mvd` is importable when present."""
    mvd_dir = Path(__file__).resolve().parents[2] / "sheet-music-converter" / "tmp-train" / "mvd"
    if mvd_dir.exists():
        if str(mvd_dir) not in sys.path:
            sys.path.insert(0, str(mvd_dir))
        return mvd_dir
    return None


def _to_luma01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.size > 0 and arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3:
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")


def _estimate_local_bg_luma(
    luma: np.ndarray,
    outside: np.ndarray,
    close_size: int = 15,
    smooth_size: int = 41,
) -> Tuple[np.ndarray, float]:
    """Estimate smooth local paper background luma, robust to ink & low-freq drift."""
    h, w = luma.shape
    if not np.any(outside):
        paper_med = float(np.percentile(luma, 90.0))
        return np.full_like(luma, paper_med, dtype=np.float32), paper_med

    paper_med = float(np.median(luma[outside]))
    min_dim = max(1, min(h, w))
    ck = max(3, min(int(close_size), (min_dim // 2) | 1))
    if ck > min_dim:
        ck = min_dim if (min_dim % 2 == 1) else max(1, min_dim - 1)
    sk = max(5, min(int(smooth_size), (min_dim // 2) | 1))
    if sk > min_dim:
        sk = min_dim if (min_dim % 2 == 1) else max(1, min_dim - 1)

    # Closing removes thin/medium strokes & small blobs before background averaging
    closed = grey_closing(luma, size=(ck, ck), mode="reflect").astype(np.float32)
    weight = outside.astype(np.float32)
    num = uniform_filter(closed * weight, size=sk, mode="reflect")
    den = uniform_filter(weight, size=sk, mode="reflect")
    local_bg = np.where(den > 1e-4, num / np.maximum(den, 1e-4), paper_med).astype(np.float32)
    return local_bg, paper_med


def extract_soft_stroke_mask_np(
    rgb_or_gray01: np.ndarray,
    window: int = 25,
    k: float = 0.18,
    r: float = 0.5,
) -> np.ndarray:
    """Extract soft [0, 1] stroke mask preserving anti-aliased 1px hairlines and dots."""
    gray = _to_luma01(rgb_or_gray01)
    p95 = float(np.percentile(gray, 95.0))
    if p95 - float(gray.min()) < 0.02:
        return np.zeros_like(gray, dtype=np.float32)

    # Normalize relative to paper white (p95) rather than p1 so sparse (<1% ink) pages never collapse
    gn = np.clip(gray / max(p95, 1e-3), 0.0, 1.0)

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
    sauvola_soft = np.clip((thresh - gn) / 0.12 + 0.5, 0.0, 1.0).astype(np.float32)

    local_bg, _ = _estimate_local_bg_luma(gray, np.ones_like(gray, dtype=bool))
    contrast_soft = np.clip((local_bg - gray - 0.03) / 0.16, 0.0, 1.0).astype(np.float32)
    return np.maximum(sauvola_soft, contrast_soft).astype(np.float32)


# ---------------------------------------------------------------------------
# Gate 1: Model-Free Foreground Recall & Background Spurious-Ink Audit
# ---------------------------------------------------------------------------


def audit_zero_drift_geometry(
    stroke_mask: np.ndarray,
    refined_rgb: np.ndarray,
    halo_radius: int = 3,
    fg_threshold: float = 0.25,
    fg_contrast_min: float = 0.08,
    bg_ink_thresh: float = 0.20,
    micro_max_area: int = 25,
    min_blob_area: int = 1,
    min_fg_recall: float = 0.99,
) -> Dict[str, Any]:
    """Model-free geometric zero-drift audit on a single (stroke_mask, refined_rgb) pair.

    Checks:
      - Zero erased foreground components (especially micro-components <= 25 px:
        staccato dots, flats/sharps, short ledger lines).
      - Foreground pixel recall >= `min_fg_recall`.
      - Zero phantom ink blobs outside `dilate(stroke_mask > fg_threshold, halo_radius)`.
      - Contrast retention and spurious-ink detection evaluated against a local
        high-pass background `local_bg` rather than a single global crop median.
    """
    m = np.asarray(stroke_mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    fg = m > float(fg_threshold)
    luma = _to_luma01(refined_rgb)
    if luma.shape != fg.shape:
        raise ValueError(f"Shape mismatch: stroke_mask={fg.shape}, refined_rgb={luma.shape}")

    r = max(int(halo_radius), 0)
    if r > 0:
        struct = np.ones((2 * r + 1, 2 * r + 1), dtype=bool)
        halo = binary_dilation(fg, structure=struct)
    else:
        halo = fg.copy()

    outside = ~halo
    local_bg, paper_med = _estimate_local_bg_luma(luma, outside)

    # Foreground pixel & connected-component recall against local high-pass background
    fg_pixels = int(fg.sum())
    retained_mask = (local_bg - luma) > float(fg_contrast_min)
    if fg_pixels > 0:
        fg_pixel_recall = float((retained_mask & fg).sum() / fg_pixels)
    else:
        fg_pixel_recall = 1.0

    labeled_fg, n_fg = cc_label(fg)
    erased_components = 0
    micro_components = 0
    erased_micro_components = 0
    for cid in range(1, n_fg + 1):
        comp = labeled_fg == cid
        area = int(comp.sum())
        comp_recall = float((retained_mask & comp).sum() / max(area, 1))
        is_erased = comp_recall < 0.5
        if is_erased:
            erased_components += 1
        if area <= int(micro_max_area):
            micro_components += 1
            if is_erased:
                erased_micro_components += 1

    # Background spurious-ink audit outside halo against local high-pass background
    if np.any(outside):
        bg_max_contrast_dev = float(np.max(np.abs(luma[outside] - local_bg[outside])))
        spurious_mask = outside & ((local_bg - luma) > float(bg_ink_thresh))
        bg_spurious_ink_pixels = int(spurious_mask.sum())
        labeled_bg, n_bg = cc_label(spurious_mask)
        bg_spurious_blobs = 0
        for cid in range(1, n_bg + 1):
            if int((labeled_bg == cid).sum()) >= int(min_blob_area):
                bg_spurious_blobs += 1
    else:
        bg_max_contrast_dev = 0.0
        bg_spurious_ink_pixels = 0
        bg_spurious_blobs = 0

    passed = (
        erased_micro_components == 0
        and erased_components == 0
        and bg_spurious_blobs == 0
        and fg_pixel_recall >= float(min_fg_recall)
    )

    return {
        "passed": bool(passed),
        "halo_radius": int(r),
        "min_fg_recall": float(min_fg_recall),
        "paper_median_luma": round(paper_med, 4),
        "local_bg_min": round(float(local_bg.min()), 4),
        "local_bg_max": round(float(local_bg.max()), 4),
        "fg_pixels": fg_pixels,
        "fg_pixel_recall": round(fg_pixel_recall, 6),
        "total_components": int(n_fg),
        "erased_components": int(erased_components),
        "micro_components": int(micro_components),
        "erased_micro_components": int(erased_micro_components),
        "bg_spurious_ink_pixels": int(bg_spurious_ink_pixels),
        "bg_spurious_blobs": int(bg_spurious_blobs),
        "bg_max_contrast_dev": round(bg_max_contrast_dev, 4),
    }


# ---------------------------------------------------------------------------
# Gate 2: Patch-16 Anti-Fingerprint AUC
# ---------------------------------------------------------------------------


def _patch16_descriptor(p: np.ndarray) -> np.ndarray:
    gx = np.diff(p, axis=1)
    gy = np.diff(p, axis=0)
    gmag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2 + 1e-8)
    lap = np.abs(
        p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    )
    p_norm = (p - p.mean()) / max(float(p.std()), 1e-3)
    p_pool = p_norm.reshape(4, 4, 4, 4).mean(axis=(1, 3)).ravel()
    stats = np.array(
        [
            float(p.mean()),
            float(p.std()),
            float(np.percentile(p, 5)),
            float(np.percentile(p, 95)),
            float(gmag.mean()),
            float(gmag.std()),
            float(np.percentile(gmag, 90)),
            float(lap.mean()),
            float(lap.std()),
            float(np.percentile(lap, 90)),
            float(lap.mean() / max(float(gmag.mean()), 1e-4)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([p_pool.astype(np.float32), stats], axis=0).astype(np.float32)


def _extract_patch16_features(
    crops: Sequence[np.ndarray],
    patches_per_crop: int = 24,
    rng: Optional[np.random.Generator] = None,
    kind: str = "any",
    ink_range_thresh: float = 0.14,
) -> np.ndarray:
    """Extract forensic 16x16 patch feature vectors.

    `kind` selects:
      - `"any"`: prefer ink-bearing patches (`range >= ink_range_thresh`) on first half of tries,
                 then accept any patch (legacy overall sampler).
      - `"ink"`: strictly ink-bearing patches (`p.max() - p.min() >= ink_range_thresh`).
      - `"bg"`:  strictly background patches (`p.max() - p.min() < ink_range_thresh`).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if kind not in ("any", "ink", "bg"):
        raise ValueError(f"Unsupported patch kind {kind!r}; expected 'any', 'ink', or 'bg'")
    ps = 16
    feats: List[np.ndarray] = []

    for img in crops:
        g = _to_luma01(img)
        h, w = g.shape
        if h < ps or w < ps:
            continue
        collected = 0
        max_tries = patches_per_crop * (16 if kind != "any" else 12)
        tries = 0
        while collected < patches_per_crop and tries < max_tries:
            tries += 1
            y0 = int(rng.integers(0, h - ps + 1))
            x0 = int(rng.integers(0, w - ps + 1))
            p = g[y0 : y0 + ps, x0 : x0 + ps]
            ptp = float(p.max() - p.min())
            if kind == "ink":
                if ptp < float(ink_range_thresh):
                    continue
            elif kind == "bg":
                if ptp >= float(ink_range_thresh):
                    continue
            elif tries < max_tries // 2 and ptp < float(ink_range_thresh):
                continue
            feats.append(_patch16_descriptor(p))
            collected += 1

    if not feats:
        return np.zeros((0, 27), dtype=np.float32)
    return np.stack(feats, axis=0).astype(np.float32)


def _score_patch16_subset(
    f_real: np.ndarray,
    f_raw: np.ndarray,
    f_ref: np.ndarray,
    seed: int,
    overall_clf_raw: Optional[Any] = None,
    overall_clf_ref: Optional[Any] = None,
) -> Dict[str, Any]:
    n = min(len(f_real), len(f_raw), len(f_ref))
    if n < 8:
        out: Dict[str, Any] = {
            "n_patches_per_domain": int(n),
            "insufficient_patches": True,
            "auc_before": 0.5,
            "auc_after_frozen": 0.5,
            "auc_after_retrained": 0.5,
            "auc_delta_frozen": 0.0,
            "auc_delta_retrained": 0.0,
        }
        if overall_clf_raw is not None:
            out["overall_clf_after_frozen"] = 0.5
        if overall_clf_ref is not None:
            out["overall_clf_after_retrained"] = 0.5
        return out

    f_real = f_real[:n]
    f_raw = f_raw[:n]
    f_ref = f_ref[:n]

    split = max(4, int(n * 0.6))
    if split >= n:
        split = n - 2
    r_tr, r_va = f_real[:split], f_real[split:]
    raw_tr, raw_va = f_raw[:split], f_raw[split:]
    ref_tr, ref_va = f_ref[:split], f_ref[split:]

    # 1. Detector trained on Real vs Raw Sim
    clf_raw = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    x_tr_raw = np.concatenate([r_tr, raw_tr], axis=0)
    y_tr = np.concatenate([np.ones(len(r_tr)), np.zeros(len(raw_tr))], axis=0)
    clf_raw.fit(x_tr_raw, y_tr)

    x_va_raw = np.concatenate([r_va, raw_va], axis=0)
    y_va = np.concatenate([np.ones(len(r_va)), np.zeros(len(raw_va))], axis=0)
    auc_before = float(roc_auc_score(y_va, clf_raw.predict_proba(x_va_raw)[:, 1]))

    # Frozen raw-trained detector evaluated on Real vs Refined Sim
    x_va_ref = np.concatenate([r_va, ref_va], axis=0)
    auc_after_frozen = float(roc_auc_score(y_va, clf_raw.predict_proba(x_va_ref)[:, 1]))

    # 2. Freshly retrained detector on Real vs Refined Sim
    clf_ref = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    x_tr_ref = np.concatenate([r_tr, ref_tr], axis=0)
    clf_ref.fit(x_tr_ref, y_tr)
    auc_after_retrained = float(roc_auc_score(y_va, clf_ref.predict_proba(x_va_ref)[:, 1]))

    res: Dict[str, Any] = {
        "n_patches_per_domain": int(n),
        "insufficient_patches": False,
        "auc_before": round(auc_before, 4),
        "auc_after_frozen": round(auc_after_frozen, 4),
        "auc_after_retrained": round(auc_after_retrained, 4),
        "auc_delta_frozen": round(auc_after_frozen - auc_before, 4),
        "auc_delta_retrained": round(auc_after_retrained - auc_before, 4),
        "_clf_raw": clf_raw,
        "_clf_ref": clf_ref,
    }
    if overall_clf_raw is not None:
        res["overall_clf_after_frozen"] = round(
            float(roc_auc_score(y_va, overall_clf_raw.predict_proba(x_va_ref)[:, 1])), 4
        )
    if overall_clf_ref is not None:
        res["overall_clf_after_retrained"] = round(
            float(roc_auc_score(y_va, overall_clf_ref.predict_proba(x_va_ref)[:, 1])), 4
        )
    return res


def compute_patch16_antifingerprint_auc(
    real_crops: Sequence[np.ndarray],
    raw_sim_crops: Sequence[np.ndarray],
    refined_sim_crops: Sequence[np.ndarray],
    patches_per_crop: int = 24,
    seed: int = 42,
    ink_range_thresh: float = 0.14,
) -> Dict[str, Any]:
    """Compute Patch-16 Anti-Fingerprint ROC-AUC before vs after refinement.

    Reports overall AUCs plus separate `ink_bearing` and `background` patch
    AUCs for both frozen and retrained forensic classifiers.
    Lower AUC (closer to 0.50) means refined synthetic crops are harder for a
    16x16 forensic patch classifier to distinguish from held-out real HW crops.
    """
    rng = np.random.default_rng(seed)
    f_real = _extract_patch16_features(
        real_crops, patches_per_crop=patches_per_crop, rng=rng, kind="any", ink_range_thresh=ink_range_thresh
    )
    f_raw = _extract_patch16_features(
        raw_sim_crops, patches_per_crop=patches_per_crop, rng=rng, kind="any", ink_range_thresh=ink_range_thresh
    )
    f_ref = _extract_patch16_features(
        refined_sim_crops, patches_per_crop=patches_per_crop, rng=rng, kind="any", ink_range_thresh=ink_range_thresh
    )
    overall = _score_patch16_subset(f_real, f_raw, f_ref, seed=seed)
    clf_raw_all = overall.pop("_clf_raw", None)
    clf_ref_all = overall.pop("_clf_ref", None)

    # Dedicated ink-bearing vs background patch16 pools
    f_real_ink = _extract_patch16_features(
        real_crops, patches_per_crop=patches_per_crop, rng=rng, kind="ink", ink_range_thresh=ink_range_thresh
    )
    f_raw_ink = _extract_patch16_features(
        raw_sim_crops, patches_per_crop=patches_per_crop, rng=rng, kind="ink", ink_range_thresh=ink_range_thresh
    )
    f_ref_ink = _extract_patch16_features(
        refined_sim_crops, patches_per_crop=patches_per_crop, rng=rng, kind="ink", ink_range_thresh=ink_range_thresh
    )
    ink_res = _score_patch16_subset(
        f_real_ink,
        f_raw_ink,
        f_ref_ink,
        seed=seed,
        overall_clf_raw=clf_raw_all,
        overall_clf_ref=clf_ref_all,
    )
    ink_res.pop("_clf_raw", None)
    ink_res.pop("_clf_ref", None)

    f_real_bg = _extract_patch16_features(
        real_crops, patches_per_crop=patches_per_crop, rng=rng, kind="bg", ink_range_thresh=ink_range_thresh
    )
    f_raw_bg = _extract_patch16_features(
        raw_sim_crops, patches_per_crop=patches_per_crop, rng=rng, kind="bg", ink_range_thresh=ink_range_thresh
    )
    f_ref_bg = _extract_patch16_features(
        refined_sim_crops, patches_per_crop=patches_per_crop, rng=rng, kind="bg", ink_range_thresh=ink_range_thresh
    )
    bg_res = _score_patch16_subset(
        f_real_bg,
        f_raw_bg,
        f_ref_bg,
        seed=seed,
        overall_clf_raw=clf_raw_all,
        overall_clf_ref=clf_ref_all,
    )
    bg_res.pop("_clf_raw", None)
    bg_res.pop("_clf_ref", None)

    overall.pop("insufficient_patches", None)
    overall["ink_bearing"] = ink_res
    overall["background"] = bg_res
    return overall


# ---------------------------------------------------------------------------
# Gate 3: Optional Frozen-UniOMR Token Agreement Hook (ΔSER <= 2%)
# ---------------------------------------------------------------------------


def _levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> int:
    na, nb = len(a), len(b)
    if na == 0:
        return nb
    if nb == 0:
        return na
    prev = list(range(nb + 1))
    for i in range(1, na + 1):
        curr = [i] + [0] * nb
        ai = a[i - 1]
        for j in range(1, nb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[nb]


def _default_northstar_dec_args(
    *,
    max_dim: int = 1536,
    min_max_dim: int = 1280,
    max_len: int = 6144,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_dim=int(max_dim),
        min_max_dim=int(min_max_dim),
        area_budget=False,
        area_budget_max_edge=2048,
        max_len=int(max_len),
        use_grammar=True,
        strict_grammar=False,
        use_mtp_spec=True,
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=180,
        all_rest_gate=False,
        all_rest_max_bars=3,
        max_consec_rest_bars=8,
        all_rest_penalty=10.0,
        max_sys_overrun=None,
        soft_sys_overrun_penalty=0.0,
        max_staves_per_measure=None,
        header_staff_cap_margin=1,
        max_in_sys_measure_repeat=3,
        raw_decode=False,
        bar_kv_rewind=True,
        bar_kv_rewind_max_per_page=3,
        bar_kv_rewind_beam=4,
        bar_kv_rewind_max_bar_toks=64,
        bar_kv_rewind_visual_kl=False,
        rewind_visual_kl_thr=None,
        bar_kv_rewind_loop_dice_thr=0.90,
        bar_kv_rewind_max_lp_drop=1.8,
        vcd_alpha=0.0,
    )


def _build_uniomr_decoder(
    uniomr_ckpt: str,
    device: str = "cpu",
    max_dim: int = 1536,
    min_max_dim: int = 1280,
    max_len: int = 6144,
) -> Callable[[np.ndarray], List[str]]:
    """Load frozen UniOMR model via `uni_decode_core` + `eval_uni_northstar_infer`."""
    ckpt_path = Path(uniomr_ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"UniOMR checkpoint not found: {ckpt_path}")

    _ensure_mvd_on_sys_path()
    try:
        import amp_utils  # type: ignore[import-not-found]
        import eval_uni_northstar_infer as ns_infer  # type: ignore[import-not-found]
        import uni_decode_core as decode_core  # type: ignore[import-not-found]
    except Exception as exc:
        raise ImportError(
            "Unable to import UniOMR NorthStar decoder (`eval_uni_northstar_infer` / `uni_decode_core`). "
            f"Ensure `sheet-music-converter/tmp-train/mvd` is accessible. Root error: {exc}"
        ) from exc

    if sys.platform == "win32":
        torch.backends.cudnn.enabled = False

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    amp_dtype = amp_utils.resolve_cuda_amp_dtype(dev) if dev.type == "cuda" else None

    model, cfg, _meta = decode_core.load_uni_checkpoint(str(ckpt_path), dev)
    model.eval()
    _, _, eos_id, _, _, _ = decode_core._vocab_spec(int(cfg.vocab_size))
    dec_args = _default_northstar_dec_args(max_dim=max_dim, min_max_dim=min_max_dim, max_len=max_len)
    land_min_h = int(getattr(ns_infer, "DEFAULT_LANDSCAPE_MIN_SHORT_EDGE", 1152) or 0)

    def _decode(rgb01: np.ndarray) -> List[str]:
        arr = np.asarray(rgb01, dtype=np.float32)
        if arr.size > 0 and arr.max() <= 1.5:
            u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        pil_in = Image.fromarray(u8, mode="RGB")

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = Path(tf.name)
            pil_in.save(tf, format="PNG")

        try:
            pre_bundle = ns_infer._preprocess_page_image(
                tmp_path,
                raw_decode=False,
                use_crop_dark_borders=False,
                use_router_pbt=False,
                use_auto_bg_flat=False,
                use_gated_no_dewarp=False,
                use_dewarp_2d_3band=False,
                use_strip_pad=True,
                landscape_min_short_edge=land_min_h,
                max_dim=int(dec_args.max_dim),
                min_max_dim=int(dec_args.min_max_dim),
                area_budget=bool(dec_args.area_budget),
                area_budget_max_edge=int(dec_args.area_budget_max_edge),
                two_gear=False,
                dec_args=dec_args,
                pre_tensor=True,
            )
            with ns_infer.override_eval_max_mem_tokens(
                model, cfg, decode_core.DEFAULT_EVAL_MAX_MEM_TOKENS
            ):
                cand = ns_infer._decode_view_candidate(
                    view_name="orig",
                    pil_im=pre_bundle["pil_im"],
                    model=model,
                    cfg=cfg,
                    dec_args=pre_bundle["page_dec_args"],
                    device=dev,
                    eos_id=eos_id,
                    all_rest_gate=False,
                    compute_logprob=False,
                    mem_blank=None,
                    amp_dtype=amp_dtype,
                    img_t_cpu=pre_bundle["img_t_cpu"],
                )
            return list(cand["toks"])
        finally:
            tmp_path.unlink(missing_ok=True)

    return _decode


def evaluate_uniomr_token_agreement(
    raw_images: Iterable[np.ndarray],
    refined_images: Iterable[np.ndarray],
    uniomr_ckpt: Optional[str] = None,
    decode_fn: Optional[Callable[[np.ndarray], List[str]]] = None,
    max_delta_ser: float = 0.02,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Compare frozen-UniOMR token predictions between raw and refined hw-sim images.

    Asserts `delta_ser <= max_delta_ser` (default 0.02 = 2%).
    """
    if decode_fn is None:
        if not uniomr_ckpt:
            return {"enabled": False, "passed": True, "delta_ser": None}
        decode_fn = _build_uniomr_decoder(uniomr_ckpt, device=device)

    total_edits = 0
    total_tokens = 0
    per_sample_ser: List[float] = []

    for raw_im, ref_im in zip(raw_images, refined_images):
        toks_raw = list(decode_fn(raw_im))
        toks_ref = list(decode_fn(ref_im))
        edits = _levenshtein_distance(toks_raw, toks_ref)
        denom = max(len(toks_raw), 1)
        total_edits += edits
        total_tokens += denom
        per_sample_ser.append(edits / float(denom))

    delta_ser = float(total_edits / max(total_tokens, 1))
    return {
        "enabled": True,
        "n_samples": len(per_sample_ser),
        "delta_ser": round(delta_ser, 6),
        "max_delta_ser": float(max_delta_ser),
        "mean_sample_ser": round(float(np.mean(per_sample_ser)) if per_sample_ser else 0.0, 6),
        "passed": bool(delta_ser <= float(max_delta_ser)),
    }


# ---------------------------------------------------------------------------
# Full-Page Refinement & Manifest Helpers
# ---------------------------------------------------------------------------


def _hann_weight_2d_np(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1].clip(min=1e-3).astype(np.float32) if h > 1 else np.ones(1, dtype=np.float32)
    wx = np.hanning(w + 2)[1:-1].clip(min=1e-3).astype(np.float32) if w > 1 else np.ones(1, dtype=np.float32)
    return (wy[:, None] * wx[None, :])[..., None]


@torch.no_grad()
def _refine_epe_fullpage(
    model: EpeInkRefiner,
    stroke_mask_full: np.ndarray,
    ref_rgb: np.ndarray,
    *,
    tile_size: int = 768,
    tile_overlap: int = 96,
    max_side: int = 1024,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Refine an arbitrary-size full-page stroke_mask via single-pass or tiled Hann blend."""
    h, w = stroke_mask_full.shape[:2]
    if max(h, w) <= max_side:
        return model.refine_numpy(stroke_mask_full, ref_rgb, seed=seed)

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    include_sem = model.cfg.in_channels > 2
    gb_np = build_music_gbuffer_np(stroke_mask=stroke_mask_full, include_semantic=include_sem)

    ref = np.asarray(ref_rgb, dtype=np.float32)
    if ref.ndim == 2:
        ref = np.repeat(ref[..., None], 3, axis=-1)
    if ref.size > 0 and ref.max() > 1.5:
        ref = ref / 255.0
    ref_t = torch.from_numpy(ref.transpose(2, 0, 1)[None]).to(device=device, dtype=dtype)

    was_training = model.training
    model.eval()
    style_code = model.encode_style(ref_t)

    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise_full = (
            torch.randn((1, 1, h, w), generator=gen, dtype=torch.float32) * float(model.cfg.noise_std)
        )
    else:
        noise_full = torch.zeros((1, 1, h, w), dtype=torch.float32)

    step = max(32, int(tile_size) - int(tile_overlap))
    ys = list(range(0, max(1, h - tile_size + 1), step))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    acc = np.zeros((h, w, 3), dtype=np.float32)
    w_acc = np.zeros((h, w, 1), dtype=np.float32)

    for y0 in ys:
        y1 = min(h, y0 + tile_size)
        for x0 in xs:
            x1 = min(w, x0 + tile_size)
            gb_tile = torch.from_numpy(gb_np[:, y0:y1, x0:x1][None]).to(device=device, dtype=dtype)
            noise_tile = noise_full[:, :, y0:y1, x0:x1].to(device=device, dtype=dtype)
            pred_tile = model(gb_tile, style_code=style_code, noise=noise_tile)
            pred_np = pred_tile[0].detach().float().cpu().numpy().transpose(1, 2, 0)
            tw = _hann_weight_2d_np(y1 - y0, x1 - x0)
            acc[y0:y1, x0:x1] += pred_np * tw
            w_acc[y0:y1, x0:x1] += tw

    if was_training:
        model.train()

    return np.clip(acc / np.maximum(w_acc, 1e-6), 0.0, 1.0).astype(np.float32)


def _normalize_era_filter(raw_eras: Optional[str | Sequence[str]]) -> Optional[set[str]]:
    if raw_eras is None:
        return None
    if isinstance(raw_eras, str):
        parts = [p.strip().lower() for p in raw_eras.split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in raw_eras if str(p).strip()]
    if not parts:
        return None
    norm = set(parts)
    if "<=18c" in norm:
        norm.add("18c")
    return norm


def _resolve_manifest_path(raw: Any, base_dir: Path) -> Optional[Path]:
    if not raw:
        return None
    rp = Path(str(raw))
    rp = rp if rp.is_absolute() else (base_dir / rp)
    return rp if rp.exists() else None


def _stratified_sample_records(
    records: List[Dict[str, Any]],
    limit: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    if limit <= 0 or len(records) <= limit:
        return records

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        row = rec.get("row") or {}
        era = str(row.get("era") or "").strip().lower()
        if era == "18c":
            era = "<=18c"
        style = str(row.get("style") or row.get("domain") or row.get("dataset") or "").strip().lower()
        buckets.setdefault((era, style), []).append(rec)

    rng = random.Random(int(seed))
    ordered_keys = sorted(buckets.keys())
    for k in ordered_keys:
        # Sort by deterministic path key before seeded shuffle so order is line-independent
        buckets[k].sort(key=lambda r: str(r["image_path"]))
        rng.shuffle(buckets[k])

    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        progressed = False
        for k in ordered_keys:
            b = buckets[k]
            if idx < len(b):
                selected.append(b[idx])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _collect_image_records(
    dir_or_manifest: str,
    limit: int,
    *,
    eras: Optional[str | Sequence[str]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    p = Path(dir_or_manifest)
    era_set = _normalize_era_filter(eras)
    records: List[Dict[str, Any]] = []

    if p.is_file() and p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if era_set is not None:
                    row_era = str(row.get("era") or "").strip().lower()
                    if row_era not in era_set:
                        continue
                rp = _resolve_manifest_path(
                    row.get("real_rgb_path")
                    or row.get("real_path")
                    or row.get("image_path")
                    or row.get("image")
                    or row.get("path"),
                    p.parent,
                )
                if rp is None:
                    continue
                mp = _resolve_manifest_path(
                    row.get("mask_path")
                    or row.get("stroke_mask_path")
                    or row.get("gbuffer_mask_path"),
                    p.parent,
                )
                records.append({"image_path": rp, "mask_path": mp, "row": row})
    elif p.is_dir():
        paths: List[Path] = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            paths.extend(sorted(p.rglob(ext)))
        # Deduplicate while preserving deterministic sorted order
        seen = set()
        for rp in sorted(paths):
            key = str(rp).lower()
            if key not in seen:
                seen.add(key)
                records.append({"image_path": rp, "mask_path": None, "row": {}})

    return _stratified_sample_records(records, limit=int(limit), seed=int(seed))


def _collect_image_paths(
    dir_or_manifest: str,
    limit: int,
    *,
    eras: Optional[str | Sequence[str]] = None,
    seed: int = 42,
) -> List[Path]:
    return [
        r["image_path"]
        for r in _collect_image_records(dir_or_manifest, limit, eras=eras, seed=seed)
    ]


def _load_full_rgb01(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return (np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).astype(np.float32)


def _load_mask01(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return np.clip(arr, 0.0, 1.0)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _center_crop_or_pad(arr: np.ndarray, crop_size: int, pad_val: float) -> np.ndarray:
    h, w = arr.shape[:2]
    cs = int(crop_size)
    if h >= cs and w >= cs:
        y0 = (h - cs) // 2
        x0 = (w - cs) // 2
        return arr[y0 : y0 + cs, x0 : x0 + cs]
    pad_h = max(0, cs - h)
    pad_w = max(0, cs - w)
    if arr.ndim == 2:
        return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=pad_val)[:cs, :cs]
    return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=pad_val)[:cs, :cs]


def _load_center_crop_rgb01(path: Path, crop_size: int) -> np.ndarray:
    return _center_crop_or_pad(_load_full_rgb01(path), crop_size, pad_val=0.95)


def _load_center_crop_mask01(path: Path, crop_size: int) -> np.ndarray:
    return _center_crop_or_pad(_load_mask01(path), crop_size, pad_val=0.0)


def _maybe_upload_eval_json(
    hf_target: str,
    out_json: str,
    *,
    dry_run: bool,
) -> Dict[str, Any]:
    """Optionally upload eval JSON to a Hugging Face dataset repo (graceful skip)."""
    target = str(hf_target or "").strip()
    if not target:
        return {"requested": False, "uploaded": False, "skipped": True, "reason": "unset"}
    if dry_run:
        return {
            "requested": True,
            "target": target,
            "uploaded": False,
            "skipped": True,
            "reason": "dry_run",
        }
    if not out_json or not Path(out_json).is_file():
        return {
            "requested": True,
            "target": target,
            "uploaded": False,
            "skipped": True,
            "reason": "no_out_json",
        }
    if ":" in target:
        repo_id, path_in_repo = target.split(":", 1)
    else:
        repo_id, path_in_repo = target, f"evals/{Path(out_json).name}"
    repo_id = repo_id.strip()
    path_in_repo = path_in_repo.strip().lstrip("/") or f"evals/{Path(out_json).name}"
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(out_json),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
        )
        return {
            "requested": True,
            "target": target,
            "repo_id": repo_id,
            "path_in_repo": path_in_repo,
            "uploaded": True,
            "skipped": False,
        }
    except Exception as exc:  # noqa: BLE001 - optional upload must degrade gracefully
        return {
            "requested": True,
            "target": target,
            "repo_id": repo_id,
            "path_in_repo": path_in_repo,
            "uploaded": False,
            "skipped": True,
            "reason": f"upload_failed: {exc}",
        }


def _build_dry_run_ribbonflow_page(
    size: int,
    sp: float,
    seed: int,
) -> dict[str, Any]:
    """Render a deterministic StrokeCanvas page with staves, notes, micro dots, and ledgers."""
    from hw_score_sim import ribbon_ductus as rd
    from hw_score_sim.stroke_engine import StrokeCanvas, draw_calligraphic_polyline, draw_staff_line

    h = max(128, int(size))
    w = max(128, int(size))
    rng = np.random.default_rng(int(seed))
    paper_base = np.array(
        [
            float(rng.uniform(0.90, 0.96)),
            float(rng.uniform(0.86, 0.93)),
            float(rng.uniform(0.77, 0.86)),
        ],
        dtype=np.float32,
    )
    paper = np.broadcast_to(paper_base[None, None, :], (h, w, 3)).copy()
    canvas = StrokeCanvas(
        w,
        h,
        bg_rgb=paper_base,
        rng=np.random.default_rng(int(seed) + 101),
        init_buf=paper.copy(),
        pre_composite_ink_field=True,
        track_micro_mask=True,
    )
    ink = np.array([0.22, 0.17, 0.13], dtype=np.float32)
    style_clean = {
        "wobble_px": 0.18,
        "tremor_px": 0.08,
        "staff_wobble_px": 0.12,
        "staff_tremor_px": 0.05,
        "ink_dropout": 0.0,
        "grain_strength": 0.04,
        "ink_pooling": 0.10,
        "ink_var": 0.02,
        "stroke_opacity": 0.92,
    }

    y_top = float(max(24, h // 4))
    x0 = float(max(12, w // 12))
    x1 = float(w - max(12, w // 12))
    for k in range(5):
        yk = y_top + k * float(sp)
        draw_staff_line(
            canvas,
            x0,
            x1,
            lambda x, y=yk: np.full_like(x, y, dtype=np.float64),
            ink,
            max(1.0, float(sp) * 0.095),
            style_clean,
        )

    # Noteheads, stems, and a beam
    n_notes = 4
    xs_notes = np.linspace(x0 + 2.2 * sp, x1 - 2.2 * sp, n_notes)
    stem_tops: list[tuple[float, float]] = []
    for idx, nx in enumerate(xs_notes):
        ny = y_top + float(rng.uniform(0.8, 3.2)) * float(sp)
        rx = max(2.5, 0.48 * float(sp))
        ry = max(2.0, 0.36 * float(sp))
        # Filled notehead patch
        bx0 = max(0, int(nx - rx - 1))
        bx1 = min(w, int(nx + rx + 2))
        by0 = max(0, int(ny - ry - 1))
        by1 = min(h, int(ny + ry + 2))
        yy, xx = np.ogrid[by0:by1, bx0:bx1]
        nh = (((xx - nx) / rx) ** 2 + ((yy - ny) / ry) ** 2 <= 1.0).astype(np.float32) * np.float32(0.95)
        canvas.composite_patch(bx0, by0, bx1, by1, nh, ink)
        sx = nx + rx * 0.85
        sy_top = max(8.0, ny - 2.4 * float(sp))
        stem_tops.append((sx, sy_top))
        stem_pts = np.array([[sx, ny], [sx, sy_top]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, stem_pts, ink, max(1.1, 0.11 * float(sp)), style_clean, kind="stem")
        # Staccato micro dot below each note
        with canvas.micro_component_scope():
            dy = min(h - 6, round(y_top + 4.9 * sp + (idx % 2) * 3))
            dx = max(4, min(w - 6, round(nx)))
            canvas.composite_patch(dx, dy, dx + 2, dy + 2, np.ones((2, 2), dtype=np.float32), ink)

    # Beam connecting first two stems
    beam_pts = np.array([stem_tops[0], stem_tops[1]], dtype=np.float64)
    draw_calligraphic_polyline(canvas, beam_pts, ink, max(2.2, 0.30 * float(sp)), style_clean, kind="beam")

    # Explicit horizontal ledger strokes below and above staff
    for lx_c, ly_off in ((xs_notes[0], -1.0 * sp), (xs_notes[-1], 5.0 * sp)):
        ly = float(np.clip(y_top + ly_off, 8.0, float(h - 8)))
        l_pts = np.array([[lx_c - 0.9 * sp, ly], [lx_c + 0.9 * sp, ly]], dtype=np.float64)
        draw_calligraphic_polyline(
            canvas, l_pts, ink, max(1.0, 0.095 * float(sp)), style_clean, kind="ledger"
        )

    # Second staff lower on canvas so patch16 finds plenty of ink-bearing and background patches
    y_bot = float(min(h - 4.5 * sp - 12.0, y_top + 7.2 * sp))
    if y_bot > y_top + 5.6 * sp:
        for k in range(5):
            yk = y_bot + k * float(sp)
            draw_staff_line(
                canvas,
                x0,
                x1,
                lambda x, y=yk: np.full_like(x, y, dtype=np.float64),
                ink,
                max(1.0, float(sp) * 0.095),
                style_clean,
            )

    field = canvas.extract_pre_composite_ink_field(sp=float(sp))
    d_0 = field["D_0"]
    spec_prof = field["spectral_profile"]
    raw_rgb = rd.recomposite_beer_lambert(paper, d_0, spec_prof)

    # Build a distinct textured reference crop (simulated archival grain/warmth, non-identical)
    real_rng = np.random.default_rng(int(seed) + 777)
    real_paper = paper.copy()
    real_paper += real_rng.normal(0.0, 0.018, size=real_paper.shape).astype(np.float32)
    real_paper = np.clip(real_paper - np.array([0.01, 0.02, 0.04], dtype=np.float32), 0.05, 1.0)
    d_real = np.clip(
        d_0 * real_rng.uniform(0.78, 1.22, size=d_0.shape).astype(np.float32),
        0.0,
        4.0,
    )
    real_rgb = rd.recomposite_beer_lambert(real_paper, d_real, spec_prof)

    return {
        "raw_rgb": raw_rgb,
        "real_rgb": real_rgb,
        "paper_rgb": paper,
        "d_0": d_0,
        "spectral_profile": spec_prof,
        "micro_mask": field["micro_mask"],
        "ribbon_mask": field["ribbon_mask"],
        "ribbon_radius_px": int(field["ribbon_radius_px"]),
        "ledger_mask": field["ledger_mask"],
        "staff_thin_mask": field["staff_thin_mask"],
        "stroke_mask": np.clip(d_0 / np.float32(0.60), 0.0, 1.0).astype(np.float32),
        "style": {"era": "19c", "ribbon_ductus_strength": 1.0},
    }


def _load_front_ink_separator(ckpt_path: str, device: torch.device) -> Any:
    from hw_score_sim import ribbonflow_s2r as rf

    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sep = rf.FrontInkSeparator(**payload.get("model_config", {})).to(device).eval()
    sep.load_state_dict(payload.get("ema_state_dict") or payload["model_state_dict"], strict=True)
    return sep


def _separate_rgb_for_ribbonflow(
    raw_rgb: np.ndarray,
    *,
    sp: float,
    separator: Any | None,
    device: torch.device,
    era_str: str = "19c",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from hw_score_sim import ribbon_ductus as rd
    from hw_score_sim import ribbonflow_s2r as rf

    sep_bl = rd.separate_beer_lambert_manuscript(raw_rgb, sp=float(sp))
    paper_rgb = sep_bl["paper_rgb"]
    spec_prof = sep_bl["spectral_profile"]
    if separator is None:
        return paper_rgb, sep_bl["D_ink"], spec_prof
    era_i = rf.resolve_era_idx(era_str)
    with torch.inference_mode():
        pt = torch.from_numpy(raw_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device=device, dtype=torch.float32)
        et = torch.tensor([era_i], device=device, dtype=torch.long)
        out = separator(pt, et)
        d_front = out["d_front_ink"][0, 0].detach().cpu().numpy().astype(np.float32)
        paper_pred = out["paper_rgb"][0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)
    return np.clip(paper_pred, 0.0, 1.0), np.maximum(d_front, 0.0), spec_prof


def _run_ribbonflow_s2r_eval(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    """Evaluate EXP-ITER49-06 RibbonFlow-S2R Phase 1c on real or --dry-run synthetic pages."""
    from hw_score_sim import ribbon_ductus as rd
    from hw_score_sim import ribbonflow_s2r as rf

    eff_n = (
        int(args.n_pages)
        if args.n_pages is not None
        else (2 if args.dry_run else int(args.n_samples))
    )
    if eff_n <= 0:
        raise ValueError(f"--n-pages / --n-samples must be > 0, got {eff_n}")

    sp_val = float(args.sp)
    ribbon_strength = float(np.clip(args.ribbon_strength, 0.0, 1.0))
    rf_ckpt = str(args.ribbonflow_ckpt or args.ckpt)
    eff_uniomr_ckpt = str(args.frozen_uniomr_ckpt or args.uniomr_ckpt)
    eff_halo_radius = (
        int(args.halo_radius)
        if args.halo_radius is not None
        else max(1, rd.compute_ribbon_radius_px(sp_val))
    )
    use_real_dirs = bool(args.sim_dir and args.real_dir)

    if not args.dry_run:
        if not use_real_dirs:
            raise ValueError("Provide --sim-dir and --real-dir for --mode ribbonflow_s2r (or use --dry-run).")
        if not rf_ckpt:
            raise ValueError("Provide --ribbonflow-ckpt for --mode ribbonflow_s2r (or use --dry-run).")

    random_init = False
    if rf_ckpt:
        rf_mod = rf.RibbonFlowPreCompositeModulator.from_checkpoint(
            rf_ckpt,
            device=str(device),
            ot_steps=int(args.ot_steps),
        )
    else:
        torch.manual_seed(int(args.seed))
        rf_net = rf.RibbonFlowS2RNet()
        rf_mod = rf.RibbonFlowPreCompositeModulator(
            rf_net,
            ot_steps=int(args.ot_steps),
            device="cpu",
        )
        random_init = True

    separator = (
        _load_front_ink_separator(args.separator_ckpt, device)
        if args.separator_ckpt
        else None
    )

    pages: list[dict[str, Any]] = []
    sim_records: list[dict[str, Any]] = []
    if use_real_dirs:
        sim_records = _collect_image_records(args.sim_dir, eff_n, seed=args.seed)
        real_records = _collect_image_records(
            args.real_dir, eff_n, eras=(args.real_era or None), seed=args.seed
        )
        if not sim_records or not real_records:
            raise ValueError(
                f"Need non-empty sim ({len(sim_records)}) and real ({len(real_records)}) image sets."
            )
        n = min(len(sim_records), len(real_records))
        sim_records = sim_records[:n]
        real_records = real_records[:n]
        for i in range(n):
            raw_crop = _load_center_crop_rgb01(sim_records[i]["image_path"], args.crop_size)
            real_crop = _load_center_crop_rgb01(real_records[i]["image_path"], args.crop_size)
            era_str = str((sim_records[i].get("row") or {}).get("era") or "19c")
            paper_rgb, d_0, spec_prof = _separate_rgb_for_ribbonflow(
                raw_crop, sp=sp_val, separator=separator, device=device, era_str=era_str
            )
            mp = sim_records[i]["mask_path"]
            explicit_micro = (
                _load_center_crop_mask01(mp, args.crop_size) > 0.25 if mp is not None else None
            )
            eff_micro = rd.detect_micro_components_np(d_0, sp_val, explicit_micro)
            r = rd.compute_ribbon_radius_px(sp_val)
            omega = rd.binary_dilate_disk_np(d_0 > 1e-4, r)
            stroke_mask = (
                _load_center_crop_mask01(mp, args.crop_size)
                if mp is not None
                else np.clip(d_0 / np.float32(0.60), 0.0, 1.0).astype(np.float32)
            )
            pages.append(
                {
                    "raw_rgb": raw_crop,
                    "real_rgb": real_crop,
                    "paper_rgb": paper_rgb,
                    "d_0": d_0,
                    "spectral_profile": spec_prof,
                    "micro_mask": eff_micro,
                    "ribbon_mask": omega,
                    "ribbon_radius_px": int(r),
                    "ledger_mask": None,
                    "staff_thin_mask": None,
                    "stroke_mask": stroke_mask,
                    "style": {"era": era_str, "ribbon_ductus_strength": ribbon_strength},
                }
            )
    else:
        synth_size = min(int(args.crop_size), 256)
        for i in range(eff_n):
            pages.append(_build_dry_run_ribbonflow_page(synth_size, sp_val, int(args.seed) + i))
        n = len(pages)

    raw_sim_crops: list[np.ndarray] = []
    real_crops: list[np.ndarray] = []
    refined_rf_crops: list[np.ndarray] = []
    rf_audits: list[dict[str, Any]] = []
    proc_crops: list[np.ndarray] = []
    proc_audits: list[dict[str, Any]] = []

    cfg_proc = rd.RibbonDuctusConfig(strength=ribbon_strength)
    for i, pg in enumerate(pages):
        d_0 = pg["d_0"]
        eff_micro = pg["micro_mask"]
        ctx = rd.PreCompositeInkContext(
            sp=sp_val,
            seed=int(args.seed) + i,
            style=pg["style"],
            paper_rgb=pg["paper_rgb"],
            spectral_profile=pg["spectral_profile"],
            ribbon_radius_px=int(pg["ribbon_radius_px"]),
            micro_mask=eff_micro,
            ribbon_mask=pg["ribbon_mask"],
            strength=ribbon_strength,
            ledger_mask=pg["ledger_mask"],
            staff_thin_mask=pg["staff_thin_mask"],
        )
        d_rf = rf_mod(d_0, eff_micro, ctx)
        rgb_rf = rd.recomposite_beer_lambert(pg["paper_rgb"], d_rf, pg["spectral_profile"])
        audit_rf = audit_zero_drift_geometry(
            pg["stroke_mask"],
            rgb_rf,
            halo_radius=eff_halo_radius,
            fg_threshold=float(args.fg_threshold),
            min_fg_recall=float(args.min_fg_recall),
        )
        audit_rf["ledger_pixels"] = int(np.sum(pg["ledger_mask"])) if pg["ledger_mask"] is not None else 0
        audit_rf["staff_thin_pixels"] = (
            int(np.sum(pg["staff_thin_mask"])) if pg["staff_thin_mask"] is not None else 0
        )
        audit_rf["modulator_bg_spurious_blobs"] = int(rf_mod.last_diagnostics.get("bg_spurious_blobs", 0))
        audit_rf["modulator_erased_micro_components"] = int(
            rf_mod.last_diagnostics.get("erased_micro_components", 0)
        )
        raw_sim_crops.append(pg["raw_rgb"])
        real_crops.append(pg["real_rgb"])
        refined_rf_crops.append(rgb_rf)
        rf_audits.append(audit_rf)

        if args.compare_procedural_ribbon_ductus:
            d_proc, diag_proc = rd.apply_ribbon_ductus_modulator(
                d_0, eff_micro, ctx, cfg_proc, return_diagnostics=True
            )
            rgb_proc = rd.recomposite_beer_lambert(pg["paper_rgb"], d_proc, pg["spectral_profile"])
            audit_proc = audit_zero_drift_geometry(
                pg["stroke_mask"],
                rgb_proc,
                halo_radius=eff_halo_radius,
                fg_threshold=float(args.fg_threshold),
                min_fg_recall=float(args.min_fg_recall),
            )
            audit_proc["modulator_bg_spurious_blobs"] = int(diag_proc.get("bg_spurious_blobs", 0))
            audit_proc["modulator_erased_micro_components"] = int(
                diag_proc.get("erased_micro_components", 0)
            )
            proc_crops.append(rgb_proc)
            proc_audits.append(audit_proc)

    total_erased_micro = sum(a["erased_micro_components"] for a in rf_audits)
    total_erased_comp = sum(a["erased_components"] for a in rf_audits)
    total_spurious_blobs = sum(a["bg_spurious_blobs"] for a in rf_audits)
    min_fg_recall = min(a["fg_pixel_recall"] for a in rf_audits)
    zero_drift_passed = all(a["passed"] for a in rf_audits)

    patch16_report = compute_patch16_antifingerprint_auc(
        real_crops=real_crops,
        raw_sim_crops=raw_sim_crops,
        refined_sim_crops=refined_rf_crops,
        seed=args.seed,
    )

    if eff_uniomr_ckpt:
        if use_real_dirs:
            def _iter_raw_full() -> Iterable[np.ndarray]:
                for rec in sim_records:
                    yield _load_full_rgb01(rec["image_path"])

            def _iter_refined_full() -> Iterable[np.ndarray]:
                for i, rec in enumerate(sim_records):
                    raw_full = _load_full_rgb01(rec["image_path"])
                    era_str = str((rec.get("row") or {}).get("era") or "19c")
                    paper_rgb, d_0, spec_prof = _separate_rgb_for_ribbonflow(
                        raw_full, sp=sp_val, separator=separator, device=device, era_str=era_str
                    )
                    mp = rec["mask_path"]
                    exp_micro = _load_mask01(mp) > 0.25 if mp is not None else None
                    eff_micro = rd.detect_micro_components_np(d_0, sp_val, exp_micro)
                    r = rd.compute_ribbon_radius_px(sp_val)
                    omega = rd.binary_dilate_disk_np(d_0 > 1e-4, r)
                    ctx = rd.PreCompositeInkContext(
                        sp=sp_val,
                        seed=int(args.seed) + i,
                        style={"era": era_str, "ribbon_ductus_strength": ribbon_strength},
                        paper_rgb=paper_rgb,
                        spectral_profile=spec_prof,
                        ribbon_radius_px=int(r),
                        micro_mask=eff_micro,
                        ribbon_mask=omega,
                        strength=ribbon_strength,
                    )
                    d_rf = rf_mod(d_0, eff_micro, ctx)
                    yield rd.recomposite_beer_lambert(paper_rgb, d_rf, spec_prof)

            uniomr_report = evaluate_uniomr_token_agreement(
                raw_images=_iter_raw_full(),
                refined_images=_iter_refined_full(),
                uniomr_ckpt=eff_uniomr_ckpt,
                max_delta_ser=args.max_delta_ser,
                device=str(device),
            )
        else:
            uniomr_report = evaluate_uniomr_token_agreement(
                raw_images=raw_sim_crops,
                refined_images=refined_rf_crops,
                uniomr_ckpt=eff_uniomr_ckpt,
                max_delta_ser=args.max_delta_ser,
                device=str(device),
            )
        uniomr_report["uniomr_delta_ser"] = uniomr_report.get("delta_ser")
        uniomr_report["uniomr_skipped"] = False
    else:
        uniomr_report = {
            "enabled": False,
            "passed": True,
            "delta_ser": None,
            "uniomr_delta_ser": None,
            "uniomr_skipped": True,
        }

    zero_drift_gate: dict[str, Any] = {
        "passed": bool(zero_drift_passed),
        "halo_radius": int(eff_halo_radius),
        "min_fg_recall_thresh": float(args.min_fg_recall),
        "fg_threshold": float(args.fg_threshold),
        "min_fg_pixel_recall": round(float(min_fg_recall), 6),
        "total_erased_components": int(total_erased_comp),
        "total_erased_micro_components": int(total_erased_micro),
        "total_bg_spurious_blobs": int(total_spurious_blobs),
        "per_sample": rf_audits,
    }

    report: dict[str, Any] = {
        "mode": "ribbonflow_s2r",
        "dry_run": bool(args.dry_run),
        "random_init_weights": bool(random_init),
        "synthetic_dry_run_pages": bool(not use_real_dirs),
        "ckpt": rf_ckpt if rf_ckpt else None,
        "separator_ckpt": str(args.separator_ckpt) if args.separator_ckpt else None,
        "ot_steps": int(args.ot_steps),
        "n_samples": int(n),
        "n_pages": int(n),
        "bg_spurious_blobs": int(total_spurious_blobs),
        "erased_micro_components": int(total_erased_micro),
        "min_fg_pixel_recall": round(float(min_fg_recall), 6),
        "uniomr_delta_ser": uniomr_report["delta_ser"],
        "uniomr_skipped": bool(uniomr_report["uniomr_skipped"]),
        "zero_drift_gate": zero_drift_gate,
        "patch16_antifingerprint": patch16_report,
        "uniomr_token_agreement": uniomr_report,
        "overall_passed": bool(zero_drift_passed and uniomr_report["passed"]),
    }

    if args.retrain_ink_bearing_patch16_auc:
        ink_sub = patch16_report["ink_bearing"]
        report["retrain_ink_bearing_patch16_auc"] = {
            "enabled": True,
            "n_patches_per_domain": int(ink_sub["n_patches_per_domain"]),
            "insufficient_patches": bool(ink_sub["insufficient_patches"]),
            "auc_before": ink_sub["auc_before"],
            "auc_after_frozen": ink_sub["auc_after_frozen"],
            "auc_after_retrained": ink_sub["auc_after_retrained"],
            "auc_delta_retrained": ink_sub["auc_delta_retrained"],
        }

    if args.compare_procedural_ribbon_ductus:
        proc_erased_micro = sum(a["erased_micro_components"] for a in proc_audits)
        proc_erased_comp = sum(a["erased_components"] for a in proc_audits)
        proc_spurious_blobs = sum(a["bg_spurious_blobs"] for a in proc_audits)
        proc_min_fg_recall = min(a["fg_pixel_recall"] for a in proc_audits)
        proc_passed = all(a["passed"] for a in proc_audits)
        proc_patch16 = compute_patch16_antifingerprint_auc(
            real_crops=real_crops,
            raw_sim_crops=raw_sim_crops,
            refined_sim_crops=proc_crops,
            seed=args.seed,
        )
        rf_ink_auc = float(patch16_report["ink_bearing"]["auc_after_retrained"])
        proc_ink_auc = float(proc_patch16["ink_bearing"]["auc_after_retrained"])
        report["procedural_ribbon_ductus_comparison"] = {
            "bg_spurious_blobs": int(proc_spurious_blobs),
            "erased_micro_components": int(proc_erased_micro),
            "min_fg_pixel_recall": round(float(proc_min_fg_recall), 6),
            "zero_drift_gate": {
                "passed": bool(proc_passed),
                "min_fg_pixel_recall": round(float(proc_min_fg_recall), 6),
                "total_erased_components": int(proc_erased_comp),
                "total_erased_micro_components": int(proc_erased_micro),
                "total_bg_spurious_blobs": int(proc_spurious_blobs),
                "per_sample": proc_audits,
            },
            "patch16_antifingerprint": proc_patch16,
            "delta_vs_procedural": {
                "auc_retrained_diff": round(
                    float(patch16_report["auc_after_retrained"])
                    - float(proc_patch16["auc_after_retrained"]),
                    4,
                ),
                "ink_bearing_auc_retrained_diff": round(rf_ink_auc - proc_ink_auc, 4),
                "min_fg_pixel_recall_diff": round(float(min_fg_recall - proc_min_fg_recall), 6),
                "bg_spurious_blobs_diff": int(total_spurious_blobs - proc_spurious_blobs),
                "erased_micro_components_diff": int(total_erased_micro - proc_erased_micro),
            },
        }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["hf_upload"] = _maybe_upload_eval_json(
        args.hf_upload_eval,
        args.out_json,
        dry_run=bool(args.dry_run),
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-Drift & Anti-Fingerprint Proof Gate for EpeInkRefiner / CUT-RISM / RibbonFlow-S2R"
    )
    p.add_argument(
        "--mode",
        type=str,
        choices=["auto", "epe_ink_refiner", "cut_rism", "ribbonflow_s2r"],
        default="auto",
        help="Evaluation mode (auto detects --ckpt vs --cut-ckpt vs --ribbonflow-ckpt)",
    )
    p.add_argument(
        "--ckpt",
        type=str,
        required=False,
        default="",
        help="Path to trained EpeInkRefiner (or RibbonFlow) checkpoint (.pt)",
    )
    p.add_argument(
        "--cut-ckpt",
        type=str,
        required=False,
        default="",
        help="Path to trained CUT-RISM generator checkpoint (.pt)",
    )
    p.add_argument(
        "--ribbonflow-ckpt",
        type=str,
        required=False,
        default="",
        help="Path to trained RibbonFlow-S2R EMA checkpoint (.pt)",
    )
    p.add_argument(
        "--separator-ckpt",
        type=str,
        required=False,
        default="",
        help="Optional FrontInkSeparator checkpoint (.pt) for ribbonflow_s2r",
    )
    p.add_argument("--ot-steps", type=int, default=4, help="Euler OT integration steps for ribbonflow_s2r")
    p.add_argument("--sp", type=float, default=12.0, help="Estimated staff space in px for ribbonflow_s2r")
    p.add_argument(
        "--ribbon-strength",
        type=float,
        default=1.0,
        help="Ribbon modulation strength in [0, 1] for ribbonflow_s2r",
    )
    p.add_argument(
        "--sim-dir",
        type=str,
        required=False,
        default="",
        help="Directory or JSONL manifest of raw hw-score-sim images",
    )
    p.add_argument(
        "--real-dir",
        type=str,
        required=False,
        default="",
        help="Directory or JSONL manifest of held-out real HW images",
    )
    p.add_argument(
        "--real-era",
        type=str,
        default="",
        help="Optional comma-separated era filter for --real-dir manifest (e.g. '<=18c,19c')",
    )
    p.add_argument("--out-json", type=str, default="", help="Optional path to write JSON evaluation report")
    p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--n-pages", type=int, default=None, help="Alias/override for --n-samples")
    p.add_argument("--crop-size", type=int, default=512)
    p.add_argument(
        "--halo-radius",
        type=int,
        default=None,
        help="Override halo radius for Zero-Drift audit (default: cfg.halo_radius for --ckpt, 4 for --cut-ckpt)",
    )
    p.add_argument(
        "--min-fg-recall",
        type=float,
        default=0.995,
        help="Minimum foreground pixel recall required by Zero-Drift gate (default: 0.995)",
    )
    p.add_argument(
        "--fg-threshold",
        type=float,
        default=0.25,
        help="Soft foreground mask threshold in [0, 1] preserving anti-aliased hairlines (default: 0.25)",
    )
    p.add_argument("--device", type=str, choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument(
        "--uniomr-ckpt",
        type=str,
        default="",
        help="Optional frozen UniOMR ckpt for full-page delta-SER <= 2% gate",
    )
    p.add_argument("--frozen-uniomr-ckpt", type=str, default="", help="Alias/override for --uniomr-ckpt")
    p.add_argument(
        "--compare-procedural-ribbon-ductus",
        action="store_true",
        help="Compare side-by-side vs procedural ribbon_ductus on the same pages",
    )
    p.add_argument(
        "--retrain-ink-bearing-patch16-auc",
        action="store_true",
        help="Explicitly report retrained ink_bearing patch16 ROC-AUC",
    )
    p.add_argument(
        "--hf-upload-eval",
        type=str,
        default="",
        help="Optional HF dataset target repo[:path_in_repo] (gracefully skipped when unset or --dry-run)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast CPU smoke test (defaults to n=2; zero fake UniOMR metrics)",
    )
    p.add_argument("--max-delta-ser", type=float, default=0.02)
    p.add_argument(
        "--max-side",
        type=int,
        default=2480,
        help="Max side for full-page translation before tiled blending",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def run_eval(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_argparser().parse_args(argv)
    mode = str(args.mode)
    if mode == "auto":
        if args.ribbonflow_ckpt and not args.ckpt and not args.cut_ckpt:
            mode = "ribbonflow_s2r"
        elif bool(args.ckpt) == bool(args.cut_ckpt):
            raise ValueError("Provide exactly one of --ckpt (EpeInkRefiner) or --cut-ckpt (CUT-RISM).")
        else:
            mode = "cut_rism" if args.cut_ckpt else "epe_ink_refiner"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if mode == "ribbonflow_s2r":
        return _run_ribbonflow_s2r_eval(args, device)

    if mode == "epe_ink_refiner" and not args.ckpt:
        raise ValueError("Provide --ckpt for --mode epe_ink_refiner.")
    if mode == "cut_rism" and not args.cut_ckpt:
        raise ValueError("Provide --cut-ckpt for --mode cut_rism.")
    if args.ckpt and args.cut_ckpt:
        raise ValueError("Provide exactly one of --ckpt (EpeInkRefiner) or --cut-ckpt (CUT-RISM).")
    if not args.sim_dir or not args.real_dir:
        raise ValueError("Provide both --sim-dir and --real-dir.")

    eff_n = (
        int(args.n_pages)
        if args.n_pages is not None
        else (2 if args.dry_run else int(args.n_samples))
    )
    eff_uniomr_ckpt = str(args.frozen_uniomr_ckpt or args.uniomr_ckpt)

    use_cut = mode == "cut_rism"
    epe_model: Optional[EpeInkRefiner] = None
    epe_cfg: Optional[EpeInkRefinerConfig] = None
    cut_gen: Any = None
    cut_cfg: Any = None
    train_cut_rism: Any = None

    if use_cut:
        _ensure_mvd_on_sys_path()
        import train_cut_rism as _tcr  # type: ignore[import-not-found]

        train_cut_rism = _tcr
        cut_gen, cut_cfg, _ = train_cut_rism.load_generator_from_checkpoint(args.cut_ckpt, device=device)
        eff_halo_radius = int(args.halo_radius) if args.halo_radius is not None else 4
        bg_kernel = int(getattr(cut_cfg, "ink_bg_kernel", 31))
    else:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        epe_cfg = EpeInkRefinerConfig(**ckpt["config"])
        epe_model = EpeInkRefiner(epe_cfg).to(device).eval()
        epe_model.load_state_dict(ckpt["model_state_dict"])
        eff_halo_radius = int(args.halo_radius) if args.halo_radius is not None else int(epe_cfg.halo_radius)
        bg_kernel = 31

    sim_records = _collect_image_records(args.sim_dir, eff_n, seed=args.seed)
    real_records = _collect_image_records(
        args.real_dir, eff_n, eras=(args.real_era or None), seed=args.seed
    )
    if not sim_records or not real_records:
        raise ValueError(f"Need non-empty sim ({len(sim_records)}) and real ({len(real_records)}) image sets.")

    n = min(len(sim_records), len(real_records))
    sim_records = sim_records[:n]
    real_records = real_records[:n]

    raw_sim_crops = [_load_center_crop_rgb01(r["image_path"], args.crop_size) for r in sim_records]
    real_crops = [_load_center_crop_rgb01(r["image_path"], args.crop_size) for r in real_records]
    refined_sim_crops: List[np.ndarray] = []
    drift_audits: List[Dict[str, Any]] = []
    crop_drifts_px: List[float] = []
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8

    for i in range(n):
        mp = sim_records[i]["mask_path"]
        mask_crop = (
            _load_center_crop_mask01(mp, args.crop_size)
            if mp is not None
            else extract_soft_stroke_mask_np(raw_sim_crops[i])
        )
        if use_cut:
            src_t = torch.from_numpy(raw_sim_crops[i].transpose(2, 0, 1)).float()
            out_t = train_cut_rism.translate_tensor_fullpage(
                cut_gen,
                src_t,
                max_side=int(args.max_side),
                use_bf16=use_bf16,
            )
            drift_px = float(
                train_cut_rism.measure_vertical_ink_drift_px(
                    src_t.unsqueeze(0), out_t.unsqueeze(0), bg_kernel=bg_kernel
                )
            )
            crop_drifts_px.append(drift_px)
            refined = out_t.detach().float().cpu().numpy().transpose(1, 2, 0)
            refined = np.clip(refined, 0.0, 1.0).astype(np.float32)
        else:
            assert epe_model is not None
            refined = epe_model.refine_numpy(mask_crop, real_crops[i], seed=args.seed + i)

        refined_sim_crops.append(refined)
        audit = audit_zero_drift_geometry(
            mask_crop,
            refined,
            halo_radius=eff_halo_radius,
            fg_threshold=float(args.fg_threshold),
            min_fg_recall=float(args.min_fg_recall),
        )
        if use_cut:
            audit["vertical_drift_px"] = round(crop_drifts_px[-1], 4)
        drift_audits.append(audit)

    total_erased_micro = sum(a["erased_micro_components"] for a in drift_audits)
    total_erased_comp = sum(a["erased_components"] for a in drift_audits)
    total_spurious_blobs = sum(a["bg_spurious_blobs"] for a in drift_audits)
    min_fg_recall = min(a["fg_pixel_recall"] for a in drift_audits)
    zero_drift_passed = all(a["passed"] for a in drift_audits)

    patch16_report = compute_patch16_antifingerprint_auc(
        real_crops=real_crops,
        raw_sim_crops=raw_sim_crops,
        refined_sim_crops=refined_sim_crops,
        seed=args.seed,
    )

    if eff_uniomr_ckpt:
        def _iter_raw_full() -> Iterable[np.ndarray]:
            for r in sim_records:
                yield _load_full_rgb01(r["image_path"])

        def _iter_refined_full() -> Iterable[np.ndarray]:
            for i, r in enumerate(sim_records):
                raw_full = _load_full_rgb01(r["image_path"])
                if use_cut:
                    src_t = torch.from_numpy(raw_full.transpose(2, 0, 1)).float()
                    out_t = train_cut_rism.translate_tensor_fullpage(
                        cut_gen,
                        src_t,
                        max_side=int(args.max_side),
                        use_bf16=use_bf16,
                    )
                    yield np.clip(out_t.detach().float().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0).astype(
                        np.float32
                    )
                else:
                    assert epe_model is not None
                    mp = r["mask_path"]
                    mask_full = _load_mask01(mp) if mp is not None else extract_soft_stroke_mask_np(raw_full)
                    yield _refine_epe_fullpage(
                        epe_model,
                        mask_full,
                        real_crops[i],
                        max_side=min(int(args.max_side), 1024),
                        seed=args.seed + i,
                    )

        uniomr_report = evaluate_uniomr_token_agreement(
            raw_images=_iter_raw_full(),
            refined_images=_iter_refined_full(),
            uniomr_ckpt=eff_uniomr_ckpt,
            max_delta_ser=args.max_delta_ser,
            device=str(device),
        )
    else:
        uniomr_report = {"enabled": False, "passed": True, "delta_ser": None}

    zero_drift_gate: dict[str, Any] = {
        "passed": bool(zero_drift_passed),
        "halo_radius": int(eff_halo_radius),
        "min_fg_recall_thresh": float(args.min_fg_recall),
        "fg_threshold": float(args.fg_threshold),
        "min_fg_pixel_recall": round(float(min_fg_recall), 6),
        "total_erased_components": int(total_erased_comp),
        "total_erased_micro_components": int(total_erased_micro),
        "total_bg_spurious_blobs": int(total_spurious_blobs),
        "per_sample": drift_audits,
    }
    if use_cut and crop_drifts_px:
        zero_drift_gate["mean_vertical_drift_px"] = round(float(np.mean(crop_drifts_px)), 4)
        zero_drift_gate["max_vertical_drift_px"] = round(float(np.max(crop_drifts_px)), 4)

    report = {
        "mode": "cut_rism" if use_cut else "epe_ink_refiner",
        "ckpt": str(args.cut_ckpt if use_cut else args.ckpt),
        "n_samples": n,
        "zero_drift_gate": zero_drift_gate,
        "patch16_antifingerprint": patch16_report,
        "uniomr_token_agreement": uniomr_report,
        "overall_passed": bool(zero_drift_passed and uniomr_report["passed"]),
    }

    if args.retrain_ink_bearing_patch16_auc:
        ink_sub = patch16_report["ink_bearing"]
        report["retrain_ink_bearing_patch16_auc"] = {
            "enabled": True,
            "n_patches_per_domain": int(ink_sub["n_patches_per_domain"]),
            "insufficient_patches": bool(ink_sub["insufficient_patches"]),
            "auc_before": ink_sub["auc_before"],
            "auc_after_frozen": ink_sub["auc_after_frozen"],
            "auc_after_retrained": ink_sub["auc_after_retrained"],
            "auc_delta_retrained": ink_sub["auc_delta_retrained"],
        }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.hf_upload_eval:
        report["hf_upload"] = _maybe_upload_eval_json(
            args.hf_upload_eval,
            args.out_json,
            dry_run=bool(args.dry_run),
        )
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    report = run_eval()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
