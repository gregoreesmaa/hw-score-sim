r"""Zero-Drift & Anti-Fingerprint Proof Gate for EpeInkRefiner POC.

Evaluates a trained `EpeInkRefiner` checkpoint on held-out `hw-score-sim` vs
real HW crops across three proof gates:
  1. Model-Free Foreground Recall & Background Spurious-Ink Audit:
     - Verifies 0 erased micro-components (dots, accidentals, ledger lines) on
       `stroke_mask > 0.5` and 0 phantom ink blobs outside `dilate(stroke_mask)`.
  2. Patch-16 Anti-Fingerprint AUC (Before vs After Refinement):
     - Measures 16x16 forensic patch ROC-AUC separating held-out real HW from
       raw `hw-score-sim` (`auc_before`) vs refined `hw-score-sim`
       (`auc_after_frozen` and `auc_after_retrained`).
  3. Optional `--uniomr-ckpt` Frozen-UniOMR Token Agreement Hook:
     - Compares frozen `UniOMR` token predictions on raw vs refined `hw-score-sim`
       and asserts `delta_ser <= 0.02` (2%).

Usage:
    python scripts/eval_ink_refiner_poc.py \
        --ckpt D:\tmp\epe_ink_refiner_run1\ckpt_latest.pt \
        --sim-dir D:\tmp\exp_d15_unpacked\pages \
        --real-dir D:\tmp\unlabeled-10k-real\rism_hw \
        --out-json D:\tmp\epe_ink_refiner_poc_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label as cc_label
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
    inverse_binarize_real_hw_np,
)


def _to_luma01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3:
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")


# ---------------------------------------------------------------------------
# Gate 1: Model-Free Foreground Recall & Background Spurious-Ink Audit
# ---------------------------------------------------------------------------


def audit_zero_drift_geometry(
    stroke_mask: np.ndarray,
    refined_rgb: np.ndarray,
    halo_radius: int = 3,
    fg_threshold: float = 0.5,
    fg_contrast_min: float = 0.08,
    bg_ink_thresh: float = 0.20,
    micro_max_area: int = 25,
    min_blob_area: int = 1,
) -> Dict[str, Any]:
    """Model-free geometric zero-drift audit on a single (stroke_mask, refined_rgb) pair.

    Checks:
      - Zero erased foreground components (especially micro-components <= 25 px:
        staccato dots, flats/sharps, short ledger lines).
      - Foreground pixel recall >= 0.99.
      - Zero phantom ink blobs outside `dilate(stroke_mask, halo_radius)`.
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
    if np.any(outside):
        paper_med = float(np.median(luma[outside]))
    else:
        paper_med = float(np.percentile(luma, 90.0))

    # Foreground pixel & connected-component recall
    fg_pixels = int(fg.sum())
    retained_mask = luma < (paper_med - float(fg_contrast_min))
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

    # Background spurious-ink audit outside halo
    if np.any(outside):
        bg_max_contrast_dev = float(np.max(np.abs(luma[outside] - paper_med)))
        spurious_mask = outside & (luma < (paper_med - float(bg_ink_thresh)))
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
        and fg_pixel_recall >= 0.99
    )

    return {
        "passed": bool(passed),
        "paper_median_luma": round(paper_med, 4),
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


def _extract_patch16_features(
    crops: Sequence[np.ndarray],
    patches_per_crop: int = 24,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Extract forensic 16x16 patch feature vectors (normalized pixels + gradient/Laplacian stats)."""
    if rng is None:
        rng = np.random.default_rng(42)
    ps = 16
    feats: List[np.ndarray] = []

    for img in crops:
        g = _to_luma01(img)
        h, w = g.shape
        if h < ps or w < ps:
            continue
        collected = 0
        max_tries = patches_per_crop * 12
        tries = 0
        while collected < patches_per_crop and tries < max_tries:
            tries += 1
            y0 = int(rng.integers(0, h - ps + 1))
            x0 = int(rng.integers(0, w - ps + 1))
            p = g[y0 : y0 + ps, x0 : x0 + ps]
            # Prefer ink-bearing patches, fall back after half tries
            if tries < max_tries // 2 and float(p.max() - p.min()) < 0.08:
                continue
            gx = np.diff(p, axis=1)
            gy = np.diff(p, axis=0)
            gmag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2 + 1e-8)
            lap = np.abs(
                p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
            )
            p_norm = (p - p.mean()) / max(float(p.std()), 1e-3)
            # Compact forensic descriptor: 4x4 pooled patch + grad/lap percentiles + intensity moments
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
            feats.append(np.concatenate([p_pool.astype(np.float32), stats], axis=0))
            collected += 1

    if not feats:
        return np.zeros((0, 27), dtype=np.float32)
    return np.stack(feats, axis=0).astype(np.float32)


def compute_patch16_antifingerprint_auc(
    real_crops: Sequence[np.ndarray],
    raw_sim_crops: Sequence[np.ndarray],
    refined_sim_crops: Sequence[np.ndarray],
    patches_per_crop: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Patch-16 Anti-Fingerprint ROC-AUC before vs after refinement.

    Lower AUC (closer to 0.50) means refined synthetic crops are harder for a
    16x16 forensic patch classifier to distinguish from held-out real HW crops.
    """
    rng = np.random.default_rng(seed)
    f_real = _extract_patch16_features(real_crops, patches_per_crop=patches_per_crop, rng=rng)
    f_raw = _extract_patch16_features(raw_sim_crops, patches_per_crop=patches_per_crop, rng=rng)
    f_ref = _extract_patch16_features(refined_sim_crops, patches_per_crop=patches_per_crop, rng=rng)

    n = min(len(f_real), len(f_raw), len(f_ref))
    if n < 8:
        return {
            "n_patches_per_domain": int(n),
            "auc_before": 0.5,
            "auc_after_frozen": 0.5,
            "auc_after_retrained": 0.5,
            "auc_delta_frozen": 0.0,
            "auc_delta_retrained": 0.0,
        }

    f_real = f_real[:n]
    f_raw = f_raw[:n]
    f_ref = f_ref[:n]

    split = max(4, int(n * 0.6))
    r_tr, r_va = f_real[:split], f_real[split:]
    raw_tr, raw_va = f_raw[:split], f_raw[split:]
    ref_tr, ref_va = f_ref[:split], f_ref[split:]

    # 1. Detector trained on Real vs Raw Sim
    clf_raw = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    x_tr_raw = np.concatenate([r_tr, raw_tr], axis=0)
    y_tr_raw = np.concatenate([np.ones(len(r_tr)), np.zeros(len(raw_tr))], axis=0)
    clf_raw.fit(x_tr_raw, y_tr_raw)

    x_va_raw = np.concatenate([r_va, raw_va], axis=0)
    y_va = np.concatenate([np.ones(len(r_va)), np.zeros(len(raw_va))], axis=0)
    auc_before = float(roc_auc_score(y_va, clf_raw.predict_proba(x_va_raw)[:, 1]))

    # Frozen raw-trained detector evaluated on Real vs Refined Sim
    x_va_ref = np.concatenate([r_va, ref_va], axis=0)
    auc_after_frozen = float(roc_auc_score(y_va, clf_raw.predict_proba(x_va_ref)[:, 1]))

    # 2. Freshly retrained detector on Real vs Refined Sim
    clf_ref = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    x_tr_ref = np.concatenate([r_tr, ref_tr], axis=0)
    clf_ref.fit(x_tr_ref, y_tr_raw)
    auc_after_retrained = float(roc_auc_score(y_va, clf_ref.predict_proba(x_va_ref)[:, 1]))

    return {
        "n_patches_per_domain": int(n),
        "auc_before": round(auc_before, 4),
        "auc_after_frozen": round(auc_after_frozen, 4),
        "auc_after_retrained": round(auc_after_retrained, 4),
        "auc_delta_frozen": round(auc_after_frozen - auc_before, 4),
        "auc_delta_retrained": round(auc_after_retrained - auc_before, 4),
    }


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


def _build_uniomr_decoder(uniomr_ckpt: str, device: str = "cpu") -> Callable[[np.ndarray], List[str]]:
    """Load frozen UniOMR model from checkpoint path for token-agreement scoring."""
    ckpt_path = Path(uniomr_ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"UniOMR checkpoint not found: {ckpt_path}")

    # Probe sibling sheet-music-converter/tmp-train/mvd for UniOMR loader
    mvd_dir = Path(__file__).resolve().parents[2] / "sheet-music-converter" / "tmp-train" / "mvd"
    if mvd_dir.exists() and str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))

    try:
        from eval_uni_suite31 import load_model_and_vocab, greedy_decode_image  # type: ignore[import-not-found]
    except Exception as exc:
        raise ImportError(
            "Unable to import UniOMR decoder (`eval_uni_suite31.load_model_and_vocab`). "
            f"Ensure `sheet-music-converter/tmp-train/mvd` is accessible. Root error: {exc}"
        ) from exc

    model, vocab, cfg = load_model_and_vocab(str(ckpt_path), device=device)
    model.eval()

    def _decode(rgb01: np.ndarray) -> List[str]:
        u8 = np.clip(np.round(rgb01 * 255.0), 0, 255).astype(np.uint8)
        pil_im = Image.fromarray(u8, mode="RGB")
        text = greedy_decode_image(model, vocab, pil_im, cfg=cfg, device=device)
        return str(text).split()

    return _decode


def evaluate_uniomr_token_agreement(
    raw_images: Sequence[np.ndarray],
    refined_images: Sequence[np.ndarray],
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
# CLI Driver
# ---------------------------------------------------------------------------


def _collect_image_paths(dir_or_manifest: str, limit: int) -> List[Path]:
    p = Path(dir_or_manifest)
    paths: List[Path] = []
    if p.is_file() and p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw = (
                    row.get("real_rgb_path")
                    or row.get("real_path")
                    or row.get("image_path")
                    or row.get("path")
                )
                if raw:
                    rp = Path(raw)
                    rp = rp if rp.is_absolute() else (p.parent / rp)
                    if rp.exists():
                        paths.append(rp)
    elif p.is_dir():
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            paths.extend(sorted(p.rglob(ext)))
    return paths[:limit]


def _load_center_crop_rgb01(path: Path, crop_size: int) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    cs = int(crop_size)
    if h >= cs and w >= cs:
        y0 = (h - cs) // 2
        x0 = (w - cs) // 2
        return arr[y0 : y0 + cs, x0 : x0 + cs]
    pad_h = max(0, cs - h)
    pad_w = max(0, cs - w)
    return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0.95)[:cs, :cs]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-Drift & Anti-Fingerprint Proof Gate for EpeInkRefiner")
    p.add_argument("--ckpt", type=str, required=True, help="Path to trained EpeInkRefiner checkpoint (.pt)")
    p.add_argument("--sim-dir", type=str, required=True, help="Directory or JSONL manifest of raw hw-score-sim images")
    p.add_argument("--real-dir", type=str, required=True, help="Directory or JSONL manifest of held-out real HW images")
    p.add_argument("--out-json", type=str, default="", help="Optional path to write JSON evaluation report")
    p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--crop-size", type=int, default=512)
    p.add_argument("--device", type=str, choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--uniomr-ckpt", type=str, default="", help="Optional frozen UniOMR ckpt for ΔSER <= 2% gate")
    p.add_argument("--max-delta-ser", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    return p


def run_eval(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_argparser().parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = EpeInkRefinerConfig(**ckpt["config"])
    model = EpeInkRefiner(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    sim_paths = _collect_image_paths(args.sim_dir, args.n_samples)
    real_paths = _collect_image_paths(args.real_dir, args.n_samples)
    if not sim_paths or not real_paths:
        raise ValueError(f"Need non-empty sim ({len(sim_paths)}) and real ({len(real_paths)}) image sets.")

    n = min(len(sim_paths), len(real_paths))
    raw_sim_crops = [_load_center_crop_rgb01(p, args.crop_size) for p in sim_paths[:n]]
    real_crops = [_load_center_crop_rgb01(p, args.crop_size) for p in real_paths[:n]]
    refined_sim_crops: List[np.ndarray] = []
    drift_audits: List[Dict[str, Any]] = []

    for i in range(n):
        mask = inverse_binarize_real_hw_np(raw_sim_crops[i])
        ref = real_crops[i]
        refined = model.refine_numpy(mask, ref, seed=args.seed + i)
        refined_sim_crops.append(refined)
        drift_audits.append(
            audit_zero_drift_geometry(mask, refined, halo_radius=cfg.halo_radius)
        )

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

    uniomr_report = evaluate_uniomr_token_agreement(
        raw_images=raw_sim_crops,
        refined_images=refined_sim_crops,
        uniomr_ckpt=args.uniomr_ckpt or None,
        max_delta_ser=args.max_delta_ser,
        device=str(device),
    )

    report = {
        "ckpt": str(args.ckpt),
        "n_samples": n,
        "zero_drift_gate": {
            "passed": bool(zero_drift_passed),
            "min_fg_pixel_recall": round(float(min_fg_recall), 6),
            "total_erased_components": int(total_erased_comp),
            "total_erased_micro_components": int(total_erased_micro),
            "total_bg_spurious_blobs": int(total_spurious_blobs),
            "per_sample": drift_audits,
        },
        "patch16_antifingerprint": patch16_report,
        "uniomr_token_agreement": uniomr_report,
        "overall_passed": bool(zero_drift_passed and uniomr_report["passed"]),
    }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    report = run_eval()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
