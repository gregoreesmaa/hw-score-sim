r"""Pseudo-Paired Inverse-Binarization Dataset Builder (CPU-only).

Reads an era-stratified subset of unlabeled real handwritten manuscript pages
(e.g., ``D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl``), extracts valid
ink-bearing square crops (rejecting blank margins and low-ink / low-contrast
regions), and computes pixel-aligned pseudo-paired targets:

- ``real_rgb.png``: original RGB crop (``crop_size x crop_size``)
- ``stroke_mask.png``: clean soft+speckle-cleaned multi-scale Sauvola ink mask
  (uint8, ``255`` = ink, ``0`` = paper)
- ``sdf.png``: smooth signed distance field of foreground ink strokes
  (uint8, ``128`` = stroke boundary, ``<128`` = stroke interior, ``>128`` = paper)

Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``). Deterministic given ``--seed``.

Usage:
    python scripts/build_invbin_pairs.py \
        --manifest D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl \
        --out-dir D:\tmp\invbin_pairs_1k \
        --max-pages 1000 --crops-per-page 4 --crop-size 512
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Hard CPU-only guard
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
from scipy import ndimage


DEFAULT_MANIFEST = Path(r"D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl")

CANONICAL_ERAS: Tuple[str, ...] = ("le_18c", "19c", "20c_21c", "unknown")


def normalize_era(raw_era: Any, year: Any = None) -> str:
    """Normalize arbitrary era / year metadata to {le_18c, 19c, 20c_21c, unknown}."""
    if raw_era is not None:
        s = str(raw_era).strip().lower().replace("-", "_").replace(" ", "_")
        if s in ("le_18c", "<=18c", "le18c", "18c", "17c", "16c", "15c", "baroque", "classical", "renaissance", "historical_le18c"):
            return "le_18c"
        if s in ("19c", "romantic", "classical_romantic", "historical_19c"):
            return "19c"
        if s in (
            "20c_21c",
            "20c",
            "21c",
            "modern",
            "contemporary",
            "early_20c_1900_1959",
            "contemporary_1960_2026",
        ):
            return "20c_21c"
        if re.search(r"(^|_)(15|16|17|18)c($|_)", s):
            return "le_18c"
        if re.search(r"(^|_)19c($|_)", s):
            return "19c"
        if re.search(r"(^|_)(20|21)c($|_)", s):
            return "20c_21c"

    if year is not None:
        try:
            y = int(str(year).strip()[:4])
            if 1000 <= y <= 1800:
                return "le_18c"
            if 1801 <= y <= 1900:
                return "19c"
            if 1901 <= y <= 2100:
                return "20c_21c"
        except (TypeError, ValueError):
            pass

    return "unknown"


def extract_source_key(row: Dict[str, Any]) -> str:
    """Extract a stable source identifier for source-balanced sampling."""
    for key in ("source", "source_repo"):
        val = str(row.get(key) or "").strip()
        if val and val.lower() != "unknown":
            return val
    sm = str(row.get("source_manifest") or "").strip()
    if sm:
        return Path(sm).stem
    return "unknown"


def resolve_image_path(row: Dict[str, Any], base_dir: Path) -> Optional[Path]:
    """Resolve the image path from a manifest row."""
    for key in ("image_path", "image", "path"):
        val = row.get(key)
        if val:
            p = Path(str(val))
            if not p.is_absolute():
                p = base_dir / p
            return p
    return None


def _round_robin_by_source(
    rows: Sequence[Dict[str, Any]],
    limit: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Sample up to ``limit`` rows balanced across ``source`` keys."""
    if limit <= 0 or not rows:
        return []
    by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_src[str(r["_source"])].append(r)

    src_keys = sorted(by_src.keys())
    rng.shuffle(src_keys)
    queues: Dict[str, List[Dict[str, Any]]] = {}
    for sk in src_keys:
        items = list(by_src[sk])
        order = rng.permutation(len(items))
        queues[sk] = [items[i] for i in order]

    picked: List[Dict[str, Any]] = []
    cursors = {sk: 0 for sk in src_keys}
    active = list(src_keys)
    while len(picked) < limit and active:
        next_active: List[str] = []
        for sk in active:
            if len(picked) >= limit:
                break
            idx = cursors[sk]
            if idx < len(queues[sk]):
                picked.append(queues[sk][idx])
                cursors[sk] = idx + 1
                if cursors[sk] < len(queues[sk]):
                    next_active.append(sk)
        active = next_active
    return picked


def select_stratified_pages(
    rows: Sequence[Dict[str, Any]],
    max_pages: int,
    seed: int = 42,
    max_le18c_frac: float = 0.40,
    min_19c_frac: float = 0.20,
    min_20c21c_frac: float = 0.40,
) -> Tuple[List[Dict[str, Any]], str]:
    """Select an era-stratified (or source-balanced fallback) subset of pages.

    When era metadata is sufficient across ``19c`` and ``20c_21c``, strictly
    enforces ``le_18c <= max_le18c_frac``, ``19c >= min_19c_frac``, and
    ``20c_21c >= min_20c21c_frac`` while balancing across sources inside each
    era. When era metadata is sparse/missing (e.g., predominantly ``unknown``),
    prioritizes available ``20c_21c`` and ``19c`` pages, caps ``le_18c`` at
    ``max_le18c_frac``, and fills the rest balanced across sources.

    Returns ``(selected_rows, strategy_label)``.
    """
    if max_pages <= 0 or not rows:
        return [], "empty"

    rng = np.random.default_rng(int(seed))
    n_target = min(int(max_pages), len(rows))

    buckets: Dict[str, List[Dict[str, Any]]] = {e: [] for e in CANONICAL_ERAS}
    for r in rows:
        buckets[str(r["_era"])].append(r)

    q_20c21c_min = int(math.ceil(n_target * float(min_20c21c_frac)))
    q_19c_min = int(math.ceil(n_target * float(min_19c_frac)))
    q_le18c_max = int(math.floor(n_target * float(max_le18c_frac)))

    # Check if strict era stratification is feasible.
    if (
        len(buckets["20c_21c"]) >= q_20c21c_min
        and len(buckets["19c"]) >= q_19c_min
        and (len(buckets["20c_21c"]) + len(buckets["19c"]) + min(len(buckets["le_18c"]), q_le18c_max)) >= n_target
    ):
        take_20 = q_20c21c_min
        take_19 = q_19c_min
        rem = n_target - take_20 - take_19
        take_le18 = min(rem, q_le18c_max, len(buckets["le_18c"]))
        rem -= take_le18
        if rem > 0:
            extra_20 = min(rem, len(buckets["20c_21c"]) - take_20)
            take_20 += extra_20
            rem -= extra_20
        if rem > 0:
            extra_19 = min(rem, len(buckets["19c"]) - take_19)
            take_19 += extra_19
            rem -= extra_19

        selected = (
            _round_robin_by_source(buckets["20c_21c"], take_20, rng)
            + _round_robin_by_source(buckets["19c"], take_19, rng)
            + _round_robin_by_source(buckets["le_18c"], take_le18, rng)
        )
        order = rng.permutation(len(selected))
        return [selected[i] for i in order], "strict_era_stratified"

    # Fallback: sparse/missing era metadata -> respect le_18c cap, prioritize
    # known 20c_21c & 19c, and fill remainder balanced across sources.
    selected = []
    take_20 = min(len(buckets["20c_21c"]), max(q_20c21c_min, int(round(n_target * 0.40))))
    selected.extend(_round_robin_by_source(buckets["20c_21c"], take_20, rng))

    rem = n_target - len(selected)
    take_19 = min(len(buckets["19c"]), rem, max(q_19c_min, int(round(n_target * 0.30))))
    selected.extend(_round_robin_by_source(buckets["19c"], take_19, rng))

    rem = n_target - len(selected)
    # Fill from unknown first (source-balanced), then leftover 19c/20c_21c, then capped le_18c.
    picked_ids = {id(x) for x in selected}
    unknown_pool = list(buckets["unknown"])
    if rem > 0 and unknown_pool:
        # Leave room for up to q_le18c_max if le_18c exists and unknown is huge,
        # or just balance across all non-le18c sources first.
        take_unk = min(len(unknown_pool), rem)
        selected.extend(_round_robin_by_source(unknown_pool, take_unk, rng))
        picked_ids.update(id(x) for x in selected)
        rem = n_target - len(selected)

    if rem > 0:
        leftover_modern = [r for r in buckets["20c_21c"] + buckets["19c"] if id(r) not in picked_ids]
        take_lm = min(len(leftover_modern), rem)
        selected.extend(_round_robin_by_source(leftover_modern, take_lm, rng))
        rem = n_target - len(selected)

    if rem > 0 and buckets["le_18c"]:
        take_le18 = min(len(buckets["le_18c"]), rem, q_le18c_max)
        selected.extend(_round_robin_by_source(buckets["le_18c"], take_le18, rng))

    order = rng.permutation(len(selected))
    return [selected[i] for i in order], "source_balanced_fallback"


def normalize_gray_robust(gray01: np.ndarray) -> np.ndarray:
    """Robustly normalize grayscale image [0, 1] using p1..p92 percentiles."""
    p1 = float(np.percentile(gray01, 1.0))
    p92 = float(np.percentile(gray01, 92.0))
    denom = max(p92 - p1, 1e-3)
    return np.clip((gray01 - p1) / denom, 0.0, 1.0).astype(np.float32)


def _sauvola_threshold(gray01: np.ndarray, window: int, k: float, r: float = 0.5) -> np.ndarray:
    """Fast O(1)-per-pixel integral-image Sauvola local threshold."""
    w = int(window)
    if w % 2 == 0:
        w += 1
    pad = w // 2
    padded = np.pad(gray01.astype(np.float64), pad, mode="reflect")
    ii = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    ii2 = np.pad(padded * padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    area = float(w * w)
    s1 = ii[w:, w:] - ii[:-w, w:] - ii[w:, :-w] + ii[:-w, :-w]
    s2 = ii2[w:, w:] - ii2[:-w, w:] - ii2[w:, :-w] + ii2[:-w, :-w]
    mean = s1 / area
    var = np.maximum(s2 / area - mean * mean, 0.0)
    std = np.sqrt(var)
    thresh = mean * (1.0 + float(k) * (std / float(r) - 1.0))
    return thresh.astype(np.float32)


def compute_multiscale_sauvola_mask(
    gray01: np.ndarray,
    fine_window: int = 25,
    coarse_window: int = 55,
    k_fine: float = 0.22,
    k_coarse: float = 0.25,
    min_speckle_area: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a clean multi-scale Sauvola soft ink mask and cleaned binary ink mask.

    Returns
    -------
    soft_mask : np.ndarray, float32 in [0, 1]
        Pixel-aligned soft ink mask (1.0 = ink, 0.0 = paper) with background speckles
        zeroed out while preserving smooth antialiasing along stroke edges.
    binary_ink : np.ndarray, bool
        Morphologically cleaned binary foreground ink mask (True = ink).
    """
    gn = normalize_gray_robust(gray01)
    t_fine = _sauvola_threshold(gn, window=fine_window, k=k_fine, r=0.5)
    t_coarse = _sauvola_threshold(gn, window=coarse_window, k=k_coarse, r=0.5)

    # Positive margin means darker than local threshold (ink).
    margin_fine = t_fine - gn
    margin_coarse = t_coarse - gn
    # Smooth sigmoid probability around threshold.
    prob_fine = 1.0 / (1.0 + np.exp(-np.clip(margin_fine * 18.0, -20.0, 20.0)))
    prob_coarse = 1.0 / (1.0 + np.exp(-np.clip(margin_coarse * 14.0, -20.0, 20.0)))
    soft_raw = (0.58 * prob_fine + 0.42 * prob_coarse).astype(np.float32)

    # Suppress very bright paper pixels that might trigger low-variance Sauvola noise.
    soft_raw = np.where(gn > 0.88, 0.0, soft_raw).astype(np.float32)

    # Initial binary ink mask + morphological speckle cleanup.
    binary = soft_raw >= 0.50
    if binary.any():
        # Remove isolated tiny speckles via connected-component area filter.
        labeled, n_comp = ndimage.label(binary)
        if n_comp > 0 and min_speckle_area > 1:
            sizes = np.bincount(labeled.ravel())
            keep = sizes >= int(min_speckle_area)
            keep[0] = False
            binary = keep[labeled]
        # Close 1px pinholes inside thick strokes without bridging separate staff lines.
        binary = ndimage.binary_closing(binary, structure=np.ones((2, 2), dtype=bool))

    # Gate soft mask to a 1px halo around cleaned binary strokes to kill paper noise.
    if binary.any():
        halo = ndimage.binary_dilation(binary, iterations=1)
        soft_clean = np.where(halo, soft_raw, 0.0).astype(np.float32)
    else:
        soft_clean = np.zeros_like(soft_raw, dtype=np.float32)

    return soft_clean, binary


def compute_foreground_sdf(binary_ink: np.ndarray, sdf_scale: float = 8.0) -> np.ndarray:
    """Compute a normalized signed distance field in [0, 1] from a binary ink mask.

    Convention:
    - ``0.5`` (uint8 ``128``): exact stroke boundary
    - ``< 0.5``: interior of ink strokes (darker = deeper inside stroke)
    - ``> 0.5``: exterior paper background (brighter = farther from ink)
    """
    fg = np.asarray(binary_ink, dtype=bool)
    if not fg.any():
        return np.ones(fg.shape, dtype=np.float32)
    if fg.all():
        return np.zeros(fg.shape, dtype=np.float32)

    dist_out = ndimage.distance_transform_edt(~fg).astype(np.float32)
    dist_in = ndimage.distance_transform_edt(fg).astype(np.float32)
    signed = dist_out - dist_in
    sdf01 = 0.5 + 0.5 * np.tanh(signed / float(max(sdf_scale, 1e-3)))
    return np.clip(sdf01, 0.0, 1.0).astype(np.float32)


def _crop_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


def _page_seed(master_seed: int, key: str) -> int:
    digest = hashlib.blake2b(f"{master_seed}|{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def process_page(
    row: Dict[str, Any],
    out_dir: Path,
    *,
    crops_per_page: int,
    crop_size: int,
    master_seed: int,
    min_ink_frac: float = 0.025,
    max_ink_frac: float = 0.48,
    min_contrast: float = 0.12,
    max_page_width: int = 2000,
    sdf_scale: float = 8.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Extract valid ink-bearing crops + (real_rgb, stroke_mask, sdf) from one page."""
    stats = {"pages_ok": 0, "pages_skipped": 0, "crops_saved": 0, "crops_rejected": 0}
    img_path: Path = row["_image_path"]
    era = str(row["_era"])
    source = str(row["_source"])
    page_idx_key = str(row.get("page_id") or row.get("sha256") or img_path.name)

    try:
        with Image.open(img_path) as im:
            rgb_im = im.convert("RGB")
    except Exception:
        stats["pages_skipped"] += 1
        return [], stats

    w, h = rgb_im.size
    if w < crop_size or h < crop_size:
        stats["pages_skipped"] += 1
        return [], stats

    if max_page_width > 0 and w > max_page_width:
        scale = float(max_page_width) / float(w)
        nw = int(max_page_width)
        nh = int(round(h * scale))
        if nw >= crop_size and nh >= crop_size:
            rgb_im = rgb_im.resize((nw, nh), Image.BILINEAR)
            w, h = rgb_im.size

    rgb_arr = np.asarray(rgb_im, dtype=np.uint8)
    gray_arr = (
        0.299 * rgb_arr[:, :, 0].astype(np.float32)
        + 0.587 * rgb_arr[:, :, 1].astype(np.float32)
        + 0.114 * rgb_arr[:, :, 2].astype(np.float32)
    ) / 255.0

    # Mild margin inset when page is sufficiently larger than crop_size.
    mx = int(w * 0.05) if (w - crop_size) >= int(w * 0.12) else 0
    my = int(h * 0.05) if (h - crop_size) >= int(h * 0.12) else 0
    x_lo, x_hi = mx, max(mx, w - mx - crop_size)
    y_lo, y_hi = my, max(my, h - my - crop_size)

    rng = np.random.default_rng(_page_seed(master_seed, page_idx_key))
    chosen_boxes: List[Tuple[int, int, int, int]] = []
    records: List[Dict[str, Any]] = []

    max_attempts = max(12, crops_per_page * 16)
    pairs_root = out_dir / "pairs"

    for _ in range(max_attempts):
        if len(records) >= crops_per_page:
            break
        x0 = int(rng.integers(x_lo, x_hi + 1)) if x_hi > x_lo else x_lo
        y0 = int(rng.integers(y_lo, y_hi + 1)) if y_hi > y_lo else y_lo
        box = (x0, y0, x0 + crop_size, y0 + crop_size)

        if any(_crop_iou(box, prev) > 0.35 for prev in chosen_boxes):
            continue

        g_crop = gray_arr[y0 : y0 + crop_size, x0 : x0 + crop_size]
        p5 = float(np.percentile(g_crop, 5.0))
        p95 = float(np.percentile(g_crop, 95.0))
        contrast = p95 - p5
        if contrast < min_contrast:
            stats["crops_rejected"] += 1
            continue

        soft_mask, binary_ink = compute_multiscale_sauvola_mask(g_crop)
        ink_density = float(binary_ink.mean())
        if not (min_ink_frac <= ink_density <= max_ink_frac):
            stats["crops_rejected"] += 1
            continue

        sdf01 = compute_foreground_sdf(binary_ink, sdf_scale=sdf_scale)

        crop_idx = len(records)
        slug_hash = hashlib.blake2b(
            f"{page_idx_key}|{x0}|{y0}|{crop_size}".encode("utf-8"),
            digest_size=6,
        ).hexdigest()
        sample_id = f"{era}_{slug_hash}_c{crop_idx}"
        sample_dir = pairs_root / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        real_rgb_path = sample_dir / "real_rgb.png"
        stroke_mask_path = sample_dir / "stroke_mask.png"
        sdf_path = sample_dir / "sdf.png"

        rgb_crop = rgb_arr[y0 : y0 + crop_size, x0 : x0 + crop_size, :]
        Image.fromarray(rgb_crop, mode="RGB").save(real_rgb_path)
        Image.fromarray(np.round(soft_mask * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(stroke_mask_path)
        Image.fromarray(np.round(sdf01 * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(sdf_path)

        chosen_boxes.append(box)
        records.append(
            {
                "sample_id": sample_id,
                "era": era,
                "source": source,
                "ink_density": round(ink_density, 6),
                "contrast": round(contrast, 6),
                "path": str(sample_dir),
                "real_rgb_path": str(real_rgb_path),
                "stroke_mask_path": str(stroke_mask_path),
                "sdf_path": str(sdf_path),
                "source_page_path": str(img_path),
                "crop_box": [x0, y0, x0 + crop_size, y0 + crop_size],
                "crop_size": int(crop_size),
            }
        )
        stats["crops_saved"] += 1

    if records:
        stats["pages_ok"] += 1
    else:
        stats["pages_skipped"] += 1

    return records, stats


def load_manifest_rows(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load JSONL manifest rows, normalizing era, source, and resolving existing image paths."""
    base_dir = manifest_path.parent
    rows: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = resolve_image_path(row, base_dir)
            if img_path is None or not img_path.exists():
                continue
            row["_image_path"] = img_path
            row["_era"] = normalize_era(row.get("era"), row.get("year"))
            row["_source"] = extract_source_key(row)
            rows.append(row)
    return rows


def build_invbin_dataset(
    manifest_path: Path,
    out_dir: Path,
    *,
    max_pages: int = 1000,
    crops_per_page: int = 4,
    crop_size: int = 512,
    seed: int = 42,
    workers: int = 4,
    min_ink_frac: float = 0.025,
    max_ink_frac: float = 0.48,
    min_contrast: float = 0.12,
    max_le18c_frac: float = 0.40,
    min_19c_frac: float = 0.20,
    min_20c21c_frac: float = 0.40,
    sdf_scale: float = 8.0,
) -> Dict[str, Any]:
    """Run the full inverse-binarization pseudo-paired dataset build."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = load_manifest_rows(Path(manifest_path))
    selected_rows, strategy = select_stratified_pages(
        all_rows,
        max_pages=max_pages,
        seed=seed,
        max_le18c_frac=max_le18c_frac,
        min_19c_frac=min_19c_frac,
        min_20c21c_frac=min_20c21c_frac,
    )

    all_records: List[Dict[str, Any]] = []
    agg_stats = {"pages_ok": 0, "pages_skipped": 0, "crops_saved": 0, "crops_rejected": 0}

    def _run_one(r: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        return process_page(
            r,
            out_dir,
            crops_per_page=crops_per_page,
            crop_size=crop_size,
            master_seed=seed,
            min_ink_frac=min_ink_frac,
            max_ink_frac=max_ink_frac,
            min_contrast=min_contrast,
            sdf_scale=sdf_scale,
        )

    n_workers = max(1, int(workers))
    if n_workers == 1:
        results = [_run_one(r) for r in selected_rows]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_run_one, selected_rows))

    for recs, st in results:
        all_records.extend(recs)
        for k in agg_stats:
            agg_stats[k] += st[k]

    # Deterministic ordering in output manifest.
    all_records.sort(key=lambda d: str(d["sample_id"]))
    manifest_out = out_dir / "manifest.jsonl"
    tmp_manifest = out_dir / "manifest.jsonl.tmp"
    with tmp_manifest.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_manifest, manifest_out)

    era_counts = dict(collections.Counter(r["era"] for r in all_records))
    source_counts = dict(collections.Counter(r["source"] for r in all_records))
    selected_page_eras = dict(collections.Counter(r["_era"] for r in selected_rows))

    summary = {
        "manifest_in": str(manifest_path),
        "manifest_out": str(manifest_out),
        "strategy": strategy,
        "seed": int(seed),
        "crop_size": int(crop_size),
        "crops_per_page": int(crops_per_page),
        "total_input_rows": len(all_rows),
        "selected_pages": len(selected_rows),
        "selected_page_eras": selected_page_eras,
        "stats": agg_stats,
        "output_crops": len(all_records),
        "output_era_counts": era_counts,
        "output_source_counts": source_counts,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    summary_out = out_dir / "summary.json"
    tmp_summary = out_dir / "summary.json.tmp"
    tmp_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_summary, summary_out)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build pseudo-paired (real_rgb, stroke_mask, sdf) crops from unlabeled real HW manuscripts (CPU-only)."
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Input real-HW JSONL manifest.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for pairs/ and manifest.jsonl.")
    ap.add_argument("--max-pages", type=int, default=1000, help="Maximum number of pages to process.")
    ap.add_argument("--crops-per-page", type=int, default=4, help="Target ink-bearing crops per page.")
    ap.add_argument("--crop-size", type=int, default=512, help="Square crop size in pixels.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="CPU worker threads.")
    ap.add_argument("--min-ink-frac", type=float, default=0.025, help="Minimum ink fraction to accept a crop.")
    ap.add_argument("--max-ink-frac", type=float, default=0.48, help="Maximum ink fraction to accept a crop.")
    ap.add_argument("--min-contrast", type=float, default=0.12, help="Minimum p95-p5 luminance contrast.")
    ap.add_argument("--max-le18c-frac", type=float, default=0.40, help="Max fraction of <=18c pages.")
    ap.add_argument("--min-19c-frac", type=float, default=0.20, help="Min fraction of 19c pages.")
    ap.add_argument("--min-20c21c-frac", type=float, default=0.40, help="Min fraction of 20c-21c pages.")
    ap.add_argument("--sdf-scale", type=float, default=8.0, help="SDF tanh normalization scale in pixels.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = build_invbin_dataset(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        max_pages=args.max_pages,
        crops_per_page=args.crops_per_page,
        crop_size=args.crop_size,
        seed=args.seed,
        workers=args.workers,
        min_ink_frac=args.min_ink_frac,
        max_ink_frac=args.max_ink_frac,
        min_contrast=args.min_contrast,
        max_le18c_frac=args.max_le18c_frac,
        min_19c_frac=args.min_19c_frac,
        min_20c21c_frac=args.min_20c21c_frac,
        sdf_scale=args.sdf_scale,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
