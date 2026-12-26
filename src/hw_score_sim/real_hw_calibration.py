"""Zero-label Sim2Real calibration loader and Beer-Lambert real-paper compositing.

Provides:
- Loading of era-stratified calibrated preset JSONs (both CMA-ES macro-knob
  presets from ``scripts/cmaes_tune_hwsim.py`` and zero-label empirical
  distributions from ``scripts/extract_real_hw_distributions.py``) via
  ``HWSIM_CALIBRATED_PRESET`` or an explicit parameter.
- Strict enforcement of ``VARIANCE.md §3.3`` raw broad-prior anchor preservation
  (``>= 25%`` uncalibrated anchors, default ``35%``).
- Real blank-margin paper-patch bank loading (``HWSIM_REAL_PAPER_BANK`` or
  explicit parameter), non-periodic raised-cosine patch tiling, and zero-blur /
  zero-VAE Beer-Lambert multiplicative ink-on-paper compositing preserving 100%
  of 1-px staccato dots and ledger lines.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

MIN_RAW_ANCHOR_PROB: float = 0.25
DEFAULT_RAW_ANCHOR_PROB: float = 0.35
VARIANCE_RATIO_BOUNDS: Tuple[float, float] = (0.85, 1.25)

ENV_CALIBRATED_PRESET: str = "HWSIM_CALIBRATED_PRESET"
ENV_REAL_PAPER_BANK: str = "HWSIM_REAL_PAPER_BANK"

_CACHE_LOCK = threading.Lock()
_PRESET_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}
_BANK_CACHE: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Keys that calibrated presets may safely override when active.
CALIBRATED_STYLE_KEYS: Tuple[str, ...] = (
    # CMA-ES 12 stroke/paper macro knobs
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
    # Zero-label macro-layout & geometry knobs
    "margin_left_frac",
    "margin_right_frac",
    "margin_top_frac",
    "margin_bottom_frac",
    "sp_scale_mult",
    "staff_curve_px",
    "staff_slope_deg",
    "bleed_through",
    "paper_mottle",
)


def normalize_calibration_era(raw_era: Any, year: Any = None) -> str:
    """Normalize arbitrary era or year metadata to ``{'<=18c', '19c', '20c_21c', 'all', 'unknown'}``."""
    if raw_era is not None:
        s = str(raw_era).strip().lower().replace("-", "_").replace(" ", "_")
        if s == "all":
            return "all"
        if s in (
            "<=18c",
            "le_18c",
            "le18c",
            "18c",
            "17c",
            "16c",
            "15c",
            "baroque",
            "classical",
            "renaissance",
            "historical_le18c",
        ):
            return "<=18c"
        if s in (
            "19c",
            "romantic",
            "early_romantic",
            "late_romantic",
            "late_romantic_impressionist",
            "impressionist",
            "classical_romantic",
            "historical_19c",
        ):
            return "19c"
        if s in (
            "20c_21c",
            "20c",
            "21c",
            "modern",
            "modern_classic",
            "modernist",
            "mid_century",
            "contemporary",
            "modern_20c_21c",
            "early_20c_1900_1959",
            "contemporary_1960_2026",
        ):
            return "20c_21c"
        if re.search(r"(^|_)(15|16|17|18)c($|_)", s):
            return "<=18c"
        if re.search(r"(^|_)19c($|_)", s):
            return "19c"
        if re.search(r"(^|_)(20|21)c($|_)", s):
            return "20c_21c"

    if year is not None:
        try:
            y = int(str(year).strip()[:4])
            if 1000 <= y <= 1800:
                return "<=18c"
            if 1801 <= y <= 1900:
                return "19c"
            if 1901 <= y <= 2100:
                return "20c_21c"
        except (TypeError, ValueError):
            pass

    return "unknown"


def _era_aliases(era: str) -> Tuple[str, ...]:
    c = normalize_calibration_era(era)
    if c == "<=18c":
        return ("<=18c", "le_18c", "18c")
    if c == "19c":
        return ("19c",)
    if c == "20c_21c":
        return ("20c_21c", "20c", "21c")
    if c == "all":
        return ("all",)
    return ("unknown", "all")


def load_calibrated_preset(
    preset_or_path: Optional[Union[str, Path, Dict[str, Any], bool]] = None,
) -> Optional[Dict[str, Any]]:
    """Load an optional calibrated preset JSON from argument or ``HWSIM_CALIBRATED_PRESET``.

    Pass ``False`` to explicitly disable env-var lookup.
    """
    if preset_or_path is False:
        return None
    if isinstance(preset_or_path, dict):
        return preset_or_path

    raw_path: Optional[str] = None
    if preset_or_path is not None:
        raw_path = str(preset_or_path).strip()
    else:
        raw_path = os.environ.get(ENV_CALIBRATED_PRESET, "").strip()
    if not raw_path:
        return None

    p = Path(raw_path)
    if not p.exists() or not p.is_file():
        return None

    mtime_ns = int(p.stat().st_mtime_ns)
    cache_key = (str(p.resolve()), mtime_ns)
    with _CACHE_LOCK:
        cached = _PRESET_CACHE.get(cache_key)
    if cached is not None:
        return cached

    payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Calibrated preset at {p} must be a JSON object")
    with _CACHE_LOCK:
        return _PRESET_CACHE.setdefault(cache_key, payload)


def resolve_calibrated_knobs_for_era(
    preset: Dict[str, Any],
    era: str = "all",
) -> Tuple[Dict[str, Dict[str, float]], Optional[Dict[str, Any]]]:
    """Return ``(knob_specs, color_stats)`` for ``era`` from ``preset`` with ``all`` fallback."""
    base_knobs = _merge_knobs_and_macro({"knobs": preset.get("knobs")})
    eras_block = preset.get("eras")
    if isinstance(eras_block, dict) and eras_block:
        for alias in _era_aliases(era):
            entry = eras_block.get(alias)
            if isinstance(entry, dict):
                entry_knobs = _merge_knobs_and_macro(entry)
                if entry_knobs:
                    merged = dict(base_knobs)
                    merged.update(entry_knobs)
                    color_stats = entry.get("color_stats")
                    if color_stats is None:
                        color_stats = preset.get("color_stats")
                    return merged, color_stats
        # Fallback to "all" in eras_block if present
        if "all" in eras_block and isinstance(eras_block["all"], dict):
            all_entry = eras_block["all"]
            entry_knobs = _merge_knobs_and_macro(all_entry)
            if entry_knobs:
                merged = dict(base_knobs)
                merged.update(entry_knobs)
                color_stats = all_entry.get("color_stats")
                if color_stats is None:
                    color_stats = preset.get("color_stats")
                return merged, color_stats

    knobs = _merge_knobs_and_macro(preset)
    return knobs, preset.get("color_stats")


def _merge_knobs_and_macro(block: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for section_key in ("macro_layout", "knobs"):
        sec = block.get(section_key)
        if isinstance(sec, dict):
            for k, spec in sec.items():
                if isinstance(spec, dict) and "mean" in spec and "std" in spec:
                    out[str(k)] = {str(sk): float(sv) for sk, sv in spec.items() if isinstance(sv, (int, float))}
    return out


def _deterministic_u01(domain: str, seed: int, name: str, era: str) -> float:
    digest = hashlib.sha256(f"hwcal:{domain}:{int(seed)}:{name}:{era}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _clamp_with_style_bounds(key: str, val: float) -> float:
    from .styles import _NUMERIC_CLAMP_BOUNDS

    if key in _NUMERIC_CLAMP_BOUNDS:
        lo, hi = _NUMERIC_CLAMP_BOUNDS[key]
        return float(np.clip(val, lo, hi))
    return float(val)


def clamp_raw_anchor_prob(raw_anchor_prob: Optional[float]) -> float:
    """Enforce ``VARIANCE.md §3.3`` hard >= 25% raw broad-prior anchor floor."""
    if raw_anchor_prob is None:
        return DEFAULT_RAW_ANCHOR_PROB
    return float(np.clip(float(raw_anchor_prob), MIN_RAW_ANCHOR_PROB, 1.0))


def sample_calibrated_style_overrides(
    style: Dict[str, Any],
    preset: Dict[str, Any],
    *,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    raw_anchor_prob: Optional[float] = None,
) -> Tuple[Dict[str, Any], str]:
    """Sample calibrated overrides from ``preset`` while preserving >= 25% raw broad-prior anchors.

    Returns ``(overrides_dict, calibration_mode)`` where ``calibration_mode`` is
    either ``"raw_broad_prior"`` (empty overrides) or ``"calibrated"``.
    """
    style_name = str(style.get("name", "unnamed"))
    if (
        bool(style.get("is_tablet_stylus", False))
        or str(style.get("substrate", "")).lower() == "tablet_dark"
        or style_name in ("modern_tablet_stylus", "tablet_dark")
        or str(style.get("modern_preset", "")) in ("modern_tablet_stylus", "tablet_dark")
    ):
        return {}, "raw_broad_prior"

    eff_anchor_prob = clamp_raw_anchor_prob(raw_anchor_prob)
    name = style_name
    raw_era = str(style.get("subera") or style.get("era_bucket") or style.get("era") or "all")
    canon_era = normalize_calibration_era(raw_era)

    if seed is not None:
        u_anchor = _deterministic_u01("anchor", int(seed), name, canon_era)
        local_rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(f"hwcal:sample:{int(seed)}:{name}:{canon_era}".encode("utf-8")).digest()[:8],
                "little",
            )
        )
    elif rng is not None:
        u_anchor = float(rng.random())
        local_rng = rng
    else:
        fallback_seed = int(style.get("font_seed", 42) or 42)
        u_anchor = _deterministic_u01("anchor", fallback_seed, name, canon_era)
        local_rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(f"hwcal:sample:{fallback_seed}:{name}:{canon_era}".encode("utf-8")).digest()[:8],
                "little",
            )
        )

    if u_anchor < eff_anchor_prob:
        return {}, "raw_broad_prior"

    knob_specs, color_stats = resolve_calibrated_knobs_for_era(preset, canon_era)
    if not knob_specs and not color_stats:
        return {}, "raw_broad_prior"

    overrides: Dict[str, Any] = {}
    for k, spec in knob_specs.items():
        mean = float(spec["mean"])
        raw_std = float(spec["std"])
        std_floor = float(spec.get("min_std_floor", 0.0))
        eff_std = max(raw_std, std_floor, 0.0)
        lo = float(spec.get("min", -1e9))
        hi = float(spec.get("max", 1e9))
        sampled = float(local_rng.normal(mean, eff_std)) if eff_std > 0.0 else mean
        sampled = float(np.clip(sampled, lo, hi))
        if k == "sp_over_page_h":
            # Map sp/page_h to sp_scale_mult relative to renderer's 12.2 / 1440 baseline.
            if "sp_scale_mult" not in knob_specs:
                mapped_mult = (sampled * 1440.0) / 12.2
                overrides["sp_scale_mult"] = round(_clamp_with_style_bounds("sp_scale_mult", mapped_mult), 4)
            overrides["calibrated_sp_over_page_h"] = round(sampled, 6)
        elif k in CALIBRATED_STYLE_KEYS:
            overrides[k] = round(_clamp_with_style_bounds(k, sampled), 5)

    # Map empirical verso bleed residual to bleed_through if bleed_through wasn't directly given.
    if "bleed_through" not in overrides and "verso_bleed_residual" in knob_specs:
        spec_vb = knob_specs["verso_bleed_residual"]
        eff_std = max(float(spec_vb["std"]), float(spec_vb.get("min_std_floor", 0.0)))
        vb_val = float(local_rng.normal(float(spec_vb["mean"]), eff_std)) if eff_std > 0 else float(spec_vb["mean"])
        vb_val = float(np.clip(vb_val, float(spec_vb.get("min", 0.0)), float(spec_vb.get("max", 0.25))))
        overrides["bleed_through"] = round(_clamp_with_style_bounds("bleed_through", vb_val), 4)

    # Subtle paper/ink RGB calibration from empirical color stats when available
    if isinstance(color_stats, dict) and not bool(style.get("preserve_preset_palette", False)):
        prgb = color_stats.get("paper_rgb")
        if isinstance(prgb, dict) and isinstance(prgb.get("mean"), (list, tuple)) and len(prgb["mean"]) >= 3:
            p_mu = np.asarray(prgb["mean"][:3], dtype=np.float64)
            p_sd = np.asarray(prgb.get("std", [0.02, 0.02, 0.02])[:3], dtype=np.float64)
            p_sample = np.clip(local_rng.normal(p_mu, np.maximum(p_sd, 0.01)), 0.55, 0.99)
            overrides["paper_rgb"] = tuple(round(float(c), 4) for c in p_sample)
        irgb = color_stats.get("ink_rgb")
        if isinstance(irgb, dict) and isinstance(irgb.get("mean"), (list, tuple)) and len(irgb["mean"]) >= 3:
            i_mu = np.asarray(irgb["mean"][:3], dtype=np.float64)
            i_sd = np.asarray(irgb.get("std", [0.02, 0.02, 0.02])[:3], dtype=np.float64)
            i_sample = np.clip(local_rng.normal(i_mu, np.maximum(i_sd, 0.01)), 0.02, 0.55)
            overrides["ink_rgb"] = tuple(round(float(c), 4) for c in i_sample)

    return overrides, "calibrated"


# ---------------------------------------------------------------------------
# Real Blank-Margin Paper-Patch Bank & Beer-Lambert Compositing
# ---------------------------------------------------------------------------


def load_real_paper_bank(
    bank_or_path: Optional[Union[str, Path, Sequence[Any], bool]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Load a real blank-margin paper-patch bank from manifest JSONL, directory, or sequence.

    Checks ``HWSIM_REAL_PAPER_BANK`` when ``bank_or_path is None``. Pass ``False``
    to explicitly bypass env-var lookup.
    """
    if bank_or_path is False:
        return None
    if isinstance(bank_or_path, (list, tuple)):
        entries: List[Dict[str, Any]] = []
        for idx, item in enumerate(bank_or_path):
            if isinstance(item, dict):
                entries.append(dict(item))
            elif isinstance(item, (str, Path)):
                entries.append({"patch_path": str(item), "era": "all"})
            elif isinstance(item, np.ndarray):
                entries.append({"array": item, "era": "all", "patch_id": f"mem_{idx}"})
        return entries if entries else None

    raw_path: Optional[str] = None
    if bank_or_path is not None:
        raw_path = str(bank_or_path).strip()
    else:
        raw_path = os.environ.get(ENV_REAL_PAPER_BANK, "").strip()
    if not raw_path:
        return None

    p = Path(raw_path)
    if not p.exists():
        return None

    if p.is_dir():
        manifest_candidate = p / "paper_patches_manifest.jsonl"
        if manifest_candidate.exists():
            p = manifest_candidate
        else:
            mtime_ns = int(p.stat().st_mtime_ns)
            cache_key = (str(p.resolve()), mtime_ns)
            with _CACHE_LOCK:
                cached = _BANK_CACHE.get(cache_key)
            if cached is not None:
                return list(cached)
            files = sorted(
                fp for fp in p.rglob("*") if fp.is_file() and fp.suffix.lower() in _IMAGE_EXTS
            )
            if not files:
                return None
            entries = [{"patch_path": str(fp), "era": "all"} for fp in files]
            with _CACHE_LOCK:
                stored = _BANK_CACHE.setdefault(cache_key, entries)
            return list(stored)

    if p.is_file():
        if p.suffix.lower() in _IMAGE_EXTS:
            return [{"patch_path": str(p), "era": "all"}]
        mtime_ns = int(p.stat().st_mtime_ns)
        cache_key = (str(p.resolve()), mtime_ns)
        with _CACHE_LOCK:
            cached = _BANK_CACHE.get(cache_key)
        if cached is not None:
            return list(cached)
        entries = []
        base_dir = p.parent
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if not isinstance(row, dict):
                    continue
                fp: Optional[Path] = None
                for path_key in ("patch_path", "rel_path", "image_path", "path"):
                    p_val = row.get(path_key)
                    if not p_val:
                        continue
                    cand = Path(str(p_val))
                    if cand.is_absolute():
                        if cand.is_file():
                            fp = cand
                            break
                    else:
                        rel_cand = base_dir / cand
                        if rel_cand.is_file():
                            fp = rel_cand
                            break
                        if cand.is_file():
                            fp = cand
                            break
                if fp is not None:
                    entry = dict(row)
                    entry["patch_path"] = str(fp)
                    entry["era"] = normalize_calibration_era(row.get("era", "all"))
                    entries.append(entry)
        if not entries:
            return None
        with _CACHE_LOCK:
            stored = _BANK_CACHE.setdefault(cache_key, entries)
        return list(stored)

    return None


def sample_real_paper_patch(
    bank: Sequence[Dict[str, Any]],
    *,
    era: str = "all",
    seed: int = 42,
) -> Tuple[np.ndarray, str]:
    """Deterministically sample a real blank-margin paper patch as float32 RGB ``(H, W, 3)`` in ``[0, 1]``."""
    if not bank:
        raise ValueError("Real paper bank is empty")

    canon_era = normalize_calibration_era(era)
    pool = [entry for entry in bank if normalize_calibration_era(entry.get("era", "all")) == canon_era]
    if not pool and canon_era != "all":
        pool = [entry for entry in bank if normalize_calibration_era(entry.get("era", "all")) == "all"]
    if not pool:
        pool = list(bank)

    digest = hashlib.sha256(f"hwcal:paper:{int(seed)}:{canon_era}:{len(pool)}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:8], "big") % len(pool)
    chosen = pool[idx]

    if "array" in chosen and isinstance(chosen["array"], np.ndarray):
        arr = np.asarray(chosen["array"], dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if float(np.max(arr)) > 1.5:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0).astype(np.float32), str(chosen.get("patch_id", f"mem_{idx}"))

    patch_path = str(chosen["patch_path"])
    with Image.open(patch_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32), patch_path


def tile_paper_patch_non_periodic(
    patch_rgb: np.ndarray,
    height: int,
    width: int,
    rng: np.random.Generator,
    overlap: int = 32,
) -> np.ndarray:
    """Tile a float32 RGB paper patch ``(ph, pw, 3)`` to ``(height, width, 3)`` without periodic seams.

    Uses random sub-crops, orientation-preserving flips, and raised-cosine overlap
    feathering shared across all 3 RGB channels so paper fiber hue & grain stay coherent.
    """
    p = np.asarray(patch_rgb, dtype=np.float32)
    if p.ndim == 2:
        p = np.repeat(p[:, :, None], 3, axis=2)
    elif p.shape[2] > 3:
        p = p[:, :, :3]
    if float(np.max(p)) > 1.5:
        p = p / np.float32(255.0)
    p = np.clip(p, np.float32(0.0), np.float32(1.0))

    ph, pw = int(p.shape[0]), int(p.shape[1])
    if ph <= 0 or pw <= 0:
        raise ValueError(f"Invalid paper patch shape {p.shape}")

    if ph >= height and pw >= width:
        oy = int(rng.integers(0, ph - height + 1)) if ph > height else 0
        ox = int(rng.integers(0, pw - width + 1)) if pw > width else 0
        crop = p[oy : oy + height, ox : ox + width, :]
        flip = int(rng.integers(0, 4))
        if flip == 1:
            crop = crop[:, ::-1, :]
        elif flip == 2:
            crop = crop[::-1, :, :]
        elif flip == 3:
            crop = crop[::-1, ::-1, :]
        return np.ascontiguousarray(crop, dtype=np.float32)

    tile_h = min(ph, height)
    tile_w = min(pw, width)
    ov = min(int(overlap), max(0, min(tile_h, tile_w) // 4))
    stride_y = max(1, tile_h - ov)
    stride_x = max(1, tile_w - ov)

    acc = np.zeros((height, width, 3), dtype=np.float32)
    wsum = np.zeros((height, width, 1), dtype=np.float32)

    if ov > 0:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ov + 2, dtype=np.float32)[1:-1]))).astype(np.float32)
    else:
        ramp = np.empty(0, dtype=np.float32)

    for y0 in range(0, height, stride_y):
        y1 = min(height, y0 + tile_h)
        ch = y1 - y0
        wy = np.ones(ch, dtype=np.float32)
        if ov > 0:
            if y0 > 0:
                n_top = min(ov, ch)
                wy[:n_top] = ramp[:n_top]
            if y1 < height:
                n_bot = min(ov, ch)
                wy[ch - n_bot :] *= ramp[:n_bot][::-1]

        max_oy = max(0, ph - ch)
        for x0 in range(0, width, stride_x):
            x1 = min(width, x0 + tile_w)
            cw = x1 - x0
            wx = np.ones(cw, dtype=np.float32)
            if ov > 0:
                if x0 > 0:
                    n_left = min(ov, cw)
                    wx[:n_left] = ramp[:n_left]
                if x1 < width:
                    n_right = min(ov, cw)
                    wx[cw - n_right :] *= ramp[:n_right][::-1]

            oy = int(rng.integers(0, max_oy + 1)) if max_oy > 0 else 0
            max_ox = max(0, pw - cw)
            ox = int(rng.integers(0, max_ox + 1)) if max_ox > 0 else 0
            sub = p[oy : oy + ch, ox : ox + cw, :]
            flip = int(rng.integers(0, 4))
            if flip == 1:
                sub = sub[:, ::-1, :]
            elif flip == 2:
                sub = sub[::-1, :, :]
            elif flip == 3:
                sub = sub[::-1, ::-1, :]

            w2d = (wy[:, None] * wx[None, :])[:, :, None]
            acc[y0:y1, x0:x1, :] += sub * w2d
            wsum[y0:y1, x0:x1, :] += w2d

    return np.ascontiguousarray(np.clip(acc / np.maximum(wsum, np.float32(1e-6)), 0.0, 1.0), dtype=np.float32)


def composite_ink_onto_paper_beer_lambert(
    clean_ink_rgb: Union[np.ndarray, Image.Image],
    paper_patch_rgb: Union[np.ndarray, Image.Image],
    *,
    bg_rgb: Optional[Sequence[float]] = None,
    alpha_strength: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Composite clean rendered ink onto a real paper patch via pure Beer-Lambert optics.

    Computes normalized ink transmittance ``T_ink = clip(clean_ink / bg_rgb, 0, 1)``
    and applies pixel-exact multiplicative absorption ``paper * (1 - alpha_strength * (1 - T_ink))``.
    Returns a float32 RGB array in ``[0.0, 1.0]`` (or uint8 if converted by caller) with
    zero spatial blur, zero VAE/neural artifacts, and 100% 1-px staccato dot / ledger-line
    preservation.
    """
    if isinstance(clean_ink_rgb, Image.Image):
        ink_arr = np.asarray(clean_ink_rgb.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    else:
        ink_arr = np.asarray(clean_ink_rgb, dtype=np.float32)
        if ink_arr.ndim == 2:
            ink_arr = np.repeat(ink_arr[:, :, None], 3, axis=2)
        elif ink_arr.shape[2] > 3:
            ink_arr = ink_arr[:, :, :3]
        if float(np.max(ink_arr)) > 1.5:
            ink_arr = ink_arr / np.float32(255.0)
    ink_arr = np.clip(ink_arr, np.float32(0.0), np.float32(1.0))

    if isinstance(paper_patch_rgb, Image.Image):
        paper_arr = np.asarray(paper_patch_rgb.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    else:
        paper_arr = np.asarray(paper_patch_rgb, dtype=np.float32)
        if paper_arr.ndim == 2:
            paper_arr = np.repeat(paper_arr[:, :, None], 3, axis=2)
        elif paper_arr.shape[2] > 3:
            paper_arr = paper_arr[:, :, :3]
        if float(np.max(paper_arr)) > 1.5:
            paper_arr = paper_arr / np.float32(255.0)
    paper_arr = np.clip(paper_arr, np.float32(0.0), np.float32(1.0))

    h, w = int(ink_arr.shape[0]), int(ink_arr.shape[1])
    if paper_arr.shape[:2] != (h, w):
        paper_full = tile_paper_patch_non_periodic(
            paper_arr,
            h,
            w,
            np.random.default_rng(int(seed)),
        )
    else:
        paper_full = paper_arr

    if bg_rgb is not None:
        bg_arr = np.asarray(bg_rgb[:3], dtype=np.float32).reshape(1, 1, 3)
        if float(np.max(bg_arr)) > 1.5:
            bg_arr = bg_arr / np.float32(255.0)
        bg_arr = np.maximum(bg_arr, np.float32(1e-4))
        t_ink = np.clip(ink_arr / bg_arr, np.float32(0.0), np.float32(1.0))
    else:
        t_ink = ink_arr

    eff_alpha = float(np.clip(alpha_strength, 0.0, 1.0))
    if eff_alpha >= 1.0 - 1e-6:
        out = paper_full * t_ink
    else:
        att = np.float32(1.0) - np.float32(eff_alpha) * (np.float32(1.0) - t_ink)
        out = paper_full * att
    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32)
