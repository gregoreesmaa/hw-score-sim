"""Opt-in loader and geometric synthesizer for MIT-licensed ScoreStroke human pen vectors.

Discovers ``scorestroke_vectors_mit.json`` via ``HW_SCORE_SIM_SCORESTROKE_JSON`` or
optional default asset locations, normalizes human pen polylines into staff-space
(``sp``) coordinates, and exposes deterministic, uniqueness-preserving stroke sampling
and empirical kinematic variance for noteheads, clefs, accidentals, rests, and
dynamics. When the asset file is absent, every helper falls back gracefully to
``hw_score_sim``'s built-in procedural stroke generators.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

DEFAULT_SCORESTROKE_ENV: str = "HW_SCORE_SIM_SCORESTROKE_JSON"
DEFAULT_ENABLE_ENV: str = "HWSIM_USE_SCORESTROKE"

_DEFAULT_DISCOVERY_PATHS: Tuple[Path, ...] = (
    Path(__file__).resolve().parent / "scorestroke_vectors_mit.json",
    Path(__file__).resolve().parents[2] / "assets" / "scorestroke_vectors_mit.json",
    Path(r"D:\tmp\hw_score_sim_assets\scorestroke_vectors_mit.json"),
)

# Staff-line reference offsets (in sp from top staff line = 0.0) for 5-line staves.
_CLEF_ANCHOR_SP: Dict[str, float] = {
    "clef_treble": 3.0,  # G-2 curl sits on Line 2 (3.0 sp below top line)
    "clef_bass": 1.0,    # F-4 dots straddle Line 4 (1.0 sp below top line)
    "clef_alto": 2.0,    # C-3 center sits on Line 3 (2.0 sp below top line)
}


@dataclass(frozen=True)
class ScoreStrokeTemplate:
    """Single normalized human-drawn vector glyph sample in staff-space units."""

    symbol_class: str
    writer_id: str
    era: str
    width_sp: float
    height_sp: float
    y_staff_offset_sp: float
    stroke_width_sp: float
    strokes_centered: Tuple[np.ndarray, ...]


@dataclass(frozen=True)
class ScoreStrokeBank:
    """Loaded collection of normalized ScoreStroke human pen-vector templates."""

    available: bool
    source_path: Optional[str]
    total_strokes: int
    classes: Dict[str, Tuple[ScoreStrokeTemplate, ...]]
    class_stats: Dict[str, Dict[str, float]]
    writers: Tuple[str, ...]

    def has_class(self, symbol_class: str) -> bool:
        return bool(self.available and self.classes.get(symbol_class))

    def sample_template(
        self,
        symbol_class: str,
        rng: np.random.Generator,
        *,
        writer_id: Optional[str] = None,
    ) -> Optional[ScoreStrokeTemplate]:
        """Deterministically sample a template for ``symbol_class``."""
        if not self.available:
            return None
        pool = self.classes.get(symbol_class)
        if not pool:
            return None
        if writer_id is not None:
            filtered = tuple(t for t in pool if t.writer_id == writer_id)
            if filtered:
                pool = filtered
        idx = int(rng.integers(0, len(pool)))
        return pool[idx]

    def sample_kinematic_jitter(
        self,
        category: str,
        rng: np.random.Generator,
        *,
        strength: float = 1.0,
    ) -> Dict[str, float]:
        """Sample bounded human motor-variance multipliers calibrated from ScoreStroke."""
        s = float(np.clip(strength, 0.0, 1.5))
        if not self.available or s <= 0.0:
            return {
                "scale_x": 1.0,
                "scale_y": 1.0,
                "slant_delta_deg": 0.0,
                "stroke_width_mult": 1.0,
                "wobble_mult": 1.0,
                "tremor_delta": 0.0,
            }
        cls_map = {
            "notehead": "note_event",
            "clef": "clef_treble",
            "accidental": "accidental_sharp",
            "rest": "rest_quarter",
            "dynamic": "slur_tie",
        }
        stats = self.class_stats.get(cls_map.get(category, "note_event"), {})
        w_cv = float(np.clip(stats.get("width_cv", 0.16), 0.06, 0.28))
        h_cv = float(np.clip(stats.get("height_cv", 0.14), 0.06, 0.26))
        sw_cv = float(np.clip(stats.get("stroke_width_cv", 0.12), 0.05, 0.24))

        sx = float(np.clip(1.0 + rng.normal(0.0, 0.45 * w_cv * s), 0.84, 1.18))
        sy = float(np.clip(1.0 + rng.normal(0.0, 0.45 * h_cv * s), 0.85, 1.17))
        slant_delta = float(np.clip(rng.normal(0.0, 3.2 * s), -7.5, 7.5))
        sw_mult = float(np.clip(1.0 + rng.normal(0.0, 0.50 * sw_cv * s), 0.84, 1.18))
        wob_mult = float(np.clip(1.0 + rng.uniform(-0.14, 0.24) * s, 0.78, 1.32))
        trem_delta = float(np.clip(abs(rng.normal(0.0, 0.03 * s)), 0.0, 0.08))
        return {
            "scale_x": sx,
            "scale_y": sy,
            "slant_delta_deg": slant_delta,
            "stroke_width_mult": sw_mult,
            "wobble_mult": wob_mult,
            "tremor_delta": trem_delta,
        }

    def sample_glyph_strokes(
        self,
        category: str,
        subtype: str,
        cx: float,
        cy: float,
        sp: float,
        rng: np.random.Generator,
        *,
        style: Optional[Mapping[str, Any]] = None,
    ) -> Optional[List[np.ndarray]]:
        """Sample transformed pixel-space polylines centered/anchored at ``(cx, cy)``.

        Always adds fresh per-instance motor jitter drawn from ``rng`` so consecutive
        glyphs are never pixel-identical.
        """
        if not self.available or sp <= 0.0:
            return None

        cls_name = _map_category_to_class(category, subtype)
        if cls_name is None:
            return None
        tmpl = self.sample_template(cls_name, rng)
        if tmpl is None or not tmpl.strokes_centered:
            return None

        st = style or {}
        slant_deg = float(st.get("slant_deg", 0.0)) + float(rng.normal(0.0, 3.2))
        shear = math.tan(math.radians(float(np.clip(slant_deg, -22.0, 24.0))))

        # Normalize scale to fit cleanly inside hw_score_sim's expected metric envelope
        sx_base, sy_base = _category_scale_factors(category, cls_name, tmpl, st)
        sx = sx_base * float(rng.uniform(0.91, 1.10))
        sy = sy_base * float(rng.uniform(0.91, 1.10))
        rot_rad = math.radians(float(rng.normal(0.0, 2.8)))
        cos_r = math.cos(rot_rad)
        sin_r = math.sin(rot_rad)
        jitter_px = max(0.20, float(sp) * 0.022)
        dx_glob = float(rng.normal(0.0, 0.020 * sp))
        dy_glob = float(np.clip(rng.normal(0.0, 0.018 * sp), -0.025 * sp, 0.025 * sp))

        out_strokes: List[np.ndarray] = []
        for st_arr in tmpl.strokes_centered:
            pts = np.asarray(st_arr, dtype=np.float64)
            if len(pts) < 2:
                continue
            lx = pts[:, 0] * (sx * sp)
            ly = pts[:, 1] * (sy * sp)
            # Apply slight writer slant + micro-rotation + per-vertex motor jitter
            rx = lx * cos_r - ly * sin_r - ly * shear * 0.45
            ry = lx * sin_r + ly * cos_r
            px = cx + dx_glob + rx + rng.normal(0.0, jitter_px, size=len(pts))
            py = cy + dy_glob + ry + rng.normal(0.0, jitter_px, size=len(pts))
            out_strokes.append(np.column_stack((px, py)).astype(np.float64))
        return out_strokes if out_strokes else None


_EMPTY_BANK = ScoreStrokeBank(
    available=False,
    source_path=None,
    total_strokes=0,
    classes={},
    class_stats={},
    writers=(),
)

_BANK_CACHE: Dict[Tuple[str, int, int], ScoreStrokeBank] = {}


def clear_scorestroke_cache() -> None:
    """Clear the cached ScoreStroke bank (useful for tests)."""
    _BANK_CACHE.clear()


def _map_category_to_class(category: str, subtype: str) -> Optional[str]:
    cat = str(category).strip().lower()
    sub = str(subtype).strip().lower()
    if cat == "notehead":
        return "note_event"
    if cat == "clef":
        if sub.startswith("g"):
            return "clef_treble"
        if sub.startswith("f"):
            return "clef_bass"
        if sub.startswith("c"):
            return "clef_alto"
        return None
    if cat == "accidental":
        if sub == "flat":
            return "accidental_flat"
        if sub == "sharp":
            return "accidental_sharp"
        return None
    if cat == "rest":
        if sub == "quarter":
            return "rest_quarter"
        if sub in ("eighth", "8"):
            return "rest_eighth"
        if sub in ("half", "2"):
            return "rest_half"
        return None
    if cat == "slur":
        return "slur_tie"
    return None


def _category_scale_factors(
    category: str,
    cls_name: str,
    tmpl: ScoreStrokeTemplate,
    style: Mapping[str, Any],
) -> Tuple[float, float]:
    """Compute (sx, sy) scaling factors so human strokes match hw_score_sim sp proportions."""
    if category == "notehead":
        nh_scale = float(np.clip(style.get("notehead_scale", 1.0), 0.70, 1.35))
        aspect = float(np.clip(style.get("notehead_aspect", 1.0), 0.55, 1.65))
        target_w = 1.18 * nh_scale * (aspect ** 0.35)
        target_h = 0.88 * nh_scale / (aspect ** 0.20)
        sx = target_w / max(0.35, tmpl.width_sp)
        sy = target_h / max(0.30, tmpl.height_sp)
        return (float(np.clip(sx, 0.55, 1.45)), float(np.clip(sy, 0.55, 1.45)))
    if cls_name == "clef_treble":
        # Keep treble clef bounded safely inside ~[4.8..6.4] sp tall
        sy = float(np.clip(5.6 / max(2.5, tmpl.height_sp), 0.70, 1.25))
        sx = float(np.clip(sy * float(np.clip(1.8 / max(0.8, tmpl.width_sp), 0.82, 1.18)), 0.70, 1.30))
        return (sx, sy)
    if cls_name == "clef_bass":
        sy = float(np.clip(3.2 / max(1.6, tmpl.height_sp), 0.75, 1.25))
        sx = float(np.clip(sy, 0.75, 1.25))
        return (sx, sy)
    if cls_name == "clef_alto":
        sy = float(np.clip(3.9 / max(2.0, tmpl.height_sp), 0.75, 1.25))
        sx = float(np.clip(sy, 0.75, 1.25))
        return (sx, sy)
    if cls_name == "accidental_flat":
        sy = float(np.clip(2.05 / max(1.0, tmpl.height_sp), 0.78, 1.30))
        sx = float(np.clip(sy, 0.78, 1.30))
        return (sx, sy)
    if cls_name == "accidental_sharp":
        sy = float(np.clip(1.95 / max(1.0, tmpl.height_sp), 0.78, 1.35))
        sx = float(np.clip(1.10 / max(0.6, tmpl.width_sp), 0.75, 1.25))
        return (sx, sy)
    if cls_name == "rest_quarter":
        sy = float(np.clip(2.55 / max(1.2, tmpl.height_sp), 0.75, 1.25))
        sx = float(np.clip(sy, 0.75, 1.25))
        return (sx, sy)
    if cls_name == "rest_eighth":
        sy = float(np.clip(1.85 / max(0.9, tmpl.height_sp), 0.78, 1.28))
        sx = float(np.clip(sy, 0.78, 1.28))
        return (sx, sy)
    if cls_name == "rest_half":
        sx = float(np.clip(1.05 / max(0.5, tmpl.width_sp), 0.75, 1.30))
        sy = float(np.clip(0.32 / max(0.10, tmpl.height_sp), 0.65, 1.40))
        return (sx, sy)
    return (1.0, 1.0)


def resolve_scorestroke_path(path: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Resolve the ScoreStroke JSON path from argument, env var, or default discovery.

    When ``path`` is explicitly passed or ``HW_SCORE_SIM_SCORESTROKE_JSON`` is set,
    only that explicit path is checked (if missing, returns ``None`` for clean fallback).
    """
    if path is not None:
        p = Path(path)
        return p if p.is_file() else None

    env_val = os.environ.get(DEFAULT_SCORESTROKE_ENV, "").strip()
    if env_val:
        p = Path(env_val)
        return p if p.is_file() else None

    for cand in _DEFAULT_DISCOVERY_PATHS:
        if cand.is_file():
            return cand
    return None


def _normalize_item_strokes(
    cls_name: str,
    item: Mapping[str, Any],
) -> Optional[ScoreStrokeTemplate]:
    raw_strokes = item.get("strokes_norm")
    if not isinstance(raw_strokes, list) or not raw_strokes:
        return None

    writer_id = str(item.get("writer_id", "unknown"))
    era = str(item.get("era", "20c_21c"))
    sw_sp = float(item.get("stroke_width_sp", 0.14) or 0.14)
    y_off_sp = float(item.get("y_staff_offset_sp", 0.0) or 0.0)

    if cls_name == "note_event":
        # Extract compact notehead-like sub-stroke(s) from the full note_event,
        # excluding tall stems and wide beams so notehead center aligns on pitch cy.
        head_candidates: List[Tuple[float, np.ndarray]] = []
        for st in raw_strokes:
            if not isinstance(st, Sequence) or len(st) < 5:
                continue
            arr = np.asarray(st, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
                continue
            w = float(arr[:, 0].max() - arr[:, 0].min())
            h = float(arr[:, 1].max() - arr[:, 1].min())
            if 0.48 <= w <= 1.60 and 0.36 <= h <= 1.38 and 0.45 <= (w / max(1e-6, h)) <= 2.30:
                area = w * h
                head_candidates.append((area, arr))
        if not head_candidates:
            return None
        # Keep the primary compact head stroke centered at (0, 0)
        head_candidates.sort(key=lambda pair: pair[0], reverse=True)
        best_arr = head_candidates[0][1]
        cx = 0.5 * float(best_arr[:, 0].min() + best_arr[:, 0].max())
        cy = 0.5 * float(best_arr[:, 1].min() + best_arr[:, 1].max())
        w_sp = float(best_arr[:, 0].max() - best_arr[:, 0].min())
        h_sp = float(best_arr[:, 1].max() - best_arr[:, 1].min())
        centered = (np.column_stack((best_arr[:, 0] - cx, best_arr[:, 1] - cy)).astype(np.float64),)
        return ScoreStrokeTemplate(
            symbol_class=cls_name,
            writer_id=writer_id,
            era=era,
            width_sp=w_sp,
            height_sp=h_sp,
            y_staff_offset_sp=y_off_sp,
            stroke_width_sp=sw_sp,
            strokes_centered=centered,
        )

    parsed_arrays: List[np.ndarray] = []
    for st in raw_strokes:
        if not isinstance(st, Sequence) or len(st) < 2:
            continue
        arr = np.asarray(st, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            continue
        parsed_arrays.append(arr)
    if not parsed_arrays:
        return None

    stacked = np.concatenate(parsed_arrays, axis=0)
    x_min, y_min = float(stacked[:, 0].min()), float(stacked[:, 1].min())
    x_max, y_max = float(stacked[:, 0].max()), float(stacked[:, 1].max())
    w_sp = max(1e-4, x_max - x_min)
    h_sp = max(1e-4, y_max - y_min)
    cx = 0.5 * (x_min + x_max)

    if cls_name in _CLEF_ANCHOR_SP:
        anchor_local = _CLEF_ANCHOR_SP[cls_name] - y_off_sp
        cy = float(np.clip(anchor_local, y_min + 0.22 * h_sp, y_max - 0.18 * h_sp))
    elif cls_name == "accidental_flat":
        # Flat belly sits ~70% down from top of bbox
        cy = y_min + 0.70 * h_sp
    else:
        cy = 0.5 * (y_min + y_max)

    centered_tuple = tuple(
        np.column_stack((arr[:, 0] - cx, arr[:, 1] - cy)).astype(np.float64)
        for arr in parsed_arrays
    )
    return ScoreStrokeTemplate(
        symbol_class=cls_name,
        writer_id=writer_id,
        era=era,
        width_sp=w_sp,
        height_sp=h_sp,
        y_staff_offset_sp=y_off_sp,
        stroke_width_sp=sw_sp,
        strokes_centered=centered_tuple,
    )


def load_scorestroke_bank(
    path: Optional[Union[str, Path]] = None,
    *,
    use_cache: bool = True,
) -> ScoreStrokeBank:
    """Load ScoreStroke MIT vector templates, returning an empty bank if unavailable."""
    resolved = resolve_scorestroke_path(path)
    if resolved is None:
        return _EMPTY_BANK

    try:
        stat = resolved.stat()
        cache_key = (str(resolved.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        return _EMPTY_BANK

    if use_cache and cache_key in _BANK_CACHE:
        return _BANK_CACHE[cache_key]

    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception:
        return _EMPTY_BANK

    raw_classes = raw.get("classes") if isinstance(raw, dict) else None
    if not isinstance(raw_classes, dict) or not raw_classes:
        return _EMPTY_BANK

    parsed_classes: Dict[str, Tuple[ScoreStrokeTemplate, ...]] = {}
    class_stats: Dict[str, Dict[str, float]] = {}
    writers_set: set[str] = set()
    total_strokes = 0

    for cls_name in sorted(raw_classes.keys()):
        items = raw_classes.get(cls_name)
        if not isinstance(items, list):
            continue
        tmpls: List[ScoreStrokeTemplate] = []
        widths: List[float] = []
        heights: List[float] = []
        sws: List[float] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            t = _normalize_item_strokes(cls_name, it)
            if t is None:
                continue
            tmpls.append(t)
            writers_set.add(t.writer_id)
            total_strokes += len(t.strokes_centered)
            widths.append(t.width_sp)
            heights.append(t.height_sp)
            sws.append(t.stroke_width_sp)
        if tmpls:
            parsed_classes[cls_name] = tuple(tmpls)
            w_arr = np.asarray(widths, dtype=np.float64)
            h_arr = np.asarray(heights, dtype=np.float64)
            sw_arr = np.asarray(sws, dtype=np.float64)
            w_mean = max(1e-4, float(w_arr.mean()))
            h_mean = max(1e-4, float(h_arr.mean()))
            sw_mean = max(1e-4, float(sw_arr.mean()))
            class_stats[cls_name] = {
                "count": float(len(tmpls)),
                "width_sp_mean": w_mean,
                "width_cv": float(w_arr.std() / w_mean),
                "height_sp_mean": h_mean,
                "height_cv": float(h_arr.std() / h_mean),
                "stroke_width_sp_mean": sw_mean,
                "stroke_width_cv": float(sw_arr.std() / sw_mean),
            }

    if not parsed_classes:
        return _EMPTY_BANK

    bank = ScoreStrokeBank(
        available=True,
        source_path=str(resolved),
        total_strokes=total_strokes,
        classes=parsed_classes,
        class_stats=class_stats,
        writers=tuple(sorted(writers_set)),
    )
    if use_cache:
        _BANK_CACHE[cache_key] = bank
    return bank


def is_scorestroke_available(path: Optional[Union[str, Path]] = None) -> bool:
    """Return True if a valid ScoreStroke JSON bank can be loaded."""
    return load_scorestroke_bank(path).available


def is_scorestroke_enabled(style: Optional[Mapping[str, Any]] = None) -> bool:
    """Return True if ScoreStroke vector enrichment should be active for ``style``."""
    st = style or {}
    if (
        bool(st.get("is_tablet_stylus", False))
        or bool(st.get("exact_archetype", False))
        or bool(st.get("dense_archival", False))
        or bool(st.get("hairline_ink_mode"))
    ):
        return False
    explicit = st.get("use_scorestroke_vectors")
    if explicit is False:
        return False
    if explicit is True:
        return True
    blend = st.get("scorestroke_blend")
    if blend is not None and float(blend) > 0.0:
        return True
    if os.environ.get(DEFAULT_ENABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if os.environ.get(DEFAULT_SCORESTROKE_ENV, "").strip():
        return True
    return False


def resolve_scorestroke_blend(style: Optional[Mapping[str, Any]] = None) -> float:
    """Return probability [0, 1] for sampling ScoreStroke human polylines."""
    if not is_scorestroke_enabled(style):
        return 0.0
    st = style or {}
    raw = st.get("scorestroke_blend")
    if raw is not None:
        return float(np.clip(float(raw), 0.0, 1.0))
    return 0.35


__all__ = [
    "DEFAULT_ENABLE_ENV",
    "DEFAULT_SCORESTROKE_ENV",
    "ScoreStrokeBank",
    "ScoreStrokeTemplate",
    "clear_scorestroke_cache",
    "is_scorestroke_available",
    "is_scorestroke_enabled",
    "load_scorestroke_bank",
    "resolve_scorestroke_blend",
    "resolve_scorestroke_path",
]
