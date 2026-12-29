"""54 visually distinct handwritten structural glyph archetypes (Clefs, Key Signatures, Barlines).

Self-contained module implementing:
  - 18 Clef archetypes (`CLEF_ARCHETYPES`), each supporting G, F, C, G8vb, and G8va
  - 18 Key Signature & Accidental archetypes (`KEYSIG_ARCHETYPES`), varying both
    accidental glyph morphology (#, b, natural, double_sharp, double_flat) and
    key-signature horizontal spacing, staggering, and baseline drift
  - 18 Barline archetypes (`BARLINE_ARCHETYPES`), varying single, double, final,
    repeat_start, repeat_end, and repeat_both geometry, stroke physics, and repeat dots

Designed to plug cleanly into `glyph_variants.py` and `styles.py` without modifying
them directly. All rendering uses `stroke_engine.py` primitives (`StrokeCanvas`,
`draw_calligraphic_polyline`, `draw_filled_blob`).
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .stroke_engine import (
    RGBLike,
    StrokeCanvas,
    draw_calligraphic_polyline,
    draw_filled_blob,
)


# ---------------------------------------------------------------------------
# Archetype Registries (18 + 18 + 18 = 54)
# ---------------------------------------------------------------------------

CLEF_ARCHETYPES: Tuple[str, ...] = (
    "classic_engraved",
    "baroque_ornate_scroll",
    "hurried_single_loop",
    "tall_spindly_g",
    "stubby_compact",
    "minimal_s_slash",
    "figure_8_treble",
    "beethoven_wild_slash",
    "chopin_delicate_spiral",
    "jazz_realbook_bold",
    "sharp_angular_modern",
    "detached_dot_bass",
    "open_c_hook_bass",
    "double_bar_c_clef",
    "bracket_c_clef",
    "calligraphic_broad_nib",
    "tremor_shaky_clef",
    "backslant_lefty_clef",
    "historical_h_c_clef",
    "closed_loop_bass",
    "vertical_slash_bass",
)

KEYSIG_ARCHETYPES: Tuple[str, ...] = (
    "classic_neat",
    "tall_narrow_sharp",
    "wide_slanted_hash",
    "hurried_x_sharp",
    "open_loop_flat",
    "pointed_teardrop_flat",
    "tiny_pinprick_acc",
    "oversized_bold_acc",
    "crammed_tight_cluster",
    "wide_spread_keysig",
    "ascending_drift_keysig",
    "descending_drift_keysig",
    "double_stroke_sketch",
    "calligraphic_nib_acc",
    "baroque_vertical_flat",
    "jazz_heavy_marker_acc",
    "hairline_needle_acc",
    "jagged_zigzag_acc",
    # Flat/sharp hard-negative archetypes (confusable shapes for 1-flat / >=5-flat keys)
    "flat_sharp_lookalike_hardneg",
    "sharp_flat_lookalike_hardneg",
)

BARLINE_ARCHETYPES: Tuple[str, ...] = (
    "crisp_vertical",
    "tall_overshoot",
    "short_clipped_inside",
    "steep_forward_slant",
    "back_slant_lefty",
    "bowed_curved_bar",
    "s_wobble_freehand",
    "heavy_thick_marker",
    "hairline_faint",
    "tapered_quill_bar",
    "double_pass_sketch",
    "gapped_broken_bar",
    "hooked_top_bottom_serif",
    "wide_double_gap",
    "tight_double_gap",
    "oversized_repeat_blobs",
    "tiny_pinprick_repeat_dots",
    "slashed_repeat_ticks",
)

# Key-signature diatonic staff steps (0 = bottom line, 8 = top line)
_SHARP_STEPS: Dict[str, Tuple[int, ...]] = {
    "G": (8, 5, 9, 6, 3, 7, 4),
    "G-1": (6, 3, 7, 4, 1, 5, 2),
    "G-2": (8, 5, 9, 6, 3, 7, 4),
    "G-3": (3, 7, 4, 8, 5, 2, 6),
    "G-4": (5, 2, 6, 3, 7, 4, 1),
    "G-5": (7, 4, 8, 5, 2, 6, 3),
    "F": (6, 3, 7, 4, 1, 5, 2),
    "F-1": (7, 4, 8, 5, 2, 6, 3),
    "F-2": (2, 6, 3, 7, 4, 8, 5),
    "F-3": (4, 1, 5, 2, 6, 3, 7),
    "F-4": (6, 3, 7, 4, 1, 5, 2),
    "F-5": (8, 5, 9, 6, 3, 7, 4),
    "C": (7, 4, 8, 5, 2, 6, 3),
    "C-1": (3, 7, 4, 8, 5, 2, 6),
    "C-2": (5, 2, 6, 3, 7, 4, 1),
    "C-3": (7, 4, 8, 5, 2, 6, 3),
    "C-4": (2, 6, 3, 7, 4, 8, 5),
    "C-5": (4, 1, 5, 2, 6, 3, 7),
}

_FLAT_STEPS: Dict[str, Tuple[int, ...]] = {
    "G": (4, 7, 3, 6, 2, 5, 1),
    "G-1": (2, 5, 1, 4, 0, 3, -1),
    "G-2": (4, 7, 3, 6, 2, 5, 1),
    "G-3": (6, 2, 5, 1, 4, 0, 3),
    "G-4": (8, 4, 7, 3, 6, 2, 5),
    "G-5": (3, 6, 2, 5, 1, 4, 0),
    "F": (2, 5, 1, 4, 0, 3, -1),
    "F-1": (3, 6, 2, 5, 1, 4, 0),
    "F-2": (5, 8, 4, 7, 3, 6, 2),
    "F-3": (7, 3, 6, 2, 5, 1, 4),
    "F-4": (2, 5, 1, 4, 0, 3, -1),
    "F-5": (4, 7, 3, 6, 2, 5, 1),
    "C": (3, 6, 2, 5, 1, 4, 0),
    "C-1": (6, 2, 5, 1, 4, 0, 3),
    "C-2": (8, 4, 7, 3, 6, 2, 5),
    "C-3": (3, 6, 2, 5, 1, 4, 0),
    "C-4": (5, 8, 4, 7, 3, 6, 2),
    "C-5": (7, 3, 6, 2, 5, 1, 4),
}


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _resolve_canvas(engine: Any) -> StrokeCanvas:
    """Accept either a StrokeCanvas directly or an engine wrapper exposing `.canvas`."""
    if isinstance(engine, StrokeCanvas):
        return engine
    if hasattr(engine, "canvas") and isinstance(engine.canvas, StrokeCanvas):
        return engine.canvas
    return engine


def _resolve_ink_rgb(style: Optional[dict], color_rgb: Optional[RGBLike] = None) -> RGBLike:
    if color_rgb is not None:
        return color_rgb
    if style and "ink_rgb" in style:
        return style["ink_rgb"]
    return (0.10, 0.10, 0.12)


@lru_cache(maxsize=64)
def _cubic_basis(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    return mt**3, 3.0 * (mt**2) * t, 3.0 * mt * (t**2), t**3


@lru_cache(maxsize=64)
def _quad_basis(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    return mt**2, 2.0 * mt * t, t**2


def _eval_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int = 16) -> np.ndarray:
    b0, b1, b2, b3 = _cubic_basis(n)
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _eval_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n: int = 12) -> np.ndarray:
    b0, b1, b2 = _quad_basis(n)
    return b0 * p0 + b1 * p1 + b2 * p2


def _eval_catmull_rom(ctrl: np.ndarray, samples_per_seg: int = 8) -> np.ndarray:
    pts = np.asarray(ctrl, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    p_ext = np.vstack((2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]))
    out: List[np.ndarray] = []
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = p_ext[i], p_ext[i + 1], p_ext[i + 2], p_ext[i + 3]
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(seg)
    out.append(pts[-1:])
    return np.vstack(out)


def _transform_pts(
    pts_norm: np.ndarray,
    cx: float,
    cy: float,
    sp: float,
    rng: np.random.Generator,
    sx: float = 1.0,
    sy: float = 1.0,
    slant_deg: float = 0.0,
    jitter_sp: float = 0.04,
    scale_jitter: float = 0.06,
    slant_jitter_deg: float = 3.2,
    offset_jitter_sp: float = 0.025,
) -> np.ndarray:
    """Scale, slant, jitter, and place normalized (in sp units) control points.

    Applies per-instance scale, slant, and micro-position jitter so repeated
    clefs and accidentals on a page are never geometric clones.
    """
    pts = np.asarray(pts_norm, dtype=np.float64).copy()
    if jitter_sp > 0.0:
        pts += rng.normal(0.0, jitter_sp, size=pts.shape)
    sx_eff = sx * (1.0 + float(np.clip(rng.normal(0.0, scale_jitter), -0.18, 0.18))) if scale_jitter > 0.0 else sx
    sy_eff = sy * (1.0 + float(np.clip(rng.normal(0.0, scale_jitter), -0.18, 0.18))) if scale_jitter > 0.0 else sy
    slant_eff = slant_deg + (float(rng.normal(0.0, slant_jitter_deg)) if slant_jitter_deg > 0.0 else 0.0)
    shear = math.tan(math.radians(float(np.clip(slant_eff, -30.0, 30.0))))
    x = pts[:, 0] * sx_eff - pts[:, 1] * shear
    y = pts[:, 1] * sy_eff
    ox = float(rng.normal(0.0, offset_jitter_sp * sp)) if offset_jitter_sp > 0.0 else 0.0
    oy = float(rng.normal(0.0, offset_jitter_sp * sp)) if offset_jitter_sp > 0.0 else 0.0
    return np.column_stack((cx + ox + x * sp, cy + oy + y * sp))


def _stable_index(key: str, modulo: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % modulo


def _parse_clef_spec(clef_kind: str) -> Tuple[str, int, int]:
    """Return (sign, line, octave_shift) where sign in {'G', 'F', 'C', 'P', 'T'} and line in 1..6."""
    raw = str(clef_kind).strip().upper().replace("_", "-")
    shift = 0
    if "15MB" in raw:
        shift = -2
    elif "15MA" in raw:
        shift = 2
    elif raw.endswith("-15") or "-15-" in raw:
        shift = -2
    elif raw.endswith("+15") or "+15-" in raw:
        shift = 2
    elif "8VB" in raw:
        shift = -1
    elif "8VA" in raw:
        shift = 1
    elif raw.endswith("-8") or "-8-" in raw:
        shift = -1
    elif raw.endswith("+8") or "+8-" in raw:
        shift = 1

    # Named clef aliases
    if "SOPRANO" in raw and "MEZZO" not in raw:
        return "C", 1, shift
    if "MEZZO" in raw:
        return "C", 2, shift
    if "ALTO" in raw:
        return "C", 3, shift
    if "TENOR" in raw:
        return "C", 4, shift
    if "BARITONE" in raw:
        return "F", 3, shift
    if raw in ("NONE", "CLEF-NONE", "N-0"):
        return "N", 0, 0

    # Strip optional "CLEF-" prefix and octave suffix before parsing sign/line digit
    cleaned = raw
    if cleaned.startswith("CLEF-"):
        cleaned = cleaned[5:]
    for suf in ("-15MB", "15MB", "-15MA", "15MA", "-15", "+15", "-8VB", "8VB", "-8VA", "8VA", "-8", "+8"):
        cleaned = cleaned.replace(suf, "")
    cleaned = cleaned.strip("-")

    if (
        "TAB" in cleaned
        or cleaned == "T"
        or cleaned.startswith("T-")
        or cleaned.startswith("CLEF-T")
    ):
        n_lines = 6
        for ch in reversed(cleaned):
            if ch.isdigit() and 1 <= int(ch) <= 8:
                n_lines = int(ch)
                break
        return "T", n_lines, 0

    if "PERC" in cleaned or cleaned in ("P", "P-1", "P-2", "P-3", "P-4", "P-5", "CLEF-P-2", "NEUTRAL", "UNPITCHED"):
        line = 2
        for ch in reversed(cleaned):
            if ch.isdigit() and 1 <= int(ch) <= 5:
                line = int(ch)
                break
        return "P", line, 0

    if cleaned.startswith("G") or "TREBLE" in cleaned:
        sign, default_line = "G", 2
    elif cleaned.startswith("F") or "BASS" in cleaned:
        sign, default_line = "F", 4
    else:
        sign, default_line = "C", 3

    line = default_line
    rest = cleaned[1:].lstrip("-") if cleaned and cleaned[0] in ("G", "F", "C") else ""
    if rest and rest[0].isdigit():
        parsed_line = int(rest[0])
        if 1 <= parsed_line <= 5:
            line = parsed_line
    return sign, line, shift


def _normalize_clef_kind(clef_kind: str) -> Tuple[str, int]:
    """Return (clef_key, octave_shift) where clef_key includes line (e.g. 'G-2', 'F-3', 'C-1', 'C-4')."""
    sign, line, shift = _parse_clef_spec(clef_kind)
    return f"{sign}-{line}", shift


def _normalize_acc_kind(acc_kind: str) -> str:
    raw = str(acc_kind).strip().lower().replace("-", "_")
    if raw in ("#", "sharp", "is", "s"):
        return "sharp"
    if raw in ("b", "flat", "es", "f"):
        return "flat"
    if raw in ("n", "nat", "natural", "♮"):
        return "natural"
    if raw in ("x", "##", "double_sharp", "doublesharp", "isis"):
        return "double_sharp"
    if raw in ("bb", "double_flat", "doubleflat", "eses"):
        return "double_flat"
    if raw in ("q#", "quarter_sharp", "quartersharp", "half_sharp"):
        return "quarter_sharp"
    if raw in ("qb", "quarter_flat", "quarterflat", "half_flat"):
        return "quarter_flat"
    if raw in ("3q#", "three_quarters_sharp", "sesquisharp"):
        return "three_quarters_sharp"
    if raw in ("3qb", "three_quarters_flat", "sesquiflat"):
        return "three_quarters_flat"
    return "sharp"


def _normalize_bar_kind(bar_kind: str) -> str:
    raw = str(bar_kind).strip().lower().replace("-", "_")
    aliases = {
        "single": "single",
        "regular": "single",
        "double": "double",
        "final": "final",
        "end": "final",
        "light_heavy": "final",
        "repeat_start": "repeat_start",
        "repeat_left": "repeat_start",
        "start_repeat": "repeat_start",
        "repeat_end": "repeat_end",
        "repeat_right": "repeat_end",
        "end_repeat": "repeat_end",
        "repeat_both": "repeat_both",
        "repeat_both_sides": "repeat_both",
    }
    return aliases.get(raw, "single")


# ---------------------------------------------------------------------------
# Style -> Structural Archetype Resolver
# ---------------------------------------------------------------------------


def resolve_structural_archetypes(style: dict) -> Tuple[str, str, str]:
    """Deterministically resolve (clef_archetype, keysig_archetype, barline_archetype).

    Respects explicit `clef_archetype`, `keysig_archetype`, and `barline_archetype`
    keys when valid; otherwise maps deterministically from style metadata (`name`,
    `era`, and nib/slant/tremor cues).
    """
    st = style or {}
    name = str(st.get("name", "")).strip().lower()
    era = str(st.get("era", "")).strip().lower()
    slant = float(st.get("slant_deg", 0.0))
    tremor = float(st.get("tremor_px", 0.25))
    stroke_scale = float(st.get("stroke_scale", 1.0))
    overshoot = float(st.get("barline_overshoot_sp", 0.16))
    ornate = float(st.get("clef_ornate", 0.5))

    # 1. Clef archetype
    clef = st.get("clef_archetype")
    if clef not in CLEF_ARCHETYPES:
        if "baroque" in name or "bach" in name or "baroque" in era:
            clef = "baroque_ornate_scroll"
        elif "chopin" in name or "delicate" in name or "salon" in name:
            clef = "chopin_delicate_spiral"
        elif ornate >= 0.85:
            clef = "baroque_ornate_scroll"
        elif "tremor" in name or "shaky" in name or tremor >= 0.9:
            clef = "tremor_shaky_clef"
        elif "realbook" in name or "jazz" in name or "marker" in name:
            clef = "jazz_realbook_bold"
        elif "lefty" in name or slant <= -10.0:
            clef = "backslant_lefty_clef"
        elif "beethoven" in name or "wild" in name or "frantic" in name:
            clef = "beethoven_wild_slash"
        elif "calligraph" in name or "quill" in name:
            clef = "calligraphic_broad_nib"
        elif "modern" in name or "angular" in name:
            clef = "sharp_angular_modern"
        elif "sketch" in name or "hurried" in name or ornate <= 0.18:
            clef = "hurried_single_loop"
        elif name:
            clef = CLEF_ARCHETYPES[_stable_index(f"clef:{name}:{era}", len(CLEF_ARCHETYPES))]
        else:
            clef = "classic_engraved"

    # 2. Key-signature / accidental archetype
    keysig = st.get("keysig_archetype")
    if keysig not in KEYSIG_ARCHETYPES:
        if "baroque" in name or "bach" in name or "baroque" in era:
            keysig = "baroque_vertical_flat"
        elif "realbook" in name or "jazz" in name or "marker" in name:
            keysig = "jazz_heavy_marker_acc"
        elif "calligraph" in name or "quill" in name:
            keysig = "calligraphic_nib_acc"
        elif "chopin" in name or "hairline" in name or stroke_scale <= 0.65:
            keysig = "hairline_needle_acc"
        elif "beethoven" in name or "sketch" in name or "hurried" in name:
            keysig = "hurried_x_sharp"
        elif stroke_scale >= 1.45:
            keysig = "jazz_heavy_marker_acc"
        elif "cram" in name or float(st.get("end_bar_cram", 0.0)) >= 0.5:
            keysig = "crammed_tight_cluster"
        elif name:
            plain_keysig = tuple(a for a in KEYSIG_ARCHETYPES if a not in KEYSIG_HARD_NEGATIVE_ARCHETYPES)
            keysig = plain_keysig[_stable_index(f"keysig:{name}:{era}", len(plain_keysig))]
        else:
            keysig = "classic_neat"

    # 3. Barline archetype
    barline = st.get("barline_archetype")
    if barline not in BARLINE_ARCHETYPES:
        if "lefty" in name or slant <= -10.0:
            barline = "back_slant_lefty"
        elif "baroque" in name or "bach" in name or "baroque" in era:
            barline = "tapered_quill_bar"
        elif "realbook" in name or "jazz" in name or "marker" in name:
            barline = "heavy_thick_marker"
        elif "tremor" in name or "shaky" in name or tremor >= 0.9:
            barline = "s_wobble_freehand"
        elif slant >= 11.0 or "beethoven" in name:
            barline = "steep_forward_slant"
        elif stroke_scale >= 1.45:
            barline = "heavy_thick_marker"
        elif "hairline" in name or "faint" in name or stroke_scale <= 0.65:
            barline = "hairline_faint"
        elif "quill" in name:
            barline = "tapered_quill_bar"
        elif overshoot >= 0.45:
            barline = "tall_overshoot"
        elif name:
            barline = BARLINE_ARCHETYPES[_stable_index(f"barline:{name}:{era}", len(BARLINE_ARCHETYPES))]
        else:
            barline = "crisp_vertical"

    return str(clef), str(keysig), str(barline)


# ---------------------------------------------------------------------------
# 1. CLEF ARCHETYPES (18 distinct styles x G, F, C, G8vb, G8va)
# ---------------------------------------------------------------------------


def _clef_style_params(archetype: str, style: dict) -> Tuple[dict, dict]:
    """Return (local_stroke_style, morph_cfg) for a clef archetype."""
    local = dict(style or {})
    base_slant = float(local.get("slant_deg", 0.0))
    cfg: Dict[str, Any] = {
        "sx": 1.0,
        "sy": 1.0,
        "slant": base_slant,
        "w_mult": 1.0,
        "jitter": 0.04,
        "smooth": True,
        "dot_r": 0.21,
        "dot_dx": 1.06,
        "mode": archetype,
    }

    if archetype == "classic_engraved":
        cfg.update(sx=1.0, sy=1.0, slant=0.0, w_mult=1.05, jitter=0.025)
    elif archetype == "baroque_ornate_scroll":
        cfg.update(sx=1.08, sy=1.10, slant=4.0, w_mult=1.08, dot_r=0.25)
        local["nib_angle_deg"] = 38.0
        local["nib_min_ratio"] = 0.24
    elif archetype == "hurried_single_loop":
        cfg.update(sx=0.95, sy=0.96, slant=10.0, w_mult=0.95, jitter=0.06)
    elif archetype == "tall_spindly_g":
        cfg.update(sx=0.68, sy=1.38, slant=2.0, w_mult=0.72, jitter=0.03)
    elif archetype == "stubby_compact":
        cfg.update(sx=1.32, sy=0.72, slant=0.0, w_mult=1.22, jitter=0.035)
    elif archetype == "minimal_s_slash":
        cfg.update(sx=0.92, sy=1.02, slant=8.0, w_mult=1.05, jitter=0.045)
    elif archetype == "figure_8_treble":
        cfg.update(sx=1.04, sy=1.05, slant=3.0, w_mult=1.05, jitter=0.03)
    elif archetype == "beethoven_wild_slash":
        cfg.update(sx=1.18, sy=1.22, slant=19.0, w_mult=1.28, jitter=0.075)
        local["wobble_px"] = max(float(local.get("wobble_px", 0.7)), 1.35)
    elif archetype == "chopin_delicate_spiral":
        cfg.update(sx=0.94, sy=1.14, slant=9.0, w_mult=0.58, jitter=0.025, dot_r=0.14)
        local["nib_min_ratio"] = 0.25
    elif archetype == "jazz_realbook_bold":
        cfg.update(sx=1.12, sy=0.98, slant=5.0, w_mult=1.72, jitter=0.04, dot_r=0.29)
        local["nib_min_ratio"] = 0.88
    elif archetype == "sharp_angular_modern":
        cfg.update(sx=1.02, sy=1.06, slant=0.0, w_mult=1.05, jitter=0.02, smooth=False)
    elif archetype == "detached_dot_bass":
        cfg.update(sx=0.96, sy=1.00, slant=2.0, w_mult=1.02, dot_r=0.33, dot_dx=1.48)
    elif archetype == "open_c_hook_bass":
        cfg.update(sx=1.16, sy=1.04, slant=4.0, w_mult=1.08, dot_dx=1.18)
    elif archetype == "double_bar_c_clef":
        cfg.update(sx=1.05, sy=1.04, slant=0.0, w_mult=1.12)
    elif archetype == "bracket_c_clef":
        cfg.update(sx=1.04, sy=1.04, slant=0.0, w_mult=1.10, smooth=False)
    elif archetype == "calligraphic_broad_nib":
        cfg.update(sx=1.06, sy=1.06, slant=6.0, w_mult=1.42, jitter=0.03)
        local["nib_angle_deg"] = 44.0
        local["nib_min_ratio"] = 0.13
    elif archetype == "tremor_shaky_clef":
        cfg.update(sx=1.00, sy=1.02, slant=2.0, w_mult=0.96, jitter=0.095)
        local["tremor_px"] = max(float(local.get("tremor_px", 0.25)), 1.85)
        local["wobble_px"] = max(float(local.get("wobble_px", 0.7)), 1.65)
    elif archetype == "backslant_lefty_clef":
        cfg.update(sx=1.02, sy=1.02, slant=-20.0, w_mult=1.06, jitter=0.04)
        local["nib_angle_deg"] = -36.0
    elif archetype == "historical_h_c_clef":
        cfg.update(sx=1.02, sy=1.04, slant=2.0, w_mult=1.10, jitter=0.035)
    elif archetype == "closed_loop_bass":
        cfg.update(sx=1.04, sy=1.02, slant=3.0, w_mult=1.08, jitter=0.035)
    elif archetype == "vertical_slash_bass":
        cfg.update(sx=0.96, sy=1.06, slant=6.0, w_mult=1.12, jitter=0.04)
    return local, cfg


def _draw_small_octave_8(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    ctrl = np.array([
        [0.02, -0.58],
        [-0.30, -0.32],
        [0.02, -0.02],
        [0.32, 0.30],
        [0.00, 0.58],
        [-0.32, 0.30],
        [-0.02, -0.02],
        [0.30, -0.32],
        [0.02, -0.58],
    ], dtype=np.float64)
    pts = _transform_pts(
        ctrl, cx, cy, sp, rng,
        sx=0.92 * cfg["sx"], sy=0.92, slant_deg=cfg["slant"], jitter_sp=0.025,
    )
    path = _eval_catmull_rom(pts, 6) if cfg["smooth"] else pts
    w = max(1.15, sp * 0.175 * cfg["w_mult"])
    draw_calligraphic_polyline(canvas, path, color_rgb, w, local_style, kind="clef")


def _draw_small_octave_15(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a small hand-drawn '15' above (15ma, +2) or below (15mb, -2) a clef."""
    sx = 0.88 * cfg["sx"]
    w = max(1.15, sp * 0.17 * cfg["w_mult"])
    # Digit '1' on left (cx - 0.44 * sp * sx)
    cx1 = cx - 0.44 * sp * sx
    ctrl_1 = np.array([
        [-0.22, -0.34],
        [0.02, -0.58],
        [0.02, 0.56],
    ], dtype=np.float64)
    pts_1 = _transform_pts(ctrl_1, cx1, cy, sp, rng, sx=sx, sy=0.92, slant_deg=cfg["slant"], jitter_sp=0.02)
    draw_calligraphic_polyline(canvas, pts_1, color_rgb, w, local_style, kind="clef")
    ctrl_1_base = np.array([[-0.18, 0.56], [0.20, 0.56]], dtype=np.float64)
    pts_1b = _transform_pts(ctrl_1_base, cx1, cy, sp, rng, sx=sx, sy=0.92, slant_deg=cfg["slant"], jitter_sp=0.015)
    draw_calligraphic_polyline(canvas, pts_1b, color_rgb, w * 0.90, local_style, kind="clef")

    # Digit '5' on right (cx + 0.36 * sp * sx)
    cx5 = cx + 0.36 * sp * sx
    ctrl_5_top = np.array([
        [0.28, -0.56],
        [-0.22, -0.56],
        [-0.26, -0.06],
    ], dtype=np.float64)
    pts_5t = _transform_pts(ctrl_5_top, cx5, cy, sp, rng, sx=sx, sy=0.92, slant_deg=cfg["slant"], jitter_sp=0.02)
    draw_calligraphic_polyline(canvas, pts_5t, color_rgb, w, local_style, kind="clef")
    ctrl_5_belly = np.array([
        [-0.26, -0.06],
        [0.04, -0.14],
        [0.32, 0.08],
        [0.24, 0.44],
        [-0.04, 0.58],
        [-0.30, 0.44],
    ], dtype=np.float64)
    pts_5b = _transform_pts(ctrl_5_belly, cx5, cy, sp, rng, sx=sx, sy=0.92, slant_deg=cfg["slant"], jitter_sp=0.02)
    path_5b = _eval_catmull_rom(pts_5b, 5) if cfg["smooth"] else pts_5b
    draw_calligraphic_polyline(canvas, path_5b, color_rgb, w, local_style, kind="clef")


def _draw_g_clef_arch(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    archetype: str,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    base_w = max(0.85, sp * float(local_style.get("clef_stroke_ratio", 0.19)) * cfg["w_mult"])
    sx, sy, slant, jit = cfg["sx"], cfg["sy"], cfg["slant"], cfg["jitter"]

    def _emit(ctrl: np.ndarray, width_mult: float = 1.0, smooth: Optional[bool] = None) -> np.ndarray:
        use_smooth = cfg["smooth"] if smooth is None else smooth
        pts = _transform_pts(ctrl, cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=jit)
        path = _eval_catmull_rom(pts, 8) if (use_smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, base_w * width_mult, local_style, kind="clef")
        return pts

    if archetype == "baroque_ornate_scroll":
        # Extra inner spiral turn + scrolled top loop + sweeping ornate bottom scroll with big finial dot.
        ctrl = np.array([
            [0.06, 0.12], [-0.14, 0.28], [0.02, 0.44], [0.46, 0.26], [0.64, -0.18],
            [0.18, -0.68], [-0.54, -0.35], [-0.66, 0.42], [-0.12, 0.96], [0.58, 0.56],
            [0.64, -0.45], [-0.24, -1.35], [0.48, -2.25], [0.22, -3.15], [-0.30, -2.50],
            [-0.12, -1.00], [0.06, 0.90], [0.12, 2.25], [-0.32, 2.75], [-0.72, 2.35], [-0.46, 2.02],
        ], dtype=np.float64)
        pts = _emit(ctrl, 1.05)
        r = max(1.3, sp * 0.26)
        draw_filled_blob(canvas, pts[-1, 0], pts[-1, 1], r, r, 0.0, color_rgb, local_style, hollow=False)

    elif archetype == "hurried_single_loop":
        # Rapid hurried G-clef: 2-stroke (separate spine + belly) or fast single-stroke loop.
        use_two_stroke = bool(local_style.get("hurried_two_stroke_g_clef", False)) or (rng.random() < 0.55)
        if use_two_stroke:
            spine = np.array([
                [0.24, -2.55], [0.06, -1.25], [-0.04, 0.35], [0.04, 2.10], [-0.28, 2.38],
            ], dtype=np.float64)
            belly = np.array([
                [0.22, -2.42], [0.46, -1.65], [-0.24, -0.75], [-0.56, 0.12],
                [-0.04, 0.72], [0.54, 0.22], [0.36, -0.24], [-0.06, -0.08],
            ], dtype=np.float64)
            _emit(spine, 1.02)
            _emit(belly, 0.94)
        else:
            ctrl = np.array([
                [0.25, 0.35], [0.52, -0.10], [-0.18, -0.58], [-0.52, 0.20], [0.02, 0.62],
                [0.44, -0.95], [0.12, -2.55], [-0.22, -1.85], [-0.04, 0.40], [0.04, 2.15],
            ], dtype=np.float64)
            _emit(ctrl, 0.96)

    elif archetype == "minimal_s_slash":
        # Minimalist modern S-curve crossed by a single bold vertical slash.
        s_ctrl = np.array([
            [0.45, -1.55], [-0.28, -1.30], [-0.36, -0.45], [0.46, 0.20],
            [0.36, 0.98], [-0.48, 0.85],
        ], dtype=np.float64)
        slash = np.array([[0.12, -2.55], [-0.08, 2.25]], dtype=np.float64)
        _emit(s_ctrl, 1.08)
        _emit(slash, 1.12, smooth=False)

    elif archetype == "figure_8_treble":
        # Two balanced stacked figure-8 loops + central vertical spine.
        fig8 = np.array([
            [0.00, -0.25], [0.52, -0.95], [0.46, -2.15], [0.00, -2.60],
            [-0.48, -2.05], [-0.42, -0.95], [0.02, -0.20],
            [0.58, 0.30], [0.54, 1.02], [0.00, 1.24],
            [-0.56, 0.98], [-0.54, 0.26], [0.00, -0.22],
        ], dtype=np.float64)
        spine = np.array([[0.02, -2.75], [-0.02, 2.30], [-0.44, 2.55]], dtype=np.float64)
        _emit(fig8, 1.02)
        _emit(spine, 1.05, smooth=True)

    elif archetype == "beethoven_wild_slash":
        # Aggressive sweeping Beethoven stroke with huge overshooting diagonal spine & spiky belly.
        loop = np.array([
            [0.18, 0.10], [0.72, -0.25], [0.58, 0.88], [-0.62, 0.72],
            [-0.74, -0.42], [0.55, -1.95], [0.16, -3.25], [-0.32, -2.10],
        ], dtype=np.float64)
        slash = np.array([[0.28, -3.35], [-0.02, 0.15], [-0.24, 2.95], [-0.72, 2.55]], dtype=np.float64)
        _emit(loop, 1.15)
        _emit(slash, 1.32, smooth=False)

    elif archetype == "chopin_delicate_spiral":
        # Graceful wispy multi-turn spiral with delicate long spire.
        ctrl = np.array([
            [0.00, 0.08], [0.34, -0.14], [0.48, 0.32], [0.08, 0.68], [-0.44, 0.44],
            [-0.56, -0.24], [-0.14, -1.25], [0.38, -2.35], [0.14, -3.10],
            [-0.20, -2.35], [-0.06, -0.60], [0.04, 1.35], [0.08, 2.35], [-0.36, 2.60],
        ], dtype=np.float64)
        _emit(ctrl, 0.95)

    elif archetype == "sharp_angular_modern":
        # Faceted geometric/polygonal G-clef made of crisp straight segments.
        poly = np.array([
            [0.05, 0.18], [0.46, -0.15], [0.58, 0.52], [0.00, 0.95], [-0.62, 0.48],
            [-0.58, -0.42], [0.44, -1.85], [0.14, -2.90], [-0.24, -2.25],
            [-0.04, 0.25], [0.06, 2.15], [-0.46, 2.48],
        ], dtype=np.float64)
        _emit(poly, 1.05, smooth=False)

    elif archetype == "detached_dot_bass":
        # G-clef with broken open inner curl and prominent detached finial dots.
        body = np.array([
            [0.48, -0.15], [0.62, 0.45], [0.10, 0.92], [-0.58, 0.56], [-0.62, -0.25],
            [-0.12, -1.25], [0.42, -2.15], [0.16, -2.92], [-0.24, -2.25],
            [-0.04, 0.25], [0.06, 2.05],
        ], dtype=np.float64)
        _emit(body, 1.02)
        r = max(1.4, sp * cfg["dot_r"])
        # Detached center G-dot and bottom finial dot
        p_center = _transform_pts(np.array([[0.02, 0.14]]), cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=0.02)[0]
        p_bot = _transform_pts(np.array([[-0.52, 2.35]]), cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=0.02)[0]
        draw_filled_blob(canvas, p_center[0], p_center[1], r * 0.9, r * 0.9, 0.0, color_rgb, local_style, hollow=False)
        draw_filled_blob(canvas, p_bot[0], p_bot[1], r, r, 0.0, color_rgb, local_style, hollow=False)

    elif archetype == "open_c_hook_bass":
        # Wide open C-belly + sweeping open upper hook.
        belly = np.array([
            [0.62, -0.45], [-0.15, -0.68], [-0.74, 0.05], [-0.36, 0.95], [0.58, 0.82],
        ], dtype=np.float64)
        stem = np.array([
            [0.42, -2.15], [0.16, -2.92], [-0.26, -2.20], [-0.04, 0.20], [0.06, 2.15], [-0.42, 2.48],
        ], dtype=np.float64)
        _emit(belly, 1.12)
        _emit(stem, 1.02)

    elif archetype == "double_bar_c_clef":
        # G-clef with bold doubled parallel vertical spine rails.
        curl = np.array([
            [0.00, 0.12], [0.46, -0.18], [0.62, 0.42], [0.16, 0.90],
            [-0.52, 0.62], [-0.66, -0.18], [-0.14, -1.25], [0.44, -2.15], [0.18, -2.85],
        ], dtype=np.float64)
        rail1 = np.array([[-0.18, -2.65], [-0.12, 2.30]], dtype=np.float64)
        rail2 = np.array([[0.12, -2.65], [0.18, 2.30]], dtype=np.float64)
        _emit(curl, 1.0)
        _emit(rail1, 1.35, smooth=False)
        _emit(rail2, 0.82, smooth=False)

    elif archetype == "bracket_c_clef":
        # Architectural squared-off bracket top & bottom serifs around G-clef.
        spine = np.array([
            [-0.45, -2.65], [0.35, -2.65], [0.35, -1.95], [-0.05, -0.95],
            [-0.05, 2.25], [-0.55, 2.25], [-0.55, 1.85],
        ], dtype=np.float64)
        belly = np.array([
            [0.00, 0.05], [0.55, 0.05], [0.55, 0.88], [-0.58, 0.88], [-0.58, -0.35], [0.38, -0.35],
        ], dtype=np.float64)
        _emit(spine, 1.12, smooth=False)
        _emit(belly, 1.05, smooth=False)

    else:
        # Classic / tall_spindly / stubby / jazz / calligraphic / tremor / backslant
        curl = np.array([
            [-0.05, 0.12],
            [0.44, -0.18],
            [0.64, 0.36],
            [0.24, 0.88],
            [-0.48, 0.68],
            [-0.68, -0.12],
            [-0.20, -1.12],
            [0.44, -2.05],
            [0.22, -2.92],
            [-0.24, -2.32],
            [-0.10, -0.95],
            [0.04, 0.85],
            [0.10, 2.08],
            [-0.26, 2.48],
            [-0.56, 2.16],
        ], dtype=np.float64)
        pts = _emit(curl, 1.06)
        if archetype in ("classic_engraved", "calligraphic_broad_nib", "jazz_realbook_bold"):
            r = max(1.1, sp * cfg["dot_r"])
            draw_filled_blob(canvas, pts[-1, 0], pts[-1, 1], r, r, 0.0, color_rgb, local_style, hollow=False)


def _draw_f_clef_arch(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    archetype: str,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    base_w = max(0.85, sp * float(local_style.get("clef_stroke_ratio", 0.19)) * cfg["w_mult"])
    sx, sy, slant, jit = cfg["sx"], cfg["sy"], cfg["slant"], cfg["jitter"]

    def _emit(ctrl: np.ndarray, width_mult: float = 1.12, smooth: Optional[bool] = None) -> np.ndarray:
        use_smooth = cfg["smooth"] if smooth is None else smooth
        pts = _transform_pts(ctrl, cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=jit)
        path = _eval_catmull_rom(pts, 8) if (use_smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, base_w * width_mult, local_style, kind="clef")
        return pts

    if archetype == "baroque_ornate_scroll":
        body = np.array([
            [-0.36, 0.14], [-0.58, -0.10], [-0.44, -0.84], [0.28, -1.04],
            [0.68, -0.35], [0.46, 0.72], [-0.14, 1.65], [-0.74, 2.25], [-0.92, 1.98],
        ], dtype=np.float64)
        pts = _emit(body, 1.15)
        r0 = max(1.4, sp * 0.30)
        draw_filled_blob(canvas, pts[0, 0], pts[0, 1], r0, r0, 0.0, color_rgb, local_style, hollow=False)

    elif archetype == "hurried_single_loop":
        body = np.array([[-0.30, -0.78], [0.32, -0.86], [0.55, -0.22], [0.22, 0.85], [-0.52, 1.85]], dtype=np.float64)
        _emit(body, 1.0)

    elif archetype == "minimal_s_slash":
        body = np.array([[-0.22, -0.85], [0.45, -0.45], [-0.45, 1.75]], dtype=np.float64)
        _emit(body, 1.08)

    elif archetype == "figure_8_treble":
        # Looped figure-8 head descending into bass tail.
        body = np.array([
            [-0.35, -0.10], [-0.62, -0.58], [-0.18, -0.98], [0.48, -0.72],
            [0.52, -0.10], [-0.08, 0.15], [0.46, 0.55], [0.16, 1.40], [-0.58, 2.02],
        ], dtype=np.float64)
        _emit(body, 1.10)

    elif archetype == "beethoven_wild_slash":
        body = np.array([
            [-0.45, -0.45], [0.42, -1.08], [0.76, -0.18], [0.18, 1.18], [-0.78, 2.38],
        ], dtype=np.float64)
        _emit(body, 1.32)

    elif archetype == "sharp_angular_modern":
        body = np.array([
            [-0.50, -0.10], [-0.50, -0.92], [0.54, -0.92], [0.64, -0.15],
            [0.24, 0.95], [-0.65, 2.05],
        ], dtype=np.float64)
        _emit(body, 1.15, smooth=False)

    elif archetype == "detached_dot_bass":
        body = np.array([
            [-0.18, -0.86], [0.42, -0.92], [0.64, -0.22], [0.36, 0.78], [-0.52, 1.95],
        ], dtype=np.float64)
        _emit(body, 1.10)
        # Detached starting head blob sitting well to the left
        p0 = _transform_pts(np.array([[-0.68, -0.05]]), cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=0.02)[0]
        r0 = max(1.5, sp * 0.34)
        draw_filled_blob(canvas, p0[0], p0[1], r0, r0, 0.0, color_rgb, local_style, hollow=False)

    elif archetype == "open_c_hook_bass":
        # Wide open C-shaped arch sweeping outward.
        body = np.array([
            [-0.62, -0.82], [0.38, -1.02], [0.82, -0.18], [0.62, 0.92], [-0.32, 1.98],
        ], dtype=np.float64)
        _emit(body, 1.16)

    elif archetype == "double_bar_c_clef":
        # Bass clef with doubled vertical left stem rail + sweeping hook.
        rail = np.array([[-0.56, -0.95], [-0.56, 1.95]], dtype=np.float64)
        body = np.array([
            [-0.40, -0.85], [0.36, -0.94], [0.66, -0.22], [0.34, 0.85], [-0.42, 1.95],
        ], dtype=np.float64)
        _emit(rail, 1.30, smooth=False)
        _emit(body, 1.05)

    elif archetype == "bracket_c_clef":
        # Squared architectural bracket bass clef.
        body = np.array([
            [-0.52, -0.15], [-0.52, -0.96], [0.58, -0.96], [0.58, 0.65], [-0.55, 2.02],
        ], dtype=np.float64)
        _emit(body, 1.15, smooth=False)

    elif archetype == "closed_loop_bass":
        # Cursive bass clef whose upper head forms a distinct closed loop before sweeping down into the tail.
        loop_head = np.array([
            [-0.44, -0.08], [-0.56, -0.68], [-0.08, -0.96], [0.36, -0.62],
            [0.22, -0.02], [-0.36, 0.08], [-0.44, -0.08],
        ], dtype=np.float64)
        tail = np.array([
            [0.34, -0.64], [0.64, 0.05], [0.24, 1.05], [-0.62, 2.02],
        ], dtype=np.float64)
        _emit(loop_head, 1.06)
        _emit(tail, 1.16)

    elif archetype == "vertical_slash_bass":
        # Rapid orchestral/jazz bass clef: near-vertical downward slash with crisp top hook + dots.
        slash = np.array([
            [-0.26, -0.82], [0.14, -1.02], [-0.04, 0.35], [-0.36, 1.92],
        ], dtype=np.float64)
        _emit(slash, 1.24, smooth=False)

    else:
        body = np.array([
            [-0.48, -0.05],
            [-0.36, -0.78],
            [0.28, -0.96],
            [0.62, -0.35],
            [0.42, 0.65],
            [-0.18, 1.55],
            [-0.65, 2.08],
        ], dtype=np.float64)
        pts = _emit(body, 1.16)
        r0 = max(1.2, sp * (0.26 if archetype != "chopin_delicate_spiral" else 0.16))
        draw_filled_blob(canvas, pts[0, 0], pts[0, 1], r0, r0 * 0.95, 0.0, color_rgb, local_style, hollow=False)

    # Two F-clef dots straddling cy (30-40% slanted calligraphic ticks in hurried/calligraphic styles)
    dot_x_norm = cfg["dot_dx"]
    dr = max(1.0, sp * cfg["dot_r"])
    is_hurried_or_callig = (
        archetype in (
            "hurried_single_loop", "beethoven_wild_slash", "calligraphic_broad_nib",
            "baroque_ornate_scroll", "minimal_s_slash", "backslant_lefty_clef",
        )
        or float(local_style.get("wobble_px", 0.7)) >= 1.1
        or float(local_style.get("nib_anisotropy", 0.0)) >= 0.35
    )
    use_slanted_ticks = bool(local_style.get("bass_clef_slanted_ticks", False)) or (
        archetype != "sharp_angular_modern" and is_hurried_or_callig and rng.random() < 0.36
    )
    for sign in (-1.0, 1.0):
        dp = _transform_pts(
            np.array([[dot_x_norm, sign * 0.48]]), cx, cy, sp, rng,
            sx=sx, sy=sy, slant_deg=slant, jitter_sp=0.03,
            scale_jitter=0.04, slant_jitter_deg=2.0, offset_jitter_sp=0.015,
        )[0]
        if archetype == "sharp_angular_modern":
            # Diamond dot
            d_poly = np.array([
                [dp[0] - dr, dp[1]], [dp[0], dp[1] - dr],
                [dp[0] + dr, dp[1]], [dp[0], dp[1] + dr], [dp[0] - dr, dp[1]],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, d_poly, color_rgb, max(0.8, dr * 0.8), local_style, kind="clef")
        elif use_slanted_ticks:
            tick_ang = math.radians(float(rng.uniform(-52.0, -36.0)))
            tl = max(1.4, dr * 1.45)
            tdx, tdy = tl * math.cos(tick_ang), tl * math.sin(tick_ang)
            tick = np.array([[dp[0] - tdx, dp[1] - tdy], [dp[0] + tdx, dp[1] + tdy]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, tick, color_rgb, max(0.85, dr * 0.95), local_style, kind="clef")
        else:
            draw_filled_blob(canvas, dp[0], dp[1], dr, dr * 0.96, 0.0, color_rgb, local_style, hollow=False)


def _draw_c_clef_arch(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    archetype: str,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    base_w = max(0.85, sp * float(local_style.get("clef_stroke_ratio", 0.19)) * cfg["w_mult"])
    sx, sy, slant, jit = cfg["sx"], cfg["sy"], cfg["slant"], cfg["jitter"]

    def _emit(ctrl: np.ndarray, width_mult: float = 1.1, smooth: Optional[bool] = None) -> np.ndarray:
        use_smooth = cfg["smooth"] if smooth is None else smooth
        pts = _transform_pts(ctrl, cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=jit)
        path = _eval_catmull_rom(pts, 8) if (use_smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, base_w * width_mult, local_style, kind="clef")
        return pts

    if archetype == "historical_h_c_clef":
        # Authentic 18c-19c historical 'H' / '|=|' C-clef: twin vertical posts bridged by two horizontal crossbars.
        left_post = np.array([[-0.58, -1.85], [-0.58, 1.85]], dtype=np.float64)
        right_post = np.array([[0.52, -1.85], [0.52, 1.85]], dtype=np.float64)
        cross_top = np.array([[-0.56, -0.44], [0.50, -0.44]], dtype=np.float64)
        cross_bot = np.array([[-0.56, 0.44], [0.50, 0.44]], dtype=np.float64)
        _emit(left_post, 1.55, smooth=False)
        _emit(right_post, 1.25, smooth=False)
        _emit(cross_top, 1.18, smooth=False)
        _emit(cross_bot, 1.18, smooth=False)
        return

    if archetype == "bracket_c_clef":
        # Square architectural `[` outer bar + angular `>` central pointer.
        outer = np.array([[-0.22, -1.88], [-0.66, -1.88], [-0.66, 1.88], [-0.22, 1.88]], dtype=np.float64)
        upper = np.array([[-0.22, -1.55], [0.58, -1.55], [0.58, -0.45], [-0.15, 0.00]], dtype=np.float64)
        lower = np.array([[-0.15, 0.00], [0.58, 0.45], [0.58, 1.55], [-0.22, 1.55]], dtype=np.float64)
        _emit(outer, 1.45, smooth=False)
        _emit(upper, 1.12, smooth=False)
        _emit(lower, 1.12, smooth=False)
        return

    if archetype == "double_bar_c_clef":
        # Heavy twin parallel vertical bars with cross-ties + compact twin curls.
        bar1 = np.array([[-0.74, -1.95], [-0.74, 1.95]], dtype=np.float64)
        bar2 = np.array([[-0.30, -1.95], [-0.30, 1.95]], dtype=np.float64)
        tie_t = np.array([[-0.82, -1.88], [-0.22, -1.88]], dtype=np.float64)
        tie_b = np.array([[-0.82, 1.88], [-0.22, 1.88]], dtype=np.float64)
        upper = np.array([[-0.12, -1.75], [0.58, -1.55], [0.62, -0.75], [-0.10, -0.02]], dtype=np.float64)
        lower = np.array([[-0.10, 0.02], [0.62, 0.75], [0.58, 1.55], [-0.12, 1.75]], dtype=np.float64)
        _emit(bar1, 1.85, smooth=False)
        _emit(bar2, 1.45, smooth=False)
        _emit(tie_t, 1.0, smooth=False)
        _emit(tie_b, 1.0, smooth=False)
        _emit(upper, 1.12)
        _emit(lower, 1.12)
        return

    if archetype == "minimal_s_slash":
        # Minimalist single bar + quick '3' stroke.
        bar = np.array([[-0.54, -1.80], [-0.54, 1.80]], dtype=np.float64)
        three = np.array([[-0.12, -1.55], [0.52, -1.15], [-0.10, 0.0], [0.52, 1.15], [-0.12, 1.55]], dtype=np.float64)
        _emit(bar, 1.25, smooth=False)
        _emit(three, 1.05)
        return

    if archetype == "hurried_single_loop":
        # Single vertical bar + fast continuous cursive 3.
        bar = np.array([[-0.56, -1.75], [-0.56, 1.75]], dtype=np.float64)
        three = np.array([[-0.15, -1.60], [0.48, -1.40], [0.46, -0.58], [-0.16, 0.0], [0.48, 0.62], [0.44, 1.42], [-0.18, 1.62]], dtype=np.float64)
        _emit(bar, 1.35, smooth=False)
        _emit(three, 1.02)
        return

    if archetype == "open_c_hook_bass":
        # Single left rail + wide sweeping open C-arms.
        bar = np.array([[-0.65, -1.85], [-0.65, 1.85]], dtype=np.float64)
        upper = np.array([[0.72, -1.75], [0.15, -1.80], [-0.30, -0.95], [0.22, -0.08]], dtype=np.float64)
        lower = np.array([[0.22, 0.08], [-0.30, 0.95], [0.15, 1.80], [0.72, 1.75]], dtype=np.float64)
        _emit(bar, 1.55, smooth=False)
        _emit(upper, 1.12)
        _emit(lower, 1.12)
        return

    if archetype == "sharp_angular_modern":
        # K-like faceted modernist C-clef.
        bar = np.array([[-0.60, -1.85], [-0.60, 1.85]], dtype=np.float64)
        upper = np.array([[0.58, -1.80], [-0.28, 0.0], [0.58, 1.80]], dtype=np.float64)
        _emit(bar, 1.60, smooth=False)
        _emit(upper, 1.18, smooth=False)
        return

    if archetype == "figure_8_treble":
        # Left bar + figure-8 double loop.
        bar = np.array([[-0.62, -1.85], [-0.62, 1.85]], dtype=np.float64)
        fig8 = np.array([
            [-0.12, 0.0], [0.55, -0.55], [0.48, -1.55], [-0.12, -1.75],
            [-0.30, -0.95], [-0.10, 0.0], [0.55, 0.55], [0.48, 1.55],
            [-0.12, 1.75], [-0.30, 0.95], [-0.12, 0.0],
        ], dtype=np.float64)
        _emit(bar, 1.55, smooth=False)
        _emit(fig8, 1.05)
        return

    if archetype == "beethoven_wild_slash":
        # Aggressive slashing single heavy bar + sweeping bold K/3 arms with dramatic overshoots.
        bar = np.array([[-0.58, -2.20], [-0.48, 2.25]], dtype=np.float64)
        arm_u = np.array([[0.72, -1.95], [0.22, -1.05], [-0.28, 0.0]], dtype=np.float64)
        arm_l = np.array([[-0.28, 0.0], [0.26, 1.05], [0.76, 1.98]], dtype=np.float64)
        _emit(bar, 1.85, smooth=False)
        _emit(arm_u, 1.28)
        _emit(arm_l, 1.28)
        return

    if archetype == "chopin_delicate_spiral":
        # Whisper-thin twin rails + delicate spiraled upper/lower curls with tiny finial hooks.
        bar1 = np.array([[-0.60, -1.92], [-0.60, 1.92]], dtype=np.float64)
        bar2 = np.array([[-0.32, -1.88], [-0.32, 1.88]], dtype=np.float64)
        upper = np.array([[0.18, -1.35], [0.48, -1.78], [0.68, -1.08], [0.36, -0.35], [-0.14, -0.02]], dtype=np.float64)
        lower = np.array([[-0.14, 0.02], [0.36, 0.35], [0.68, 1.08], [0.48, 1.78], [0.18, 1.35]], dtype=np.float64)
        _emit(bar1, 1.25, smooth=False)
        _emit(bar2, 0.72, smooth=False)
        _emit(upper, 0.92)
        _emit(lower, 0.92)
        return

    if archetype == "jazz_realbook_bold":
        # Bold single felt-tip bar + wide blocky C-lobes.
        bar = np.array([[-0.64, -1.82], [-0.64, 1.82]], dtype=np.float64)
        upper = np.array([[-0.26, -1.68], [0.68, -1.62], [0.68, -0.52], [-0.20, -0.02]], dtype=np.float64)
        lower = np.array([[-0.20, 0.02], [0.68, 0.52], [0.68, 1.62], [-0.26, 1.68]], dtype=np.float64)
        _emit(bar, 1.95, smooth=False)
        _emit(upper, 1.32)
        _emit(lower, 1.32)
        return

    if archetype == "calligraphic_broad_nib":
        # Broad-nib heavy outer bar + thin inner hairline + high-contrast calligraphic twin C-scrolls.
        bar1 = np.array([[-0.68, -1.90], [-0.68, 1.90]], dtype=np.float64)
        bar2 = np.array([[-0.34, -1.86], [-0.34, 1.86]], dtype=np.float64)
        upper = np.array([[0.04, -1.76], [0.64, -1.48], [0.52, -0.62], [-0.14, -0.04]], dtype=np.float64)
        lower = np.array([[-0.14, 0.04], [0.52, 0.62], [0.64, 1.48], [0.04, 1.76]], dtype=np.float64)
        _emit(bar1, 1.95, smooth=False)
        _emit(bar2, 0.62, smooth=False)
        _emit(upper, 1.28)
        _emit(lower, 1.28)
        return

    if archetype in ("tall_spindly_g", "stubby_compact", "backslant_lefty_clef", "tremor_shaky_clef"):
        # Distinct single-rail or tight-rail handwritten variants for remaining structural styles.
        single_rail = archetype in ("tall_spindly_g", "backslant_lefty_clef")
        if single_rail:
            bar = np.array([[-0.56, -1.88], [-0.56, 1.88]], dtype=np.float64)
            _emit(bar, 1.55, smooth=False)
        else:
            bar1 = np.array([[-0.66, -1.80], [-0.66, 1.80]], dtype=np.float64)
            bar2 = np.array([[-0.36, -1.76], [-0.36, 1.76]], dtype=np.float64)
            _emit(bar1, 1.52, smooth=False)
            _emit(bar2, 0.88, smooth=False)
        lobe_x = 0.72 if archetype == "stubby_compact" else 0.50
        upper = np.array([[-0.18, -1.70], [lobe_x, -1.52], [lobe_x * 1.04, -0.68], [-0.12, -0.02]], dtype=np.float64)
        lower = np.array([[-0.12, 0.02], [lobe_x * 1.04, 0.68], [lobe_x, 1.52], [-0.18, 1.70]], dtype=np.float64)
        _emit(upper, 1.12)
        _emit(lower, 1.12)
        return

    # Classic / baroque_ornate_scroll / detached_dot_bass
    bar1 = np.array([[-0.64, -1.85], [-0.64, 1.85]], dtype=np.float64)
    bar2 = np.array([[-0.28, -1.82], [-0.28, 1.82]], dtype=np.float64)
    _emit(bar1, 1.68, smooth=False)
    _emit(bar2, 0.86, smooth=False)

    upper = np.array([[-0.12, -1.78], [0.54, -1.68], [0.64, -0.82], [-0.08, -0.04]], dtype=np.float64)
    lower = np.array([[-0.08, 0.04], [0.64, 0.82], [0.54, 1.68], [-0.12, 1.78]], dtype=np.float64)
    u_pts = _emit(upper, 1.15)
    l_pts = _emit(lower, 1.15)

    if archetype == "baroque_ornate_scroll":
        r = max(1.2, sp * 0.22)
        draw_filled_blob(canvas, u_pts[0, 0], u_pts[0, 1], r, r, 0.0, color_rgb, local_style, hollow=False)
        draw_filled_blob(canvas, l_pts[-1, 0], l_pts[-1, 1], r, r, 0.0, color_rgb, local_style, hollow=False)
    elif archetype == "detached_dot_bass":
        r = max(1.4, sp * cfg["dot_r"])
        for sign in (-1.0, 1.0):
            dp = _transform_pts(np.array([[1.08, sign * 0.55]]), cx, cy, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=0.02)[0]
            draw_filled_blob(canvas, dp[0], dp[1], r, r, 0.0, color_rgb, local_style, hollow=False)


def _draw_percussion_clef_arch(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    archetype: str,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a hand-drawn neutral percussion clef ('clef-p-2').

    Supports ``percussion_clef_style`` in ``{"double_bar", "hollow_box", "double_slash", "heavy_block"}``.
    """
    sx = float(cfg.get("sx", 1.0))
    sy = float(cfg.get("sy", 1.0))
    slant = float(cfg.get("slant", 0.0))
    w_mult = float(cfg.get("w_mult", 1.0))
    pstyle = str(local_style.get("percussion_clef_style") or "double_bar").strip().lower()
    half_h = 1.02 * sy

    if pstyle == "hollow_box":
        half_w = 0.46 * sx
        box_w = max(1.2, sp * 0.20 * w_mult)
        ctrl = np.array(
            [
                [-half_w, -half_h],
                [half_w, -half_h],
                [half_w, half_h],
                [-half_w, half_h],
                [-half_w, -half_h],
            ],
            dtype=np.float64,
        )
        pts = _transform_pts(ctrl, cx, cy, sp, rng, sx=1.0, sy=1.0, slant_deg=slant, jitter_sp=0.02)
        draw_calligraphic_polyline(canvas, pts, color_rgb, box_w, local_style, kind="clef")
        return

    if pstyle == "double_slash":
        slash_w = max(1.5, sp * 0.26 * w_mult)
        for ox in (-0.28 * sx, 0.28 * sx):
            ctrl = np.array(
                [
                    [ox - 0.30 * sx, half_h * 0.92],
                    [ox, 0.0],
                    [ox + 0.30 * sx, -half_h * 0.92],
                ],
                dtype=np.float64,
            )
            pts = _transform_pts(ctrl, cx, cy, sp, rng, sx=1.0, sy=1.0, slant_deg=slant, jitter_sp=0.02)
            draw_calligraphic_polyline(canvas, pts, color_rgb, slash_w, local_style, kind="clef")
        return

    if pstyle == "heavy_block":
        block_w = max(3.0, sp * 0.78 * w_mult)
        st_b = dict(local_style)
        st_b["taper_start"] = 0.0
        st_b["taper_end"] = 0.0
        st_b["nib_min_ratio"] = max(float(local_style.get("nib_min_ratio", 0.35)), 0.92)
        ctrl = np.array([[0.0, -half_h * 0.96], [0.0, half_h * 0.96]], dtype=np.float64)
        pts = _transform_pts(ctrl, cx, cy, sp, rng, sx=1.0, sy=1.0, slant_deg=slant, jitter_sp=0.015)
        draw_calligraphic_polyline(canvas, pts, color_rgb, block_w, st_b, kind="clef")
        return

    # Default: "double_bar"
    bar_w = max(1.8, sp * 0.34 * w_mult)
    half_gap = 0.34 * sx
    for side in (-1.0, 1.0):
        bx = side * half_gap + float(rng.uniform(-0.03, 0.03))
        top_y = -half_h + float(rng.uniform(-0.05, 0.05))
        bot_y = half_h + float(rng.uniform(-0.05, 0.05))
        mid_x = bx + float(rng.uniform(-0.04, 0.04))
        pts = _transform_pts(
            np.array([[bx, top_y], [mid_x, 0.0], [bx, bot_y]], dtype=np.float64),
            cx,
            cy,
            sp,
            rng,
            sx=1.0,
            sy=1.0,
            slant_deg=slant,
            jitter_sp=0.02,
        )
        draw_calligraphic_polyline(canvas, pts, color_rgb, bar_w, local_style, kind="clef")


def _draw_tab_clef_arch(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    n_lines: int,
    archetype: str,
    color_rgb: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten vertical stacked 'T / A / B' tablature clef spanning 4/5/6-line TAB staff."""
    sx = float(cfg.get("sx", 1.0))
    sy = float(cfg.get("sy", 1.0))
    slant = float(cfg.get("slant", 0.0))
    w_mult = float(cfg.get("w_mult", 1.0))
    jit = float(cfg.get("jitter", 0.04))
    smooth = bool(cfg.get("smooth", True))

    lines_clamped = max(2, min(8, int(n_lines)))
    # Total staff height is (lines_clamped - 1) * sp; fill ~86% vertically with stacked T, A, B.
    half_span = max(0.82, 0.5 * (lines_clamped - 1) * 0.86)
    y_t = -half_span * 0.68
    y_a = 0.0
    y_b = half_span * 0.68
    lh = half_span * 0.27  # half-height of each letter in sp units
    lw = min(0.56, max(0.36, lh * 1.02))  # half-width of each letter in sp units
    base_w = max(0.95, sp * float(local_style.get("clef_stroke_ratio", 0.19)) * w_mult * 0.92)

    def _emit_letter(ctrl: np.ndarray, width_mult: float = 1.0, use_smooth: bool = False) -> None:
        pts = _transform_pts(
            ctrl,
            cx,
            cy,
            sp,
            rng,
            sx=sx,
            sy=sy,
            slant_deg=slant,
            jitter_sp=jit * 0.75,
            scale_jitter=0.04,
            slant_jitter_deg=2.4,
            offset_jitter_sp=0.015,
        )
        path = _eval_catmull_rom(pts, 7) if (use_smooth and smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, base_w * width_mult, local_style, kind="clef")

    # 'T': horizontal top bar + vertical center stem
    _emit_letter(np.array([[-lw, y_t - lh], [0.0, y_t - lh], [lw, y_t - lh]], dtype=np.float64), 1.05, use_smooth=False)
    _emit_letter(np.array([[0.0, y_t - lh], [0.0, y_t + lh]], dtype=np.float64), 1.08, use_smooth=False)

    # 'A': left diagonal leg + right diagonal leg + crossbar
    _emit_letter(np.array([[-lw, y_a + lh], [0.0, y_a - lh], [lw, y_a + lh]], dtype=np.float64), 1.02, use_smooth=False)
    _emit_letter(np.array([[-lw * 0.58, y_a + lh * 0.18], [lw * 0.58, y_a + lh * 0.18]], dtype=np.float64), 0.92, use_smooth=False)

    # 'B': vertical left spine + upper and lower calligraphic bowls
    _emit_letter(np.array([[-lw * 0.78, y_b - lh], [-lw * 0.78, y_b + lh]], dtype=np.float64), 1.08, use_smooth=False)
    _emit_letter(
        np.array(
            [
                [-lw * 0.78, y_b - lh],
                [lw * 0.48, y_b - lh * 0.94],
                [lw * 0.76, y_b - lh * 0.48],
                [lw * 0.42, y_b - lh * 0.04],
                [-lw * 0.74, y_b - lh * 0.02],
            ],
            dtype=np.float64,
        ),
        0.98,
        use_smooth=True,
    )
    _emit_letter(
        np.array(
            [
                [-lw * 0.74, y_b + lh * 0.02],
                [lw * 0.58, y_b + lh * 0.08],
                [lw * 0.86, y_b + lh * 0.54],
                [lw * 0.48, y_b + lh * 0.96],
                [-lw * 0.78, y_b + lh],
            ],
            dtype=np.float64,
        ),
        1.00,
        use_smooth=True,
    )


def draw_clef_variant(
    engine: Any,
    x: float,
    y_center: float,
    sp: float,
    clef_kind: str,
    archetype: str,
    style: dict,
    rng: np.random.Generator,
    color_rgb: Optional[RGBLike] = None,
) -> None:
    """Draw one of 18 visually distinct handwritten clef archetypes.

    Supports clef_kind in {'G', 'F', 'C', 'P', 'T', 'TAB', 'T-4', 'T-5', 'T-6', 'clef-T-6',
    'percussion-2', 'clef-p-2', 'G8vb', 'G8va', 'G-2', 'F-4', 'F-3', 'C-1', 'C-2', 'C-3', 'C-4'}.
    """
    canvas = _resolve_canvas(engine)
    ink = _resolve_ink_rgb(style, color_rgb)
    arch = archetype if archetype in CLEF_ARCHETYPES else "classic_engraved"
    sign, line, octave_shift = _parse_clef_spec(clef_kind)
    if sign == "N":
        return
    local_style, cfg = _clef_style_params(arch, style)
    # Round 34 (Tier-4b glyph_self_sim): per-clef organic scale, slant & nib micro-variation (excl. tablet;
    # uses a position-seeded local RNG so page-level rng stays unperturbed!)
    sp_clef = sp
    if not bool(style.get("is_tablet_stylus", False)) and not bool(style.get("dense_archival", False)) and not bool(style.get("hairline_ink_mode")):
        _c_seed = (int(round(x * 16.0)) * 73856093 ^ int(round(y_center * 16.0)) * 19349663 ^ 0x34C1EF) & 0x7FFFFFFF
        _c_rng = np.random.default_rng(_c_seed)
        sp_clef = sp * float(_c_rng.uniform(0.93, 1.08))
        if sign in ("G", "F", "C"):
            cfg = dict(cfg)
            cfg["sx"] = float(cfg.get("sx", 1.0)) * float(_c_rng.uniform(0.92, 1.12))
            cfg["sy"] = float(cfg.get("sy", 1.0)) * float(_c_rng.uniform(0.92, 1.11))
        local_style["slant_deg"] = float(local_style.get("slant_deg", 0.0)) + float(_c_rng.uniform(-4.5, 4.5))
        local_style["wobble_px"] = max(0.15, float(local_style.get("wobble_px", 0.7)) * float(_c_rng.uniform(0.80, 1.28)))
        local_style["nib_angle_deg"] = float(local_style.get("nib_angle_deg", -38.0)) + float(_c_rng.uniform(-9.0, 9.0))

    if sign == "G":
        # G-2 is the default anchor; shift by (2 - line) * sp for non-standard G-clef lines.
        y_draw = y_center + (2 - line) * sp
        if y_draw - 3.2 * sp_clef < 4.0:
            avail_top = max(sp_clef * 1.4, y_draw - 4.0)
            cfg = dict(cfg)
            cfg["sy"] = float(cfg.get("sy", 1.0)) * min(1.0, avail_top / max(1.0, 3.2 * sp_clef))
    elif sign == "F":
        y_draw = y_center + (3 - line) * sp
    elif sign == "P":
        y_draw = y_center
    elif sign == "T":
        y_draw = y_center
    else:
        y_draw = y_center + (3 - line) * sp

    from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

    ss_clef_blend = resolve_scorestroke_blend(local_style)
    if ss_clef_blend > 0.0 and sign in ("G", "F", "C"):
        ss_bank = load_scorestroke_bank()
        if ss_bank.available:
            kin = ss_bank.sample_kinematic_jitter("clef", rng)
            cfg = dict(cfg)
            cfg["sx"] = float(cfg.get("sx", 1.0)) * kin["scale_x"]
            cfg["sy"] = float(cfg.get("sy", 1.0)) * kin["scale_y"]
            local_style["slant_deg"] = float(local_style.get("slant_deg", 0.0)) + kin["slant_delta_deg"] * 0.55
            local_style["wobble_px"] = max(0.15, float(local_style.get("wobble_px", 0.7)) * kin["wobble_mult"])
            if rng.random() < ss_clef_blend:
                ss_strokes = ss_bank.sample_glyph_strokes("clef", sign, x, y_draw, sp_clef, rng, style=local_style)
                if ss_strokes:
                    w_clef = max(0.85, sp_clef * 0.165 * float(cfg.get("w_mult", 1.0)) * kin["stroke_width_mult"])
                    for st_pts in ss_strokes:
                        draw_calligraphic_polyline(canvas, st_pts, ink, w_clef, local_style, kind="clef")
                    if octave_shift != 0:
                        if sign == "G":
                            y8 = y_draw + (sp * 2.95 * cfg["sy"] if octave_shift < 0 else -sp * 3.95 * cfg["sy"])
                        else:
                            # F-clef and C-clef stay within the 5-line staff (y_center ± 2*sp);
                            # place 8va/15ma cleanly above line 5 (-2.85*sp) and 8vb/15mb cleanly below line 1 (+2.85*sp).
                            y8 = y_center + (sp * 2.85 if octave_shift < 0 else -sp * 2.85)
                        if abs(octave_shift) >= 2:
                            _draw_small_octave_15(canvas, x, y8, sp, ink, local_style, cfg, rng)
                        else:
                            _draw_small_octave_8(canvas, x, y8, sp, ink, local_style, cfg, rng)
                    return

    if sign == "G":
        _draw_g_clef_arch(canvas, x, y_draw, sp_clef, arch, ink, local_style, cfg, rng)
    elif sign == "F":
        # F-clef dots straddle cy directly; Line 3 is y_center, so Line L is y_center + (3 - L) * sp
        # (F-4 dots straddle Line 4 = y_center - sp; F-1..F-5 straddle exact target lines 1..5).
        _draw_f_clef_arch(canvas, x, y_draw, sp_clef, arch, ink, local_style, cfg, rng)
    elif sign == "P":
        # Neutral percussion clef (clef-p-2): two vertical parallel bars centered on the staff.
        _draw_percussion_clef_arch(canvas, x, y_draw, sp_clef, arch, ink, local_style, cfg, rng)
    elif sign == "T":
        # Tablature clef (TAB / T-4 / T-5 / T-6 / clef-T-*): stacked handwritten T/A/B.
        _draw_tab_clef_arch(canvas, x, y_draw, sp_clef, line, arch, ink, local_style, cfg, rng)
    else:
        # C-3 (alto) is the default anchor at y_center; shift by (3 - line) * sp for C-1/C-2/C-4.
        _draw_c_clef_arch(canvas, x, y_draw, sp_clef, arch, ink, local_style, cfg, rng)

    if octave_shift != 0:
        # Place 8va/15ma cleanly ABOVE G-clef top finial (-3.95*sp) so it never embeds inside the finial;
        # place 8vb/15mb cleanly BELOW G-clef (+2.95*sp).
        # For F-clef / C-clef (which stay within y_center ± 2*sp), place 8va/15ma cleanly above line 5
        # (-2.85*sp) and 8vb/15mb cleanly below line 1 (+2.85*sp) so F-4-8va never floats into the upper staff.
        if sign == "G":
            y8 = y_draw + (sp * 2.95 * cfg["sy"] if octave_shift < 0 else -sp * 3.95 * cfg["sy"])
        else:
            y8 = y_center + (sp * 2.85 if octave_shift < 0 else -sp * 2.85)
        if abs(octave_shift) >= 2:
            _draw_small_octave_15(canvas, x, y8, sp, ink, local_style, cfg, rng)
        else:
            _draw_small_octave_8(canvas, x, y8, sp, ink, local_style, cfg, rng)


# ---------------------------------------------------------------------------
# 2. KEY SIGNATURE & ACCIDENTAL ARCHETYPES (18 distinct styles)
# ---------------------------------------------------------------------------


def _keysig_params(archetype: str, style: dict) -> Tuple[dict, dict]:
    """Return (local_stroke_style, cfg) for a key-signature/accidental archetype."""
    local = dict(style or {})
    base_slant = float(local.get("slant_deg", 0.0))
    cfg: Dict[str, Any] = {
        "sx": 1.0,
        "sy": 1.0,
        "slant": base_slant + 3.0,
        "w_mult": 1.0,
        "spacing_sp": 0.96,
        "y_drift_sp": 0.0,
        "stagger_sp": 0.0,
        "double_pass": False,
        "jagged": False,
        "open_loop": False,
        "pointed": False,
        "hurried_x": False,
        "baroque_upright": False,
        "bleed_shoulder": False,
        "crossbar_mult": 1.60,
        "mode": archetype,
    }

    if archetype == "classic_neat":
        cfg.update(sx=1.0, sy=1.0, slant=2.0, w_mult=1.0, spacing_sp=0.96)
    elif archetype == "tall_narrow_sharp":
        cfg.update(sx=0.66, sy=1.44, slant=2.0, w_mult=0.92, spacing_sp=0.80)
    elif archetype == "wide_slanted_hash":
        cfg.update(sx=1.38, sy=0.96, slant=20.0, w_mult=1.08, spacing_sp=1.18)
    elif archetype == "hurried_x_sharp":
        cfg.update(sx=1.05, sy=1.02, slant=12.0, w_mult=1.06, spacing_sp=0.94, hurried_x=True)
    elif archetype == "open_loop_flat":
        cfg.update(sx=1.06, sy=1.04, slant=4.0, w_mult=1.00, spacing_sp=1.04, open_loop=True)
    elif archetype == "pointed_teardrop_flat":
        cfg.update(sx=1.02, sy=1.08, slant=5.0, w_mult=1.04, spacing_sp=0.98, pointed=True)
    elif archetype == "tiny_pinprick_acc":
        cfg.update(sx=0.62, sy=0.64, slant=2.0, w_mult=0.70, spacing_sp=0.72)
    elif archetype == "oversized_bold_acc":
        cfg.update(sx=1.36, sy=1.36, slant=3.0, w_mult=1.48, spacing_sp=1.28)
    elif archetype == "crammed_tight_cluster":
        cfg.update(sx=0.90, sy=1.00, slant=6.0, w_mult=1.02, spacing_sp=0.56, stagger_sp=0.14)
    elif archetype == "wide_spread_keysig":
        cfg.update(sx=1.02, sy=1.02, slant=2.0, w_mult=1.00, spacing_sp=1.58)
    elif archetype == "ascending_drift_keysig":
        cfg.update(sx=0.98, sy=1.00, slant=6.0, w_mult=1.00, spacing_sp=0.96, y_drift_sp=-0.16)
    elif archetype == "descending_drift_keysig":
        cfg.update(sx=0.98, sy=1.00, slant=-3.0, w_mult=1.00, spacing_sp=0.96, y_drift_sp=0.16)
    elif archetype == "double_stroke_sketch":
        cfg.update(sx=1.04, sy=1.04, slant=5.0, w_mult=0.88, spacing_sp=1.02, double_pass=True)
    elif archetype == "calligraphic_nib_acc":
        cfg.update(sx=1.06, sy=1.08, slant=6.0, w_mult=1.28, spacing_sp=1.04, crossbar_mult=2.25)
        local["nib_angle_deg"] = 42.0
        local["nib_min_ratio"] = 0.14
    elif archetype == "baroque_vertical_flat":
        cfg.update(sx=0.90, sy=1.16, slant=0.0, w_mult=0.95, spacing_sp=0.94, baroque_upright=True)
        local["nib_angle_deg"] = 35.0
        local["nib_min_ratio"] = 0.28
    elif archetype == "jazz_heavy_marker_acc":
        cfg.update(sx=1.14, sy=1.04, slant=7.0, w_mult=1.82, spacing_sp=1.14, crossbar_mult=1.30)
        local["nib_min_ratio"] = 0.88
    elif archetype == "hairline_needle_acc":
        cfg.update(sx=0.92, sy=1.14, slant=3.0, w_mult=0.46, spacing_sp=0.90, crossbar_mult=1.25)
        _base_op = float(
            local["note_ink_alpha"]
            if local.get("note_ink_alpha") is not None
            else local.get("stroke_opacity", 0.92)
        )
        _needle_op = min(_base_op, 0.78)
        local["stroke_opacity"] = _needle_op
        local["opacity_override"] = _needle_op
        local.pop("note_ink_alpha", None)
    elif archetype == "jagged_zigzag_acc":
        cfg.update(sx=1.06, sy=1.04, slant=4.0, w_mult=1.06, spacing_sp=1.02, jagged=True)
    elif archetype == "flat_sharp_lookalike_hardneg":
        # Flats written narrow, steeply slanted and pointed so they read like sharps,
        # with tall stems up to -2.05 sp (crossing toward line 5), filled-belly pooling
        # (>= 0.35), and slight horizontal ink-bleed shoulder on the flat belly.
        cfg.update(
            sx=0.74,
            sy=1.22,
            slant=16.0,
            w_mult=0.98,
            spacing_sp=0.70,
            pointed=True,
            bleed_shoulder=True,
        )
        local["flat_belly_fill_prob"] = max(
            float(local.get("flat_belly_fill_prob", 0.0) or 0.0),
            0.35,
        )
        cur_stem = local.get("flat_stem_height_sp")
        if cur_stem is None:
            local["flat_stem_height_sp"] = 1.85
        else:
            local["flat_stem_height_sp"] = float(np.clip(max(float(cur_stem), 1.85), 1.05, 2.05))
    elif archetype == "sharp_flat_lookalike_hardneg":
        # Sharps with tiny crossbars, upright and compact so they read like flats.
        cfg.update(sx=0.80, sy=1.10, slant=-4.0, w_mult=1.12, spacing_sp=0.84, crossbar_mult=0.55, open_loop=True)
    return local, cfg


def _emit_acc_stroke(
    canvas: StrokeCanvas,
    pts: np.ndarray,
    color_rgb: RGBLike,
    width: float,
    local_style: dict,
    cfg: dict,
    sp: float,
    rng: np.random.Generator,
    *,
    use_motor: bool = True,
) -> None:
    if cfg["jagged"] and len(pts) >= 2:
        # Insert crisp sawtooth mid-kinks along segments for jagged zigzag morphology.
        out = [pts[0]]
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            d = p1 - p0
            seg_len = float(math.hypot(d[0], d[1]))
            if seg_len > sp * 0.45:
                nx, ny = -d[1] / seg_len, d[0] / seg_len
                amp = sp * 0.11
                out.append(p0 + 0.35 * d + np.array([nx * amp, ny * amp]))
                out.append(p0 + 0.68 * d - np.array([nx * amp, ny * amp]))
            out.append(p1)
        pts = np.asarray(out, dtype=np.float64)

    motor_active = (
        use_motor
        and bool(local_style.get("_motor_physics_active", False))
        and str(local_style.get("_motor_physics_mode", "off")) == "full_kinematics"
    )
    if motor_active:
        from .motor_kinematics import make_motor_rng, synthesize_open_stroke

        m_seed = int(local_style.get("_motor_seed", 0))
        m_sys = int(local_style.get("_motor_sys_idx", 0))
        m_ev = int(local_style.get("_motor_ev_idx", 0))
        m_key = f"acc_{int(round(float(pts[0, 0]) * 8.0))}_{int(round(float(pts[0, 1]) * 8.0))}_{len(pts)}"
        m_rng = make_motor_rng(m_seed, m_sys, m_ev, m_key)
        m_pts, m_wp = synthesize_open_stroke(
            pts,
            local_style.get("_motor_physics_cfg"),
            m_rng,
            pin_endpoints=True,
            max_bow_px=min(1.1, 0.08 * sp),
        )
        draw_calligraphic_polyline(
            canvas, m_pts, color_rgb, width, local_style, kind="accidental", width_profile=m_wp, motor_synthesized=True
        )
        if cfg["double_pass"]:
            off = rng.normal(0.0, 0.065 * sp, size=(1, 2))
            draw_calligraphic_polyline(
                canvas, m_pts + off, color_rgb, width * 0.82, local_style, kind="accidental", width_profile=m_wp, motor_synthesized=True
            )
        return

    draw_calligraphic_polyline(canvas, pts, color_rgb, width, local_style, kind="accidental")
    if cfg["double_pass"]:
        off = rng.normal(0.0, 0.065 * sp, size=(1, 2))
        draw_calligraphic_polyline(canvas, pts + off, color_rgb, width * 0.82, local_style, kind="accidental")


def draw_accidental_variant(
    engine: Any,
    x: float,
    y: float,
    sp: float,
    acc_kind: str,
    archetype: str,
    style: dict,
    rng: np.random.Generator,
    color_rgb: Optional[RGBLike] = None,
) -> None:
    """Draw one of 18 visually distinct handwritten accidental variants.

    Supports acc_kind in {'sharp', 'flat', 'natural', 'double_sharp', 'double_flat'}.
    """
    canvas = _resolve_canvas(engine)
    ink = _resolve_ink_rgb(style, color_rgb)
    arch = archetype if archetype in KEYSIG_ARCHETYPES else "classic_neat"
    kind = _normalize_acc_kind(acc_kind)
    local_style, cfg = _keysig_params(arch, style)
    local_style["stroke_scale"] = min(float(local_style.get("stroke_scale", 1.0)), 1.45)

    sx, sy = cfg["sx"], cfg["sy"]
    slant = cfg["slant"]
    base_w = max(0.55, sp * float(local_style.get("acc_stroke_ratio", 0.145)) * cfg["w_mult"])
    # Round 35/40 (Wave 2 glyph_self_sim): per-accidental multi-stroke control-point & proportion perturbation
    _acc_jit_boost = 1.0
    if not bool(style.get("is_tablet_stylus", False)) and not bool(style.get("dense_archival", False)) and not bool(style.get("hairline_ink_mode")):
        _a_seed = (int(round(x * 16.0)) * 73856093 ^ int(round(y * 16.0)) * 19349663 ^ 0x35ACC1) & 0x7FFFFFFF
        _a_rng = np.random.default_rng(_a_seed)
        sx = sx * float(_a_rng.uniform(0.88, 1.14))
        sy = sy * float(_a_rng.uniform(0.88, 1.14))
        slant = slant + float(_a_rng.uniform(-6.0, 6.0))
        base_w = max(0.55, base_w * float(_a_rng.uniform(0.86, 1.16)))
        local_style["wobble_px"] = max(0.15, float(local_style.get("wobble_px", 0.7)) * float(_a_rng.uniform(0.80, 1.32)))
        local_style["nib_angle_deg"] = float(local_style.get("nib_angle_deg", -38.0)) + float(_a_rng.uniform(-10.0, 10.0))
        _acc_jit_boost = 2.0

    from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

    ss_acc_blend = resolve_scorestroke_blend(local_style)
    if ss_acc_blend > 0.0 and kind in ("sharp", "flat"):
        ss_bank = load_scorestroke_bank()
        if ss_bank.available:
            kin = ss_bank.sample_kinematic_jitter("accidental", rng)
            sx *= kin["scale_x"]
            sy *= kin["scale_y"]
            slant += kin["slant_delta_deg"] * 0.55
            base_w = max(0.55, base_w * kin["stroke_width_mult"])
            if rng.random() < ss_acc_blend:
                ss_strokes = ss_bank.sample_glyph_strokes("accidental", kind, x, y, sp, rng, style=local_style)
                if ss_strokes:
                    for st_pts in ss_strokes:
                        _emit_acc_stroke(canvas, st_pts, ink, base_w * 0.95, local_style, cfg, sp, rng, use_motor=False)
                    return

    def _xform(arr: np.ndarray, jit: float = 0.03) -> np.ndarray:
        return _transform_pts(arr, x, y, sp, rng, sx=sx, sy=sy, slant_deg=slant, jitter_sp=jit * _acc_jit_boost)

    if kind == "double_sharp":
        ds_style = str(local_style.get("double_sharp_style") or "classic_blobs").strip().lower()
        if ds_style == "double_hash":
            dx = sp * 0.34 * sx
            draw_accidental_variant(canvas, x - dx, y, sp * 0.86, "sharp", arch, style, rng, color_rgb=ink)
            draw_accidental_variant(canvas, x + dx, y, sp * 0.86, "sharp", arch, style, rng, color_rgb=ink)
            return
        r = 0.50 if ds_style == "bare_x" else 0.46
        s1 = _xform(np.array([[-r, -r], [r, r]], dtype=np.float64))
        s2 = _xform(np.array([[-r, r], [r, -r]], dtype=np.float64))
        w_mult_x = 1.24 if ds_style == "bare_x" else 1.10
        _emit_acc_stroke(canvas, s1, ink, base_w * w_mult_x, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, s2, ink, base_w * w_mult_x, local_style, cfg, sp, rng)
        if ds_style == "bare_x":
            return
        if ds_style == "serif_cross":
            serif_w = 0.22
            for cy_s in (-r, r):
                for cx_s in (-r, r):
                    bar = _xform(
                        np.array([[cx_s - serif_w * 0.55, cy_s], [cx_s + serif_w * 0.55, cy_s]], dtype=np.float64),
                        jit=0.015,
                    )
                    _emit_acc_stroke(canvas, bar, ink, base_w * 0.92, local_style, cfg, sp, rng)
            return
        # Default: "classic_blobs"
        dr = max(0.9, sp * 0.14 * min(sx, sy) * (1.2 if cfg["w_mult"] > 1.3 else 1.0))
        with canvas.micro_component_scope():
            for cx_s in (-r * 0.85, r * 0.85):
                for cy_s in (-r * 0.85, r * 0.85):
                    pt = _xform(np.array([[cx_s, cy_s]], dtype=np.float64), jit=0.015)[0]
                    draw_filled_blob(canvas, pt[0], pt[1], dr, dr, 0.0, ink, local_style, hollow=False)
        return

    if kind == "double_flat":
        if local_style.get("double_flat_kerning_sp") is not None:
            kern = float(np.clip(float(local_style["double_flat_kerning_sp"]), 0.18, 0.44))
        else:
            kern = 0.34
        dx = sp * kern * sx
        draw_accidental_variant(canvas, x - dx, y, sp * 0.96, "flat", arch, style, rng, color_rgb=ink)
        draw_accidental_variant(canvas, x + dx * 0.72, y, sp * 0.96, "flat", arch, style, rng, color_rgb=ink)
        return

    micro_style = str(local_style.get("microtone_style") or "stein_zimmermann").strip().lower()

    if kind == "quarter_sharp":
        if micro_style == "arrowed":
            # Arrowed quarter-sharp: crisp sharp-like stem + crossbars + upward arrowhead at top
            v1 = _xform(np.array([[0.0, -1.48], [0.0, 1.18]], dtype=np.float64))
            h1 = _xform(np.array([[-0.44, -0.18], [0.44, -0.42]], dtype=np.float64))
            h2 = _xform(np.array([[-0.44, 0.42], [0.44, 0.18]], dtype=np.float64))
            arr = _xform(np.array([[-0.26, -1.16], [0.0, -1.56], [0.26, -1.16]], dtype=np.float64))
            _emit_acc_stroke(canvas, v1, ink, base_w * 0.96, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, h1, ink, base_w * 1.38, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, h2, ink, base_w * 1.38, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, arr, ink, base_w * 1.05, local_style, cfg, sp, rng)
            return
        # Stein-Zimmermann half-sharp: single vertical stem + 2 slanted crossbars
        v1 = _xform(np.array([[0.0, -1.24], [0.0, 1.24]], dtype=np.float64))
        h1 = _xform(np.array([[-0.46, -0.18], [0.46, -0.44]], dtype=np.float64))
        h2 = _xform(np.array([[-0.46, 0.44], [0.46, 0.18]], dtype=np.float64))
        _emit_acc_stroke(canvas, v1, ink, base_w * 0.96, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h1, ink, base_w * 1.42, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h2, ink, base_w * 1.42, local_style, cfg, sp, rng)
        return

    if kind == "three_quarters_sharp":
        if micro_style == "arrowed":
            # Arrowed 3/4-sharp: standard sharp with upward arrow extending above the right stem
            draw_accidental_variant(canvas, x, y, sp, "sharp", arch, style, rng, color_rgb=ink)
            ext = _xform(np.array([[0.25, -1.16], [0.25, -1.78]], dtype=np.float64))
            arr = _xform(np.array([[0.0, -1.46], [0.25, -1.84], [0.50, -1.46]], dtype=np.float64))
            _emit_acc_stroke(canvas, ext, ink, base_w * 0.94, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, arr, ink, base_w * 1.05, local_style, cfg, sp, rng)
            return
        # Stein-Zimmermann sesquisharp: 3 parallel vertical stems + 2 slanted crossbars
        for vx in (-0.38, 0.0, 0.38):
            v = _xform(np.array([[vx, -1.24], [vx, 1.24]], dtype=np.float64))
            _emit_acc_stroke(canvas, v, ink, base_w * 0.90, local_style, cfg, sp, rng)
        h1 = _xform(np.array([[-0.66, -0.16], [0.66, -0.48]], dtype=np.float64))
        h2 = _xform(np.array([[-0.66, 0.48], [0.66, 0.16]], dtype=np.float64))
        _emit_acc_stroke(canvas, h1, ink, base_w * 1.42, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h2, ink, base_w * 1.42, local_style, cfg, sp, rng)
        return

    if kind == "quarter_flat":
        if micro_style == "arrowed":
            # Arrowed quarter-flat: standard flat with upward arrowhead at top of stem
            draw_accidental_variant(canvas, x, y, sp, "flat", arch, style, rng, color_rgb=ink)
            arr = _xform(np.array([[-0.50, -1.48], [-0.24, -1.94], [0.02, -1.48]], dtype=np.float64))
            _emit_acc_stroke(canvas, arr, ink, base_w * 1.04, local_style, cfg, sp, rng)
            return
        if micro_style == "slashed_flat":
            # European 20c slashed-flat quarter-flat: standard flat with diagonal slash across upper stem
            draw_accidental_variant(canvas, x, y, sp, "flat", arch, style, rng, color_rgb=ink)
            slash = _xform(np.array([[-0.58, -0.78], [0.18, -1.32]], dtype=np.float64))
            _emit_acc_stroke(canvas, slash, ink, base_w * 1.18, local_style, cfg, sp, rng)
            return
        # Stein-Zimmermann half-flat: reversed (mirrored) flat 'd'-belly on left of stem
        stem = _xform(np.array([[0.18, -1.68], [0.18, 0.62]], dtype=np.float64))
        belly = _eval_cubic(
            np.array([0.18, -0.14]),
            np.array([-0.52, -0.46]),
            np.array([-0.58, 0.38]),
            np.array([0.18, 0.62]),
            n=16,
        )
        _emit_acc_stroke(canvas, stem, ink, base_w * 0.96, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, _xform(belly), ink, base_w * 1.24, local_style, cfg, sp, rng)
        return

    if kind == "three_quarters_flat":
        if micro_style == "arrowed":
            # Arrowed 3/4-flat: standard flat with downward arrow extending below the stem
            draw_accidental_variant(canvas, x, y, sp, "flat", arch, style, rng, color_rgb=ink)
            ext = _xform(np.array([[-0.24, 0.56], [-0.24, 1.18]], dtype=np.float64))
            arr = _xform(np.array([[-0.50, 0.88], [-0.24, 1.24], [0.02, 0.88]], dtype=np.float64))
            _emit_acc_stroke(canvas, ext, ink, base_w * 0.96, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, arr, ink, base_w * 1.04, local_style, cfg, sp, rng)
            return
        if micro_style == "slashed_flat":
            # Slashed double-flat: slashed flat + standard flat
            dx = sp * 0.32 * sx
            draw_accidental_variant(canvas, x - dx, y, sp * 0.96, "quarter_flat", arch, style, rng, color_rgb=ink)
            draw_accidental_variant(canvas, x + dx * 0.78, y, sp * 0.96, "flat", arch, style, rng, color_rgb=ink)
            return
        # Stein-Zimmermann sesquiflat: reversed flat (d) + standard flat (b)
        dx = sp * 0.32 * sx
        draw_accidental_variant(canvas, x - dx, y, sp * 0.96, "quarter_flat", arch, style, rng, color_rgb=ink)
        draw_accidental_variant(canvas, x + dx * 0.78, y, sp * 0.96, "flat", arch, style, rng, color_rgb=ink)
        return

    if kind == "sharp":
        has_custom_tilt = local_style.get("sharp_crossbar_tilt_deg") is not None
        custom_tilt_deg = float(np.clip(float(local_style["sharp_crossbar_tilt_deg"]), -4.0, 22.0)) if has_custom_tilt else 0.0
        if cfg["hurried_x"]:
            # Fast X-crossed hurried sharp
            v1 = _xform(np.array([[-0.38, -1.12], [0.22, 1.14]], dtype=np.float64))
            v2 = _xform(np.array([[0.36, -1.18], [-0.24, 1.08]], dtype=np.float64))
            ht_hx = (2.0 * 0.61 * math.tan(math.radians(custom_tilt_deg))) if has_custom_tilt else 0.34
            h1 = _xform(np.array([[-0.60, -0.35 + ht_hx * 0.5], [0.62, -0.35 - ht_hx * 0.5]], dtype=np.float64))
            h2 = _xform(np.array([[-0.62, 0.33 + ht_hx * 0.5], [0.60, 0.33 - ht_hx * 0.5]], dtype=np.float64))
            _emit_acc_stroke(canvas, v1, ink, base_w * 0.96, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, v2, ink, base_w * 0.96, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, h1, ink, base_w * 1.45, local_style, cfg, sp, rng)
            _emit_acc_stroke(canvas, h2, ink, base_w * 1.45, local_style, cfg, sp, rng)
            return

        dx_v = 0.25 if not cfg["open_loop"] else 0.32
        h_v = 1.18
        for sign in (-1.0, 1.0):
            v_tilt = float(rng.normal(0.0, 0.07))
            top_ext = float(rng.uniform(-0.10, 0.14))
            bot_ext = float(rng.uniform(-0.10, 0.14))
            seg = _xform(
                np.array([
                    [sign * dx_v + v_tilt, -h_v - sign * 0.08 - top_ext],
                    [sign * dx_v - v_tilt, h_v - sign * 0.08 + bot_ext],
                ], dtype=np.float64)
            )
            _emit_acc_stroke(canvas, seg, ink, base_w * 0.92, local_style, cfg, sp, rng)
        w_h = 0.58 if not cfg["open_loop"] else 0.44
        dy_h = 0.36
        if has_custom_tilt:
            tilt = 2.0 * w_h * math.tan(math.radians(custom_tilt_deg))
        else:
            tilt = 0.24 if not cfg["baroque_upright"] else 0.10
        for sign in (-1.0, 1.0):
            h_tilt = tilt + float(rng.normal(0.0, 0.04 if has_custom_tilt else 0.07))
            over_l = float(rng.uniform(-0.08, 0.12))
            over_r = float(rng.uniform(-0.08, 0.12))
            bar = _xform(
                np.array([
                    [-w_h - over_l, sign * dy_h + h_tilt * 0.5],
                    [w_h + over_r, sign * dy_h - h_tilt * 0.5],
                ], dtype=np.float64)
            )
            _emit_acc_stroke(canvas, bar, ink, base_w * cfg["crossbar_mult"], local_style, cfg, sp, rng)
            if cfg["baroque_upright"]:
                # Decorative tiny serif dots at crossbar tips
                r = max(0.8, sp * 0.09)
                draw_filled_blob(canvas, bar[0, 0], bar[0, 1], r, r, 0.0, ink, local_style, hollow=False)
                draw_filled_blob(canvas, bar[-1, 0], bar[-1, 1], r, r, 0.0, ink, local_style, hollow=False)
        return

    if kind == "flat":
        max_stem_h = 2.05 if arch == "flat_sharp_lookalike_hardneg" else 1.95
        if local_style.get("flat_stem_height_sp") is not None:
            stem_top = -float(np.clip(float(local_style["flat_stem_height_sp"]), 1.05, max_stem_h))
        else:
            stem_top = -1.68 if not cfg["baroque_upright"] else -1.85
        if arch == "flat_sharp_lookalike_hardneg":
            # Allow stem_top up to -2.05 sp (crossing toward line 5) on 18c/19c cursive hardneg flats
            stem_top = min(stem_top, -float(rng.uniform(1.78, 2.05)))
        stem_bot = 0.62
        # 3-point gently bowed vertical stem + optional top entry flick
        stem_bow = float(rng.normal(0.0, 0.065))
        stem_ctrl = _xform(
            np.array([
                [-0.24, stem_top],
                [-0.24 + stem_bow, 0.5 * (stem_top + stem_bot)],
                [-0.24, stem_bot],
            ], dtype=np.float64)
        )
        stem_curve = _eval_quad(stem_ctrl[0], stem_ctrl[1], stem_ctrl[2], n=10)
        _emit_acc_stroke(canvas, stem_curve, ink, base_w * 1.04, local_style, cfg, sp, rng)

        if rng.random() < (0.45 if (cfg["hurried_x"] or cfg["baroque_upright"]) else 0.35):
            flick_dx = float(rng.uniform(-0.22, -0.10)) * sp * sx
            flick_dy = float(rng.uniform(0.06, 0.18)) * sp * sy
            top_flick = np.array([
                [stem_ctrl[0, 0] + flick_dx, stem_ctrl[0, 1] + flick_dy],
                [stem_ctrl[0, 0], stem_ctrl[0, 1]],
            ], dtype=np.float64)
            _emit_acc_stroke(canvas, top_flick, ink, base_w * 0.78, local_style, cfg, sp, rng)

        # Variable bowl openness (0-18%) for organic non-cloned flat loops
        open_frac = float(rng.uniform(0.0, 0.18))
        if cfg["open_loop"]:
            # Deliberately unclosed open-C belly loop
            belly = _xform(np.array([
                [-0.14, -0.26], [0.46, -0.44], [0.64, 0.04], [0.22, 0.46],
            ], dtype=np.float64))
            _emit_acc_stroke(canvas, _eval_catmull_rom(belly, 7), ink, base_w * 1.12, local_style, cfg, sp, rng)
        elif cfg["pointed"]:
            # Sharp gothic pointed teardrop belly
            end_x = -0.24 + 0.65 * open_frac
            end_y = stem_bot - 0.30 * open_frac
            belly = _xform(np.array([
                [-0.22, -0.24], [0.66, -0.48], [0.46, 0.24], [end_x, end_y],
            ], dtype=np.float64))
            _emit_acc_stroke(canvas, belly, ink, base_w * 1.14, local_style, cfg, sp, rng)
        elif cfg["hurried_x"]:
            # Fast single-slash check belly
            belly = _xform(np.array([
                [-0.20, -0.18], [0.52, -0.32], [-0.22 + 0.55 * open_frac, stem_bot - 0.25 * open_frac],
            ], dtype=np.float64))
            _emit_acc_stroke(canvas, belly, ink, base_w * 1.10, local_style, cfg, sp, rng)
        elif cfg["baroque_upright"]:
            # Small high-set baroque round loop
            cpts = _xform(np.array([
                [-0.24, -0.30], [0.46, -0.58], [0.44, 0.22], [-0.24 + 0.60 * open_frac, 0.48 - 0.22 * open_frac],
            ], dtype=np.float64))
            _emit_acc_stroke(canvas, _eval_cubic(cpts[0], cpts[1], cpts[2], cpts[3], 14), ink, base_w * 1.12, local_style, cfg, sp, rng)
        else:
            cpts = _xform(np.array([
                [-0.24, -0.24], [0.64, -0.56], [0.60, 0.36], [-0.22 + 0.72 * open_frac, stem_bot - 0.28 * open_frac],
            ], dtype=np.float64))
            curve = _eval_cubic(cpts[0], cpts[1], cpts[2], cpts[3], 14) if not cfg["jagged"] else cpts
            _emit_acc_stroke(canvas, curve, ink, base_w * 1.16, local_style, cfg, sp, rng)

        # Wave A-3: optional ink-pooled / filled flat belly (realistic range 0..0.25, >=0.35 on hardneg)
        belly_fill_p = float(np.clip(local_style.get("flat_belly_fill_prob", 0.0) or 0.0, 0.0, 1.0))
        if belly_fill_p > 0.0 and float(rng.random()) < belly_fill_p:
            pt_fill = _xform(np.array([[0.10, 0.08]], dtype=np.float64), jit=0.015)[0]
            draw_filled_blob(
                canvas,
                pt_fill[0],
                pt_fill[1],
                max(1.1, sp * 0.26 * sx),
                max(1.0, sp * 0.22 * sy),
                slant,
                ink,
                local_style,
                hollow=False,
            )

        if cfg.get("bleed_shoulder"):
            # Slight horizontal ink-bleed shoulder on the flat belly so UniOMR learns
            # vertical staff-line anchor discrimination (B4 vs F5).
            shoulder_y = float(rng.uniform(-0.28, -0.06))
            shoulder_pts = _xform(
                np.array([
                    [-0.42, shoulder_y + 0.04],
                    [0.08, shoulder_y - 0.03],
                    [0.52, shoulder_y - 0.06],
                ], dtype=np.float64),
                jit=0.015,
            )
            _emit_acc_stroke(canvas, shoulder_pts, ink, base_w * 0.88, local_style, cfg, sp, rng)
            pt_bleed = _xform(np.array([[0.12, shoulder_y]], dtype=np.float64), jit=0.015)[0]
            draw_filled_blob(
                canvas,
                pt_bleed[0],
                pt_bleed[1],
                max(1.2, sp * 0.24 * sx),
                max(0.8, sp * 0.11 * sy),
                slant * 0.35,
                ink,
                local_style,
                hollow=False,
            )
        return

    # "natural": 4 readable allograph variants
    nat_var = str(local_style.get("natural_variant", "")).strip().lower()
    if nat_var not in ("asymmetric_tilted", "overshoot_corners", "open_cursive_l7", "broad_nib_heavy_bars"):
        if cfg["open_loop"] or cfg["hurried_x"]:
            nat_var = "open_cursive_l7"
        elif cfg["baroque_upright"] or cfg["crossbar_mult"] >= 1.85:
            nat_var = "broad_nib_heavy_bars"
        else:
            nat_var = ("asymmetric_tilted", "overshoot_corners", "open_cursive_l7", "broad_nib_heavy_bars")[
                int(rng.integers(0, 4))
            ]

    dx = 0.28
    dy_box = 0.38
    if nat_var == "asymmetric_tilted":
        tilt = 0.32
        s1 = _xform(np.array([
            [-dx, -1.42],
            [-dx, dy_box + tilt * 0.48],
            [dx, dy_box - tilt * 0.58],
        ], dtype=np.float64))
        s2 = _xform(np.array([
            [-dx, -dy_box + tilt * 0.55],
            [dx, -dy_box - tilt * 0.52],
            [dx, 1.44],
        ], dtype=np.float64))
        _emit_acc_stroke(canvas, s1, ink, base_w * 1.08, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, s2, ink, base_w * 1.08, local_style, cfg, sp, rng)
    elif nat_var == "overshoot_corners":
        tilt = 0.20
        over = float(rng.uniform(0.08, 0.15))
        v1 = _xform(np.array([[-dx, -1.36], [-dx, dy_box + tilt * 0.4 + over]], dtype=np.float64))
        v2 = _xform(np.array([[dx, -dy_box - tilt * 0.5 - over], [dx, 1.36]], dtype=np.float64))
        h_top = _xform(np.array([[-dx - over * 0.8, -dy_box + tilt * 0.5], [dx + over, -dy_box - tilt * 0.5]], dtype=np.float64))
        h_bot = _xform(np.array([[-dx - over, dy_box + tilt * 0.4], [dx + over * 0.8, dy_box - tilt * 0.6]], dtype=np.float64))
        _emit_acc_stroke(canvas, v1, ink, base_w * 0.96, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, v2, ink, base_w * 0.96, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h_top, ink, base_w * 1.24, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h_bot, ink, base_w * 1.24, local_style, cfg, sp, rng)
    elif nat_var == "open_cursive_l7":
        tilt = 0.24
        gap = float(rng.uniform(0.12, 0.18))
        s1 = _xform(np.array([
            [-dx, -1.30],
            [-dx, dy_box + tilt * 0.4],
            [dx - gap, dy_box - tilt * 0.55],
        ], dtype=np.float64))
        s2 = _xform(np.array([
            [-dx + gap, -dy_box + tilt * 0.5],
            [dx, -dy_box - tilt * 0.5],
            [dx, 1.32],
        ], dtype=np.float64))
        _emit_acc_stroke(canvas, s1, ink, base_w * 1.06, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, s2, ink, base_w * 1.06, local_style, cfg, sp, rng)
    else:  # "broad_nib_heavy_bars"
        tilt = 0.16 if not cfg["baroque_upright"] else 0.06
        v1 = _xform(np.array([[-dx, -1.34], [-dx, dy_box + tilt * 0.4]], dtype=np.float64))
        v2 = _xform(np.array([[dx, -dy_box - tilt * 0.5], [dx, 1.34]], dtype=np.float64))
        h_top = _xform(np.array([[-dx, -dy_box + tilt * 0.5], [dx, -dy_box - tilt * 0.5]], dtype=np.float64))
        h_bot = _xform(np.array([[-dx, dy_box + tilt * 0.4], [dx, dy_box - tilt * 0.6]], dtype=np.float64))
        _emit_acc_stroke(canvas, v1, ink, base_w * 0.84, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, v2, ink, base_w * 0.84, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h_top, ink, base_w * 1.72, local_style, cfg, sp, rng)
        _emit_acc_stroke(canvas, h_bot, ink, base_w * 1.72, local_style, cfg, sp, rng)


def _step_to_y(y_lines: Any, x: float, step: int, sp: float) -> float:
    """Resolve staff step (0 = bottom line, 8 = top line) to pixel y."""
    if callable(y_lines):
        # Supports renderer's y_fn(x, line_idx) where line_idx in {-2,-1,0,1,2}
        # line_idx = 2 is bottom line (step 0), line_idx = -2 is top line (step 8).
        yc = float(y_lines(x, 0))
        return yc - (step - 4) * (sp * 0.5)
    if isinstance(y_lines, (int, float, np.floating)):
        return float(y_lines) - (step - 4) * (sp * 0.5)
    arr = [float(v) for v in y_lines]
    if not arr:
        return 0.0
    # Determine bottom line y (largest y in image coordinates).
    y_bot = max(arr[0], arr[-1])
    if len(arr) >= 2:
        step_px = abs(arr[-1] - arr[0]) / max(1, (len(arr) - 1) * 2)
    else:
        step_px = sp * 0.5
    return y_bot - step * step_px


def draw_keysig_variant(
    engine: Any,
    x_start: float,
    y_lines: Any,
    sp: float,
    fifths: int,
    clef_kind: str,
    archetype: str,
    style: dict,
    rng: np.random.Generator,
    color_rgb: Optional[RGBLike] = None,
) -> float:
    """Draw a key signature (fifths in -7..+7) using one of 18 archetypes.

    Returns the ending x coordinate after the final accidental.
    """
    n_acc = int(np.clip(fifths, -7, 7))
    if n_acc == 0:
        return float(x_start)

    canvas = _resolve_canvas(engine)
    ink = _resolve_ink_rgb(style, color_rgb)
    arch = archetype if archetype in KEYSIG_ARCHETYPES else "classic_neat"
    _, cfg = _keysig_params(arch, style)
    base, _ = _normalize_clef_kind(clef_kind)

    acc_kind = "sharp" if n_acc > 0 else "flat"
    count = abs(n_acc)
    step_table = _SHARP_STEPS if n_acc > 0 else _FLAT_STEPS
    steps = step_table.get(base, step_table["G"])

    x_cur = float(x_start)
    spacing = sp * cfg["spacing_sp"]
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    # Round 50: organic key-signature accidental horizontal spacing jitter (±14%, non-overlapping)
    _ks_rng = None
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
        and not bool(style.get("historical_clean", False))
    ):
        _ks_seed = (int(round(x_start * 16.0)) * 73856093 ^ (count * 19349663) ^ 0x506E51) & 0x7FFFFFFF
        _ks_rng = np.random.default_rng(_ks_seed)
    for idx in range(count):
        step = steps[idx % len(steps)]
        # Round 23A/23B: Era-conditioned key-signature horizontal cadence, pitch-safe vertical micro-drift & tilt
        x_cad = (
            float(rng.uniform(-0.08, 0.08)) * sp * ac_clef
            if ac_clef > 1e-4
            else (float(rng.uniform(-0.04, 0.04)) * sp if m_jit > 1e-4 else 0.0)
        )
        y_cad = float(rng.uniform(-0.04, 0.04)) * sp * ac_clef if ac_clef > 1e-4 else 0.0
        x_draw = x_cur + x_cad
        y_base = _step_to_y(y_lines, x_draw, step, sp)
        # Archetype-specific vertical drift & crammed stagger
        y_drift = idx * cfg["y_drift_sp"] * sp
        y_stagger = ((1.0 if idx % 2 == 0 else -1.0) * cfg["stagger_sp"] * sp) if cfg["stagger_sp"] else 0.0
        y_pos = y_base + y_drift + y_stagger + y_cad + float(rng.normal(0.0, 0.025 * sp))
        acc_style = style
        if ac_clef > 1e-4:
            acc_style = dict(style)
            acc_style["slant_deg"] = float(style.get("slant_deg", 0.0)) + float(rng.uniform(-3.0, 3.0)) * ac_clef
        draw_accidental_variant(canvas, x_draw, y_pos, sp, acc_kind, arch, acc_style, rng, color_rgb=ink)
        _ks_step = spacing * float(rng.uniform(0.95, 1.05))
        if _ks_rng is not None:
            _ks_step = max(sp * 0.72, _ks_step * float(_ks_rng.uniform(0.87, 1.14)))
        x_cur += _ks_step

    return x_cur


# ---------------------------------------------------------------------------
# 3. BARLINE ARCHETYPES (18 distinct styles x 6 bar kinds)
# ---------------------------------------------------------------------------


def _barline_params(archetype: str, style: dict) -> Tuple[dict, dict]:
    """Return (local_stroke_style, cfg) for a barline archetype."""
    local = dict(style or {})
    cfg: Dict[str, Any] = {
        "over_top_sp": 0.05,
        "over_bot_sp": 0.05,
        "slant_deg": 0.0,
        "bow_sp": 0.0,
        "s_wave_sp": 0.0,
        "w_mult": 1.0,
        "thick_mult": 1.0,
        "gap_sp": 0.46,
        "dot_offset_sp": 0.48,
        "dot_r_sp": 0.20,
        "dot_style": "blob",
        "double_pass": False,
        "gapped": False,
        "serif_hooks": False,
        "tapered_quill": False,
        "mode": archetype,
    }

    if archetype == "crisp_vertical":
        cfg.update(over_top_sp=0.02, over_bot_sp=0.02, slant_deg=0.0, w_mult=1.0)
        local["wobble_px"] = min(float(local.get("wobble_px", 0.7)), 0.20)
        local["tremor_px"] = min(float(local.get("tremor_px", 0.25)), 0.12)
    elif archetype == "tall_overshoot":
        cfg.update(over_top_sp=0.72, over_bot_sp=0.72)
    elif archetype == "short_clipped_inside":
        cfg.update(over_top_sp=-0.42, over_bot_sp=-0.42)
    elif archetype == "steep_forward_slant":
        cfg.update(slant_deg=15.0, over_top_sp=0.14, over_bot_sp=0.14)
    elif archetype == "back_slant_lefty":
        cfg.update(slant_deg=-15.0, over_top_sp=0.14, over_bot_sp=0.14)
    elif archetype == "bowed_curved_bar":
        cfg.update(bow_sp=0.48, over_top_sp=0.10, over_bot_sp=0.10)
    elif archetype == "s_wobble_freehand":
        cfg.update(s_wave_sp=0.34, over_top_sp=0.12, over_bot_sp=0.12)
        local["tremor_px"] = max(float(local.get("tremor_px", 0.25)), 1.45)
    elif archetype == "heavy_thick_marker":
        cfg.update(w_mult=2.15, thick_mult=1.60, dot_r_sp=0.28)
        local["nib_min_ratio"] = 0.90
    elif archetype == "hairline_faint":
        cfg.update(w_mult=0.45, thick_mult=0.58, dot_r_sp=0.14)
        _base_op = float(
            local["note_ink_alpha"]
            if local.get("note_ink_alpha") is not None
            else local.get("stroke_opacity", 0.92)
        )
        _hf_op = min(_base_op, 0.56)
        local["stroke_opacity"] = _hf_op
        local["opacity_override"] = _hf_op
        local.pop("note_ink_alpha", None)
    elif archetype == "tapered_quill_bar":
        cfg.update(w_mult=1.35, over_top_sp=0.22, over_bot_sp=0.28, tapered_quill=True)
        local["ink_pooling"] = 0.65
    elif archetype == "double_pass_sketch":
        cfg.update(w_mult=0.92, double_pass=True, over_top_sp=0.18, over_bot_sp=0.18)
    elif archetype == "gapped_broken_bar":
        cfg.update(w_mult=1.05, gapped=True)
    elif archetype == "hooked_top_bottom_serif":
        cfg.update(w_mult=1.08, serif_hooks=True, over_top_sp=0.12, over_bot_sp=0.12)
    elif archetype == "wide_double_gap":
        cfg.update(gap_sp=0.98, dot_offset_sp=0.78)
    elif archetype == "tight_double_gap":
        cfg.update(gap_sp=0.22, dot_offset_sp=0.28)
    elif archetype == "oversized_repeat_blobs":
        cfg.update(dot_r_sp=0.40, dot_offset_sp=0.62, w_mult=1.18)
    elif archetype == "tiny_pinprick_repeat_dots":
        cfg.update(dot_r_sp=0.10, dot_offset_sp=0.40, w_mult=0.82)
    elif archetype == "slashed_repeat_ticks":
        cfg.update(dot_style="slash", dot_offset_sp=0.54, dot_r_sp=0.26, over_top_sp=0.15, over_bot_sp=0.15)
    return local, cfg


def _draw_single_bar_stroke(
    canvas: StrokeCanvas,
    bx: float,
    y_top: float,
    y_bot: float,
    sp: float,
    width: float,
    ink: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    yt = y_top - cfg["over_top_sp"] * sp
    yb = y_bot + cfg["over_bot_sp"] * sp
    # Round 49 (Zero-Blotch Biomechanics Wave 3): freehand barline micro-overshoot, lean & subtle bow
    # on all non-tablet styles (including modern pre-printed manuscript paper; 0.0 on tablet/dense/hairline)
    _bl_rng = None
    if (
        not bool(local_style.get("is_tablet_stylus", False))
        and not bool(local_style.get("dense_archival", False))
        and not bool(local_style.get("hairline_ink_mode"))
    ):
        _bl_seed = (
            int(round(bx * 16.0)) * 73856093
            ^ int(round(y_top * 16.0)) * 19349663
            ^ int(round(y_bot * 16.0)) * 83492791
            ^ 0x49BA11
        ) & 0x7FFFFFFF
        _bl_rng = np.random.default_rng(_bl_seed)
        yt -= sp * float(_bl_rng.uniform(0.08, 0.24))
        yb += sp * float(_bl_rng.uniform(0.08, 0.26))
    if yb <= yt + 2.0:
        ym = 0.5 * (y_top + y_bot)
        yt, yb = ym - sp * 0.6, ym + sp * 0.6
    h = yb - yt
    # Deterministic organic barline slant correlated with page stem slant (zero extra RNG draws)
    bar_jitter = 2.0 * math.sin(bx * 0.073 + y_top * 0.041)
    bar_slant = (
        float(cfg["slant_deg"])
        + 0.45 * float(local_style.get("_page_stem_slant_bias", 0.0))
        + bar_jitter
        + (float(_bl_rng.uniform(-2.2, 2.2)) if _bl_rng is not None else 0.0)
    )
    shear = math.tan(math.radians(float(np.clip(bar_slant, -28.0, 28.0))))

    n_pts = max(14, int(abs(h) / 6.0))
    t = np.linspace(0.0, 1.0, n_pts)
    ys = yt + t * h
    # Clamp total horizontal barline drift so tall multi-staff system barlines (5-24 staves)
    # under strong backslant/italic styles never turn into giant diagonal slashes across staves!
    dx_span = float(np.clip(h * shear, -1.15 * sp, 1.15 * sp))
    xs = bx + (0.5 - t) * dx_span

    if abs(cfg["bow_sp"]) > 1e-4:
        xs = xs + cfg["bow_sp"] * sp * (4.0 * t * (1.0 - t))
    elif _bl_rng is not None:
        xs = xs + float(_bl_rng.uniform(-0.15, 0.15)) * sp * (4.0 * t * (1.0 - t))
    if abs(cfg["s_wave_sp"]) > 1e-4:
        xs = xs + cfg["s_wave_sp"] * sp * np.sin(2.0 * math.pi * t)

    pts = np.column_stack((xs, ys))

    if cfg["gapped"]:
        # Render 3 broken vertical segments with RNG-varied dry-lift gaps.
        g1_start = float(rng.uniform(0.22, 0.42))
        g1_end = min(0.58, g1_start + float(rng.uniform(0.06, 0.14)))
        g2_start = float(rng.uniform(max(g1_end + 0.14, 0.60), 0.78))
        g2_end = min(0.92, g2_start + float(rng.uniform(0.06, 0.14)))
        splits = [(0.0, g1_start), (g1_end, g2_start), (g2_end, 1.0)]
        for s0, s1 in splits:
            i0 = int(round(s0 * (n_pts - 1)))
            i1 = max(i0 + 2, int(round(s1 * (n_pts - 1))) + 1)
            seg = pts[i0:min(n_pts, i1)]
            if len(seg) >= 2:
                draw_calligraphic_polyline(canvas, seg, ink, width, local_style, kind="barline")
    elif cfg["tapered_quill"]:
        # Single-pass heavy top tapering smoothly to a fine bottom point (quill lift).
        st_q = dict(local_style)
        st_q["taper_start"] = 0.04
        st_q["taper_end"] = 0.42
        draw_calligraphic_polyline(
            canvas,
            pts,
            ink,
            width,
            st_q,
            kind="barline",
            width_profile=lambda t_arr: 1.48 - 1.02 * (t_arr ** 0.90),
        )
        r_top = max(1.2, width * 0.72)
        draw_filled_blob(canvas, pts[0, 0], pts[0, 1], r_top, r_top * 0.9, 0.0, ink, local_style, hollow=False)
    else:
        draw_calligraphic_polyline(canvas, pts, ink, width, local_style, kind="barline")
        if cfg["double_pass"]:
            dx_off = sp * float(rng.uniform(0.08, 0.14))
            pass2 = pts + np.array([[dx_off, float(rng.normal(0.0, 0.05 * sp))]])
            draw_calligraphic_polyline(canvas, pass2, ink, width * 0.80, local_style, kind="barline")

    if cfg["serif_hooks"]:
        hook_w = sp * 0.42
        top_hook = np.array([
            [pts[0, 0] - hook_w * 0.55, pts[0, 1] - sp * 0.08],
            [pts[0, 0] + hook_w * 0.55, pts[0, 1] + sp * 0.08],
        ], dtype=np.float64)
        bot_hook = np.array([
            [pts[-1, 0] - hook_w * 0.55, pts[-1, 1] + sp * 0.08],
            [pts[-1, 0] + hook_w * 0.55, pts[-1, 1] - sp * 0.08],
        ], dtype=np.float64)
        draw_calligraphic_polyline(canvas, top_hook, ink, width * 0.92, local_style, kind="barline")
        draw_calligraphic_polyline(canvas, bot_hook, ink, width * 0.92, local_style, kind="barline")


def _draw_repeat_dots_arch(
    canvas: StrokeCanvas,
    dx: float,
    y_top: float,
    y_bot: float,
    sp: float,
    ink: RGBLike,
    local_style: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    ym = 0.5 * (y_top + y_bot)
    r = max(0.85, sp * cfg["dot_r_sp"])
    ac_clef = float(np.clip(local_style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    four_p = float(np.clip(local_style.get("repeat_four_dots_prob", 0.0) or 0.0, 0.0, 1.0))
    if four_p > 0.0 and float(rng.random()) < four_p:
        y_offsets: Tuple[float, ...] = (-1.5, -0.5, 0.5, 1.5)
    else:
        y_offsets = (-0.5, 0.5)
    for y_off in y_offsets:
        px = dx + float(rng.normal(0.0, 0.025 * sp))
        py = ym + y_off * sp + float(rng.normal(0.0, 0.025 * sp))
        if cfg["dot_style"] == "slash":
            slash = np.array([
                [px - sp * 0.22, py + sp * 0.20],
                [px + sp * 0.22, py - sp * 0.20],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, slash, ink, max(1.0, sp * 0.15), local_style, kind="barline")
        elif ac_clef > 1e-4:
            # Round 19A (Historical-ONLY): oblique quill-tip teardrop repeat dots
            aspect = 1.0 + ac_clef * float(rng.uniform(0.15, 0.50))
            s_a = math.sqrt(aspect)
            nib_deg = float(local_style.get("nib_angle_deg", -38.0))
            with canvas.micro_component_scope():
                draw_filled_blob(
                    canvas, px, py, r * s_a, r / s_a,
                    nib_deg + float(rng.uniform(-12.0, 12.0)), ink, local_style, hollow=False,
                )
        else:
            with canvas.micro_component_scope():
                draw_filled_blob(
                    canvas, px, py, r, r * float(rng.uniform(0.90, 1.10)),
                    float(rng.uniform(-20.0, 20.0)), ink, local_style, hollow=False,
                )


def _is_realbook_or_jazz_style(style: Mapping[str, Any]) -> bool:
    """Return True when ``style`` represents a Real Book / jazz lead-sheet hand."""
    mp = str(style.get("modern_preset") or "").strip().lower()
    if mp in ("jazz_leadsheet", "modern_fineliner_jazz"):
        return True
    persona = str(style.get("annotation_persona") or "").strip().lower()
    if "realbook" in persona or "jazz" in persona:
        return True
    l3 = str(style.get("l3_script_style") or "").strip().lower()
    if l3 == "jazz_copyist":
        return True
    blob = " ".join(
        str(style.get(k) or "").lower()
        for k in ("name", "implement", "pack", "era")
    )
    return any(tok in blob for tok in ("realbook", "real_book", "jazz"))


def _draw_repeat_barline_wings(
    canvas: StrokeCanvas,
    x: float,
    y_top: float,
    y_bot: float,
    sp: float,
    thick_w: float,
    kind: str,
    ink: RGBLike,
    style: dict,
    rng: np.random.Generator,
    *,
    bar_gap: float = 0.0,
    rep_bar_style: str = "standard",
) -> None:
    """Draw serif wings at top/bottom tips of repeat barlines.

    Supports ``repeat_wing_style`` in
    ``{"realbook_horn", "curved_horn", "square_bracket", "filled_wedge"}``.
    """
    raw_wing_mode = str(style.get("repeat_wing_style") or "").strip().lower()
    if not raw_wing_mode or raw_wing_mode == "auto":
        if _is_realbook_or_jazz_style(style):
            wing_mode = "realbook_horn" if float(rng.random()) < 0.80 else "curved_horn"
        else:
            wing_mode = "curved_horn"
    else:
        wing_mode = raw_wing_mode

    wing_dx = sp * float(rng.uniform(0.68, 0.96))
    wing_dy = sp * float(rng.uniform(0.55, 0.85))
    wing_w = max(1.0, thick_w * float(rng.uniform(0.65, 0.82)))
    wing_style = dict(style)
    wing_style["taper_start"] = 0.05
    wing_style["taper_end"] = 0.25

    dirs: list[float] = []
    if kind in ("repeat_start", "repeat_both"):
        dirs.append(1.0)
    if kind in ("repeat_end", "repeat_both"):
        dirs.append(-1.0)

    for sgn in dirs:
        x_anchor = (
            x + sgn * 0.5 * bar_gap
            if (kind == "repeat_both" and rep_bar_style == "double_thin" and bar_gap > 0.0)
            else x
        )
        if wing_mode == "square_bracket":
            sq_style = dict(style)
            sq_style["taper_start"] = 0.02
            sq_style["taper_end"] = 0.02
            pts_top = np.array(
                [
                    [x_anchor, y_top + 0.04 * sp],
                    [x_anchor, y_top - wing_dy * 0.72],
                    [x_anchor + sgn * wing_dx, y_top - wing_dy * 0.72],
                ],
                dtype=np.float64,
            )
            pts_bot = np.array(
                [
                    [x_anchor, y_bot - 0.04 * sp],
                    [x_anchor, y_bot + wing_dy * 0.72],
                    [x_anchor + sgn * wing_dx, y_bot + wing_dy * 0.72],
                ],
                dtype=np.float64,
            )
            draw_calligraphic_polyline(canvas, pts_top, ink, wing_w * 0.95, sq_style, kind="barline")
            draw_calligraphic_polyline(canvas, pts_bot, ink, wing_w * 0.95, sq_style, kind="barline")
        elif wing_mode == "filled_wedge":
            wedge_style = dict(style)
            wedge_style["taper_start"] = 0.02
            wedge_style["taper_end"] = 0.35
            for y_anchor, vdir in ((y_top, -1.0), (y_bot, 1.0)):
                tip_pt = np.array([x_anchor + sgn * wing_dx * 1.05, y_anchor + vdir * wing_dy * 0.92], dtype=np.float64)
                base_inner = np.array([x_anchor, y_anchor - vdir * 0.06 * sp], dtype=np.float64)
                base_outer = np.array([x_anchor, y_anchor + vdir * 0.36 * sp], dtype=np.float64)
                base_mid = 0.5 * (base_inner + base_outer)
                draw_calligraphic_polyline(canvas, np.vstack((base_inner, tip_pt)), ink, wing_w * 0.95, wedge_style, kind="barline")
                draw_calligraphic_polyline(canvas, np.vstack((base_outer, tip_pt)), ink, wing_w * 0.95, wedge_style, kind="barline")
                draw_calligraphic_polyline(
                    canvas,
                    np.vstack((base_mid, tip_pt)),
                    ink,
                    wing_w * 1.45,
                    wedge_style,
                    kind="barline",
                    width_profile=lambda t_arr: 1.25 - 0.90 * t_arr,
                )
        elif wing_mode == "realbook_horn":
            # Authentic Real Book felt-marker / copyist winged serif:
            # bold flared root on the thick barline sweeping smoothly along a concave
            # quadratic Bezier horn to a sharp outer tip above/below the repeat dots.
            rb_dx = sp * float(rng.uniform(0.92, 1.24))
            rb_dy = sp * float(rng.uniform(0.82, 1.12))
            rb_w = max(1.15, thick_w * float(rng.uniform(0.82, 1.02)))
            rb_style = dict(style)
            rb_style["taper_start"] = 0.02
            rb_style["taper_end"] = 0.35
            for y_anchor, vdir in ((y_top, -1.0), (y_bot, 1.0)):
                tip_pt = np.array(
                    [
                        x_anchor + sgn * rb_dx,
                        y_anchor + vdir * rb_dy,
                    ],
                    dtype=np.float64,
                )
                outer_p0 = np.array([x_anchor, y_anchor - vdir * 0.06 * sp], dtype=np.float64)
                outer_p1 = np.array(
                    [
                        x_anchor + sgn * rb_dx * 0.28 + float(rng.normal(0.0, 0.02 * sp)),
                        y_anchor + vdir * rb_dy * 0.22 + float(rng.normal(0.0, 0.02 * sp)),
                    ],
                    dtype=np.float64,
                )
                inner_p0 = np.array(
                    [x_anchor + sgn * 0.04 * sp, y_anchor - vdir * 0.14 * sp],
                    dtype=np.float64,
                )
                inner_p1 = np.array(
                    [
                        x_anchor + sgn * rb_dx * 0.36 + float(rng.normal(0.0, 0.02 * sp)),
                        y_anchor + vdir * rb_dy * 0.08 + float(rng.normal(0.0, 0.02 * sp)),
                    ],
                    dtype=np.float64,
                )
                pts_outer = _eval_quad(outer_p0, outer_p1, tip_pt, n=12)
                pts_inner = _eval_quad(inner_p0, inner_p1, tip_pt, n=12)
                draw_calligraphic_polyline(
                    canvas,
                    pts_outer,
                    ink,
                    rb_w,
                    rb_style,
                    kind="barline",
                    width_profile=lambda t_arr: 1.24 - 0.92 * (t_arr ** 0.78),
                )
                draw_calligraphic_polyline(
                    canvas,
                    pts_inner,
                    ink,
                    rb_w * 0.88,
                    rb_style,
                    kind="barline",
                    width_profile=lambda t_arr: 1.05 - 0.82 * (t_arr ** 0.75),
                )
        else:
            # Default: "curved_horn" (smooth quadratic Bezier flare)
            for y_anchor, vdir in ((y_top, -1.0), (y_bot, 1.0)):
                p0 = np.array([x_anchor, y_anchor - vdir * 0.04 * sp], dtype=np.float64)
                p1 = np.array(
                    [
                        x_anchor + sgn * wing_dx * 0.52 + float(rng.normal(0.0, 0.025 * sp)),
                        y_anchor + vdir * wing_dy * 0.36 + float(rng.normal(0.0, 0.025 * sp)),
                    ],
                    dtype=np.float64,
                )
                p2 = np.array([x_anchor + sgn * wing_dx, y_anchor + vdir * wing_dy], dtype=np.float64)
                pts_curve = _eval_quad(p0, p1, p2, n=10)
                draw_calligraphic_polyline(
                    canvas,
                    pts_curve,
                    ink,
                    wing_w,
                    wing_style,
                    kind="barline",
                )


def draw_barline_variant(
    engine: Any,
    x: float,
    y_top: float,
    y_bot: float,
    sp: float,
    bar_kind: str,
    archetype: str,
    style: dict,
    rng: np.random.Generator,
    color_rgb: Optional[RGBLike] = None,
) -> None:
    """Draw one of 18 visually distinct handwritten barline archetypes.

    Supports bar_kind in {'single', 'double', 'final', 'repeat_start',
    'repeat_end', 'repeat_both'}.
    """
    canvas = _resolve_canvas(engine)
    ink = _resolve_ink_rgb(style, color_rgb)
    arch = archetype if archetype in BARLINE_ARCHETYPES else "crisp_vertical"
    kind = _normalize_bar_kind(bar_kind)
    local_style, cfg = _barline_params(arch, style)

    thin_w = max(0.60, sp * float(local_style.get("barline_width_ratio", 0.145)) * cfg["w_mult"])
    thick_w = max(1.30, sp * float(local_style.get("barline_thick_ratio", 0.42)) * cfg["thick_mult"])
    # Round 55: delicate vertical barline stroke balance (0.89x thin, 0.92x thick; legibility floor >= 1.15px)
    if (
        not bool(local_style.get("is_tablet_stylus", False))
        and not bool(local_style.get("dense_archival", False))
        and not bool(local_style.get("hairline_ink_mode"))
    ):
        thin_w = max(1.15 if sp >= 10.0 else 0.60, thin_w * 0.89)
        thick_w = max(1.30, thick_w * 0.92)
    gap = sp * cfg["gap_sp"]
    dot_off = sp * cfg["dot_offset_sp"]

    # Round 19A (Historical-ONLY): subtle hand-drawn spacing, width & per-bar tilt micro-variation
    # on multi-bar (double / final / repeat) barlines so paired bars aren't laser-parallel.
    ac_clef = float(np.clip(local_style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    if ac_clef > 1e-4 and kind != "single":
        gap = gap * (1.0 + float(rng.uniform(-0.18, 0.18)) * ac_clef)
        thin_w = max(0.60, thin_w * (1.0 + float(rng.uniform(-0.12, 0.12)) * ac_clef))
        thick_w = max(1.30, thick_w * (1.0 + float(rng.uniform(-0.12, 0.12)) * ac_clef))

    def _bar_cfg() -> dict:
        if ac_clef > 1e-4 and kind != "single":
            c_i = dict(cfg)
            c_i["slant_deg"] = float(cfg.get("slant_deg", 0.0)) + float(rng.uniform(-1.8, 1.8)) * ac_clef
            return c_i
        return cfg

    rep_bar_style = str(local_style.get("repeat_bar_style") or "standard").strip().lower()

    if kind == "single":
        _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thin_w, ink, local_style, cfg, rng)
    elif kind == "double":
        _draw_single_bar_stroke(canvas, x - 0.5 * gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
        _draw_single_bar_stroke(canvas, x + 0.5 * gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
    elif kind == "final":
        _draw_single_bar_stroke(canvas, x - gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
        _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w, ink, local_style, _bar_cfg(), rng)
    elif kind == "repeat_start":
        if rep_bar_style == "single_bar":
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, max(thin_w * 1.45, thick_w * 0.72), ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        elif rep_bar_style == "double_thin":
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x + gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x + gap + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        elif rep_bar_style == "heavy_center":
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w * 1.45, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x + gap * 1.15, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x + gap * 1.15 + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        else:
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x + gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x + gap + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
    elif kind == "repeat_end":
        if rep_bar_style == "single_bar":
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, max(thin_w * 1.45, thick_w * 0.72), ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        elif rep_bar_style == "double_thin":
            _draw_single_bar_stroke(canvas, x - gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - gap - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        elif rep_bar_style == "heavy_center":
            _draw_single_bar_stroke(canvas, x - gap * 1.15, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w * 1.45, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - gap * 1.15 - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        else:
            _draw_single_bar_stroke(canvas, x - gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - gap - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
    elif kind == "repeat_both":
        if rep_bar_style == "single_bar":
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, max(thin_w * 1.45, thick_w * 0.72), ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
            _draw_repeat_dots_arch(canvas, x + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        elif rep_bar_style == "double_thin":
            _draw_single_bar_stroke(canvas, x - 0.5 * gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x + 0.5 * gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - 0.5 * gap - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
            _draw_repeat_dots_arch(canvas, x + 0.5 * gap + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        elif rep_bar_style == "heavy_center":
            _draw_single_bar_stroke(canvas, x - gap * 1.15, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w * 1.45, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x + gap * 1.15, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - gap * 1.15 - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
            _draw_repeat_dots_arch(canvas, x + gap * 1.15 + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
        else:
            _draw_single_bar_stroke(canvas, x - gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thick_w, ink, local_style, _bar_cfg(), rng)
            _draw_single_bar_stroke(canvas, x + gap, y_top, y_bot, sp, thin_w, ink, local_style, _bar_cfg(), rng)
            _draw_repeat_dots_arch(canvas, x - gap - dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
            _draw_repeat_dots_arch(canvas, x + gap + dot_off, y_top, y_bot, sp, ink, local_style, cfg, rng)
    else:
        _draw_single_bar_stroke(canvas, x, y_top, y_bot, sp, thin_w, ink, local_style, cfg, rng)

    if kind in ("repeat_start", "repeat_end", "repeat_both"):
        if "winged_repeat_prob" in local_style and local_style["winged_repeat_prob"] is not None:
            winged_p = float(np.clip(local_style["winged_repeat_prob"], 0.0, 1.0))
        elif _is_realbook_or_jazz_style(local_style):
            winged_p = 0.72
        else:
            winged_p = 0.0
        if winged_p > 0.0 and float(rng.random()) < winged_p:
            _draw_repeat_barline_wings(
                canvas,
                x,
                y_top,
                y_bot,
                sp,
                thick_w,
                kind,
                ink,
                local_style,
                rng,
                bar_gap=gap,
                rep_bar_style=rep_bar_style,
            )


# ---------------------------------------------------------------------------
# Balanced key-signature sampling (fifths in -7..+7) with flat/sharp hard negatives
# ---------------------------------------------------------------------------

KEY_FIFTHS_RANGE: Tuple[int, ...] = tuple(range(-7, 8))
KEYSIG_HARD_NEGATIVE_ARCHETYPES: Tuple[str, str] = (
    "flat_sharp_lookalike_hardneg",
    "sharp_flat_lookalike_hardneg",
)


def keysig_fifths_weights() -> Dict[int, float]:
    """Sampling weights over fifths -7..+7: uniform base, boosted on 1 flat and >=5 flats
    (the under-represented / most-confused keys), normalised to sum to 1."""
    w = {f: 1.0 for f in KEY_FIFTHS_RANGE}
    w[-1] = 3.0
    for f in (-5, -6, -7):
        w[f] = 2.5
    total = sum(w.values())
    return {f: v / total for f, v in w.items()}


def sample_key_fifths(rng: np.random.Generator) -> int:
    """Draw a key-signature `fifths` in -7..+7 from the balanced, flat-boosted distribution."""
    weights = keysig_fifths_weights()
    ks = list(weights)
    return int(ks[int(rng.choice(len(ks), p=[weights[k] for k in ks]))])


def sample_keysig_archetype_for_fifths(
    fifths: int, rng: np.random.Generator, hard_negative_prob: float = 0.20
) -> str:
    """Pick a key-sig archetype; with `hard_negative_prob` use the opposite-looking
    hard-negative archetype (flat keys -> flat that looks sharp, sharp keys -> sharp
    that looks flat). The natural key (0) never gets a hard negative."""
    if fifths != 0 and float(rng.random()) < float(hard_negative_prob):
        return KEYSIG_HARD_NEGATIVE_ARCHETYPES[0 if fifths < 0 else 1]
    plain = tuple(a for a in KEYSIG_ARCHETYPES if a not in KEYSIG_HARD_NEGATIVE_ARCHETYPES)
    return plain[int(rng.integers(len(plain)))]
