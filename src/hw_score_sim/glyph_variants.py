"""Polymorphic handwritten musical glyph generator.

Draws rests ("pauses"), noteheads, stems/flags, beams, clefs, accidentals,
time signatures, barlines, and braces directly onto a StrokeCanvas using
parametric Bezier/polyline strokes with continuous control-point perturbation
and multi-archetype polymorphism.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .rest_variants import (
    BAR_REST_ARCHETYPES,
    FLAGGED_REST_ARCHETYPES,
    NEW_QUARTER_REST_ARCHETYPES,
    draw_pause_variant,
)
from .stroke_engine import (
    RGBLike,
    StrokeCanvas,
    draw_calligraphic_polyline,
    draw_filled_blob,
)
from .structural_glyphs import (
    BARLINE_ARCHETYPES,
    CLEF_ARCHETYPES,
    KEYSIG_ARCHETYPES,
    draw_accidental_variant,
    draw_barline_variant,
    draw_clef_variant,
    draw_keysig_variant,
    resolve_structural_archetypes,
)
from .styles import (
    BEAM_ARCHETYPES,
    BEAM_GROUPING_MODES,
    BEAM_SLOPE_STYLES,
    FLAG_ARCHETYPES,
    LEDGER_STYLES,
    STEM_ARCHETYPES,
    resolve_beam_archetype,
    resolve_beam_grouping_mode,
    resolve_beam_slope_style,
    resolve_flag_archetype,
    resolve_ledger_style,
    resolve_stem_archetype,
)


QUARTER_REST_ARCHETYPES: Tuple[str, ...] = (
    "lightning_z",
    "backwards_7_hook",
    "cursive_3",
    "hurried_slash_zig",
    "baroque_c_hook",
    "calligraphic_s_curl",
    "sharp_v_tick",
    "baroque_flag_loop",
    "modern_tall_z",
    "scribble_s",
)

EIGHTH_REST_ARCHETYPES: Tuple[str, ...] = (
    "dot_head",
    "loop_head",
    "quick_tick_hook",
)

MEASURE_REPEAT_ARCHETYPES: Tuple[str, ...] = (
    "classic_percent",
    "dotless_slash",
    "hollow_ring_percent",
    "heavy_jazz_marker",
    "four_dot_archival",
    "curved_s_slash",
)

MREP_NUMERAL_MODES: Tuple[str, ...] = (
    "always",
    "unnumbered_2bar",
    "bracketed_above",
    "circled_numeral",
)

NOTEHEAD_ARCHETYPES: Tuple[str, ...] = (
    "oval",
    "slash",
    "teardrop",
    "compact",
    "heavy_wedge",
    "hollow_diamond",
    "slim_oval",
    "needle_slash",
    "hairline_dash",
    "vertical_tick",
    "pinprick_dot",
    "slim_diamond",
    "boomerang_hook",
    "open_loop",
    "zigzag_fill",
    "broad_nib_lozenge",
    "ink_blot",
    "chevron_wedge",
)

# Visually coherent intra-page allograph families for natural scribe variation
NOTEHEAD_FAMILY_NEIGHBORS: Dict[str, Tuple[str, ...]] = {
    "oval": ("compact", "teardrop", "heavy_wedge"),
    "compact": ("oval", "teardrop", "pinprick_dot"),
    "teardrop": ("oval", "compact", "slash"),
    "slash": ("teardrop", "heavy_wedge", "needle_slash"),
    "heavy_wedge": ("oval", "slash", "broad_nib_lozenge"),
    "hollow_diamond": ("slim_diamond", "broad_nib_lozenge", "oval"),
    "slim_oval": ("oval", "needle_slash", "slim_diamond"),
    "needle_slash": ("slash", "hairline_dash", "slim_oval"),
    "hairline_dash": ("needle_slash", "slim_oval", "slash"),
    "vertical_tick": ("slash", "compact", "needle_slash"),
    "pinprick_dot": ("compact", "oval"),
    "slim_diamond": ("hollow_diamond", "slim_oval", "broad_nib_lozenge"),
    "boomerang_hook": ("chevron_wedge", "slash", "open_loop"),
    "open_loop": ("oval", "teardrop", "compact"),
    "zigzag_fill": ("heavy_wedge", "slash", "open_loop"),
    "broad_nib_lozenge": ("heavy_wedge", "hollow_diamond", "oval"),
    "ink_blot": ("heavy_wedge", "compact", "oval"),
    "chevron_wedge": ("boomerang_hook", "heavy_wedge", "slash"),
}

# Era-matched legible pools for rest_variants.py default wiring
_ERA_QUARTER_REST_POOLS: Dict[str, Tuple[str, ...]] = {
    "baroque": ("baroque_reversed_r", "open_double_loop_r", "hairline_needle_s", "brahms_bold_chevron"),
    "classical": ("beethoven_violent_zig", "schubert_vertical_drop", "chopin_gossamer_3", "brahms_bold_chevron", "liszt_sweeping_s_hook"),
    "romantic": ("chopin_gossamer_3", "brahms_bold_chevron", "liszt_sweeping_s_hook", "debussy_floating_tilde", "schubert_vertical_drop"),
    "jazz": ("realbook_chisel_bolt", "bebop_napkin_tick", "studio_copyist_clean_3", "stravinsky_geometric_z"),
    "modern": ("stravinsky_geometric_z", "shostakovich_looped_2", "studio_copyist_clean_3", "debussy_floating_tilde", "student_awkward_e", "lefty_backslant_hook"),
}

_ERA_FLAGGED_REST_POOLS: Dict[str, Tuple[str, ...]] = {
    "baroque": ("baroque_curved_flag", "classic_dot_slash", "open_loop_bulb"),
    "classical": ("classic_dot_slash", "baroque_curved_flag", "open_loop_bulb", "hurried_7_stroke"),
    "romantic": ("classic_dot_slash", "open_loop_bulb", "baroque_curved_flag", "hurried_7_stroke"),
    "jazz": ("heavy_marker_7", "hurried_7_stroke", "classic_dot_slash"),
    "modern": ("classic_dot_slash", "hurried_7_stroke", "open_loop_bulb", "detached_dot_tick"),
}

_ERA_BAR_REST_POOLS: Dict[str, Tuple[str, ...]] = {
    "baroque": ("crisp_engraved_block", "thick_ink_smudge_bar", "slanted_wedge_bar"),
    "classical": ("crisp_engraved_block", "thick_ink_smudge_bar", "slanted_wedge_bar"),
    "romantic": ("crisp_engraved_block", "thick_ink_smudge_bar", "slanted_wedge_bar", "double_pass_scribble_bar"),
    "jazz": ("thick_ink_smudge_bar", "hurried_horizontal_dash", "double_pass_scribble_bar"),
    "modern": ("crisp_engraved_block", "hurried_horizontal_dash", "hollow_box_sketch", "slanted_wedge_bar"),
}


def _resolve_rest_era_bucket(style: dict) -> str:
    era = str(style.get("era", "")).strip().lower()
    name = str(style.get("name", "")).strip().lower()
    blob = f"{era} {name}"
    if "baroque" in blob or "renaissance" in blob or "bach" in blob or "handel" in blob or "vivaldi" in blob:
        return "baroque"
    if "jazz" in blob or "realbook" in blob or "bebop" in blob or "ellington" in blob:
        return "jazz"
    if "modern" in blob or "20c" in blob or "21c" in blob or "contemporary" in blob or "stravinsky" in blob or "shostakovich" in blob or "pencil" in blob or "ballpoint" in blob:
        return "modern"
    if "romantic" in blob or "chopin" in blob or "brahms" in blob or "liszt" in blob or "debussy" in blob or "schubert" in blob:
        return "romantic"
    return "classical"

_LEGACY_CLEF_ARCHETYPE_MAP: Dict[str, str] = {
    "ornate": "baroque_ornate_scroll",
    "simplified": "classic_engraved",
    "hurried": "hurried_single_loop",
}


# ---------------------------------------------------------------------------
# Geometry & Sampling Helpers
# ---------------------------------------------------------------------------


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


def _eval_catmull_rom(ctrl: np.ndarray, samples_per_seg: int = 10) -> np.ndarray:
    """Evaluate a smooth Catmull-Rom spline passing through all control points."""
    pts = np.asarray(ctrl, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    # Pad endpoints by reflection for natural tangents.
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


def _transform_local(
    pts_norm: np.ndarray,
    cx: float,
    cy: float,
    sp: float,
    rng: np.random.Generator,
    style: dict,
    jitter_sp: float = 0.08,
    scale_x_range: Tuple[float, float] = (0.88, 1.14),
    scale_y_range: Tuple[float, float] = (0.88, 1.14),
    extra_slant_deg: float = 0.0,
) -> np.ndarray:
    """Perturb normalized (in sp units) control points with jitter, scale, slant, and offset."""
    pts = np.asarray(pts_norm, dtype=np.float64).copy()
    if jitter_sp > 0.0:
        pts += rng.normal(0.0, jitter_sp, size=pts.shape)

    sx = float(rng.uniform(*scale_x_range))
    sy = float(rng.uniform(*scale_y_range))
    slant_deg = float(style.get("slant_deg", 0.0)) + extra_slant_deg + float(rng.normal(0.0, 4.5))
    shear = math.tan(math.radians(float(np.clip(slant_deg, -28.0, 28.0))))

    x = pts[:, 0] * sx - pts[:, 1] * shear
    y = pts[:, 1] * sy

    ox = float(rng.normal(0.0, 0.04 * sp))
    oy = float(rng.normal(0.0, 0.04 * sp))
    return np.column_stack((cx + ox + x * sp, cy + oy + y * sp))


def _choose_weighted(
    choices: Sequence[str],
    weights_spec: Optional[Union[Dict[str, float], Sequence[float]]],
    rng: np.random.Generator,
    default_weights: Optional[Sequence[float]] = None,
) -> str:
    """Pick an item from choices using dict/sequence weights or defaults."""
    if isinstance(weights_spec, dict) and weights_spec:
        w = np.array([max(0.0, float(weights_spec.get(c, 0.0))) for c in choices], dtype=np.float64)
    elif isinstance(weights_spec, (list, tuple, np.ndarray)) and len(weights_spec) == len(choices):
        w = np.maximum(0.0, np.asarray(weights_spec, dtype=np.float64))
    elif default_weights is not None:
        w = np.maximum(0.0, np.asarray(default_weights, dtype=np.float64))
    else:
        w = np.ones(len(choices), dtype=np.float64)

    total = float(np.sum(w))
    if total <= 1e-12:
        w = np.ones(len(choices), dtype=np.float64)
        total = float(len(choices))
    probs = w / total
    idx = int(rng.choice(len(choices), p=probs))
    return choices[idx]


# ---------------------------------------------------------------------------
# Rests ("Pauses")
# ---------------------------------------------------------------------------


def _draw_quarter_rest_archetype(
    canvas: StrokeCanvas,
    archetype: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Render one of 6 distinct handwritten quarter-rest archetypes."""
    base_w = max(1.2, sp * float(style.get("glyph_stroke_ratio", 0.22)))

    if archetype == "lightning_z":
        # Classic sharp manuscript Z / lightning bolt with top flick & lower tail.
        ctrl = np.array([
            [-0.22, -1.42],
            [0.36, -0.58],
            [-0.30, 0.14],
            [0.32, 0.84],
            [-0.22, 1.38],
        ], dtype=np.float64)
        # Sharp zig with slight curved bottom tail.
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.11, scale_x_range=(0.82, 1.22), scale_y_range=(0.86, 1.18))
        # Slightly round only the final hook while keeping upper corners brisk.
        upper = pts[:4]
        tail = _eval_quad(pts[3], pts[3] + np.array([-0.38 * sp, 0.18 * sp]), pts[4], n=10)
        full = np.vstack((upper, tail[1:]))
        draw_calligraphic_polyline(canvas, full, color_rgb, base_w * 1.15, style, kind="rest")

    elif archetype == "backwards_7_hook":
        # Tall slanted backwards-7 / reversed-r quarter rest: top bar extends RIGHTWARD from top of spine
        # (unmistakably distinct from an eighth rest whose flag/hook extends LEFTWARD).
        top_flick = np.array([
            [0.36, -1.24],
            [-0.22, -1.34],
            [-0.04, -0.35],
            [0.12, 0.72],
            [-0.26, 1.26],
        ], dtype=np.float64)
        pts = _transform_local(top_flick, cx, cy, sp, rng, style, jitter_sp=0.10, scale_x_range=(0.80, 1.20), scale_y_range=(0.88, 1.16))
        # Draw top rightward bar + slanted spine as one brisk stroke, lower curl as smooth curve.
        spine = np.vstack((pts[:2], _eval_quad(pts[1], pts[2], pts[3], n=12)[1:]))
        hook = _eval_quad(pts[3], pts[3] + np.array([-0.05 * sp, 0.55 * sp]), pts[4], n=10)
        draw_calligraphic_polyline(canvas, np.vstack((spine, hook[1:])), color_rgb, base_w * 1.1, style, kind="rest")

    elif archetype == "cursive_3":
        # Flowing handwritten '3' / double-belly cursive pause.
        ctrl = np.array([
            [-0.28, -1.32],
            [0.36, -1.10],
            [0.32, -0.45],
            [-0.16, -0.05],
            [0.38, 0.38],
            [0.22, 1.12],
            [-0.32, 1.32],
        ], dtype=np.float64)
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.10, scale_x_range=(0.84, 1.20), scale_y_range=(0.85, 1.18))
        curve = _eval_catmull_rom(pts, samples_per_seg=8)
        draw_calligraphic_polyline(canvas, curve, color_rgb, base_w * 1.05, style, kind="rest")

    elif archetype == "hurried_slash_zig":
        # Fast Beethoven/sketch diagonal slash with tiny top nick & bottom kick.
        ctrl = np.array([
            [0.12, -1.40],
            [0.36, -1.02],
            [-0.26, 0.58],
            [0.22, 1.22],
        ], dtype=np.float64)
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.12, scale_x_range=(0.78, 1.25), scale_y_range=(0.85, 1.20), extra_slant_deg=8.0)
        draw_calligraphic_polyline(canvas, pts, color_rgb, base_w * 1.22, style, kind="rest")

    elif archetype == "baroque_c_hook":
        # Classic engraved-inspired hand: upper zig into pronounced open C-belly.
        upper_ctrl = np.array([
            [-0.16, -1.48],
            [0.34, -0.78],
            [-0.22, -0.04],
            [0.28, 0.56],
        ], dtype=np.float64)
        lower_ctrl = np.array([
            [0.28, 0.56],
            [-0.24, 0.36],
            [-0.38, 0.92],
            [0.08, 1.44],
        ], dtype=np.float64)
        all_ctrl = np.vstack((upper_ctrl, lower_ctrl[1:]))
        pts = _transform_local(all_ctrl, cx, cy, sp, rng, style, jitter_sp=0.09, scale_x_range=(0.85, 1.18), scale_y_range=(0.88, 1.16))
        # Upper zig + smooth C-hook at bottom.
        upper = pts[:4]
        lower = _eval_cubic(pts[3], pts[4], pts[5], pts[6], n=16)
        draw_calligraphic_polyline(canvas, upper, color_rgb, base_w * 1.25, style, kind="rest")
        draw_calligraphic_polyline(canvas, lower, color_rgb, base_w * 1.0, style, kind="rest")

    elif archetype == "calligraphic_s_curl":
        # Sweeping calligraphic S-curve with top serif flick and graceful bottom curl.
        ctrl = np.array([
            [-0.10, -1.52],
            [0.34, -0.95],
            [0.02, -0.22],
            [-0.30, 0.38],
            [0.22, 0.92],
            [-0.28, 1.42],
        ], dtype=np.float64)
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.10, scale_x_range=(0.84, 1.20), scale_y_range=(0.86, 1.18))
        curve = _eval_catmull_rom(pts, samples_per_seg=9)
        draw_calligraphic_polyline(canvas, curve, color_rgb, base_w * 1.12, style, kind="rest")

    elif archetype == "sharp_v_tick":
        # Rapid contemporary / student angular V-tick check mark with brisk lower flick.
        ctrl = np.array([
            [-0.34, -1.28],
            [0.38, -0.42],
            [-0.28, 0.34],
            [0.14, 1.34],
        ], dtype=np.float64)
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.10, scale_x_range=(0.82, 1.22), scale_y_range=(0.86, 1.16))
        draw_calligraphic_polyline(canvas, pts, color_rgb, base_w * 1.18, style, kind="rest")

    elif archetype == "baroque_flag_loop":
        # 18th-century reverse-flag / closed upper loop descending into a sweeping C-tail.
        loop_ctrl = np.array([
            [0.26, -1.18],
            [-0.22, -1.36],
            [-0.36, -0.78],
            [0.24, -0.58],
            [0.10, 0.12],
            [-0.34, 0.76],
            [0.18, 1.38],
        ], dtype=np.float64)
        pts = _transform_local(loop_ctrl, cx, cy, sp, rng, style, jitter_sp=0.09, scale_x_range=(0.84, 1.18), scale_y_range=(0.88, 1.16))
        curve = _eval_catmull_rom(pts, samples_per_seg=8)
        draw_calligraphic_polyline(canvas, curve, color_rgb, base_w * 1.14, style, kind="rest")

    elif archetype == "modern_tall_z":
        # Elongated jazz / conductor tall narrow Z with horizontal top bar & tight lower bracket.
        ctrl = np.array([
            [-0.36, -1.48],
            [0.36, -1.44],
            [-0.32, 0.52],
            [0.34, 0.56],
            [-0.12, 1.46],
        ], dtype=np.float64)
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.09, scale_x_range=(0.82, 1.18), scale_y_range=(0.90, 1.18))
        upper = pts[:4]
        tail = _eval_quad(pts[3], pts[3] + np.array([-0.26 * sp, 0.36 * sp]), pts[4], n=9)
        draw_calligraphic_polyline(canvas, np.vstack((upper, tail[1:])), color_rgb, base_w * 1.16, style, kind="rest")

    else:  # "scribble_s"
        # Loose continuous cursive S-squiggly loop with double-inflection and trailing whip.
        ctrl = np.array([
            [0.30, -1.42],
            [-0.30, -1.04],
            [0.34, -0.44],
            [-0.34, 0.16],
            [0.32, 0.74],
            [-0.18, 1.18],
            [0.24, 1.48],
        ], dtype=np.float64)
        pts = _transform_local(ctrl, cx, cy, sp, rng, style, jitter_sp=0.11, scale_x_range=(0.80, 1.24), scale_y_range=(0.85, 1.18))
        curve = _eval_catmull_rom(pts, samples_per_seg=8)
        draw_calligraphic_polyline(canvas, curve, color_rgb, base_w * 1.04, style, kind="rest")


def _draw_flagged_rest(
    canvas: StrokeCanvas,
    n_hooks: int,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw an eighth (1), 16th (2), or 32nd (3) rest with 3 polymorphic archetypes."""
    archetype = _choose_weighted(
        EIGHTH_REST_ARCHETYPES,
        style.get("eighth_rest_archetype_weights"),
        rng,
        default_weights=(0.48, 0.28, 0.24),
    )
    base_w = max(1.0, sp * float(style.get("glyph_stroke_ratio", 0.19)))
    slant_deg = float(style.get("slant_deg", 0.0)) + float(rng.normal(8.0, 5.0))
    shear = math.tan(math.radians(float(np.clip(slant_deg, -20.0, 26.0))))

    top_y = cy - (0.55 + 0.35 * (n_hooks - 1)) * sp
    bot_y = cy + (1.15 + 0.25 * (n_hooks - 1)) * sp
    stem_top = np.array([cx + 0.28 * sp + rng.normal(0, 0.06 * sp), top_y + rng.normal(0, 0.06 * sp)])
    stem_bot = np.array([
        stem_top[0] - (bot_y - top_y) * (0.28 + 0.25 * shear) + rng.normal(0, 0.08 * sp),
        bot_y + rng.normal(0, 0.06 * sp),
    ])
    draw_calligraphic_polyline(canvas, np.vstack((stem_top, stem_bot)), color_rgb, base_w * 1.05, style, kind="rest")

    # Attach n_hooks along the slanted stem.
    hook_stride = 0.34 if n_hooks == 2 else min(0.26, 0.72 / max(1, n_hooks))
    for k in range(n_hooks):
        frac = 0.06 + k * hook_stride
        attach = stem_top * (1.0 - frac) + stem_bot * frac
        arm_dx = (0.58 + rng.uniform(-0.08, 0.10)) * sp
        arm_dy = (-0.12 + rng.uniform(-0.08, 0.08)) * sp
        head_pt = attach + np.array([-arm_dx, arm_dy])

        if archetype == "dot_head":
            # Sweeping concave arm + filled ink dot at left tip.
            mid = 0.5 * (attach + head_pt) + np.array([0.05 * sp, 0.24 * sp + rng.normal(0, 0.05 * sp)])
            arm = _eval_quad(head_pt, mid, attach, n=10)
            draw_calligraphic_polyline(canvas, arm, color_rgb, base_w * 0.9, style, kind="rest")
            dot_r = max(1.1, sp * rng.uniform(0.18, 0.25))
            draw_filled_blob(canvas, head_pt[0], head_pt[1], dot_r, dot_r * rng.uniform(0.85, 1.15), rng.uniform(-30, 30), color_rgb, style, hollow=False)

        elif archetype == "loop_head":
            # Open/closed cursive loop at tip flowing into the arm.
            r = sp * rng.uniform(0.18, 0.26)
            phis = np.linspace(math.pi * 0.2, math.pi * 2.15, 14)
            loop = np.column_stack((head_pt[0] + r * np.cos(phis), head_pt[1] + r * 0.85 * np.sin(phis)))
            mid = 0.5 * (attach + head_pt) + np.array([0.04 * sp, 0.20 * sp])
            arm = _eval_quad(loop[-1], mid, attach, n=8)
            draw_calligraphic_polyline(canvas, np.vstack((loop, arm[1:])), color_rgb, base_w * 0.88, style, kind="rest")

        else:  # "quick_tick_hook"
            # Brisk V/7 tick hook.
            tip = head_pt + np.array([0.05 * sp, -0.18 * sp + rng.normal(0, 0.05 * sp)])
            elbow = head_pt + np.array([0.14 * sp, 0.16 * sp])
            tick = np.vstack((tip, elbow, attach))
            draw_calligraphic_polyline(canvas, tick, color_rgb, base_w * 0.98, style, kind="rest")


def draw_wavy_tacet_line(
    canvas: StrokeCanvas,
    x0: float,
    x1: float,
    y_mid_fn: Any,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a horizontal squiggly/wavy TACET line across a full-tacet bar (100% whole-rest GT-invariant)."""
    span = float(x1 - x0)
    if span < sp * 0.8:
        return
    wavelength = sp * float(rng.uniform(1.10, 1.55))
    n_cycles = max(2.0, min(7.0, span / max(wavelength, 1.0)))
    amp = sp * float(rng.uniform(0.24, 0.38))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    n_pts = max(16, int(round(n_cycles * 10)))
    xs = np.linspace(float(x0), float(x1), n_pts, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    # Softly taper amplitude at ends so it starts/ends cleanly inside the bar
    env = np.sin(np.clip(ts, 0.0, 1.0) * math.pi) ** 0.35
    ys = np.array(
        [
            (float(y_mid_fn(xv)) if callable(y_mid_fn) else float(y_mid_fn))
            + amp * float(ev_e) * math.sin(2.0 * math.pi * n_cycles * float(tv) + phase)
            + float(rng.normal(0.0, 0.02 * sp))
            for xv, tv, ev_e in zip(xs, ts, env)
        ],
        dtype=np.float64,
    )
    pts = np.column_stack((xs, ys))
    stroke_scale = float(style.get("stroke_scale", 1.0))
    w = max(1.1, sp * float(rng.uniform(0.135, 0.175)) * stroke_scale)
    local_style = dict(style)
    local_style["taper_start"] = 0.12
    local_style["taper_end"] = 0.14
    draw_calligraphic_polyline(canvas, pts, color_rgb, w, local_style, kind="rest")


def draw_old_reversed_eighth_quarter_rest(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw an old-style reversed-eighth quarter rest (facing right, 18c-19c/classic edition allograph)."""
    # Mirror of an eighth rest: diagonal stem descending down-left + rightward-curving flag & bulb
    slant = float(style.get("slant_deg", 0.0)) + float(rng.normal(0.0, 2.5))
    shear = math.tan(math.radians(float(np.clip(slant, -24.0, 24.0))))
    sx = float(rng.uniform(0.92, 1.12))
    sy = float(rng.uniform(0.92, 1.10))

    def _xform(pts_norm: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_norm, dtype=np.float64) + rng.normal(0.0, 0.04, size=pts_norm.shape)
        x = cx + (p[:, 0] * sx - p[:, 1] * shear) * sp
        y = cy + p[:, 1] * sy * sp
        return np.column_stack((x, y))

    # Main stem descending slightly down-left from top-left to bottom-left
    stem_pts = _xform(np.array([[-0.08, -1.05], [-0.14, 0.05], [-0.26, 1.18]], dtype=np.float64))
    # Rightward flag curving out from top of stem to a small terminal bulb on the right
    flag_ctrl = _xform(
        np.array(
            [
                [-0.08, -1.00],
                [0.26, -1.16],
                [0.58, -0.92],
                [0.44, -0.60],
            ],
            dtype=np.float64,
        )
    )
    flag_pts = _eval_cubic(flag_ctrl[0], flag_ctrl[1], flag_ctrl[2], flag_ctrl[3], n=14)
    base_w = max(0.95, sp * float(style.get("glyph_stroke_ratio", 0.19)) * float(style.get("stroke_scale", 1.0)))
    draw_calligraphic_polyline(canvas, stem_pts, color_rgb, base_w * 1.05, style, kind="rest")
    draw_calligraphic_polyline(canvas, flag_pts, color_rgb, base_w * 0.95, style, kind="rest")
    # Small bulb at the right tip of the reversed flag
    bulb_pt = flag_ctrl[3]
    r_b = max(1.1, sp * float(rng.uniform(0.18, 0.25)))
    draw_filled_blob(canvas, float(bulb_pt[0]), float(bulb_pt[1]), r_b, r_b * 0.92, 15.0, color_rgb, style, hollow=False)


def draw_rest(
    canvas: StrokeCanvas,
    rest_type: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten musical rest onto canvas.

    rest_type in {"whole", "half", "quarter", "eighth", "16th", "32nd"}.
    """
    rt = str(rest_type).strip().lower()
    alias_map = {
        "breve": "breve",
        "double-whole": "breve",
        "1": "whole",
        "semibreve": "whole",
        "2": "half",
        "minim": "half",
        "4": "quarter",
        "crotchet": "quarter",
        "8": "eighth",
        "quaver": "eighth",
        "16": "16th",
        "semiquaver": "16th",
        "32": "32nd",
        "demisemiquaver": "32nd",
        "64": "64th",
        "hemidemisemiquaver": "64th",
        "128": "128th",
    }
    rt = alias_map.get(rt, rt)

    if rt == "breve":
        # Breve (double-whole) rest: crisp 1.0*sp-tall filled bar spanning Space 3 without end-cap overshoot
        w_b = sp * float(rng.uniform(0.46, 0.56))
        half_h = max(1.0, 0.50 * sp - 0.5 * w_b * 0.55)
        pts = np.array([[cx, cy - half_h], [cx, cy + half_h]], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.0
        local_style["taper_end"] = 0.0
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.90)
        draw_calligraphic_polyline(canvas, pts, color_rgb, w_b, local_style, kind="beam")
        return

    if rt in ("whole", "half"):
        bar_arch = style.get("bar_rest_archetype")
        if bar_arch in BAR_REST_ARCHETYPES:
            draw_pause_variant(canvas, rt, cx, cy, sp, color_rgb, style, rng, archetype=str(bar_arch))
            return
        if rt == "half":
            from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

            ss_blend = resolve_scorestroke_blend(style)
            if ss_blend > 0.0 and rng.random() < ss_blend:
                ss_bank = load_scorestroke_bank()
                if ss_bank.available:
                    ss_strokes = ss_bank.sample_glyph_strokes("rest", "half", cx, cy - 0.24 * sp, sp, rng, style=style)
                    if ss_strokes:
                        w_ss = max(1.2, sp * 0.36)
                        for st_pts in ss_strokes:
                            draw_calligraphic_polyline(canvas, st_pts, color_rgb, w_ss, style, kind="rest")
                        return
        if not bool(style.get("use_legacy_rests", False)):
            era_key = _resolve_rest_era_bucket(style)
            pool = _ERA_BAR_REST_POOLS[era_key]
            picked = pool[int(rng.integers(0, len(pool)))]
            draw_pause_variant(canvas, rt, cx, cy, sp, color_rgb, style, rng, archetype=picked)
            return
        # Slightly uneven hand-drawn ink block hanging below (whole) or sitting above (half) the line.
        w = sp * float(rng.uniform(0.92, 1.18))
        h = sp * float(rng.uniform(0.38, 0.52))
        y_center = cy + 0.24 * sp if rt == "whole" else cy - 0.24 * sp
        y_center += float(rng.normal(0.0, 0.04 * sp))
        x_center = cx + float(rng.normal(0.0, 0.04 * sp))
        tilt = float(rng.normal(0.0, 3.5))
        dx = 0.5 * w * math.cos(math.radians(tilt))
        dy = 0.5 * w * math.sin(math.radians(tilt))
        pts = np.array([
            [x_center - dx, y_center - dy],
            [x_center, y_center + float(rng.normal(0.0, 0.04 * sp))],
            [x_center + dx, y_center + dy],
        ], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.04
        local_style["taper_end"] = 0.04
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.78)
        draw_calligraphic_polyline(canvas, pts, color_rgb, h, local_style, kind="beam")
        return

    if rt == "fermata":
        bar_arch = style.get("bar_rest_archetype")
        arch_arg = str(bar_arch) if bar_arch in BAR_REST_ARCHETYPES else None
        draw_pause_variant(canvas, "fermata", cx, cy, sp, color_rgb, style, rng, archetype=arch_arg)
        return

    if rt == "quarter":
        forced = style.get("force_rest_archetype")
        if forced in NEW_QUARTER_REST_ARCHETYPES:
            draw_pause_variant(canvas, "quarter", cx, cy, sp, color_rgb, style, rng, archetype=str(forced))
            return
        if forced in QUARTER_REST_ARCHETYPES:
            arch = str(forced)
        else:
            old_q_prob = float(np.clip(style.get("old_quarter_rest_prob", 0.0) or 0.0, 0.0, 1.0))
            if old_q_prob > 0.0 and float(rng.random()) < old_q_prob:
                draw_old_reversed_eighth_quarter_rest(canvas, cx, cy, sp, color_rgb, style, rng)
                return
            pause_arch = style.get("pause_archetype")
            if pause_arch in NEW_QUARTER_REST_ARCHETYPES:
                draw_pause_variant(canvas, "quarter", cx, cy, sp, color_rgb, style, rng, archetype=str(pause_arch))
                return
            from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

            ss_blend = resolve_scorestroke_blend(style)
            if ss_blend > 0.0 and rng.random() < ss_blend:
                ss_bank = load_scorestroke_bank()
                if ss_bank.available:
                    ss_strokes = ss_bank.sample_glyph_strokes("rest", "quarter", cx, cy, sp, rng, style=style)
                    if ss_strokes:
                        w_ss = max(0.85, sp * float(style.get("glyph_stroke_ratio", 0.19)))
                        for st_pts in ss_strokes:
                            draw_calligraphic_polyline(canvas, st_pts, color_rgb, w_ss, style, kind="rest")
                        return
            use_new = not bool(style.get("use_legacy_rests", False))
            if use_new:
                has_legacy_w = bool(style.get("rest_archetype_weights"))
                new_prob = 0.65 if has_legacy_w else 1.0
                if rng.random() < new_prob:
                    era_key = _resolve_rest_era_bucket(style)
                    pool = list(_ERA_QUARTER_REST_POOLS[era_key])
                    if float(style.get("tremor_px", 0.25)) >= 0.90:
                        pool.append("arthritis_tremor_zig")
                    picked = pool[int(rng.integers(0, len(pool)))]
                    draw_pause_variant(canvas, "quarter", cx, cy, sp, color_rgb, style, rng, archetype=picked)
                    return
            arch = _choose_weighted(QUARTER_REST_ARCHETYPES, style.get("rest_archetype_weights"), rng)
        _draw_quarter_rest_archetype(canvas, arch, cx, cy, sp, color_rgb, style, rng)
        return

    if rt in ("eighth", "16th", "32nd", "64th", "128th"):
        flagged_arch = style.get("flagged_rest_archetype")
        if flagged_arch in FLAGGED_REST_ARCHETYPES:
            draw_pause_variant(canvas, rt, cx, cy, sp, color_rgb, style, rng, archetype=str(flagged_arch))
            return
        if rt == "eighth":
            from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

            ss_blend = resolve_scorestroke_blend(style)
            if ss_blend > 0.0 and rng.random() < ss_blend:
                ss_bank = load_scorestroke_bank()
                if ss_bank.available:
                    ss_strokes = ss_bank.sample_glyph_strokes("rest", "eighth", cx, cy, sp, rng, style=style)
                    if ss_strokes:
                        w_ss = max(0.85, sp * float(style.get("glyph_stroke_ratio", 0.19)))
                        for st_pts in ss_strokes:
                            draw_calligraphic_polyline(canvas, st_pts, color_rgb, w_ss, style, kind="rest")
                        return
        if not bool(style.get("use_legacy_rests", False)):
            era_key = _resolve_rest_era_bucket(style)
            pool = _ERA_FLAGGED_REST_POOLS[era_key]
            picked = pool[int(rng.integers(0, len(pool)))]
            draw_pause_variant(canvas, rt, cx, cy, sp, color_rgb, style, rng, archetype=picked)
            return
        n_hooks = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}[rt]
        _draw_flagged_rest(canvas, n_hooks, cx, cy, sp, color_rgb, style, rng)
        return

    # Fallback: draw quarter rest if unknown string.
    arch = _choose_weighted(QUARTER_REST_ARCHETYPES, style.get("rest_archetype_weights"), rng)
    _draw_quarter_rest_archetype(canvas, arch, cx, cy, sp, color_rgb, style, rng)


def _get_style_min_ratio(style: dict) -> float:
    for k in ("nib_min_ratio", "min_width_ratio", "min_ratio"):
        if k in style:
            return float(style[k])
    return 0.35


# ---------------------------------------------------------------------------
# Noteheads
# ---------------------------------------------------------------------------

_DEFAULT_NOTEHEAD_WEIGHTS: Tuple[float, ...] = (
    0.20,  # oval
    0.09,  # slash
    0.09,  # teardrop
    0.08,  # compact
    0.06,  # heavy_wedge
    0.06,  # hollow_diamond
    0.05,  # slim_oval
    0.04,  # needle_slash
    0.04,  # hairline_dash
    0.03,  # vertical_tick
    0.03,  # pinprick_dot
    0.04,  # slim_diamond
    0.03,  # boomerang_hook
    0.04,  # open_loop
    0.03,  # zigzag_fill
    0.03,  # broad_nib_lozenge
    0.03,  # ink_blot
    0.03,  # chevron_wedge
)


def _rot_pts(pts_local: np.ndarray, nx: float, ny: float, rad: float) -> np.ndarray:
    """Rotate local (N, 2) points by ``rad`` radians and translate to ``(nx, ny)``."""
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    return np.column_stack((
        nx + pts_local[:, 0] * cos_a - pts_local[:, 1] * sin_a,
        ny + pts_local[:, 0] * sin_a + pts_local[:, 1] * cos_a,
    ))


def _notehead_aspect_scales(aspect: float) -> Tuple[float, float, float]:
    """Map ``notehead_aspect`` in [0.25, 2.20] to ``(rx_mult, ry_mult, stroke_mult)``.

    Values < 1.0 thin the notehead (needle-slim at < 0.55); values > 1.0 stretch it wide.
    At 1.0 returns (1.0, 1.0, 1.0).
    """
    a = float(np.clip(aspect, 0.25, 2.20))
    if a < 1.0:
        rx_mult = 1.0 + 0.16 * (1.0 - a)
        ry_mult = a
        stroke_mult = max(0.35, a ** 0.72)
    else:
        rx_mult = 1.0 + 0.70 * (a - 1.0)
        ry_mult = 1.0 / (1.0 + 0.16 * (a - 1.0))
        stroke_mult = 1.0 + 0.18 * (a - 1.0)
    return rx_mult, ry_mult, stroke_mult


def _draw_blob_with_fill_density(
    canvas: StrokeCanvas,
    nx: float,
    ny: float,
    rx: float,
    ry: float,
    angle_deg: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    fill_density: float,
    sp: float,
    arch: str = "oval",
) -> None:
    """Draw a filled blob notehead modulated by ``notehead_fill_density``."""
    fd = float(np.clip(fill_density, 0.25, 1.50))
    if fd < 0.72:
        # Hurried sparse fill: crisp calligraphic outline + quick diagonal scribble stroke(s).
        local_style = dict(style)
        local_style["hollow_stroke_ratio"] = max(0.24, 0.34 * (0.65 + 0.5 * fd))
        gap = float(rng.uniform(0.05, 0.18)) if rng.random() < 0.45 else 0.0
        draw_filled_blob(canvas, nx, ny, rx, ry, angle_deg, color_rgb, local_style, hollow=True, open_gap=gap)
        rad = math.radians(angle_deg)
        n_strokes = 1 if fd < 0.50 else 2
        stroke_w = max(0.75, min(rx, ry) * (0.45 + 0.55 * fd))
        for k in range(n_strokes):
            off = (k - 0.5 * (n_strokes - 1)) * ry * 0.52
            seg = np.array(
                [[-rx * 0.68, off + ry * 0.12], [rx * 0.68, off - ry * 0.12]],
                dtype=np.float64,
            )
            seg += rng.normal(0.0, 0.03 * sp, size=seg.shape)
            draw_calligraphic_polyline(
                canvas,
                _rot_pts(seg, nx, ny, rad),
                color_rgb,
                stroke_w,
                local_style,
                kind="notehead_scribble",
            )
        return

    local_style = dict(style)
    in_dense_chord = bool(style.get("_in_dense_chord", False))
    has_note_alpha = style.get("note_ink_alpha") is not None
    base_op = (
        float(style["note_ink_alpha"])
        if has_note_alpha
        else float(style.get("stroke_opacity", style.get("opacity", 0.92)))
    )
    min_op = 0.05 if has_note_alpha else 0.25
    eff_op = float(np.clip(base_op * (0.82 + 0.18 * fd), min_op, 1.0))
    local_style["stroke_opacity"] = eff_op
    if has_note_alpha:
        local_style["note_ink_alpha"] = eff_op
    if in_dense_chord:
        local_style["ink_feather"] = min(float(style.get("ink_feather", 0.0)), 0.10)
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), max(0.35, min(rx, ry) * 0.14))

    # Pen-gesture filled noteheads: stochastically (35-55% modulated by hurry/implement) draw
    # filled oval/compact/teardrop heads as a true calligraphic 1.25-turn tight ink spiral
    # or 2-stroke nib-dab + short entry/exit flick (centroid within +-0.025*sp, area >= 85%).
    if arch in ("oval", "compact", "teardrop") and min(rx, ry) >= 2.2:
        if "pen_gesture_notehead_prob" in style:
            gesture_prob = float(np.clip(style["pen_gesture_notehead_prob"], 0.0, 1.0))
        else:
            wob = float(style.get("wobble_px", 0.7))
            sj = float(style.get("spacing_jitter", 0.15))
            hurry = float(np.clip((wob - 0.5) * 0.12 + (sj - 0.10) * 0.35, 0.0, 1.0))
            name_l = str(style.get("name", "")).lower()
            impl_l = str(style.get("implement", style.get("pen_type", ""))).lower()
            impl_shift = -0.05 if ("marker" in name_l or "marker" in impl_l or "felt" in impl_l) else 0.03
            gesture_prob = float(np.clip(0.38 + 0.14 * hurry + impl_shift, 0.35, 0.55))

        if rng.random() < gesture_prob:
            rad = math.radians(angle_deg)
            g_style = dict(local_style)
            g_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), min(rx, ry) * 0.18)
            g_style["tremor_px"] = min(float(style.get("tremor_px", 0.25)), min(rx, ry) * 0.10)
            g_style["taper_start"] = 0.06
            g_style["taper_end"] = 0.08
            g_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.72)
            # Keep ink_dropout modest on filled gesture heads so interior stays solidly filled
            g_style["ink_dropout"] = min(float(style.get("ink_dropout", 0.05)), 0.10)
            fd_w = 0.92 + 0.14 * min(fd, 1.35)
            gesture_mode = str(style.get("pen_gesture_mode", ""))
            use_spiral = (gesture_mode == "spiral") or (gesture_mode != "dab" and rng.random() < 0.50)

            if use_spiral:
                # 1.25-turn tight inward calligraphic ink spiral (solidly fills >= 85% of oval area).
                n_pts = 26
                start_phi = float(rng.uniform(0.0, 2.0 * math.pi))
                phis = np.linspace(start_phi, start_phi + 1.25 * 2.0 * math.pi, n_pts)
                shrink = np.linspace(0.76, 0.05, n_pts)
                spiral_local = np.column_stack((rx * shrink * np.cos(phis), ry * shrink * np.sin(phis)))
                # Re-center spiral around (0, 0) so pitch centroid stays strictly within +-0.025*sp.
                spiral_local -= np.mean(spiral_local, axis=0, keepdims=True)
                stroke_w = max(1.3, min(rx, ry) * 1.24 * fd_w)
                draw_calligraphic_polyline(
                    canvas,
                    _rot_pts(spiral_local, nx, ny, rad),
                    color_rgb,
                    stroke_w,
                    g_style,
                    kind="notehead",
                )
            else:
                # 2-stroke broad nib-dab symmetric around centroid (solidly fills >= 85% of oval area).
                off_y = ry * 0.30
                seg1 = np.array([[-rx * 0.66, -off_y], [rx * 0.66, -off_y * 0.35]], dtype=np.float64)
                seg2 = np.array([[-rx * 0.66, off_y * 0.35], [rx * 0.66, off_y]], dtype=np.float64)
                stroke_w = max(1.3, ry * 1.34 * fd_w)
                draw_calligraphic_polyline(
                    canvas, _rot_pts(seg1, nx, ny, rad), color_rgb, stroke_w, g_style, kind="notehead"
                )
                draw_calligraphic_polyline(
                    canvas, _rot_pts(seg2, nx, ny, rad), color_rgb, stroke_w * 0.96, g_style, kind="notehead"
                )

            # Optional short tapered entry/exit flick (subtle, keeps centroid within +-0.025*sp).
            if rng.random() < 0.45:
                sign_f = 1.0 if rng.random() < 0.5 else -1.0
                flick_len = rx * float(rng.uniform(0.16, 0.28))
                flick_local = np.array(
                    [[sign_f * rx * 0.68, -sign_f * ry * 0.06], [sign_f * (rx * 0.68 + flick_len), -sign_f * ry * 0.16]],
                    dtype=np.float64,
                )
                f_style = dict(g_style)
                f_style["taper_start"] = 0.05
                f_style["taper_end"] = 0.45
                draw_calligraphic_polyline(
                    canvas,
                    _rot_pts(flick_local, nx, ny, rad),
                    color_rgb,
                    max(0.60, min(rx, ry) * 0.32),
                    f_style,
                    kind="notehead_flick",
                )
            return

    if style.get("_motor_physics_active"):
        local_style["_motor_fill_density"] = fd
    draw_filled_blob(canvas, nx, ny, rx, ry, angle_deg, color_rgb, local_style, hollow=False, sp=sp, arch=arch)

    nib_aniso = float(np.clip(style.get("nib_anisotropy", 0.0), 0.0, 1.0))
    if nib_aniso >= 0.25 and fd >= 0.72:
        # Organic broad-edge quill-dab landing stroke along the nib angle.
        nib_rad = math.radians(float(style.get("nib_angle_deg", 35.0)))
        dab_len = min(rx, ry) * (0.45 + 0.30 * nib_aniso)
        dab_seg = np.array(
            [[-dab_len, 0.0], [dab_len, 0.0]],
            dtype=np.float64,
        )
        dab_style = dict(local_style)
        dab_style["taper_start"] = 0.08
        dab_style["taper_end"] = 0.12
        dab_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.45)
        draw_calligraphic_polyline(
            canvas,
            _rot_pts(dab_seg, nx, ny, -nib_rad),
            color_rgb,
            max(0.85, min(rx, ry) * (0.72 + 0.25 * nib_aniso)),
            dab_style,
            kind="notehead_quill_dab",
        )

    if fd > 1.12 and not in_dense_chord:
        # Heavy/saturated ink pass across the body of the notehead.
        rad = math.radians(angle_deg)
        extra_scale = min(1.12, 0.85 + 0.18 * (fd - 1.0))
        seg = np.array([[-rx * 0.65, 0.0], [rx * 0.65, 0.0]], dtype=np.float64)
        draw_calligraphic_polyline(
            canvas,
            _rot_pts(seg, nx, ny, rad),
            color_rgb,
            max(1.0, ry * 1.15 * extra_scale),
            local_style,
            kind="notehead_dense",
        )


def measure_hollow_counter_contrast(
    buf: np.ndarray,
    nx: float,
    ny: float,
    rx: float,
    ry: float,
    angle_deg: float = 0.0,
) -> float:
    """Measure post-raster inner counter opening contrast of a hollow notehead in [0, 1]."""
    h, w = buf.shape[:2]
    rad = max(2, int(math.ceil(max(rx, ry) * 1.7)) + 3)
    x0 = max(0, int(math.floor(nx)) - rad)
    x1 = min(w, int(math.ceil(nx)) + rad + 1)
    y0 = max(0, int(math.floor(ny)) - rad)
    y1 = min(h, int(math.ceil(ny)) + rad + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return 1.0
    patch = buf[y0:y1, x0:x1]
    lum = (
        0.299 * patch[:, :, 0].astype(np.float64)
        + 0.587 * patch[:, :, 1].astype(np.float64)
        + 0.114 * patch[:, :, 2].astype(np.float64)
    )
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx.astype(np.float64) - float(nx)
    dy = yy.astype(np.float64) - float(ny)
    th = math.radians(float(angle_deg))
    ct, st = math.cos(-th), math.sin(-th)
    xr = dx * ct - dy * st
    yr = dx * st + dy * ct
    rx_s = max(float(rx), 1.5)
    ry_s = max(float(ry), 1.5)
    r2 = (xr / rx_s) ** 2 + (yr / ry_s) ** 2

    core_mask = r2 <= 0.30
    if not np.any(core_mask):
        cy_i = int(np.clip(round(ny) - y0, 0, lum.shape[0] - 1))
        cx_i = int(np.clip(round(nx) - x0, 0, lum.shape[1] - 1))
        core_mask = np.zeros_like(r2, dtype=bool)
        core_mask[cy_i, cx_i] = True
    rim_mask = (r2 >= 0.48) & (r2 <= 1.38)
    if not np.any(rim_mask):
        rim_mask = ~core_mask
    bg_mask = r2 >= 1.55

    core_vals = lum[core_mask]
    core_lum = float(np.percentile(core_vals, 75.0))
    rim_lum = float(np.percentile(lum[rim_mask], 15.0))
    bg_lum = float(np.percentile(lum[bg_mask], 90.0)) if np.any(bg_mask) else float(np.max(lum))
    denom = max(bg_lum - rim_lum, 1e-4)
    rel = float(np.clip((core_lum - rim_lum) / denom, 0.0, 1.0))
    abs_delta = float(np.clip(core_lum - rim_lum, 0.0, 1.0))
    return float(min(rel, abs_delta) if denom >= 0.25 else rel)


def _enforce_hollow_counter_contrast(
    canvas: StrokeCanvas,
    nx: float,
    ny: float,
    rx: float,
    ry: float,
    angle_deg: float,
    min_contrast: float = 0.22,
) -> float:
    """Guarantee post-raster hollow-notehead inner counter opening >= 18% (G7 [P0-Renderer CI])."""
    buf = getattr(canvas, "buf", None)
    if buf is None or buf.ndim != 3:
        return 1.0
    cur = measure_hollow_counter_contrast(buf, nx, ny, rx, ry, angle_deg)
    if cur >= min_contrast:
        return cur
    h, w = buf.shape[:2]
    rad = max(2, int(math.ceil(max(rx, ry) * 1.7)) + 3)
    x0 = max(0, int(math.floor(nx)) - rad)
    x1 = min(w, int(math.ceil(nx)) + rad + 1)
    y0 = max(0, int(math.floor(ny)) - rad)
    y1 = min(h, int(math.ceil(ny)) + rad + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return cur
    patch = buf[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx.astype(np.float64) - float(nx)
    dy = yy.astype(np.float64) - float(ny)
    th = math.radians(float(angle_deg))
    ct, st = math.cos(-th), math.sin(-th)
    xr = dx * ct - dy * st
    yr = dx * st + dy * ct
    rx_s = max(float(rx), 1.8)
    ry_s = max(float(ry), 1.8)
    r2 = (xr / rx_s) ** 2 + (yr / ry_s) ** 2
    bg_mask = r2 >= 1.55
    if np.any(bg_mask):
        paper_rgb = np.percentile(patch[bg_mask], 88.0, axis=0).astype(np.float32)
    else:
        paper_rgb = np.array([0.96, 0.95, 0.92], dtype=np.float32)
    # Soft elliptical inner counter restoration (preserves outer calligraphic rim)
    alpha = np.clip((0.36 - r2) / 0.22, 0.0, 1.0).astype(np.float32) * np.float32(0.92)
    if float(np.max(alpha)) < 0.5:
        cy_i = int(np.clip(round(ny) - y0, 0, alpha.shape[0] - 1))
        cx_i = int(np.clip(round(nx) - x0, 0, alpha.shape[1] - 1))
        alpha[cy_i, cx_i] = np.float32(0.92)
    patch[:] = patch * (np.float32(1.0) - alpha[:, :, None]) + paper_rgb[None, None, :] * alpha[:, :, None]
    np.clip(patch, 0.0, 1.0, out=patch)
    return measure_hollow_counter_contrast(buf, nx, ny, rx, ry, angle_deg)


def draw_notehead(
    canvas: StrokeCanvas,
    duration_kind: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    notehead_shape: Optional[str] = None,
    scorestroke_override: Optional[bool] = None,
) -> None:
    """Draw a handwritten notehead ('filled', 'half', or 'whole', plus 'x'/'circle-x' percussion heads).

    Supports all 18 morphological archetypes in ``NOTEHEAD_ARCHETYPES``,
    ``notehead_aspect`` in [0.25, 2.20], ``notehead_fill_density`` in [0.25, 1.50],
    and explicit percussion notehead shapes ('x'/'nh-x', 'circle-x'/'nh-circle-x').
    """
    raw_dk = str(duration_kind).strip().lower()
    dk = raw_dk
    is_breve = dk in ("breve", "double-whole", "double_whole")
    if dk in ("quarter", "eighth", "16th", "32nd", "64th", "128th", "black", "solid"):
        dk = "filled"
    elif dk in ("minim", "2"):
        dk = "half"
    elif dk in ("semibreve", "1", "breve", "double-whole", "double_whole"):
        dk = "whole"

    if is_breve and not str(notehead_shape or style.get("notehead_shape") or "").strip():
        # Breve (double-whole): supports "double_bar_oval" (default), "single_bar_oval", "box_rect"
        breve_st = str(style.get("breve_style") or "double_bar_oval").strip().lower()
        if breve_st == "box_rect":
            size_b = float(rng.uniform(0.94, 1.06)) * float(style.get("notehead_scale", 1.0))
            rx_b = sp * 0.72 * size_b
            ry_b = sp * 0.44 * size_b
            ext_y = sp * 0.62 * size_b
            top_bar = np.array([[cx - rx_b, cy - ry_b], [cx + rx_b, cy - ry_b]], dtype=np.float64)
            bot_bar = np.array([[cx - rx_b, cy + ry_b], [cx + rx_b, cy + ry_b]], dtype=np.float64)
            left_bar = np.array([[cx - rx_b, cy - ext_y], [cx - rx_b, cy + ext_y]], dtype=np.float64)
            right_bar = np.array([[cx + rx_b, cy - ext_y], [cx + rx_b, cy + ext_y]], dtype=np.float64)
            local_b = dict(style)
            local_b["taper_start"] = 0.02
            local_b["taper_end"] = 0.02
            draw_calligraphic_polyline(canvas, top_bar, color_rgb, max(1.3, sp * 0.22 * size_b), local_b, kind="hollow_notehead")
            draw_calligraphic_polyline(canvas, bot_bar, color_rgb, max(1.3, sp * 0.22 * size_b), local_b, kind="hollow_notehead")
            draw_calligraphic_polyline(canvas, left_bar, color_rgb, max(0.9, sp * 0.14 * size_b), local_b, kind="stem")
            draw_calligraphic_polyline(canvas, right_bar, color_rgb, max(0.9, sp * 0.14 * size_b), local_b, kind="stem")
            _enforce_hollow_counter_contrast(canvas, cx, cy, rx_b * 0.78, ry_b * 0.72, 0.0)
            return
        draw_notehead(canvas, "whole", cx, cy, sp, color_rgb, style, rng, notehead_shape=None)
        if breve_st == "single_bar_oval":
            bar_w = max(1.0, sp * 0.16)
            bar_hh = sp * 0.68
            for side in (-1.0, 1.0):
                bx = cx + side * sp * 0.80
                pts = np.array([[bx, cy - bar_hh], [bx, cy + bar_hh]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, pts, color_rgb, bar_w, style, kind="stem")
        else:
            bar_w = max(0.9, sp * 0.14)
            bar_hh = sp * 0.62
            for side in (-1.0, 1.0):
                for bx_off in (0.76, 0.96):
                    bx = cx + side * sp * bx_off
                    pts = np.array([[bx, cy - bar_hh], [bx, cy + bar_hh]], dtype=np.float64)
                    draw_calligraphic_polyline(canvas, pts, color_rgb, bar_w, style, kind="stem")
        return

    nh_shape_norm = str(notehead_shape or style.get("notehead_shape") or "").strip().lower()
    if nh_shape_norm in ("x", "nh-x", "cross", "circle-x", "nh-circle-x", "circled-x"):
        size_j_x = float(rng.uniform(0.92, 1.08)) * float(style.get("notehead_scale", 1.0))
        x_asp = float(np.clip(style.get("x_head_aspect", 1.0) or 1.0, 0.65, 1.35))
        ox_x = float(rng.normal(0.0, 0.025 * sp))
        oy_x = float(np.clip(rng.normal(0.0, 0.020 * sp), -0.025 * sp, 0.025 * sp))
        nx_x, ny_x = cx + ox_x, cy + oy_x
        rx_x = sp * 0.54 * size_j_x * x_asp
        ry_x = sp * 0.46 * size_j_x
        lw_x = max(1.0, sp * 0.19 * size_j_x)
        diag1 = np.array(
            [[nx_x - rx_x, ny_x - ry_x], [nx_x, ny_x], [nx_x + rx_x, ny_x + ry_x]],
            dtype=np.float64,
        ) + rng.normal(0.0, sp * 0.025, size=(3, 2))
        diag2 = np.array(
            [[nx_x - rx_x, ny_x + ry_x], [nx_x, ny_x], [nx_x + rx_x, ny_x - ry_x]],
            dtype=np.float64,
        ) + rng.normal(0.0, sp * 0.025, size=(3, 2))
        draw_calligraphic_polyline(canvas, diag1, color_rgb, lw_x, style, kind="notehead_x")
        draw_calligraphic_polyline(canvas, diag2, color_rgb, lw_x, style, kind="notehead_x")
        if nh_shape_norm in ("circle-x", "nh-circle-x", "circled-x"):
            th = np.linspace(0.0, 2.0 * math.pi, 22)
            rx_c = max(sp * 0.68 * size_j_x * (0.5 + 0.5 * x_asp), rx_x * 1.22)
            ry_c = sp * 0.58 * size_j_x
            circ = np.column_stack((nx_x + rx_c * np.cos(th), ny_x + ry_c * np.sin(th)))
            circ += rng.normal(0.0, sp * 0.02, size=circ.shape)
            draw_calligraphic_polyline(
                canvas, circ, color_rgb, max(0.85, sp * 0.15 * size_j_x), style, kind="hollow_notehead"
            )
        return

    if nh_shape_norm in ("slash", "nh-slash"):
        # Bold diagonal rhythmic slash (~1.0-1.2 sp wide, ~1.7-1.8 sp tall):
        # supports slash_style in {"parallelogram" (default), "single_chisel", "thin_hollow"}.
        slash_st = str(style.get("slash_style") or "parallelogram").strip().lower()
        size_s = float(rng.uniform(0.94, 1.08)) * float(style.get("notehead_scale", 1.0))
        nx_s = cx + float(rng.normal(0.0, 0.025 * sp))
        ny_s = cy + float(np.clip(rng.normal(0.0, 0.020 * sp), -0.025 * sp, 0.025 * sp))
        h_half = sp * 0.88 * size_s
        ang_rad = math.radians(float(rng.normal(60.0, 2.5)))
        dx_slant = h_half / max(0.6, math.tan(ang_rad))
        local_s = dict(style)
        local_s["taper_start"] = 0.03
        local_s["taper_end"] = 0.03
        local_s["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.90)

        if slash_st == "single_chisel":
            local_s["taper_start"] = 0.0
            local_s["taper_end"] = 0.0
            if dk in ("half", "whole"):
                # Open twin-edge chisel rails with bold horizontal caps
                w_ch = sp * 0.34 * size_s
                r1 = np.array([[nx_s - w_ch - dx_slant, ny_s + h_half], [nx_s - w_ch + dx_slant, ny_s - h_half]], dtype=np.float64)
                r2 = np.array([[nx_s + w_ch - dx_slant, ny_s + h_half], [nx_s + w_ch + dx_slant, ny_s - h_half]], dtype=np.float64)
                top_c = np.array([r1[1], r2[1]], dtype=np.float64)
                bot_c = np.array([r1[0], r2[0]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, r1, color_rgb, max(1.2, sp * 0.22 * size_s), local_s, kind="hollow_notehead")
                draw_calligraphic_polyline(canvas, r2, color_rgb, max(1.2, sp * 0.22 * size_s), local_s, kind="hollow_notehead")
                draw_calligraphic_polyline(canvas, top_c, color_rgb, max(1.4, sp * 0.26 * size_s), local_s, kind="hollow_notehead")
                draw_calligraphic_polyline(canvas, bot_c, color_rgb, max(1.4, sp * 0.26 * size_s), local_s, kind="hollow_notehead")
                _enforce_hollow_counter_contrast(canvas, nx_s, ny_s, max(w_ch * 0.70, sp * 0.22), max(h_half * 0.55, sp * 0.34), 0.0)
            else:
                chisel_w = max(2.0, sp * 0.58 * size_s)
                stroke = np.array(
                    [[nx_s - dx_slant, ny_s + h_half], [nx_s + dx_slant, ny_s - h_half]],
                    dtype=np.float64,
                ) + rng.normal(0.0, sp * 0.018, size=(2, 2))
                draw_calligraphic_polyline(canvas, stroke, color_rgb, chisel_w, local_s, kind="notehead_slash")
            return

        if slash_st == "thin_hollow":
            w_bar = sp * 0.28 * size_s
            verts = np.array(
                [
                    [-w_bar + dx_slant, -h_half],
                    [w_bar + dx_slant, -h_half],
                    [w_bar - dx_slant, h_half],
                    [-w_bar - dx_slant, h_half],
                    [-w_bar + dx_slant, -h_half],
                ],
                dtype=np.float64,
            )
            verts += rng.normal(0.0, sp * 0.018, size=verts.shape)
            verts[:, 0] += nx_s
            verts[:, 1] += ny_s
            draw_calligraphic_polyline(
                canvas, verts, color_rgb, max(1.0, sp * 0.16 * size_s), local_s, kind="hollow_notehead"
            )
            _enforce_hollow_counter_contrast(canvas, nx_s, ny_s, max(w_bar * 0.65, sp * 0.18), max(h_half * 0.52, sp * 0.32), 0.0)
            return

        w_bar = sp * (0.42 if dk in ("half", "whole") else 0.36) * size_s
        verts = np.array(
            [
                [-w_bar + dx_slant, -h_half],
                [w_bar + dx_slant, -h_half],
                [w_bar - dx_slant, h_half],
                [-w_bar - dx_slant, h_half],
                [-w_bar + dx_slant, -h_half],
            ],
            dtype=np.float64,
        )
        verts += rng.normal(0.0, sp * 0.02, size=verts.shape)
        verts[:, 0] += nx_s
        verts[:, 1] += ny_s
        if dk in ("half", "whole"):
            draw_calligraphic_polyline(
                canvas, verts, color_rgb, max(1.3, sp * 0.24 * size_s), local_s, kind="hollow_notehead"
            )
            # Bold top & bottom horizontal bars so hollow slash reads clearly at a glance
            top_cap = np.array([verts[0], verts[1]], dtype=np.float64)
            bot_cap = np.array([verts[2], verts[3]], dtype=np.float64)
            draw_calligraphic_polyline(
                canvas, top_cap, color_rgb, max(1.5, sp * 0.28 * size_s), local_s, kind="hollow_notehead"
            )
            draw_calligraphic_polyline(
                canvas, bot_cap, color_rgb, max(1.5, sp * 0.28 * size_s), local_s, kind="hollow_notehead"
            )
            _enforce_hollow_counter_contrast(canvas, nx_s, ny_s, max(w_bar * 0.75, sp * 0.26), max(h_half * 0.55, sp * 0.36), 0.0)
        else:
            # 3 overlapping parallel diagonal fill passes + perimeter so the slash is unmistakably bold
            fill_w = max(1.6, sp * 0.44 * size_s)
            for frac in (-0.52, 0.0, 0.52):
                ox = frac * w_bar
                stroke = np.array(
                    [[nx_s + ox - dx_slant, ny_s + h_half * 0.94], [nx_s + ox + dx_slant, ny_s - h_half * 0.94]],
                    dtype=np.float64,
                )
                draw_calligraphic_polyline(
                    canvas, stroke, color_rgb, fill_w, local_s, kind="notehead_slash"
                )
            draw_calligraphic_polyline(
                canvas, verts, color_rgb, max(1.1, sp * 0.20 * size_s), local_s, kind="notehead_slash"
            )
        return

    if nh_shape_norm in ("diamond", "nh-diamond"):
        # Explicit 4-vertex rotated diamond (hollow for half/whole/harmonic, filled for quarter/shorter).
        size_d = float(rng.uniform(0.90, 1.10)) * float(style.get("notehead_scale", 1.0))
        nx_d = cx + float(rng.normal(0.0, 0.025 * sp))
        ny_d = cy + float(np.clip(rng.normal(0.0, 0.020 * sp), -0.025 * sp, 0.025 * sp))
        is_hollow_d = dk in ("half", "whole")
        rx_d = sp * (0.66 if is_hollow_d else 0.58) * size_d
        ry_d = sp * (0.48 if is_hollow_d else 0.44) * size_d
        if style.get("diamond_angle_deg") is not None:
            d_ang = float(np.clip(float(style["diamond_angle_deg"]), -20.0, 5.0))
            rad_d = math.radians(float(rng.normal(d_ang, 1.8)))
        else:
            rad_d = math.radians(float(rng.normal(-14.0, 4.5)))
        verts_d = np.array([[rx_d, 0.0], [0.0, -ry_d], [-rx_d, 0.0], [0.0, ry_d], [rx_d, 0.0]], dtype=np.float64)
        verts_d += rng.normal(0.0, sp * 0.025, size=verts_d.shape)
        pts_d = _rot_pts(verts_d, nx_d, ny_d, rad_d)
        draw_calligraphic_polyline(
            canvas,
            pts_d,
            color_rgb,
            max(0.85, sp * (0.19 if is_hollow_d else 0.21) * size_d),
            style,
            kind="hollow_notehead" if is_hollow_d else "notehead_diamond",
        )
        if not is_hollow_d:
            fill1 = _rot_pts(np.array([[-rx_d * 0.56, 0.0], [rx_d * 0.56, 0.0]], dtype=np.float64), nx_d, ny_d, rad_d)
            fill2 = _rot_pts(np.array([[0.0, -ry_d * 0.52], [0.0, ry_d * 0.52]], dtype=np.float64), nx_d, ny_d, rad_d)
            draw_calligraphic_polyline(
                canvas, fill1, color_rgb, max(1.0, sp * 0.36 * size_d), style, kind="notehead_diamond"
            )
            draw_calligraphic_polyline(
                canvas, fill2, color_rgb, max(0.9, sp * 0.30 * size_d), style, kind="notehead_diamond"
            )
        else:
            _enforce_hollow_counter_contrast(canvas, nx_d, ny_d, rx_d, ry_d, math.degrees(rad_d))
        return

    if nh_shape_norm in ("triangle", "nh-triangle"):
        size_t = float(rng.uniform(0.90, 1.10)) * float(style.get("notehead_scale", 1.0))
        nx_t = cx + float(rng.normal(0.0, 0.025 * sp))
        ny_t = cy + float(np.clip(rng.normal(0.0, 0.020 * sp), -0.025 * sp, 0.025 * sp))
        is_hollow_t = dk in ("half", "whole")
        rx_t = sp * 0.56 * size_t
        ry_t = sp * 0.48 * size_t
        verts_t = np.array(
            [[0.0, -ry_t], [rx_t, ry_t * 0.85], [-rx_t, ry_t * 0.85], [0.0, -ry_t]],
            dtype=np.float64,
        )
        verts_t += rng.normal(0.0, sp * 0.025, size=verts_t.shape)
        verts_t[:, 0] += nx_t
        verts_t[:, 1] += ny_t
        draw_calligraphic_polyline(
            canvas,
            verts_t,
            color_rgb,
            max(0.85, sp * 0.19 * size_t),
            style,
            kind="hollow_notehead" if is_hollow_t else "notehead_triangle",
        )
        if not is_hollow_t:
            bar1 = np.array([[nx_t - rx_t * 0.50, ny_t + ry_t * 0.36], [nx_t + rx_t * 0.50, ny_t + ry_t * 0.36]], dtype=np.float64)
            bar2 = np.array([[nx_t - rx_t * 0.24, ny_t - ry_t * 0.14], [nx_t + rx_t * 0.24, ny_t - ry_t * 0.14]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, bar1, color_rgb, max(1.0, sp * 0.34 * size_t), style, kind="notehead_triangle")
            draw_calligraphic_polyline(canvas, bar2, color_rgb, max(0.9, sp * 0.28 * size_t), style, kind="notehead_triangle")
        else:
            _enforce_hollow_counter_contrast(canvas, nx_t, ny_t + ry_t * 0.18, rx_t * 0.72, ry_t * 0.62, 0.0)
        return

    if nh_shape_norm in ("square", "nh-square"):
        size_q = float(rng.uniform(0.90, 1.10)) * float(style.get("notehead_scale", 1.0))
        nx_q = cx + float(rng.normal(0.0, 0.025 * sp))
        ny_q = cy + float(np.clip(rng.normal(0.0, 0.020 * sp), -0.025 * sp, 0.025 * sp))
        is_hollow_q = dk in ("half", "whole")
        rx_q = sp * 0.52 * size_q
        ry_q = sp * 0.44 * size_q
        verts_q = np.array(
            [[-rx_q, -ry_q], [rx_q, -ry_q], [rx_q, ry_q], [-rx_q, ry_q], [-rx_q, -ry_q]],
            dtype=np.float64,
        )
        verts_q += rng.normal(0.0, sp * 0.025, size=verts_q.shape)
        verts_q[:, 0] += nx_q
        verts_q[:, 1] += ny_q
        draw_calligraphic_polyline(
            canvas,
            verts_q,
            color_rgb,
            max(0.85, sp * 0.19 * size_q),
            style,
            kind="hollow_notehead" if is_hollow_q else "notehead_square",
        )
        if not is_hollow_q:
            mid_fill = np.array([[nx_q - rx_q * 0.65, ny_q], [nx_q + rx_q * 0.65, ny_q]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, mid_fill, color_rgb, max(1.1, sp * 0.56 * size_q), style, kind="notehead_square")
        else:
            _enforce_hollow_counter_contrast(canvas, nx_q, ny_q, rx_q, ry_q, 0.0)
        return

    forced = style.get("notehead_archetype")
    if forced in NOTEHEAD_ARCHETYPES:
        arch = str(forced)
    else:
        arch = _choose_weighted(
            NOTEHEAD_ARCHETYPES,
            style.get("notehead_archetype_weights"),
            rng,
            default_weights=_DEFAULT_NOTEHEAD_WEIGHTS,
        )

    # Intra-page coherent allograph mixing (0.04-0.10 default, +0.05 on 16th/32nd runs capped at 0.15;
    # 0.0 if exact_archetype=True). Explicit style["allograph_mix_prob"] overrides for callers/tests.
    _is_tab_nh = bool(style.get("is_tablet_stylus", False))
    if not bool(style.get("exact_archetype", False)):
        is_fast_run = raw_dk in ("16th", "32nd", "16", "32", "semiquaver", "demisemiquaver") or bool(
            style.get("_in_fast_run", False)
        )
        if "allograph_mix_prob" in style:
            base_mix = float(np.clip(style["allograph_mix_prob"], 0.0, 1.0))
            mix_prob = float(np.clip(base_mix + (0.15 if is_fast_run else 0.0), 0.0, 0.75))
        else:
            wob = float(style.get("wobble_px", 0.7))
            base_mix = float(np.clip(0.04 + 0.04 * wob, 0.04, 0.10))
            if _is_tab_nh:
                base_mix = min(base_mix, 0.04)
            mix_prob = float(np.clip(base_mix + (0.05 if is_fast_run else 0.0), 0.0, 0.15))
        neighbors = NOTEHEAD_FAMILY_NEIGHBORS.get(arch)
        if mix_prob > 0.0 and neighbors and rng.random() < mix_prob:
            arch = neighbors[int(rng.integers(0, len(neighbors)))]

    from .styles import resolve_ductus_param
    _raw_dur_beats = {
        "whole": 4.0, "semibreve": 4.0, "1": 4.0,
        "half": 2.0, "minim": 2.0, "2": 2.0,
        "quarter": 1.0, "eighth": 0.5, "16th": 0.25, "32nd": 0.125,
    }
    raw_beats = _raw_dur_beats.get(raw_dk, 1.0)
    dur_slope = float(np.clip(resolve_ductus_param(style, "duration_head_scale_slope", 0.0), -0.22, 0.25))
    dur_scale = float(np.clip(1.0 + dur_slope * math.log2(raw_beats), 0.72, 1.28))

    # Round 32/34/39 (Wave 1 glyph_self_sim): context-speed-coupled per-notehead organic diversity
    # (both historical & modern non-tablet; crisp on tablet_stylus & exact_archetype; 100% pitch-safe!)
    _nh_organic = (
        (not _is_tab_nh)
        and (not bool(style.get("exact_archetype", False)))
        and (not bool(style.get("dense_archival", False)))
        and (not bool(style.get("hairline_ink_mode")))
    )
    _nh_hist = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0)) > 1e-4
    micro_z = float(rng.normal(0.0, 1.0))
    _nh_rng: Optional[np.random.Generator] = None
    _speed_u = 0.0
    if _nh_organic:
        _nh_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x39A07E) & 0x7FFFFFFF
        _nh_rng = np.random.default_rng(_nh_seed)
        _dx_sp = style.get("_local_dx_sp")
        if _dx_sp is not None:
            _dx_v = float(_dx_sp)
            if _dx_v <= 2.2:
                _speed_u = float(np.clip((2.2 - _dx_v) / 1.2 + 0.35, 0.35, 1.0))
            elif _dx_v >= 4.0:
                _speed_u = -float(np.clip((_dx_v - 4.0) / 3.0 + 0.35, 0.35, 1.0))
            else:
                _speed_u = float(np.clip((3.1 - _dx_v) / 1.8, -0.35, 0.35))
        # Fast runs -> narrower, more slanted, quicker lighter strokes; slow isolated -> fuller, rounder, steadier
        _sp_scale = 1.0 - 0.05 * _speed_u
        _sp_asp = 1.0 - 0.07 * _speed_u
        _sp_fill = 1.0 - 0.07 * _speed_u
        _sp_ang = -5.5 * max(0.0, _speed_u)

        size_raw = float(np.clip((rng.uniform(0.81, 1.21) + 0.025 * micro_z) * _sp_scale, 0.77, 1.24))
        aspect_drift = float(np.clip((1.0 + 0.04 * micro_z) * float(rng.uniform(0.84, 1.17)) * _sp_asp, 0.72, 1.30))
        fill_jit = float(rng.uniform(0.85, 1.16)) * _sp_fill
        ang_jit = float(np.clip(rng.normal(_sp_ang, 7.5 if _nh_hist else 5.5), -18.0 if _nh_hist else -13.0, 16.0 if _nh_hist else 12.0))
        style = dict(style)
        style["wobble_px"] = max(0.15, float(style.get("wobble_px", 0.7)) * float(_nh_rng.uniform(0.75, 1.35)))
        style["nib_angle_deg"] = float(style.get("nib_angle_deg", -38.0)) + float(_nh_rng.uniform(-10.0, 10.0))
        style["_nh_speed_u"] = _speed_u
    else:
        size_raw = float(np.clip(rng.uniform(0.85, 1.18) + 0.02 * micro_z, 0.85, 1.18))
        aspect_drift = float(np.clip(1.0 + 0.035 * micro_z + float(rng.normal(0.0, 0.025)), 0.88, 1.14))
        fill_jit = 1.0
        ang_jit = float(np.clip(1.2 * micro_z, -3.0, 3.0))

    size_j = size_raw * float(style.get("notehead_scale", 1.0)) * dur_scale
    aspect = float(np.clip(float(style.get("notehead_aspect", 1.0)) * aspect_drift, 0.25, 2.20))
    fill_density = float(np.clip(float(style.get("notehead_fill_density", 1.0)) * fill_jit, 0.25, 1.50))
    rx_mult, ry_mult, stroke_mult = _notehead_aspect_scales(aspect)
    fill_w = 0.50 + 0.50 * fill_density  # 0.625 .. 1.25

    # Round 48 (Zero-Blotch Biomechanics Wave 2):
    # 1. Unbeamed measure-position wrist progression (quarters/halfs/wholes across each bar)
    # 2. Chord-stack per-notehead independent slant/aspect/weight micro-variation (never twin ovals!)
    _r48_ang = 0.0
    if _nh_organic and _nh_rng is not None:
        if int(style.get("_beam_grp_len", 0) or 0) < 2 and "_meas_pos_u" in style:
            _mu = float(np.clip(style.get("_meas_pos_u", 0.5), 0.0, 1.0))
            _m_arc = math.sin(math.pi * _mu)
            _r48_ang += float(_nh_rng.uniform(-4.5, 5.5)) * (0.4 + 0.6 * _m_arc)
            rx_mult *= float(_nh_rng.uniform(0.95, 1.05))
            ry_mult *= float(_nh_rng.uniform(0.94, 1.06))
        if int(style.get("_chord_n_heads", 1) or 1) >= 2:
            _r48_ang += float(_nh_rng.uniform(-8.0, 8.0))
            rx_mult *= float(_nh_rng.uniform(0.91, 1.09))
            ry_mult *= float(_nh_rng.uniform(0.90, 1.10))
            stroke_mult *= float(_nh_rng.uniform(0.92, 1.08))
        # Round 49: subtle top-to-bottom page hand-fatigue / tempo-loosening drift (zero blotches!)
        _sys_f = float(np.clip(style.get("_page_sys_frac", 0.0) or 0.0, 0.0, 1.0))
        if _sys_f > 1e-4:
            _r48_ang += _sys_f * float(_nh_rng.uniform(2.0, 4.8))
            rx_mult *= float(_nh_rng.uniform(1.0 - 0.05 * _sys_f, 1.0 + 0.06 * _sys_f))
            ry_mult *= float(_nh_rng.uniform(1.0 - 0.06 * _sys_f, 1.0 + 0.04 * _sys_f))

    if "notehead_angle_deg" in style:
        base_angle = float(style["notehead_angle_deg"]) + ang_jit + _r48_ang
    else:
        slant_bias = float(style.get("slant_deg", 0.0)) * 0.25
        base_angle = float(np.clip(rng.uniform(-42.0, -15.0) - slant_bias + ang_jit + _r48_ang, -50.0, -6.0))
    ox = float(rng.normal(0.0, 0.03 * sp))
    # Hard-clamp internal oy to ±0.025*sp so combined pitch-slop <= ±0.17*sp
    oy = float(np.clip(rng.normal(0.0, 0.020 * sp), -0.025 * sp, 0.025 * sp))
    nx, ny = cx + ox, cy + oy

    from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

    _ss_nh_blend = resolve_scorestroke_blend(style)
    _ss_nh_bank = load_scorestroke_bank() if _ss_nh_blend > 0.0 else None
    if _ss_nh_bank is not None and _ss_nh_bank.available:
        _kin = _ss_nh_bank.sample_kinematic_jitter("notehead", rng)
        rx_mult *= _kin["scale_x"]
        ry_mult *= _kin["scale_y"]
        stroke_mult *= _kin["stroke_width_mult"]
        base_angle = float(np.clip(base_angle + _kin["slant_delta_deg"] * 0.5, -50.0, 10.0))

    # ------------------------------------------------------------------
    # Hollow noteheads ("whole" and "half")
    # ------------------------------------------------------------------
    if dk in ("whole", "half"):
        is_whole = dk == "whole"
        w_boost = 1.12 if is_whole else 1.0
        open_prob = float(style.get("hollow_open_prob", 0.30 if is_whole else 0.38))
        if _nh_organic:
            open_prob = min(0.72, open_prob + 0.14 * float(np.clip(style.get("_page_sys_frac", 0.0) or 0.0, 0.0, 1.0)))
        gap = float(rng.uniform(0.05, 0.16)) if rng.random() < open_prob else 0.0
        _h_min_r = max(2.2, 0.22 * sp)

        def _guard_hollow(rx_g: float, ry_g: float, ang_deg_g: float) -> None:
            _enforce_hollow_counter_contrast(canvas, nx, ny, max(rx_g, _h_min_r), max(ry_g, _h_min_r), ang_deg_g)

        if arch == "hollow_diamond":
            rx = sp * (0.72 if is_whole else 0.66) * size_j * rx_mult * float(rng.uniform(0.94, 1.08))
            ry = sp * (0.50 if is_whole else 0.46) * size_j * ry_mult * float(rng.uniform(0.92, 1.06))
            rad = math.radians(float(rng.normal(base_angle * (0.3 if is_whole else 0.4), 5.5)))
            end_pt = [rx, 0.0] if is_whole else [rx * 0.92, -ry * 0.08]
            verts = np.array([[rx, 0.0], [0.0, -ry], [-rx, 0.0], [0.0, ry], end_pt], dtype=np.float64)
            verts += rng.normal(0.0, 0.035 * sp, size=verts.shape)
            pts = _rot_pts(verts, nx, ny, rad)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.85, sp * (0.22 if is_whole else 0.20) * size_j * stroke_mult), style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "slim_oval":
            rx = sp * 0.72 * w_boost * size_j * rx_mult * float(rng.uniform(0.94, 1.08))
            ry = max(_h_min_r, sp * 0.25 * size_j * ry_mult * float(rng.uniform(0.92, 1.08)))
            angle = float(rng.normal(base_angle - 4.0, 5.5))
            local_style = dict(style)
            local_style["hollow_stroke_ratio"] = min(0.40, float(style.get("hollow_stroke_ratio", 0.44)) * 0.68)
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, local_style, hollow=True, open_gap=gap)
            _guard_hollow(rx, ry, angle)
            return

        if arch == "needle_slash":
            # Razor-thin double-hairline needle loop enclosing a narrow slit.
            rx = sp * 0.76 * w_boost * size_j * rx_mult
            ry = max(_h_min_r, sp * 0.22 * size_j * ry_mult)
            rad = math.radians(float(rng.normal(base_angle - 14.0, 6.0)))
            top_arc = _eval_quad(
                np.array([-rx, 0.0]),
                np.array([0.0, -ry * 1.45]),
                np.array([rx, 0.0]),
                n=10,
            )
            bot_arc = _eval_quad(
                np.array([rx, 0.0]),
                np.array([0.0, ry * 1.45]),
                np.array([-rx * (0.85 if gap > 0 else 1.0), ry * (0.25 if gap > 0 else 0.0)]),
                n=10,
            )
            pts = _rot_pts(np.vstack((top_arc, bot_arc[1:])), nx, ny, rad)
            local_style = dict(style)
            local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.45)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.55, sp * 0.11 * size_j * stroke_mult), local_style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "hairline_dash":
            # Flat horizontal hairline capsule / hollow bracket slit.
            rx = sp * 0.72 * w_boost * size_j * rx_mult
            ry = max(_h_min_r, sp * 0.22 * size_j * ry_mult)
            rad = math.radians(float(rng.normal(0.0, 5.0)))
            upper = _eval_quad(np.array([-rx, -ry * 0.3]), np.array([0.0, -ry * 1.2]), np.array([rx, -ry * 0.2]), n=9)
            lower = _eval_quad(np.array([rx, ry * 0.2]), np.array([0.0, ry * 1.2]), np.array([-rx, ry * 0.3]), n=9)
            pts = _rot_pts(np.vstack((upper, lower)), nx, ny, rad)
            local_style = dict(style)
            local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.45)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.55, sp * 0.11 * size_j * stroke_mult), local_style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "vertical_tick":
            # Tall narrow vertical hollow slit.
            rx = max(_h_min_r, sp * 0.24 * w_boost * size_j * ry_mult)
            ry = sp * 0.56 * size_j * rx_mult
            angle = float(rng.normal(0.0, 7.0))
            local_style = dict(style)
            local_style["hollow_stroke_ratio"] = min(0.40, float(style.get("hollow_stroke_ratio", 0.44)) * 0.65)
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, local_style, hollow=True, open_gap=gap)
            _guard_hollow(rx, ry, angle)
            return

        if arch == "pinprick_dot":
            # Tiny delicate hollow eyelet ring — enforce legibility floor so low notehead_scale never vanishes
            rx = max(2.6, sp * 0.38, sp * 0.36 * w_boost * size_j * rx_mult)
            ry = max(2.4, sp * 0.34, sp * 0.30 * size_j * ry_mult)
            angle = float(rng.normal(base_angle * 0.5, 8.0))
            local_style = dict(style)
            local_style["hollow_stroke_ratio"] = 0.42
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, local_style, hollow=True, open_gap=gap)
            _guard_hollow(rx, ry, angle)
            return

        if arch == "slim_diamond":
            # Razor-sharp elongated narrow hollow diamond.
            rx = sp * 0.76 * w_boost * size_j * rx_mult
            ry = max(_h_min_r, sp * 0.26 * size_j * ry_mult)
            rad = math.radians(float(rng.normal(base_angle * 0.6, 5.5)))
            verts = np.array([[rx, 0.0], [0.0, -ry], [-rx, 0.0], [0.0, ry], [rx, 0.0]], dtype=np.float64)
            verts += rng.normal(0.0, 0.025 * sp, size=verts.shape)
            pts = _rot_pts(verts, nx, ny, rad)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.60, sp * 0.13 * size_j * stroke_mult), style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "boomerang_hook":
            # Crescent / curved boomerang hollow loop.
            rx = sp * 0.68 * w_boost * size_j * rx_mult
            ry = sp * 0.42 * size_j * ry_mult
            rad = math.radians(float(rng.normal(base_angle * 0.5, 7.0)))
            outer = _eval_quad(np.array([-rx, ry * 0.45]), np.array([0.0, -ry * 1.15]), np.array([rx, ry * 0.45]), n=12)
            inner = _eval_quad(np.array([rx, ry * 0.45]), np.array([0.0, -ry * 0.05]), np.array([-rx * 0.88, ry * 0.38]), n=10)
            pts = _rot_pts(np.vstack((outer, inner[1:])), nx, ny, rad)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.75, sp * 0.16 * size_j * stroke_mult), style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "open_loop":
            # Deliberately unclosed cursive C/e loop with trailing tail.
            rx = sp * 0.64 * w_boost * size_j * rx_mult
            ry = sp * 0.44 * size_j * ry_mult
            angle = float(rng.normal(base_angle, 7.0))
            forced_gap = float(rng.uniform(0.22, 0.38))
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, style, hollow=True, open_gap=forced_gap)
            _guard_hollow(rx, ry, angle)
            return

        if arch == "zigzag_fill":
            # Angular sketchy polygonal hollow loop with brisk overshoots.
            rx = sp * 0.66 * w_boost * size_j * rx_mult
            ry = sp * 0.44 * size_j * ry_mult
            rad = math.radians(float(rng.normal(base_angle * 0.6, 7.0)))
            verts = np.array([
                [-rx * 1.05, -ry * 0.25],
                [rx * 0.25, -ry * 0.95],
                [rx * 1.05, ry * 0.10],
                [-rx * 0.15, ry * 0.95],
                [-rx * 0.95, -ry * 0.05],
            ], dtype=np.float64)
            verts += rng.normal(0.0, 0.05 * sp, size=verts.shape)
            pts = _rot_pts(verts, nx, ny, rad)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.80, sp * 0.18 * size_j * stroke_mult), style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "broad_nib_lozenge":
            # Sheared calligraphic parallelogram hollow lozenge.
            rx = sp * 0.66 * w_boost * size_j * rx_mult
            ry = sp * 0.40 * size_j * ry_mult
            shear = rx * 0.38
            rad = math.radians(float(rng.normal(base_angle * 0.45, 5.0)))
            verts = np.array([
                [-rx + shear, -ry],
                [rx + shear, -ry],
                [rx - shear, ry],
                [-rx - shear, ry],
                [-rx + shear * 0.9, -ry * 0.92],
            ], dtype=np.float64)
            verts += rng.normal(0.0, 0.03 * sp, size=verts.shape)
            pts = _rot_pts(verts, nx, ny, rad)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.85, sp * 0.20 * size_j * stroke_mult), style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "ink_blot":
            # Heavy, uneven, heavily-pooled hollow ink ring (capped so inner counter stays >= 18%).
            rx = sp * 0.70 * w_boost * size_j * rx_mult
            ry = sp * 0.52 * size_j * ry_mult
            angle = float(rng.normal(base_angle * 0.6, 8.0))
            local_style = dict(style)
            local_style["hollow_stroke_ratio"] = min(0.46, float(style.get("hollow_stroke_ratio", 0.44)) * 1.25)
            local_style["ink_pooling"] = min(0.85, float(style.get("ink_pooling", 0.2)) + 0.30)
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, local_style, hollow=True, open_gap=gap * 0.5)
            _guard_hollow(rx, ry, angle)
            return

        if arch == "chevron_wedge":
            # Crisp hollow triangular/chevron arrowhead wedge.
            rx = sp * 0.70 * w_boost * size_j * rx_mult
            ry = sp * 0.46 * size_j * ry_mult
            rad = math.radians(float(rng.normal(base_angle * 0.35, 6.0)))
            verts = np.array([
                [-rx, -ry],
                [rx, 0.0],
                [-rx, ry],
                [-rx * 0.82, -ry * 0.90],
            ], dtype=np.float64)
            verts += rng.normal(0.0, 0.035 * sp, size=verts.shape)
            pts = _rot_pts(verts, nx, ny, rad)
            draw_calligraphic_polyline(
                canvas, pts, color_rgb, max(0.80, sp * 0.19 * size_j * stroke_mult), style, kind="hollow_notehead"
            )
            _guard_hollow(rx, ry, math.degrees(rad))
            return

        if arch == "heavy_wedge":
            rx = sp * (0.72 if is_whole else 0.68) * size_j * rx_mult
            ry = sp * (0.48 if is_whole else 0.44) * size_j * ry_mult
            angle = float(rng.normal(base_angle - 6.0, 5.5))
            local_style = dict(style)
            local_style["hollow_stroke_ratio"] = min(0.46, float(style.get("hollow_stroke_ratio", 0.44)) * 1.18)
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, local_style, hollow=True, open_gap=gap)
            _guard_hollow(rx, ry, angle)
            return

        if arch == "slash":
            rx = sp * (0.72 if is_whole else 0.66) * size_j * rx_mult
            ry = sp * (0.40 if is_whole else 0.36) * size_j * ry_mult
            angle = float(rng.normal(base_angle - 8.0, 6.0))
        elif arch == "compact":
            rx = sp * (0.62 if is_whole else 0.56) * size_j * rx_mult
            ry = sp * (0.46 if is_whole else 0.44) * size_j * ry_mult
            angle = float(rng.normal(base_angle + 6.0, 7.0))
        elif arch == "teardrop":
            rx = sp * (0.70 if is_whole else 0.64) * size_j * rx_mult
            ry = sp * (0.46 if is_whole else 0.44) * size_j * ry_mult
            angle = float(rng.normal(base_angle - 3.0, 6.0))
            draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, style, hollow=True, open_gap=gap)
            rad = math.radians(angle)
            sign = 1.0 if rng.random() < 0.5 else -1.0
            flick = _rot_pts(np.array([[sign * rx * 0.85, 0.0], [sign * rx * 1.22, -ry * 0.12]], dtype=np.float64), nx, ny, rad)
            draw_calligraphic_polyline(canvas, flick, color_rgb, max(0.7, sp * 0.16 * size_j * stroke_mult), style, kind="notehead_flick")
            _guard_hollow(rx, ry, angle)
            return
        else:  # "oval"
            rx = sp * (0.72 if is_whole else 0.64) * size_j * rx_mult * float(rng.uniform(0.94, 1.08))
            ry = sp * (0.48 if is_whole else 0.46) * size_j * ry_mult * float(rng.uniform(0.92, 1.06))
            angle = float(rng.normal(base_angle * (0.4 if is_whole else 1.0), 6.5))

        draw_filled_blob(canvas, nx, ny, rx, ry, angle, color_rgb, style, hollow=True, open_gap=gap)
        _guard_hollow(rx, ry, angle)
        return

    # ------------------------------------------------------------------
    # Filled noteheads ("filled")
    # ------------------------------------------------------------------
    if (
        _ss_nh_bank is not None
        and _ss_nh_bank.available
        and arch in (
            "oval",
            "compact",
            "teardrop",
            "slim_oval",
            "heavy_wedge",
            "broad_nib_lozenge",
            "open_loop",
            "zigzag_fill",
        )
        and (bool(scorestroke_override) if scorestroke_override is not None else (rng.random() < _ss_nh_blend))
    ):
        _ss_nh_strokes = _ss_nh_bank.sample_glyph_strokes("notehead", "filled", nx, ny, sp, rng, style=style)
        if _ss_nh_strokes:
            _ss_nh_w = max(0.85, sp * 0.28 * size_j * stroke_mult * fill_w)
            for _st_pts in _ss_nh_strokes:
                draw_calligraphic_polyline(canvas, _st_pts, color_rgb, _ss_nh_w, style, kind="notehead")
            # Ensure filled notehead interior is solidly inked across its horizontal chord
            _p0 = _ss_nh_strokes[0]
            _xmin, _xmax = float(_p0[:, 0].min()), float(_p0[:, 0].max())
            _ymid = 0.5 * (float(_p0[:, 1].min()) + float(_p0[:, 1].max()))
            _span = max(0.2 * sp, (_xmax - _xmin) * 0.45)
            _fill_pts = np.array([[nx - _span * 0.55, _ymid], [nx + _span * 0.55, _ymid]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _fill_pts, color_rgb, max(0.95, sp * 0.42 * size_j * fill_w), style, kind="notehead")
            return

    # Round 40/41 (Wave 2+3 glyph_self_sim): softer single-stroke calligraphic filled noteheads within the SAME page
    # (diagonal broad-nib slash, asymmetric teardrop/comma, smooth pinched S-almond, curved crescent, classic oval),
    # pulling fill_mean from 0.748 -> ~0.65 & lifting fill_std >= 0.17 with zero sharp polygon corners (recovering
    # 55d / T2b PM / patch_lf) while keeping 100% pitch-pinned solidity GT safety!
    # Strictly gated to non-slim/non-special calligraphic archetypes (never override explicit slim/needle/wedge/diamond
    # archetypes or exact_archetype=True or minimal unit-test dicts without a full style profile).
    if (
        _nh_organic
        and _nh_rng is not None
        and not bool(style.get("_in_dense_chord", False))
        and not bool(style.get("exact_archetype", False))
        and "_local_dx_sp" in style
        and arch in (
            "oval",
            "compact",
            "teardrop",
            "slash",
            "broad_nib_lozenge",
            "open_loop",
            "zigzag_fill",
            "boomerang_hook",
            "chevron_wedge",
        )
    ):
        _u_top = float(_nh_rng.random())
        _p_slash = 0.26 + 0.08 * max(0.0, _speed_u)
        _p_tear = _p_slash + 0.22
        _p_almond = _p_tear + 0.20
        _p_cresc = _p_almond + (0.18 + 0.06 * max(0.0, _speed_u))
        _rx_t = sp * float(_nh_rng.uniform(0.58, 0.67)) * size_j * rx_mult
        _ry_t = sp * float(_nh_rng.uniform(0.39, 0.46)) * size_j * ry_mult
        _rad_deg = float(base_angle + float(_nh_rng.uniform(-7.5, 7.5)))
        # Round 47: across-beam-group wrist-slant & aspect progression (note 0 fuller/upright,
        # middle notes leaner/more forward-slanted, final note subtle release/flare; zero blotches!)
        _bg_len = int(style.get("_beam_grp_len", 0) or 0)
        if _bg_len >= 2:
            _b_u = float(np.clip(style.get("_beam_pos_u", 0.5), 0.0, 1.0))
            _mid_arc = math.sin(math.pi * _b_u)
            if _b_u <= 0.05:
                _rad_deg -= float(_nh_rng.uniform(2.0, 5.0))
                _rx_t *= float(_nh_rng.uniform(1.02, 1.08))
                _ry_t *= float(_nh_rng.uniform(1.02, 1.08))
            elif _b_u >= 0.95:
                _rad_deg += float(_nh_rng.uniform(2.5, 6.5))
                _rx_t *= float(_nh_rng.uniform(1.01, 1.07))
            else:
                _rad_deg += float(_nh_rng.uniform(5.0, 11.0)) * _mid_arc
                _rx_t *= float(1.0 - 0.07 * _mid_arc)
                _ry_t *= float(1.0 - 0.11 * _mid_arc)
        _rad_t = math.radians(_rad_deg)
        _st_t = dict(style)
        if _nh_hist:
            _st_t["taper_start"] = float(_nh_rng.uniform(0.10, 0.22))
            _st_t["taper_end"] = float(_nh_rng.uniform(0.12, 0.24))
        else:
            _st_t["taper_start"] = float(_nh_rng.uniform(0.02, 0.05))
            _st_t["taper_end"] = float(_nh_rng.uniform(0.03, 0.06))

        _fast_run = float(style.get("_local_dx_sp", 3.0) or 3.0) <= 2.2
        _bg_col = tuple(float(v) for v in np.asarray(getattr(canvas, "bg_rgb", (0.98, 0.97, 0.94)), dtype=np.float64).ravel()[:3])

        def _maybe_dry_nib_notch() -> None:
            # Round 42 (Wave 4): subtle 1-2px trailing-edge dry-nib sliver on ~32% of fast-run strokes
            # (strictly outer trailing rim, NEVER center-hollow -> 100% solid/filled GT safety!).
            if not _fast_run or float(_nh_rng.random()) >= 0.32:
                return
            _nsgn = 1.0 if float(_nh_rng.random()) < 0.5 else -1.0
            _ny_off = float(_nh_rng.uniform(-0.18, 0.18)) * _ry_t
            _n_pts = np.array([
                [_nsgn * _rx_t * float(_nh_rng.uniform(0.44, 0.58)), _ny_off],
                [_nsgn * _rx_t * float(_nh_rng.uniform(0.84, 1.02)), _ny_off + float(_nh_rng.uniform(-0.18, 0.18)) * _ry_t],
            ], dtype=np.float64)
            _n_st = dict(_st_t)
            _n_st["ink_opacity"] = float(_nh_rng.uniform(0.55, 0.72))
            _n_st["ink_pooling"] = 0.0
            _n_st["ink_granulation"] = 0.0
            _n_st["taper_start"] = 0.15
            _n_st["taper_end"] = 0.05
            draw_calligraphic_polyline(
                canvas, _rot_pts(_n_pts, nx, ny, _rad_t), _bg_col, max(0.85, sp * float(_nh_rng.uniform(0.11, 0.16))), _n_st, kind="notehead_notch"
            )

        if _u_top < _p_slash:
            # A. Smooth diagonal broad-nib slash / angled stroke (fill ~ 0.54-0.63, zero sharp corners)
            _bow = float(_nh_rng.uniform(-0.20, 0.20)) * _ry_t
            _pts = _eval_quad(
                np.array([-_rx_t * 1.06, _ry_t * 0.40]),
                np.array([0.0, _bow]),
                np.array([_rx_t * 1.06, -_ry_t * 0.40]),
                n=12,
            )
            _w_sl = max(1.0, sp * float(_nh_rng.uniform(0.40, 0.52)) * size_j * stroke_mult * fill_w)
            _wp_sl = lambda t_arr: 0.86 + 0.28 * np.sin(math.pi * t_arr)
            draw_calligraphic_polyline(
                canvas, _rot_pts(_pts, nx, ny, _rad_t), color_rgb, _w_sl, _st_t, kind="notehead_slash", width_profile=_wp_sl
            )
            _maybe_dry_nib_notch()
            return
        if _u_top < _p_tear:
            # B. Smooth asymmetric teardrop / comma-hook stroke (fuller head, crisp organic tail; fill ~ 0.56-0.65)
            _sgn_t = 1.0 if float(_nh_rng.random()) < 0.5 else -1.0
            _pts = _eval_quad(
                np.array([-_sgn_t * _rx_t * 0.94, _ry_t * 0.24]),
                np.array([0.0, -_ry_t * 0.40]),
                np.array([_sgn_t * _rx_t * 1.08, _ry_t * 0.32]),
                n=14,
            )
            _w_td = max(1.0, sp * float(_nh_rng.uniform(0.42, 0.54)) * size_j * stroke_mult * fill_w)
            _wp_td = lambda t_arr: 1.28 - 0.72 * (t_arr ** 1.25)
            draw_calligraphic_polyline(
                canvas, _rot_pts(_pts, nx, ny, _rad_t), color_rgb, _w_td, _st_t, kind="notehead_teardrop", width_profile=_wp_td
            )
            _maybe_dry_nib_notch()
            return
        if _u_top < _p_almond:
            # C. Smooth single-stroke calligraphic pinched S-almond (replaces sharp polygon rhomb; fill ~ 0.58-0.67)
            _sgn_s = 1.0 if float(_nh_rng.random()) < 0.5 else -1.0
            _inf = _sgn_s * float(_nh_rng.uniform(0.10, 0.24)) * _ry_t
            _pts = _eval_cubic(
                np.array([-_rx_t * 1.04, _ry_t * 0.22]),
                np.array([-_rx_t * 0.32, -_ry_t * 0.46 + _inf]),
                np.array([_rx_t * 0.32, _ry_t * 0.46 - _inf]),
                np.array([_rx_t * 1.04, -_ry_t * 0.22]),
                n=14,
            )
            _w_al = max(1.0, sp * float(_nh_rng.uniform(0.42, 0.54)) * size_j * stroke_mult * fill_w)
            _wp_al = lambda t_arr: 0.78 + 0.44 * np.sin(math.pi * t_arr)
            draw_calligraphic_polyline(
                canvas, _rot_pts(_pts, nx, ny, _rad_t), color_rgb, _w_al, _st_t, kind="notehead_almond", width_profile=_wp_al
            )
            _maybe_dry_nib_notch()
            return
        if _u_top < _p_cresc:
            # D. Quick smooth curved crescent / arched-dash stroke (fill ~ 0.52-0.62)
            _dir_c = 1.0 if float(_nh_rng.random()) < 0.5 else -1.0
            _pts = _eval_quad(
                np.array([-_rx_t * 1.04, _dir_c * _ry_t * 0.34]),
                np.array([0.0, -_dir_c * _ry_t * 0.56]),
                np.array([_rx_t * 1.04, _dir_c * _ry_t * 0.26]),
                n=12,
            )
            _w_cr = max(0.95, sp * float(_nh_rng.uniform(0.38, 0.50)) * size_j * stroke_mult * fill_w)
            _wp_cr = lambda t_arr: 0.76 + 0.50 * np.sin(math.pi * t_arr)
            draw_calligraphic_polyline(
                canvas, _rot_pts(_pts, nx, ny, _rad_t), color_rgb, _w_cr, _st_t, kind="notehead_crescent", width_profile=_wp_cr
            )
            _maybe_dry_nib_notch()
            return

    if arch == "heavy_wedge":
        angle = math.radians(float(rng.normal(base_angle - 5.0, 6.0)))
        half_len = sp * 0.64 * size_j * rx_mult
        dx = half_len * math.cos(angle)
        dy = half_len * math.sin(angle)
        px = -0.14 * sp * ry_mult * math.sin(angle)
        py = 0.14 * sp * ry_mult * math.cos(angle)
        pts1 = np.array([[nx - dx, ny - dy], [nx + dx, ny + dy]], dtype=np.float64)
        pts2 = np.array([[nx - dx * 0.78 + px, ny - dy * 0.78 + py], [nx + dx * 0.85 - px, ny + dy * 0.85 - py]], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.04
        local_style["taper_end"] = 0.06
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.72)
        draw_calligraphic_polyline(canvas, pts1, color_rgb, max(0.8, sp * 0.72 * size_j * stroke_mult * fill_w), local_style, kind="notehead_wedge")
        if fill_density >= 0.55:
            draw_calligraphic_polyline(canvas, pts2, color_rgb, max(0.7, sp * 0.58 * size_j * stroke_mult * fill_w), local_style, kind="notehead_wedge")
        return

    if arch == "hollow_diamond":
        rx = sp * 0.62 * size_j * rx_mult * float(rng.uniform(0.92, 1.08))
        ry = sp * 0.45 * size_j * ry_mult * float(rng.uniform(0.92, 1.08))
        rad = math.radians(float(rng.normal(base_angle * 0.5, 6.5)))
        verts = np.array([[rx, 0.0], [0.0, -ry], [-rx, 0.0], [0.0, ry], [rx, 0.0]], dtype=np.float64)
        verts += rng.normal(0.0, 0.04 * sp, size=verts.shape)
        pts = _rot_pts(verts, nx, ny, rad)
        draw_calligraphic_polyline(canvas, pts, color_rgb, max(0.85, sp * 0.24 * size_j * stroke_mult), style, kind="notehead_diamond")
        slash = np.array([[-rx * 0.55, ry * 0.12], [rx * 0.55, -ry * 0.12]], dtype=np.float64)
        draw_calligraphic_polyline(
            canvas, _rot_pts(slash, nx, ny, rad), color_rgb, max(0.85, sp * 0.38 * size_j * stroke_mult * fill_w), style, kind="notehead_diamond"
        )
        if fill_density > 1.15:
            slash2 = np.array([[-rx * 0.35, -ry * 0.28], [rx * 0.35, ry * 0.28]], dtype=np.float64)
            draw_calligraphic_polyline(
                canvas, _rot_pts(slash2, nx, ny, rad), color_rgb, max(0.85, sp * 0.32 * size_j * stroke_mult), style, kind="notehead_diamond"
            )
        return

    if arch == "slash":
        angle = math.radians(float(rng.normal(base_angle - 8.0, 8.0)))
        half_len = sp * 0.60 * size_j * rx_mult
        dx = half_len * math.cos(angle)
        dy = half_len * math.sin(angle)
        mid_off = float(rng.normal(0.0, 0.06 * sp))
        pts = np.array([
            [nx - dx, ny - dy],
            [nx - mid_off * math.sin(angle), ny + mid_off * math.cos(angle)],
            [nx + dx, ny + dy],
        ], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.16
        local_style["taper_end"] = 0.20
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.65)
        draw_calligraphic_polyline(canvas, pts, color_rgb, max(0.75, sp * 0.56 * size_j * stroke_mult * fill_w), local_style, kind="notehead_slash")
        return

    if arch == "slim_oval":
        rx = sp * 0.68 * size_j * rx_mult * float(rng.uniform(0.93, 1.08))
        ry = sp * 0.21 * size_j * ry_mult * float(rng.uniform(0.90, 1.10))
        angle = float(rng.normal(base_angle - 4.0, 6.0))
        _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, angle, color_rgb, style, rng, fill_density, sp, arch="slim_oval")
        return

    if arch == "needle_slash":
        # Razor-thin, elongated diagonal needle slash.
        angle = math.radians(float(rng.normal(base_angle - 14.0, 7.0)))
        half_len = sp * 0.78 * size_j * rx_mult
        dx = half_len * math.cos(angle)
        dy = half_len * math.sin(angle)
        mid_off = float(rng.normal(0.0, 0.03 * sp))
        pts = np.array([
            [nx - dx, ny - dy],
            [nx - mid_off * math.sin(angle), ny + mid_off * math.cos(angle)],
            [nx + dx, ny + dy],
        ], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.25
        local_style["taper_end"] = 0.28
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.55)
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.55)
        draw_calligraphic_polyline(canvas, pts, color_rgb, max(0.50, sp * 0.16 * size_j * stroke_mult * fill_w), local_style, kind="notehead_needle")
        return

    if arch == "hairline_dash":
        # Ultra-thin nearly horizontal hairline dash.
        angle = math.radians(float(rng.normal(0.0, 5.5)))
        half_len = sp * 0.70 * size_j * rx_mult
        dx = half_len * math.cos(angle)
        dy = half_len * math.sin(angle)
        bow = float(rng.normal(0.0, 0.035 * sp))
        pts = np.array([
            [nx - dx, ny - dy],
            [nx, ny + bow],
            [nx + dx, ny + dy],
        ], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.18
        local_style["taper_end"] = 0.18
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.50)
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.60)
        draw_calligraphic_polyline(canvas, pts, color_rgb, max(0.50, sp * 0.15 * size_j * stroke_mult * fill_w), local_style, kind="notehead_hairline")
        if fill_density > 1.15:
            pts2 = pts + np.array([0.0, max(0.6, sp * 0.08 * ry_mult)])
            draw_calligraphic_polyline(canvas, pts2, color_rgb, max(0.45, sp * 0.11 * size_j * stroke_mult), local_style, kind="notehead_hairline")
        return

    if arch == "vertical_tick":
        # Sharp, slim near-vertical pen stab / tick mark.
        angle = math.radians(float(rng.normal(86.0, 8.0)))
        half_len = sp * 0.50 * size_j * rx_mult
        dx = half_len * math.cos(angle)
        dy = half_len * math.sin(angle)
        hook_x = float(rng.uniform(-0.14, 0.14)) * sp * size_j
        pts = np.array([
            [nx - dx + hook_x, ny - dy],
            [nx, ny],
            [nx + dx, ny + dy],
        ], dtype=np.float64)
        local_style = dict(style)
        local_style["taper_start"] = 0.15
        local_style["taper_end"] = 0.24
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.55)
        draw_calligraphic_polyline(canvas, pts, color_rgb, max(0.55, sp * 0.19 * size_j * stroke_mult * fill_w), local_style, kind="notehead_tick")
        return

    if arch == "pinprick_dot":
        # Tiny sharp pinprick / spider-leg dot head — enforce legibility floor so low notehead_scale stays visible
        rx = max(2.0, sp * 0.30, sp * 0.26 * size_j * rx_mult * float(rng.uniform(0.90, 1.10)))
        ry = max(1.8, sp * 0.28, sp * 0.24 * size_j * ry_mult * float(rng.uniform(0.90, 1.10)))
        angle = float(rng.normal(base_angle * 0.5, 10.0))
        _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, angle, color_rgb, style, rng, fill_density, sp, arch="pinprick_dot")
        return

    if arch == "slim_diamond":
        # Razor-sharp narrow elongated diamond / spearhead.
        rx = sp * 0.74 * size_j * rx_mult * float(rng.uniform(0.93, 1.07))
        ry = sp * 0.22 * size_j * ry_mult * float(rng.uniform(0.90, 1.10))
        rad = math.radians(float(rng.normal(base_angle * 0.65, 6.0)))
        verts = np.array([[rx, 0.0], [0.0, -ry], [-rx, 0.0], [0.0, ry], [rx, 0.0]], dtype=np.float64)
        verts += rng.normal(0.0, 0.025 * sp, size=verts.shape)
        draw_calligraphic_polyline(
            canvas, _rot_pts(verts, nx, ny, rad), color_rgb, max(0.60, sp * 0.14 * size_j * stroke_mult), style, kind="notehead_slim_diamond"
        )
        spine = np.array([[-rx * 0.72, 0.0], [rx * 0.72, 0.0]], dtype=np.float64)
        draw_calligraphic_polyline(
            canvas, _rot_pts(spine, nx, ny, rad), color_rgb, max(0.60, sp * 0.22 * size_j * stroke_mult * fill_w), style, kind="notehead_slim_diamond"
        )
        return

    if arch == "boomerang_hook":
        # Erratic curved boomerang / check-hook flick notehead.
        rx = sp * 0.68 * size_j * rx_mult
        ry = sp * 0.42 * size_j * ry_mult
        rad = math.radians(float(rng.normal(base_angle * 0.55, 8.0)))
        ctrl = np.array([
            [-rx, ry * 0.42],
            [-rx * 0.08, -ry * 0.95],
            [rx, ry * 0.48],
        ], dtype=np.float64)
        ctrl += rng.normal(0.0, 0.04 * sp, size=ctrl.shape)
        curve = _eval_quad(ctrl[0], ctrl[1], ctrl[2], n=14)
        draw_calligraphic_polyline(
            canvas, _rot_pts(curve, nx, ny, rad), color_rgb, max(0.80, sp * 0.34 * size_j * stroke_mult * fill_w), style, kind="notehead_boomerang"
        )
        if fill_density > 0.90:
            inner = _eval_quad(ctrl[0] * 0.65, ctrl[1] * 0.55, ctrl[2] * 0.65, n=10)
            draw_calligraphic_polyline(
                canvas, _rot_pts(inner, nx, ny, rad), color_rgb, max(0.70, sp * 0.24 * size_j * stroke_mult * fill_w), style, kind="notehead_boomerang"
            )
        return

    if arch == "open_loop":
        # Hurried unclosed cursive spiral / 'e' loop with optional interior slash.
        rx = sp * 0.62 * size_j * rx_mult
        ry = sp * 0.42 * size_j * ry_mult
        rad = math.radians(float(rng.normal(base_angle, 7.5)))
        n_pts = 22
        start_phi = float(rng.uniform(-0.4, 0.4))
        turns = 1.10 + 0.30 * min(1.3, fill_density)
        phis = np.linspace(start_phi, start_phi + turns * 2.0 * math.pi, n_pts)
        shrink = np.linspace(1.05, 0.55, n_pts)
        spiral = np.column_stack((rx * shrink * np.cos(phis), ry * shrink * np.sin(phis)))
        draw_calligraphic_polyline(
            canvas, _rot_pts(spiral, nx, ny, rad), color_rgb, max(0.75, sp * 0.26 * size_j * stroke_mult * fill_w), style, kind="notehead_open_loop"
        )
        if fill_density >= 0.65:
            dash = np.array([[-rx * 0.55, ry * 0.15], [rx * 0.60, -ry * 0.18]], dtype=np.float64)
            draw_calligraphic_polyline(
                canvas, _rot_pts(dash, nx, ny, rad), color_rgb, max(0.70, sp * 0.28 * size_j * stroke_mult * fill_w), style, kind="notehead_open_loop"
            )
        return

    if arch == "zigzag_fill":
        # Wild back-and-forth scribbly Z / M zigzag fill notehead.
        rx = sp * 0.66 * size_j * rx_mult
        ry = sp * 0.44 * size_j * ry_mult
        rad = math.radians(float(rng.normal(base_angle * 0.65, 8.0)))
        n_legs = 2 if fill_density < 0.55 else (3 if fill_density < 1.10 else 4)
        xs_zig = np.linspace(-rx, rx, n_legs + 2)
        ys_zig = np.array([(-ry if i % 2 == 0 else ry) * float(rng.uniform(0.78, 1.08)) for i in range(n_legs + 2)])
        zig = np.column_stack((xs_zig, ys_zig))
        zig += rng.normal(0.0, 0.04 * sp, size=zig.shape)
        draw_calligraphic_polyline(
            canvas, _rot_pts(zig, nx, ny, rad), color_rgb, max(0.75, sp * 0.28 * size_j * stroke_mult * fill_w), style, kind="notehead_zigzag"
        )
        return

    if arch == "broad_nib_lozenge":
        # Calligraphic broad-nib sheared lozenge — compact & solidly filled (never hollow giant parallelograms).
        rx = min(sp * 0.54 * size_j * rx_mult, sp * 0.82)
        ry = min(sp * 0.39 * size_j * ry_mult, sp * 0.36)
        shear = rx * 0.18
        angle_l = float(np.clip(rng.normal(base_angle * 0.28, 3.5), -11.0, 11.0))
        rad = math.radians(angle_l)
        local_style = dict(style)
        local_style["taper_start"] = 0.04
        local_style["taper_end"] = 0.05
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.70)
        local_style["stroke_scale"] = min(float(local_style.get("stroke_scale", 1.0)), 1.45)
        local_style["wobble_px"] = min(float(local_style.get("wobble_px", 0.7)), 0.75)
        local_style["ink_feather"] = min(float(local_style.get("ink_feather", 0.0)), 0.20)
        # Solid interior core so filled lozenge noteheads carry real ink mass and never look hollow
        _loz_fill_x = float(np.clip(fill_w, 0.55, 1.05))
        _loz_fill_y = float(np.clip(fill_w, 0.55, 1.00))
        draw_filled_blob(canvas, nx, ny, rx * 0.96 * _loz_fill_x, ry * 0.96 * _loz_fill_y, angle_l, color_rgb, local_style, hollow=False)
        verts = np.array([
            [-rx + shear, -ry],
            [rx + shear, -ry],
            [rx - shear, ry],
            [-rx - shear, ry],
            [-rx + shear, -ry],
        ], dtype=np.float64)
        verts += rng.normal(0.0, 0.02 * sp, size=verts.shape)
        draw_calligraphic_polyline(
            canvas, _rot_pts(verts, nx, ny, rad), color_rgb, max(0.80, min(sp * 0.20 * size_j * stroke_mult * _loz_fill_y, sp * 0.16)), local_style, kind="notehead_lozenge"
        )
        return

    if arch == "ink_blot":
        # Heavy, irregular, pooled ink-blot notehead with optional satellite lobe.
        rx = min(sp * 0.68 * size_j * rx_mult * float(rng.uniform(0.95, 1.12)), sp * 0.74)
        ry = min(sp * 0.54 * size_j * ry_mult * float(rng.uniform(0.95, 1.12)), sp * 0.46)
        angle = float(rng.normal(base_angle * 0.7, 10.0))
        local_style = dict(style)
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)) + 0.5, 1.1)
        local_style["ink_pooling"] = min(0.85, float(style.get("ink_pooling", 0.2)) + 0.35)
        local_style["stroke_scale"] = min(float(local_style.get("stroke_scale", 1.0)), 1.45)
        local_style["ink_feather"] = min(float(local_style.get("ink_feather", 0.0)), 0.20)
        _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, angle, color_rgb, local_style, rng, fill_density, sp, arch="ink_blot")
        if fill_density >= 0.60:
            lobe_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            lx = nx + rx * 0.35 * math.cos(lobe_ang)
            ly = ny + ry * 0.35 * math.sin(lobe_ang)
            draw_filled_blob(
                canvas,
                lx,
                ly,
                rx * 0.42 * min(1.2, fill_density),
                ry * 0.38 * min(1.2, fill_density),
                angle + float(rng.normal(0.0, 25.0)),
                color_rgb,
                local_style,
                hollow=False,
            )
        return

    if arch == "chevron_wedge":
        # Sharp angular chevron / arrowhead wedge notehead.
        rx = sp * 0.68 * size_j * rx_mult
        ry = sp * 0.44 * size_j * ry_mult
        rad = math.radians(float(rng.normal(base_angle * 0.4, 6.5)))
        outer = np.array([[-rx, -ry], [rx, 0.0], [-rx, ry]], dtype=np.float64)
        outer += rng.normal(0.0, 0.03 * sp, size=outer.shape)
        local_style = dict(style)
        local_style["taper_start"] = 0.06
        local_style["taper_end"] = 0.08
        draw_calligraphic_polyline(
            canvas, _rot_pts(outer, nx, ny, rad), color_rgb, max(0.80, sp * 0.32 * size_j * stroke_mult * fill_w), local_style, kind="notehead_chevron"
        )
        if fill_density >= 0.50:
            inner = np.array([[-rx * 0.78, -ry * 0.45], [rx * 0.55, 0.0], [-rx * 0.78, ry * 0.45]], dtype=np.float64)
            draw_calligraphic_polyline(
                canvas, _rot_pts(inner, nx, ny, rad), color_rgb, max(0.75, sp * 0.30 * size_j * stroke_mult * fill_w), local_style, kind="notehead_chevron"
            )
        if fill_density > 1.10:
            spine = np.array([[-rx * 0.85, 0.0], [rx * 0.65, 0.0]], dtype=np.float64)
            draw_calligraphic_polyline(
                canvas, _rot_pts(spine, nx, ny, rad), color_rgb, max(0.75, sp * 0.34 * size_j * stroke_mult), local_style, kind="notehead_chevron"
            )
        return

    if arch == "teardrop":
        rx = sp * 0.60 * size_j * rx_mult
        ry = sp * 0.43 * size_j * ry_mult
        angle = float(rng.normal(base_angle - 3.0, 6.0))
        _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, angle, color_rgb, style, rng, fill_density, sp, arch="teardrop")
        rad = math.radians(angle)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        tip = np.array([nx + sign * rx * 1.18 * math.cos(rad), ny + sign * rx * 1.18 * math.sin(rad)])
        base = np.array([nx + sign * rx * 0.4 * math.cos(rad), ny + sign * rx * 0.4 * math.sin(rad)])
        draw_calligraphic_polyline(canvas, np.vstack((base, tip)), color_rgb, max(0.65, sp * 0.24 * size_j * stroke_mult * fill_w), style, kind="notehead_flick")
        return

    if arch == "compact":
        rx = sp * 0.50 * size_j * rx_mult * float(rng.uniform(0.92, 1.08))
        ry = sp * 0.43 * size_j * ry_mult * float(rng.uniform(0.92, 1.08))
        angle = float(rng.normal(base_angle + 8.0, 9.0))
        _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, angle, color_rgb, style, rng, fill_density, sp, arch="compact")
        return

    # Default "oval"
    rx = sp * 0.62 * size_j * rx_mult * float(rng.uniform(0.93, 1.08))
    ry = sp * 0.45 * size_j * ry_mult * float(rng.uniform(0.92, 1.08))
    angle = float(rng.normal(base_angle, 6.5))
    _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, angle, color_rgb, style, rng, fill_density, sp, arch="oval")


# ---------------------------------------------------------------------------
# Stems, Flags, Beams & Ledger Lines (52+5 Morphological Archetypes)
# ---------------------------------------------------------------------------


def get_stem_length_multiplier(style: dict) -> float:
    """Return effective stem length multiplier from stem_length_scale & stem_archetype."""
    scale = float(np.clip(style.get("stem_length_scale", 1.0), 0.65, 1.55))
    arch = resolve_stem_archetype(style)
    if arch == "short_stubby":
        scale *= 0.66
    elif arch == "tall_spindly":
        scale *= 1.42
    return float(np.clip(scale, 0.50, 1.85))


def get_beam_spacing_sp(style: dict) -> float:
    """Return inter-beam vertical spacing in staff spaces for multi-beam groups."""
    arch = resolve_beam_archetype(style)
    if arch == "wide_spaced_bars":
        return 0.94
    if arch == "tight_crammed_bars":
        return 0.64
    return 0.72


def _sample_point_along_stem(stem_pts: np.ndarray, frac_from_tip: float) -> np.ndarray:
    """Return (x, y) along stem_pts at fraction `frac_from_tip` in [0, 1] measured from tip (end)."""
    if len(stem_pts) == 0:
        return np.zeros(2, dtype=np.float64)
    if len(stem_pts) == 1:
        return stem_pts[0].copy()
    # stem_pts runs from base (index 0) to tip (index -1)
    t_from_base = float(np.clip(1.0 - frac_from_tip, 0.0, 1.0))
    idx_f = t_from_base * (len(stem_pts) - 1)
    i0 = int(math.floor(idx_f))
    i1 = min(len(stem_pts) - 1, i0 + 1)
    a = idx_f - i0
    return (1.0 - a) * stem_pts[i0] + a * stem_pts[i1]


def _draw_motor_aware_polyline(
    canvas: StrokeCanvas,
    pts: np.ndarray,
    color_rgb: RGBLike,
    base_width: float,
    style: dict,
    kind: str = "generic",
    junction_ts: Optional[Sequence[float]] = None,
    width_profile: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    *,
    sp: float = 10.0,
    allow_motor: bool = True,
    max_bow_px: Optional[float] = None,
    sub_tag: str = "",
) -> None:
    """Emit ``draw_calligraphic_polyline``, routing through Sigma-Lognormal + ZOH when active."""
    if (
        allow_motor
        and bool(style.get("_motor_physics_active", False))
        and str(style.get("_motor_physics_mode", "stem_beam")) in ("stem_beam", "full_kinematics")
        and len(pts) >= 2
    ):
        from .motor_kinematics import make_motor_rng, synthesize_open_stroke

        m_seed = int(style.get("_motor_seed", 0))
        m_sys = int(style.get("_motor_sys_idx", 0))
        m_ev = int(style.get("_motor_ev_idx", 0))
        p0x = int(round(float(pts[0, 0]) * 8.0))
        p0y = int(round(float(pts[0, 1]) * 8.0))
        m_rng = make_motor_rng(m_seed, m_sys, m_ev, f"{kind}_{sub_tag}_{p0x}_{p0y}")
        eff_bow = (min(1.4, 0.08 * sp) if kind == "stem" else (min(1.6, 0.10 * sp) if kind == "beam" else min(1.5, 0.12 * sp)))
        if max_bow_px is not None:
            eff_bow = max_bow_px
        m_pts, m_wp = synthesize_open_stroke(
            pts,
            style.get("_motor_physics_cfg"),
            m_rng,
            pin_endpoints=True,
            max_bow_px=eff_bow,
        )
        eff_wp: Callable[[np.ndarray], np.ndarray] = m_wp
        if width_profile is not None:
            base_wp = width_profile
            eff_wp = lambda u_arr, b_fn=base_wp, mw_fn=m_wp: np.clip(
                np.asarray(b_fn(u_arr), dtype=np.float64) * np.asarray(mw_fn(u_arr), dtype=np.float64),
                0.35,
                3.50,
            )
        draw_calligraphic_polyline(
            canvas,
            m_pts,
            color_rgb,
            base_width,
            style,
            kind=kind,
            junction_ts=junction_ts,
            width_profile=eff_wp,
            motor_synthesized=True,
        )
        return
    draw_calligraphic_polyline(
        canvas,
        pts,
        color_rgb,
        base_width,
        style,
        kind=kind,
        junction_ts=junction_ts,
        width_profile=width_profile,
    )


def _draw_single_flag_archetype(
    canvas: StrokeCanvas,
    arch: str,
    fx: float,
    fy: float,
    sp: float,
    toward_head: float,
    flag_w: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    flag_x_dir: float = 1.0,
) -> None:
    """Draw one of 20 visually distinct handwritten flag archetypes anchored at (fx, fy)."""
    th = float(toward_head)  # +1.0 for stem_up (downward), -1.0 for stem_down (upward)
    x_dir = -1.0 if float(flag_x_dir) < 0.0 else 1.0
    j = lambda s=0.04: float(rng.normal(0.0, s * sp))

    # Round 17A/17B/35: Era-conditioned per-flag tilt, scale & stroke-width micro-warp around stem anchor (fx, fy)
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    if not bool(style.get("is_tablet_stylus", False)):
        _f_seed = (int(round(fx * 16.0)) * 73856093 ^ int(round(fy * 16.0)) * 19349663 ^ 0x35F1A6) & 0x7FFFFFFF
        _f_rng = np.random.default_rng(_f_seed)
        flag_w = max(0.85, flag_w * float(_f_rng.uniform(0.88, 1.14)))
        style = dict(style)
        style["wobble_px"] = max(0.15, float(style.get("wobble_px", 0.7)) * float(_f_rng.uniform(0.80, 1.30)))
        style["nib_angle_deg"] = float(style.get("nib_angle_deg", -38.0)) + float(_f_rng.uniform(-9.0, 9.0))
        _f_extra_sx = float(_f_rng.uniform(0.86, 1.16))
        _f_extra_sy = float(_f_rng.uniform(0.86, 1.16))
        _f_pt_j = 0.050
    else:
        _f_extra_sx = 1.0
        _f_extra_sy = 1.0
        _f_pt_j = 0.025
    if ac_clef > 1e-4:
        f_tilt = math.radians(float(rng.uniform(-5.5, 5.5)) * ac_clef)
        f_scx = (1.0 + float(rng.uniform(-0.07, 0.07)) * ac_clef) * _f_extra_sx
        f_scy = (1.0 + float(rng.uniform(-0.07, 0.07)) * ac_clef) * _f_extra_sy
    elif m_jit > 1e-4:
        f_tilt = math.radians(float(rng.uniform(-m_jit, m_jit)))
        f_scx = _f_extra_sx
        f_scy = _f_extra_sy
    else:
        f_tilt = 0.0
        f_scx = _f_extra_sx
        f_scy = _f_extra_sy
    c_ft, s_ft = math.cos(f_tilt), math.sin(f_tilt)

    def _p(dx_sp: float, dy_sp: float) -> np.ndarray:
        lx = dx_sp * sp * f_scx * x_dir
        ly = dy_sp * sp * th * f_scy
        rx = lx * c_ft - ly * s_ft
        ry = lx * s_ft + ly * c_ft
        return np.array([fx + rx + j(_f_pt_j), fy + ry + j(_f_pt_j)], dtype=np.float64)

    def _dcp_flag(
        _c: StrokeCanvas,
        _pts: np.ndarray,
        _col: RGBLike,
        _w: float,
        _st: dict,
        kind: str = "flag",
        junction_ts: Optional[Sequence[float]] = None,
        width_profile: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        _draw_motor_aware_polyline(
            _c, _pts, _col, _w, _st, kind=kind, junction_ts=junction_ts, width_profile=width_profile, sp=sp, sub_tag=arch
        )

    if arch == "classic_droop":
        # Traditional graceful S-curve droop tapering gently inward.
        fpts = _eval_cubic(_p(0.0, 0.0), _p(0.82, 0.30), _p(1.12, 0.85), _p(0.36, 1.48), n=16)
        _dcp_flag(canvas, fpts, color_rgb, flag_w, style, kind="flag")

    elif arch == "baroque_curl":
        # Ornate 18th-century coiled scroll curling back inward at the tail.
        ctrl = np.vstack([
            _p(0.0, 0.0),
            _p(0.75, 0.14),
            _p(1.18, 0.65),
            _p(0.88, 1.28),
            _p(0.28, 1.18),
            _p(0.46, 0.78),
        ])
        fpts = _eval_catmull_rom(ctrl, samples_per_seg=7)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.05, style, kind="flag")

    elif arch == "sharp_angular_7":
        # Crisp straight horizontal bar with sharp 7-corner bend dropping diagonally.
        fpts = np.vstack([
            _p(0.0, 0.0),
            _p(0.98, 0.04),
            _p(0.28, 1.40),
        ])
        local_style = dict(style)
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.45)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.05, local_style, kind="flag")

    elif arch == "hurried_slash":
        # Fast sweeping diagonal pen slash shooting boldly out-and-down.
        fpts = _eval_quad(_p(0.0, 0.0), _p(0.84, 0.56), _p(1.56, 1.50), n=14)
        local_style = dict(style)
        local_style["taper_end"] = 0.28
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.12, local_style, kind="flag")

    elif arch == "tiny_flick":
        # Minimalist short stubby flick.
        fpts = _eval_quad(_p(0.0, 0.0), _p(0.28, 0.14), _p(0.46, 0.44), n=9)
        _dcp_flag(canvas, fpts, color_rgb, max(0.80, flag_w * 0.74), style, kind="flag")

    elif arch == "long_dramatic_s":
        # Tall sweeping flamboyant S-curve descending far down the stem.
        ctrl = np.vstack([
            _p(0.0, 0.0),
            _p(1.05, 0.35),
            _p(1.38, 1.05),
            _p(0.45, 1.65),
            _p(0.92, 2.20),
        ])
        fpts = _eval_catmull_rom(ctrl, samples_per_seg=8)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.05, style, kind="flag")

    elif arch == "closed_loop_flourish":
        # Pen loops completely around forming a visible closed eyelet before flicking out.
        ctrl = np.vstack([
            _p(0.0, 0.0),
            _p(0.95, 0.12),
            _p(1.02, 0.88),
            _p(0.28, 1.12),
            _p(0.06, 0.56),
            _p(0.55, 0.22),
            _p(1.10, 0.96),
        ])
        fpts = _eval_catmull_rom(ctrl, samples_per_seg=7)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 0.92, style, kind="flag")

    elif arch == "broad_nib_pennant":
        # Bold triangular pennant-shaped calligraphic flag (thick upper + angled lower fill).
        local_style = dict(style)
        local_style["taper_start"] = 0.03
        local_style["taper_end"] = 0.24
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.72)
        upper = _eval_quad(_p(0.0, 0.0), _p(0.62, 0.22), _p(1.22, 0.92), n=12)
        lower = _eval_quad(_p(0.0, 0.42), _p(0.55, 0.46), _p(1.18, 0.92), n=12)
        _dcp_flag(canvas, upper, color_rgb, flag_w * 1.72, local_style, kind="flag")
        _dcp_flag(canvas, lower, color_rgb, flag_w * 1.35, local_style, kind="flag")

    elif arch == "detached_tick":
        # Floating tick mark visibly separated from the stem by a clear gap.
        fpts = _eval_quad(_p(0.30, 0.06), _p(0.76, 0.34), _p(1.16, 0.96), n=11)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.02, style, kind="flag")

    elif arch == "wide_horizontal_wing":
        # Long, nearly horizontal wing stretching far right with gentle camber.
        fpts = _eval_cubic(_p(0.0, 0.0), _p(0.65, -0.14), _p(1.30, 0.16), _p(1.82, 0.46), n=16)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.08, style, kind="flag")

    elif arch == "steep_vertical_drop":
        # Hugs tightly close to the stem and plunges almost vertically downward.
        fpts = _eval_cubic(_p(0.0, 0.0), _p(0.50, 0.18), _p(0.48, 1.10), _p(0.28, 1.85), n=16)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 0.95, style, kind="flag")

    elif arch == "zigzag_frantic":
        # Nervous 3-corner zigzag lightning-bolt flag.
        fpts = np.vstack([
            _p(0.0, 0.0),
            _p(0.80, 0.22),
            _p(0.32, 0.72),
            _p(1.18, 1.18),
        ])
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 0.96, style, kind="flag")

    elif arch == "hooked_j_tail":
        # Sweeps down-right then hooks sharply back UPWARD at the outer tip like a fishhook/J.
        ctrl = np.vstack([
            _p(0.0, 0.0),
            _p(0.52, 0.48),
            _p(0.92, 1.24),
            _p(1.26, 1.06),
            _p(1.32, 0.58),
        ])
        fpts = _eval_catmull_rom(ctrl, samples_per_seg=7)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 0.98, style, kind="flag")

    elif arch == "calligraphic_ribbon":
        # High-contrast italic ribbon: thin hairline entry, ultra-thick diagonal body, fine exit.
        entry = _eval_quad(_p(0.0, 0.0), _p(0.32, 0.04), _p(0.58, 0.24), n=8)
        body = _eval_quad(_p(0.52, 0.20), _p(0.92, 0.58), _p(0.84, 1.02), n=10)
        exit_tail = _eval_quad(_p(0.84, 1.00), _p(0.62, 1.32), _p(0.26, 1.48), n=8)
        local_style = dict(style)
        local_style["nib_angle_deg"] = 46.0
        local_style["nib_min_ratio"] = 0.20
        _dcp_flag(canvas, entry, color_rgb, max(0.75, flag_w * 0.58), local_style, kind="flag")
        _dcp_flag(canvas, body, color_rgb, flag_w * 1.90, local_style, kind="flag")
        _dcp_flag(canvas, exit_tail, color_rgb, max(0.75, flag_w * 0.55), local_style, kind="flag")

    elif arch == "stubby_wedge":
        # Short, very thick blunt chisel wedge block.
        fpts = np.vstack([_p(0.0, 0.04), _p(0.36, 0.28), _p(0.70, 0.62)])
        local_style = dict(style)
        local_style["taper_start"] = 0.02
        local_style["taper_end"] = 0.02
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.86)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.88, local_style, kind="flag")

    elif arch == "double_back_loop":
        # Figure-8 / double-reverse loop sweeping out, back toward stem, then out again.
        ctrl = np.vstack([
            _p(0.0, 0.0),
            _p(0.92, 0.14),
            _p(0.32, 0.66),
            _p(1.08, 0.96),
            _p(0.58, 1.52),
        ])
        fpts = _eval_catmull_rom(ctrl, samples_per_seg=7)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 0.94, style, kind="flag")

    elif arch == "feathered_sweep":
        # Multi-strand sketchy feathered tail: main sweep plus 2 splayed feather wisps.
        main_c = _eval_cubic(_p(0.0, 0.0), _p(0.75, 0.25), _p(1.12, 0.72), _p(0.88, 1.38), n=14)
        wisp1 = _eval_quad(_p(0.12, 0.12), _p(0.88, 0.34), _p(1.36, 0.96), n=10)
        wisp2 = _eval_quad(_p(0.06, 0.24), _p(0.64, 0.66), _p(0.56, 1.54), n=10)
        _dcp_flag(canvas, main_c, color_rgb, flag_w * 1.02, style, kind="flag")
        _dcp_flag(canvas, wisp1, color_rgb, max(0.7, flag_w * 0.48), style, kind="flag")
        _dcp_flag(canvas, wisp2, color_rgb, max(0.7, flag_w * 0.48), style, kind="flag")

    elif arch == "flat_bar_flag":
        # Dead-flat horizontal mini-beam stub.
        fpts = np.vstack([_p(0.0, 0.0), _p(0.55, 0.03), _p(1.08, 0.08)])
        local_style = dict(style)
        local_style["taper_start"] = 0.03
        local_style["taper_end"] = 0.04
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.80)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.58, local_style, kind="flag")

    elif arch == "reverse_kick":
        # Shoots upward/away from notehead first, then kicks sharply back down-right.
        ctrl = np.vstack([
            _p(0.0, 0.0),
            _p(0.52, -0.34),
            _p(0.92, 0.10),
            _p(1.14, 1.08),
        ])
        fpts = _eval_catmull_rom(ctrl, samples_per_seg=7)
        _dcp_flag(canvas, fpts, color_rgb, flag_w * 1.04, style, kind="flag")

    else:  # "minimal_dot_tail"
        # Delicate hairline curve terminating in a bold filled ink bead/dot at the tip.
        end_pt = _p(0.94, 0.88)
        fpts = _eval_quad(_p(0.0, 0.0), _p(0.68, 0.14), end_pt, n=12)
        _dcp_flag(canvas, fpts, color_rgb, max(0.65, flag_w * 0.56), style, kind="flag")
        dot_r = max(1.5, sp * 0.25)
        draw_filled_blob(
            canvas,
            float(end_pt[0]),
            float(end_pt[1]),
            dot_r,
            dot_r * float(rng.uniform(0.88, 1.12)),
            float(rng.uniform(-25.0, 25.0)),
            color_rgb,
            style,
            hollow=False,
        )


def draw_stem_and_flag(
    canvas: StrokeCanvas,
    x: float,
    y0: float,
    y1: float,
    sp: float,
    flags: int,
    stem_up: bool,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    beamed: bool = False,
    scale_length: bool = True,
    beam_tip_dx: float = 0.0,
) -> None:
    """Draw a polymorphic handwritten stem (18 archetypes) and flags (20 archetypes)."""
    stem_arch = resolve_stem_archetype(style)
    flag_arch = resolve_flag_archetype(style)

    base_w = max(0.85, sp * float(style.get("stem_width_ratio", 0.135)))
    head_dir = 1.0 if stem_up else -1.0  # +1 down toward head, -1 up toward head
    tip_dir = -head_dir  # -1 up toward tip, +1 down toward tip

    from .styles import resolve_ductus_param

    dy_raw = y1 - y0
    if scale_length and not beamed:
        len_mult = get_stem_length_multiplier(style)
        y1_eff = y0 + dy_raw * len_mult
    else:
        y1_eff = y1

    len_jit_frac = float(np.clip(resolve_ductus_param(style, "stem_len_jitter_frac", 0.03), 0.0, 0.28))
    if not beamed and len_jit_frac > 0.035:
        y1_eff = y0 + (y1_eff - y0) * float(np.clip(1.0 + rng.normal(0.0, len_jit_frac), 0.68, 1.38))

    dy = y1_eff - y0
    L = max(sp * 0.8, abs(dy))

    # Base attachment & tip coordinates
    ax = x + float(rng.normal(0.0, 0.04 * sp))
    ay = y0 + float(rng.normal(0.0, 0.04 * sp))
    slant_deg = (
        float(style.get("slant_deg", 0.0))
        + float(style.get("_page_stem_slant_bias", 0.0))
        + float(rng.normal(0.0, 3.2))
    )
    base_lean = -dy * math.tan(math.radians(float(np.clip(slant_deg, -13.0, 13.0)))) * 0.90
    tip_x = ax + (float(beam_tip_dx) if beamed else base_lean) + float(rng.normal(0.0, 0.04 * sp))
    tip_y = y1_eff + (0.0 if beamed else tip_dir * float(rng.uniform(-0.03, 0.09)) * sp)

    if beamed:
        over_sp = float(np.clip(resolve_ductus_param(style, "beam_junction_overshoot_sp", 0.0), 0.0, 0.42))
        gap_prob = float(np.clip(resolve_ductus_param(style, "beam_junction_gap_prob", 0.0), 0.0, 0.45))
        if gap_prob > 0.0 and float(rng.random()) < gap_prob:
            tip_y = y1_eff - tip_dir * float(rng.uniform(0.08, 0.28)) * sp
        elif over_sp > 0.0 and float(rng.random()) < 0.55:
            tip_y = y1_eff + tip_dir * float(rng.uniform(0.25, 1.0)) * over_sp * sp

    local_style = dict(style)
    stem_w = base_w
    # Round 37/38 (Tier-4a/4b): medium-conditioned stem-notehead junction & terminal physics
    # (quill/dip-pen: tapered lift [0.16, 0.30]; modern ballpoint/fineliner/felt/pencil: flat terminals <=0.07!)
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _st_seed = (int(round(x * 16.0)) * 73856093 ^ int(round(y0 * 16.0)) * 19349663 ^ 0x3757E4) & 0x7FFFFFFF
        _st_rng = np.random.default_rng(_st_seed)
        ax = ax + float(_st_rng.uniform(-0.06, 0.06)) * sp
        # Round 40: firm stem-to-notehead ink bridge (overlaps cleanly into notehead body, zero 1px gap!)
        ay = ay + float(_st_rng.uniform(-0.03, 0.08)) * sp * head_dir
        # Round 48: subtle unbeamed stem-length (±8%) & organic wrist-tilt (±3.6 deg) drift
        if not beamed and scale_length:
            _len_r48 = float(_st_rng.uniform(0.92, 1.09))
            tip_y = ay + (tip_y - ay) * _len_r48
            _tilt_r48 = math.radians(float(_st_rng.uniform(-3.6, 3.6)))
            tip_x = tip_x - (tip_y - ay) * math.tan(_tilt_r48)
        if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4:
            # Round 55: delicate vertical stem balance (0.90x, legibility floor >= 1.15px when sp >= 9)
            stem_w = max(1.15 if sp >= 9.0 else 0.75, stem_w * 0.90 * float(_st_rng.uniform(0.90, 1.12)))
            local_style["taper_start"] = float(_st_rng.uniform(0.08, 0.18))
            local_style["taper_end"] = float(_st_rng.uniform(0.16, 0.30))
            _root_prob = 0.80
            _root_len_rng = (0.55, 0.95)
            _root_w_rng = (1.22, 1.50)
            _root_lean_deg = 6.0
        else:
            stem_w = max(1.15 if sp >= 9.0 else 0.75, stem_w * 0.90 * float(_st_rng.uniform(0.93, 1.08)))
            local_style["taper_start"] = float(_st_rng.uniform(0.02, 0.05))
            local_style["taper_end"] = float(_st_rng.uniform(0.03, 0.07))
            _root_prob = 0.62
            _root_len_rng = (0.45, 0.80)
            _root_w_rng = (1.12, 1.36)
            _root_lean_deg = 4.5

        # Round 43 (Wave 5 glyph_self_sim): authentic calligraphic notehead-to-stem root ink-pool
        # When the pen turns from notehead into vertical stem, ink pools slightly thicker over the first
        # 0.45-0.95 sp and tapers smoothly back to stem width -> preserves L/P/d/b connectivity at 1400px!
        if stem_arch not in ("hairline_needle", "detached_gap", "tapered_quill", "whip_taper") and float(_st_rng.random()) < _root_prob:
            _r_len = min(L * 0.42, sp * float(_st_rng.uniform(*_root_len_rng)))
            _frac = _r_len / max(L, 1e-3)
            _r_lean = _r_len * math.tan(math.radians(float(_st_rng.uniform(-_root_lean_deg, _root_lean_deg))))
            _rx0 = ax
            _ry0 = ay + 0.06 * sp * head_dir
            _rx1 = ax + (tip_x - ax) * _frac + _r_lean
            _ry1 = ay + (tip_y - ay) * _frac
            _rmid = np.array([
                0.5 * (_rx0 + _rx1) + float(_st_rng.uniform(-0.04, 0.04)) * sp,
                0.5 * (_ry0 + _ry1),
            ], dtype=np.float64)
            _root_pts = _eval_quad(np.array([_rx0, _ry0]), _rmid, np.array([_rx1, _ry1]), n=8)
            _root_w = max(1.0, stem_w * float(_st_rng.uniform(*_root_w_rng)))
            _root_st = dict(local_style)
            _root_st["taper_start"] = 0.02
            _root_st["taper_end"] = 0.06
            draw_calligraphic_polyline(
                canvas,
                _root_pts,
                color_rgb,
                _root_w,
                _root_st,
                kind="stem_root",
                width_profile=lambda t_arr: 1.0 - 0.50 * t_arr,
            )

    # ------------------------------------------------------------------
    # 18 Stem Archetypes
    # ------------------------------------------------------------------
    def _dcp_stem(
        _c: StrokeCanvas,
        _pts: np.ndarray,
        _col: RGBLike,
        _w: float,
        _st: dict,
        kind: str = "stem",
        width_profile: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        _draw_motor_aware_polyline(
            _c, _pts, _col, _w, _st, kind=kind, width_profile=width_profile, sp=sp, sub_tag=stem_arch
        )

    if stem_arch == "straight_classic":
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.65)
        mid = np.array([0.5 * (ax + tip_x) + float(rng.normal(0.0, 0.035 * sp)), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=12)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "hairline_needle":
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.35)
        local_style["taper_end"] = 0.26
        stem_w = max(0.55, base_w * 0.42)
        mid = np.array([0.5 * (ax + tip_x), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=12)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "heavy_thick":
        local_style["taper_start"] = 0.02
        local_style["taper_end"] = 0.02
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.80)
        stem_w = max(1.6, base_w * 2.05)
        mid = np.array([0.5 * (ax + tip_x) + float(rng.normal(0.0, 0.04 * sp)), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=12)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "tapered_quill":
        # Thick at notehead base, tapering smoothly in a single pass to a needle-sharp tip.
        mid = np.array([0.5 * (ax + tip_x) + float(rng.normal(0.0, 0.04 * sp)), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=18)
        s_taper = dict(local_style)
        s_taper["taper_start"] = 0.04
        s_taper["taper_end"] = 0.28
        _dcp_stem(
            canvas,
            stem_pts,
            color_rgb,
            base_w,
            s_taper,
            kind="stem",
            width_profile=lambda t_arr: 1.85 - 1.40 * (t_arr ** 0.85),
        )

    elif stem_arch == "bowed_right":
        mid = np.array([0.5 * (ax + tip_x) + 0.50 * sp, 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=16)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w * 1.05, local_style, kind="stem")

    elif stem_arch == "bowed_left":
        mid = np.array([0.5 * (ax + tip_x) - 0.50 * sp, 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=16)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w * 1.05, local_style, kind="stem")

    elif stem_arch == "s_curve_flex":
        p0 = np.array([ax, ay])
        p3 = np.array([tip_x, tip_y])
        p1 = np.array([ax + 0.44 * sp, ay + 0.33 * (tip_y - ay)])
        p2 = np.array([tip_x - 0.44 * sp, ay + 0.67 * (tip_y - ay)])
        stem_pts = _eval_cubic(p0, p1, p2, p3, n=18)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w * 1.02, local_style, kind="stem")

    elif stem_arch == "short_stubby":
        local_style["taper_start"] = 0.04
        local_style["taper_end"] = 0.04
        stem_w = base_w * 1.32
        mid = np.array([0.5 * (ax + tip_x), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=12)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "tall_spindly":
        stem_w = max(0.65, base_w * 0.72)
        sway = float(rng.uniform(-0.14, 0.14)) * sp
        mid = np.array([0.5 * (ax + tip_x) + sway, 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=16)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "steep_forward_slant":
        # Strong forward italic lean (top right, bottom left).
        shift = 0.36 * L * (1.0 if stem_up else -1.0)
        if beamed:
            ax_s = tip_x - shift
            tip_x_s = tip_x
        else:
            ax_s = ax
            tip_x_s = ax + shift
        mid = np.array([0.5 * (ax_s + tip_x_s), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax_s, ay]), mid, np.array([tip_x_s, tip_y]), n=14)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "back_slant_lefty":
        # Strong backward left-handed lean (top left, bottom right).
        shift = -0.36 * L * (1.0 if stem_up else -1.0)
        if beamed:
            ax_s = tip_x - shift
            tip_x_s = tip_x
        else:
            ax_s = ax
            tip_x_s = ax + shift
        mid = np.array([0.5 * (ax_s + tip_x_s), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax_s, ay]), mid, np.array([tip_x_s, tip_y]), n=14)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "detached_gap":
        # Visible pen-lift gap between notehead and stem base.
        ay_gap = ay + tip_dir * (0.64 * sp)
        mid = np.array([0.5 * (ax + tip_x), 0.5 * (ay_gap + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay_gap]), mid, np.array([tip_x, tip_y]), n=12)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "center_piercing":
        # Stem shifted horizontally into the center of the notehead, piercing through it.
        cx_shift = (-0.48 if stem_up else 0.48) * sp
        ax_c = ax + cx_shift
        tip_x_c = tip_x if beamed else (tip_x + cx_shift)
        ay_c = ay + head_dir * (0.24 * sp)
        mid = np.array([0.5 * (ax_c + tip_x_c), 0.5 * (ay_c + tip_y)])
        stem_pts = _eval_quad(np.array([ax_c, ay_c]), mid, np.array([tip_x_c, tip_y]), n=12)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w * 1.05, local_style, kind="stem")

    elif stem_arch == "overshoot_notehead":
        # Stem hastily overshoots past the notehead by ~0.82 sp.
        ay_over = ay + head_dir * (0.82 * sp)
        mid = np.array([0.5 * (ax + tip_x), 0.5 * (ay_over + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay_over]), mid, np.array([tip_x, tip_y]), n=14)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w, local_style, kind="stem")

    elif stem_arch == "tremor_shaky":
        # High-frequency jagged/wavering hand tremor along the entire stem.
        local_style["tremor_px"] = max(2.8, float(style.get("tremor_px", 0.2)))
        local_style["wobble_px"] = max(2.2, float(style.get("wobble_px", 0.7)))
        n_seg = 16
        ts = np.linspace(0.0, 1.0, n_seg)
        xs = ax + (tip_x - ax) * ts
        ys = ay + (tip_y - ay) * ts
        # Alternating high-frequency hand shake + random perturbation
        jitter_x = np.array([((-1.0) ** i) * 0.16 * sp for i in range(n_seg)]) + rng.normal(0.0, 0.10 * sp, size=n_seg)
        jitter_x[0] *= 0.25
        jitter_x[-1] *= 0.25 if beamed else 0.65
        stem_pts = np.column_stack((xs + jitter_x, ys))
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w * 0.96, local_style, kind="stem")

    elif stem_arch == "double_stroke_sketch":
        # Sketchy composer double-pass stem: two slightly offset, lightly diverging strokes.
        sep = 0.15 * sp
        mid1 = np.array([0.5 * (ax + tip_x) - sep * 0.8, 0.5 * (ay + tip_y)])
        mid2 = np.array([0.5 * (ax + tip_x) + sep * 1.1, 0.5 * (ay + tip_y)])
        pts1 = _eval_quad(np.array([ax - sep * 0.6, ay]), mid1, np.array([tip_x - sep * 0.3, tip_y]), n=12)
        pts2 = _eval_quad(
            np.array([ax + sep * 0.7, ay + tip_dir * 0.12 * sp]),
            mid2,
            np.array([tip_x + sep * 0.6, tip_y - tip_dir * (0.0 if beamed else 0.16 * sp)]),
            n=12,
        )
        stem_pts = pts1
        _dcp_stem(canvas, pts1, color_rgb, max(0.7, stem_w * 0.80), local_style, kind="stem")
        _dcp_stem(canvas, pts2, color_rgb, max(0.7, stem_w * 0.74), local_style, kind="stem")

    elif stem_arch == "flared_base":
        # Stem widens into a distinct flared triangular foot / serif at the notehead attachment.
        mid = np.array([0.5 * (ax + tip_x), 0.5 * (ay + tip_y)])
        stem_pts = _eval_quad(np.array([ax, ay]), mid, np.array([tip_x, tip_y]), n=14)
        _dcp_stem(canvas, stem_pts, color_rgb, stem_w * 0.95, local_style, kind="stem")
        foot_y = ay + tip_dir * (0.78 * sp)
        left_flare = np.array([[ax - 0.28 * sp, ay], [ax, foot_y]], dtype=np.float64)
        right_flare = np.array([[ax + 0.28 * sp, ay], [ax, foot_y]], dtype=np.float64)
        base_bar = np.array([[ax - 0.26 * sp, ay], [ax + 0.26 * sp, ay]], dtype=np.float64)
        _dcp_stem(canvas, left_flare, color_rgb, stem_w * 1.25, local_style, kind="stem")
        _dcp_stem(canvas, right_flare, color_rgb, stem_w * 1.25, local_style, kind="stem")
        _dcp_stem(canvas, base_bar, color_rgb, stem_w * 1.15, local_style, kind="stem")

    else:  # "whip_taper"
        # Firm lower stem that whips outward at the tip with a single-pass razor taper.
        whip_dx = (0.38 if not beamed else 0.16) * sp
        p0 = np.array([ax, ay])
        p1 = np.array([ax - 0.08 * sp, ay + 0.45 * (tip_y - ay)])
        p2 = np.array([tip_x - 0.14 * sp, ay + 0.78 * (tip_y - ay)])
        p3 = np.array([tip_x + whip_dx, tip_y])
        stem_pts = _eval_cubic(p0, p1, p2, p3, n=18)
        s_tip = dict(local_style)
        s_tip["taper_start"] = 0.05
        s_tip["taper_end"] = 0.32
        _dcp_stem(
            canvas,
            stem_pts,
            color_rgb,
            stem_w,
            s_tip,
            kind="stem",
            width_profile=lambda t_arr: 1.22 - 0.72 * (t_arr ** 1.6),
        )

    # ------------------------------------------------------------------
    # 20 Flag Archetypes (for unbeamed 8th / 16th / 32nd+ notes)
    # ------------------------------------------------------------------
    n_flags = max(0, int(flags))
    if n_flags == 0:
        return

    flag_w = max(1.0, sp * float(style.get("flag_width_ratio", 0.22)))
    if flag_arch in ("tiny_flick", "stubby_wedge", "flat_bar_flag", "minimal_dot_tail"):
        flag_spacing = sp * float(rng.uniform(0.56, 0.66))
    elif flag_arch in ("long_dramatic_s", "closed_loop_flourish", "baroque_curl"):
        flag_spacing = sp * float(rng.uniform(0.68, 0.80))
    else:
        flag_spacing = sp * float(rng.uniform(0.60, 0.74))

    if n_flags >= 4:
        flag_spacing = min(flag_spacing, max(sp * 0.36, (L * 0.82) / max(1, n_flags)))

    # Wave A-3: optional left-side down-stem flag & connected multi-flag zig-zag/looped stroke
    flag_left_p = float(np.clip(style.get("flag_left_on_downstem_prob", 0.0) or 0.0, 0.0, 1.0))
    flag_x_dir = -1.0 if ((not stem_up) and flag_left_p > 0.0 and float(rng.random()) < flag_left_p) else 1.0

    conn_p = float(np.clip(style.get("multi_flag_connected_prob", 0.0) or 0.0, 0.0, 1.0))
    if n_flags >= 2 and conn_p > 0.0 and float(rng.random()) < conn_p:
        anchors: List[np.ndarray] = []
        for i in range(n_flags):
            frac = min(0.86 if n_flags >= 4 else 0.75, (i * flag_spacing) / max(sp * 1.2, L))
            anc = _sample_point_along_stem(stem_pts, frac)
            anchors.append(
                np.array(
                    [float(anc[0]) + float(rng.normal(0.0, 0.02 * sp)), float(anc[1]) + float(rng.normal(0.0, 0.02 * sp))],
                    dtype=np.float64,
                )
            )
        use_looped = bool(rng.random() < 0.5)
        ctrl_pts: List[np.ndarray] = []
        for i, anc in enumerate(anchors):
            outer_dx = sp * float(rng.uniform(0.92, 1.24)) * flag_x_dir
            drop_y = sp * float(rng.uniform(0.32, 0.56)) * head_dir
            ctrl_pts.append(anc)
            ctrl_pts.append(anc + np.array([outer_dx, drop_y], dtype=np.float64))
            if i < n_flags - 1:
                nxt = anchors[i + 1]
                if use_looped:
                    # Smooth cursive return loop sweeping back toward the next anchor
                    ctrl_pts.append(
                        np.array(
                            [
                                nxt[0] + outer_dx * 0.42,
                                0.5 * (anc[1] + drop_y + nxt[1]),
                            ],
                            dtype=np.float64,
                        )
                    )
            else:
                # Final trailing tail flick
                tail_dx = sp * float(rng.uniform(0.45, 0.78)) * flag_x_dir
                tail_dy = sp * float(rng.uniform(0.88, 1.26)) * head_dir
                ctrl_pts.append(anc + np.array([tail_dx, tail_dy], dtype=np.float64))
        arr_ctrl = np.vstack(ctrl_pts)
        conn_path = _eval_catmull_rom(arr_ctrl, samples_per_seg=7) if use_looped else arr_ctrl
        conn_style = dict(style)
        conn_style["taper_end"] = max(float(style.get("taper_end", 0.12)), 0.22)
        _draw_motor_aware_polyline(canvas, conn_path, color_rgb, flag_w * 0.96, conn_style, kind="flag", sp=sp, sub_tag="conn_flag")
        return

    for i in range(n_flags):
        # Anchor each flag cleanly onto the actual stem polyline (so slanted/bowed stems stay attached)
        frac = min(0.86 if n_flags >= 4 else 0.75, (i * flag_spacing) / max(sp * 1.2, L))
        anchor = _sample_point_along_stem(stem_pts, frac)
        fx = float(anchor[0]) + float(rng.normal(0.0, 0.025 * sp))
        fy = float(anchor[1]) + float(rng.normal(0.0, 0.025 * sp))
        _draw_single_flag_archetype(
            canvas=canvas,
            arch=flag_arch,
            fx=fx,
            fy=fy,
            sp=sp,
            toward_head=head_dir,
            flag_w=flag_w,
            color_rgb=color_rgb,
            style=style,
            rng=rng,
            flag_x_dir=flag_x_dir,
        )


def draw_fused_cursive_notehead_stem(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    stem_dir: int,
    stem_len: float,
    n_flags: int,
    color_rgb: RGBLike,
    style: dict,
    motor_rng: np.random.Generator,
    *,
    attach_frac: float = 0.52,
    stem_slant_dx: float = 0.0,
    motor_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Draw a continuous single-stroke ``"9"``/``"d"`` ballistic notehead+stem gesture.

    Re-centers ONLY the notehead subarc centroid within ``+-0.024 * sp`` of ``(cx, cy)``.
    If ``n_flags >= 1``, anchors flags onto the actual synthesized stem tip.
    """
    from .motor_kinematics import synthesize_cursive_notehead_stem_loop

    sdir = 1 if int(stem_dir) >= 0 else -1
    head_dir = 1.0 if sdir == 1 else -1.0
    stem_w = max(0.85, sp * float(style.get("stem_width_ratio", 0.135)))
    size_scale = float(style.get("notehead_scale", 1.0))
    aspect = float(np.clip(float(style.get("notehead_aspect", 1.0)), 0.55, 1.85))
    angle_deg = float(style.get("notehead_angle_deg", -24.0))
    cfg = motor_cfg if motor_cfg is not None else style.get("_motor_physics_cfg")

    loop = synthesize_cursive_notehead_stem_loop(
        hx=float(cx),
        ny=float(cy),
        sp=float(sp),
        stem_dir=sdir,
        stem_len=float(stem_len),
        cfg=cfg,
        rng=motor_rng,
        attach_frac=float(attach_frac),
        stem_slant_dx=float(stem_slant_dx),
        size_scale=size_scale,
        aspect=aspect,
        angle_deg=angle_deg,
    )
    local_style = dict(style)
    local_style["taper_start"] = 0.01
    local_style["taper_end"] = float(motor_rng.uniform(0.05, 0.11))
    # Prevent narrow nib modulation from leaving hollow pinholes inside the filled head loop
    local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.78)
    draw_calligraphic_polyline(
        canvas,
        loop["pts"],
        color_rgb,
        stem_w,
        local_style,
        kind="notehead",
        width_profile=loop["width_profile"],
        motor_synthesized=True,
    )

    flags_n = max(0, int(n_flags))
    if flags_n >= 1:
        flag_arch = resolve_flag_archetype(style)
        flag_w = max(1.0, sp * float(style.get("flag_width_ratio", 0.22)))
        stem_pts = loop["pts"][int(loop["stem_start"]) :]
        l_stem = max(sp * 0.8, abs(float(loop["tip_y"]) - float(loop["head_cy"])))
        flag_spacing = sp * float(motor_rng.uniform(0.60, 0.72))
        if flags_n >= 4:
            flag_spacing = min(flag_spacing, max(sp * 0.36, (l_stem * 0.82) / max(1, flags_n)))
        flag_left_p = float(np.clip(style.get("flag_left_on_downstem_prob", 0.0) or 0.0, 0.0, 1.0))
        flag_x_dir = -1.0 if (sdir == -1 and flag_left_p > 0.0 and float(motor_rng.random()) < flag_left_p) else 1.0
        for i in range(flags_n):
            frac = min(0.86 if flags_n >= 4 else 0.75, (i * flag_spacing) / max(sp * 1.2, l_stem))
            anchor = _sample_point_along_stem(stem_pts, frac)
            fx = float(anchor[0])
            fy = float(anchor[1])
            _draw_single_flag_archetype(
                canvas=canvas,
                arch=flag_arch,
                fx=fx,
                fy=fy,
                sp=sp,
                toward_head=head_dir,
                flag_w=flag_w,
                color_rgb=color_rgb,
                style=style,
                rng=motor_rng,
                flag_x_dir=flag_x_dir,
            )

    return loop


def compute_beam_geometry(
    grp_items: Sequence[Tuple[float, float, float, int, str]],
    sp: float,
    style: dict,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Compute beam endpoint (y0, y1), parabolic curve sag, and secondary-beam tilt.

    Supports all 10 ``BEAM_SLOPE_STYLES`` so beams vary from flat horizontal to steep
    contours, exaggerated swoops, reverse quirks, concave valleys, convex arches,
    stepped secondary tilts, high floating beams, and tight low-hugging beams.

    ``grp_items`` is a sequence of ``(stem_x, far_y, tip_y, stem_dir, duration_kind)``.
    """
    x0, _, y0_raw, sdir, _ = grp_items[0]
    x1, _, y1_raw, _, _ = grp_items[-1]
    x0 = float(x0)
    x1 = float(x1)
    y0_raw = float(y0_raw)
    y1_raw = float(y1_raw)
    sdir = int(sdir)
    dx_span = max(1e-3, x1 - x0)
    raw_dy = y1_raw - y0_raw

    slope_style = resolve_beam_slope_style(style)
    curve_sag_px = 0.0
    secondary_tilt_px = 0.0

    if slope_style == "horizontal_flat":
        dy = 0.0
        y0 = y0_raw
        y1 = y0_raw
    elif slope_style == "engraver_gentle":
        max_dy = min(sp * 1.15, dx_span * 0.18)
        dy = max(-max_dy, min(max_dy, raw_dy * 0.65))
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "steep_contour":
        max_dy = min(sp * 3.4, dx_span * 0.58)
        dy = max(-max_dy, min(max_dy, raw_dy * 1.05))
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "exaggerated_swoop":
        max_dy = min(sp * 4.4, dx_span * 0.75)
        if abs(raw_dy) < 0.25 * sp:
            dy = -0.75 * sp * sdir
        else:
            dy = max(-max_dy, min(max_dy, raw_dy * 1.50))
        curve_sag_px = -0.34 * sp * sdir
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "reverse_quirk":
        max_dy = min(sp * 2.2, dx_span * 0.38)
        if abs(raw_dy) < 0.25 * sp:
            dy = 0.65 * sp * sdir
        else:
            dy = max(-max_dy, min(max_dy, -raw_dy * 0.72))
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "concave_valley":
        max_dy = min(sp * 1.4, dx_span * 0.22)
        dy = max(-max_dy, min(max_dy, raw_dy * 0.55))
        curve_sag_px = 0.62 * sp * sdir
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "convex_arch":
        max_dy = min(sp * 1.4, dx_span * 0.22)
        dy = max(-max_dy, min(max_dy, raw_dy * 0.55))
        curve_sag_px = -0.68 * sp * sdir
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "stepped_secondary_tilt":
        max_dy = min(sp * 1.1, dx_span * 0.16)
        dy = max(-max_dy, min(max_dy, raw_dy * 0.45))
        tilt_sign = 1.0 if raw_dy >= 0.0 else -1.0
        secondary_tilt_px = 0.52 * sp * tilt_sign
        y0 = y0_raw
        y1 = y0 + dy
    elif slope_style == "high_floating_beam":
        max_dy = min(sp * 1.4, dx_span * 0.22)
        dy = max(-max_dy, min(max_dy, raw_dy * 0.65))
        y0 = y0_raw
        y1 = y0 + dy
    else:  # "tight_hug_beam"
        max_dy = min(sp * 1.35, dx_span * 0.22)
        dy = max(-max_dy, min(max_dy, raw_dy * 0.55))
        fy0 = float(grp_items[0][1])
        y0 = fy0 - sdir * max(1.75 * sp, abs(y0_raw - fy0) - 1.15 * sp)
        y1 = y0 + dy

    # Ensure every note in the group has clean stem clearance to the (possibly curved) beam.
    for sx, fy, ty, _, _ in grp_items:
        t = (float(sx) - x0) / dx_span
        by = y0 + t * (y1 - y0) + 4.0 * t * (1.0 - t) * curve_sag_px
        if slope_style == "tight_hug_beam":
            req_ty = float(fy) - sdir * max(1.75 * sp, abs(float(ty) - float(fy)) - 1.15 * sp)
        else:
            req_ty = float(ty)
        if sdir == 1 and by > req_ty:
            shift = req_ty - by
            y0 += shift
            y1 += shift
        elif sdir == -1 and by < req_ty:
            shift = req_ty - by
            y0 += shift
            y1 += shift

    if slope_style == "high_floating_beam":
        elev = -sdir * 1.45 * sp
        y0 += elev
        y1 += elev

    return {
        "y0": float(y0),
        "y1": float(y1),
        "curve_sag_px": float(curve_sag_px),
        "secondary_tilt_px": float(secondary_tilt_px),
        "slope_style": slope_style,
    }


def resolve_french_beaming(style: dict) -> bool:
    """Return True if French beaming (interior stems stop at inner/primary beam) is active (M1)."""
    if "french_beaming" in style and style["french_beaming"] is not None:
        return bool(style["french_beaming"])
    return str(style.get("beam_grouping_mode") or "") == "french_broken_secondary"


def resolve_sub_beam_thinning(style: dict) -> float:
    """Return secondary/tertiary sub-beam width multiplier in [0.80, 0.95] (M1)."""
    raw = style.get("sub_beam_thinning")
    if raw is not None:
        return float(np.clip(float(raw), 0.80, 0.95))
    return 0.88


def draw_beam(
    canvas: StrokeCanvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    extra_sag_px: float = 0.0,
    junction_ts: Optional[Sequence[float]] = None,
    beam_level: int = 0,
) -> None:
    """Draw a polymorphic handwritten beam across 14 distinct morphological archetypes."""
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux, uy = dx / length, dy / length
    # Unit normal pointing downward when x1 > x0
    nx, ny = -uy, ux
    if ny < 0:
        nx, ny = -nx, -ny

    from .styles import resolve_ductus_param
    extra_over = float(np.clip(resolve_ductus_param(style, "beam_edge_overhang_sp", 0.0), -0.12, 0.55))
    if abs(extra_over) > 1e-4:
        over_l = extra_over * float(rng.uniform(0.55, 1.25)) * sp
        over_r = extra_over * float(rng.uniform(0.55, 1.25)) * sp
        x0, y0 = x0 - ux * over_l, y0 - uy * over_l
        x1, y1 = x1 + ux * over_r, y1 + uy * over_r
        dx, dy = x1 - x0, y1 - y0
        length = max(1e-3, math.hypot(dx, dy))

    arch = resolve_beam_archetype(style)
    thick_scale = float(np.clip(style.get("beam_thickness_scale", 1.0), 0.45, 2.10))
    base_w = max(1.1, sp * float(style.get("beam_width_ratio", 0.46)) * thick_scale * float(rng.uniform(0.94, 1.06)))
    is_multi_beam = bool(style.get("_multi_beam", False))
    eff_beam_level = int(beam_level or style.get("_beam_level", 0) or 0)
    if eff_beam_level >= 1:
        sub_thin = resolve_sub_beam_thinning(style)
        base_w = max(0.85, base_w * sub_thin)
    multi_beam_cap = min(max(1.1, sp * 0.32), max(1.1, 0.48 * get_beam_spacing_sp(style) * sp))
    if is_multi_beam:
        # Enforce clear white inter-beam gap on 16th/32nd multi-beam groups
        base_w = min(base_w, multi_beam_cap)
        if eff_beam_level >= 1:
            base_w = max(0.85, min(base_w, multi_beam_cap * resolve_sub_beam_thinning(style)))

    local_style = dict(style)
    local_style["taper_start"] = 0.05
    local_style["taper_end"] = 0.05
    # Round 37/38 (Tier-4a/4b): medium-conditioned per-beam weight & terminal taper (flat <=0.06 on modern pens!)
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _bm_seed = (int(round(x0 * 16.0)) * 73856093 ^ int(round(y0 * 16.0)) * 19349663 ^ 0x37BEA4) & 0x7FFFFFFF
        _bm_rng = np.random.default_rng(_bm_seed)
        if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4:
            base_w = max(1.0, base_w * float(_bm_rng.uniform(0.88, 1.14)))
            local_style["taper_start"] = float(_bm_rng.uniform(0.05, 0.16))
            local_style["taper_end"] = float(_bm_rng.uniform(0.06, 0.20))
        else:
            base_w = max(1.0, base_w * float(_bm_rng.uniform(0.92, 1.09)))
            local_style["taper_start"] = float(_bm_rng.uniform(0.02, 0.05))
            local_style["taper_end"] = float(_bm_rng.uniform(0.02, 0.06))
        if is_multi_beam:
            base_w = min(base_w, multi_beam_cap)
    # Prevent dense beams (especially 18c beamed 16ths) from breaking into splatter confetti
    # while preserving continuous calligraphic nib swells and junction_ts pooling.
    local_style["ink_dropout"] = min(float(style.get("ink_dropout", 0.05)), 0.06)
    local_style["ink_feather"] = min(float(style.get("ink_feather", 0.0)), 0.25)
    n_pts = max(12, int(length / 7.0))
    sag_ctrl = np.array([0.0, 2.0 * float(extra_sag_px)], dtype=np.float64)

    def _apply_sag_pts(pts_arr: np.ndarray) -> np.ndarray:
        if abs(extra_sag_px) <= 1e-3:
            return pts_arr
        out_p = pts_arr.copy()
        ts = np.clip((out_p[:, 0] - x0) / max(1e-3, dx), 0.0, 1.0)
        out_p[:, 1] += 4.0 * ts * (1.0 - ts) * float(extra_sag_px)
        return out_p

    def _dcp_beam(
        _c: StrokeCanvas,
        _pts: np.ndarray,
        _col: RGBLike,
        _w: float,
        _st: dict,
        kind: str = "beam",
        junction_ts: Optional[Sequence[float]] = None,
        width_profile: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        _draw_motor_aware_polyline(
            _c,
            _pts,
            _col,
            _w,
            _st,
            kind=kind,
            junction_ts=junction_ts,
            width_profile=width_profile,
            sp=sp,
            allow_motor=(eff_beam_level == 0),
            sub_tag=arch,
        )

    if arch == "straight_classic":
        over = 0.06 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        bow = float(rng.normal(0.0, 0.03 * sp))
        p1 = 0.5 * (p0 + p2) + np.array([nx * bow, ny * bow]) + sag_ctrl
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.45)
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=n_pts), color_rgb, base_w, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "thick_marker":
        over = 0.08 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        p1 = 0.5 * (p0 + p2) + np.array([nx * float(rng.normal(0.0, 0.04 * sp)), ny * float(rng.normal(0.0, 0.04 * sp))]) + sag_ctrl
        local_style["taper_start"] = 0.01
        local_style["taper_end"] = 0.01
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.88)
        tm_w = min(base_w * 1.15, max(1.1, sp * 0.36)) if is_multi_beam else base_w * 1.95
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=n_pts), color_rgb, tm_w, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "hairline_thin":
        over = 0.04 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        p1 = 0.5 * (p0 + p2) + sag_ctrl
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.35)
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=n_pts), color_rgb, max(0.85, base_w * 0.34), local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "arched_convex":
        # Pronounced upward rainbow arch (-y normal direction).
        over = 0.08 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        arch_h = max(0.46 * sp, min(0.85 * sp, length * 0.14))
        p1 = 0.5 * (p0 + p2) - np.array([nx * arch_h, ny * arch_h]) + sag_ctrl
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=max(16, n_pts)), color_rgb, base_w * 1.02, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "sagged_concave":
        # Pronounced downward hammock sag (+y normal direction).
        over = 0.08 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        sag_h = max(0.46 * sp, min(0.85 * sp, length * 0.14))
        p1 = 0.5 * (p0 + p2) + np.array([nx * sag_h, ny * sag_h]) + sag_ctrl
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=max(16, n_pts)), color_rgb, base_w * 1.02, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "tapered_wedge":
        # Single-pass smooth tapered wedge: thick at left end, progressively tapering to a fine tip at right.
        p0 = np.array([x0 - ux * 0.06 * sp, y0 - uy * 0.06 * sp])
        p2 = np.array([x1 + ux * 0.10 * sp, y1 + uy * 0.10 * sp])
        p1 = 0.5 * (p0 + p2) + sag_ctrl
        local_style["taper_start"] = 0.02
        local_style["taper_end"] = 0.08
        _dcp_beam(
            canvas,
            _eval_quad(p0, p1, p2, n=max(16, n_pts)),
            color_rgb,
            base_w,
            local_style,
            kind="beam",
            junction_ts=junction_ts,
            width_profile=(lambda t_arr: 1.12 - 0.50 * t_arr) if is_multi_beam else (lambda t_arr: 1.70 - 1.32 * t_arr),
        )

    elif arch == "overhanging_ends":
        # Wild dramatic overshoots extending ~0.62 sp past both ends with tapered flicks.
        over0 = 0.62 * sp
        over1 = 0.62 * sp
        p0 = np.array([x0 - ux * over0, y0 - uy * over0])
        p2 = np.array([x1 + ux * over1, y1 + uy * over1])
        p1 = 0.5 * (p0 + p2) + np.array([nx * float(rng.normal(0.0, 0.06 * sp)), ny * float(rng.normal(0.0, 0.06 * sp))]) + sag_ctrl
        local_style["taper_start"] = 0.24
        local_style["taper_end"] = 0.24
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=max(16, n_pts)), color_rgb, base_w * 1.05, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "short_clipped":
        # Clipped/recessed beam stopping slightly short of outer stem edges.
        inset = min(0.22 * sp, length * 0.18)
        p0 = np.array([x0 + ux * inset, y0 + uy * inset])
        p2 = np.array([x1 - ux * inset, y1 - uy * inset])
        local_style["taper_start"] = 0.01
        local_style["taper_end"] = 0.01
        if abs(extra_sag_px) > 1e-3:
            p1 = 0.5 * (p0 + p2) + sag_ctrl
            _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=n_pts), color_rgb, base_w * 0.92, local_style, kind="beam", junction_ts=junction_ts)
        else:
            _dcp_beam(canvas, np.vstack((p0, p2)), color_rgb, base_w * 0.92, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "scribble_double_pass":
        # Hurried composer double-stroke beam: two slightly diverging/crossing passes.
        sep = 0.18 * sp
        p0a = np.array([x0 - ux * 0.14 * sp - nx * sep, y0 - uy * 0.14 * sp - ny * sep])
        p2a = np.array([x1 + ux * 0.18 * sp + nx * sep * 0.6, y1 + uy * 0.18 * sp + ny * sep * 0.6])
        p1a = 0.5 * (p0a + p2a) - np.array([nx * 0.10 * sp, ny * 0.10 * sp]) + sag_ctrl

        p0b = np.array([x0 - ux * 0.06 * sp + nx * sep, y0 - uy * 0.06 * sp + ny * sep])
        p2b = np.array([x1 + ux * 0.10 * sp - nx * sep * 0.8, y1 + uy * 0.10 * sp - ny * sep * 0.8])
        p1b = 0.5 * (p0b + p2b) + np.array([nx * 0.12 * sp, ny * 0.12 * sp]) + sag_ctrl

        _dcp_beam(canvas, _eval_quad(p0a, p1a, p2a, n=n_pts), color_rgb, max(1.0, base_w * 0.62), local_style, kind="beam", junction_ts=junction_ts)
        _dcp_beam(canvas, _eval_quad(p0b, p1b, p2b, n=n_pts), color_rgb, max(1.0, base_w * 0.58), local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "calligraphic_ribbon":
        # S-curved calligraphic ribbon beam with single-pass smooth central swell and nib contrast.
        p0 = np.array([x0 - ux * 0.10 * sp, y0 - uy * 0.10 * sp])
        p3 = np.array([x1 + ux * 0.10 * sp, y1 + uy * 0.10 * sp])
        wave = 0.24 * sp
        p1 = p0 + (p3 - p0) * 0.30 - np.array([nx * wave, ny * wave])
        p2 = p0 + (p3 - p0) * 0.70 + np.array([nx * wave, ny * wave])
        curve = _apply_sag_pts(_eval_cubic(p0, p1, p2, p3, n=max(20, n_pts)))
        local_style["nib_angle_deg"] = 46.0
        local_style["nib_min_ratio"] = 0.20
        local_style["taper_start"] = 0.18
        local_style["taper_end"] = 0.18
        _dcp_beam(
            canvas,
            curve,
            color_rgb,
            base_w,
            local_style,
            kind="beam",
            junction_ts=junction_ts,
            width_profile=(lambda t_arr: 0.76 + 0.34 * np.sin(math.pi * t_arr)) if is_multi_beam else (lambda t_arr: 0.70 + 0.85 * np.sin(math.pi * t_arr)),
        )

    elif arch == "stepped_wobbly":
        # Uneven hand-drawn stepped/undulating beam with pronounced vertical steps.
        n_k = max(6, min(10, int(length / (0.8 * sp)) + 3))
        ts = np.linspace(0.0, 1.0, n_k)
        xs = x0 + dx * ts
        ys = y0 + dy * ts
        steps = np.array([((-1.0) ** i) * 0.18 * sp for i in range(n_k)]) + rng.normal(0.0, 0.08 * sp, size=n_k)
        steps[0] *= 0.2
        steps[-1] *= 0.2
        pts = _apply_sag_pts(np.column_stack((xs + nx * steps, ys + ny * steps)))
        local_style["wobble_px"] = max(2.2, float(style.get("wobble_px", 0.7)))
        _dcp_beam(canvas, pts, color_rgb, base_w * 0.96, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "gapped_broken":
        # Pen-skip broken beam with 1-2 crisp ink-lift gaps on long beams only (no short-beam confetti).
        p0 = np.array([x0 - ux * 0.06 * sp, y0 - uy * 0.06 * sp])
        p2 = np.array([x1 + ux * 0.06 * sp, y1 + uy * 0.06 * sp])
        if length > 2.8 * sp:
            gap_frac = min(0.20, max(0.08, (0.30 * sp) / length))
            if length > 5.5 * sp:
                spans = [(0.0, 0.30), (0.30 + gap_frac, 0.64), (0.64 + gap_frac, 1.0)]
            else:
                spans = [(0.0, 0.50 - 0.5 * gap_frac), (0.50 + 0.5 * gap_frac, 1.0)]
            for ta, tb in spans:
                pa = p0 * (1.0 - ta) + p2 * ta
                pb = p0 * (1.0 - tb) + p2 * tb
                pm = 0.5 * (pa + pb)
                span_jts = (
                    [(jt - ta) / max(1e-6, tb - ta) for jt in junction_ts if ta <= jt <= tb]
                    if junction_ts
                    else None
                )
                _dcp_beam(canvas, _apply_sag_pts(np.vstack((pa, pm, pb))), color_rgb, base_w, local_style, kind="beam", junction_ts=span_jts)
        else:
            _dcp_beam(canvas, _apply_sag_pts(np.vstack((p0, 0.5 * (p0 + p2), p2))), color_rgb, base_w, local_style, kind="beam", junction_ts=junction_ts)

    elif arch == "wide_spaced_bars":
        # Lean crisp beam bar (paired with 0.92*sp wide inter-beam spacing in multi-beam groups).
        over = 0.10 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        p1 = 0.5 * (p0 + p2) + sag_ctrl
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.50)
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=n_pts), color_rgb, max(1.0, base_w * 0.76), local_style, kind="beam", junction_ts=junction_ts)

    else:  # "tight_crammed_bars"
        # Compact dense bar (paired with 0.42*sp tight inter-beam spacing in multi-beam groups).
        over = 0.04 * sp
        p0 = np.array([x0 - ux * over, y0 - uy * over])
        p2 = np.array([x1 + ux * over, y1 + uy * over])
        p1 = 0.5 * (p0 + p2) + np.array([nx * float(rng.normal(0.0, 0.04 * sp)), ny * float(rng.normal(0.0, 0.04 * sp))]) + sag_ctrl
        local_style["taper_start"] = 0.02
        local_style["taper_end"] = 0.02
        _dcp_beam(canvas, _eval_quad(p0, p1, p2, n=n_pts), color_rgb, base_w * 1.12, local_style, kind="beam", junction_ts=junction_ts)


def draw_ledger_line(
    canvas: StrokeCanvas,
    x: float,
    y: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a single handwritten ledger line in one of 5 morphological ledger_style variants."""
    lstyle = resolve_ledger_style(style)
    ledger_weight_scale = float(np.clip(style.get("ledger_weight_scale", 1.0) or 1.0, 0.45, 2.60))
    w_base = max(0.55, sp * 0.095 * float(style.get("stroke_scale", 1.0)) * ledger_weight_scale)
    local_style = dict(style)

    # Round 14A (Historical-ONLY): organic hand-drawn ledger dash length, asymmetry & tilt jitter
    lj = float(np.clip(style.get("ledger_jitter_strength", 0.0) or 0.0, 0.0, 1.0))
    len_mult = float(rng.uniform(1.0 - 0.22 * lj, 1.0 + 0.24 * lj)) if lj > 1e-4 else 1.0
    x_eff = x + (float(rng.uniform(-0.18 * lj, 0.18 * lj)) * sp if lj > 1e-4 else 0.0)
    tilt_extra_rad = math.radians(float(rng.uniform(-4.5 * lj, 4.5 * lj))) if lj > 1e-4 else 0.0

    # Round 48 + v0.10.20: subtle per-ledger-line overhang length (±14%), tilt (±2.2 deg),
    # and stroke-weight jitter (±12%) on non-tablet styles (dense 3-6 ledger lines stay unoccluded).
    if not bool(style.get("is_tablet_stylus", False)) and not bool(style.get("hairline_ink_mode")):
        _lg_seed = (int(round(x * 16.0)) * 73856093 ^ int(round(y * 16.0)) * 19349663 ^ 0x481ED6) & 0x7FFFFFFF
        _lg_rng = np.random.default_rng(_lg_seed)
        if not bool(style.get("dense_archival", False)):
            len_mult *= float(_lg_rng.uniform(0.86, 1.16))
            tilt_extra_rad += math.radians(float(_lg_rng.uniform(-2.2, 2.2)))
        w_base *= float(_lg_rng.uniform(0.88, 1.12))

    # Wave A-3: optional asymmetric left/right ledger overhang (-0.35..+0.45)
    ledger_asym = float(np.clip(style.get("ledger_asymmetry", 0.0) or 0.0, -0.35, 0.45))

    def _emit_ledger(pts_in: np.ndarray, lw: float) -> None:
        if abs(tilt_extra_rad) > 1e-5:
            pts_use = _rot_pts(pts_in - np.array([[x_eff, y]]), x_eff, y, tilt_extra_rad)
        else:
            pts_use = pts_in
        draw_calligraphic_polyline(canvas, pts_use, color_rgb, lw, local_style, kind="ledger")

    if lstyle == "crisp":
        half_w = sp * 0.92 * len_mult
        left_w = half_w * (1.0 - ledger_asym)
        right_w = half_w * (1.0 + ledger_asym)
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), 0.40)
        pts = np.array(
            [
                [x_eff - left_w, y + float(rng.uniform(-0.25, 0.25))],
                [x_eff + 0.5 * (right_w - left_w), y + float(rng.uniform(-0.20, 0.20))],
                [x_eff + right_w, y + float(rng.uniform(-0.25, 0.25))],
            ],
            dtype=np.float64,
        )
        _emit_ledger(pts, w_base)

    elif lstyle == "wide_sweep":
        half_w = sp * 1.48 * len_mult
        left_w = half_w * (1.0 - ledger_asym)
        right_w = half_w * (1.0 + ledger_asym)
        bow = float(rng.uniform(-0.10, 0.10)) * sp
        local_style["taper_start"] = 0.20
        local_style["taper_end"] = 0.20
        pts = _eval_quad(
            np.array([x_eff - left_w, y + bow * 0.4]),
            np.array([x_eff + 0.5 * (right_w - left_w), y - bow]),
            np.array([x_eff + right_w, y + bow * 0.4]),
            n=12,
        )
        _emit_ledger(pts, w_base * 1.05)

    elif lstyle == "slanted":
        half_w = sp * 1.05 * len_mult
        left_w = half_w * (1.0 - ledger_asym)
        right_w = half_w * (1.0 + ledger_asym)
        if style.get("ledger_slant_deg") is not None:
            slant_deg_val = float(np.clip(float(style["ledger_slant_deg"]), -18.0, 18.0))
        elif style.get("ledger_slant_sign") is not None:
            slant_deg_val = (
                float(rng.uniform(6.0, 14.0))
                if float(style["ledger_slant_sign"]) >= 0.0
                else float(rng.uniform(-15.0, -8.0))
            )
        else:
            slant_deg_val = (
                float(rng.uniform(-15.0, -8.0))
                if float(rng.random()) < 0.5
                else float(rng.uniform(6.0, 14.0))
            )
        tilt_rad = math.radians(slant_deg_val)
        c_t, s_t = math.cos(tilt_rad), math.sin(tilt_rad)
        pts = np.array(
            [
                [x_eff - left_w * c_t, y - left_w * s_t],
                [x_eff, y],
                [x_eff + right_w * c_t, y + right_w * s_t],
            ],
            dtype=np.float64,
        )
        _emit_ledger(pts, w_base * 1.05)

    elif lstyle == "short_tick":
        half_w = sp * 0.60 * len_mult
        left_w = half_w * (1.0 - ledger_asym)
        right_w = half_w * (1.0 + ledger_asym)
        local_style["taper_start"] = 0.04
        local_style["taper_end"] = 0.04
        pts = np.array(
            [
                [x_eff - left_w, y + float(rng.uniform(-0.35, 0.35))],
                [x_eff + right_w, y + float(rng.uniform(-0.35, 0.35))],
            ],
            dtype=np.float64,
        )
        _emit_ledger(pts, w_base * 1.32)

    else:  # "wavy"
        half_w = sp * 1.14 * len_mult
        left_w = half_w * (1.0 - ledger_asym)
        right_w = half_w * (1.0 + ledger_asym)
        xm = x_eff + 0.5 * (right_w - left_w)
        amp = sp * 0.12
        ctrl = np.array(
            [
                [x_eff - left_w, y + amp * 0.6],
                [xm - half_w * 0.45, y - amp],
                [xm, y + amp * 0.2],
                [xm + half_w * 0.45, y + amp],
                [x_eff + right_w, y - amp * 0.6],
            ],
            dtype=np.float64,
        )
        pts = _eval_catmull_rom(ctrl, samples_per_seg=6)
        _emit_ledger(pts, w_base * 1.02)


def draw_ledger_lines(
    canvas: StrokeCanvas,
    x: float,
    y_center: float,
    sp: float,
    steps: Sequence[int],
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw all required ledger lines above/below the staff for a note/chord's staff_steps."""
    if not steps:
        return
    min_s = min(steps)
    max_s = max(steps)
    ledger_steps: List[int] = []
    if min_s <= -2:
        ledger_steps.extend(range(-2, min_s - 1, -2))
    if max_s >= 10:
        ledger_steps.extend(range(10, max_s + 1, 2))
    for ls in ledger_steps:
        ly = y_center - (ls - 4) * (sp * 0.5)
        draw_ledger_line(canvas, x, ly, sp, color_rgb, style, rng)


# ---------------------------------------------------------------------------
# Clefs
# ---------------------------------------------------------------------------


def draw_clef(
    canvas: StrokeCanvas,
    clef_name: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten clef ('G-2', 'F-4', 'C-3', 'C-4', 'G8vb', 'G8va') across 18 archetypes."""
    st = style or {}
    arch: Optional[str] = None
    explicit = st.get("clef_archetype")
    if isinstance(explicit, str) and explicit in CLEF_ARCHETYPES:
        arch = explicit
    elif isinstance(explicit, str) and explicit in _LEGACY_CLEF_ARCHETYPE_MAP:
        arch = _LEGACY_CLEF_ARCHETYPE_MAP[explicit]
    else:
        weights = st.get("clef_archetype_weights")
        if isinstance(weights, dict) and weights:
            if any(k in CLEF_ARCHETYPES for k in weights):
                arch = _choose_weighted(CLEF_ARCHETYPES, weights, rng)
            elif any(k in _LEGACY_CLEF_ARCHETYPE_MAP for k in weights):
                legacy_keys = tuple(_LEGACY_CLEF_ARCHETYPE_MAP.keys())
                picked = _choose_weighted(legacy_keys, weights, rng)
                arch = _LEGACY_CLEF_ARCHETYPE_MAP[picked]
    if arch is None:
        arch = resolve_structural_archetypes(st)[0]

    draw_clef_variant(
        canvas,
        cx,
        cy,
        sp,
        clef_name,
        arch,
        st,
        rng,
        color_rgb=color_rgb,
    )


# ---------------------------------------------------------------------------
# Accidentals & Key Signatures
# ---------------------------------------------------------------------------


def draw_accidental(
    canvas: StrokeCanvas,
    acc: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten accidental ('sharp', 'flat', 'natural', 'double_sharp', 'double_flat')."""
    st = style or {}
    _, keysig_arch, _ = resolve_structural_archetypes(st)
    draw_accidental_variant(
        canvas,
        cx,
        cy,
        sp,
        acc,
        keysig_arch,
        st,
        rng,
        color_rgb=color_rgb,
    )


def draw_key_sig(
    canvas: StrokeCanvas,
    x_start: float,
    y_lines: object,
    sp: float,
    fifths: int,
    clef_kind: str,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> float:
    """Draw a handwritten key signature (fifths in -7..+7) across 18 structural archetypes."""
    st = style or {}
    _, keysig_arch, _ = resolve_structural_archetypes(st)
    return draw_keysig_variant(
        canvas,
        x_start,
        y_lines,
        sp,
        fifths,
        clef_kind,
        keysig_arch,
        st,
        rng,
        color_rgb=color_rgb,
    )


# ---------------------------------------------------------------------------
# Time Signatures & Handwritten Numerals
# ---------------------------------------------------------------------------


def draw_time_sig(
    canvas: StrokeCanvas,
    num: Union[int, str],
    den: Union[int, str],
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    time_symbol: Optional[str] = None,
    numerator_only: bool = False,
) -> None:
    """Draw a hand-drawn time signature (11 archetypes, incl. C / cut-time / numerator-only)."""
    from .expressive_glyphs import draw_time_sig_variant

    draw_time_sig_variant(
        canvas, num, den, cx, cy, sp, color_rgb, style, rng,
        time_symbol=time_symbol,
        numerator_only=numerator_only,
    )


def draw_measure_repeat(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    bars: int,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a hand-drawn 1-bar ('%', mrep-1), 2-bar ('//' + '2', mrep-2), or 4-bar ('//' + '4', mrep-4) repeat.

    Supports ``measure_repeat_archetype`` in ``MEASURE_REPEAT_ARCHETYPES`` and
    ``mrep_numeral_mode`` in ``MREP_NUMERAL_MODES`` with backwards-compatible defaults.
    """
    n_bars = max(1, int(bars))
    arch = str(style.get("measure_repeat_archetype") or "classic_percent").strip().lower()
    if arch not in MEASURE_REPEAT_ARCHETYPES:
        arch = "classic_percent"
    num_mode = str(style.get("mrep_numeral_mode") or "always").strip().lower()
    if num_mode not in MREP_NUMERAL_MODES:
        num_mode = "always"

    w_slash = max(1.4, sp * (0.25 if n_bars >= 4 else 0.24))
    if n_bars >= 4:
        offsets: Tuple[float, ...] = (-sp * 0.36, sp * 0.36)
        dot_dx = sp * 0.96
    elif n_bars >= 2:
        offsets = (-sp * 0.30, sp * 0.30)
        dot_dx = sp * 0.86
    else:
        offsets = (0.0,)
        dot_dx = sp * 0.68

    local_style = dict(style)
    if arch == "heavy_jazz_marker":
        w_slash = max(2.2, w_slash * 1.65)
        local_style["taper_start"] = 0.02
        local_style["taper_end"] = 0.02
        local_style["nib_min_ratio"] = max(_get_style_min_ratio(style), 0.88)
    elif arch == "dotless_slash":
        w_slash = max(1.5, w_slash * 1.15)
    elif arch == "curved_s_slash":
        local_style["taper_start"] = 0.14
        local_style["taper_end"] = 0.14

    for ox in offsets:
        if arch == "curved_s_slash":
            ctrl = np.array(
                [
                    [cx + ox - sp * 0.70, cy + sp * 0.98],
                    [cx + ox - sp * 0.22, cy + sp * 0.34],
                    [cx + ox + sp * 0.22, cy - sp * 0.34],
                    [cx + ox + sp * 0.70, cy - sp * 0.98],
                ],
                dtype=np.float64,
            ) + rng.normal(0.0, sp * 0.03, size=(4, 2))
            pts = _eval_catmull_rom(ctrl, samples_per_seg=8)
            draw_calligraphic_polyline(canvas, pts, color_rgb, w_slash * 0.96, local_style, kind="beam")
        elif arch == "dotless_slash":
            pts = np.array(
                [
                    [cx + ox - sp * 0.74, cy + sp * 1.06],
                    [cx + ox, cy],
                    [cx + ox + sp * 0.74, cy - sp * 1.06],
                ],
                dtype=np.float64,
            ) + rng.normal(0.0, sp * 0.035, size=(3, 2))
            draw_calligraphic_polyline(canvas, pts, color_rgb, w_slash, local_style, kind="beam")
        else:
            pts = np.array(
                [
                    [cx + ox - sp * 0.65, cy + sp * 0.95],
                    [cx + ox, cy],
                    [cx + ox + sp * 0.65, cy - sp * 0.95],
                ],
                dtype=np.float64,
            ) + rng.normal(0.0, sp * 0.035, size=(3, 2))
            draw_calligraphic_polyline(canvas, pts, color_rgb, w_slash, local_style, kind="beam")

    if arch == "dotless_slash":
        pass  # Intentionally no dots
    elif arch == "hollow_ring_percent":
        ring_r = max(1.6, sp * 0.28)
        ring_w = max(0.85, sp * 0.11)
        th = np.linspace(0.0, 2.0 * math.pi, 18)
        for dx, dy in ((-dot_dx, -sp * 0.45), (dot_dx, sp * 0.45)):
            jx = float(rng.normal(0.0, sp * 0.03))
            jy = float(rng.normal(0.0, sp * 0.03))
            ring_pts = np.column_stack((cx + dx + jx + ring_r * np.cos(th), cy + dy + jy + ring_r * np.sin(th)))
            draw_calligraphic_polyline(canvas, ring_pts, color_rgb, ring_w, local_style, kind="hollow_notehead")
    elif arch == "four_dot_archival":
        dot_r = max(1.15, sp * 0.20)
        for dx, dy in (
            (-dot_dx, -sp * 0.55),
            (-dot_dx, sp * 0.55),
            (dot_dx, -sp * 0.55),
            (dot_dx, sp * 0.55),
        ):
            jx = float(rng.normal(0.0, sp * 0.03))
            jy = float(rng.normal(0.0, sp * 0.03))
            draw_filled_blob(canvas, cx + dx + jx, cy + dy + jy, dot_r, dot_r, 0.0, color_rgb, local_style, hollow=False)
    else:
        dot_r = max(1.6, sp * 0.32) if arch == "heavy_jazz_marker" else max(1.3, sp * 0.24)
        for dx, dy in ((-dot_dx, -sp * 0.45), (dot_dx, sp * 0.45)):
            jx = float(rng.normal(0.0, sp * 0.03))
            jy = float(rng.normal(0.0, sp * 0.03))
            draw_filled_blob(canvas, cx + dx + jx, cy + dy + jy, dot_r, dot_r, 0.0, color_rgb, local_style, hollow=False)

    if n_bars >= 2:
        if num_mode == "unnumbered_2bar" and n_bars == 2:
            return
        # Handwritten numeral ("2", "4", etc.) centered above the staff so 2-bar and 4-bar repeats are distinct.
        y_num = max(sp * 0.85, cy - sp * 2.65)
        label = "4" if n_bars >= 4 else str(n_bars)
        _draw_small_handwritten_text(
            canvas,
            label,
            cx,
            y_num,
            sp * 0.56,
            color_rgb,
            style,
            rng,
            stroke_ratio=0.30,
        )
        if num_mode == "bracketed_above":
            bw = sp * 1.25
            bh = sp * 0.42
            yb_top = max(2.0, y_num - sp * 0.72)
            brk = np.array(
                [
                    [cx - bw, yb_top + bh],
                    [cx - bw, yb_top],
                    [cx + bw, yb_top],
                    [cx + bw, yb_top + bh],
                ],
                dtype=np.float64,
            ) + rng.normal(0.0, sp * 0.02, size=(4, 2))
            draw_calligraphic_polyline(canvas, brk, color_rgb, max(0.9, sp * 0.12), style, kind="barline")
        elif num_mode == "circled_numeral":
            th = np.linspace(0.0, 2.0 * math.pi, 24)
            rx_n = sp * 0.72
            ry_n = sp * 0.68
            circ = np.column_stack((cx + rx_n * np.cos(th), y_num + ry_n * np.sin(th)))
            circ += rng.normal(0.0, sp * 0.02, size=circ.shape)
            draw_calligraphic_polyline(canvas, circ, color_rgb, max(0.85, sp * 0.11), style, kind="hollow_notehead")


# ---------------------------------------------------------------------------
# Barlines & Braces
# ---------------------------------------------------------------------------


def draw_barline(
    canvas: StrokeCanvas,
    x: float,
    y_top: float,
    y_bot: float,
    sp: float,
    kind: str,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten barline ('single', 'double', 'final', 'repeat-right', 'repeat-left', 'repeat-both')."""
    st = style or {}
    _, _, barline_arch = resolve_structural_archetypes(st)
    draw_barline_variant(
        canvas,
        x,
        y_top,
        y_bot,
        sp,
        kind,
        barline_arch,
        st,
        rng,
        color_rgb=color_rgb,
    )


def draw_brace(
    canvas: StrokeCanvas,
    x: float,
    y_top: float,
    y_bot: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a hand-drawn curly brace / bracket (5 archetypes via expressive_glyphs)."""
    from .expressive_glyphs import draw_brace_variant

    draw_brace_variant(canvas, x, y_top, y_bot, sp, color_rgb, style, rng)


def draw_cursive_ligature(
    canvas: StrokeCanvas,
    pattern: str,
    p_start: Sequence[float],
    p_end: Sequence[float],
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    stem_dir: int = 1,
) -> None:
    """Draw one of 4 pen-lift-laziness cursive hairline drags."""
    from .styles import resolve_ductus_param

    p0 = np.asarray(p_start, dtype=np.float64)
    p3 = np.asarray(p_end, dtype=np.float64)
    dist = float(np.hypot(*(p3 - p0)))
    if dist < 0.25 * sp or dist > 6.0 * sp:
        return

    lig_op = float(np.clip(resolve_ductus_param(style, "ligature_opacity", 0.34), 0.10, 0.70))
    local_style = dict(style)
    has_note_alpha = style.get("note_ink_alpha") is not None
    base_op = (
        float(style["note_ink_alpha"])
        if has_note_alpha
        else float(style.get("stroke_opacity", style.get("opacity", 0.92)))
    )
    eff_lig_op = float(np.clip(base_op * lig_op * float(rng.uniform(0.75, 1.15)), 0.05 if has_note_alpha else 0.08, 0.65))
    local_style["stroke_opacity"] = eff_lig_op
    if has_note_alpha:
        local_style["note_ink_alpha"] = eff_lig_op
    local_style["ink_dropout"] = float(np.clip(float(style.get("ink_dropout", 0.08)) + 0.26, 0.0, 0.78))
    local_style["taper_start"] = 0.28
    local_style["taper_end"] = 0.34
    hair_w = max(0.45, sp * float(rng.uniform(0.045, 0.082)))

    dx, dy = float(p3[0] - p0[0]), float(p3[1] - p0[1])
    if pattern == "notehead_to_notehead_swoop":
        sag = float(rng.uniform(0.28, 0.78)) * sp * (1.0 if stem_dir >= 0 else -1.0)
        p1 = np.array([p0[0] + dx * 0.30, p0[1] + dy * 0.20 + sag])
        p2 = np.array([p0[0] + dx * 0.72, p0[1] + dy * 0.85 + sag * 0.75])
        pts = _eval_cubic(p0, p1, p2, p3, n=14)
        draw_calligraphic_polyline(canvas, pts, color_rgb, hair_w, local_style, kind="ligature")
    elif pattern == "notehead_to_stem_base_hook":
        elbow = 0.5 * (p0 + p3) + np.array([
            float(rng.uniform(-0.22, 0.28)) * sp,
            float(rng.uniform(0.18, 0.42)) * sp * stem_dir,
        ])
        pts = _eval_quad(p0, elbow, p3, n=12)
        draw_calligraphic_polyline(canvas, pts, color_rgb, hair_w * 1.05, local_style, kind="ligature")
    elif pattern == "flag_to_flag_return_loop":
        loop_y = -stem_dir * float(rng.uniform(0.35, 0.85)) * sp
        p1 = np.array([p0[0] + max(0.35 * sp, dx * 0.38), p0[1] + loop_y])
        p2 = np.array([p3[0] - max(0.25 * sp, dx * 0.28), p3[1] - loop_y * 0.5])
        pts = _eval_cubic(p0, p1, p2, p3, n=18)
        if dist > 2.2 * sp:
            draw_calligraphic_polyline(canvas, pts[:8], color_rgb, hair_w, local_style, kind="ligature")
            draw_calligraphic_polyline(canvas, pts[11:], color_rgb, hair_w * 0.9, local_style, kind="ligature")
        else:
            draw_calligraphic_polyline(canvas, pts, color_rgb, hair_w, local_style, kind="ligature")
    else:  # "chord_roll_drag"
        bow = float(rng.uniform(-0.24, 0.24)) * sp
        mid = 0.5 * (p0 + p3) + np.array([bow, float(rng.normal(0.0, 0.04 * sp))])
        pts = _eval_quad(p0, mid, p3, n=10)
        draw_calligraphic_polyline(canvas, pts, color_rgb, hair_w * 0.95, local_style, kind="ligature")


# ---------------------------------------------------------------------------
# Expressive Primitives: Slurs/Ties, Fermatas, Dynamics, Hairpins, Corrections
# ---------------------------------------------------------------------------


def draw_slur_or_tie(
    canvas: StrokeCanvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sp: float,
    above: bool,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a tapered organic handwritten slur or tie between (x0, y0) and (x1, y1)."""
    dx = x1 - x0
    dy = y1 - y0
    span = math.hypot(dx, dy)
    if span < 1.0:
        return

    sign = -1.0 if above else 1.0
    # Natural arch height scales sublinearly with span.
    arch_h = sign * max(0.55 * sp, min(2.4 * sp, 0.18 * span + 0.42 * sp)) * float(rng.uniform(0.85, 1.18))
    asym = float(rng.uniform(-0.08, 0.08))

    p0 = np.array([x0 + rng.normal(0.0, 0.04 * sp), y0 + rng.normal(0.0, 0.04 * sp)])
    p3 = np.array([x1 + rng.normal(0.0, 0.04 * sp), y1 + rng.normal(0.0, 0.04 * sp)])
    p1 = p0 + np.array([dx * (0.28 + asym), dy * 0.28 + arch_h])
    p2 = p0 + np.array([dx * (0.72 + asym), dy * 0.72 + arch_h])

    n_pts = max(16, int(span / 4.5))
    curve = _eval_cubic(p0, p1, p2, p3, n=n_pts)

    thin_w = max(0.80, sp * float(style.get("slur_stroke_ratio", 0.13)))
    local_style = dict(style)
    local_style["taper_start"] = 0.28
    local_style["taper_end"] = 0.28
    local_style["nib_anisotropy"] = max(float(style.get("nib_anisotropy", 0.0) or 0.0), 0.45)
    draw_calligraphic_polyline(
        canvas,
        curve,
        color_rgb,
        thin_w,
        local_style,
        kind="slur",
        width_profile=lambda t_arr: 0.36 + 1.54 * np.power(np.clip(np.sin(math.pi * t_arr), 0.0, 1.0), 1.15),
    )


def draw_fermata(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    above: bool,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a hand-drawn fermata (semicircular arch + center ink dot)."""
    sign = -1.0 if above else 1.0
    rx = sp * float(rng.uniform(0.95, 1.22))
    ry = sp * float(rng.uniform(0.68, 0.92))
    phis = np.linspace(math.pi * 0.08, math.pi * 0.92, 18)
    arch = np.column_stack((
        cx + rx * np.cos(phis) + rng.normal(0.0, 0.03 * sp, size=len(phis)),
        cy + sign * ry * np.sin(phis) + rng.normal(0.0, 0.03 * sp, size=len(phis)),
    ))
    base_w = max(1.0, sp * float(style.get("glyph_stroke_ratio", 0.18)))
    local_style = dict(style)
    local_style["taper_start"] = 0.22
    local_style["taper_end"] = 0.22
    draw_calligraphic_polyline(canvas, arch, color_rgb, base_w * 1.12, local_style, kind="fermata")

    dot_r = max(1.1, sp * float(rng.uniform(0.16, 0.24)))
    dot_y = cy + sign * ry * float(rng.uniform(0.22, 0.36))
    draw_filled_blob(
        canvas,
        cx + float(rng.normal(0.0, 0.04 * sp)),
        dot_y,
        dot_r,
        dot_r * float(rng.uniform(0.88, 1.12)),
        float(rng.uniform(-25.0, 25.0)),
        color_rgb,
        style,
        hollow=False,
    )


def _draw_dynamic_letter(
    canvas: StrokeCanvas,
    ch: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a single cursive handwritten dynamic letter ('p', 'f', 'm', 's', 'z', 'r')."""
    w = max(1.0, sp * float(style.get("dynamic_stroke_ratio", 0.19)))

    def _stroke(ctrl: np.ndarray, smooth: bool = True, width_mult: float = 1.0) -> None:
        pts = _transform_local(
            ctrl,
            cx,
            cy,
            sp,
            rng,
            style,
            jitter_sp=0.06,
            scale_x_range=(0.88, 1.14),
            scale_y_range=(0.88, 1.14),
            extra_slant_deg=10.0,
        )
        path = _eval_catmull_rom(pts, 7) if (smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, w * width_mult, style, kind="dynamic")

    c = ch.lower()
    if c == "p":
        # Descending stem + cursive open belly loop.
        _stroke(np.array([[-0.22, -0.52], [-0.38, 1.05]]), smooth=False, width_mult=1.12)
        _stroke(np.array([[-0.24, -0.28], [0.22, -0.56], [0.46, -0.10], [0.16, 0.38], [-0.28, 0.24]]), smooth=True)
    elif c == "f":
        # Sweeping cursive forte S-stem + angled crossbar.
        _stroke(np.array([[0.48, -1.05], [0.12, -1.16], [-0.04, -0.20], [-0.22, 0.92], [-0.56, 1.08]]), smooth=True, width_mult=1.18)
        _stroke(np.array([[-0.38, -0.18], [0.36, -0.24]]), smooth=False, width_mult=0.92)
    elif c == "m":
        # Three-arch cursive mezzo 'm'.
        _stroke(np.array([
            [-0.64, 0.34], [-0.50, -0.34], [-0.22, -0.30], [-0.20, 0.34],
            [-0.08, -0.34], [0.18, -0.30], [0.20, 0.34],
            [0.34, -0.34], [0.58, -0.26], [0.64, 0.36],
        ]), smooth=True, width_mult=0.95)
    elif c == "s":
        _stroke(np.array([[0.32, -0.44], [-0.14, -0.52], [-0.26, -0.10], [0.26, 0.10], [0.16, 0.48], [-0.34, 0.42]]), smooth=True)
    elif c == "z":
        _stroke(np.array([[-0.34, -0.42], [0.36, -0.44], [-0.36, 0.42], [0.38, 0.40]]), smooth=False)
    elif c == "r":
        _stroke(np.array([[-0.26, 0.38], [-0.20, -0.38], [0.10, -0.42], [0.34, -0.18]]), smooth=True)
    else:
        # Generic small cursive stroke fallback.
        _stroke(np.array([[-0.24, -0.32], [0.24, 0.32]]), smooth=False)


def draw_dynamic_text(
    canvas: StrokeCanvas,
    text: str,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw handwritten cursive dynamic markings (e.g. 'p', 'mf', 'ff', 'sfz', 'fp')."""
    chars = [ch for ch in str(text).strip() if not ch.isspace()]
    if not chars:
        return
    from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

    dyn_style = dict(style or {})
    if resolve_scorestroke_blend(dyn_style) > 0.0:
        ss_bank = load_scorestroke_bank()
        if ss_bank.available:
            kin = ss_bank.sample_kinematic_jitter("dynamic", rng)
            sp = sp * float(np.clip(0.5 * (kin["scale_x"] + kin["scale_y"]), 0.88, 1.14))
            dyn_style["dynamic_stroke_ratio"] = float(dyn_style.get("dynamic_stroke_ratio", 0.19)) * kin["stroke_width_mult"]
            dyn_style["slant_deg"] = float(dyn_style.get("slant_deg", 6.0)) + kin["slant_delta_deg"] * 0.65
            dyn_style["wobble_px"] = max(0.15, float(dyn_style.get("wobble_px", 0.7)) * kin["wobble_mult"])
    step = sp * float(rng.uniform(0.84, 1.02))
    start_x = cx - 0.5 * step * (len(chars) - 1)
    for i, ch in enumerate(chars):
        lx = start_x + i * step + float(rng.normal(0.0, 0.04 * sp))
        ly = cy + float(rng.normal(0.0, 0.04 * sp))
        _draw_dynamic_letter(canvas, ch, lx, ly, sp, color_rgb, dyn_style, rng)


def draw_hairpin(
    canvas: StrokeCanvas,
    x0: float,
    x1: float,
    cy: float,
    sp: float,
    kind: str,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten crescendo ('cresc'/'<') or diminuendo ('dim'/'decresc'/'>') hairpin."""
    if x1 < x0:
        x0, x1 = x1, x0
    span = x1 - x0
    if span < 1.0:
        return

    k = str(kind).strip().lower()
    is_cresc = k in ("cresc", "crescendo", "<", "open_right")
    half_open = sp * float(rng.uniform(0.45, 0.72))
    base_w = max(0.9, sp * float(style.get("hairpin_stroke_ratio", 0.135)))

    if is_cresc:
        vx, ox = x0, x1
    else:
        vx, ox = x1, x0

    # Slight organic hand-drawn bow on each arm.
    for sign in (-1.0, 1.0):
        vy = cy + float(rng.normal(0.0, 0.04 * sp))
        oy = cy + sign * half_open + float(rng.normal(0.0, 0.05 * sp))
        mid_x = 0.5 * (vx + ox)
        mid_y = 0.5 * (vy + oy) + float(rng.normal(0.0, 0.07 * sp))
        pts = _eval_quad(np.array([vx, vy]), np.array([mid_x, mid_y]), np.array([ox, oy]), n=max(10, int(span / 8.0)))
        draw_calligraphic_polyline(canvas, pts, color_rgb, base_w, style, kind="hairpin")


def draw_correction_scratch(
    canvas: StrokeCanvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    kind: str = "auto",
) -> None:
    """Draw a composer/student cross-out scratch over a mistaken note or bar region."""
    lx0, lx1 = (min(x0, x1), max(x0, x1))
    ly0, ly1 = (min(y0, y1), max(y0, y1))
    w = max(sp * 0.8, lx1 - lx0)
    h = max(sp * 0.8, ly1 - ly0)

    k = str(kind).strip().lower()
    if k == "auto":
        k = str(rng.choice(["scribble", "cross_x", "hatch"]))

    stroke_w = max(1.0, sp * float(style.get("glyph_stroke_ratio", 0.18)) * float(rng.uniform(0.95, 1.35)))

    if k == "cross_x":
        # Bold X plus optional extra horizontal slash.
        p1 = np.array([[lx0, ly0], [lx1, ly1]], dtype=np.float64) + rng.normal(0.0, 0.08 * sp, size=(2, 2))
        p2 = np.array([[lx0, ly1], [lx1, ly0]], dtype=np.float64) + rng.normal(0.0, 0.08 * sp, size=(2, 2))
        draw_calligraphic_polyline(canvas, p1, color_rgb, stroke_w * 1.15, style, kind="correction")
        draw_calligraphic_polyline(canvas, p2, color_rgb, stroke_w * 1.15, style, kind="correction")
        if rng.random() < 0.5:
            ym = 0.5 * (ly0 + ly1)
            p3 = np.array([[lx0 - 0.15 * sp, ym], [lx1 + 0.15 * sp, ym + rng.normal(0.0, 0.15 * sp)]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, p3, color_rgb, stroke_w * 0.95, style, kind="correction")
    elif k == "hatch":
        # Multiple rapid parallel diagonal cross-out strokes.
        n_lines = int(rng.integers(3, 7))
        for i in range(n_lines):
            frac = (i + 0.5) / n_lines
            cx = lx0 + frac * w
            dx = 0.25 * h * float(rng.uniform(0.6, 1.4))
            pts = np.array([
                [cx - dx + rng.normal(0.0, 0.06 * sp), ly1 + rng.normal(0.0, 0.08 * sp)],
                [cx + dx + rng.normal(0.0, 0.06 * sp), ly0 + rng.normal(0.0, 0.08 * sp)],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, pts, color_rgb, stroke_w * 0.95, style, kind="correction")
    else:  # "scribble"
        # Dense back-and-forth zigzag scribble crossing out the mistake.
        n_zigs = int(rng.integers(5, 11))
        xs = np.linspace(lx0, lx1, n_zigs)
        ys = np.array([ly0 if i % 2 == 0 else ly1 for i in range(n_zigs)], dtype=np.float64)
        ctrl = np.column_stack((xs, ys)) + rng.normal(0.0, 0.12 * sp, size=(n_zigs, 2))
        curve = _eval_catmull_rom(ctrl, samples_per_seg=6)
        draw_calligraphic_polyline(canvas, curve, color_rgb, stroke_w * 1.08, style, kind="correction")


# ---------------------------------------------------------------------------
# TAB & Chord-Box Handwritten Glyph Helpers
# ---------------------------------------------------------------------------

_SMALL_CHAR_STROKES: Dict[str, List[Tuple[bool, List[Tuple[float, float]]]]] = {
    "0": [(True, [(0.0, -0.82), (-0.44, -0.34), (-0.42, 0.42), (0.0, 0.84), (0.44, 0.34), (0.42, -0.42), (0.0, -0.82)])],
    "1": [(False, [(-0.20, -0.52), (0.04, -0.84), (0.02, 0.84)])],
    "2": [(True, [(-0.40, -0.50), (-0.04, -0.84), (0.40, -0.60), (0.32, -0.06), (-0.44, 0.82), (0.46, 0.80)])],
    "3": [(True, [(-0.36, -0.66), (0.10, -0.86), (0.40, -0.42), (-0.04, -0.02), (0.44, 0.42), (0.10, 0.86), (-0.42, 0.66)])],
    "4": [(False, [(0.20, -0.84), (-0.44, 0.20), (0.46, 0.18)]), (False, [(0.20, -0.82), (0.16, 0.84)])],
    "5": [(False, [(0.40, -0.82), (-0.32, -0.80), (-0.36, -0.08)]), (True, [(-0.36, -0.08), (0.24, -0.14), (0.44, 0.38), (0.06, 0.84), (-0.40, 0.66)])],
    "6": [(True, [(0.30, -0.84), (-0.26, -0.42), (-0.44, 0.34), (-0.02, 0.84), (0.42, 0.44), (0.14, -0.06), (-0.36, 0.22)])],
    "7": [(False, [(-0.42, -0.80), (0.42, -0.84), (-0.12, 0.84)])],
    "8": [(True, [(0.02, -0.84), (-0.38, -0.46), (0.02, -0.04), (0.42, 0.42), (0.0, 0.84), (-0.42, 0.44), (-0.02, -0.02), (0.38, -0.46), (0.02, -0.84)])],
    "9": [(True, [(0.32, -0.20), (0.02, -0.84), (-0.42, -0.44), (-0.02, 0.04), (0.36, -0.26), (0.20, 0.46), (-0.20, 0.84)])],
    "H": [
        (False, [(-0.42, -0.82), (-0.42, 0.82)]),
        (False, [(0.42, -0.82), (0.42, 0.82)]),
        (False, [(-0.40, -0.02), (0.40, -0.04)]),
    ],
    "P": [
        (False, [(-0.38, -0.82), (-0.38, 0.82)]),
        (True, [(-0.38, -0.80), (0.30, -0.78), (0.44, -0.36), (0.24, 0.06), (-0.36, 0.08)]),
    ],
    "O": [(True, [(0.0, -0.76), (-0.54, -0.28), (-0.52, 0.36), (0.0, 0.76), (0.54, 0.28), (0.52, -0.36), (0.0, -0.76)])],
    "X": [
        (False, [(-0.48, -0.68), (0.48, 0.68)]),
        (False, [(-0.48, 0.68), (0.48, -0.68)]),
    ],
    "/": [(False, [(-0.36, 0.82), (0.36, -0.82)])],
    "f": [
        (True, [(0.36, -0.78), (0.04, -0.84), (-0.08, -0.20), (-0.12, 0.82)]),
        (False, [(-0.36, -0.18), (0.30, -0.22)]),
    ],
    "u": [(True, [(-0.36, -0.34), (-0.34, 0.56), (0.0, 0.78), (0.34, 0.46), (0.36, -0.34), (0.38, 0.78)])],
    "l": [(False, [(0.0, -0.84), (0.02, 0.82)])],
    "r": [(True, [(-0.28, 0.76), (-0.24, -0.32), (0.06, -0.38), (0.34, -0.14)])],
}


def _draw_small_handwritten_char(
    canvas: StrokeCanvas,
    ch: str,
    cx: float,
    cy: float,
    scale: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    stroke_ratio: float = 0.28,
    sx: float = 1.0,
    sy: float = 1.0,
) -> None:
    """Draw a single small calligraphic digit or letter centered at (cx, cy)."""
    strokes = _SMALL_CHAR_STROKES.get(ch) or _SMALL_CHAR_STROKES.get(ch.upper()) or _SMALL_CHAR_STROKES.get(ch.lower())
    if not strokes:
        return
    lw = max(0.8, scale * stroke_ratio)
    local_style = dict(style)
    local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), max(0.30, scale * 0.08))
    local_style["tremor_px"] = min(float(style.get("tremor_px", 0.25)), max(0.15, scale * 0.04))
    for smooth, raw in strokes:
        pts = _transform_local(
            np.asarray(raw, dtype=np.float64),
            cx,
            cy,
            scale,
            rng,
            local_style,
            jitter_sp=0.045,
            scale_x_range=(0.92 * sx, 1.08 * sx),
            scale_y_range=(0.92 * sy, 1.08 * sy),
        )
        path = _eval_catmull_rom(pts, 6) if (smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, lw, local_style, kind="text")


def _draw_small_handwritten_text(
    canvas: StrokeCanvas,
    text: str,
    cx: float,
    cy: float,
    scale: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    stroke_ratio: float = 0.28,
    step_mult: float = 0.96,
    sx: float = 1.0,
) -> None:
    """Draw a short string of small calligraphic characters centered at (cx, cy)."""
    chars = list(str(text))
    if not chars:
        return
    step = scale * step_mult
    x0 = cx - 0.5 * step * (len(chars) - 1)
    for i, ch in enumerate(chars):
        if ch.isspace():
            continue
        _draw_small_handwritten_char(
            canvas,
            ch,
            x0 + i * step,
            cy + float(rng.normal(0.0, scale * 0.03)),
            scale,
            color_rgb,
            style,
            rng,
            stroke_ratio=stroke_ratio,
            sx=sx,
        )


def draw_fret_number(
    canvas: StrokeCanvas,
    fret: int,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    paper_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a paper-colored knockout halo + calligraphic TAB fret number (0..24) with 2-digit kerning."""
    fret_i = max(0, min(24, int(fret)))
    text = str(fret_i)
    n_dig = len(text)

    # Paper-colored knockout halo clears the TAB string line directly behind the numeral.
    halo_rx = sp * (0.44 if n_dig == 1 else 0.70)
    halo_ry = sp * 0.42
    halo_style = {
        "stroke_opacity": 1.0,
        "opacity": 1.0,
        "ink_var": 0.0,
        "ink_dropout": 0.0,
        "grain_strength": 0.0,
        "ink_pooling": 0.0,
        "ink_granulation": 0.0,
        "ink_feather": 0.0,
        "ink_dip_period": 0,
        "wobble_px": 0.25,
        "tremor_px": 0.0,
    }
    draw_filled_blob(canvas, cx, cy, halo_rx, halo_ry, 0.0, paper_rgb, halo_style, hollow=False)

    scale = sp * 0.41
    if n_dig == 1:
        _draw_small_handwritten_char(
            canvas, text, cx, cy, scale, color_rgb, style, rng, stroke_ratio=0.32, sx=0.95
        )
    else:
        # Tight 2-digit kerning for 10..24 (extra tuck when leading digit is '1').
        kern = sp * (0.40 if text[0] == "1" else 0.46)
        _draw_small_handwritten_char(
            canvas, text[0], cx - 0.5 * kern, cy, scale * 0.96, color_rgb, style, rng, stroke_ratio=0.30, sx=0.84
        )
        _draw_small_handwritten_char(
            canvas, text[1], cx + 0.5 * kern, cy, scale * 0.96, color_rgb, style, rng, stroke_ratio=0.30, sx=0.84
        )


def draw_hopo_arc(
    canvas: StrokeCanvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kind: str,
    above: bool,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a compact hammer-on ('H') or pull-off ('P') slur arc with handwritten letter."""
    dx = x1 - x0
    dy = y1 - y0
    span = math.hypot(dx, dy)
    if span < 1.0:
        return

    sign = -1.0 if above else 1.0
    arch_h = sign * max(0.45 * sp, min(1.40 * sp, 0.22 * span + 0.30 * sp)) * float(rng.uniform(0.88, 1.14))
    p0 = np.array([x0 + rng.normal(0.0, 0.03 * sp), y0 + rng.normal(0.0, 0.03 * sp)], dtype=np.float64)
    p3 = np.array([x1 + rng.normal(0.0, 0.03 * sp), y1 + rng.normal(0.0, 0.03 * sp)], dtype=np.float64)
    p1 = p0 + np.array([dx * 0.28, dy * 0.28 + arch_h], dtype=np.float64)
    p2 = p0 + np.array([dx * 0.72, dy * 0.72 + arch_h], dtype=np.float64)
    curve = _eval_cubic(p0, p1, p2, p3, n=max(12, int(span / 4.5)))

    thin_w = max(0.80, sp * float(style.get("slur_stroke_ratio", 0.13)))
    local_style = dict(style)
    local_style["taper_start"] = 0.22
    local_style["taper_end"] = 0.22
    draw_calligraphic_polyline(
        canvas,
        curve,
        color_rgb,
        thin_w,
        local_style,
        kind="slur",
        width_profile=lambda t_arr: 0.72 + 0.80 * np.sin(math.pi * t_arr),
    )

    letter = "P" if str(kind).strip().lower().startswith("p") else "H"
    apex_x = 0.5 * (x0 + x1) + float(rng.normal(0.0, 0.04 * sp))
    apex_y = 0.5 * (y0 + y1) + 0.75 * arch_h + sign * (0.46 * sp)
    _draw_small_handwritten_char(
        canvas, letter, apex_x, apex_y, sp * 0.34, color_rgb, style, rng, stroke_ratio=0.30
    )


def draw_bend_arrow(
    canvas: StrokeCanvas,
    x: float,
    y: float,
    alter: float,
    pre_bend: bool,
    release: bool,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a handwritten TAB bend/pre-bend/release arrow + 'full' / '1/2' / '1/4' label."""
    a = abs(float(alter))
    if a >= 1.75:
        label = "full"
    elif a >= 0.75:
        label = "1/2"
    else:
        label = "1/4"

    lw = max(0.9, sp * 0.13)
    bend_h = sp * (1.60 if a >= 1.5 else 1.35) * float(rng.uniform(0.92, 1.08))
    bend_w = sp * 0.95 * float(rng.uniform(0.92, 1.08))

    def _draw_arrowhead(tip_x: float, tip_y: float, pointing_up: bool) -> None:
        ah = sp * 0.30
        aw = sp * 0.22
        sgn = 1.0 if pointing_up else -1.0
        head = np.array(
            [
                [tip_x - aw, tip_y + sgn * ah],
                [tip_x, tip_y],
                [tip_x + aw, tip_y + sgn * ah],
            ],
            dtype=np.float64,
        ) + rng.normal(0.0, sp * 0.02, size=(3, 2))
        draw_calligraphic_polyline(canvas, head, color_rgb, lw * 1.05, style, kind="articulation")

    if pre_bend:
        # Vertical pre-bend stem rising from above the fret number
        top_x = x + float(rng.normal(0.0, 0.03 * sp))
        top_y = y - bend_h
        stem = np.array([[x, y - 0.28 * sp], [top_x, top_y]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, stem, color_rgb, lw, style, kind="articulation")
        _draw_arrowhead(top_x, top_y, pointing_up=True)
        lbl_x, lbl_y = top_x, top_y - sp * 0.44
        if release:
            p0 = np.array([top_x, top_y], dtype=np.float64)
            p1 = np.array([top_x + bend_w * 0.85, top_y + bend_h * 0.08], dtype=np.float64)
            p2 = np.array([top_x + bend_w, y - 0.10 * sp], dtype=np.float64)
            rel_curve = _eval_quad(p0, p1, p2, n=14)
            draw_calligraphic_polyline(canvas, rel_curve, color_rgb, lw, style, kind="articulation")
            _draw_arrowhead(float(p2[0]), float(p2[1]), pointing_up=False)
    elif release:
        # Curved downward release arc
        p0 = np.array([x + 0.22 * sp, y - bend_h], dtype=np.float64)
        p1 = np.array([x + 0.22 * sp + bend_w * 0.85, y - bend_h * 0.92], dtype=np.float64)
        p2 = np.array([x + 0.22 * sp + bend_w, y - 0.06 * sp], dtype=np.float64)
        rel_curve = _eval_quad(p0, p1, p2, n=14)
        draw_calligraphic_polyline(canvas, rel_curve, color_rgb, lw, style, kind="articulation")
        _draw_arrowhead(float(p2[0]), float(p2[1]), pointing_up=False)
        lbl_x, lbl_y = float(p0[0] + bend_w * 0.35), float(p0[1] - sp * 0.42)
    else:
        # Standard curved upward bend arrow
        p0 = np.array([x + 0.34 * sp, y], dtype=np.float64)
        p1 = np.array([x + 0.34 * sp + bend_w * 0.88, y - bend_h * 0.08], dtype=np.float64)
        p2 = np.array([x + 0.34 * sp + bend_w, y - bend_h], dtype=np.float64)
        curve = _eval_quad(p0, p1, p2, n=14)
        draw_calligraphic_polyline(canvas, curve, color_rgb, lw, style, kind="articulation")
        _draw_arrowhead(float(p2[0]), float(p2[1]), pointing_up=True)
        lbl_x, lbl_y = float(p2[0]), float(p2[1] - sp * 0.44)

    _draw_small_handwritten_text(
        canvas,
        label,
        lbl_x,
        lbl_y,
        sp * 0.30,
        color_rgb,
        style,
        rng,
        stroke_ratio=0.30,
        step_mult=0.86,
        sx=0.88,
    )


def _frame_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def draw_chord_frame(
    canvas: StrokeCanvas,
    frame: Any,
    cx: float,
    y_bottom: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a hand-drawn 4-6 string x 4-5 fret guitar/ukulele chord-box diagram.

    Supports both dict and dataclass/object ``frame`` specifications with:
      - ``strings`` / ``frame_strings`` (4..6, default 6)
      - ``frets`` / ``frame_frets`` (4..5, default 4)
      - ``first_fret`` / ``base_fret`` (int >= 1; 1 -> heavy double nut, >1 -> '3fr'/'5fr' label)
      - ``notes`` / ``frame_notes`` (iterable of note dicts/objects with ``string``, ``fret``, optional ``barre``)
      - optional ``open_strings``, ``muted_strings``, ``barres``
    """
    n_strings = int(
        np.clip(
            _frame_get(frame, "strings", _frame_get(frame, "frame_strings", 6)) or 6,
            4,
            6,
        )
    )
    n_frets = int(
        np.clip(
            _frame_get(frame, "frets", _frame_get(frame, "frame_frets", 4)) or 4,
            4,
            5,
        )
    )
    first_fret = max(
        1,
        int(_frame_get(frame, "first_fret", _frame_get(frame, "base_fret", 1)) or 1),
    )

    col_step = sp * 0.42
    row_step = sp * 0.50
    grid_w = (n_strings - 1) * col_step
    grid_h = n_frets * row_step
    x_left = cx - 0.5 * grid_w
    y_top = y_bottom - grid_h

    grid_w_px = max(0.8, sp * 0.085)
    grid_style = dict(style)
    grid_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), max(0.35, sp * 0.035))
    grid_style["tremor_px"] = min(float(style.get("tremor_px", 0.25)), max(0.15, sp * 0.018))

    # Vertical string lines (col 0 = lowest string n_strings, col n_strings-1 = highest string 1)
    for col in range(n_strings):
        sx_i = x_left + col * col_step
        pts = np.array(
            [[sx_i, y_top], [sx_i + rng.normal(0.0, sp * 0.015), 0.5 * (y_top + y_bottom)], [sx_i, y_bottom]],
            dtype=np.float64,
        )
        draw_calligraphic_polyline(canvas, pts, color_rgb, grid_w_px, grid_style, kind="barline")

    # Horizontal fret lines
    for row in range(n_frets + 1):
        fy_i = y_top + row * row_step
        pts = np.array(
            [[x_left, fy_i], [cx, fy_i + rng.normal(0.0, sp * 0.015)], [x_left + grid_w, fy_i]],
            dtype=np.float64,
        )
        draw_calligraphic_polyline(canvas, pts, color_rgb, grid_w_px, grid_style, kind="barline")

    # Heavy double nut at top for open position, or '{first_fret}fr' numeral for higher positions
    if first_fret <= 1:
        nut_w = max(1.6, sp * 0.22)
        nut1 = np.array([[x_left - sp * 0.04, y_top], [x_left + grid_w + sp * 0.04, y_top]], dtype=np.float64)
        nut2 = np.array(
            [[x_left - sp * 0.04, y_top - sp * 0.12], [x_left + grid_w + sp * 0.04, y_top - sp * 0.12]],
            dtype=np.float64,
        )
        draw_calligraphic_polyline(canvas, nut1, color_rgb, nut_w, grid_style, kind="beam")
        draw_calligraphic_polyline(canvas, nut2, color_rgb, nut_w * 0.72, grid_style, kind="beam")
    else:
        _draw_small_handwritten_text(
            canvas,
            f"{first_fret}fr",
            x_left - sp * 0.68,
            y_top + 0.5 * row_step,
            sp * 0.30,
            color_rgb,
            style,
            rng,
            stroke_ratio=0.30,
            step_mult=0.88,
            sx=0.90,
        )

    # Collect open, muted, fretted dots, and barres
    open_cols: set[int] = set()
    muted_cols: set[int] = set()
    dots: List[Tuple[int, int]] = []
    barre_starts: Dict[int, List[int]] = {}
    barre_stops: Dict[int, List[int]] = {}

    for s_idx in (_frame_get(frame, "open_strings") or ()):
        s_i = int(s_idx)
        if 1 <= s_i <= n_strings:
            open_cols.add(n_strings - s_i)
    for s_idx in (_frame_get(frame, "muted_strings") or ()):
        s_i = int(s_idx)
        if 1 <= s_i <= n_strings:
            muted_cols.add(n_strings - s_i)

    raw_notes = _frame_get(frame, "notes", _frame_get(frame, "frame_notes", ())) or ()
    for note in raw_notes:
        s_raw = _frame_get(note, "string", None)
        if s_raw is None:
            continue
        s_i = int(s_raw)
        if not (1 <= s_i <= n_strings):
            continue
        col = n_strings - s_i
        if bool(_frame_get(note, "muted", False)):
            muted_cols.add(col)
            continue
        if bool(_frame_get(note, "open", False)):
            open_cols.add(col)
            continue
        fret_val = _frame_get(note, "fret", None)
        if fret_val is None or str(fret_val).strip().lower() in ("x", "mute", "muted", "-1"):
            muted_cols.add(col)
            continue
        f_i = int(fret_val)
        if f_i < 0:
            muted_cols.add(col)
        elif f_i == 0:
            open_cols.add(col)
        else:
            rel_f = (f_i - first_fret + 1) if (first_fret > 1 and f_i >= first_fret) else f_i
            if 1 <= rel_f <= n_frets:
                dots.append((col, rel_f))
                barre_tag = str(_frame_get(note, "barre", "") or "").strip().lower()
                if barre_tag == "start":
                    barre_starts.setdefault(rel_f, []).append(col)
                elif barre_tag == "stop":
                    barre_stops.setdefault(rel_f, []).append(col)

    # Open 'O' and muted 'X' markers above nut
    y_mark = y_top - sp * 0.42
    for col in sorted(open_cols):
        _draw_small_handwritten_char(
            canvas, "O", x_left + col * col_step, y_mark, sp * 0.24, color_rgb, style, rng, stroke_ratio=0.34
        )
    for col in sorted(muted_cols):
        _draw_small_handwritten_char(
            canvas, "X", x_left + col * col_step, y_mark, sp * 0.24, color_rgb, style, rng, stroke_ratio=0.34
        )

    # Finger dots
    dot_r = max(1.4, sp * 0.165)
    for col, rel_f in dots:
        dx_c = x_left + col * col_step + float(rng.normal(0.0, sp * 0.015))
        dy_c = y_top + (rel_f - 0.5) * row_step + float(rng.normal(0.0, sp * 0.015))
        draw_filled_blob(canvas, dx_c, dy_c, dot_r, dot_r * 0.96, 0.0, color_rgb, style, hollow=False)

    # Barre arcs (from explicit `barres` list or `barre="start"/"stop"` tags)
    barre_spans: List[Tuple[int, int, int]] = []
    for rel_f, cols_s in barre_starts.items():
        cols_e = barre_stops.get(rel_f, [])
        all_c = cols_s + cols_e
        if len(all_c) >= 2:
            barre_spans.append((rel_f, min(all_c), max(all_c)))
    for b_spec in (_frame_get(frame, "barres") or ()):
        if isinstance(b_spec, (tuple, list)) and len(b_spec) >= 3:
            b_fret, s0, s1 = int(b_spec[0]), int(b_spec[1]), int(b_spec[2])
        else:
            b_fret = int(_frame_get(b_spec, "fret", 1) or 1)
            s0 = int(_frame_get(b_spec, "from_string", _frame_get(b_spec, "start_string", n_strings)) or n_strings)
            s1 = int(_frame_get(b_spec, "to_string", _frame_get(b_spec, "end_string", 1)) or 1)
        rel_f = (b_fret - first_fret + 1) if (first_fret > 1 and b_fret >= first_fret) else b_fret
        c0 = int(np.clip(n_strings - s0, 0, n_strings - 1))
        c1 = int(np.clip(n_strings - s1, 0, n_strings - 1))
        if 1 <= rel_f <= n_frets and c0 != c1:
            barre_spans.append((rel_f, min(c0, c1), max(c0, c1)))

    for rel_f, c_lo, c_hi in barre_spans:
        bx0 = x_left + c_lo * col_step
        bx1 = x_left + c_hi * col_step
        by = y_top + (rel_f - 0.5) * row_step
        arc = _eval_quad(
            np.array([bx0, by], dtype=np.float64),
            np.array([0.5 * (bx0 + bx1), by - sp * 0.24], dtype=np.float64),
            np.array([bx1, by], dtype=np.float64),
            n=14,
        )
        draw_calligraphic_polyline(canvas, arc, color_rgb, max(1.3, sp * 0.18), style, kind="slur")
