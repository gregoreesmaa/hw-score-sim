"""Opt-in 20th/21st-century modern pen, pencil, and stationery preset suite.

Provides five distinct contemporary handwriting & stationery presets that sit
cleanly on top of ``hw_score_sim``'s rendering parameters without modifying any
default 18th/19th-century archival behavior:

1. ``modern_pencil_hb``:
   2B/HB graphite pencil on crisp white/ivory printed 10-12 staff manuscript
   paper (grainy graphite stroke texture, lighter grey-charcoal value, subtle
   eraser smudge and ghosting).
2. ``modern_ballpoint_blue``:
   Classic blue ballpoint pen (``#1a3678``-``#284c9e``) on white printed staff
   paper (uniform round nib, slight ink-glob start/stop, clean modern printed
   black staff lines contrasting with blue handwritten notation).
3. ``modern_ballpoint_black``:
   Black ballpoint/gel pen on bright-white looseleaf/spiral manuscript paper
   (with optional left-margin spiral wire binding or 3-hole punch rings).
4. ``modern_fineliner_jazz``:
   Bold black felt-tip/fine-liner pen (thick rhythmic stems/beams,
   high-contrast lead-sheet / jazz-chart feel on off-white/manila manuscript
   pad paper).
5. ``modern_rehearsal_annotated``:
   Black ink/pencil notation with subtle red/blue conductor or teacher
   rehearsal accents and margin markings on modern cream/white paper.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from .renderer import render_score_handwritten
from .styles import get_style

MODERN_PRESET_NAMES: Tuple[str, ...] = (
    "modern_pencil_hb",
    "modern_ballpoint_blue",
    "modern_ballpoint_black",
    "modern_fineliner_jazz",
    "modern_rehearsal_annotated",
)

# Shared modern-stationery baseline: crisp modern printed staves, zero archival
# yellowing/foxing/verso-bleed, and explicit opt-out of archival era overrides.
_MODERN_STATIONERY_BASE: Dict[str, Any] = {
    "era": "modern_20c_21c",
    "historical_clean": False,
    "historical_era": False,
    "sepia_mode": "none",
    "dense_archival": False,
    "dense_landscape": False,
    "staff_ruling_mode": "independent_lines",
    "rastrum_wobble": 0.0,
    "staff_curve_px": 0.45,
    "staff_slope_deg": 0.10,
    "sp_jitter_frac": 0.006,
    "staff_line_width_ratio": 0.072,
    "bleed_through": 0.0,
    "verso_bleed_strength": 0.0,
    "verso_bleed_alpha": 0.0,
    "foxing_cluster_prob": 0.0,
    "fold_crease_prob": 0.04,
    "ink_blot_prob": 0.0,
    "quill_test_prob": 0.0,
    "dog_ear_prob": 0.06,
    "scanner_border_mode": "none",
    "scanner_margin_frac": 0.0,
    "paper_binding_mode": "none",
    "paper_background_grid": "none",
    "paper_border_mode": "none",
    "omit_cont_header_prob": 0.0,
    "optical_psf_sigma": 0.48,
    "optical_sensor_grain": 0.0135,
    "optical_capillary_bleed": 0.14,
    "blank_prerule_prob": 0.12,
    "bottom_blank_staves_prob": 0.25,
    "barline_overshoot_sp": 0.14,
    "spacing_jitter": 0.13,
    "bar_width_var": 0.11,
    "end_bar_cram": 0.10,
    "hollow_open_prob": 0.10,
    "clef_ornate": 0.22,
}

_REST_MODERN_CLEAN: Dict[str, float] = {
    "lightning_z": 0.42,
    "backwards_7_hook": 0.06,
    "cursive_3": 0.14,
    "hurried_slash_zig": 0.16,
    "baroque_c_hook": 0.0,
    "calligraphic_s_curl": 0.02,
    "sharp_v_tick": 0.04,
    "baroque_flag_loop": 0.0,
    "modern_tall_z": 0.14,
    "scribble_s": 0.02,
}

_REST_JAZZ_CHARTS: Dict[str, float] = {
    "lightning_z": 0.30,
    "backwards_7_hook": 0.04,
    "cursive_3": 0.10,
    "hurried_slash_zig": 0.24,
    "baroque_c_hook": 0.0,
    "calligraphic_s_curl": 0.0,
    "sharp_v_tick": 0.06,
    "baroque_flag_loop": 0.0,
    "modern_tall_z": 0.24,
    "scribble_s": 0.02,
}

MODERN_PRESETS: Dict[str, Dict[str, Any]] = {
    "modern_pencil_hb": {
        **_MODERN_STATIONERY_BASE,
        "name": "modern_pencil_hb",
        "modern_preset": "modern_pencil_hb",
        "description": (
            "2B/HB graphite pencil on crisp white/ivory printed 10-12 staff "
            "manuscript paper with grainy graphite strokes and subtle eraser smudge."
        ),
        "implement": "graphite_pencil_hb_2b",
        "ink_rgb": (0.35, 0.35, 0.34),
        "staff_ink_rgb": (0.19, 0.19, 0.20),
        "nib_angle_deg": 24.0,
        "nib_min_ratio": 0.78,
        "stroke_scale": 0.96,
        "stroke_opacity": 0.74,
        "wobble_px": 0.78,
        "tremor_px": 0.16,
        "ink_dropout": 0.24,
        "grain_strength": 0.56,
        "ink_var": 0.22,
        "ink_pooling": 0.0,
        "slant_deg": 7.5,
        "notehead_archetype": "oval",
        "notehead_scale": 1.00,
        "notehead_angle_deg": -24.0,
        "stem_archetype": "straight_classic",
        "flag_archetype": "classic_droop",
        "beam_archetype": "straight_classic",
        "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
        "paper_type": "bright_white",
        "paper_rgb": (0.965, 0.960, 0.945),
        "paper_grain": 0.055,
        "paper_mottle": 0.030,
        "eraser_smudge_prob": 0.45,
        "palm_smear_prob": 0.24,
        "annotation_persona": "string_section_pencil",
        "overlay_density": 0.18,
        "margin_annotations_prob": 0.18,
        "measure_numbers_prob": 0.20,
        "measure_number_style": "plain",
    },
    "modern_ballpoint_blue": {
        **_MODERN_STATIONERY_BASE,
        "name": "modern_ballpoint_blue",
        "modern_preset": "modern_ballpoint_blue",
        "description": (
            "Classic blue ballpoint pen (#1a3678-#284c9e) on white printed staff "
            "paper with uniform round nib, slight ink-glob start/stop, and crisp "
            "printed black staff lines."
        ),
        "implement": "ballpoint_pen_blue",
        "ink_rgb": (0.129, 0.255, 0.545),
        "staff_ink_rgb": (0.12, 0.12, 0.13),
        "nib_angle_deg": 28.0,
        "nib_min_ratio": 0.90,
        "stroke_scale": 0.84,
        "stroke_opacity": 0.90,
        "wobble_px": 0.72,
        "tremor_px": 0.12,
        "ink_dropout": 0.09,
        "grain_strength": 0.08,
        "ink_var": 0.12,
        "ink_pooling": 0.15,
        "slant_deg": 8.0,
        "notehead_archetype": "compact",
        "notehead_scale": 0.96,
        "notehead_angle_deg": -20.0,
        "stem_archetype": "straight_classic",
        "flag_archetype": "sharp_angular_7",
        "beam_archetype": "straight_classic",
        "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
        "paper_type": "bright_white",
        "paper_rgb": (0.976, 0.976, 0.972),
        "paper_grain": 0.035,
        "paper_mottle": 0.020,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.06,
        "annotation_persona": "none",
        "overlay_density": 0.0,
        "margin_annotations_prob": 0.12,
        "measure_numbers_prob": 0.22,
        "measure_number_style": "plain",
    },
    "modern_ballpoint_black": {
        **_MODERN_STATIONERY_BASE,
        "name": "modern_ballpoint_black",
        "modern_preset": "modern_ballpoint_black",
        "description": (
            "Black ballpoint/gel pen on bright-white looseleaf or wire-spiral "
            "manuscript paper with left-margin spiral or binder punch rings."
        ),
        "implement": "ballpoint_gel_black",
        "ink_rgb": (0.095, 0.098, 0.112),
        "staff_ink_rgb": (0.14, 0.14, 0.15),
        "nib_angle_deg": 25.0,
        "nib_min_ratio": 0.92,
        "stroke_scale": 0.90,
        "stroke_opacity": 0.94,
        "wobble_px": 0.68,
        "tremor_px": 0.10,
        "ink_dropout": 0.05,
        "grain_strength": 0.06,
        "ink_var": 0.09,
        "ink_pooling": 0.08,
        "slant_deg": 6.5,
        "notehead_archetype": "oval",
        "notehead_scale": 0.98,
        "notehead_angle_deg": -22.0,
        "stem_archetype": "straight_classic",
        "flag_archetype": "classic_droop",
        "beam_archetype": "straight_classic",
        "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
        "paper_type": "spiral_notebook",
        "paper_binding_mode": "wire_spiral_left",
        "paper_rgb": (0.984, 0.984, 0.988),
        "paper_grain": 0.028,
        "paper_mottle": 0.015,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.05,
        "annotation_persona": "none",
        "overlay_density": 0.0,
        "margin_annotations_prob": 0.10,
        "measure_numbers_prob": 0.18,
        "measure_number_style": "plain",
    },
    "modern_fineliner_jazz": {
        **_MODERN_STATIONERY_BASE,
        "name": "modern_fineliner_jazz",
        "modern_preset": "modern_fineliner_jazz",
        "description": (
            "Bold black felt-tip/fine-liner pen with thick rhythmic stems and "
            "beams for high-contrast lead-sheet / jazz-chart feel on off-white "
            "or manila manuscript pad paper."
        ),
        "implement": "fineliner_felt_tip_black",
        "ink_rgb": (0.065, 0.065, 0.072),
        "staff_ink_rgb": (0.16, 0.155, 0.145),
        "nib_angle_deg": 32.0,
        "nib_min_ratio": 0.64,
        "stroke_scale": 1.32,
        "stroke_opacity": 0.96,
        "wobble_px": 0.85,
        "tremor_px": 0.10,
        "ink_dropout": 0.04,
        "grain_strength": 0.09,
        "ink_var": 0.08,
        "ink_pooling": 0.10,
        "slant_deg": 9.5,
        "notehead_archetype": "slash",
        "notehead_scale": 1.08,
        "notehead_angle_deg": -28.0,
        "stem_archetype": "heavy_thick",
        "flag_archetype": "sharp_angular_7",
        "beam_archetype": "thick_marker",
        "rest_archetype_weights": dict(_REST_JAZZ_CHARTS),
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.955, 0.938, 0.885),
        "paper_grain": 0.045,
        "paper_mottle": 0.040,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.04,
        "annotation_persona": "jazz_realbook_chart",
        "overlay_density": 0.28,
        "chord_symbols_prob": 0.40,
        "chord_symbol_style": "jazz_realbook",
        "margin_annotations_prob": 0.25,
        "measure_numbers_prob": 0.30,
        "measure_number_style": "boxed",
    },
    "modern_rehearsal_annotated": {
        **_MODERN_STATIONERY_BASE,
        "name": "modern_rehearsal_annotated",
        "modern_preset": "modern_rehearsal_annotated",
        "description": (
            "Black ink/pencil notation with subtle red and blue conductor or "
            "teacher rehearsal accents and margin markings on modern cream/white paper."
        ),
        "implement": "ink_with_rehearsal_crayon",
        "ink_rgb": (0.145, 0.145, 0.155),
        "staff_ink_rgb": (0.13, 0.13, 0.14),
        "nib_angle_deg": 26.0,
        "nib_min_ratio": 0.84,
        "stroke_scale": 0.98,
        "stroke_opacity": 0.88,
        "wobble_px": 0.76,
        "tremor_px": 0.14,
        "ink_dropout": 0.10,
        "grain_strength": 0.18,
        "ink_var": 0.14,
        "ink_pooling": 0.06,
        "slant_deg": 7.0,
        "notehead_archetype": "oval",
        "notehead_scale": 1.00,
        "notehead_angle_deg": -24.0,
        "stem_archetype": "straight_classic",
        "flag_archetype": "classic_droop",
        "beam_archetype": "straight_classic",
        "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.972, 0.968, 0.955),
        "paper_grain": 0.042,
        "paper_mottle": 0.032,
        "eraser_smudge_prob": 0.18,
        "palm_smear_prob": 0.10,
        "annotation_persona": "orchestral_conductor",
        "overlay_density": 0.58,
        "margin_annotations_prob": 0.68,
        "measure_numbers_prob": 0.45,
        "measure_number_style": "circled",
    },
}


def list_modern_presets() -> Tuple[str, ...]:
    """Return the tuple of all registered 20th/21st-century modern preset names."""
    return MODERN_PRESET_NAMES


def _jitter_preset(spec: Dict[str, Any], name: str, rng: np.random.Generator) -> Dict[str, Any]:
    """Apply realistic, preset-bounded per-page variation."""
    out = copy.deepcopy(spec)
    # Subtle universal handwriting jitter
    out["slant_deg"] = round(float(out["slant_deg"] + rng.uniform(-2.0, 2.0)), 2)
    out["stroke_scale"] = round(float(np.clip(out["stroke_scale"] * rng.uniform(0.92, 1.08), 0.72, 1.55)), 3)
    out["wobble_px"] = round(float(np.clip(out["wobble_px"] * rng.uniform(0.85, 1.20), 0.35, 1.50)), 3)
    out["optical_sensor_grain"] = round(float(rng.uniform(0.0125, 0.0155)), 4)

    if name == "modern_pencil_hb":
        # Vary between harder HB (lighter) and softer 2B (darker) graphite
        g = float(rng.uniform(0.28, 0.44))
        out["ink_rgb"] = (round(g, 4), round(g, 4), round(max(0.0, g - 0.01), 4))
        out["grain_strength"] = round(float(rng.uniform(0.46, 0.66)), 3)
        out["stroke_opacity"] = round(float(rng.uniform(0.66, 0.82)), 3)
        ivory = float(rng.uniform(0.0, 0.025))
        out["paper_rgb"] = (
            round(0.975 - ivory * 0.3, 4),
            round(0.972 - ivory * 0.5, 4),
            round(0.968 - ivory * 1.1, 4),
        )
    elif name == "modern_ballpoint_blue":
        # Classic Bic/Pilot blue ballpoint range (#1a3678 to #284c9e)
        t = float(rng.uniform(0.0, 1.0))
        r = 0.102 + t * (0.157 - 0.102)
        g = 0.212 + t * (0.298 - 0.212)
        b = 0.471 + t * (0.620 - 0.471)
        out["ink_rgb"] = (round(r, 4), round(g, 4), round(b, 4))
        out["ink_pooling"] = round(float(rng.uniform(0.10, 0.22)), 3)
        out["paper_binding_mode"] = str(rng.choice(["none", "none", "three_hole_punch"]))
    elif name == "modern_ballpoint_black":
        out["paper_binding_mode"] = str(
            rng.choice(["wire_spiral_left", "wire_spiral_left", "three_hole_punch", "none"])
        )
        v = float(rng.uniform(0.075, 0.13))
        out["ink_rgb"] = (round(v, 4), round(v + 0.003, 4), round(v + 0.014, 4))
    elif name == "modern_fineliner_jazz":
        # Off-white to warm manila manuscript pad
        warm = float(rng.uniform(0.0, 0.045))
        out["paper_rgb"] = (
            round(0.968 - warm * 0.25, 4),
            round(0.958 - warm * 0.55, 4),
            round(0.930 - warm * 1.15, 4),
        )
        out["notehead_archetype"] = str(rng.choice(["slash", "slash", "heavy_wedge", "oval"]))
        out["chord_symbols_prob"] = round(float(rng.uniform(0.25, 0.55)), 3)
    elif name == "modern_rehearsal_annotated":
        out["annotation_persona"] = str(
            rng.choice(["orchestral_conductor", "orchestral_conductor", "choral_rehearsal", "piano_conservatory"])
        )
        out["overlay_density"] = round(float(rng.uniform(0.42, 0.72)), 3)
        # Blend between black ink and dark rehearsal pencil for base notation
        v = float(rng.uniform(0.11, 0.28))
        out["ink_rgb"] = (round(v, 4), round(v, 4), round(v + 0.008, 4))

    # Realistic 20c/21c scanned manuscript paper stock variance: ~56% aged
    # warm-buff / oxidized ochre-cream 20th-century manuscript sheets alongside warm-white 21c stationery.
    aged_prob = 0.46 if name in ("modern_ballpoint_blue", "modern_ballpoint_black") else 0.62
    if float(rng.random()) < aged_prob:
        r_ag = float(rng.uniform(0.888, 0.948))
        rg_drop = float(rng.uniform(0.038, 0.072))
        yb_drop = float(rng.uniform(0.115, 0.195))
        out["paper_rgb"] = (
            round(r_ag, 4),
            round(max(0.73, r_ag - rg_drop), 4),
            round(max(0.62, r_ag - yb_drop), 4),
        )
        out["paper_mottle"] = round(float(max(out.get("paper_mottle", 0.02), rng.uniform(0.032, 0.040))), 4)
    else:
        # Even modern white stationery scanned under flatbed/overhead lighting has subtle warm-white balance
        r_w = float(rng.uniform(0.950, 0.976))
        rg_w = float(rng.uniform(0.008, 0.020))
        yb_w = float(rng.uniform(0.020, 0.046))
        out["paper_rgb"] = (
            round(r_w, 4),
            round(max(0.88, r_w - rg_w), 4),
            round(max(0.84, r_w - yb_w), 4),
        )

    return out


def get_modern_preset(
    name: str,
    *,
    seed: Optional[int] = None,
    jitter: bool = False,
) -> Dict[str, Any]:
    """Return an independent style dict for one of the 5 modern 20c/21c presets.

    Parameters
    ----------
    name:
        One of ``MODERN_PRESET_NAMES``.
    seed:
        Optional deterministic RNG seed used when ``jitter=True``.
    jitter:
        When True, applies realistic preset-bounded per-page variation (e.g.,
        blue ballpoint hue within ``#1a3678``-``#284c9e``, spiral vs 3-hole
        binding, HB vs 2B graphite darkness).
    """
    key = str(name).strip()
    if key not in MODERN_PRESETS:
        valid = ", ".join(MODERN_PRESET_NAMES)
        raise KeyError(f"Unknown modern preset {name!r}. Valid presets: {valid}")
    base = copy.deepcopy(MODERN_PRESETS[key])
    if not jitter:
        return base
    rng = np.random.default_rng(42 if seed is None else int(seed))
    return _jitter_preset(base, key, rng)


def sample_modern_preset(
    seed: Optional[int] = None,
    *,
    weights: Optional[Mapping[str, float]] = None,
    jitter: bool = True,
) -> Dict[str, Any]:
    """Deterministically sample one of the 5 modern 20c/21c presets."""
    rng = np.random.default_rng(42 if seed is None else int(seed))
    names = list(MODERN_PRESET_NAMES)
    if weights is not None:
        raw_w = np.asarray([max(0.0, float(weights.get(n, 0.0))) for n in names], dtype=np.float64)
        total = float(raw_w.sum())
        if total <= 0.0:
            raise ValueError("weights must contain at least one positive entry for MODERN_PRESET_NAMES")
        probs = raw_w / total
    else:
        probs = np.full(len(names), 1.0 / len(names), dtype=np.float64)
    chosen = str(rng.choice(names, p=probs))
    sub_seed = int(rng.integers(0, 2**31 - 1))
    return get_modern_preset(chosen, seed=sub_seed, jitter=jitter)


def apply_modern_preset(
    base_style: Union[str, Mapping[str, Any]],
    preset_name: str,
    *,
    seed: Optional[int] = None,
    jitter: bool = False,
) -> Dict[str, Any]:
    """Overlay a modern 20c/21c pen & paper preset onto an existing style.

    Does not mutate ``base_style`` or any registered archival style.
    """
    if isinstance(base_style, str):
        merged = get_style(base_style)
    else:
        merged = copy.deepcopy(dict(base_style))
    overlay = get_modern_preset(preset_name, seed=seed, jitter=jitter)
    merged.update(overlay)
    return merged


def render_modern_score(
    score_path: Union[str, Path],
    preset_name: str,
    out_png: Union[str, Path],
    *,
    seed: int = 42,
    page_w: int = 1650,
    page_h: int = 2200,
    jitter: bool = False,
    extra_style: Optional[Mapping[str, Any]] = None,
    **render_kwargs: Any,
) -> Dict[str, Any]:
    """Render a MusicXML/MuseScore score using one of the 5 modern 20c/21c presets."""
    style_dict = get_modern_preset(preset_name, seed=seed, jitter=jitter)
    if extra_style:
        style_dict.update(dict(extra_style))
    payload = render_score_handwritten(
        score_path=score_path,
        style_name=style_dict,
        out_png=out_png,
        seed=seed,
        page_w=page_w,
        page_h=page_h,
        **render_kwargs,
    )
    payload["modern_preset"] = str(style_dict.get("modern_preset", preset_name))
    return payload


__all__ = [
    "MODERN_PRESET_NAMES",
    "MODERN_PRESETS",
    "list_modern_presets",
    "get_modern_preset",
    "sample_modern_preset",
    "apply_modern_preset",
    "render_modern_score",
]
