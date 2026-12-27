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
from .styles import (
    DEFAULT_TEXT_STYLE_KNOBS,
    apply_default_text_style_knobs,
    get_style,
    sample_text_legibility_tier,
)

MODERN_PRESET_NAMES: Tuple[str, ...] = (
    "modern_pencil_hb",
    "modern_ballpoint_blue",
    "modern_ballpoint_black",
    "modern_fineliner_jazz",
    "modern_rehearsal_annotated",
    "modern_tablet_stylus",
    "jazz_leadsheet",
    "gel_pen",
    "student_notebook",
)

# Default sampling weights across 20c-21c modern presets (VARIANCE.md v4/v7 §3.1-3.2 floors)
_DEFAULT_MODERN_WEIGHTS: Dict[str, float] = {
    "modern_pencil_hb": 0.19,
    "modern_ballpoint_blue": 0.14,
    "modern_ballpoint_black": 0.09,
    "modern_fineliner_jazz": 0.08,
    "modern_rehearsal_annotated": 0.08,
    "modern_tablet_stylus": 0.11,
    "jazz_leadsheet": 0.11,
    "gel_pen": 0.10,
    "student_notebook": 0.10,
}

# Shared modern-stationery baseline: crisp modern printed staves, zero archival
# yellowing/foxing/verso-bleed, and explicit opt-out of archival era overrides.
_MODERN_STATIONERY_BASE: Dict[str, Any] = {
    "era": "modern_20c_21c",
    "subera": "contemporary_1960_2026",
    "historical_clean": False,
    "historical_era": False,
    "sepia_mode": "none",
    "dense_archival": False,
    "dense_landscape": False,
    "staff_ruling_mode": "independent_lines",
    "rastrum_wobble": 0.0,
    "staff_curve_px": 1.15,
    "staff_slope_deg": 0.32,
    "sp_jitter_frac": 0.008,
    "staff_line_width_ratio": 0.072,
    "staff_opacity": 0.74,
    "beam_junction_overshoot_sp": 0.09,
    "beam_edge_overhang_sp": 0.13,
    "stem_len_jitter_frac": 0.07,
    "bleed_through": 0.0,
    "verso_bleed_strength": 0.0,
    "verso_bleed_alpha": 0.0,
    "foxing_cluster_prob": 0.0,
    "fold_crease_prob": 0.04,
    "ink_blot_prob": 0.0,
    "quill_test_prob": 0.0,
    "dog_ear_prob": 0.06,
    "paper_vignette_scale": 0.25,
    "paper_illum_grad": 0.015,
    "scanner_border_mode": "none",
    "scanner_margin_frac": 0.0,
    "paper_binding_mode": "none",
    "paper_background_grid": "none",
    "paper_border_mode": "none",
    "omit_cont_header_prob": 0.0,
    "optical_psf_sigma": 0.38,
    "optical_sensor_grain": 0.0070,
    "optical_capillary_bleed": 0.09,
    "blank_prerule_prob": 0.12,
    "bottom_blank_staves_prob": 0.25,
    "barline_overshoot_sp": 0.14,
    "spacing_jitter": 0.13,
    "bar_width_var": 0.11,
    "end_bar_cram": 0.10,
    "hollow_open_prob": 0.10,
    "clef_ornate": 0.22,
    "overlay_density": 0.0,
    "rehearsal_graphics_density": 0.0,
    "is_tablet_stylus": False,
    "margin_annotations_prob": 0.0,
    "chord_symbols_prob": 0.0,
    "chord_symbol_style": "none",
    "iron_gall_corrosion_prob": 0.0,
    "whiteout_pasteover_prob": 0.0,
    "l3_script_style": "auto",
    "chord_font_style": "auto",
    **DEFAULT_TEXT_STYLE_KNOBS,
    "use_bspline_staff_prob": 0.0,
    "staff_bspline_knots": 5,
    "staff_bspline_amp_sp": 0.38,
    "use_motor_sampler_prob": 0.75,
    "motor_coupling_strength": 0.75,
    "ink_mass": 0.34,
    "edge_crispness": 0.30,
    "inter_system_gap_jitter": 0.08,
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
        "ink_rgb": (0.275, 0.270, 0.265),
        "staff_ink_rgb": (0.48, 0.47, 0.45),
        "staff_opacity": 0.72,
        "nib_angle_deg": 24.0,
        "nib_min_ratio": 0.78,
        "stroke_scale": 0.98,
        "stroke_opacity": 0.80,
        "wobble_px": 0.78,
        "tremor_px": 0.16,
        "ink_dropout": 0.10,
        "grain_strength": 0.48,
        "ink_var": 0.18,
        "ink_pooling": 0.0,
        "slant_deg": 7.5,
        "notehead_archetype": "oval",
        "notehead_scale": 1.00,
        "notehead_angle_deg": -24.0,
        "stem_archetype": "straight_classic",
        "flag_archetype": "classic_droop",
        "beam_archetype": "straight_classic",
        "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.942, 0.882, 0.790),
        "paper_grain": 0.032,
        "paper_mottle": 0.024,
        "eraser_smudge_prob": 0.34,
        "palm_smear_prob": 0.20,
        "annotation_persona": "string_section_pencil",
        "overlay_density": 0.0,
        "margin_annotations_prob": 0.0,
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
        "ink_rgb": (0.155, 0.265, 0.465),
        "staff_ink_rgb": (0.44, 0.435, 0.425),
        "staff_opacity": 0.74,
        "nib_angle_deg": 28.0,
        "nib_min_ratio": 0.90,
        "stroke_scale": 0.86,
        "stroke_opacity": 0.81,
        "wobble_px": 0.72,
        "tremor_px": 0.12,
        "ink_dropout": 0.08,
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
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.940, 0.884, 0.796),
        "paper_grain": 0.021,
        "paper_mottle": 0.020,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.06,
        "annotation_persona": "none",
        "overlay_density": 0.0,
        "margin_annotations_prob": 0.0,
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
        "ink_rgb": (0.235, 0.235, 0.242),
        "staff_ink_rgb": (0.44, 0.435, 0.425),
        "staff_opacity": 0.74,
        "nib_angle_deg": 25.0,
        "nib_min_ratio": 0.92,
        "stroke_scale": 0.90,
        "stroke_opacity": 0.80,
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
        "paper_rgb": (0.952, 0.928, 0.901),
        "paper_grain": 0.017,
        "paper_mottle": 0.015,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.05,
        "annotation_persona": "none",
        "overlay_density": 0.0,
        "margin_annotations_prob": 0.0,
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
        "ink_rgb": (0.215, 0.212, 0.218),
        "staff_ink_rgb": (0.43, 0.415, 0.395),
        "staff_opacity": 0.76,
        "nib_angle_deg": 32.0,
        "nib_min_ratio": 0.64,
        "stroke_scale": 1.28,
        "stroke_opacity": 0.82,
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
        "paper_rgb": (0.924, 0.852, 0.752),
        "paper_grain": 0.027,
        "paper_mottle": 0.032,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.04,
        "annotation_persona": "jazz_realbook_chart",
        "overlay_density": 0.0,
        "chord_symbols_prob": 0.0,
        "chord_symbol_style": "none",
        "margin_annotations_prob": 0.0,
        "measure_numbers_prob": 0.30,
        "measure_number_style": "boxed",
        "l3_script_style": "all_caps_copyist",
        "chord_font_style": "jazz",
        "chord_shorthand_dialect": "realbook_minus",
        "chord_superscript_prob": 0.80,
        "omit_cont_header_prob": 0.11,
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
        "ink_rgb": (0.245, 0.242, 0.246),
        "staff_ink_rgb": (0.45, 0.44, 0.425),
        "staff_opacity": 0.74,
        "nib_angle_deg": 26.0,
        "nib_min_ratio": 0.84,
        "stroke_scale": 0.98,
        "stroke_opacity": 0.80,
        "wobble_px": 0.76,
        "tremor_px": 0.14,
        "ink_dropout": 0.08,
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
        "paper_rgb": (0.940, 0.878, 0.788),
        "paper_grain": 0.025,
        "paper_mottle": 0.026,
        "eraser_smudge_prob": 0.12,
        "palm_smear_prob": 0.08,
        "annotation_persona": "orchestral_conductor",
        "overlay_density": 0.0,
        "rehearsal_graphics_density": 0.55,
        "margin_annotations_prob": 0.0,
        "measure_numbers_prob": 0.45,
        "measure_number_style": "circled",
    },
    "modern_tablet_stylus": {
        **_MODERN_STATIONERY_BASE,
        "name": "modern_tablet_stylus",
        "modern_preset": "modern_tablet_stylus",
        "subera": "contemporary_1960_2026",
        "description": (
            "Clean digital tablet / Apple Pencil / e-ink stylus preset: crisp "
            "anti-aliased pressure-sensitive strokes on pure white (#FFFFFF), "
            "e-ink light gray (#F2F2EE), or dark-mode (#121212), with zero paper "
            "grain, foxing, or vignette."
        ),
        "implement": "tablet_stylus",
        "is_tablet_stylus": True,
        "use_bspline_staff": False,
        "use_bspline_staff_prob": 0.0,
        "use_motor_sampler": False,
        "use_motor_sampler_prob": 0.0,
        "motor_coupling_strength": 0.0,
        "substrate": "tablet_white",
        "ink_rgb": (0.145, 0.148, 0.155),
        "staff_ink_rgb": (0.46, 0.46, 0.47),
        "staff_opacity": 0.78,
        "nib_angle_deg": 22.0,
        "nib_min_ratio": 0.72,
        "stroke_scale": 0.96,
        "stroke_opacity": 0.90,
        "wobble_px": 0.45,
        "tremor_px": 0.04,
        "ink_dropout": 0.0,
        "grain_strength": 0.0,
        "ink_var": 0.05,
        "ink_pooling": 0.0,
        "slant_deg": 5.0,
        "notehead_archetype": "oval",
        "notehead_scale": 0.98,
        "notehead_angle_deg": -22.0,
        "stem_archetype": "straight_classic",
        "flag_archetype": "classic_droop",
        "beam_archetype": "straight_classic",
        "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
        "paper_type": "bright_white",
        "paper_rgb": (1.0, 1.0, 1.0),
        "paper_grain": 0.0,
        "paper_mottle": 0.0,
        "paper_vignette_scale": 0.0,
        "paper_illum_grad": 0.0,
        "optical_psf_sigma": 0.0,
        "optical_sensor_grain": 0.0,
        "optical_capillary_bleed": 0.0,
        "optical_laid_wire_amp": 0.0,
        "fold_crease_prob": 0.0,
        "dog_ear_prob": 0.0,
        "eraser_smudge_prob": 0.0,
        "palm_smear_prob": 0.0,
        "whiteout_pasteover_prob": 0.0,
        "paper_binding_mode": "none",
        "scanner_border_mode": "none",
        "scanner_margin_frac": 0.0,
        "annotation_persona": "none",
        "overlay_density": 0.0,
        "rehearsal_graphics_density": 0.0,
        "margin_annotations_prob": 0.0,
        "measure_numbers_prob": 0.20,
        "measure_number_style": "plain",
    },
}

JAZZ_LEADSHEET_PRESET: Dict[str, Any] = {
    **_MODERN_STATIONERY_BASE,
    "name": "jazz_leadsheet",
    "modern_preset": "jazz_leadsheet",
    "era": "1970s_jazz",
    "subera": "contemporary_1960_2026",
    "description": (
        "1950s-2020s Real-Book jazz lead-sheet hand with bold felt-tip marker strokes, "
        "angled slash noteheads, OFL-1.1 jazz chord-symbol typography, and warm aged "
        "manila or photocopy paper."
    ),
    "implement": "felt_tip_marker_realbook",
    "ink_rgb": (0.105, 0.102, 0.108),
    "staff_ink_rgb": (0.420, 0.405, 0.385),
    "staff_opacity": 0.78,
    "nib_angle_deg": 42.0,
    "nib_min_ratio": 0.42,
    "stroke_scale": 1.34,
    "stroke_opacity": 0.86,
    "wobble_px": 0.90,
    "tremor_px": 0.09,
    "ink_dropout": 0.04,
    "grain_strength": 0.08,
    "ink_var": 0.10,
    "ink_pooling": 0.20,
    "ink_feather": 0.14,
    "slant_deg": 8.5,
    "notehead_archetype": "slash",
    "notehead_scale": 1.12,
    "notehead_angle_deg": -38.0,
    "stem_archetype": "heavy_thick",
    "flag_archetype": "sharp_angular_7",
    "beam_archetype": "thick_marker",
    "beam_slope_style": "horizontal_flat",
    "beam_thickness_scale": 1.35,
    "barline_archetype": "heavy_thick_marker",
    "barline_overshoot_sp": 0.26,
    "rest_archetype_weights": dict(_REST_JAZZ_CHARTS),
    "paper_type": "cream_manuscript",
    "substrate": "aged_manila",
    "paper_rgb": (0.932, 0.896, 0.815),
    "paper_grain": 0.032,
    "paper_mottle": 0.036,
    "bleed_through": 0.05,
    "eraser_smudge_prob": 0.04,
    "palm_smear_prob": 0.05,
    "annotation_persona": "jazz_realbook_chart",
    "overlay_density": 0.0,
    "chord_symbols_prob": 0.0,
    "chord_symbol_style": "none",
    "margin_annotations_prob": 0.0,
    "measure_numbers_prob": 0.35,
    "measure_number_style": "boxed",
    "omit_cont_header_prob": 0.12,
    "dynamic_archetype": "jazz_block_marker",
    "volta_archetype": "classic_open_right",
    "volta_hook_style": "vertical_realbook",
    "volta_stub_prob": 0.78,
    "volta_open_right_prob": 0.85,
    "l3_script_style": "jazz_copyist",
    "chord_font_style": "jazz",
    "chord_shorthand_dialect": "realbook_minus",
    "chord_superscript_prob": 0.85,
    "chord_stacked_alt_prob": 0.55,
    "chord_root_acc_superscript_prob": 0.45,
    "use_scorestroke_vectors": True,
    "scorestroke_blend": 0.35,
    "ink_mass": 0.38,
    "edge_crispness": 0.32,
    "inter_system_gap_jitter": 0.08,
}

MODERN_PRESETS["jazz_leadsheet"] = copy.deepcopy(JAZZ_LEADSHEET_PRESET)
MODERN_PRESETS["gel_pen"] = {
    **_MODERN_STATIONERY_BASE,
    "name": "gel_pen",
    "modern_preset": "gel_pen",
    "subera": "contemporary_1960_2026",
    "description": (
        "Smooth pigment gel-ink rollerball (0.5mm-0.7mm) with dense uniform-width "
        "strokes, crisp edges, and slight start/stop ink pooling on modern stock."
    ),
    "implement": "gel_pen",
    "ink_rgb": (0.115, 0.145, 0.245),
    "staff_ink_rgb": (0.45, 0.445, 0.435),
    "staff_opacity": 0.74,
    "nib_angle_deg": 20.0,
    "nib_min_ratio": 0.94,
    "stroke_scale": 0.94,
    "stroke_opacity": 0.88,
    "wobble_px": 0.62,
    "tremor_px": 0.08,
    "ink_dropout": 0.03,
    "grain_strength": 0.04,
    "ink_var": 0.07,
    "ink_pooling": 0.14,
    "ink_feather": 0.05,
    "ink_mass": 0.38,
    "edge_crispness": 0.38,
    "slant_deg": 6.0,
    "notehead_archetype": "oval",
    "notehead_scale": 0.98,
    "notehead_angle_deg": -22.0,
    "stem_archetype": "straight_classic",
    "flag_archetype": "classic_droop",
    "beam_archetype": "straight_classic",
    "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
    "paper_type": "cream_manuscript",
    "paper_rgb": (0.946, 0.924, 0.876),
    "paper_grain": 0.016,
    "paper_mottle": 0.014,
    "eraser_smudge_prob": 0.0,
    "palm_smear_prob": 0.08,
    "annotation_persona": "none",
    "overlay_density": 0.0,
    "margin_annotations_prob": 0.0,
    "measure_numbers_prob": 0.20,
    "measure_number_style": "plain",
}
MODERN_PRESETS["student_notebook"] = {
    **_MODERN_STATIONERY_BASE,
    "name": "student_notebook",
    "modern_preset": "student_notebook",
    "subera": "contemporary_1960_2026",
    "description": (
        "Student spiral or 3-ring looseleaf notebook homework with ruled background "
        "lines, binder holes, uneven spacing/end-bar cramming, and everyday pen/pencil."
    ),
    "implement": "ballpoint",
    "ink_rgb": (0.140, 0.225, 0.440),
    "staff_ink_rgb": (0.43, 0.435, 0.445),
    "staff_opacity": 0.74,
    "nib_angle_deg": 26.0,
    "nib_min_ratio": 0.88,
    "stroke_scale": 0.88,
    "stroke_opacity": 0.80,
    "wobble_px": 1.10,
    "tremor_px": 0.16,
    "ink_dropout": 0.09,
    "grain_strength": 0.12,
    "ink_var": 0.14,
    "ink_pooling": 0.10,
    "ink_mass": 0.32,
    "edge_crispness": 0.28,
    "slant_deg": 5.5,
    "notehead_archetype": "compact",
    "notehead_scale": 0.94,
    "notehead_angle_deg": -19.0,
    "stem_archetype": "straight_classic",
    "flag_archetype": "classic_droop",
    "beam_archetype": "straight_classic",
    "rest_archetype_weights": dict(_REST_MODERN_CLEAN),
    "paper_type": "spiral_notebook",
    "paper_binding_mode": "wire_spiral_left",
    "paper_rgb": (0.950, 0.935, 0.905),
    "paper_grain": 0.020,
    "paper_mottle": 0.016,
    "eraser_smudge_prob": 0.18,
    "palm_smear_prob": 0.10,
    "spacing_jitter": 0.24,
    "bar_width_var": 0.22,
    "end_bar_cram": 0.24,
    "annotation_persona": "none",
    "overlay_density": 0.0,
    "margin_annotations_prob": 0.0,
    "measure_numbers_prob": 0.15,
    "measure_number_style": "plain",
}


def list_modern_presets() -> Tuple[str, ...]:
    """Return the tuple of all registered 20th/21st-century modern preset names."""
    return MODERN_PRESET_NAMES


_MODERN_STEM_ARCHETYPES: Tuple[str, ...] = (
    "straight_classic",
    "hairline_needle",
    "heavy_thick",
    "bowed_right",
    "bowed_left",
    "short_stubby",
    "tall_spindly",
    "steep_forward_slant",
    "back_slant_lefty",
    "flared_base",
)

_MODERN_BEAM_ARCHETYPES: Tuple[str, ...] = (
    "straight_classic",
    "thick_marker",
    "hairline_thin",
    "arched_convex",
    "sagged_concave",
    "tapered_wedge",
    "overhanging_ends",
    "short_clipped",
    "tight_crammed_bars",
)

_MODERN_NOTEHEAD_ARCHETYPES: Tuple[str, ...] = (
    "oval",
    "compact",
    "slash",
    "teardrop",
    "heavy_wedge",
    "slim_oval",
    "broad_nib_lozenge",
)


def _jitter_preset(spec: Dict[str, Any], name: str, rng: np.random.Generator) -> Dict[str, Any]:
    """Apply realistic, preset-bounded per-page variation (v0.10.9 de-collapsed)."""
    out = copy.deepcopy(spec)
    apply_default_text_style_knobs(out)
    # Broad handwriting & continuous scribe-DNA jitter (VARIANCE.md v4 §3.2)
    out["slant_deg"] = round(float(np.clip(0.25 * out["slant_deg"] + rng.uniform(-24.0, 26.0), -22.0, 26.0)), 2)
    out["stroke_scale"] = round(float(np.clip(out["stroke_scale"] * rng.uniform(0.78, 1.42), 0.68, 1.65)), 3)
    base_nmr = float(out.get("nib_min_ratio", 0.78))
    if float(rng.random()) < 0.25:
        out["nib_min_ratio"] = round(float(rng.uniform(0.28, 0.58)), 3)
    else:
        out["nib_min_ratio"] = round(float(np.clip(base_nmr * rng.uniform(0.75, 1.15), 0.30, 0.98)), 3)
    out["stroke_opacity"] = round(float(rng.uniform(0.62, 0.95)), 3)
    out["wobble_px"] = round(float(np.clip(out["wobble_px"] * rng.uniform(0.80, 1.38), 0.38, 1.75)), 3)
    out["bar_width_var"] = round(float(rng.uniform(0.08, 0.32)), 4)
    out["spacing_jitter"] = round(float(rng.uniform(0.08, 0.35)), 4)
    out["barline_overshoot_sp"] = round(float(rng.uniform(0.04, 0.42)), 4)
    out["sp_jitter_frac"] = round(float(rng.uniform(0.015, 0.055)), 4)
    out["notehead_angle_deg"] = round(float(rng.uniform(-40.0, -18.0)), 2)
    out["optical_psf_sigma"] = round(float(rng.uniform(0.32, 0.56)), 4)
    out["optical_sensor_grain"] = round(float(rng.uniform(0.0050, 0.0090)), 4)
    out["optical_capillary_bleed"] = round(float(rng.uniform(0.06, 0.12)), 4)
    out["staff_opacity"] = round(float(rng.uniform(0.65, 0.78)), 3)
    out["paper_grain"] = round(float(np.clip(out.get("paper_grain", 0.026) * rng.uniform(0.45, 1.05), 0.008, 0.036)), 4)
    out["paper_mottle"] = round(float(np.clip(out.get("paper_mottle", 0.032) * rng.uniform(0.30, 0.90), 0.008, 0.044)), 4)
    out["inter_system_gap_jitter"] = round(float(rng.uniform(0.04, 0.12)), 4)
    out["ink_mass"] = round(float(rng.uniform(0.22, 0.46)), 3)
    out["edge_crispness"] = round(float(rng.uniform(0.18, 0.42)), 3)

    # Morphological & structural archetype jitter (v0.10.9 + natural join/slope variation)
    out["notehead_aspect"] = round(float(rng.uniform(0.60, 1.50)), 3)
    out["notehead_fill_density"] = round(float(rng.uniform(0.55, 1.25)), 3)
    out["stem_length_scale"] = round(float(rng.uniform(0.78, 1.28)), 3)
    out["beam_thickness_scale"] = round(float(rng.uniform(0.70, 1.55)), 3)
    out["nib_anisotropy"] = round(float(rng.uniform(0.0, 0.55)), 3)
    out["staff_curve_px"] = round(float(rng.uniform(0.35, 2.40)), 3)
    out["staff_slope_deg"] = round(float(rng.uniform(-0.45, 0.45)), 3)
    out["staff_line_width_ratio"] = round(float(rng.uniform(0.068, 0.105)), 4)
    out["beam_junction_overshoot_sp"] = round(float(rng.uniform(0.04, 0.18)), 3)
    out["beam_edge_overhang_sp"] = round(float(rng.uniform(0.06, 0.24)), 3)
    out["stem_len_jitter_frac"] = round(float(rng.uniform(0.04, 0.11)), 3)

    out["stem_archetype"] = str(_MODERN_STEM_ARCHETYPES[int(rng.integers(0, len(_MODERN_STEM_ARCHETYPES)))])
    out["beam_archetype"] = str(_MODERN_BEAM_ARCHETYPES[int(rng.integers(0, len(_MODERN_BEAM_ARCHETYPES)))])
    out["notehead_archetype"] = str(_MODERN_NOTEHEAD_ARCHETYPES[int(rng.integers(0, len(_MODERN_NOTEHEAD_ARCHETYPES)))])

    if name == "modern_pencil_hb":
        # Vary between crisp 2H/HB and dark 2B/4B graphite with broad ink contrast
        g = float(rng.uniform(0.175, 0.375))
        warm_t = float(rng.uniform(-0.015, 0.028))
        out["ink_rgb"] = (
            round(float(np.clip(g + warm_t, 0.15, 0.40)), 4),
            round(float(np.clip(g + 0.35 * warm_t, 0.15, 0.395)), 4),
            round(float(np.clip(g - 0.85 * warm_t - 0.006, 0.14, 0.385)), 4),
        )
        sg = float(np.clip(g + rng.uniform(0.14, 0.26), 0.38, 0.58))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.008, 4), round(sg - 0.016, 4))
        out["grain_strength"] = round(float(rng.uniform(0.42, 0.62)), 3)
        out["stroke_opacity"] = round(float(rng.uniform(0.62, 0.88)), 3)
        out["ink_dropout"] = round(float(rng.uniform(0.05, 0.15)), 3)
    elif name == "modern_ballpoint_blue":
        # Broad navy/indigo/royal ballpoint ink spectrum on soft mid-gray staves
        t = float(rng.uniform(0.0, 1.0))
        r = 0.085 + t * (0.215 - 0.085) + float(rng.uniform(-0.015, 0.015))
        g = 0.155 + t * (0.330 - 0.155) + float(rng.uniform(-0.018, 0.018))
        b = 0.310 + t * (0.565 - 0.310) + float(rng.uniform(-0.020, 0.020))
        out["ink_rgb"] = (
            round(float(np.clip(r, 0.06, 0.25)), 4),
            round(float(np.clip(g, 0.13, 0.36)), 4),
            round(float(np.clip(b, 0.28, 0.60)), 4),
        )
        sg = float(rng.uniform(0.38, 0.54))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.005, 4), round(sg - 0.012, 4))
        out["stroke_opacity"] = round(float(rng.uniform(0.64, 0.93)), 3)
        out["ink_pooling"] = round(float(rng.uniform(0.08, 0.22)), 3)
    elif name == "modern_ballpoint_black":
        v = float(rng.uniform(0.105, 0.315))
        warm_t = float(rng.uniform(-0.018, 0.032))
        out["ink_rgb"] = (
            round(float(np.clip(v + warm_t, 0.08, 0.34)), 4),
            round(float(np.clip(v + 0.25 * warm_t + 0.002, 0.08, 0.335)), 4),
            round(float(np.clip(v - 0.65 * warm_t + 0.006, 0.08, 0.33)), 4),
        )
        sg = float(np.clip(v + rng.uniform(0.15, 0.28), 0.38, 0.55))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.006, 4), round(sg - 0.014, 4))
        out["stroke_opacity"] = round(float(rng.uniform(0.65, 0.95)), 3)
    elif name == "modern_fineliner_jazz":
        out["notehead_archetype"] = str(rng.choice(["slash", "slash", "heavy_wedge", "oval", "compact"]))
        out["l3_script_style"] = "all_caps_copyist"
        out["chord_font_style"] = "jazz"
        out["chord_shorthand_dialect"] = str(
            rng.choice(["realbook_minus", "realbook_minus", "realbook_symbol", "berklee_jazz", "studio_compact", "standard"])
        )
        out["chord_superscript_prob"] = round(float(rng.uniform(0.65, 0.92)), 3)
        out["chord_stacked_alt_prob"] = round(float(rng.uniform(0.35, 0.75)), 3)
        out["chord_root_acc_superscript_prob"] = round(float(rng.uniform(0.25, 0.65)), 3)
        out["volta_archetype"] = str(
            rng.choice(["classic_open_right", "angled_hook_jazz", "slanted_roof_hurried", "classic_open_right"])
        )
        out["volta_hook_style"] = str(
            rng.choice(["vertical_realbook", "vertical_realbook", "vertical_realbook", "angled"])
        )
        out["volta_stub_prob"] = round(float(rng.uniform(0.60, 0.85)), 3)
        out["volta_open_right_prob"] = round(float(rng.uniform(0.65, 0.88)), 3)
        v = float(rng.uniform(0.085, 0.295))
        warm_t = float(rng.uniform(-0.016, 0.030))
        out["ink_rgb"] = (
            round(float(np.clip(v + warm_t, 0.06, 0.32)), 4),
            round(float(np.clip(v + 0.30 * warm_t, 0.06, 0.315)), 4),
            round(float(np.clip(v - 0.55 * warm_t + 0.006, 0.06, 0.31)), 4),
        )
        sg = float(np.clip(v + rng.uniform(0.16, 0.28), 0.38, 0.54))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.010, 4), round(sg - 0.022, 4))
        out["stroke_opacity"] = round(float(rng.uniform(0.70, 0.95)), 3)
        out["omit_cont_header_prob"] = round(float(rng.uniform(0.08, 0.15)), 4)
    elif name == "gel_pen":
        u_gel = float(rng.random())
        if u_gel < 0.45:
            # Deep pigment black gel
            v = float(rng.uniform(0.108, 0.240))
            out["ink_rgb"] = (round(v, 4), round(v + 0.002, 4), round(v + 0.008, 4))
        elif u_gel < 0.80:
            # Navy/indigo gel
            v = float(rng.uniform(0.100, 0.190))
            out["ink_rgb"] = (round(v, 4), round(v + 0.032, 4), round(min(0.42, v + 0.145), 4))
        else:
            # Dark charcoal-plum / forest gel
            v = float(rng.uniform(0.110, 0.230))
            out["ink_rgb"] = (round(v + 0.022, 4), round(v, 4), round(v + 0.034, 4))
        sg = float(rng.uniform(0.40, 0.54))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.005, 4), round(sg - 0.012, 4))
        out["nib_min_ratio"] = round(float(rng.uniform(0.88, 0.97)), 3)
        out["ink_pooling"] = round(float(rng.uniform(0.10, 0.24)), 3)
        out["stroke_opacity"] = round(float(rng.uniform(0.76, 0.95)), 3)
    elif name == "student_notebook":
        u_stu = float(rng.random())
        if u_stu < 0.45:
            # Student blue ballpoint
            out["implement"] = "ballpoint"
            t = float(rng.uniform(0.0, 1.0))
            out["ink_rgb"] = (
                round(0.095 + 0.095 * t, 4),
                round(0.175 + 0.125 * t, 4),
                round(0.340 + 0.165 * t, 4),
            )
            out["eraser_smudge_prob"] = 0.04
        elif u_stu < 0.75:
            # Student HB/2B graphite pencil
            out["implement"] = "pencil_hb"
            g = float(rng.uniform(0.20, 0.34))
            out["ink_rgb"] = (round(g + 0.005, 4), round(g, 4), round(g - 0.006, 4))
            out["grain_strength"] = round(float(rng.uniform(0.34, 0.52)), 3)
            out["eraser_smudge_prob"] = round(float(rng.uniform(0.20, 0.42)), 3)
        else:
            # Student black gel / ballpoint
            out["implement"] = "gel_pen"
            v = float(rng.uniform(0.115, 0.265))
            out["ink_rgb"] = (round(v, 4), round(v + 0.002, 4), round(v + 0.006, 4))
            out["eraser_smudge_prob"] = 0.04
        sg = float(rng.uniform(0.40, 0.53))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg, 4), round(sg + 0.008, 4))
        out["stroke_opacity"] = round(float(rng.uniform(0.64, 0.90)), 3)
        out["spacing_jitter"] = round(float(rng.uniform(0.16, 0.34)), 4)
        out["end_bar_cram"] = round(float(rng.uniform(0.14, 0.34)), 4)
    elif name == "modern_rehearsal_annotated":
        out["annotation_persona"] = str(
            rng.choice(["orchestral_conductor", "orchestral_conductor", "choral_rehearsal", "piano_conservatory"])
        )
        # Blend between charcoal ink, warm sepia-black, and rehearsal pencil with broad contrast
        v = float(rng.uniform(0.120, 0.335))
        warm_t = float(rng.uniform(-0.016, 0.034))
        out["ink_rgb"] = (
            round(float(np.clip(v + warm_t, 0.10, 0.36)), 4),
            round(float(np.clip(v + 0.30 * warm_t, 0.10, 0.355)), 4),
            round(float(np.clip(v - 0.65 * warm_t + 0.006, 0.10, 0.35)), 4),
        )
        sg = float(np.clip(v + rng.uniform(0.15, 0.27), 0.39, 0.55))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.008, 4), round(sg - 0.018, 4))
        out["stroke_opacity"] = round(float(rng.uniform(0.62, 0.92)), 3)
        out["rehearsal_graphics_density"] = round(float(rng.uniform(0.45, 0.75)), 3)
    elif name == "modern_tablet_stylus":
        # Clean digital tablet / stylus / e-ink preset:
        # 65% pure white (#FFFFFF), 25% e-ink light gray (#F2F2EE), 10% dark-mode (#121212)
        out["is_tablet_stylus"] = True
        out["use_bspline_staff"] = False
        out["use_bspline_staff_prob"] = 0.0
        out["use_motor_sampler"] = False
        out["use_motor_sampler_prob"] = 0.0
        out["motor_coupling_strength"] = 0.0
        out["subera"] = "contemporary_1960_2026"
        out["paper_grain"] = 0.0
        out["paper_mottle"] = 0.0
        out["paper_vignette_scale"] = 0.0
        out["paper_illum_grad"] = 0.0
        out["optical_psf_sigma"] = 0.0
        out["optical_sensor_grain"] = 0.0
        out["optical_capillary_bleed"] = 0.0
        out["optical_laid_wire_amp"] = 0.0
        out["fold_crease_prob"] = 0.0
        out["foxing_cluster_prob"] = 0.0
        out["dog_ear_prob"] = 0.0
        out["eraser_smudge_prob"] = 0.0
        out["palm_smear_prob"] = 0.0
        out["whiteout_pasteover_prob"] = 0.0
        out["paper_binding_mode"] = "none"
        out["paper_background_grid"] = "none"
        out["scanner_border_mode"] = "none"
        out["scanner_margin_frac"] = 0.0
        out["ink_dropout"] = 0.0
        out["grain_strength"] = 0.0
        out["ink_pooling"] = 0.0
        out["wobble_px"] = round(float(rng.uniform(0.32, 0.65)), 3)
        out["tremor_px"] = round(float(rng.uniform(0.02, 0.06)), 3)
        out["staff_curve_px"] = round(float(rng.uniform(0.0, 0.35)), 3)
        out["staff_slope_deg"] = round(float(rng.uniform(-0.12, 0.12)), 3)
        out["stroke_opacity"] = round(float(rng.uniform(0.86, 0.96)), 3)
        out["overlay_density"] = 0.0
        out["margin_annotations_prob"] = 0.0
        out["chord_symbols_prob"] = 0.0
        out["chord_symbol_style"] = "none"
        out["rehearsal_graphics_density"] = round(float(rng.uniform(0.25, 0.45)), 3) if float(rng.random()) < 0.12 else 0.0
        if out.get("l3_script_style") in (None, "auto"):
            out["l3_script_style"] = "all_caps_copyist" if float(rng.random()) < 0.50 else "modern_mixed"

        u_tab = float(rng.random())
        if u_tab < 0.65:
            # Pure white tablet canvas (#FFFFFF)
            out["paper_rgb"] = (1.0, 1.0, 1.0)
            out["paper_type"] = "bright_white"
            out["substrate"] = "tablet_white"
            v = float(rng.uniform(0.06, 0.18))
            out["ink_rgb"] = (round(v, 4), round(v, 4), round(min(0.26, v + float(rng.uniform(0.0, 0.05))), 4))
            sg = float(rng.uniform(0.42, 0.56))
            out["staff_ink_rgb"] = (round(sg, 4), round(sg, 4), round(sg, 4))
        elif u_tab < 0.90:
            # E-ink light gray (#F2F2EE)
            out["paper_rgb"] = (0.949, 0.949, 0.9333)
            out["paper_type"] = "bright_white"
            out["substrate"] = "eink_gray"
            v = float(rng.uniform(0.10, 0.22))
            out["ink_rgb"] = (round(v, 4), round(v, 4), round(v, 4))
            sg = float(rng.uniform(0.44, 0.56))
            out["staff_ink_rgb"] = (round(sg, 4), round(sg, 4), round(sg - 0.01, 4))
        else:
            # Dark-mode tablet (#121212) with crisp light strokes on dark background
            out["paper_rgb"] = (0.0706, 0.0706, 0.0706)
            out["paper_type"] = "bright_white"
            out["substrate"] = "tablet_dark"
            lv = float(rng.uniform(0.86, 0.95))
            out["ink_rgb"] = (round(lv, 4), round(lv, 4), round(min(0.98, lv + 0.02), 4))
            sg = float(rng.uniform(0.42, 0.54))
            out["staff_ink_rgb"] = (round(sg, 4), round(sg, 4), round(min(0.58, sg + 0.02), 4))
        if str(out.get("text_legibility_tier") or "auto").strip().lower() in ("", "auto"):
            out["text_legibility_tier"] = sample_text_legibility_tier(out, rng)
        return out

    # Zero decorative non-GT text overlays by default (§5.2)
    out["overlay_density"] = 0.0
    out["margin_annotations_prob"] = 0.0
    out["chord_symbols_prob"] = 0.0
    out["chord_symbol_style"] = "none"

    # Safe non-text graphical rehearsal annotations on ~12% of other modern presets too
    if name != "modern_rehearsal_annotated":
        out["rehearsal_graphics_density"] = (
            round(float(rng.uniform(0.25, 0.45)), 3) if float(rng.random()) < 0.12 else 0.0
        )

    # 20c-21c L3 copyist script style: ~55% ALL-CAPS copyist vs ~45% modern mixed
    if out.get("l3_script_style") in (None, "auto"):
        out["l3_script_style"] = "all_caps_copyist" if float(rng.random()) < 0.55 else "modern_mixed"

    # Non-GT white-out / paste-over / erased-ghost edit rate capped <= 5% (§3.2, single-roll in manuscript_marks)
    out["whiteout_pasteover_prob"] = 0.04

    # >= 15% 20c-21c pad substrates: green/cyan/faint-gray, graph/grid, or freehand-ruled pad (§3.2)
    if float(rng.random()) < 0.20:
        pad_grid = str(
            rng.choice(
                [
                    "green_pad_grid",
                    "cyan_pad_grid",
                    "faint_gray_lined",
                    "graph_5mm",
                    "freehand_ruled_pad",
                ]
            )
        )
        out["paper_background_grid"] = pad_grid
        if pad_grid == "freehand_ruled_pad":
            out["staff_ruling_mode"] = "freehand_rulerless_sketch"
            out["staff_curve_px"] = round(float(rng.uniform(1.0, 2.8)), 3)
            out["rastrum_wobble"] = round(float(rng.uniform(0.6, 1.8)), 3)
            out["use_bspline_staff_prob"] = 0.30

    # Contemporary 20c-21c stationery prior (VARIANCE.md v4 §3.2):
    #   18% warm ivory/cream manuscript stock, 12% aged 20c manila/wood-pulp,
    #   8% cool-gray photocopy, 62% clean bright/off-white modern stock.
    u_st = float(rng.random())
    g_ratio = float(rng.uniform(0.58, 0.61))
    if u_st < 0.18:
        # Warm ivory / cream manuscript stock (b* ~ 12.5-15.5, a* ~ +1.4..+2.3)
        r_p = float(rng.uniform(0.905, 0.955))
        c_rb = float(rng.uniform(0.135, 0.180))
        b_p = max(0.70, r_p - c_rb)
        g_p = b_p + g_ratio * (r_p - b_p)
        out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
        out["paper_type"] = "cream_manuscript"
        out["substrate"] = "cream_manuscript"
        out["subera"] = "contemporary_1960_2026"
        out["paper_mottle"] = round(float(rng.uniform(0.008, 0.032)), 4)
    elif u_st < 0.30:
        # Aged 20c wood-pulp buff / manila / warm notebook sheet (b* ~ 14.5-19.5, a* ~ +1.7..+2.7)
        r_p = float(rng.uniform(0.840, 0.925))
        c_rb = float(rng.uniform(0.165, 0.230))
        b_p = max(0.58, r_p - c_rb)
        g_p = b_p + g_ratio * (r_p - b_p)
        out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
        out["paper_type"] = "cream_manuscript"
        out["substrate"] = "aged_manila"
        out["subera"] = "early_20c_1900_1959"
        out["paper_mottle"] = round(float(rng.uniform(0.012, 0.040)), 4)
    elif u_st < 0.38:
        # Cool-gray photocopy / library scan
        g0 = float(rng.uniform(0.835, 0.915))
        r_p = g0 - float(rng.uniform(0.0, 0.005))
        b_p = g0 + float(rng.uniform(0.0, 0.006))
        out["paper_rgb"] = (round(r_p, 4), round(g0, 4), round(min(0.93, b_p), 4))
        out["paper_type"] = "bright_white"
        out["substrate"] = "photocopy_gray"
        out["subera"] = "contemporary_1960_2026"
        out["paper_mottle"] = round(float(rng.uniform(0.006, 0.020)), 4)
    else:
        # Clean bright / off-white modern stock (62% of modern 20c-21c paper pages)
        r_p = float(rng.uniform(0.945, 0.988))
        c_rb = float(rng.uniform(0.006, 0.065))
        b_p = max(0.87, r_p - c_rb)
        g_p = b_p + float(rng.uniform(0.52, 0.62)) * (r_p - b_p)
        out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
        out["paper_type"] = "bright_white"
        out["substrate"] = "bright_white"
        out["subera"] = "contemporary_1960_2026"
        out["paper_mottle"] = round(float(rng.uniform(0.005, 0.016)), 4)

    if name == "student_notebook" and float(rng.random()) < 0.35:
        out["paper_type"] = "spiral_notebook"
        out["substrate"] = "spiral_notebook"
        out["subera"] = "contemporary_1960_2026"

    # Calibrated lighting vignette (0.10-0.65) and illumination gradient (0.005-0.045),
    # unified binding distribution (51% on notebook/looseleaf presets, 39% on other paper presets;
    # book_gutter_shadow ONLY when binding == 'none' so it NEVER overwrites spiral/binder/punch!),
    # and ~72% overhead/flatbed scanner-bed framing.
    out["paper_vignette_scale"] = round(float(rng.uniform(0.10, 0.65)), 3)
    out["paper_illum_grad"] = round(float(rng.uniform(0.005, 0.045)), 4)
    u_bind = float(rng.random())
    if name in ("modern_ballpoint_black", "student_notebook"):
        # Looseleaf / spiral notebook presets: 51% spiral/binder/punch/hinge binding (33% spiral/3-hole)
        if u_bind < 0.17:
            out["paper_binding_mode"] = "wire_spiral_left"
        elif u_bind < 0.25:
            out["paper_binding_mode"] = "wire_spiral_top"
        elif u_bind < 0.33:
            out["paper_binding_mode"] = "three_hole_punch"
        elif u_bind < 0.38:
            out["paper_binding_mode"] = "two_hole_euro"
        elif u_bind < 0.43:
            out["paper_binding_mode"] = "binder_rings_with_donuts"
        elif u_bind < 0.47:
            out["paper_binding_mode"] = "torn_punch_holes"
        elif u_bind < 0.51:
            out["paper_binding_mode"] = "taped_spine_hinge"
        else:
            out["paper_binding_mode"] = "none"
    else:
        # Other paper presets: 41% spiral/binder/punch/hinge binding (30% spiral/3-hole)
        if u_bind < 0.15:
            out["paper_binding_mode"] = "wire_spiral_left"
        elif u_bind < 0.22:
            out["paper_binding_mode"] = "wire_spiral_top"
        elif u_bind < 0.30:
            out["paper_binding_mode"] = "three_hole_punch"
        elif u_bind < 0.33:
            out["paper_binding_mode"] = "two_hole_euro"
        elif u_bind < 0.36:
            out["paper_binding_mode"] = "binder_rings_with_donuts"
        elif u_bind < 0.39:
            out["paper_binding_mode"] = "torn_punch_holes"
        elif u_bind < 0.41:
            out["paper_binding_mode"] = "taped_spine_hinge"
        else:
            out["paper_binding_mode"] = "none"

    # Only apply book_gutter_shadow when no spiral/3-hole binding was selected (never overwrite!)
    if out["paper_binding_mode"] == "none" and float(rng.random()) < 0.24:
        out["paper_binding_mode"] = str(rng.choice(["book_gutter_shadow_left", "book_gutter_shadow_right"]))
    u_sb = float(rng.random())
    if u_sb < 0.42:
        out["scanner_border_mode"] = "asymmetric_dark"
        out["scanner_margin_frac"] = round(float(rng.uniform(0.016, 0.048)), 4)
    elif u_sb < 0.62:
        out["scanner_border_mode"] = "subtle_edge"
        out["scanner_margin_frac"] = round(float(rng.uniform(0.010, 0.028)), 4)
    elif u_sb < 0.72:
        out["scanner_border_mode"] = "parchment_mount"
        out["scanner_margin_frac"] = round(float(rng.uniform(0.014, 0.038)), 4)
    else:
        out["scanner_border_mode"] = "none"
        out["scanner_margin_frac"] = 0.0

    if str(out.get("text_legibility_tier") or "auto").strip().lower() in ("", "auto"):
        out["text_legibility_tier"] = sample_text_legibility_tier(out, rng)
    return out


# Named VARIANCE.md §2.2 page-size presets: (short/long aspect ratio, min_long_px, max_long_px)
_MODERN_PAGE_SIZE_PRESETS: Dict[str, Tuple[float, int, int]] = {
    "A4": (210.0 / 297.0, 1960, 2360),
    "Letter": (215.9 / 279.4, 1940, 2320),
    "A3": (297.0 / 420.0, 2220, 2480),
    "Tabloid": (279.4 / 431.8, 2220, 2480),
    "Octavo": (171.5 / 266.7, 1800, 2180),
    "B4": (250.0 / 353.0, 2120, 2440),
    "Folio": (228.6 / 304.8, 2060, 2420),
}


def sample_modern_page_geometry(
    seed: int,
    *,
    portrait_prob: Optional[float] = None,
    n_staves: int = 1,
) -> Tuple[int, int]:
    """Sample deterministic modern 20c/21c page ``(page_w, page_h)`` using VARIANCE.md §2.2 page-size presets.

    Supports ``A4``, ``Letter``, ``A3``, ``Tabloid``, ``Octavo``, ``B4``, and ``Folio``
    in portrait & landscape (capped ``<= 2480`` px). When ``n_staves >= 8``, defaults to
    ``landscape_prob = 0.35`` (``portrait_prob = 0.65``) and prefers large-format sheets
    (``A3``/``Tabloid``/``B4``/``Folio``).
    """
    rng = np.random.default_rng(int(seed))
    dense_ensemble = int(n_staves) >= 8
    if portrait_prob is None:
        eff_portrait_prob = 0.65 if dense_ensemble else 0.70
    else:
        eff_portrait_prob = float(np.clip(portrait_prob, 0.0, 1.0))

    if dense_ensemble:
        preset_names = ("A3", "Tabloid", "B4", "Folio", "A4", "Letter")
        preset_probs = (0.30, 0.24, 0.20, 0.16, 0.05, 0.05)
    else:
        preset_names = ("A4", "Letter", "Octavo", "B4", "Folio", "A3", "Tabloid")
        preset_probs = (0.28, 0.24, 0.12, 0.10, 0.10, 0.08, 0.08)

    chosen = str(rng.choice(preset_names, p=preset_probs))
    base_ratio, lo_px, hi_px = _MODERN_PAGE_SIZE_PRESETS[chosen]
    long_edge = min(2480, int(rng.integers(lo_px, hi_px + 1)))
    short_ratio = float(np.clip(base_ratio * rng.uniform(0.985, 1.015), 0.58, 0.85))
    short_edge = min(2480, max(1024, int(round(long_edge * short_ratio))))

    if float(rng.random()) < eff_portrait_prob:
        return short_edge, long_edge
    return long_edge, short_edge


def _jitter_jazz_leadsheet(
    spec: Dict[str, Any],
    rng: np.random.Generator,
    *,
    paper_variant: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply deterministic 1950s-2020s Real-Book felt-tip & paper variation."""
    out = copy.deepcopy(spec)
    apply_default_text_style_knobs(out)
    out["slant_deg"] = round(float(np.clip(rng.uniform(3.0, 14.0), -8.0, 18.0)), 2)
    out["stroke_scale"] = round(float(rng.uniform(1.24, 1.52)), 3)
    out["nib_angle_deg"] = round(float(rng.uniform(36.0, 48.0)), 2)
    out["nib_min_ratio"] = round(float(rng.uniform(0.34, 0.56)), 3)
    out["stroke_opacity"] = round(float(rng.uniform(0.78, 0.94)), 3)
    out["wobble_px"] = round(float(rng.uniform(0.65, 1.25)), 3)
    out["tremor_px"] = round(float(rng.uniform(0.05, 0.14)), 3)
    out["ink_pooling"] = round(float(rng.uniform(0.14, 0.30)), 3)
    out["ink_feather"] = round(float(rng.uniform(0.08, 0.22)), 3)
    out["notehead_archetype"] = str(
        rng.choice(
            ["oval", "compact", "broad_nib_lozenge", "teardrop", "slash", "slash", "chevron_wedge"],
        )
    )
    out["notehead_angle_deg"] = round(float(rng.uniform(-44.0, -32.0)), 2)
    out["notehead_scale"] = round(float(rng.uniform(1.04, 1.20)), 3)
    out["beam_archetype"] = "thick_marker"
    out["beam_slope_style"] = "horizontal_flat"
    out["beam_thickness_scale"] = round(float(rng.uniform(1.25, 1.52)), 3)
    out["stem_archetype"] = str(rng.choice(["heavy_thick", "steep_forward_slant", "straight_classic"]))
    out["barline_archetype"] = "heavy_thick_marker"
    out["barline_overshoot_sp"] = round(float(rng.uniform(0.18, 0.42)), 3)
    out["spacing_jitter"] = round(float(rng.uniform(0.16, 0.30)), 4)
    out["bar_width_var"] = round(float(rng.uniform(0.14, 0.26)), 4)
    out["staff_curve_px"] = round(float(rng.uniform(0.8, 2.6)), 3)
    out["staff_slope_deg"] = round(float(rng.uniform(-0.45, 0.45)), 3)
    out["l3_script_style"] = "jazz_copyist"
    out["chord_font_style"] = "jazz"
    out["chord_shorthand_dialect"] = str(
        rng.choice(
            ["realbook_minus", "realbook_minus", "realbook_minus", "realbook_symbol", "berklee_jazz", "standard"],
        )
    )
    out["chord_superscript_prob"] = round(float(rng.uniform(0.70, 0.95)), 3)
    out["chord_stacked_alt_prob"] = round(float(rng.uniform(0.40, 0.78)), 3)
    out["chord_root_acc_superscript_prob"] = round(float(rng.uniform(0.28, 0.65)), 3)
    out["volta_archetype"] = str(
        rng.choice(["classic_open_right", "angled_hook_jazz", "slanted_roof_hurried", "classic_open_right"])
    )
    out["volta_hook_style"] = str(
        rng.choice(["vertical_realbook", "vertical_realbook", "vertical_realbook", "angled"])
    )
    out["volta_stub_prob"] = round(float(rng.uniform(0.65, 0.90)), 3)
    out["volta_open_right_prob"] = round(float(rng.uniform(0.70, 0.92)), 3)
    out["use_scorestroke_vectors"] = True
    out["scorestroke_blend"] = round(float(rng.uniform(0.28, 0.45)), 3)
    out["font_seed"] = int(rng.integers(0, 2**31 - 1))
    out["optical_psf_sigma"] = round(float(rng.uniform(0.32, 0.56)), 4)
    out["optical_sensor_grain"] = round(float(rng.uniform(0.0050, 0.0090)), 4)
    out["optical_capillary_bleed"] = round(float(rng.uniform(0.06, 0.12)), 4)
    out["staff_opacity"] = round(float(rng.uniform(0.65, 0.78)), 3)
    out["paper_illum_grad"] = round(float(rng.uniform(0.005, 0.045)), 4)
    out["whiteout_pasteover_prob"] = 0.04
    out["omit_cont_header_prob"] = round(float(rng.uniform(0.08, 0.15)), 4)
    out["notehead_aspect"] = round(float(rng.uniform(0.65, 1.45)), 3)
    out["notehead_fill_density"] = round(float(rng.uniform(0.60, 1.25)), 3)
    out["stem_length_scale"] = round(float(rng.uniform(0.80, 1.25)), 3)
    out["nib_anisotropy"] = round(float(rng.uniform(0.15, 0.55)), 3)
    out["staff_line_width_ratio"] = round(float(rng.uniform(0.068, 0.102)), 4)
    out["ink_mass"] = round(float(rng.uniform(0.28, 0.48)), 3)
    out["edge_crispness"] = round(float(rng.uniform(0.20, 0.42)), 3)
    out["inter_system_gap_jitter"] = round(float(rng.uniform(0.04, 0.12)), 4)

    v = float(rng.uniform(0.11, 0.22))
    warm = float(rng.uniform(-0.012, 0.022))
    out["ink_rgb"] = (
        round(float(np.clip(v + warm, 0.10, 0.24)), 4),
        round(float(np.clip(v + 0.25 * warm, 0.10, 0.24)), 4),
        round(float(np.clip(v - 0.50 * warm + 0.006, 0.10, 0.25)), 4),
    )

    pv = str(paper_variant or "auto").strip().lower()
    use_photocopy = (pv == "photocopy") or (pv == "auto" and float(rng.random()) < 0.40)
    if use_photocopy:
        g0 = float(rng.uniform(0.84, 0.92))
        out["paper_type"] = "bright_white"
        out["substrate"] = "photocopy_gray"
        out["subera"] = "contemporary_1960_2026"
        out["paper_rgb"] = (round(g0 - 0.004, 4), round(g0, 4), round(min(0.935, g0 + 0.005), 4))
        out["paper_grain"] = round(float(rng.uniform(0.016, 0.032)), 4)
        out["paper_mottle"] = round(float(rng.uniform(0.010, 0.028)), 4)
        out["bleed_through"] = round(float(rng.uniform(0.02, 0.07)), 4)
        sg = float(rng.uniform(0.38, 0.48))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg, 4), round(sg + 0.005, 4))
        out["paper_vignette_scale"] = round(float(rng.uniform(0.18, 0.48)), 3)
    else:
        r_p = float(rng.uniform(0.885, 0.955))
        c_rb = float(rng.uniform(0.115, 0.205))
        b_p = max(0.66, r_p - c_rb)
        g_p = b_p + float(rng.uniform(0.58, 0.62)) * (r_p - b_p)
        out["paper_type"] = "cream_manuscript"
        out["substrate"] = "aged_manila"
        out["subera"] = "early_20c_1900_1959" if float(rng.random()) < 0.35 else "contemporary_1960_2026"
        out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
        out["paper_grain"] = round(float(rng.uniform(0.020, 0.036)), 4)
        out["paper_mottle"] = round(float(rng.uniform(0.016, 0.040)), 4)
        out["bleed_through"] = round(float(rng.uniform(0.04, 0.11)), 4)
        sg = float(rng.uniform(0.39, 0.49))
        out["staff_ink_rgb"] = (round(sg, 4), round(sg - 0.012, 4), round(sg - 0.026, 4))
        out["paper_vignette_scale"] = round(float(rng.uniform(0.14, 0.42)), 3)

    if float(rng.random()) < 0.36:
        out["paper_binding_mode"] = str(
            rng.choice(
                [
                    "wire_spiral_left",
                    "wire_spiral_top",
                    "three_hole_punch",
                    "two_hole_euro",
                    "binder_rings_with_donuts",
                    "torn_punch_holes",
                    "taped_spine_hinge",
                ],
                p=[0.26, 0.16, 0.22, 0.09, 0.09, 0.09, 0.09],
            )
        )
    if str(out.get("text_legibility_tier") or "auto").strip().lower() in ("", "auto"):
        out["text_legibility_tier"] = sample_text_legibility_tier(out, rng)
    return out


def get_jazz_leadsheet_preset(
    *,
    seed: Optional[int] = None,
    jitter: bool = False,
    paper_variant: Optional[str] = None,
) -> Dict[str, Any]:
    """Return an independent style dict for the 1950s-2020s ``jazz_leadsheet`` profile."""
    base = copy.deepcopy(JAZZ_LEADSHEET_PRESET)
    if seed is not None:
        base["font_seed"] = int(seed)
    if not jitter and (paper_variant is None or str(paper_variant).strip().lower() == "auto"):
        return base
    rng = np.random.default_rng(42 if seed is None else int(seed))
    if not jitter:
        # Apply only requested paper_variant deterministically without morphing strokes
        pv = str(paper_variant).strip().lower()
        if pv == "photocopy":
            base["paper_type"] = "bright_white"
            base["substrate"] = "photocopy_gray"
            base["paper_rgb"] = (0.875, 0.878, 0.884)
            base["staff_ink_rgb"] = (0.31, 0.31, 0.315)
        elif pv == "warm_aged":
            base["paper_type"] = "cream_manuscript"
            base["substrate"] = "aged_manila"
            base["paper_rgb"] = (0.932, 0.896, 0.815)
        return base
    return _jitter_jazz_leadsheet(base, rng, paper_variant=paper_variant)


def get_modern_preset(
    name: str,
    *,
    seed: Optional[int] = None,
    jitter: bool = False,
) -> Dict[str, Any]:
    """Return an independent style dict for one of the modern presets (or ``jazz_leadsheet``).

    Parameters
    ----------
    name:
        One of ``MODERN_PRESET_NAMES`` or ``"jazz_leadsheet"``.
    seed:
        Optional deterministic RNG seed used when ``jitter=True``.
    jitter:
        When True, applies realistic preset-bounded per-page variation (e.g.,
        blue ballpoint hue within ``#1a3678``-``#284c9e``, spiral vs 3-hole
        binding, HB vs 2B graphite darkness).
    """
    key = str(name).strip()
    if key == "jazz_leadsheet":
        return get_jazz_leadsheet_preset(seed=seed, jitter=jitter)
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
        raw_w = np.asarray([_DEFAULT_MODERN_WEIGHTS.get(n, 1.0) for n in names], dtype=np.float64)
        probs = raw_w / float(raw_w.sum())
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


def render_jazz_leadsheet_score(
    score_path: Union[str, Path],
    out_png: Union[str, Path],
    *,
    seed: int = 42,
    page_w: int = 1650,
    page_h: int = 2200,
    jitter: bool = True,
    paper_variant: Optional[str] = None,
    extra_style: Optional[Mapping[str, Any]] = None,
    **render_kwargs: Any,
) -> Dict[str, Any]:
    """Render a MusicXML/MuseScore score using the ``jazz_leadsheet`` style profile."""
    style_dict = get_jazz_leadsheet_preset(seed=seed, jitter=jitter, paper_variant=paper_variant)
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
    payload["modern_preset"] = str(style_dict.get("modern_preset", "jazz_leadsheet"))
    return payload


__all__ = [
    "MODERN_PRESET_NAMES",
    "MODERN_PRESETS",
    "JAZZ_LEADSHEET_PRESET",
    "list_modern_presets",
    "get_modern_preset",
    "get_jazz_leadsheet_preset",
    "sample_modern_preset",
    "sample_modern_page_geometry",
    "apply_modern_preset",
    "render_modern_score",
    "render_jazz_leadsheet_score",
]
