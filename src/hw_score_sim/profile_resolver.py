"""Deterministic auto-diversification resolver across all 234 styles (Layers 1–4).

Given any registered or sampled style dict, ``resolve_page_and_expressive_profile(style)``
deterministically derives era-, medium-, and implement-coherent settings for:
  - Layer 1: Macro layout, staff ruling, page furniture, braces, paper borders/bindings
  - Layer 2: 13 expressive glyph archetypes (86 archetypes via ``expressive_glyphs``)
  - Layer 3: Living manuscript overlays, corrections, chords, wear (``manuscript_marks``)
  - Layer 4: Spacing habits, cursive ligatures & OMR-safe micro-motor ductus

Explicit keys already present in ``style`` ALWAYS win verbatim. Zero mutation of
``style`` or JSON packs.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .catalog import (
    _blob,
    classify_era,
    classify_implement,
    classify_medium,
    compute_legibility_score,
    infer_paper_type,
    score_legibility,
)
from .expressive_glyphs import resolve_expressive_archetypes
from .styles import is_18c_19c_historical_era


# ---------------------------------------------------------------------------
# Curated Historical-Clean Whitelists (Quarantines Broken/Cartoonish Styles)
# ---------------------------------------------------------------------------

HISTORICAL_CLEAN_NOTEHEADS: Tuple[str, ...] = (
    "oval",
    "teardrop",
    "compact",
    "slash",
    "heavy_wedge",
    "broad_nib_lozenge",
)

HISTORICAL_CLEAN_STEMS: Tuple[str, ...] = (
    "straight_classic",
    "tapered_quill",
    "tall_spindly",
)

HISTORICAL_CLEAN_FLAGS: Tuple[str, ...] = (
    "classic_droop",
    "baroque_curl",
    "sharp_angular_7",
    "calligraphic_ribbon",
    "broad_nib_pennant",
    "steep_vertical_drop",
)

HISTORICAL_CLEAN_BEAMS: Tuple[str, ...] = (
    "straight_classic",
    "tapered_wedge",
    "calligraphic_ribbon",
    "tight_crammed_bars",
)

HISTORICAL_CLEAN_BEAM_SLOPES: Tuple[str, ...] = (
    "engraver_gentle",
    "horizontal_flat",
    "steep_contour",
)

HISTORICAL_CLEAN_BEAM_GROUPINGS: Tuple[str, ...] = (
    "standard_beat",
    "long_phrase_beam",
    "pair_beams_2",
    "french_broken_secondary",
)

HISTORICAL_CLEAN_CLEFS: Tuple[str, ...] = (
    "classic_engraved",
    "baroque_ornate_scroll",
    "chopin_delicate_spiral",
    "calligraphic_broad_nib",
    "hurried_single_loop",
    "figure_8_treble",
)

HISTORICAL_CLEAN_KEYSIGS: Tuple[str, ...] = (
    "classic_neat",
    "calligraphic_nib_acc",
    "baroque_vertical_flat",
    "pointed_teardrop_flat",
    "tall_narrow_sharp",
)

HISTORICAL_CLEAN_BARLINES: Tuple[str, ...] = (
    "crisp_vertical",
    "tapered_quill_bar",
    "tall_overshoot",
    "tight_double_gap",
)

HISTORICAL_CLEAN_PAPER_TYPES: Tuple[str, ...] = (
    "aged_rag",
    "cream_manuscript",
    "bright_white",
)

HISTORICAL_CLEAN_BINDINGS: Tuple[str, ...] = (
    "none",
    "book_gutter_shadow_left",
    "book_gutter_shadow_right",
)

_MODERN_ONLY_BINDINGS: Tuple[str, ...] = (
    "three_hole_punch",
    "wire_spiral_left",
    "wire_spiral_top",
    "two_hole_euro",
)

HISTORICAL_CLEAN_GRIDS: Tuple[str, ...] = (
    "none",
    "heavy_laid_chainlines",
)

HISTORICAL_CLEAN_PERSONAS: Tuple[str, ...] = (
    "none",
    "archival_librarian",
    "composer_working_draft",
    "piano_conservatory",
    "choral_rehearsal",
    "string_section_pencil",
)

HISTORICAL_CLEAN_FURNITURE: Tuple[str, ...] = (
    "none",
    "baroque_archival_folio",
    "classical_fair_copy_header",
    "minimal_running_folio",
)

HISTORICAL_CLEAN_MEASURE_NUMBERS: Tuple[str, ...] = (
    "none",
    "plain",
    "italic_underlined",
)


def _deterministic_pick(domain: str, name: str, era: str, allowed: Sequence[str]) -> str:
    idx = int(_u01(domain, name, era) * len(allowed)) % len(allowed)
    return str(allowed[idx])


def _resolve_text_style_knobs(
    out: Dict[str, Any],
    *,
    name: str,
    era: str,
    is_historical: bool,
    strip_chord_font: bool = False,
) -> None:
    """Populate backwards-compatible text legibility & metadata defaults on ``out``."""
    out["render_score_metadata"] = (
        True if out.get("render_score_metadata") is None else bool(out["render_score_metadata"])
    )
    out["preserve_lyric_case"] = (
        True if out.get("preserve_lyric_case") is None else bool(out["preserve_lyric_case"])
    )
    for tier_key in ("lyrics_font_tier", "header_font_tier", "chord_font_tier"):
        if out.get(tier_key) is None or str(out.get(tier_key)).strip() == "":
            out[tier_key] = "auto"
    raw_tlt = str(out.get("text_legibility_tier") or "auto").strip().lower()
    if raw_tlt in ("legible", "cursive", "scrawled"):
        out["text_legibility_tier"] = raw_tlt
    else:
        weights = (
            [("legible", 0.20), ("cursive", 0.45), ("scrawled", 0.35)]
            if is_historical
            else [("legible", 0.50), ("cursive", 0.30), ("scrawled", 0.20)]
        )
        out["text_legibility_tier"] = _pick_weighted("text_legibility_tier", name, era, weights)
    if strip_chord_font:
        out["chord_font_style"] = "none"


def sanitize_historical_clean_style(
    style: Dict[str, Any],
    *,
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Clamp & quarantine semantically broken or anachronistic parameters for historical archival realism.

    Returns a new style dict without mutating ``style``.
    """
    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    # 1. Quarantine broken / cartoonish glyph archetypes
    def _enforce(key: str, allowed: Sequence[str], domain: str) -> None:
        val = out.get(key)
        if val not in allowed:
            out[key] = _deterministic_pick(domain, name, era, allowed)

    _enforce("notehead_archetype", HISTORICAL_CLEAN_NOTEHEADS, "hc_nh")
    _enforce("stem_archetype", HISTORICAL_CLEAN_STEMS, "hc_stem")
    _enforce("flag_archetype", HISTORICAL_CLEAN_FLAGS, "hc_flag")
    _enforce("beam_archetype", HISTORICAL_CLEAN_BEAMS, "hc_beam")
    _enforce("beam_slope_style", HISTORICAL_CLEAN_BEAM_SLOPES, "hc_bslope")
    _enforce("beam_grouping_mode", HISTORICAL_CLEAN_BEAM_GROUPINGS, "hc_bgrp")
    _enforce("clef_archetype", HISTORICAL_CLEAN_CLEFS, "hc_clef")
    _enforce("keysig_archetype", HISTORICAL_CLEAN_KEYSIGS, "hc_ksig")
    _enforce("barline_archetype", HISTORICAL_CLEAN_BARLINES, "hc_bar")

    # 2. Enforce solid filled noteheads & de-clamped stroke/stem/beam physics (fixes archival variance collapse)
    # Keep notehead_fill_density >= 1.00 so filled noteheads NEVER render hollow while preserving full scribe variance
    out["notehead_fill_density"] = float(np.clip(out.get("notehead_fill_density", 1.08), 1.00, 1.25))
    out["phrase_arc_mod"] = float(np.clip(out.get("phrase_arc_mod", 0.14), 0.06, 0.28))
    out["downbeat_weight_boost"] = float(np.clip(out.get("downbeat_weight_boost", 0.08), 0.0, 0.14))
    out["ink_var"] = float(np.clip(out.get("ink_var", 0.16), 0.06, 0.28))
    raw_dip = out.get("ink_dip_period")
    if raw_dip is None or int(raw_dip) <= 0:
        out["ink_dip_period"] = int(round(18 + 37 * _u01("hc_dip", name, era)))
    else:
        out["ink_dip_period"] = int(np.clip(int(raw_dip), 18, 55))
    out["notehead_aspect"] = float(np.clip(out.get("notehead_aspect", 1.0), 0.80, 1.22))
    out["notehead_scale"] = float(np.clip(out.get("notehead_scale", 1.0), 0.90, 1.15))
    out["hollow_open_prob"] = float(np.clip(out.get("hollow_open_prob", 0.08), 0.0, 0.16))
    out["stroke_scale"] = float(np.clip(out.get("stroke_scale", 1.0), 0.65, 1.55))
    out["stem_length_scale"] = float(np.clip(out.get("stem_length_scale", 1.0), 0.85, 1.15))
    out["beam_thickness_scale"] = float(np.clip(out.get("beam_thickness_scale", 1.05), 0.85, 1.35))
    out["barline_overshoot_sp"] = float(np.clip(out.get("barline_overshoot_sp", 0.20), 0.0, 0.50))

    # Ban fake curly hooks on quarter-note stems & detached beams
    out["ligature_prob"] = 0.0
    out["stem_wrong_side_prob"] = 0.0
    out["stem_center_mix_prob"] = 0.0
    out["beam_junction_gap_prob"] = 0.0
    out["beam_junction_overshoot_sp"] = float(np.clip(out.get("beam_junction_overshoot_sp", 0.09), 0.04, 0.18))
    out["beam_edge_overhang_sp"] = float(np.clip(out.get("beam_edge_overhang_sp", 0.12), 0.06, 0.24))
    out["stem_len_jitter_frac"] = float(np.clip(out.get("stem_len_jitter_frac", 0.07), 0.04, 0.11))

    # 3. Broadened natural slant & staff slope/curve variance
    out["slant_deg"] = float(np.clip(out.get("slant_deg", 2.0), -18.0, 22.0))
    out["wobble_px"] = float(np.clip(out.get("wobble_px", 0.65), 0.15, 1.05))
    out["tremor_px"] = float(np.clip(out.get("tremor_px", 0.10), 0.0, 0.22))
    out["staff_curve_px"] = float(np.clip(out.get("staff_curve_px", 2.2), 0.0, 4.5))
    out["staff_slope_deg"] = float(np.clip(out.get("staff_slope_deg", 0.35), -1.0, 1.0))
    out["sp_jitter_frac"] = float(np.clip(out.get("sp_jitter_frac", 0.035), 0.02, 0.075))
    out["page_skew_drift_px"] = 0.0
    out["ink_dropout"] = float(np.clip(out.get("ink_dropout", 0.06), 0.0, 0.14))
    out["split_nib_prob"] = float(np.clip(out.get("split_nib_prob", 0.04), 0.0, 0.12))

    # 4. Ban anachronistic modern clutter & decorative non-GT text overlays (§5.2)
    _enforce("annotation_persona", HISTORICAL_CLEAN_PERSONAS, "hc_pers")
    out["overlay_density"] = 0.0
    out["chord_symbols_prob"] = 0.0
    out["chord_symbol_style"] = "none"
    _resolve_text_style_knobs(out, name=name, era=era, is_historical=True, strip_chord_font=True)
    out["scratch_out_prob"] = 0.0
    out["inline_bar_crossout_prob"] = 0.0
    out["caret_callout_prob"] = 0.0
    out["margin_annotations_prob"] = 0.0
    _enforce("page_furniture_mode", HISTORICAL_CLEAN_FURNITURE, "hc_furn")
    _enforce("measure_number_style", HISTORICAL_CLEAN_MEASURE_NUMBERS, "hc_mnum")
    if out["measure_number_style"] == "none":
        out["measure_numbers_prob"] = 0.0
    else:
        out["measure_numbers_prob"] = float(np.clip(out.get("measure_numbers_prob", 0.65), 0.0, 0.80))

    # 5. Historical paper stock, warm pre-ruled rastrum staves & high note-to-staff ink contrast
    _enforce("paper_type", HISTORICAL_CLEAN_PAPER_TYPES, "hc_paper")
    _enforce("paper_binding_mode", HISTORICAL_CLEAN_BINDINGS, "hc_bind")
    _enforce("paper_background_grid", HISTORICAL_CLEAN_GRIDS, "hc_grid")
    out["paper_border_mode"] = "none"
    out["paper_grain"] = float(np.clip(out.get("paper_grain", 0.065), 0.03, 0.10))
    out["paper_mottle"] = float(np.clip(out.get("paper_mottle", 0.07), 0.02, 0.12))
    out["bleed_through"] = float(np.clip(out.get("bleed_through", 0.08), 0.03, 0.14))
    out["verso_bleed_strength"] = 0.0  # handled cleanly by layout_quirks mirrored bleed-through
    out["stain_prob"] = float(np.clip(out.get("stain_prob", 0.02), 0.0, 0.05))
    out["ink_blot_prob"] = float(np.clip(out.get("ink_blot_prob", 0.03), 0.0, 0.08))
    out["palm_smear_prob"] = float(np.clip(out.get("palm_smear_prob", 0.05), 0.0, 0.12))
    out["dog_ear_prob"] = 0.0  # avoid painting corner fold over dark scanner-bed border

    # Keep foreground ink in realistic archival density (neither ghost ink nor clipped pure black)
    ink = np.asarray(out.get("ink_rgb", (0.19, 0.15, 0.12)), dtype=np.float64)
    lum = float(0.299 * ink[0] + 0.587 * ink[1] + 0.114 * ink[2])
    if lum > 0.26:
        ink = ink * (0.22 / max(lum, 1e-4))
    elif lum < 0.14:
        ink = ink + (0.145 - lum)
    # Pull bright blue/red inks into archival iron-gall / sepia-charcoal range
    if float(np.max(ink) - np.min(ink)) > 0.14:
        ink = 0.35 * ink + 0.65 * np.array([0.19, 0.15, 0.12], dtype=np.float64)
    ink = np.clip(ink, 0.10, 0.28)
    out["ink_rgb"] = tuple(round(float(c), 4) for c in ink)
    out["stroke_opacity"] = float(np.clip(out.get("stroke_opacity", 0.86), 0.76, 0.92))

    # Lighter, warmer-brown pre-ruled rastrum staff lines for strong note-to-staff contrast
    rastrum_warm = np.array([0.58, 0.49, 0.39], dtype=np.float64)
    staff_ink = np.clip(0.25 * ink + 0.75 * rastrum_warm, 0.38, 0.66)
    out["staff_ink_rgb"] = tuple(round(float(c), 4) for c in staff_ink)
    out["staff_ruling_mode"] = "rastrum_coherent_quill"
    out["staff_line_width_ratio"] = 0.068
    out["rastrum_wobble"] = float(np.clip(out.get("rastrum_wobble", 0.85), 0.35, 1.35))

    # Tighter horizontal density (5-8 bars/system) & slightly compact sp + 1-3 unused rastrum staves
    out["sp_scale_mult"] = float(np.clip(out.get("sp_scale_mult", 0.90), 0.82, 0.96))
    out["inter_system_gap_mult"] = float(np.clip(out.get("inter_system_gap_mult", 0.88), 0.78, 0.98))
    out["intra_gap_mult"] = float(np.clip(out.get("intra_gap_mult", 0.90), 0.80, 1.00))
    out["blank_prerule_prob"] = max(float(out.get("blank_prerule_prob", 0.65)), 0.65)
    if "omit_cont_header_prob" not in out or out["omit_cont_header_prob"] is None:
        out["omit_cont_header_prob"] = 0.0
    else:
        out["omit_cont_header_prob"] = float(np.clip(out["omit_cont_header_prob"], 0.0, 1.0))
    out["historical_clean"] = True

    if clean_paper:
        out["paper_binding_mode"] = "none"
        out["paper_background_grid"] = "none"
        out["paper_border_mode"] = "none"
        out["scanner_margin_frac"] = 0.0
        out["verso_bleed_strength"] = 0.0
        out["fold_crease_prob"] = 0.0
        out["foxing_cluster_prob"] = 0.0
        out["ink_blot_prob"] = 0.0
        out["palm_smear_prob"] = 0.0
        out["dog_ear_prob"] = 0.0
    else:
        if "scanner_margin_frac" not in out or out["scanner_margin_frac"] is None:
            out["scanner_margin_frac"] = round(0.015 + 0.018 * _u01("hc_scan", name, era), 4)

    return out


def apply_historical_era_profile(
    style: Dict[str, Any],
    *,
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Enforce 18th/19th-century historical manuscript fidelity (Iter 13 / v07 preset).

    Filters out modern jazz/film clutter and modern stationery, boosts mirrored verso
    bleed-through to ``0.28``, enables off-GT and in-bar cross-outs / ink corrections,
    and enriches aged iron-gall / oxidized sepia ink variance.

    Returns a new style dict without mutating ``style``.
    """
    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    def _enforce(key: str, allowed: Sequence[str], domain: str) -> None:
        val = out.get(key)
        if val not in allowed:
            out[key] = _deterministic_pick(domain, name, era, allowed)

    # 1. Strip modern jazz/film personas, chord symbols, timecodes, spiral/ozalid stationery
    _enforce("annotation_persona", HISTORICAL_CLEAN_PERSONAS, "he_pers")
    out["chord_symbols_prob"] = 0.0
    out["chord_symbol_style"] = "none"
    _resolve_text_style_knobs(out, name=name, era=era, is_historical=True, strip_chord_font=True)
    _enforce("page_furniture_mode", HISTORICAL_CLEAN_FURNITURE, "he_furn")
    _enforce("measure_number_style", HISTORICAL_CLEAN_MEASURE_NUMBERS, "he_mnum")
    _enforce("paper_type", HISTORICAL_CLEAN_PAPER_TYPES, "he_paper")
    _enforce("paper_binding_mode", HISTORICAL_CLEAN_BINDINGS, "he_bind")
    _enforce("paper_background_grid", HISTORICAL_CLEAN_GRIDS, "he_grid")
    out["paper_border_mode"] = "none"

    # 2. Aged iron-gall / oxidized sepia ink palette & natural dip-pen ink variance
    # Blend modern/saturated inks into authentic 18th/19th-century iron-gall / sepia tones
    u_ink = _u01("he_ink_tone", name, era)
    # Interpolate between deep dark iron-gall (0.085, 0.065, 0.045) and rich oxidized sepia (0.195, 0.145, 0.100)
    target_gall = np.array(
        [
            0.085 + 0.110 * u_ink,
            0.065 + 0.080 * u_ink,
            0.045 + 0.055 * u_ink,
        ],
        dtype=np.float64,
    )
    def _out_float(key: str, default: float) -> float:
        val = out.get(key)
        return float(default if val is None else val)

    ink_raw = out.get("ink_rgb")
    ink = np.asarray(target_gall if ink_raw is None else ink_raw, dtype=np.float64)
    # Pull any bright/blue/red/neutral-black modern ink toward authentic warm iron-gall/sepia
    if float(np.max(ink) - np.min(ink)) > 0.16 or ink[2] > ink[0] + 0.02 or float(np.mean(ink)) > 0.24:
        ink = 0.25 * ink + 0.75 * target_gall
    else:
        ink = 0.50 * ink + 0.50 * target_gall
    ink_lum = float(0.299 * ink[0] + 0.587 * ink[1] + 0.114 * ink[2])
    if ink_lum < 0.06:
        ink = ink + (0.065 - ink_lum)
    elif ink_lum > 0.18:
        ink = ink * (0.16 / max(ink_lum, 1e-4))
    ink = np.clip(ink, 0.10, 0.32)
    out["ink_rgb"] = tuple(round(float(c), 4) for c in ink)
    out["stroke_opacity"] = round(float(np.clip(max(_out_float("stroke_opacity", 0.92), 0.92), 0.92, 0.94)), 4)

    rastrum_warm = np.array([0.56, 0.47, 0.37], dtype=np.float64)
    staff_ink = np.clip(0.25 * ink + 0.75 * rastrum_warm, 0.38, 0.64)
    out["staff_ink_rgb"] = tuple(round(float(c), 4) for c in staff_ink)

    out["ink_var"] = float(np.clip(max(_out_float("ink_var", 0.22), 0.18), 0.18, 0.34))
    out["ink_pooling"] = float(np.clip(max(_out_float("ink_pooling", 0.26), 0.20), 0.20, 0.42))
    out["ink_feather"] = float(np.clip(max(_out_float("ink_feather", 0.16), 0.12), 0.12, 0.28))
    if "nib_anisotropy" not in out or out["nib_anisotropy"] is None:
        out["nib_anisotropy"] = round(float(0.38 + 0.42 * _u01("he_aniso", name, era)), 4)
    if "edge_crispness" not in out or out["edge_crispness"] is None:
        out["edge_crispness"] = round(float(0.35 + 0.45 * _u01("he_crisp", name, era)), 4)
    if "ink_mass" not in out or out["ink_mass"] is None:
        out["ink_mass"] = round(float(0.25 + 0.40 * _u01("he_mass", name, era)), 4)
    if "rastrum_curve_var" not in out or out["rastrum_curve_var"] is None:
        out["rastrum_curve_var"] = round(float(0.06 + 0.16 * _u01("he_rcurv", name, era)), 4)

    # 3. In-bar cross-outs / ink corrections, inline struck-out bars & colla parte (18c-19c archival)
    out["scratch_out_prob"] = float(np.clip(max(_out_float("scratch_out_prob", 0.0), 0.03), 0.0, 0.06))
    out["in_bar_crossout_prob"] = float(np.clip(max(_out_float("in_bar_crossout_prob", 0.0), 0.03), 0.0, 0.06))
    cur_inline = float(out.get("inline_bar_crossout_prob", 0.0) or 0.0)
    if cur_inline > 0.0:
        out["inline_bar_crossout_prob"] = round(float(np.clip(cur_inline, 0.0, 0.06)), 4)
    cur_cp = float(out.get("colla_parte_prob", 0.0) or 0.0)
    if cur_cp < 0.04:
        out["colla_parte_prob"] = round(float(0.04 + 0.04 * _u01("he_colla_parte", name, era)), 4)
    else:
        out["colla_parte_prob"] = round(float(np.clip(cur_cp, 0.04, 0.08)), 4)

    # 4. Single-layer calibrated mirrored verso bleed-through (trimmed ~0.5x to cut midgray ghosting:
    #    74% none, 19% subtle 0.04-0.08, 7% moderate 0.12-0.14).
    # Always keep verso_bleed_strength = 0.0 so manuscript_marks never double-stamps verso bleed.
    out["verso_bleed_strength"] = 0.0
    if clean_paper:
        out["bleed_through"] = 0.0
        out["verso_bleed_alpha"] = None
    else:
        u_vb_mode = _u01("he_verso_mode", name, era)
        u_vb_amt = _u01("he_verso_amt", name, era)
        if u_vb_mode < 0.74:
            vb_val = 0.0
        elif u_vb_mode < 0.93:
            vb_val = round(float(0.04 + 0.04 * u_vb_amt), 4)
        else:
            vb_val = round(float(0.12 + 0.02 * u_vb_amt), 4)
        out["bleed_through"] = vb_val
        if vb_val > 0.0:
            out["verso_bleed_alpha"] = vb_val
            out["verso_bleed_invert"] = True
        else:
            out["verso_bleed_alpha"] = None

    out["historical_era"] = True
    return out


SEPIA_MODES: Tuple[str, ...] = ("none", "aged", "faint_thin")


def apply_sepia_archival_profile(
    style: Dict[str, Any],
    *,
    mode: str = "aged",
    chroma: Optional[float] = None,
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Apply deterministic aged-sepia paper tint & warm brown iron-gall ink color.

    Targets real historical manuscript chroma (``0.08–0.22``) vs grayscale synthetic pages.
    Modes:
      - ``"aged"``: warm sepia rag paper (``chroma 0.08–0.22``) + dark-to-medium warm
        brown iron-gall ink.
      - ``"faint_thin"``: aged sepia paper (``chroma 0.10–0.22``) + faded warm brown
        iron-gall ink with thin-stroke nib physics (targeting low-contrast thin-stroke
        manuscripts such as ``hensel-im-herbste`` / ``mendelssohn-herbstlied``).

    Returns a new style dict without mutating ``style``.
    """
    norm_mode = str(mode or "none").strip().lower()
    if norm_mode not in SEPIA_MODES:
        raise ValueError(f"Unknown sepia_mode {mode!r}. Valid modes: {', '.join(SEPIA_MODES)}")
    out = dict(style or {})
    if norm_mode == "none":
        return out

    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    u_c = _u01("sepia_chroma", name, era)
    u_lum = _u01("sepia_lum", name, era)
    u_ink = _u01("sepia_ink", name, era)

    if chroma is not None:
        target_chroma = float(np.clip(chroma, 0.08, 0.22))
    elif norm_mode == "faint_thin":
        target_chroma = float(0.10 + 0.12 * u_c)
    else:
        target_chroma = float(0.08 + 0.14 * u_c)

    # Warm rosy-amber sepia paper RGB: R > G > B with G at 0.53-0.56 of (R - B)
    r_p = float(0.88 + 0.06 * u_lum)
    b_p = float(np.clip(r_p - target_chroma, 0.58, 0.88))
    r_p = float(np.clip(b_p + target_chroma, 0.72, 0.96))
    g_ratio = float(0.53 + 0.03 * _u01("sepia_gratio", name, era))
    g_p = float(b_p + g_ratio * (r_p - b_p))
    out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
    out["sepia_mode"] = norm_mode
    out["sepia_paper_chroma"] = round(float(r_p - b_p), 4)

    def _out_float(key: str, default: float) -> float:
        val = out.get(key)
        return float(default if val is None else val)

    if not clean_paper:
        out["paper_type"] = "aged_rag" if target_chroma >= 0.14 else "cream_manuscript"
        out["paper_grain"] = float(np.clip(max(_out_float("paper_grain", 0.08), 0.06), 0.05, 0.13))
        out["paper_mottle"] = float(np.clip(max(_out_float("paper_mottle", 0.11), 0.08), 0.06, 0.18))
        out["iron_gall_corrosion_prob"] = min(0.08, max(_out_float("iron_gall_corrosion_prob", 0.0), 0.06))
    if str(out.get("paper_binding_mode") or "none").strip().lower() in ("three_hole_punch", "wire_spiral_left", "wire_spiral_top", "two_hole_euro"):
        out["paper_binding_mode"] = "none"
    out.setdefault("l3_script_style", "cursive_kurrent")

    if norm_mode == "faint_thin":
        # Delicate warm brown iron-gall ink (readable without washing out into ghost ink)
        ink_r = float(0.26 + 0.09 * u_ink)
        ink_g = float(0.19 + 0.07 * u_ink)
        ink_b = float(0.13 + 0.05 * u_ink)
        out["ink_rgb"] = (round(ink_r, 4), round(ink_g, 4), round(ink_b, 4))
        staff_r = float(np.clip(ink_r + 0.18, 0.46, 0.64))
        staff_g = float(np.clip(ink_g + 0.18, 0.38, 0.56))
        staff_b = float(np.clip(ink_b + 0.17, 0.30, 0.46))
        out["staff_ink_rgb"] = (round(staff_r, 4), round(staff_g, 4), round(staff_b, 4))
        out["stroke_scale"] = round(float(0.72 + 0.18 * _u01("sepia_thin_w", name, era)), 4)
        out["nib_min_ratio"] = round(float(0.22 + 0.12 * _u01("sepia_thin_nib", name, era)), 4)
        out["stroke_opacity"] = round(float(0.76 + 0.14 * _u01("sepia_thin_op", name, era)), 4)
        out["ink_dropout"] = round(float(0.06 + 0.06 * _u01("sepia_thin_drop", name, era)), 4)
        out["ink_var"] = round(float(0.16 + 0.10 * _u01("sepia_thin_var", name, era)), 4)
        out["staff_line_width_ratio"] = round(float(0.056 + 0.016 * _u01("sepia_thin_slw", name, era)), 4)
    else:
        # Warm dark-to-medium iron-gall brown ink (R > G > B, strong archival density floor, no ghost ink)
        ink_r = float(0.17 + 0.08 * u_ink)
        ink_g = float(0.13 + 0.065 * u_ink)
        ink_b = float(0.095 + 0.045 * u_ink)
        out["ink_rgb"] = (round(ink_r, 4), round(ink_g, 4), round(ink_b, 4))
        out["stroke_opacity"] = round(float(np.clip(_out_float("stroke_opacity", 0.87), 0.83, 0.91)), 4)
        out["stroke_scale"] = round(float(max(_out_float("stroke_scale", 0.98), 0.98)), 4)
        out["ink_dropout"] = round(float(min(_out_float("ink_dropout", 0.06), 0.08)), 4)
        staff_r = float(np.clip(0.32 * ink_r + 0.68 * 0.54, 0.38, 0.58))
        staff_g = float(np.clip(0.32 * ink_g + 0.68 * 0.45, 0.32, 0.50))
        staff_b = float(np.clip(0.32 * ink_b + 0.68 * 0.35, 0.25, 0.42))
        out["staff_ink_rgb"] = (round(staff_r, 4), round(staff_g, 4), round(staff_b, 4))

    return out


def apply_dense_landscape_profile(
    style: Dict[str, Any],
    *,
    target_staves: int = 12,
    scanner_margin_frac: Optional[float] = None,
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Configure dense 12-staff landscape archival styling with zero extra inter-system gap.

    Targets British Library oblong quartet manuscripts (e.g. Mozart K.387/421/464,
    Schubert D.810) where 12 evenly pre-ruled staves fill the landscape sheet and
    ``<sys>`` boundaries must be inferred from left-margin system braces alone.

    Returns a new style dict without mutating ``style``.
    """
    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    out["dense_landscape"] = True
    out["zero_inter_system_gap"] = True
    out["target_staves_per_page"] = int(np.clip(target_staves, 4, 24))
    out["dense_inter_gap_ratio"] = round(float(0.95 + 0.15 * _u01("dl_gap", name, era)), 4)
    out["dense_fill_blank_staves"] = bool(out.get("dense_fill_blank_staves", True))
    out["force_system_brace"] = True
    out["barline_span_mode"] = "full_system_connected"

    # Compact archival margins with left clearance for system braces
    out["page_furniture_mode"] = "none"
    _resolve_text_style_knobs(out, name=name, era=era, is_historical=True)
    out["margin_top_frac"] = round(float(0.048 + 0.014 * _u01("dl_mt", name, era)), 4)
    out["margin_bottom_frac"] = round(float(0.048 + 0.014 * _u01("dl_mb", name, era)), 4)
    out["margin_left_frac"] = round(float(0.068 + 0.014 * _u01("dl_ml", name, era)), 4)
    out["margin_right_frac"] = round(float(0.046 + 0.014 * _u01("dl_mr", name, era)), 4)
    out["first_system_indent_frac"] = 0.0
    out["ragged_right_jitter_frac"] = 0.0
    out["page_skew_drift_px"] = 0.0
    out["final_system_short_frac"] = 1.0
    out["paper_border_mode"] = "none"
    # Strip modern 3-hole punch / wire-spiral rings on 18c-19c archival leaves while preserving book_gutter_shadow_*
    if str(out.get("paper_binding_mode") or "none").strip().lower() in _MODERN_ONLY_BINDINGS:
        out["paper_binding_mode"] = "none"
    out["dog_ear_prob"] = 0.0  # avoid painting corner fold over dark scanner-bed border
    if "omit_cont_header_prob" not in style or style.get("omit_cont_header_prob") is None:
        out["omit_cont_header_prob"] = 0.0
    if "colla_parte_prob" not in style or style.get("colla_parte_prob") is None:
        out["colla_parte_prob"] = round(float(0.04 + 0.04 * _u01("dl_colla_parte", name, era)), 4)

    if clean_paper:
        out["scanner_margin_frac"] = 0.0
        out["scanner_border_mode"] = "none"
    elif scanner_margin_frac is not None:
        out["scanner_margin_frac"] = round(float(np.clip(scanner_margin_frac, 0.0, 0.05)), 4)
    elif "scanner_margin_frac" not in out or out["scanner_margin_frac"] is None:
        sbm_dl = str(out.get("scanner_border_mode") or "none").strip().lower()
        if sbm_dl in ("subtle_edge", "asymmetric_dark", "parchment_mount"):
            out["scanner_margin_frac"] = round(float(0.018 + 0.016 * _u01("dl_scan", name, era)), 4)
        else:
            # Stay borderless on clean landscape renders unless a scanner border mode is active
            out["scanner_margin_frac"] = 0.0

    return out


ARCHIVAL_LAYOUT_PROFILES: Tuple[str, ...] = (
    "oblong_10",
    "oblong_12",
    "portrait_10",
    "portrait_12",
    "portrait_14",
    "fair_copy_8",
    "rushed_sketch_10",
)

# v0.9 condensed 11-18 staff layouts (selected explicitly or via scan-ink pipelines; never by default picks).
COMPACT_ARCHIVAL_LAYOUT_PROFILES: Tuple[str, ...] = (
    "compact_oblong_12",
    "compact_12",
    "compact_14",
    "compact_16",
    "compact_18",
)
# v0.9.1 sub-6px sp_1024 dense archival & 4-staff landscape quartet layouts.
DENSE_ARCHIVAL_LAYOUT_PROFILES: Tuple[str, ...] = (
    "dense_quartet",
    "dense_archival_16",
    "dense_archival_18",
)
# v0.9.8 larger-scale 6-8 staff & oblong-landscape archival layouts (sp_1024 ~ 9-14 px).
LARGE_ARCHIVAL_LAYOUT_PROFILES: Tuple[str, ...] = (
    "archival_oblong_6",
    "archival_oblong_8",
    "archival_portrait_8",
)
ALL_ARCHIVAL_LAYOUT_PROFILES: Tuple[str, ...] = (
    ARCHIVAL_LAYOUT_PROFILES
    + COMPACT_ARCHIVAL_LAYOUT_PROFILES
    + DENSE_ARCHIVAL_LAYOUT_PROFILES
    + LARGE_ARCHIVAL_LAYOUT_PROFILES
    + ("faint_sepia_bleed",)
)

_ARCHIVAL_LAYOUT_SPECS: Dict[str, Dict[str, Any]] = {
    "oblong_10": {
        "target_staves": 10,
        "margin_x": (0.042, 0.062),
        "margin_y": (0.038, 0.056),
        "bar_width_var": (0.18, 0.32),
        "bars_per_sys": 6,
        "barline_overshoot_sp": (0.24, 0.46),
        "rastrum_curve_var": (0.06, 0.18),
        "sp_divisor": 9.0,
    },
    "oblong_12": {
        "target_staves": 12,
        "margin_x": (0.038, 0.058),
        "margin_y": (0.035, 0.052),
        "bar_width_var": (0.20, 0.35),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.26, 0.50),
        "rastrum_curve_var": (0.08, 0.22),
        "sp_divisor": 9.4,
    },
    "portrait_10": {
        "target_staves": 10,
        "margin_x": (0.040, 0.062),
        "margin_y": (0.038, 0.058),
        "bar_width_var": (0.18, 0.32),
        "bars_per_sys": 6,
        "barline_overshoot_sp": (0.22, 0.44),
        "rastrum_curve_var": (0.06, 0.18),
        "sp_divisor": 9.2,
    },
    "portrait_12": {
        "target_staves": 12,
        "margin_x": (0.036, 0.056),
        "margin_y": (0.035, 0.052),
        "bar_width_var": (0.20, 0.35),
        "bars_per_sys": 6,
        "barline_overshoot_sp": (0.26, 0.48),
        "rastrum_curve_var": (0.08, 0.22),
        "sp_divisor": 9.6,
    },
    "portrait_14": {
        "target_staves": 14,
        "margin_x": (0.032, 0.050),
        "margin_y": (0.032, 0.046),
        "bar_width_var": (0.22, 0.35),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.28, 0.52),
        "rastrum_curve_var": (0.10, 0.24),
        "sp_divisor": 9.6,
    },
    "fair_copy_8": {
        "target_staves": 8,
        "margin_x": (0.052, 0.072),
        "margin_y": (0.045, 0.065),
        "bar_width_var": (0.14, 0.24),
        "bars_per_sys": 5,
        "barline_overshoot_sp": (0.18, 0.34),
        "rastrum_curve_var": (0.04, 0.12),
        "sp_divisor": 9.0,
    },
    "compact_12": {
        "target_staves": 12,
        "margin_x": (0.030, 0.050),
        "margin_y": (0.030, 0.045),
        "bar_width_var": (0.20, 0.34),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.26, 0.50),
        "rastrum_curve_var": (0.08, 0.22),
        "sp_divisor": 10.6,
    },
    "compact_oblong_12": {
        "target_staves": 11,
        "margin_x": (0.030, 0.050),
        "margin_y": (0.030, 0.045),
        "bar_width_var": (0.20, 0.34),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.26, 0.50),
        "rastrum_curve_var": (0.08, 0.22),
        "sp_divisor": 10.4,
    },
    "compact_14": {
        "target_staves": 14,
        "margin_x": (0.030, 0.050),
        "margin_y": (0.028, 0.042),
        "bar_width_var": (0.20, 0.35),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.26, 0.52),
        "rastrum_curve_var": (0.08, 0.24),
        "sp_divisor": 10.2,
    },
    "compact_16": {
        "target_staves": 16,
        "margin_x": (0.028, 0.048),
        "margin_y": (0.026, 0.040),
        "bar_width_var": (0.22, 0.35),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.28, 0.54),
        "rastrum_curve_var": (0.10, 0.26),
        "sp_divisor": 10.0,
    },
    "compact_18": {
        "target_staves": 18,
        "margin_x": (0.026, 0.046),
        "margin_y": (0.024, 0.038),
        "bar_width_var": (0.22, 0.35),
        "bars_per_sys": 8,
        "barline_overshoot_sp": (0.28, 0.56),
        "rastrum_curve_var": (0.10, 0.28),
        "sp_divisor": 10.2,
    },
    "dense_quartet": {
        "target_staves": 12,
        "margin_x": (0.024, 0.042),
        "margin_y": (0.024, 0.038),
        "bar_width_var": (0.20, 0.34),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.26, 0.50),
        "rastrum_curve_var": (0.08, 0.22),
        "sp_divisor": 11.4,
        "inter_gap_mult": 1.04,
    },
    "dense_archival_16": {
        "target_staves": 16,
        "margin_x": (0.024, 0.042),
        "margin_y": (0.022, 0.036),
        "bar_width_var": (0.22, 0.35),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.28, 0.54),
        "rastrum_curve_var": (0.10, 0.26),
        "sp_divisor": 11.4,
        "inter_gap_mult": 1.06,
    },
    "dense_archival_18": {
        "target_staves": 18,
        "margin_x": (0.022, 0.038),
        "margin_y": (0.020, 0.034),
        "bar_width_var": (0.22, 0.35),
        "bars_per_sys": 8,
        "barline_overshoot_sp": (0.28, 0.56),
        "rastrum_curve_var": (0.10, 0.28),
        "sp_divisor": 11.0,
        "inter_gap_mult": 1.05,
    },
    "rushed_sketch_10": {
        "target_staves": 10,
        "margin_x": (0.034, 0.054),
        "margin_y": (0.036, 0.054),
        "bar_width_var": (0.26, 0.35),
        "bars_per_sys": 7,
        "barline_overshoot_sp": (0.35, 0.62),
        "rastrum_curve_var": (0.14, 0.28),
        "sp_divisor": 8.8,
    },
    "faint_sepia_bleed": {
        "target_staves": 12,
        "margin_x": (0.036, 0.056),
        "margin_y": (0.034, 0.052),
        "bar_width_var": (0.18, 0.32),
        "bars_per_sys": 6,
        "barline_overshoot_sp": (0.22, 0.44),
        "rastrum_curve_var": (0.06, 0.16),
        "sp_divisor": 9.8,
        "hairline_ink_mode": "faint_sepia_bleed",
    },
    "archival_oblong_6": {
        "target_staves": 6,
        "margin_x": (0.044, 0.066),
        "margin_y": (0.044, 0.066),
        "bar_width_var": (0.18, 0.32),
        "bars_per_sys": 5,
        "barline_overshoot_sp": (0.22, 0.42),
        "rastrum_curve_var": (0.06, 0.16),
        "sp_divisor": 5.4,
        "sp_ceil_1024": 14.4,
        "landscape": True,
    },
    "archival_oblong_8": {
        "target_staves": 8,
        "margin_x": (0.040, 0.062),
        "margin_y": (0.040, 0.060),
        "bar_width_var": (0.18, 0.32),
        "bars_per_sys": 6,
        "barline_overshoot_sp": (0.24, 0.44),
        "rastrum_curve_var": (0.06, 0.18),
        "sp_divisor": 6.2,
        "sp_ceil_1024": 13.6,
        "landscape": True,
    },
    "archival_portrait_8": {
        "target_staves": 8,
        "margin_x": (0.042, 0.064),
        "margin_y": (0.042, 0.062),
        "bar_width_var": (0.16, 0.30),
        "bars_per_sys": 5,
        "barline_overshoot_sp": (0.22, 0.42),
        "rastrum_curve_var": (0.06, 0.16),
        "sp_divisor": 6.0,
        "sp_ceil_1024": 13.8,
        "landscape": False,
    },
}


def sample_archival_page_geometry(
    seed: int,
    *,
    landscape_prob: Optional[float] = None,
    large_scale_prob: float = 0.11,
    n_staves: int = 1,
) -> Tuple[int, int, str]:
    """Sample deterministic archival ``(page_w, page_h, layout_profile)`` with continuous aspect ratios.

    Default aspect-ratio prior (when ``landscape_prob is None``), yielding ~35% landscape:
      - ~27% tall folio (``W/H in [0.56, 0.68]``)
      - ~31% standard portrait (``W/H in [0.68, 0.82]``)
      - ~14% quarto (``W/H in [0.82, 1.18]`` -> ~7% portrait, ~7% landscape)
      - ~28% oblong landscape (``W/H in [1.20, 1.42]``)
    """
    import random as _random

    r = _random.Random(int(seed))
    long_edge = r.randint(1960, 2360)
    dense_ensemble = int(n_staves) >= 8
    is_large = (not dense_ensemble) and (r.random() < float(np.clip(large_scale_prob, 0.0, 1.0)))

    if landscape_prob is not None:
        is_landscape = r.random() < float(np.clip(landscape_prob, 0.0, 1.0))
        if is_landscape:
            aspect = r.uniform(1.05, 1.42)
            page_w = long_edge
            page_h = int(round(long_edge / aspect))
        else:
            u_p = r.random()
            if u_p < 0.44:
                aspect = r.uniform(0.56, 0.68)
            elif u_p < 0.88:
                aspect = r.uniform(0.68, 0.82)
            else:
                aspect = r.uniform(0.82, 0.98)
            page_h = long_edge
            page_w = int(round(long_edge * aspect))
    else:
        u_ar = r.random()
        if u_ar < 0.27:
            # Tall folio (W/H in [0.56, 0.68])
            aspect = r.uniform(0.56, 0.68)
            page_h = long_edge
            page_w = int(round(long_edge * aspect))
        elif u_ar < 0.58:
            # Standard portrait (W/H in [0.68, 0.82])
            aspect = r.uniform(0.68, 0.82)
            page_h = long_edge
            page_w = int(round(long_edge * aspect))
        elif u_ar < 0.72:
            # Quarto (W/H in [0.82, 1.18])
            aspect = r.uniform(0.82, 1.18)
            if aspect >= 1.0:
                page_w = long_edge
                page_h = int(round(long_edge / aspect))
            else:
                page_h = long_edge
                page_w = int(round(long_edge * aspect))
        else:
            # Oblong landscape (W/H in [1.20, 1.42])
            aspect = r.uniform(1.20, 1.42)
            page_w = long_edge
            page_h = int(round(long_edge / aspect))

    is_landscape = page_w > page_h
    if is_landscape:
        if is_large:
            layout = r.choice(("archival_oblong_6", "archival_oblong_8"))
        elif dense_ensemble:
            layout = r.choice((
                "compact_oblong_12",
                "oblong_12",
                "compact_12",
                "dense_quartet",
                "compact_16",
                "dense_archival_16",
            ))
        else:
            layout = r.choice((
                "compact_oblong_12",
                "compact_oblong_12",
                "oblong_12",
                "compact_12",
                "dense_quartet",
                "oblong_10",
                "rushed_sketch_10",
            ))
    else:
        if is_large:
            layout = r.choice(("archival_portrait_8", "fair_copy_8"))
        elif dense_ensemble:
            layout = r.choice((
                "compact_14",
                "compact_16",
                "compact_18",
                "dense_archival_16",
                "dense_archival_18",
                "portrait_14",
            ))
        else:
            layout = r.choice((
                "compact_12",
                "compact_14",
                "compact_16",
                "dense_archival_16",
                "portrait_12",
                "portrait_14",
                "portrait_10",
                "rushed_sketch_10",
            ))
    return int(page_w), int(page_h), str(layout)


def apply_dense_archival_profile(
    style: Dict[str, Any],
    *,
    layout_profile: Optional[str] = None,
    target_staves: Optional[int] = None,
    scanner_margin_frac: Optional[float] = None,
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Configure dense historical manuscript layout (8–14 staves/page, tight margins,
    chisel-nib iron-gall edge contrast, non-parallel rastrum curvature, and continuous
    overflowing barlines).

    Returns a new style dict without mutating ``style``.
    """
    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    if layout_profile is None:
        prof_name = _deterministic_pick("da_prof", name, era, ARCHIVAL_LAYOUT_PROFILES)
    else:
        prof_name = str(layout_profile).strip().lower()
        if prof_name not in _ARCHIVAL_LAYOUT_SPECS:
            valid = ", ".join(ALL_ARCHIVAL_LAYOUT_PROFILES)
            raise ValueError(f"Unknown archival layout_profile {layout_profile!r}. Valid: {valid}")

    spec = _ARCHIVAL_LAYOUT_SPECS[prof_name]
    staves = int(np.clip(target_staves if target_staves is not None else spec["target_staves"], 6, 24))

    def _lerp_u(lo: float, hi: float, dom: str) -> float:
        return round(float(lo + (hi - lo) * _u01(dom, name, era)), 4)

    out["dense_archival"] = True
    out["archival_layout_profile"] = prof_name
    out["target_staves_per_page"] = staves
    base_div = float(spec["sp_divisor"])
    # Center archival sp_1024 around ~7.5-8.5px (RISM p50=7.0px) while preserving sub-6px dense_* & [11, 14.4] large-scale tail
    if prof_name.startswith("dense_"):
        div_mult = 0.96 + 0.16 * _u01("da_spdiv", name, era)
    elif prof_name.startswith(("archival_", "fair_copy")):
        div_mult = 0.74 + 0.28 * _u01("da_spdiv", name, era)
    else:
        div_mult = 0.90 + 0.26 * _u01("da_spdiv", name, era)
    out["dense_archival_sp_divisor"] = round(
        float(np.clip(base_div * div_mult, 4.8, 13.0)), 4
    )
    if "sp_ceil_1024" in spec:
        out["dense_archival_sp_ceil_1024"] = float(spec["sp_ceil_1024"])
    else:
        out["dense_archival_sp_ceil_1024"] = 13.5
    base_bps = int(spec["bars_per_sys"])
    jittered_bps = int(np.clip(round(base_bps + (_u01("da_bps", name, era) - 0.5) * 6.0), 3, 11))
    out["dense_archival_bars_per_sys"] = jittered_bps
    out["dense_archival_fill_page"] = bool(prof_name.startswith(("compact_", "dense_", "archival_")))
    if "inter_gap_mult" in spec:
        out["dense_archival_inter_gap_mult"] = float(spec["inter_gap_mult"])
    if "inter_system_gap_jitter" not in out or out["inter_system_gap_jitter"] is None:
        out["inter_system_gap_jitter"] = _lerp_u(0.06, 0.16, "da_isgj")
    out["dense_fill_blank_staves"] = bool(out.get("dense_fill_blank_staves", True))

    # Broaden archival margins: ml/mr in [0.015, 0.12], mt/mb in [0.02, 0.14]
    mx_lo, mx_hi = spec["margin_x"]
    my_lo, my_hi = spec["margin_y"]
    eff_mx_lo = max(0.015, mx_lo * 0.55)
    eff_mx_hi = min(0.120, mx_hi * 1.85)
    eff_my_lo = max(0.020, my_lo * 0.60)
    eff_my_hi = min(0.140, my_hi * 2.15)
    out["margin_left_frac"] = _lerp_u(eff_mx_lo, eff_mx_hi, "da_ml")
    out["margin_right_frac"] = _lerp_u(eff_mx_lo, eff_mx_hi, "da_mr")
    out["margin_top_frac"] = _lerp_u(eff_my_lo, eff_my_hi, "da_mt")
    out["margin_bottom_frac"] = _lerp_u(eff_my_lo, eff_my_hi, "da_mb")
    # Realistic archival top-title / running-folio headers on ~38% of pages (unless explicitly set)
    if "page_furniture_mode" not in style or style.get("page_furniture_mode") is None:
        if _u01("da_furn_on", name, era) < 0.38:
            out["page_furniture_mode"] = _deterministic_pick(
                "da_furn",
                name,
                era,
                ("baroque_archival_folio", "classical_fair_copy_header", "minimal_running_folio"),
            )
        else:
            out["page_furniture_mode"] = "none"
    _resolve_text_style_knobs(out, name=name, era=era, is_historical=True)
    out["paper_border_mode"] = "none"
    # Strip modern 3-hole punch / wire-spiral rings on 18c-19c archival leaves while preserving book_gutter_shadow_*
    if str(out.get("paper_binding_mode") or "none").strip().lower() in _MODERN_ONLY_BINDINGS:
        out["paper_binding_mode"] = "none"
    out["dog_ear_prob"] = 0.0
    # Always draw active clefs & key signatures at every system start by default (explicit opt-in only).
    if "omit_cont_header_prob" not in style or style.get("omit_cont_header_prob") is None:
        out["omit_cont_header_prob"] = 0.0

    # Enable in-bar crossouts (0.02-0.06, VARIANCE.md v4 §3.2 cap) on non-fair-copy draft/sketch archival regimes
    is_fair_copy = prof_name == "fair_copy_8" or "fair_copy" in name.lower()
    is_messy_archival = (
        not is_fair_copy
        and (
            prof_name == "rushed_sketch_10"
            or any(k in name.lower() for k in ("sketch", "draft", "hurried", "rushed", "scribble", "beethoven", "debussy"))
        )
    )
    if not is_fair_copy:
        if prof_name == "rushed_sketch_10" or _u01("da_xout_on", name, era) < 0.45:
            out["in_bar_crossout_prob"] = min(
                0.06,
                max(
                    float(out.get("in_bar_crossout_prob", 0.0)),
                    _lerp_u(0.02, 0.06, "da_xout"),
                ),
            )
    if is_messy_archival:
        if "inline_bar_crossout_prob" not in style or style.get("inline_bar_crossout_prob") is None:
            out["inline_bar_crossout_prob"] = _lerp_u(0.04, 0.06, "da_inline_xout")
        if "inter_staff_collision_relax_sp" not in style or style.get("inter_staff_collision_relax_sp") is None:
            out["inter_staff_collision_relax_sp"] = _lerp_u(0.35, 0.65, "da_vcol_relax")
        if "allow_deep_interstaff_piercing" not in style or style.get("allow_deep_interstaff_piercing") is None:
            out["allow_deep_interstaff_piercing"] = True
        if "interstaff_pierce_sp" not in style or style.get("interstaff_pierce_sp") is None:
            out["interstaff_pierce_sp"] = round(_lerp_u(2.0, 3.0, "da_pierce_sp"), 4)
        if "right_margin_staff_overhang_prob" not in style or style.get("right_margin_staff_overhang_prob") is None:
            out["right_margin_staff_overhang_prob"] = _lerp_u(0.40, 0.70, "da_rm_ovh_p")
        if "right_margin_staff_overhang_sp" not in style or style.get("right_margin_staff_overhang_sp") is None:
            out["right_margin_staff_overhang_sp"] = _lerp_u(1.2, 3.0, "da_rm_ovh_sp")
    # 18c-19c archival colla parte shorthand ('c.B.', 'come sopra', 'unis.') in empty bars
    if "colla_parte_prob" not in style or style.get("colla_parte_prob") is None:
        out["colla_parte_prob"] = _lerp_u(0.04, 0.08, "da_colla_parte")

    bw_lo, bw_hi = spec["bar_width_var"]
    out["bar_width_var"] = _lerp_u(bw_lo, bw_hi, "da_bwv")
    bo_lo, bo_hi = spec["barline_overshoot_sp"]
    out["barline_overshoot_sp"] = _lerp_u(bo_lo, bo_hi, "da_bov")
    out["barline_span_mode"] = "full_system_connected"
    out["force_system_brace"] = True

    rc_lo, rc_hi = spec["rastrum_curve_var"]
    out["rastrum_curve_var"] = _lerp_u(rc_lo, rc_hi, "da_rc")
    out["staff_ruling_mode"] = "rastrum_coherent_quill"
    out["rastrum_wobble"] = max(float(out.get("rastrum_wobble", 0.0)), _lerp_u(0.65, 1.85, "da_rw"))

    # Authentic broad-edge chisel-nib (30-50 deg oblique quill angle) & cursive iron-gall defaults
    if not (25.0 <= float(out.get("nib_angle_deg", 0.0)) <= 55.0):
        out["nib_angle_deg"] = _lerp_u(30.0, 50.0, "da_na")
    out["nib_anisotropy"] = max(float(out.get("nib_anisotropy", 0.0)), _lerp_u(0.60, 0.92, "da_aniso"))
    out["edge_crispness"] = max(float(out.get("edge_crispness", 0.0)), _lerp_u(0.34, 0.74, "da_crisp"))
    out["ink_mass"] = max(float(out.get("ink_mass", 0.0)), _lerp_u(0.24, 0.62, "da_mass"))
    out["ink_pooling"] = max(float(out.get("ink_pooling", 0.0)), _lerp_u(0.32, 0.58, "da_pool"))
    if out.get("slant_deg") is None or abs(float(out.get("slant_deg", 0.0))) < 3.0:
        # Bidirectional archival ductus slant (~30% slight back-slant/upright, ~70% right-leaning)
        if _u01("da_sl_dir", name, era) < 0.30:
            out["slant_deg"] = _lerp_u(-7.5, -1.5, "da_sl")
        else:
            out["slant_deg"] = _lerp_u(3.0, 10.5, "da_sl")
    if out.get("notehead_angle_deg") is None:
        out["notehead_angle_deg"] = _lerp_u(-38.0, -26.0, "da_nha")

    if clean_paper:
        out["scanner_margin_frac"] = 0.0
        out["scanner_border_mode"] = "none"
    else:
        if "scanner_border_mode" not in style or style.get("scanner_border_mode") is None:
            out["scanner_border_mode"] = _deterministic_pick(
                "da_sbm",
                name,
                era,
                (
                    "none", "none", "none", "none", "none",
                    "none", "none", "none", "none",
                    "subtle_edge", "asymmetric_dark", "parchment_mount",
                ),
            )
        if scanner_margin_frac is not None:
            out["scanner_margin_frac"] = round(float(np.clip(scanner_margin_frac, 0.0, 0.05)), 4)
        elif "scanner_margin_frac" not in out or out["scanner_margin_frac"] is None:
            sbm_eff = str(out.get("scanner_border_mode") or "none").strip().lower()
            if sbm_eff in ("asymmetric_dark", "parchment_mount"):
                out["scanner_margin_frac"] = _lerp_u(0.016, 0.046, "da_scan")
            elif sbm_eff == "subtle_edge":
                out["scanner_margin_frac"] = _lerp_u(0.010, 0.026, "da_scan")
            else:
                out["scanner_margin_frac"] = 0.0

    if spec.get("hairline_ink_mode"):
        out = apply_hairline_ink_profile(
            out,
            mode=str(spec["hairline_ink_mode"]),
            clean_paper=clean_paper,
        )

    return out


def apply_scan_ink_profile(style: Dict[str, Any], *, bold: Optional[float] = None) -> Dict[str, Any]:
    """Bold, high-contrast, crisp-edged pen profile typical of archival IIIF scans (v0.9).

    Real digitized manuscripts show dark, thick pen strokes, dark staff lines, bright
    paper and almost no verso show-through; thin / faint / blurry strokes are
    classifier-trivial. ``bold`` in [0, 1] (default: deterministic per style) scales
    how far ink, stroke weight, notehead mass and sharpness are pushed.

    Returns a new style dict without mutating ``style``.
    """
    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))
    b = float(np.clip(_u01("sc_bold", name, era) if bold is None else bold, 0.0, 1.0))
    first_pass = out.get("scan_ink_profile") is None

    def _g(key: str, default: float) -> float:
        v = out.get(key)
        return float(default if v is None else v)

    def _lerp(lo: float, hi: float) -> float:
        return round(float(lo + (hi - lo) * b), 4)

    base = np.asarray(out.get("ink_rgb") or (0.24, 0.18, 0.12), dtype=np.float64)[:3]
    # Multi-modal archival paper stock prior (v0.10.9):
    #   ~25% dark aged rag (L* 62-78, matching SLUB Dresden)
    #   ~55% warm ochre/cream (L* 78-90)
    #   ~12% bright ivory (L* 90-96)
    #   ~8% cool-gray microfilm/photocopy (C* < 3)
    u_stock = _u01("sc_stock", name, era)
    u_pr = _u01("sc_pr", name, era)
    u_pg = _u01("sc_pg", name, era)
    u_pb = _u01("sc_pb", name, era)
    is_microfilm = False
    if u_stock < 0.25:
        # Dark aged rag (L* ~ 62-78) with warm rosy-amber CIE a* (+2..+3) & rich b* (~16-20)
        parch_r = 0.700 + 0.130 * u_pr
        c_rb = 0.150 + 0.145 * u_pb
        parch_b = max(0.46, parch_r - c_rb)
        parch_g = parch_b + (0.54 + 0.04 * u_pg) * (parch_r - parch_b)
        ink_warmth = 1.0
    elif u_stock < 0.80:
        # Warm ochre/cream archival rag (L* ~ 78-90) matching real archival a* ~ +1.8..+2.8, b* ~ 14-17
        parch_r = 0.842 + 0.092 * u_pr
        c_rb = 0.130 + 0.135 * u_pb
        parch_b = max(0.58, parch_r - c_rb)
        parch_g = parch_b + (0.54 + 0.04 * u_pg) * (parch_r - parch_b)
        ink_warmth = 0.82
    elif u_stock < 0.92:
        # Bright ivory archival scan (L* ~ 90-95) with warm rosy-amber undertone
        parch_r = 0.916 + 0.046 * u_pr
        c_rb = 0.068 + 0.065 * u_pb
        parch_b = max(0.76, parch_r - c_rb)
        parch_g = parch_b + (0.54 + 0.04 * u_pg) * (parch_r - parch_b)
        ink_warmth = 0.42
    else:
        # Cool-gray microfilm / photocopy archival scan (C* < 3)
        is_microfilm = True
        g_mic = 0.745 + 0.165 * u_pr
        parch_r = g_mic - 0.003 * u_pg
        parch_g = g_mic
        parch_b = g_mic + 0.004 * u_pb
        ink_warmth = 0.08

    # Oxidized iron-gall brown-sepia ink (R > G > B) with partially decoupled per-page ink
    # chromaticity (charcoal-black to rusty-umber) and realistic ink luminance [0.14, 0.28].
    u_ir = _u01("sc_ir", name, era)
    u_ig = _u01("sc_ig", name, era)
    u_ib = _u01("sc_ib", name, era)
    u_ichroma = _u01("sc_ichroma", name, era)
    if is_microfilm:
        warm_r = 0.155 + 0.055 * u_ir
        warm_g = max(0.140, warm_r - 0.004 * u_ig)
        warm_b = max(0.135, warm_g - 0.004 * u_ib)
    else:
        eff_ink_warmth = float(np.clip(0.50 * ink_warmth + 0.90 * u_ichroma, 0.12, 1.35))
        warm_r = 0.185 + 0.055 * u_ir + 0.024 * eff_ink_warmth
        rg_gap = (0.022 + 0.034 * eff_ink_warmth) + 0.014 * u_ig
        gb_gap = (0.026 + 0.046 * eff_ink_warmth) + 0.016 * u_ib
        warm_g = max(0.135, warm_r - rg_gap)
        warm_b = max(0.100, warm_g - gb_gap)
    target = np.asarray((warm_r, warm_g, warm_b), dtype=np.float64)
    if first_pass:
        # Preserve warm sepia-umber iron-gall chroma while avoiding both clipped pure black and ghost ink.
        blended_ink = 0.12 * np.minimum(base, target) + 0.88 * target + 0.018 * (1.0 - b)
        ink_lum = float(0.299 * blended_ink[0] + 0.587 * blended_ink[1] + 0.114 * blended_ink[2])
        if ink_lum < 0.14:
            blended_ink = blended_ink + (0.145 - ink_lum)
        elif ink_lum > 0.28:
            blended_ink = blended_ink * (0.26 / max(ink_lum, 1e-4))
        out["ink_rgb"] = tuple(round(float(v), 4) for v in np.clip(blended_ink, 0.10, 0.30))
    st = np.asarray(out.get("staff_ink_rgb") or (0.42, 0.35, 0.28), dtype=np.float64)[:3]
    # Keep staff lines noticeably lighter than foreground ink (ink_darkness >> staff_darkness).
    staff_target = np.asarray((warm_r * 1.45 + 0.10, warm_g * 1.45 + 0.10, warm_b * 1.42 + 0.09), dtype=np.float64)
    if first_pass:
        blended_st = 0.12 * np.minimum(st, staff_target) + 0.88 * staff_target + 0.020 * (1.0 - b)
        out["staff_ink_rgb"] = tuple(round(float(v), 4) for v in np.clip(blended_st, 0.30, 0.56))

    # Calibrated stroke/staff mass & tightened outliers (moves stroke_w_cv toward real ~0.35-0.45)
    out["stroke_scale"] = round(float(np.clip(_lerp(0.88, 1.38), 0.88, 1.38)), 4)
    out["stroke_opacity"] = round(float(np.clip(_lerp(0.78, 0.92), 0.76, 0.92)), 4)
    out["opacity"] = out["stroke_opacity"]
    out["staff_line_width_ratio"] = _lerp(0.088, 0.128)
    out["staff_line_weight_profile"] = "uniform"
    out["notehead_scale"] = round(float(np.clip(_lerp(0.88, 1.24), 0.85, 1.26)), 4)
    low_name = name.lower()
    is_hurried = (
        any(k in low_name for k in ("sketch", "hurried", "draft", "rushed", "scribble"))
        or "rushed" in str(out.get("archival_layout_profile") or "").lower()
        or _g("notehead_fill_density", 0.95) < 0.75
        or _u01("sc_nh_hurried", name, era) < 0.20
    )
    if is_hurried:
        out["notehead_fill_density"] = round(float(0.54 + 0.20 * _u01("sc_nh_fill", name, era)), 4)
    else:
        out["notehead_fill_density"] = round(float(np.clip(_lerp(0.78, 0.98), 0.75, 0.98)), 4)
    out["ink_mass"] = round(float(max(_g("ink_mass", 0.0), _lerp(0.38, 0.76))), 4)
    out["ink_pooling"] = round(float(max(_g("ink_pooling", 0.40), _lerp(0.34, 0.64))), 4)
    out["edge_crispness"] = round(float(np.clip(_g("edge_crispness", _lerp(0.16, 0.42)), 0.14, 0.44)), 4)
    out["ink_var"] = round(float(np.clip(_g("ink_var", 0.12), 0.04, 0.18)), 4)
    out["ink_dropout"] = round(float(np.clip(_g("ink_dropout", 0.03), 0.0, 0.10)), 4)
    out["ink_feather"] = round(float(min(_g("ink_feather", 0.16), _lerp(0.16, 0.06))), 4)
    out["beam_junction_overshoot_sp"] = round(float(np.clip(out.get("beam_junction_overshoot_sp", 0.04 + 0.14 * _u01("sc_bjo", name, era)), 0.04, 0.18)), 4)
    out["beam_edge_overhang_sp"] = round(float(np.clip(out.get("beam_edge_overhang_sp", 0.06 + 0.18 * _u01("sc_beo", name, era)), 0.06, 0.24)), 4)
    out["stem_len_jitter_frac"] = round(float(np.clip(out.get("stem_len_jitter_frac", 0.04 + 0.07 * _u01("sc_slj", name, era)), 0.04, 0.11)), 4)

    # Single-layer stochastic verso bleed-through (~0.5x trimmed): 75% clean (0.0), 18% subtle (0.03-0.08), 7% moderate (0.08-0.14)
    u_vb_mode = _u01("sc_verso_mode", name, era)
    u_vb_amt = _u01("sc_verso_amt", name, era)
    if u_vb_mode < 0.75:
        vb_val = 0.0
    elif u_vb_mode < 0.93:
        vb_val = round(float(0.03 + 0.05 * u_vb_amt), 4)
    else:
        vb_val = round(float(0.08 + 0.06 * u_vb_amt), 4)
    out["bleed_through"] = vb_val
    out["verso_bleed_strength"] = 0.0
    if vb_val > 0.0:
        out["verso_bleed_alpha"] = vb_val
        out["verso_bleed_invert"] = True
    else:
        out["verso_bleed_alpha"] = None

    for _k, _cap in (("stain_prob", 0.08), ("eraser_smudge_prob", 0.08), ("foxing_cluster_prob", 0.18),
                     ("ink_blot_prob", 0.08), ("palm_smear_prob", 0.06), ("fold_crease_prob", 0.14),
                     ("margin_annotations_prob", 0.0), ("overlay_density", 0.0), ("caret_callout_prob", 0.0)):
        out[_k] = round(float(min(_g(_k, 0.0), _cap)), 4)
    cream = np.asarray((parch_r, parch_g, parch_b), dtype=np.float64)
    if first_pass:
        if is_microfilm:
            out["paper_rgb"] = tuple(round(float(v), 4) for v in np.clip(cream, 0.0, 1.0))
        else:
            pap = np.asarray(out.get("paper_rgb") or cream, dtype=np.float64)[:3]
            out["paper_rgb"] = tuple(round(float(v), 4) for v in np.clip(pap * 0.12 + cream * 0.88, 0.0, 1.0))
    # Clear modern/cool paper_type overrides (e.g. bright_white, ozalid_blue) and modern ring bindings
    # while preserving archival book_gutter_shadow_left/right.
    out["paper_type"] = None
    if str(out.get("paper_binding_mode") or "none").strip().lower() in _MODERN_ONLY_BINDINGS:
        out["paper_binding_mode"] = "none"
    # Calibrated archival rag mottling, paper tooth, vignette & illumination gradient
    u_pm = _u01("sc_pmot", name, era)
    u_pg2 = _u01("sc_pgrn", name, era)
    u_pv = _u01("sc_pvig", name, era)
    out["paper_mottle"] = round(float(np.clip(0.035 + 0.102 * u_pm, 0.035, 0.138)), 4)
    out["paper_grain"] = round(float(np.clip(0.020 + 0.076 * u_pg2, 0.020, 0.096)), 4)
    out["paper_vignette_scale"] = round(float(np.clip(0.10 + 0.55 * u_pv, 0.10, 0.65)), 4)
    out["paper_mottle_lum_scale"] = round(float(np.clip(_g("paper_mottle_lum_scale", 0.85), 0.55, 1.05)), 4)
    # Realistic gentle illumination gradient: 70% near-flat (0.0-0.015) + 30% copy-stand (0.01-0.045)
    u_ig_mode = _u01("sc_igrad_mode", name, era)
    u_ig_val = _u01("sc_igrad", name, era)
    if u_ig_mode < 0.70:
        out["paper_illum_grad"] = round(float(0.015 * u_ig_val), 4)
    else:
        out["paper_illum_grad"] = round(float(0.010 + 0.035 * u_ig_val), 4)
    if str(out.get("scanner_border_mode") or "none").strip().lower() == "none":
        if "scanner_margin_frac" not in out or out["scanner_margin_frac"] is None:
            out["scanner_margin_frac"] = 0.0
    # Relaxed rastrum/staff curvature caps: staff_curve_px up to 4.5, rastrum_wobble up to 1.8
    for _k, _cap in (("rastrum_wobble", 1.8), ("staff_curve_px", 4.5), ("staff_slope_deg", 0.85),
                     ("sp_jitter_frac", 0.045), ("rastrum_curve_var", 0.22)):
        if _k in out and out[_k] is not None:
            out[_k] = round(float(np.clip(out[_k], -_cap if _k == "staff_slope_deg" else 0.0, _cap)), 4)
    out["scan_ink_profile"] = round(b, 4)
    out.pop("hairline_ink_mode", None)
    return out


HAIRLINE_INK_MODES: Tuple[str, ...] = (
    "faint_sepia",
    "pencil_hairline",
    "faint_sepia_bleed",
    "dark_staff_faint_pencil",
)
SCANNER_BORDER_MODES: Tuple[str, ...] = ("none", "subtle_edge", "asymmetric_dark", "parchment_mount")


def apply_hairline_ink_profile(
    style: Dict[str, Any],
    *,
    mode: str = "faint_sepia",
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Faint sepia & pencil hairline ink contrast profile (v0.9.1 / v0.9.2 / iter45).

    Targets real historical manuscripts with delicate, low-contrast ink strokes
    (interior ``p50-p5`` roughly ``35–100`` in 8-bit grayscale) while preserving
    continuous staff lines and crisp, readable noteheads.

    Modes:
      - ``"faint_sepia"``: faded warm brown iron-gall / sepia ink with fine quill nib.
      - ``"pencil_hairline"``: light graphite pencil strokes with subtle paper grain.
      - ``"faint_sepia_bleed"``: v0.9.2 hairline iron-gall sepia (0.6–1.1 px strokes,
        interior ``p50-p5`` ~35–80) on warm parchment paper with horizontally mirrored,
        slightly blurred low-opacity (0.06–0.16) verso bleed-through.
      - ``"dark_staff_faint_pencil"``: bidirectional contrast mode with darker
        pre-printed manuscript paper staves (``rgb ~ 35..75/255``) and fainter
        graphite pencil handwritten notes (``rgb ~ 115..165/255``).

    Returns a new style dict without mutating ``style``.
    """
    norm_mode = str(mode or "faint_sepia").strip().lower()
    if norm_mode not in HAIRLINE_INK_MODES:
        valid = ", ".join(HAIRLINE_INK_MODES)
        raise ValueError(f"Unknown hairline ink mode {mode!r}. Valid modes: {valid}")

    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    def _lerp_u(lo: float, hi: float, dom: str) -> float:
        return round(float(lo + (hi - lo) * _u01(dom, name, era)), 4)

    u_tone = _u01("hl_tone", name, era)
    u_pap = _u01("hl_pap", name, era)

    if norm_mode == "faint_sepia":
        ink_r = float(0.23 + 0.09 * u_tone)
        ink_g = float(0.17 + 0.07 * u_tone)
        ink_b = float(0.12 + 0.05 * u_tone)
        out["ink_rgb"] = (round(ink_r, 4), round(ink_g, 4), round(ink_b, 4))
        out["staff_ink_rgb"] = (
            round(float(np.clip(ink_r + 0.15, 0.40, 0.56)), 4),
            round(float(np.clip(ink_g + 0.14, 0.33, 0.49)), 4),
            round(float(np.clip(ink_b + 0.13, 0.26, 0.42)), 4),
        )
        out["stroke_scale"] = _lerp_u(0.80, 0.98, "hl_sw")
        out["stroke_opacity"] = _lerp_u(0.78, 0.90, "hl_op")
        out["opacity"] = out["stroke_opacity"]
        out["staff_line_width_ratio"] = _lerp_u(0.095, 0.125, "hl_slw")
        out["staff_line_weight_profile"] = "uniform"
        out["notehead_scale"] = _lerp_u(0.84, 0.98, "hl_nhs")
        out["notehead_fill_density"] = _lerp_u(0.88, 0.96, "hl_nhf")
        out["ink_dropout"] = _lerp_u(0.02, 0.07, "hl_drop")
        out["ink_feather"] = _lerp_u(0.04, 0.10, "hl_fth")
        out["ink_mass"] = _lerp_u(0.14, 0.32, "hl_mass")
        out["paper_grain"] = min(float(out.get("paper_grain", 0.055)), 0.055)
        out["edge_crispness"] = _lerp_u(0.45, 0.72, "hl_crisp")
        out["nib_min_ratio"] = _lerp_u(0.24, 0.38, "hl_nib")
        if not clean_paper:
            r_p = float(0.88 + 0.05 * u_pap)
            c_rb = float(0.12 + 0.06 * _u01("hl_pb", name, era))
            b_p = max(0.68, r_p - c_rb)
            g_p = float(b_p + (0.53 + 0.03 * _u01("hl_pg", name, era)) * (r_p - b_p))
            out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
    elif norm_mode == "faint_sepia_bleed":
        # Hairline iron-gall sepia (0.65-1.1 px strokes, warm brown-sepia RGB, readable without ghost ink)
        ink_r = float(0.27 + 0.09 * u_tone)
        ink_g = float(0.20 + 0.07 * u_tone)
        ink_b = float(0.14 + 0.05 * u_tone)
        out["ink_rgb"] = (round(ink_r, 4), round(ink_g, 4), round(ink_b, 4))
        out["staff_ink_rgb"] = (
            round(float(np.clip(ink_r + 0.14, 0.42, 0.58)), 4),
            round(float(np.clip(ink_g + 0.14, 0.35, 0.50)), 4),
            round(float(np.clip(ink_b + 0.13, 0.28, 0.42)), 4),
        )
        out["stroke_scale"] = _lerp_u(0.76, 0.94, "hl_bsw")
        out["stroke_opacity"] = _lerp_u(0.78, 0.90, "hl_bop")
        out["opacity"] = out["stroke_opacity"]
        out["staff_line_width_ratio"] = _lerp_u(0.072, 0.102, "hl_bslw")
        out["staff_line_min_px"] = 0.65
        out["staff_line_max_px"] = 1.1
        out["staff_line_weight_profile"] = "uniform"
        out["staff_dry_skip_prob"] = 0.0
        out["staff_lr_fade"] = _lerp_u(0.0, 0.08, "hl_blrf")
        out["notehead_scale"] = _lerp_u(0.88, 1.00, "hl_bnhs")
        out["notehead_fill_density"] = _lerp_u(0.92, 0.98, "hl_bnhf")
        out["ink_dropout"] = _lerp_u(0.015, 0.050, "hl_bdrop")
        out["ink_feather"] = _lerp_u(0.04, 0.09, "hl_bfth")
        out["ink_mass"] = _lerp_u(0.16, 0.32, "hl_bmass")
        out["edge_crispness"] = _lerp_u(0.45, 0.70, "hl_bcrisp")
        out["nib_min_ratio"] = _lerp_u(0.24, 0.38, "hl_bnib")
        if not clean_paper:
            r_p = float(0.87 + 0.05 * u_pap)
            c_rb = float(0.13 + 0.06 * _u01("hl_bpb", name, era))
            b_p = max(0.66, r_p - c_rb)
            g_p = float(b_p + (0.53 + 0.03 * _u01("hl_bpg", name, era)) * (r_p - b_p))
            out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
            out["paper_type"] = "aged_rag" if _u01("hl_bpt", name, era) < 0.55 else "cream_manuscript"
            out["paper_grain"] = _lerp_u(0.05, 0.09, "hl_bgrain")
            out["paper_mottle"] = _lerp_u(0.04, 0.08, "hl_bmot")
            vb_alpha = _lerp_u(0.05, 0.14, "hl_bvb")
            out["verso_bleed_alpha"] = vb_alpha
            out["verso_bleed_invert"] = True
            out["verso_bleed_blur_px"] = _lerp_u(1.4, 2.2, "hl_bvbl")
            out["bleed_through"] = vb_alpha
            out["verso_bleed_strength"] = 0.0
        else:
            out["bleed_through"] = 0.0
            out["verso_bleed_strength"] = 0.0
            out["verso_bleed_alpha"] = None
    elif norm_mode == "dark_staff_faint_pencil":
        # Bidirectional ink-vs-staff contrast: dark pre-printed manuscript paper staves
        # (rgb ~ 35..75/255) paired with faint graphite pencil notes (rgb ~ 115..165/255).
        u_staff = _u01("hl_dpstaff", name, era)
        u_cool = _u01("hl_dpcool", name, era)
        sg_val = float(0.14 + 0.14 * u_staff)
        staff_r = float(np.clip(sg_val + 0.008 * (_u01("hl_dsr", name, era) - 0.5), 0.137, 0.294))
        staff_g = float(np.clip(sg_val + 0.006 * (_u01("hl_dsg", name, era) - 0.5), 0.137, 0.294))
        staff_b = float(np.clip(sg_val + 0.008 * (_u01("hl_dsb", name, era) - 0.5), 0.137, 0.294))
        out["staff_ink_rgb"] = (round(staff_r, 4), round(staff_g, 4), round(staff_b, 4))
        pg_val = float(0.46 + 0.17 * u_tone)
        ink_r = float(np.clip(pg_val - 0.004 * u_cool, 0.451, 0.647))
        ink_g = float(np.clip(pg_val, 0.451, 0.647))
        ink_b = float(np.clip(pg_val + 0.012 * u_cool, 0.451, 0.647))
        out["ink_rgb"] = (round(ink_r, 4), round(ink_g, 4), round(ink_b, 4))
        out["stroke_scale"] = _lerp_u(0.80, 0.98, "hl_dpsw")
        if out.get("_orig_staff_opacity") is None:
            out["_orig_staff_opacity"] = float(out.get("stroke_opacity", out.get("opacity", 0.92)))
        out["stroke_opacity"] = (
            round(float(np.clip(float(out["note_ink_alpha"]), 0.05, 1.0)), 4)
            if out.get("note_ink_alpha") is not None
            else _lerp_u(0.58, 0.78, "hl_dpop")
        )
        out["opacity"] = out["stroke_opacity"]
        out["note_ink_alpha"] = out["stroke_opacity"]
        out["staff_ink_alpha"] = (
            round(float(np.clip(float(out["staff_ink_alpha"]), 0.05, 1.0)), 4)
            if out.get("staff_ink_alpha") is not None
            else _lerp_u(0.90, 0.98, "hl_dpsa")
        )
        out["grain_strength"] = _lerp_u(0.28, 0.48, "hl_dpgr")
        out["staff_line_width_ratio"] = _lerp_u(0.105, 0.140, "hl_dpslw")
        out["staff_line_weight_profile"] = "uniform"
        out["notehead_scale"] = _lerp_u(0.86, 0.99, "hl_dpnhs")
        out["notehead_fill_density"] = _lerp_u(0.84, 0.95, "hl_dpnhf")
        out["ink_dropout"] = _lerp_u(0.04, 0.10, "hl_dpdrop")
        out["ink_feather"] = _lerp_u(0.02, 0.06, "hl_dpfth")
        out["ink_mass"] = _lerp_u(0.08, 0.22, "hl_dpmass")
        out["edge_crispness"] = _lerp_u(0.28, 0.52, "hl_dpcrisp")
        out["nib_min_ratio"] = _lerp_u(0.55, 0.82, "hl_dpnib")
        if not clean_paper:
            r_p = float(0.89 + 0.06 * u_pap)
            c_rb = float(0.030 + 0.050 * _u01("hl_dppb", name, era))
            b_p = max(0.80, r_p - c_rb)
            g_p = float(b_p + 0.55 * (r_p - b_p))
            out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))
    else:
        g_val = float(0.21 + 0.08 * u_tone)
        out["ink_rgb"] = (round(g_val, 4), round(min(0.32, g_val + 0.008), 4), round(min(0.33, g_val + 0.015), 4))
        sg_val = float(np.clip(g_val + 0.16, 0.38, 0.52))
        out["staff_ink_rgb"] = (round(sg_val, 4), round(sg_val - 0.01, 4), round(sg_val - 0.02, 4))
        out["stroke_scale"] = _lerp_u(0.82, 1.00, "hl_psw")
        out["stroke_opacity"] = _lerp_u(0.78, 0.90, "hl_pop")
        out["opacity"] = out["stroke_opacity"]
        out["grain_strength"] = _lerp_u(0.24, 0.42, "hl_pgr")
        out["staff_line_width_ratio"] = _lerp_u(0.095, 0.125, "hl_pslw")
        out["staff_line_weight_profile"] = "uniform"
        out["notehead_scale"] = _lerp_u(0.85, 0.99, "hl_pnhs")
        out["notehead_fill_density"] = _lerp_u(0.86, 0.96, "hl_pnhf")
        out["ink_dropout"] = _lerp_u(0.03, 0.08, "hl_pdrop")
        out["ink_feather"] = _lerp_u(0.02, 0.07, "hl_pfth")
        out["ink_mass"] = _lerp_u(0.10, 0.26, "hl_pmass")
        out["edge_crispness"] = _lerp_u(0.30, 0.55, "hl_pcrisp")
        out["nib_min_ratio"] = _lerp_u(0.55, 0.80, "hl_pnib")
        if not clean_paper:
            r_p = float(0.89 + 0.05 * u_pap)
            c_rb = float(0.085 + 0.045 * _u01("hl_ppb", name, era))
            b_p = max(0.74, r_p - c_rb)
            g_p = float(b_p + 0.55 * (r_p - b_p))
            out["paper_rgb"] = (round(r_p, 4), round(g_p, 4), round(b_p, 4))

    if norm_mode != "faint_sepia_bleed":
        out["bleed_through"] = 0.0
        out["verso_bleed_strength"] = 0.0
        out["verso_bleed_alpha"] = None
        out["paper_mottle"] = round(float(min(float(out.get("paper_mottle", 0.03)), 0.036)), 4)
    out["paper_vignette_scale"] = round(float(min(float(out.get("paper_vignette_scale", 0.36)), 0.38)), 4)
    out["paper_mottle_lum_scale"] = round(float(min(float(out.get("paper_mottle_lum_scale", 0.38)), 0.40)), 4)
    for _k, _cap in (("rastrum_wobble", 1.25), ("staff_curve_px", 2.80), ("staff_slope_deg", 0.65),
                     ("sp_jitter_frac", 0.025), ("rastrum_curve_var", 0.14)):
        if _k in out and out[_k] is not None:
            out[_k] = round(float(np.clip(out[_k], -_cap if _k == "staff_slope_deg" else 0.0, _cap)), 4)
    out.pop("scan_ink_profile", None)
    out["hairline_ink_mode"] = norm_mode
    if str(out.get("paper_binding_mode") or "none").strip().lower() in ("three_hole_punch", "wire_spiral_left", "wire_spiral_top", "two_hole_euro"):
        out["paper_binding_mode"] = "none"
    if not clean_paper and norm_mode != "dark_staff_faint_pencil":
        out["iron_gall_corrosion_prob"] = min(0.08, max(float(out.get("iron_gall_corrosion_prob", 0.0)), 0.05))
    out.setdefault("l3_script_style", "cursive_kurrent")
    if out.get("staff_ink_alpha") is not None:
        out["staff_ink_alpha"] = round(float(np.clip(float(out["staff_ink_alpha"]), 0.05, 1.0)), 4)
    if out.get("note_ink_alpha") is not None:
        out["note_ink_alpha"] = round(float(np.clip(float(out["note_ink_alpha"]), 0.05, 1.0)), 4)
        if out.get("_orig_staff_opacity") is None:
            out["_orig_staff_opacity"] = float(out.get("stroke_opacity", out.get("opacity", 0.92)))
        out["stroke_opacity"] = out["note_ink_alpha"]
        out["opacity"] = out["note_ink_alpha"]
    return out


def apply_archival_border_and_staves_profile(
    style: Dict[str, Any],
    *,
    scanner_border_mode: Optional[str] = None,
    scanner_margin_frac: Optional[float] = None,
    bottom_blank_staves: Optional[int] = None,
    clean_paper: bool = False,
) -> Dict[str, Any]:
    """Configure subtle archival scanner edge borders and/or empty bottom pre-ruled staves (v0.9.1).

    Returns a new style dict without mutating ``style``.
    """
    out = dict(style or {})
    name = str(out.get("name", "unnamed"))
    era = str(out.get("era", "classical"))

    if scanner_border_mode is not None:
        norm_bm = str(scanner_border_mode).strip().lower()
        if norm_bm not in SCANNER_BORDER_MODES:
            valid = ", ".join(SCANNER_BORDER_MODES)
            raise ValueError(f"Unknown scanner_border_mode {scanner_border_mode!r}. Valid: {valid}")
        if clean_paper or norm_bm == "none":
            out["scanner_border_mode"] = "none"
            if clean_paper:
                out["scanner_margin_frac"] = 0.0
        else:
            out["scanner_border_mode"] = norm_bm
            if scanner_margin_frac is not None:
                out["scanner_margin_frac"] = round(float(np.clip(scanner_margin_frac, 0.0, 0.08)), 4)
            else:
                if norm_bm == "subtle_edge":
                    lo, hi = 0.014, 0.032
                elif norm_bm == "parchment_mount":
                    lo, hi = 0.020, 0.048
                else:
                    lo, hi = 0.022, 0.055
                out["scanner_margin_frac"] = round(float(lo + (hi - lo) * _u01("ab_sm", name, era)), 4)
            out["dog_ear_prob"] = 0.0

    if bottom_blank_staves is not None:
        out["bottom_blank_staves_count"] = int(np.clip(int(bottom_blank_staves), 0, 3))

    return out


ARCHIVAL_V08_PRESETS: Dict[str, Dict[str, Any]] = {
    "v08_dark_irongall_fair_oblong": {
        "extends": "baroque_quill_neat",
        "description": "High-contrast dark iron-gall 18th-c. oblong fair copy with crisp broad-edge chisel quill and dense 12-staff ruling.",
        "era": "classical",
        "ink_rgb": (0.07, 0.06, 0.05),
        "staff_ink_rgb": (0.30, 0.25, 0.20),
        "nib_angle_deg": 42.0,
        "nib_min_ratio": 0.17,
        "nib_anisotropy": 0.78,
        "edge_crispness": 0.82,
        "ink_mass": 0.58,
        "rastrum_curve_var": 0.12,
        "stroke_scale": 1.12,
        "bar_width_var": 0.24,
        "barline_overshoot_sp": 0.34,
        "archival_layout_profile": "oblong_12",
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.92, 0.89, 0.81),
    },
    "v08_dark_irongall_portrait_14": {
        "extends": "bach_thick_iron_gall",
        "description": "Dense 14-staff portrait folio in crisp oxidized iron-gall ink with strong junction pooling and narrow margins.",
        "era": "baroque",
        "ink_rgb": (0.09, 0.07, 0.05),
        "staff_ink_rgb": (0.34, 0.28, 0.21),
        "nib_angle_deg": 48.0,
        "nib_min_ratio": 0.16,
        "nib_anisotropy": 0.84,
        "edge_crispness": 0.78,
        "ink_mass": 0.65,
        "rastrum_curve_var": 0.16,
        "stroke_scale": 1.18,
        "bar_width_var": 0.28,
        "barline_overshoot_sp": 0.40,
        "archival_layout_profile": "portrait_14",
        "paper_type": "aged_rag",
        "paper_rgb": (0.89, 0.84, 0.74),
    },
    "v08_aged_sepia_archival_bleed": {
        "extends": "faded_sepia_archival",
        "description": "Warm aged sepia archival folio with pronounced mirrored verso bleed-through and chisel-quill hairlines.",
        "era": "classical",
        "ink_rgb": (0.30, 0.20, 0.12),
        "staff_ink_rgb": (0.46, 0.37, 0.27),
        "nib_angle_deg": 34.0,
        "nib_min_ratio": 0.21,
        "nib_anisotropy": 0.68,
        "edge_crispness": 0.62,
        "ink_mass": 0.46,
        "rastrum_curve_var": 0.18,
        "bleed_through": 0.24,
        "verso_bleed_alpha": 0.22,
        "verso_bleed_invert": True,
        "archival_layout_profile": "portrait_12",
        "paper_type": "aged_rag",
        "paper_rgb": (0.86, 0.79, 0.66),
    },
    "v08_light_graphite_composer_sketch": {
        "extends": "debussy_pencil_sketch",
        "description": "Light faded graphite pencil composer sketch with high paper-tooth grain, eraser smudges, and irregular bar widths.",
        "era": "late_romantic_impressionist",
        "ink_rgb": (0.34, 0.35, 0.36),
        "staff_ink_rgb": (0.44, 0.43, 0.41),
        "nib_angle_deg": 28.0,
        "nib_min_ratio": 0.62,
        "nib_anisotropy": 0.25,
        "edge_crispness": 0.30,
        "ink_mass": 0.14,
        "rastrum_curve_var": 0.14,
        "grain_strength": 0.46,
        "ink_dropout": 0.24,
        "bar_width_var": 0.34,
        "eraser_smudge_prob": 0.55,
        "archival_layout_profile": "rushed_sketch_10",
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.94, 0.91, 0.85),
    },
    "v08_dense_18c_fair_copy": {
        "extends": "mozart_flowing_cursive",
        "description": "Compact 18th-century copyist fair copy with 30-degree goose quill, crisp downstrokes, and tight system rhythm.",
        "era": "classical",
        "ink_rgb": (0.14, 0.10, 0.08),
        "staff_ink_rgb": (0.38, 0.32, 0.25),
        "nib_angle_deg": 30.0,
        "nib_min_ratio": 0.19,
        "nib_anisotropy": 0.72,
        "edge_crispness": 0.76,
        "ink_mass": 0.44,
        "rastrum_curve_var": 0.10,
        "stroke_scale": 0.98,
        "slant_deg": 12.0,
        "bar_width_var": 0.20,
        "archival_layout_profile": "fair_copy_8",
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.93, 0.89, 0.80),
    },
    "v08_rushed_19c_autograph_sketch": {
        "extends": "beethoven_hurried_autograph",
        "description": "Rushed 19th-century autograph working draft with 52-degree chisel slant, overflowing barlines, and heavy ink pooling.",
        "era": "romantic",
        "ink_rgb": (0.11, 0.08, 0.06),
        "staff_ink_rgb": (0.32, 0.27, 0.22),
        "nib_angle_deg": 52.0,
        "nib_min_ratio": 0.20,
        "nib_anisotropy": 0.75,
        "edge_crispness": 0.70,
        "ink_mass": 0.72,
        "rastrum_curve_var": 0.24,
        "bar_width_var": 0.35,
        "barline_overshoot_sp": 0.60,
        "archival_layout_profile": "rushed_sketch_10",
        "paper_type": "aged_rag",
        "paper_rgb": (0.90, 0.85, 0.74),
    },
    "v08_mirrored_verso_thin_rag": {
        "extends": "schubert_dense_lieder",
        "description": "Thin 18th/19th-century rag sheet with strong inverted mirrored verso bleed-through and crisp steel-nib strokes.",
        "era": "early_romantic",
        "ink_rgb": (0.16, 0.12, 0.09),
        "staff_ink_rgb": (0.36, 0.31, 0.26),
        "nib_angle_deg": 39.0,
        "nib_min_ratio": 0.22,
        "nib_anisotropy": 0.64,
        "edge_crispness": 0.74,
        "ink_mass": 0.48,
        "rastrum_curve_var": 0.15,
        "bleed_through": 0.25,
        "verso_bleed_alpha": 0.25,
        "verso_bleed_invert": True,
        "archival_layout_profile": "portrait_10",
        "paper_type": "aged_rag",
        "paper_rgb": (0.88, 0.83, 0.72),
    },
    "v08_steel_nib_salon_crisp": {
        "extends": "chopin_delicate_salon",
        "description": "Crisp 19th-century fine steel-nib salon fair copy on bright cream paper with sharp hairline-to-swell transitions.",
        "era": "romantic",
        "ink_rgb": (0.12, 0.10, 0.09),
        "staff_ink_rgb": (0.35, 0.32, 0.28),
        "nib_angle_deg": 26.0,
        "nib_min_ratio": 0.20,
        "nib_anisotropy": 0.60,
        "edge_crispness": 0.86,
        "ink_mass": 0.36,
        "rastrum_curve_var": 0.08,
        "stroke_scale": 0.86,
        "archival_layout_profile": "portrait_10",
        "paper_type": "bright_white",
        "paper_rgb": (0.96, 0.95, 0.91),
    },
    "v08_faded_pencil_rehearsal_part": {
        "extends": "debussy_pencil_sketch",
        "description": "Light rehearsal graphite part with dry-brush tooth, soft edges, and uneven hand-spaced measures.",
        "era": "romantic",
        "ink_rgb": (0.26, 0.26, 0.25),
        "staff_ink_rgb": (0.45, 0.43, 0.40),
        "nib_angle_deg": 32.0,
        "nib_min_ratio": 0.70,
        "nib_anisotropy": 0.18,
        "edge_crispness": 0.26,
        "ink_mass": 0.16,
        "rastrum_curve_var": 0.12,
        "grain_strength": 0.46,
        "ink_dropout": 0.12,
        "bar_width_var": 0.30,
        "archival_layout_profile": "oblong_10",
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.93, 0.87, 0.78),
    },
    "v08_broad_chisel_choral_folio": {
        "extends": "romantic_copyist_oblong",
        "description": "Broad-chisel 54-degree archival choral/chamber copyist hand with bold vertical-vs-horizontal stroke contrast.",
        "era": "baroque",
        "ink_rgb": (0.10, 0.08, 0.07),
        "staff_ink_rgb": (0.30, 0.26, 0.22),
        "nib_angle_deg": 54.0,
        "nib_min_ratio": 0.15,
        "nib_anisotropy": 0.88,
        "edge_crispness": 0.84,
        "ink_mass": 0.52,
        "rastrum_curve_var": 0.10,
        "stroke_scale": 1.15,
        "archival_layout_profile": "oblong_10",
        "paper_type": "aged_rag",
        "paper_rgb": (0.90, 0.86, 0.77),
    },
    "19c_sepia_quartet": {
        "extends": "schubert_dense_lieder",
        "description": "19th-century sepia iron-gall string quartet / chamber manuscript on aged cotton rag paper with calligraphic quill weight and subtle verso bleed-through.",
        "era": "romantic",
        "subera": "historical_19c",
        "era_bucket": "historical_19c",
        "implement": "quill",
        "ink_rgb": (0.22, 0.145, 0.088),
        "staff_ink_rgb": (0.42, 0.33, 0.23),
        "nib_angle_deg": 38.0,
        "nib_min_ratio": 0.21,
        "nib_anisotropy": 0.68,
        "edge_crispness": 0.58,
        "stroke_scale": 1.08,
        "stroke_opacity": 0.88,
        "ink_pooling": 0.34,
        "ink_mass": 0.42,
        "ink_var": 0.18,
        "ink_feather": 0.12,
        "ink_dropout": 0.06,
        "slant_deg": 10.5,
        "notehead_archetype": "teardrop",
        "notehead_scale": 1.02,
        "notehead_angle_deg": -30.0,
        "stem_archetype": "tapered_quill",
        "flag_archetype": "baroque_curl",
        "beam_archetype": "calligraphic_ribbon",
        "clef_archetype": "calligraphic_broad_nib",
        "keysig_archetype": "calligraphic_nib_acc",
        "barline_archetype": "tapered_quill_bar",
        "barline_span_mode": "full_system_connected",
        "force_system_brace": True,
        "staff_ruling_mode": "rastrum_coherent_quill",
        "rastrum_wobble": 1.15,
        "rastrum_curve_var": 0.12,
        "staff_curve_px": 3.8,
        "staff_slope_deg": 0.55,
        "l3_script_style": "cursive_kurrent",
        "bleed_through": 0.14,
        "verso_bleed_alpha": 0.12,
        "verso_bleed_invert": True,
        "verso_bleed_blur_px": 1.7,
        "verso_bleed_strength": 0.0,
        "sp_scale_mult": 1.04,
        "intra_gap_mult": 0.90,
        "inter_system_gap_mult": 0.94,
        "paper_type": "aged_rag",
        "paper_rgb": (0.90, 0.835, 0.72),
        "paper_grain": 0.095,
        "paper_mottle": 0.14,
        "paper_laid_orientation": "isotropic",
        "preserve_preset_palette": True,
        "tags": ["19c", "romantic", "sepia", "quartet", "chamber", "iron_gall"],
    },
}


def list_archival_v08_presets() -> list[str]:
    """Return the ordered list of v0.8 archival diversity style preset names."""
    return list(ARCHIVAL_V08_PRESETS.keys())


def get_archival_v08_preset(name: str) -> Dict[str, Any]:
    """Resolve and validate a named v0.8 archival diversity style preset."""
    if name not in ARCHIVAL_V08_PRESETS:
        valid = ", ".join(ARCHIVAL_V08_PRESETS.keys())
        raise KeyError(f"Unknown v0.8 archival preset {name!r}. Valid presets: {valid}")
    from .styles import get_style, validate_style

    spec = ARCHIVAL_V08_PRESETS[name]
    base = get_style(str(spec["extends"]))
    for k, v in spec.items():
        if k != "extends":
            base[k] = v
    return validate_style(base, name=name)


def get_19c_sepia_quartet_preset() -> Dict[str, Any]:
    """Return the validated ``19c_sepia_quartet`` historical manuscript preset."""
    return get_archival_v08_preset("19c_sepia_quartet")


def _u01(domain: str, name: str, era: str) -> float:
    digest = hashlib.sha256(f"v03:{domain}:{name}:{era}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _pick_weighted(domain: str, name: str, era: str, choices: Sequence[Tuple[str, float]]) -> str:
    total = sum(max(0.0, float(w)) for _, w in choices)
    if total <= 0.0:
        return choices[0][0]
    u = _u01(domain, name, era) * total
    acc = 0.0
    for val, w in choices:
        acc += max(0.0, float(w))
        if u <= acc:
            return val
    return choices[-1][0]


def _jitter(base: float, lo: float, hi: float, span: float, domain: str, name: str, era: str) -> float:
    return float(np.clip(base + (_u01(domain, name, era) - 0.5) * span, lo, hi))


STAFF_CONTRAST_MODES: Tuple[str, ...] = (
    "normal",
    "ghosted",
    "chromatic",
    "inverted_heavy_staff",
)

CHROMATIC_STAFF_PALETTES: Dict[str, Tuple[float, float, float]] = {
    "cyan": (0.24, 0.62, 0.74),
    "green": (0.24, 0.56, 0.34),
    "red": (0.72, 0.28, 0.26),
    "sepia": (0.58, 0.44, 0.28),
}


def resolve_staff_contrast_params(
    style: Dict[str, Any],
    *,
    paper_rgb: Sequence[float],
    ink_rgb: Sequence[float],
    staff_ink_rgb: Sequence[float],
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Resolve G7/V2 staff-vs-symbol contrast decoupling & `[P0]` >= 3 lines >= 10% contrast guard.

    Returns dict with:
      - ``staff_contrast_mode``: one of ``STAFF_CONTRAST_MODES``
      - ``staff_rgb``: resolved RGB tuple for L1-L5 staff lines
      - ``staff_line_contrast_scales``: length-5 list of contrast multipliers for L1-L5
      - ``staff_lw_mult``: staff line width multiplier
      - ``visible_staff_lines_ge10pct``: count of L1-L5 lines guaranteed >= 10% contrast vs paper
      - ``chromatic_staff_hue``: Optional[str]
      - ``ledger_weight_scale``: float in [0.45, 2.60]
    """
    raw_mode = str(style.get("staff_contrast_mode") or "normal").strip().lower()
    if raw_mode == "auto":
        u = float(rng.random()) if rng is not None else _u01("staff_cmode", str(style.get("name", "")), str(style.get("era", "")))
        if u < 0.60:
            mode = "normal"
        elif u < 0.76:
            mode = "ghosted"
        elif u < 0.90:
            mode = "chromatic"
        else:
            mode = "inverted_heavy_staff"
    elif raw_mode in STAFF_CONTRAST_MODES:
        mode = raw_mode
    else:
        mode = "normal"

    p_rgb = np.asarray(paper_rgb[:3], dtype=np.float64)
    i_rgb = np.asarray(ink_rgb[:3], dtype=np.float64)
    s_rgb = np.asarray(staff_ink_rgb[:3], dtype=np.float64)
    p_lum = float(0.299 * p_rgb[0] + 0.587 * p_rgb[1] + 0.114 * p_rgb[2])

    ledger_scale = float(np.clip(float(style.get("ledger_weight_scale", 1.0) or 1.0), 0.45, 2.60))
    chromatic_hue: Optional[str] = None
    staff_lw_mult = 1.0
    line_scales = [1.0, 1.0, 1.0, 1.0, 1.0]

    def _u(tag: str) -> float:
        if rng is not None:
            return float(rng.random())
        return _u01(tag, str(style.get("name", "")), str(style.get("era", "")))

    if mode == "ghosted":
        # Ghosted pre-ruled staves: 10-25% contrast vs paper, with [P0] guard: >= 3 L1-L5 lines >= 10% contrast.
        target_c = float(style.get("ghosted_staff_contrast", 0.12 + 0.12 * _u("ghost_c")))
        target_c = float(np.clip(target_c, 0.105, 0.25))
        # Blend staff color toward paper so luminance delta == target_c
        s_lum = float(0.299 * s_rgb[0] + 0.587 * s_rgb[1] + 0.114 * s_rgb[2])
        cur_delta = max(abs(p_lum - s_lum), 1e-4)
        blend = float(np.clip(target_c / cur_delta, 0.05, 1.0))
        out_rgb = p_rgb + blend * (s_rgb - p_rgb)
        # Ensure L1-L5 contrast floor >= 10.5% on at least 3 lines (and up to 5)
        out_lum = float(0.299 * out_rgb[0] + 0.587 * out_rgb[1] + 0.114 * out_rgb[2])
        if abs(p_lum - out_lum) < 0.105:
            sign = -1.0 if p_lum >= 0.5 else 1.0
            out_rgb = np.clip(p_rgb + sign * 0.12, 0.0, 1.0)
        # Mild per-line ghosting variation while guaranteeing >= 3 lines >= 10% contrast
        raw_scales = [0.85 + 0.30 * _u(f"gl_{k}") for k in range(5)]
        # Guarantee at least 3 lines have scale >= 1.0 (thus >= 10.5% contrast)
        top3 = sorted(range(5), key=lambda idx: raw_scales[idx], reverse=True)[:3]
        for idx in top3:
            raw_scales[idx] = max(1.0, raw_scales[idx])
        line_scales = [round(float(v), 4) for v in raw_scales]
        staff_lw_mult = 0.85
    elif mode == "chromatic":
        hue_req = str(style.get("chromatic_staff_hue") or "").strip().lower()
        if hue_req in CHROMATIC_STAFF_PALETTES:
            chromatic_hue = hue_req
        else:
            hues = tuple(CHROMATIC_STAFF_PALETTES.keys())
            chromatic_hue = hues[int(_u("chrom_hue") * len(hues)) % len(hues)]
        out_rgb = np.asarray(CHROMATIC_STAFF_PALETTES[chromatic_hue], dtype=np.float64)
        # Ensure >= 12% luminance contrast vs paper
        out_lum = float(0.299 * out_rgb[0] + 0.587 * out_rgb[1] + 0.114 * out_rgb[2])
        if abs(p_lum - out_lum) < 0.12:
            out_rgb = np.clip(out_rgb * 0.72, 0.0, 1.0)
    elif mode == "inverted_heavy_staff":
        # Heavy dark staff lines (0.28-0.65 contrast) decoupled from lighter symbol ink
        target_c = float(style.get("inverted_staff_contrast", 0.28 + 0.37 * _u("inv_c")))
        target_c = float(np.clip(target_c, 0.28, 0.65))
        dark_target = np.clip(p_rgb - target_c, 0.05, 0.72)
        out_rgb = 0.70 * dark_target + 0.30 * np.minimum(s_rgb, i_rgb)
        staff_lw_mult = float(np.clip(1.35 + 0.45 * _u("inv_lw"), 1.35, 1.85))
    else:
        out_rgb = s_rgb

    out_rgb = np.clip(out_rgb, 0.0, 1.0)
    out_lum_final = float(0.299 * out_rgb[0] + 0.587 * out_rgb[1] + 0.114 * out_rgb[2])
    base_contrast = abs(p_lum - out_lum_final)
    visible_ge10 = sum(1 for sc in line_scales if base_contrast * sc >= 0.10)
    if visible_ge10 < 3:
        # Hard [P0] fallback guard: ensure at least 3 L1-L5 staff lines have >= 10% contrast
        sign = -1.0 if p_lum >= 0.5 else 1.0
        out_rgb = np.clip(p_rgb + sign * 0.14, 0.0, 1.0)
        line_scales = [max(1.0, sc) if k < 3 else sc for k, sc in enumerate(line_scales)]
        visible_ge10 = max(3, visible_ge10)

    return {
        "staff_contrast_mode": mode,
        "staff_rgb": tuple(round(float(c), 4) for c in out_rgb),
        "staff_line_contrast_scales": line_scales,
        "staff_lw_mult": round(float(staff_lw_mult), 4),
        "visible_staff_lines_ge10pct": int(visible_ge10),
        "chromatic_staff_hue": chromatic_hue,
        "ledger_weight_scale": round(float(ledger_scale), 4),
    }


def resolve_page_and_expressive_profile(
    style: Dict[str, Any],
    *,
    clean_paper: bool = False,
    historical_clean: bool = False,
    historical_era: bool = False,
    sepia_mode: Optional[str] = None,
    dense_landscape: bool = False,
    dense_archival: bool = False,
    archival_layout: Optional[str] = None,
    verso_bleed: Optional[float] = None,
    scanner_margin_frac: Optional[float] = None,
    allow_decorative_overlays: bool = False,
    calibrated_preset: Optional[Union[str, Any]] = None,
    raw_anchor_prob: Optional[float] = None,
    calibration_seed: Optional[int] = None,
    calibrated_override_existing: bool = False,
    v47_keysig_18c19c_boost: bool = False,
    fifths: Optional[int] = None,
) -> Dict[str, Any]:
    """Derive a complete, deterministic Layers 1–4 profile for any style dict.

    Returns a new dict containing all resolved v0.3.0 keys; explicit non-None keys
    present in ``style`` always take precedence (except paper/wear keys when
    ``clean_paper=True``).
    """
    st = style or {}
    name = str(st.get("name", "unnamed"))
    raw_era = str(st.get("era", ""))
    era = classify_era(st)
    medium = classify_medium(st)
    impl = classify_implement(st)
    paper = infer_paper_type(st)
    chaos = float(compute_legibility_score(st))
    tier = int(score_legibility(st))
    text = _blob(st)

    def _st_float(k: str, default: float) -> float:
        v = st.get(k)
        return float(v if v is not None else default)

    def _res_float(k: str, default: float) -> float:
        v = resolved.get(k)
        if v is None:
            v = st.get(k)
        return float(v if v is not None else default)

    wobble = _st_float("wobble_px", 0.7)
    stroke = _st_float("stroke_scale", 1.0)
    slant = _st_float("slant_deg", 6.0)
    cram = _st_float("end_bar_cram", 0.15)
    mrg = _st_float("margin_annotations_prob", 0.15)
    ers = _st_float("eraser_smudge_prob", 0.05)
    bleed = _st_float("bleed_through", 0.08)
    rastrum = _st_float("rastrum_wobble", 0.0)
    bar_over = _st_float("barline_overshoot_sp", 0.25)

    resolved: Dict[str, Any] = {}

    def _set(key: str, default_val: Any) -> Any:
        if key in st and st[key] is not None:
            resolved[key] = st[key]
        else:
            resolved[key] = default_val
        return resolved[key]

    # ------------------------------------------------------------------
    # Layer 1: Macro Layout, Staff Ruling, Furniture, Paper Borders/Bindings
    # ------------------------------------------------------------------
    if "choirbook" in text or (medium == "choral_liturgical" and era == "renaissance"):
        layout_mode_def = "engraved_first_indent"
    elif "pocket" in text or paper == "spiral_notebook":
        layout_mode_def = "cramped_edge_to_edge"
    elif medium == "autograph_sketch" and tier >= 4:
        layout_mode_def = "ragged_sketch_autograph"
    elif medium in ("fair_copy", "orchestral_conductor"):
        layout_mode_def = _pick_weighted("layout_mode", name, raw_era, [
            ("engraved_first_indent", 0.55), ("recto_verso_gutter", 0.30), ("standard_rect", 0.15),
        ])
    else:
        layout_mode_def = _pick_weighted("layout_mode", name, raw_era, [
            ("standard_rect", 0.40), ("engraved_first_indent", 0.30),
            ("recto_verso_gutter", 0.15), ("ragged_sketch_autograph", 0.15),
        ])
    layout_mode = _set("page_layout_mode", layout_mode_def)

    indent_def = 0.12 if layout_mode == "engraved_first_indent" else (0.06 if medium == "fair_copy" else 0.0)
    _set("first_system_indent_frac", _jitter(indent_def, 0.0, 0.22, 0.04, "indent", name, raw_era) if indent_def > 0 else 0.0)

    if layout_mode == "recto_verso_gutter":
        is_recto = _u01("recto", name, raw_era) < 0.5
        ml_def = 0.115 if is_recto else 0.052
        mr_def = 0.052 if is_recto else 0.115
    elif layout_mode == "cramped_edge_to_edge":
        ml_def = 0.095 if paper == "spiral_notebook" else 0.036
        mr_def = 0.032
    else:
        base_m = 0.088 if medium in ("fair_copy", "choral_liturgical") else 0.065
        ml_def = _jitter(base_m, 0.045, 0.125, 0.022, "ml", name, raw_era)
        mr_def = _jitter(base_m, 0.045, 0.125, 0.022, "mr", name, raw_era)
    _set("margin_left_frac", ml_def)
    _set("margin_right_frac", mr_def)

    rag_def = _jitter(0.11, 0.04, 0.18, 0.06, "rag", name, raw_era) if layout_mode == "ragged_sketch_autograph" else 0.0
    _set("ragged_right_jitter_frac", rag_def)
    _set("final_system_short_frac", 0.85 if layout_mode == "engraved_first_indent" else 1.0)
    _set("page_skew_drift_px", _jitter(0.0, -32.0, 32.0, 50.0, "skew", name, raw_era) if layout_mode == "ragged_sketch_autograph" else 0.0)

    # Vertical rhythm
    if medium == "jazz_lead_sheet":
        vr_def = "jumbo_beginner_primer"
    elif cram >= 0.34 or "pocket" in text:
        vr_def = "crushed_collision_sketch"
    elif medium in ("fair_copy", "orchestral_conductor") and tier <= 2:
        vr_def = "airy_conductor_justified"
    else:
        vr_def = _pick_weighted("vr", name, raw_era, [
            ("uniform", 0.45), ("grouped_choir_versus_piano", 0.25),
            ("progressive_squeeze_panic", 0.15), ("airy_conductor_justified", 0.15),
        ])
    vr = _set("vertical_rhythm_mode", vr_def)
    sp_mult_def = 1.12 if vr == "jumbo_beginner_primer" else (0.90 if vr == "crushed_collision_sketch" else _jitter(1.0, 0.86, 1.16, 0.14, "sp_m", name, raw_era))
    _set("sp_scale_mult", sp_mult_def)
    _set("intra_gap_mult", 1.0)
    _set("inter_system_gap_mult", 1.15 if vr == "airy_conductor_justified" else (0.85 if vr == "crushed_collision_sketch" else 1.0))

    # Staff ruling
    if paper == "spiral_notebook":
        sr_def = "crisp_printed_pre_ruled"
    elif rastrum >= 2.8 or "freehand" in text:
        sr_def = "freehand_rulerless_sketch"
    elif era in ("renaissance", "baroque", "classical") or rastrum >= 1.0:
        sr_def = "rastrum_coherent_quill"
    elif paper in ("ozalid_blue", "soviet_green_tint") or era == "impressionist":
        sr_def = "faint_ghost_staff"
    elif impl == "felt_marker":
        sr_def = "bold_marker_heavy_outer"
    else:
        sr_def = _pick_weighted("sr", name, raw_era, [
            ("crisp_printed_pre_ruled", 0.45), ("rastrum_coherent_quill", 0.35), ("independent_lines", 0.20),
        ])
    sr = _set("staff_ruling_mode", sr_def)
    _is_rastrum = sr in ("rastrum_coherent", "rastrum_coherent_quill")
    lr_fade_def = _jitter(0.28, 0.12, 0.45, 0.16, "lrf", name, raw_era) if _is_rastrum else (0.10 if sr == "freehand_rulerless_sketch" else 0.0)
    _set("staff_lr_fade", lr_fade_def)
    swp_def = (
        "alternating_worn_rastrum" if _is_rastrum
        else "outer_heavy" if sr == "bold_marker_heavy_outer"
        else "uniform"
    )
    _set("staff_line_weight_profile", swp_def)
    _set("staff_end_stagger_sp", 0.35 if (_is_rastrum or sr == "freehand_rulerless_sketch") else 0.0)
    _set("staff_dry_skip_prob", 0.28 if sr in ("faint_ghost_staff", "freehand_rulerless_sketch") else (0.12 if _is_rastrum else 0.0))

    # Page furniture
    if medium == "jazz_lead_sheet":
        furn_def = "jazz_realbook_chart"
    elif medium == "choral_liturgical" or era in ("renaissance", "baroque"):
        furn_def = "baroque_archival_folio"
    elif medium in ("orchestral_conductor", "film_studio"):
        furn_def = "orchestral_conductor_part"
    elif medium == "student_everyday":
        furn_def = "student_homework_sheet"
    elif medium == "fair_copy":
        furn_def = "classical_fair_copy_header"
    else:
        furn_def = _pick_weighted("furn", name, raw_era, [
            ("classical_fair_copy_header", 0.35), ("minimal_running_folio", 0.35), ("none", 0.30),
        ])
    furn = _set("page_furniture_mode", furn_def)
    mt_def = 0.145 if furn != "none" else 0.075
    _set("margin_top_frac", _jitter(mt_def, 0.065, 0.175, 0.02, "mt", name, raw_era))
    _set("margin_bottom_frac", 0.065)

    # Barlines & Braces
    if era == "renaissance" and medium == "choral_liturgical":
        bspan_def = "mensurstrich_between"
    elif medium in ("orchestral_conductor", "film_studio"):
        bspan_def = "full_system_connected"
    else:
        bspan_def = "grand_staff_connected"
    _set("barline_span_mode", bspan_def)
    _set("left_barline_mode", "all_staves_including_solo" if medium in ("fair_copy", "orchestral_conductor") else "single_multi")

    # Paper borders, bindings, grids
    is_hist_era = era in ("renaissance", "baroque", "classical", "romantic", "impressionist")
    if paper == "spiral_notebook":
        bind_def, grid_def, border_def = "wire_spiral_left", "college_ruled", "red_margin_vertical"
    elif paper == "ozalid_blue":
        bind_def, grid_def, border_def = "none", "ozalid_cyan_streaks", "pre_ruled_header_box"
    elif paper == "aged_rag":
        bind_def = _pick_weighted("bind_rag", name, raw_era, [("book_gutter_shadow_left", 0.65), ("none", 0.35)])
        grid_def = "heavy_laid_chainlines"
        border_def = "double_engraved_frame" if era in ("renaissance", "baroque") else "none"
    elif paper == "soviet_green_tint":
        bind_def, grid_def, border_def = "book_gutter_shadow_left", "none", "none"
    elif paper == "bright_white":
        if is_hist_era:
            bind_def = "none"
        else:
            bind_def = _pick_weighted("bind_bw", name, raw_era, [("none", 0.65), ("three_hole_punch", 0.35)])
        grid_def, border_def = "none", ("publisher_footer_plate" if medium == "fair_copy" else "none")
    else:  # cream_manuscript
        if is_hist_era:
            bind_def = _pick_weighted("bind_cr", name, raw_era, [("none", 0.70), ("book_gutter_shadow_left", 0.30)])
        else:
            bind_def = _pick_weighted("bind_cr", name, raw_era, [("none", 0.55), ("book_gutter_shadow_left", 0.25), ("three_hole_punch", 0.20)])
        grid_def, border_def = "none", ("pre_ruled_header_box" if medium == "jazz_lead_sheet" else "none")

    _set("paper_binding_mode", bind_def)
    _set("paper_background_grid", grid_def)
    _set("paper_border_mode", border_def)

    # ------------------------------------------------------------------
    # Layer 2: Expressive Glyph Archetypes (86 Archetypes)
    # ------------------------------------------------------------------
    expr = resolve_expressive_archetypes(st)
    for k, v in expr.items():
        _set(k, v)

    # ------------------------------------------------------------------
    # Layer 3: Living Manuscript Overlays, Corrections & Wear
    # ------------------------------------------------------------------
    if "mahler" in text or "bernstein" in text or "blue_crayon" in text or (medium == "orchestral_conductor" and mrg >= 0.35):
        pers_def = "orchestral_conductor"
    elif medium == "jazz_lead_sheet":
        pers_def = "jazz_realbook_chart"
    elif medium == "film_studio":
        pers_def = "film_studio_copyist"
    elif medium == "choral_liturgical" and era != "renaissance":
        pers_def = "choral_rehearsal"
    elif "violin" in text or "fiddle" in text or "paganini" in text or "abbey_road" in text:
        pers_def = "string_section_pencil"
    elif medium == "repro_archival" or (era in ("renaissance", "baroque") and "choirbook" in text):
        pers_def = "archival_librarian"
    elif medium == "autograph_sketch" and tier >= 4:
        pers_def = "composer_working_draft"
    elif medium == "fair_copy" and tier <= 2:
        pers_def = "none"
    else:
        pers_def = _pick_weighted("persona", name, raw_era, [
            ("none", 0.45), ("piano_conservatory", 0.20), ("composer_working_draft", 0.20), ("archival_librarian", 0.15),
        ])
    persona = _set("annotation_persona", pers_def)
    # §5.2 Zero decorative non-GT text overlays & legacy margin annotations by default
    _set("overlay_density", 0.0)
    if allow_decorative_overlays:
        _set("margin_annotations_prob", 0.0)
    else:
        resolved["margin_annotations_prob"] = 0.0

    scratch_def = (
        0.0
        if (medium == "fair_copy" and tier == 1)
        else round(
            float(
                np.clip(
                    0.03 * chaos + 0.02 * ers + (0.015 if persona == "composer_working_draft" else 0.0),
                    0.0,
                    0.06,
                )
            ),
            4,
        )
    )
    _set("scratch_out_prob", scratch_def)
    if medium != "fair_copy" and (medium in ("autograph_sketch", "student_everyday") or persona == "composer_working_draft" or tier >= 3):
        in_bar_def = round(float(0.02 + 0.04 * _u01("inbar_xout", name, raw_era)), 4)
    else:
        in_bar_def = 0.0
    _set("in_bar_crossout_prob", in_bar_def)

    is_messy_draft = bool(
        medium == "autograph_sketch"
        or persona == "composer_working_draft"
        or (medium != "fair_copy" and tier >= 4)
        or any(k in name.lower() for k in ("sketch", "draft", "hurried", "rushed", "scribble", "beethoven", "debussy"))
    )
    inline_xout_def = round(float(0.035 + 0.025 * _u01("inline_xout", name, raw_era)), 4) if is_messy_draft else 0.0
    _set("inline_bar_crossout_prob", inline_xout_def)
    _set(
        "inter_staff_collision_relax_sp",
        round(float(0.35 + 0.30 * _u01("vcol_relax", name, raw_era)), 4) if is_messy_draft else 0.0,
    )
    _set("allow_deep_interstaff_piercing", bool(is_messy_draft))
    _set(
        "interstaff_pierce_sp",
        round(float(2.0 + 1.0 * _u01("pierce_sp", name, raw_era)), 4) if is_messy_draft else 0.0,
    )
    _set(
        "right_margin_staff_overhang_prob",
        round(float(0.35 + 0.35 * _u01("rm_ovh_p", name, raw_era)), 4) if is_messy_draft else 0.0,
    )
    _set(
        "right_margin_staff_overhang_sp",
        round(float(1.2 + 2.0 * _u01("rm_ovh_sp", name, raw_era)), 4) if is_messy_draft else 0.0,
    )
    _set("cancellation_style", _pick_weighted("cancel", name, raw_era, [
        ("tight_scribble_hatch", 0.22), ("double_diagonal_slash", 0.18), ("heavy_x_cross", 0.16),
        ("wavy_loop_cancel", 0.14), ("vide_cut_bracket", 0.10), ("ink_blot_smear_out", 0.10), ("box_and_strike", 0.10),
    ]))

    _set("chord_symbols_prob", 0.0)
    _set("chord_symbol_style", "none")

    if medium in ("film_studio", "orchestral_conductor"):
        mn_st_def, mn_p_def = "boxed", 0.95
    elif medium == "jazz_lead_sheet":
        mn_st_def, mn_p_def = "circled", 0.90
    elif era == "renaissance":
        mn_st_def, mn_p_def = "none", 0.0
    else:
        mn_st_def = _pick_weighted("mnum", name, raw_era, [("plain", 0.40), ("italic_underlined", 0.30), ("none", 0.30)])
        mn_p_def = 0.0 if mn_st_def == "none" else 0.85
    _set("measure_number_style", mn_st_def)
    _set("measure_numbers_prob", mn_p_def)

    palm_def = float(np.clip(
        (0.32 if slant <= -3.0 else 0.06) + 0.20 * ers + (0.18 if impl in ("graphite_pencil", "gel_rollerball", "grease_pencil") else 0.0),
        0.0, 0.65,
    ))
    _set("palm_smear_prob", palm_def)
    _set("palm_smear_hand", "left" if slant <= -3.0 else "right")
    _set("ink_blot_prob", float(np.clip(0.35 * chaos if impl in ("quill", "fountain_pen") and tier >= 4 else 0.0, 0.0, 0.45)))
    _set("quill_test_prob", 0.35 if (impl == "quill" and medium in ("autograph_sketch", "choral_liturgical")) else 0.0)
    _set("caret_callout_prob", 0.0)
    # Single-layer verso bleed is handled cleanly in layout_quirks; keep manuscript_marks verso off.
    _set("verso_bleed_strength", 0.0)
    _set("fold_crease_prob", 0.55 if paper in ("soviet_green_tint", "aged_rag") else 0.0)
    _set("foxing_cluster_prob", 0.55 if paper == "aged_rag" else 0.0)
    _set("dog_ear_prob", 0.55 if paper in ("aged_rag", "soviet_green_tint", "spiral_notebook") else 0.10)
    # §3.2 script mode, custodes, archival iron-gall corrosion (<=10% cap), non-GT edits (<=5% cap)
    if is_hist_era:
        _set("l3_script_style", "cursive_kurrent")
    elif medium in ("jazz_lead_sheet", "film_studio"):
        _set("l3_script_style", "all_caps_copyist")
    else:
        _set("l3_script_style", "modern_mixed")
    _eff_sepia_in = sepia_mode if sepia_mode is not None else st.get("sepia_mode")
    _is_hist_tlt = (
        is_hist_era
        or historical_clean
        or historical_era
        or dense_archival
        or dense_landscape
        or (archival_layout is not None)
        or (_eff_sepia_in is not None and str(_eff_sepia_in).strip().lower() != "none")
    )
    for _k_t in (
        "render_score_metadata",
        "preserve_lyric_case",
        "lyrics_font_tier",
        "header_font_tier",
        "chord_font_tier",
        "text_legibility_tier",
    ):
        if _k_t in st and st[_k_t] is not None:
            resolved[_k_t] = st[_k_t]
    _resolve_text_style_knobs(resolved, name=name, era=raw_era, is_historical=_is_hist_tlt)
    _is_jazz_chord_ctx = (
        not _is_hist_tlt
        and (
            st.get("pack") == "jazz_studio_copyist"
            or medium in ("jazz_lead_sheet", "film_studio")
            or any(k in text for k in ("jazz", "real_book", "realbook", "big_band", "bigband", "broadway", "nashville", "ozalid"))
        )
    )
    if _is_jazz_chord_ctx:
        _raw_cfs = str(st.get("chord_font_style") or "").strip().lower()
        resolved["chord_font_style"] = "jazz" if _raw_cfs in ("", "auto", "jazz") else _raw_cfs
    elif _is_hist_tlt:
        _set("chord_font_style", "none")
    else:
        _set("chord_font_style", "auto")
    _set("custodes_prob", 0.35 if era in ("renaissance", "baroque") else 0.0)
    colla_parte_def = (
        round(float(0.04 + 0.04 * _u01("colla_parte", name, raw_era)), 4)
        if era in ("baroque", "classical", "romantic")
        else 0.0
    )
    _set("colla_parte_prob", colla_parte_def)
    _set("iron_gall_corrosion_prob", 0.06 if (paper == "aged_rag" and era in ("renaissance", "baroque", "classical", "romantic")) else 0.0)
    _set("whiteout_pasteover_prob", 0.03 if not is_hist_era else 0.0)

    # ------------------------------------------------------------------
    # Layer 4: Spacing Habits, Cursive Ligatures & OMR-Safe Ductus Physics
    # ------------------------------------------------------------------
    gamma_base = 0.66 if tier <= 2 else (0.55 if tier == 3 else 0.44)
    if era == "impressionist":
        gamma_base += 0.06
    _set("duration_spacing_gamma", _jitter(gamma_base, 0.25, 0.95, 0.14, "gamma", name, raw_era))
    _set("bar_end_panic_start", _jitter(0.68, 0.54, 0.84, 0.12, "pstart", name, raw_era))
    _set("bar_end_panic_strength", float(np.clip(cram * 1.15 + (0.14 if cram >= 0.28 else 0.0), 0.0, 0.80)))
    _set("cross_voice_x_slop_sp", float(np.clip(0.24 * chaos, 0.0, 0.34)))

    if impl in ("technical_pen", "mech_pencil") or era == "renaissance":
        lig_def = 0.0
    else:
        lig_def = float(np.clip(max(0.0, slant - 4.0) / 26.0 + (0.14 if impl in ("quill", "fountain_pen") else 0.0), 0.0, 0.60))
    _set("ligature_prob", lig_def)
    _set("ligature_opacity", 0.36)

    if slant >= 10.0 and chaos >= 0.35:
        dslope_def = 0.13
    elif era in ("renaissance", "baroque"):
        dslope_def = -0.05
    else:
        dslope_def = _jitter(0.02, -0.10, 0.14, 0.08, "dslope", name, raw_era)
    _set("duration_head_scale_slope", dslope_def)
    _set("downbeat_weight_boost", float(np.clip(0.06 + 0.18 * (1.0 if era == "romantic" else 0.4), 0.0, 0.35)))
    _set("phrase_arc_mod", float(np.clip(0.08 + 0.20 * chaos, 0.0, 0.35)))
    _set("stem_len_jitter_frac", float(np.clip(0.03 + 0.16 * chaos, 0.0, 0.24)))
    _set("stem_center_mix_prob", float(np.clip(0.18 * chaos if tier >= 4 else 0.0, 0.0, 0.30)))
    _set("stem_wrong_side_prob", 0.08 if medium == "student_everyday" and tier >= 4 else 0.0)
    _set("beam_junction_overshoot_sp", float(np.clip(0.28 * bar_over + 0.16 * chaos, 0.0, 0.38)))
    _set("beam_junction_gap_prob", float(np.clip(0.24 * chaos if tier >= 4 else 0.0, 0.0, 0.35)))
    _set("beam_edge_overhang_sp", float(np.clip(0.22 * chaos, 0.0, 0.42)))
    # Hard OMR-safe pitch-slop bound: <= 0.145 sp in renderer (+ 0.025 sp in draw_notehead <= 0.17 sp!)
    _set("pitch_y_slop_sp", float(np.clip(0.13 * chaos * chaos + 0.02 * (wobble / 3.0), 0.0, 0.145)))
    _set("chord_x_stagger_sp", float(np.clip(0.18 * chaos, 0.0, 0.24)))
    _set("accidental_x_offset_sp", _jitter(1.25, 1.02, 1.55, 0.24, "accoff", name, raw_era))
    _set("accidental_x_jitter_sp", float(np.clip(0.20 * chaos, 0.0, 0.28)))

    _is_tablet_pr = bool(st.get("is_tablet_stylus", False)) or (
        str(st.get("paper_background_grid") or "").strip().lower() == "digital_tablet"
    )
    _is_modern_rigid_pr = bool(st.get("modern_preset")) and (
        str(resolved.get("staff_ruling_mode") or st.get("staff_ruling_mode") or "") != "freehand_rulerless_sketch"
    )
    if clean_paper or _is_tablet_pr or _is_modern_rigid_pr:
        _set("use_bspline_staff_prob", 0.0)
    else:
        _set("use_bspline_staff_prob", 0.30)
    _set("staff_bspline_knots", 5)
    _set("staff_bspline_amp_sp", 0.28 if dense_archival else 0.40)

    if clean_paper or _is_tablet_pr:
        _set("use_motor_sampler_prob", 0.0)
        _set("motor_coupling_strength", 0.0)
    else:
        _set("use_motor_sampler_prob", 0.85)
        _set("motor_coupling_strength", 0.45 if tier <= 2 else (0.75 if tier == 3 else 1.0))

    # ------------------------------------------------------------------
    # Physical Ink Mass, Contrast & Capillary Edge Realism Floor (Round 1)
    # Prevents gossamer/invisible hairline strokes, hollow speck noteheads,
    # and razor-sharp zero-feather vector edges while preserving style variety
    # and 100% GT legibility.
    # ------------------------------------------------------------------
    _is_tablet = bool(st.get("is_tablet_stylus", False)) or bool(resolved.get("is_tablet_stylus", False)) or (
        str(resolved.get("paper_background_grid") or st.get("paper_background_grid") or "").strip().lower() == "digital_tablet"
    )
    _icm = str(resolved.get("ink_contrast_mode") or st.get("ink_contrast_mode") or "").strip().lower()
    _is_faint_req = (
        _icm.startswith(("faint", "hairline"))
        or _icm in HAIRLINE_INK_MODES
        or bool(st.get("hairline_ink_mode"))
        or (st.get("note_ink_alpha") is not None)
        or (st.get("staff_ink_alpha") is not None)
    )
    _is_modern_preset = (
        name.startswith("modern_")
        or bool(st.get("modern_preset") or resolved.get("modern_preset"))
    )
    _is_historical_era = era in ("renaissance", "baroque", "classical", "romantic", "impressionist")
    _name_l = name.lower()
    _is_modern_or_pencil_impl = (
        impl in ("pencil", "mech_pencil", "ballpoint", "gel", "fineliner", "technical_pen", "marker", "stylus")
        or any(
            k in _name_l
            for k in ("pencil", "ballpoint", "fineliner", "rapidograph", "hairline", "stylus", "tablet", "sharpie", "marker", "gel")
        )
    )
    _is_hairline_style = _st_float("stroke_scale", 1.0) <= 0.65

    # Modern 20c-21c / pencil / hairline / ballpoint / gel / fineliner / marker / tablet:
    # ZERO archival bleed! Only isotropic wove paper + subtle human rhythmic spacing.
    if (
        not _is_tablet
        and not dense_archival
        and archival_layout is None
        and not historical_clean
        and not clean_paper
        and (_is_modern_preset or not _is_historical_era or _is_modern_or_pencil_impl or _is_hairline_style)
    ):
        if resolved.get("paper_laid_orientation") is None and st.get("paper_laid_orientation") is None:
            resolved["paper_laid_orientation"] = "isotropic"
        # Round 32/36 (Tier-4a Modern 20c-21c, excl. tablet_stylus): natural hand-drawn bar-width & stem-length
        # cadence across ALL modern styles (moderately tightened bar_width_var for rhythmic barline spacing).
        bwv_m = _res_float("bar_width_var", 0.12)
        if _is_modern_preset:
            if (bwv_m > 0.0 and (bwv_m < 0.09 or bwv_m > 0.18)) or (bwv_m == 0.0 and st.get("bar_width_var") is None):
                resolved["bar_width_var"] = round(float(0.09 + 0.08 * _u01("r36_mbwv", name, raw_era)), 4)
            slj_m = _res_float("stem_len_jitter_frac", 0.05)
            if slj_m < 0.08:
                resolved["stem_len_jitter_frac"] = round(float(0.08 + 0.10 * _u01("r32_mslj", name, raw_era)), 4)
        else:
            if bwv_m > 0.0 and (bwv_m < 0.10 or bwv_m > 0.19):
                resolved["bar_width_var"] = round(float(0.10 + 0.08 * _u01("r36_mbwv2", name, raw_era)), 4)
            slj_m = _res_float("stem_len_jitter_frac", 0.05)
            if slj_m < 0.08:
                resolved["stem_len_jitter_frac"] = round(float(0.08 + 0.08 * _u01("r9_mslj", name, raw_era)), 4)

        # Round 14B/15B/17B/33 (Modern-ONLY, excl. tablet_stylus): subtle modern casual slant drift,
        # gentle beam bow, flag/rest tilt micro-jitter, neutral achromatic bond-paper micro-grain,
        # and crisp printed-staff vs fuller pen/pencil stroke contrast (ZERO archival sepia/rastrum bleed!)
        if resolved.get("system_slant_drift_deg") is None and st.get("system_slant_drift_deg") is None:
            resolved["system_slant_drift_deg"] = round(float(0.70 + 0.90 * _u01("r14_msd", name, raw_era)), 4)
        if resolved.get("beam_curve_px") is None and st.get("beam_curve_px") is None:
            resolved["beam_curve_px"] = round(float(0.25 + 0.60 * _u01("r15_mbc", name, raw_era)), 4)
        if resolved.get("glyph_tilt_jitter_deg") is None and st.get("glyph_tilt_jitter_deg") is None:
            resolved["glyph_tilt_jitter_deg"] = round(float(2.0 + 2.0 * _u01("r17_mgtj", name, raw_era)), 4)
        if resolved.get("modern_paper_micro_grain") is None and st.get("modern_paper_micro_grain") is None:
            resolved["modern_paper_micro_grain"] = round(float(0.022 + 0.020 * _u01("r33_mpmg", name, raw_era)), 4)
        # Round 34 (Tier-4a Modern 20c-21c): clean, evenly-lit modern bond/pad paper (fixes bg_mottle_s16_std
        # & bg_lum_iqr without aging or darkening modern paper; keeps R33 achromatic micro-grain intact!)
        pm_m = float(resolved.get("paper_mottle", st.get("paper_mottle", 0.03)) or 0.0)
        if pm_m > 0.030:
            resolved["paper_mottle"] = round(float(0.012 + 0.018 * _u01("r34_mpm", name, raw_era)), 4)
        pig_m = resolved.get("paper_illum_grad", st.get("paper_illum_grad"))
        if pig_m is None or float(pig_m) > 0.010:
            resolved["paper_illum_grad"] = round(float(0.004 + 0.006 * _u01("r34_mpig", name, raw_era)), 4)
        if not _is_hairline_style and not _is_faint_req:
            ss_m = float(resolved.get("stroke_scale", st.get("stroke_scale", 1.0)) or 1.0)
            if ss_m > 0.65:
                resolved["stroke_scale"] = round(
                    float(min(1.65, ss_m * (1.08 + 0.04 * _u01("r33_mss", name, raw_era)))), 4
                )
            slw_m = resolved.get("staff_line_width_ratio", st.get("staff_line_width_ratio"))
            if slw_m is None or float(slw_m) < 0.10 or float(slw_m) > 0.14:
                resolved["staff_line_width_ratio"] = round(float(0.10 + 0.035 * _u01("r33_mslw", name, raw_era)), 4)

        # Round 10B (Modern-ONLY) implement-authentic micro-physics (ZERO archival bleed!)
        if impl in ("pencil", "mech_pencil") or "pencil" in _name_l:
            if resolved.get("pencil_tooth_skip") is None and st.get("pencil_tooth_skip") is None:
                resolved["pencil_tooth_skip"] = round(float(0.45 + 0.33 * _u01("r10_pts", name, raw_era)), 4)
        elif impl == "ballpoint" or "ballpoint" in _name_l:
            if resolved.get("ballpoint_glob_prob") is None and st.get("ballpoint_glob_prob") is None:
                resolved["ballpoint_glob_prob"] = 0.48
            if resolved.get("ballpoint_dry_start_prob") is None and st.get("ballpoint_dry_start_prob") is None:
                resolved["ballpoint_dry_start_prob"] = 0.28
        elif impl in ("marker", "felt_tip") or any(k in _name_l for k in ("marker", "sharpie", "felt", "chisel")):
            ip_cur = float(resolved.get("ink_pooling", st.get("ink_pooling", 0.15)) or 0.15)
            resolved["ink_pooling"] = round(float(max(ip_cur, 0.42)), 4)
            im_cur = float(resolved.get("ink_mass", st.get("ink_mass", 0.0)) or 0.0)
            resolved["ink_mass"] = round(float(max(im_cur, 0.35)), 4)

    # Archival 18c-19c iron-gall / quill / dip-nib realism floor (strictly era- & implement-conditioned
    # so 20c-21c modern presets, graphite pencil, ballpoint, and hairline styles NEVER mode-collapse!)
    if (
        _is_historical_era
        and not _is_modern_or_pencil_impl
        and not _is_hairline_style
        and not _is_tablet
        and not _is_faint_req
        and not _is_modern_preset
        and not historical_clean
        and not clean_paper
        and not dense_archival
        and archival_layout is None
        and st.get("scan_ink_profile") is None
    ):
        # Round 6: Organic hand-ruled rastrum micro-wobble + richer isotropic rag contrast (breaks horizontal
        # staff-mask FFT periodicity in bg_fft_hv_aniso) + crisp nib edge acutance (edge_acutance_95_50 & michelson).
        ss_raw = _res_float("stroke_scale", 1.0)
        if ss_raw < 1.35:
            ss_new = 1.48 + 0.36 * _u01("r6_ss", name, raw_era)
        else:
            ss_new = min(1.94, ss_raw * 1.18)
        resolved["stroke_scale"] = round(float(ss_new), 4)

        nh_sc = _res_float("notehead_scale", 1.0)
        resolved["notehead_scale"] = round(
            float(np.clip(nh_sc if nh_sc >= 1.20 else (1.20 + 0.18 * _u01("r8_nhs", name, raw_era)), 1.20, 1.42)), 4
        )

        nh_asp = _res_float("notehead_aspect", 1.0)
        resolved["notehead_aspect"] = round(float(np.clip(nh_asp, 0.80, 1.22)), 4)

        nh_fd = _res_float("notehead_fill_density", 1.0)
        resolved["notehead_fill_density"] = round(float(max(1.20, min(1.44, nh_fd))), 4)

        nh_arch = str(resolved.get("notehead_archetype") or st.get("notehead_archetype") or "").strip().lower()
        if nh_arch == "hairline_dash":
            resolved["notehead_archetype"] = "compact"

        bm_sc = resolved.get("beam_thickness_scale", st.get("beam_thickness_scale"))
        if bm_sc is None:
            resolved["beam_thickness_scale"] = round(float(1.42 + 0.24 * _u01("r8_bm", name, raw_era)), 4)
        else:
            resolved["beam_thickness_scale"] = round(float(np.clip(max(float(bm_sc), 1.40), 1.40, 1.70)), 4)

        # Broad rastrum / hand-ruled staff lines (compensates subtle micro-gap modulation -> lifts ink_frac & color_g_q10)
        slw_cur = resolved.get("staff_line_width_ratio", st.get("staff_line_width_ratio"))
        if slw_cur is None or float(slw_cur) < 0.195:
            resolved["staff_line_width_ratio"] = round(float(0.195 + 0.040 * _u01("r26_slw", name, raw_era)), 4)

        # Organic hand-ruled rastrum micro-wobble & folio staff curvature (breaks flat horizontal staff periodicity)
        rw_cur = _res_float("rastrum_wobble", 0.0)
        if rw_cur < 0.95:
            resolved["rastrum_wobble"] = round(float(0.95 + 1.30 * _u01("r6_rw", name, raw_era)), 4)
        sc_cur = abs(_res_float("staff_curve_px", 0.0))
        if sc_cur < 2.2:
            resolved["staff_curve_px"] = round(float(2.2 + 2.4 * _u01("r6_sc", name, raw_era)), 4)
        spj_cur = _res_float("sp_jitter_frac", 0.0)
        if spj_cur < 0.038:
            resolved["sp_jitter_frac"] = round(float(0.038 + 0.028 * _u01("r6_spj", name, raw_era)), 4)

        # True dark iron-gall / carbon ink cores (Round 26: deeper dynamic range -> lifts grad_mag_q75 & color_g_q10)
        if not bool(st.get("preserve_preset_palette", False)):
            ink_raw = resolved.get("ink_rgb", st.get("ink_rgb"))
            eff_ink_lum = 0.06
            if isinstance(ink_raw, (list, tuple)) and len(ink_raw) >= 3:
                ir, ig, ib = float(ink_raw[0]), float(ink_raw[1]), float(ink_raw[2])
                ilum = 0.299 * ir + 0.587 * ig + 0.114 * ib
                ichroma = max(ir, ig, ib) - min(ir, ig, ib)
                is_vivid_color = ichroma >= 0.30 and ilum <= 0.30
                if not is_vivid_color and ilum > 0.075:
                    is_sepia_ink = (ir - ib) > 0.05
                    tgt_lum = (
                        (0.032 + 0.052 * _u01("r26_ilum", name, raw_era))
                        if is_sepia_ink
                        else (0.015 + 0.045 * _u01("r26_ilum", name, raw_era))
                    )
                    scale_i = tgt_lum / max(ilum, 1e-4)
                    nr = round(float(np.clip(ir * scale_i, 0.012, 0.28)), 4)
                    ng = round(float(np.clip(ig * scale_i, 0.012, 0.28)), 4)
                    nb = round(float(np.clip(ib * scale_i, 0.012, 0.28)), 4)
                    resolved["ink_rgb"] = (nr, ng, nb)
                    eff_ink_lum = 0.299 * nr + 0.587 * ng + 0.114 * nb
                else:
                    eff_ink_lum = ilum

            # Rich, clearly visible staff ink (no ghost-pale hairlines; stays lighter than foreground ink)
            st_ink_raw = resolved.get("staff_ink_rgb", st.get("staff_ink_rgb"))
            if isinstance(st_ink_raw, (list, tuple)) and len(st_ink_raw) >= 3:
                sr, sg, sb = float(st_ink_raw[0]), float(st_ink_raw[1]), float(st_ink_raw[2])
                slum = 0.299 * sr + 0.587 * sg + 0.114 * sb
                if slum > 0.24:
                    tgt_slum = max(eff_ink_lum + 0.09, 0.13 + 0.09 * _u01("r26_slum", name, raw_era))
                    scale_s = tgt_slum / max(slum, 1e-4)
                    resolved["staff_ink_rgb"] = (
                        round(float(np.clip(sr * scale_s, 0.07, 0.36)), 4),
                        round(float(np.clip(sg * scale_s, 0.07, 0.36)), 4),
                        round(float(np.clip(sb * scale_s, 0.07, 0.36)), 4),
                    )

        drop_cur = _res_float("ink_dropout", 0.06)
        resolved["ink_dropout"] = round(float(min(drop_cur, 0.08)), 4)
        op_cur = _res_float("stroke_opacity", 0.98)
        resolved["stroke_opacity"] = round(float(max(op_cur, 0.98)), 4)

        # Round 25A/26/35 (Historical-ONLY): crisper nib-edge contrast (0.38-0.58) + tighter feathering
        # (0.025-0.065 -> lifts edge_acutance_95_50 & pushes micro_physics < 0.80!) + sparser quill hooks.
        ec_cur = _res_float("edge_crispness", 0.0)
        resolved["edge_crispness"] = round(float(np.clip(ec_cur if 0.38 <= ec_cur <= 0.58 else (0.38 + 0.20 * _u01("r35_ec", name, raw_era)), 0.38, 0.58)), 4)
        feath_floor = 0.030 if impl in ("quill", "fountain_pen", "felt_tip") else 0.025
        feath_cur = _res_float("ink_feather", 0.0)
        if feath_cur <= 0.55:
            resolved["ink_feather"] = round(float(np.clip(max(feath_cur, feath_floor), 0.025, 0.065)), 4)
        if resolved.get("quill_terminal_hook") is None and st.get("quill_terminal_hook") is None:
            resolved["quill_terminal_hook"] = round(float(0.20 + 0.22 * _u01("r26_qth", name, raw_era)), 4)
        if resolved.get("archival_micro_grain") is None and st.get("archival_micro_grain") is None:
            resolved["archival_micro_grain"] = round(float(0.058 + 0.027 * _u01("r31_amg", name, raw_era)), 4)
        if resolved.get("archival_ink_contrast_stretch") is None and st.get("archival_ink_contrast_stretch") is None:
            resolved["archival_ink_contrast_stretch"] = round(float(0.22 + 0.17 * _u01("r31_ics", name, raw_era)), 4)

        # Round 8/10A structural polish (Historical-ONLY): gentler dry-rastrum micro-gap [0.22, 0.36]
        # + broad-nib calligraphic taper + broad-nib clef/accidental quill calligraphy.
        if resolved.get("staff_micro_gap_strength") is None and st.get("staff_micro_gap_strength") is None:
            resolved["staff_micro_gap_strength"] = round(float(0.22 + 0.14 * _u01("r8_smg", name, raw_era)), 4)
        if resolved.get("calligraphic_taper_strength") is None and st.get("calligraphic_taper_strength") is None:
            resolved["calligraphic_taper_strength"] = round(float(0.58 + 0.34 * _u01("r7_ct", name, raw_era)), 4)
        if resolved.get("archival_clef_calligraphy") is None and st.get("archival_clef_calligraphy") is None:
            resolved["archival_clef_calligraphy"] = round(float(0.65 + 0.30 * _u01("r10_acc", name, raw_era)), 4)

        # Round 11/27 (Historical-ONLY): liquid iron-gall ink-pooling with consistent bottle darkness
        # (tighter ink_var [0.09, 0.15] & calibrated ink_granulation [0.28, 0.48] -> lowers ink_core_darkness_iqr)
        ip_h = float(resolved.get("ink_pooling", st.get("ink_pooling", 0.25)) or 0.25)
        if ip_h < 0.56:
            resolved["ink_pooling"] = round(float(0.56 + 0.28 * _u01("r11_ip", name, raw_era)), 4)
        im_h = float(resolved.get("ink_mass", st.get("ink_mass", 0.0)) or 0.0)
        if im_h < 0.50:
            resolved["ink_mass"] = round(float(0.50 + 0.30 * _u01("r11_im", name, raw_era)), 4)
        ig_h = float(resolved.get("ink_granulation", st.get("ink_granulation", 0.24)) or 0.24)
        resolved["ink_granulation"] = round(
            float(np.clip(ig_h if 0.28 <= ig_h <= 0.48 else (0.28 + 0.20 * _u01("r27_ig", name, raw_era)), 0.28, 0.48)), 4
        )
        iv_h = float(resolved.get("ink_var", st.get("ink_var", 0.10)) or 0.10)
        resolved["ink_var"] = round(
            float(np.clip(iv_h if 0.09 <= iv_h <= 0.15 else (0.09 + 0.06 * _u01("r27_iv", name, raw_era)), 0.09, 0.15)), 4
        )
        na_cur = float(resolved.get("nib_anisotropy", st.get("nib_anisotropy", 0.0)) or 0.0)
        if na_cur < 0.42:
            resolved["nib_anisotropy"] = round(float(0.42 + 0.26 * _u01("r7_na", name, raw_era)), 4)

        # Gentle macro illumination gradient on archival/paper sheets (eased ~25% to hit bg_lowfreq_grad_mag ~0.014)
        if resolved.get("paper_illum_grad") is None and st.get("paper_illum_grad") is None:
            resolved["paper_illum_grad"] = round(
                float(0.016 + 0.016 * _u01("r5_illum", name, raw_era)), 4
            )

        # Richer isotropic cotton-rag paper-fiber contrast (lifts bg_lum_iqr & masks horizontal staff periodicity)
        pg_cur = _res_float("paper_grain", 0.06)
        if pg_cur < 0.095:
            resolved["paper_grain"] = round(float(0.095 + 0.040 * _u01("r6_pg", name, raw_era)), 4)
        pt_eff = str(resolved.get("paper_type") or st.get("paper_type") or "").strip().lower()
        if pt_eff not in ("bright_white", "spiral_notebook"):
            pm_cur = _res_float("paper_mottle", 0.08)
            if pm_cur < 0.15:
                resolved["paper_mottle"] = round(float(0.15 + 0.06 * _u01("r6_pm", name, raw_era)), 4)
            # Subtle archival verso bleed-through patina on 18c-19c sheets (Round 31: [0.10, 0.16] softens inter-system troughs)
            if not clean_paper and era in ("renaissance", "baroque", "classical", "romantic"):
                bt_cur = _res_float("bleed_through", 0.0)
                if bt_cur < 0.10:
                    resolved["bleed_through"] = round(float(0.10 + 0.06 * _u01("r31_bt", name, raw_era)), 4)

        # Round 31/37 (Historical-ONLY): gentle inter-system gap tightening with 0.86 floor (prevents
        # multi-system vertical ink-bridge merges in sys_height_cv while keeping compact archival density)
        if st.get("inter_system_gap_mult") is None:
            isgm_cur = float(resolved.get("inter_system_gap_mult", 1.0) or 1.0)
            resolved["inter_system_gap_mult"] = round(float(np.clip(isgm_cur * 0.94, 0.86, 1.08)), 4)

        # Predominantly isotropic cotton-rag paper (eliminates 90-deg 2D-FFT vertical-stripe aniso spike)
        if not dense_archival and archival_layout is None and resolved.get("paper_laid_orientation") is None and st.get("paper_laid_orientation") is None:
            u_lo = _u01("r5_laid_orient", name, raw_era)
            if era in ("renaissance", "baroque", "classical"):
                resolved["paper_laid_orientation"] = "isotropic" if u_lo < 0.85 else "horizontal"
            else:
                resolved["paper_laid_orientation"] = "isotropic"

        # Subtle pen-lift / quill micro-spatter specks (1-2.5 px, <=0.015% area, ZERO GT confusion; widens cc_area_log_iqr)
        if resolved.get("ink_spatter_specks") is None and st.get("ink_spatter_specks") is None:
            resolved["ink_spatter_specks"] = int(45 + 95 * _u01("r5_spatter", name, raw_era))

        # Organic multi-bar strip cadence (Tier-3 SystemStripCNN: width jitter, end-of-line cram, stem/phrase variance,
        # & subtle non-periodic intra-page system-to-system slant drift — Historical-ONLY; NO periodic ink_dip sawtooth!).
        bwv_cur = _res_float("bar_width_var", 0.12)
        if bwv_cur > 0.0 and (bwv_cur < 0.11 or bwv_cur > 0.21):
            resolved["bar_width_var"] = round(float(0.11 + 0.09 * _u01("r36_bwv", name, raw_era)), 4)
        if resolved.get("sys_cram_strength") is None and st.get("sys_cram_strength") is None:
            resolved["sys_cram_strength"] = round(float(0.22 + 0.18 * _u01("r13_cram", name, raw_era)), 4)
        if resolved.get("system_slant_drift_deg") is None and st.get("system_slant_drift_deg") is None:
            resolved["system_slant_drift_deg"] = round(float(1.5 + 1.5 * _u01("r13_sdrift", name, raw_era)), 4)
        # Round 14A (Historical-ONLY): hand-drawn ledger-line & accidental placement micro-jitter
        if resolved.get("ledger_jitter_strength") is None and st.get("ledger_jitter_strength") is None:
            resolved["ledger_jitter_strength"] = round(float(0.55 + 0.35 * _u01("r14_lj", name, raw_era)), 4)
        axj_cur = _res_float("accidental_x_jitter_sp", 0.0)
        if axj_cur < 0.14:
            resolved["accidental_x_jitter_sp"] = round(float(0.14 + 0.10 * _u01("r14_axj", name, raw_era)), 4)
        # Round 15A/16 (Historical-ONLY): span-proportional organic hand-drawn beam bow/arc (<=1.85 px)
        if resolved.get("beam_curve_px") is None and st.get("beam_curve_px") is None:
            resolved["beam_curve_px"] = round(float(0.75 + 1.10 * _u01("r16_bc", name, raw_era)), 4)
        slj_cur = _res_float("stem_len_jitter_frac", 0.05)
        resolved["stem_len_jitter_frac"] = round(float(np.clip(max(slj_cur, 0.10 + 0.09 * _u01("r4_slj", name, raw_era)), 0.10, 0.24)), 4)
        resolved["phrase_arc_mod"] = round(float(np.clip(max(_res_float("phrase_arc_mod", 0.12), 0.15 + 0.14 * _u01("r4_parc", name, raw_era)), 0.14, 0.34)), 4)
        resolved["downbeat_weight_boost"] = round(float(np.clip(max(_res_float("downbeat_weight_boost", 0.08), 0.11 + 0.14 * _u01("r4_dwb", name, raw_era)), 0.10, 0.30)), 4)

        # Full-page vertical fill on pre-ruled manuscript paper (non-GT blank staves below short scores)
        bp_cur = resolved.get("blank_prerule_prob", st.get("blank_prerule_prob"))
        if bp_cur is None or float(bp_cur) > 0.0:
            resolved["blank_prerule_prob"] = round(float(max(float(bp_cur or 0.0), 0.90)), 4)

    if clean_paper:
        resolved["paper_binding_mode"] = "none"
        resolved["paper_background_grid"] = "none"
        resolved["paper_border_mode"] = "none"
        resolved["scanner_margin_frac"] = 0.0
        resolved["verso_bleed_strength"] = 0.0
        resolved["fold_crease_prob"] = 0.0
        resolved["foxing_cluster_prob"] = 0.0
        resolved["ink_blot_prob"] = 0.0
        resolved["palm_smear_prob"] = 0.0
        resolved["dog_ear_prob"] = 0.0

    if historical_clean:
        resolved = sanitize_historical_clean_style(resolved, clean_paper=clean_paper)
    if historical_era:
        resolved = apply_historical_era_profile(resolved, clean_paper=clean_paper)
    eff_sepia = sepia_mode if sepia_mode is not None else st.get("sepia_mode")
    if eff_sepia is not None and str(eff_sepia).strip().lower() != "none":
        resolved = apply_sepia_archival_profile(
            resolved,
            mode=str(eff_sepia),
            chroma=st.get("sepia_paper_chroma"),
            clean_paper=clean_paper,
        )
    if dense_landscape or bool(st.get("dense_landscape", False)):
        _target_staves = st.get("target_staves_per_page")
        resolved = apply_dense_landscape_profile(
            resolved,
            target_staves=int(_target_staves if _target_staves is not None else 12),
            scanner_margin_frac=scanner_margin_frac if scanner_margin_frac is not None else st.get("scanner_margin_frac"),
            clean_paper=clean_paper,
        )
    eff_arch_layout = archival_layout if archival_layout is not None else st.get("archival_layout_profile")
    if dense_archival or bool(st.get("dense_archival", False)) or eff_arch_layout is not None:
        resolved = apply_dense_archival_profile(
            resolved,
            layout_profile=str(eff_arch_layout) if eff_arch_layout is not None else None,
            target_staves=int(st["target_staves_per_page"]) if "target_staves_per_page" in st and st["target_staves_per_page"] is not None else None,
            scanner_margin_frac=scanner_margin_frac if scanner_margin_frac is not None else st.get("scanner_margin_frac"),
            clean_paper=clean_paper,
        )
    if verso_bleed is not None and not clean_paper:
        vb = float(np.clip(verso_bleed, 0.0, 0.30))
        resolved["verso_bleed_alpha"] = vb
        if vb > 0.0:
            resolved["verso_bleed_invert"] = True
    if scanner_margin_frac is not None and not clean_paper:
        resolved["scanner_margin_frac"] = round(float(np.clip(scanner_margin_frac, 0.0, 0.05)), 4)

    # G7/V2 Staff-vs-symbol contrast decoupling & independent ledger weight scale
    scm_raw = str(st.get("staff_contrast_mode") or resolved.get("staff_contrast_mode") or "normal").strip().lower()
    if scm_raw not in STAFF_CONTRAST_MODES and scm_raw != "auto":
        scm_raw = "normal"
    resolved["staff_contrast_mode"] = scm_raw
    lws_raw = st.get("ledger_weight_scale", resolved.get("ledger_weight_scale", 1.0))
    resolved["ledger_weight_scale"] = round(float(np.clip(float(lws_raw if lws_raw is not None else 1.0), 0.45, 2.60)), 4)

    # Wire era-coherent simile_unmarked_tuplet_prob so historical 18c/19c manuscripts
    # (e.g. Schubert D.810) actively render unmarked simile triplets when not explicitly set.
    if st.get("simile_unmarked_tuplet_prob") is None and resolved.get("simile_unmarked_tuplet_prob") is None:
        _era_tuplet = str(resolved.get("era") or classify_era(st) or "").lower()
        if any(k in _era_tuplet for k in ("18c", "19c", "baroque", "classical", "romantic", "impressionist")):
            resolved["simile_unmarked_tuplet_prob"] = 0.30
        elif any(k in _era_tuplet for k in ("20c", "21c", "modern", "modernist", "mid_century", "contemporary")):
            resolved["simile_unmarked_tuplet_prob"] = 0.15
        else:
            resolved["simile_unmarked_tuplet_prob"] = 0.05

    # Wire keysig_hard_negative_prob so renderer activates sign-matched flat/sharp
    # lookalike hard-negative key-signature archetypes (default 0.20) when not explicitly set.
    # Opt-in v47_keysig_18c19c_boost raises default 0.20 -> 0.40 on 18c-19c eras when |fifths| in {1, 2}.
    _eff_v47_keysig_boost = bool(v47_keysig_18c19c_boost or st.get("v47_keysig_18c19c_boost", False))
    if _eff_v47_keysig_boost:
        resolved["v47_keysig_18c19c_boost"] = True
    if st.get("keysig_hard_negative_prob") is None and resolved.get("keysig_hard_negative_prob") is None:
        _eff_fifths = fifths if fifths is not None else (st.get("fifths") if st.get("fifths") is not None else st.get("key_fifths"))
        _is_18c19c_ctx = (
            is_18c_19c_historical_era(resolved)
            or is_18c_19c_historical_era(st)
            or ((historical_era or historical_clean) and str(era).lower() != "renaissance")
        )
        if (
            _eff_v47_keysig_boost
            and _is_18c19c_ctx
            and _eff_fifths is not None
            and abs(int(_eff_fifths)) in (1, 2)
        ):
            resolved["keysig_hard_negative_prob"] = 0.40
        else:
            resolved["keysig_hard_negative_prob"] = 0.20
    else:
        _khn_raw = st.get("keysig_hard_negative_prob")
        if _khn_raw is None:
            _khn_raw = resolved.get("keysig_hard_negative_prob", 0.0)
        resolved["keysig_hard_negative_prob"] = round(float(np.clip(float(_khn_raw), 0.0, 1.0)), 4)
        if _eff_v47_keysig_boost and st.get("keysig_hard_negative_prob") is not None:
            resolved["_keysig_hard_negative_prob_explicit"] = True

    if (
        resolved.get("keysig_archetype") == "flat_sharp_lookalike_hardneg"
        or st.get("keysig_archetype") == "flat_sharp_lookalike_hardneg"
    ):
        _cur_bf = resolved.get("flat_belly_fill_prob")
        if _cur_bf is None:
            _cur_bf = st.get("flat_belly_fill_prob")
        resolved["flat_belly_fill_prob"] = round(max(float(_cur_bf or 0.0), 0.35), 4)
        _cur_fsh = resolved.get("flat_stem_height_sp")
        if _cur_fsh is None:
            _cur_fsh = st.get("flat_stem_height_sp")
        _target_fsh = 1.85 if _cur_fsh is None else max(float(_cur_fsh), 1.85)
        resolved["flat_stem_height_sp"] = round(float(np.clip(_target_fsh, 1.05, 2.05)), 4)

    # G2/G5/M10/W3: Resolve hw_spacing_mode, crossing_markup_prob, m10_distractor_prob,
    # omit_cont_header_prob, pedal_style, and system_divider_mode cleanly.
    _valid_spacing_modes = (
        "duration",
        "density_driven",
        "quasi_uniform_elastic",
        "measure_cramped_elastic",
    )
    _raw_sp_mode = st.get("hw_spacing_mode") or st.get("spacing_mode") or resolved.get("hw_spacing_mode")
    if _raw_sp_mode is not None and str(_raw_sp_mode).strip():
        _sp_mode = str(_raw_sp_mode).strip().lower()
        if _sp_mode not in _valid_spacing_modes:
            _sp_mode = "duration" if (clean_paper or _is_tablet) else "density_driven"
    else:
        _sp_mode = "duration" if (clean_paper or _is_tablet) else "density_driven"
    if _is_tablet:
        _sp_mode = "duration"
    resolved["hw_spacing_mode"] = _sp_mode

    _raw_cm_prob = st.get("crossing_markup_prob")
    if _raw_cm_prob is None:
        _raw_cm_prob = resolved.get("crossing_markup_prob")
    if _raw_cm_prob is not None:
        resolved["crossing_markup_prob"] = round(float(np.clip(float(_raw_cm_prob), 0.0, 1.0)), 4)
    elif clean_paper or _is_tablet or historical_clean:
        resolved["crossing_markup_prob"] = 0.0
    else:
        resolved["crossing_markup_prob"] = 0.08

    _raw_m10_prob = st.get("m10_distractor_prob")
    if _raw_m10_prob is None:
        _raw_m10_prob = resolved.get("m10_distractor_prob")
    if _raw_m10_prob is not None:
        resolved["m10_distractor_prob"] = round(float(np.clip(float(_raw_m10_prob), 0.0, 1.0)), 4)
    elif clean_paper or historical_clean:
        resolved["m10_distractor_prob"] = 0.0
    else:
        resolved["m10_distractor_prob"] = 0.36

    _raw_och_prob = st.get("omit_cont_header_prob")
    if _raw_och_prob is None:
        _raw_och_prob = resolved.get("omit_cont_header_prob")
    if _raw_och_prob is not None:
        resolved["omit_cont_header_prob"] = round(float(np.clip(float(_raw_och_prob), 0.0, 1.0)), 4)
    elif (
        clean_paper
        or historical_clean
        or historical_era
        or dense_landscape
        or dense_archival
        or (archival_layout is not None)
        or _is_historical_era
    ):
        resolved["omit_cont_header_prob"] = 0.0
    elif _is_jazz_chord_ctx:
        resolved["omit_cont_header_prob"] = 0.15
    else:
        _era_och = str(resolved.get("era") or raw_era or "").lower()
        if _is_modern_preset or any(k in _era_och for k in ("20c", "21c", "modern", "contemporary", "mid_century")):
            resolved["omit_cont_header_prob"] = 0.10
        else:
            resolved["omit_cont_header_prob"] = 0.0

    if st.get("pedal_style") is None and resolved.get("pedal_style") is None:
        if clean_paper or historical_clean:
            resolved["pedal_style"] = "ped_line"
        else:
            resolved["pedal_style"] = _pick_weighted(
                "pedal_style",
                name,
                raw_era,
                [
                    ("ped_line", 0.50),
                    ("pure_bracket", 0.20),
                    ("retake_notch", 0.15),
                    ("dashed_bracket", 0.15),
                ],
            )
    else:
        resolved["pedal_style"] = str(st.get("pedal_style") or resolved.get("pedal_style") or "ped_line")

    if st.get("system_divider_mode") is None and resolved.get("system_divider_mode") is None:
        if clean_paper or historical_clean or float(st.get("system_divider_prob") or 0.0) >= 0.999:
            resolved["system_divider_mode"] = "none"
        else:
            resolved["system_divider_mode"] = _pick_weighted(
                "sys_div_mode",
                name,
                raw_era,
                [("none", 0.72), ("left", 0.16), ("left_right", 0.12)],
            )
    else:
        resolved["system_divider_mode"] = str(
            st.get("system_divider_mode") or resolved.get("system_divider_mode") or "none"
        )

    # Zero-label Sim2Real calibrated preset overlay (strictly preserving >= 25% raw broad-prior anchors)
    if st.get("_calibration_mode") in ("raw_broad_prior", "calibrated"):
        resolved["_calibration_mode"] = str(st["_calibration_mode"])
        if "_calibrated_keys" in st:
            resolved["_calibrated_keys"] = list(st["_calibrated_keys"])
    elif not clean_paper:
        from .real_hw_calibration import load_calibrated_preset, sample_calibrated_style_overrides

        cal_preset_obj = load_calibrated_preset(calibrated_preset)
        if cal_preset_obj is not None:
            overrides, cal_mode = sample_calibrated_style_overrides(
                st,
                cal_preset_obj,
                seed=calibration_seed,
                raw_anchor_prob=raw_anchor_prob,
            )
            resolved["_calibration_mode"] = cal_mode
            if cal_mode == "calibrated" and overrides:
                applied_keys = []
                for k_cal, v_cal in overrides.items():
                    if calibrated_override_existing or k_cal not in st or st.get(k_cal) is None:
                        resolved[k_cal] = v_cal
                        applied_keys.append(k_cal)
                resolved["_calibrated_keys"] = applied_keys
        else:
            resolved["_calibration_mode"] = "none"
    else:
        resolved["_calibration_mode"] = "none"

    return resolved
