"""Generic ML dataset export & in-memory rendering utilities for `hw-score-sim`.

Provides:
- `RenderSample`: in-memory PIL image + schema-versioned GT metadata + per-system MusicXML slices.
- `render_sample(...)`: renders named styles or custom/sampled style dicts without mutating
  global `SCRIBE_STYLES`, releasing float render buffers before returning.
- `to_coco_annotations(...)` & `to_yolo_labels(...)`: pure-Python COCO & YOLO converters.
- `export_dataset_sample(...)`: atomic `*.tmp` + `os.replace` disk writer.
- `HandwrittenScoreDataset` & `to_hf_generator(...)`: lazy-`torch` PyTorch Dataset and
  HuggingFace `datasets.Dataset.from_generator` adapter.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from PIL import Image

from . import (
    expressive_glyphs,
    glyph_variants,
    manuscript_marks,
    renderer,
    ribbon_ductus,
    structural_glyphs,
    styles,
)
from .manuscript_marks import (
    PROSE_LAYOUT_CLASSES,
    _EXCLUDED_NON_PROSE_TAGS,
    _PROSE_LAYOUT_TAG_MAP,
    map_prose_layout_class,
)
from .musescore_compat import (
    ParsedScore,
    apply_v47_mrep_positions,
    export_score_to_musicxml,
    parse_score,
)

SCHEMA_VERSION: str = "1.0"

CANONICAL_ROW_FIELDS: Tuple[str, ...] = (
    "image",
    "bekerns",
    "layer_mask",
    "domain",
    "license",
    "source_id",
    "xml_ref",
    "generator",
    "capture",
    "era",
    "style",
    "purpose",
    "tier",
    "orientation",
    "hw_meta",
    "var10",
    "micro_v6",
)

HW_META_SUBERAS: Tuple[str, ...] = (
    "historical_le18c",
    "historical_19c",
    "early_20c_1900_1959",
    "contemporary_1960_2026",
)


def _nfc(val: Any) -> str:
    """Normalize string value to Unicode NFC (VARIANCE.md v4 §1.4)."""
    return unicodedata.normalize("NFC", str(val))


def _nfc_deep(obj: Any) -> Any:
    """Recursively normalize all strings inside dicts/lists/tuples to Unicode NFC."""
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, dict):
        return {unicodedata.normalize("NFC", str(k)): _nfc_deep(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nfc_deep(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_nfc_deep(v) for v in obj)
    return obj


def _infer_paper_tone(meta: Dict[str, Any], st: Dict[str, Any], substrate: str) -> str:
    explicit = st.get("paper_tone") or meta.get("paper_tone")
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    sepia = str(meta.get("sepia_mode") or "").strip().lower()
    if sepia and sepia != "none":
        return sepia
    sub_l = substrate.lower()
    if any(k in sub_l for k in ("eink", "photocopy", "gray", "grey")):
        return "cool_gray"
    rgb = st.get("paper_rgb")
    if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
        try:
            r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
            if max(r, g, b) > 1.5:
                r, g, b = r / 255.0, g / 255.0, b / 255.0
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            warm = r - b
            if lum < 0.35:
                return "dark"
            if lum >= 0.94 and abs(warm) < 0.04:
                return "bright_white"
            if warm >= 0.12:
                return "aged_sepia"
            if warm >= 0.04:
                return "warm_cream"
            return "off_white"
        except (TypeError, ValueError):
            pass
    if any(k in sub_l for k in ("bright_white", "tablet_white", "white")):
        return "bright_white"
    if any(k in sub_l for k in ("dark",)):
        return "dark"
    if any(k in sub_l for k in ("sepia", "aged", "parchment", "rag", "manila", "fox")):
        return "aged_sepia"
    if any(k in sub_l for k in ("cream", "ivory", "buff")):
        return "warm_cream"
    return "unknown"


def _infer_implement(
    meta: Dict[str, Any],
    st: Dict[str, Any],
    preset: str,
    is_tablet: bool,
    era_val: str,
) -> str:
    explicit = st.get("implement") or meta.get("implement")
    if explicit and str(explicit).strip() and str(explicit).strip().lower() != "unknown":
        return str(explicit).strip()
    if is_tablet:
        return "tablet_stylus"
    hint = f"{preset} {st.get('name') or ''} {meta.get('style') or ''} {st.get('description') or ''}".lower()
    if "pencil" in hint or "graphite" in hint or "2b" in hint or "hb" in hint:
        return "pencil_hb"
    if "ballpoint" in hint or "bic" in hint:
        return "ballpoint"
    if "gel" in hint:
        return "gel_pen"
    if "sharpie" in hint or "chisel" in hint or "marker" in hint:
        return "chisel_marker"
    if "fineliner" in hint or "felt" in hint or "jazz" in hint or "copyist" in hint:
        return "fineliner"
    if "fountain" in hint:
        return "fountain_pen"
    if "quill" in hint or "iron_gall" in hint or "iron-gall" in hint or era_val == "<=18c":
        return "quill_or_nib"
    if "dip" in hint or "nib" in hint or era_val == "19c":
        return "dip_nib"
    return "unknown"


def build_hw_meta(
    meta: Dict[str, Any],
    style_dict: Optional[Dict[str, Any]] = None,
    photo_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Build structured `hw_meta` provenance dict (VARIANCE.md v4 §6.2) for every exported row."""
    st = (
        style_dict
        if (isinstance(style_dict, dict) and len(style_dict) > 0)
        else (meta.get("style_metadata") if isinstance(meta.get("style_metadata"), dict) else {})
    )
    preset = str(st.get("modern_preset") or st.get("name") or meta.get("style") or "unknown")
    is_tablet = bool(st.get("is_tablet_stylus", False) or preset == "modern_tablet_stylus")
    substrate = str(
        st.get("substrate")
        or st.get("paper_type")
        or ("tablet_white" if is_tablet else "unknown")
    )
    binding = str(st.get("paper_binding_mode") or st.get("binding") or meta.get("binding") or "none")

    era_val = normalize_canonical_era(meta.get("era") or st.get("era"), st)
    if era_val == "unknown":
        # Check style name/description/tags for archival or historical cues before giving up
        era_hint = f"{preset} {st.get('name') or ''} {st.get('description') or ''} {' '.join(str(t) for t in (st.get('tags') or []))}"
        era_val = normalize_canonical_era(era_hint, st)

    implement = _infer_implement(meta, st, preset, is_tablet, era_val)
    paper_tone = _infer_paper_tone(meta, st, substrate)

    raw_subera = str(st.get("subera") or meta.get("subera") or "").strip()
    raw_era_bucket = str(st.get("era_bucket") or meta.get("era_bucket") or "").strip()
    _subera_alias = {
        "<=18c": "historical_le18c",
        "19c": "historical_19c",
        "early_20c_1900_1959": "early_20c_1900_1959",
        "contemporary_1960_2026": "contemporary_1960_2026",
    }
    if raw_subera in HW_META_SUBERAS:
        subera = raw_subera
    elif raw_subera in _subera_alias:
        subera = _subera_alias[raw_subera]
    elif raw_era_bucket in _subera_alias:
        subera = _subera_alias[raw_era_bucket]
    elif era_val == "<=18c":
        subera = "historical_le18c"
    elif era_val == "19c":
        subera = "historical_19c"
    elif era_val == "20c_21c":
        is_modern_preset = bool(st.get("modern_preset")) or preset.lower().startswith("modern_") or preset.lower() == "jazz_leadsheet"
        blob_20c = (
            f"{preset} {st.get('name') or ''} {st.get('pack') or ''} "
            f"{st.get('era') or ''} {st.get('description') or ''} "
            f"{' '.join(str(t) for t in (st.get('tags') or []))}"
        ).lower()
        is_archival_20c = any(
            k in blob_20c
            for k in (
                "early_20c",
                "1900",
                "1910",
                "1920",
                "1930",
                "1940",
                "1950",
                "archival",
                "vintage",
                "modernist_20c",
                "impressionist",
                "stravinsky",
                "debussy",
                "ravel",
                "bartok",
                "prokofiev",
                "shostakovich",
                "schoenberg",
                "webern",
                "hindemith",
                "poulenc",
                "messiaen",
                "mahler",
                "elgar",
                "holst",
                "puccini",
                "strauss",
                "tin_pan_alley",
            )
        )
        if is_tablet or is_modern_preset:
            subera = "contemporary_1960_2026"
        elif is_archival_20c:
            subera = "early_20c_1900_1959"
        else:
            subera = "contemporary_1960_2026"
    else:
        blob_unk = f"{preset} {st.get('name') or ''} {st.get('pack') or ''} {st.get('description') or ''}".lower()
        if (
            bool(meta.get("historical_era", False))
            or bool(meta.get("historical_clean", False))
            or implement in ("quill_or_nib", "dip_nib")
            or paper_tone == "aged_sepia"
            or substrate in ("aged_rag", "parchment")
        ):
            subera = "historical_19c"
        elif substrate == "aged_manila" or any(k in blob_unk for k in ("early_20c", "archival", "vintage")):
            subera = "early_20c_1900_1959"
        else:
            subera = "contemporary_1960_2026"

    era_bucket = {
        "historical_le18c": "<=18c",
        "historical_19c": "19c",
        "early_20c_1900_1959": "early_20c_1900_1959",
        "contemporary_1960_2026": "contemporary_1960_2026",
    }.get(subera, "unknown")

    marks = meta.get("manuscript_marks") or []
    has_rehearsal_marks = bool(
        any(isinstance(m, dict) and m.get("layer") == "rehearsal_graphics" for m in marks)
        or float(st.get("rehearsal_graphics_density", 0.0) or 0.0) > 0.0
    )

    nib_raw = st.get("nib_width_px")
    if nib_raw is not None:
        nib_width_px = round(float(nib_raw), 2)
    else:
        nib_width_px = round(float(st.get("stroke_scale", 1.0) or 1.0) * 2.0, 2)

    slant_deg = round(float(st.get("slant_deg", 0.0) or 0.0), 2)
    scribe_id = str(st.get("scribe_id") or st.get("name") or meta.get("style") or preset or "unknown")

    l3_counts = meta.get("layer3_counts") if isinstance(meta.get("layer3_counts"), dict) else {}
    has_harm = bool(
        meta.get("has_harm", False)
        or int(l3_counts.get("harmonies", 0) or 0) > 0
        or int(l3_counts.get("harmony", 0) or 0) > 0
        or str(meta.get("purpose") or "") == "lead_sheet"
    )
    has_chord_frame = bool(
        meta.get("has_chord_frame", False)
        or int(l3_counts.get("chord_frames", 0) or 0) > 0
        or int(l3_counts.get("frames", 0) or 0) > 0
    )
    has_verso_bleed = bool(
        float(meta.get("verso_bleed_alpha") or 0.0) > 0.0
        or float(st.get("bleed_through", 0.0) or 0.0) > 0.0
    )
    font_family = str(
        st.get("font_family")
        or meta.get("l3_script_style")
        or st.get("l3_script_style")
        or "handwritten"
    )
    eff_photo_profile = (
        str(photo_profile)
        if photo_profile is not None
        else (str(meta.get("photo_profile")) if meta.get("photo_profile") else "none")
    )

    return _nfc_deep(
        {
            # 12 VARIANCE.md v4 §6.2 canonical keys
            "era_bucket": era_bucket,
            "substrate": substrate,
            "paper_tone": paper_tone,
            "binding": binding,
            "implement": implement,
            "nib_width_px": nib_width_px,
            "slant_deg": slant_deg,
            "scribe_id": scribe_id,
            "has_harm": has_harm,
            "is_tablet_stylus": is_tablet,
            "font_family": font_family,
            "photo_profile": eff_photo_profile,
            # Additional structural provenance flags
            "has_verso_bleed": has_verso_bleed,
            "has_chord_frame": has_chord_frame,
            # Backwards-compatibility keys
            "subera": subera,
            "preset": preset,
            "has_rehearsal_marks": has_rehearsal_marks,
        }
    )


def build_spatial_v6(
    meta: Dict[str, Any],
    style_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v6.4 `spatial_v6` dict (G2+G3)."""
    st = (
        style_dict
        if (isinstance(style_dict, dict) and len(style_dict) > 0)
        else (meta.get("style_metadata") if isinstance(meta.get("style_metadata"), dict) else {})
    )
    raw = meta.get("spatial_v6") if isinstance(meta.get("spatial_v6"), dict) else {}
    min_gap = float(raw.get("min_onset_gap_sp", 1.5))
    inversions = int(raw.get("onset_inversions", 0))
    gamma = float(raw.get("gamma", st.get("duration_spacing_gamma", 0.60) or 0.60))
    bar_w_cv = float(raw.get("bar_w_cv", 0.0))
    spearman = float(raw.get("spearman_dx_dt", 1.0))
    r2_dx_dt = float(raw.get("r2_dx_dt", spearman * spearman))
    max_occ = float(raw.get("max_core_occlusion_frac", 0.0))
    crowded = bool(raw.get("crowded_touching", min_gap < 1.15))
    drift_sp = float(raw.get("cross_staff_beat_drift_sp", st.get("cross_staff_beat_drift_sp", 0.0) or 0.0))
    spacing_mode = str(raw.get("hw_spacing_mode") or st.get("hw_spacing_mode") or "duration")
    return _nfc_deep(
        {
            "min_onset_gap_sp": round(min_gap, 4),
            "onset_inversions": inversions,
            "gamma": round(gamma, 4),
            "bar_w_cv": round(bar_w_cv, 4),
            "spearman_dx_dt": round(spearman, 4),
            "r2_dx_dt": round(r2_dx_dt, 4),
            "max_core_occlusion_frac": round(max_occ, 4),
            "crowded_touching": crowded,
            "cross_staff_beat_drift_sp": round(drift_sp, 4),
            "hw_spacing_mode": spacing_mode,
        }
    )


def build_phys_v7(
    meta: Dict[str, Any],
    style_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v6.4 `phys_v7` dict (G7)."""
    st = (
        style_dict
        if (isinstance(style_dict, dict) and len(style_dict) > 0)
        else (meta.get("style_metadata") if isinstance(meta.get("style_metadata"), dict) else {})
    )
    raw = meta.get("phys_v7") if isinstance(meta.get("phys_v7"), dict) else {}
    ink = st.get("ink_rgb", (0.14, 0.12, 0.10))
    if isinstance(ink, (list, tuple)) and len(ink) >= 3:
        chrom_ink = bool(max(float(ink[0]), float(ink[1]), float(ink[2])) - min(float(ink[0]), float(ink[1]), float(ink[2])) > 0.16)
    else:
        chrom_ink = False
    p_rgb = st.get("paper_rgb", (0.95, 0.93, 0.88))
    if isinstance(p_rgb, (list, tuple)) and len(p_rgb) >= 3:
        p_lum = 0.299 * float(p_rgb[0]) + 0.587 * float(p_rgb[1]) + 0.114 * float(p_rgb[2])
        pol = -1 if p_lum < 0.35 else 1
    else:
        pol = 1
    has_verso = bool(
        float(meta.get("verso_bleed_alpha") or 0.0) > 0.0
        or float(st.get("bleed_through", 0.0) or 0.0) > 0.0
    )
    return _nfc_deep(
        {
            "outline_morphed": bool(raw.get("outline_morphed", True)),
            "min_hollow_counter_frac": round(float(raw.get("min_hollow_counter_frac", 0.22)), 4),
            "visible_staff_lines_ge10pct": int(raw.get("visible_staff_lines_ge10pct", 5)),
            "staff_mode": str(raw.get("staff_mode") or st.get("staff_contrast_mode") or "normal"),
            "layer_dy_rel_sp": round(float(raw.get("layer_dy_rel_sp", st.get("pitch_y_slop_sp", 0.0) or 0.0)), 4),
            "polarity": int(raw.get("polarity", pol)),
            "phi_clean_anchor": bool(raw.get("phi_clean_anchor", bool(meta.get("clean_paper", False)))),
            "double_transfer": bool(raw.get("double_transfer", False)),
            "m_bi": round(float(raw.get("m_bi", st.get("ink_mass", 0.35) or 0.35)), 4),
            "sdf_smin": round(float(raw.get("sdf_smin", 0.0)), 4),
            "chromatic_ink": bool(raw.get("chromatic_ink", chrom_ink)),
            "verso_mode": str(raw.get("verso_mode") or ("mirrored" if has_verso else "none")),
            "ledger_weight_scale": round(float(raw.get("ledger_weight_scale", st.get("ledger_weight_scale", 1.0) or 1.0)), 4),
        }
    )


def build_micro_v6(
    meta: Dict[str, Any],
    style_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v6.4 `micro_v6` provenance dict (`M0-M10` + `G1`)."""
    st: Dict[str, Any] = {}
    if isinstance(meta.get("style_metadata"), dict):
        st.update(meta["style_metadata"])
    if isinstance(style_dict, dict) and len(style_dict) > 0:
        st.update(style_dict)

    manifold_mode = str(st.get("manifold_mode") or meta.get("manifold_mode") or "archetype")
    if manifold_mode not in ("archetype", "interp", "uncoupled"):
        manifold_mode = "archetype"
    archetype_id = str(
        st.get("archetype_id")
        or meta.get("archetype_id")
        or st.get("modern_preset")
        or st.get("name")
        or meta.get("style")
        or "unknown"
    )
    scribe_key = f"{archetype_id}:{st.get('era') or meta.get('era') or ''}"
    page_w = int(meta.get("page_w", 1650))
    page_h = int(meta.get("page_h", 2200))
    page_size = "landscape" if page_w > page_h else "portrait"
    distractors = list(meta.get("m10_distractors") or st.get("m10_distractors") or [])

    tup_arch = expressive_glyphs.resolve_expressive_archetype(st, "tuplet_archetype")
    beam_slope = styles.resolve_beam_slope_style(st)
    l3_script = str(
        st.get("l3_script_style")
        or meta.get("l3_script_style")
        or renderer._resolve_l3_script_style(st)
    )
    slur_curve = expressive_glyphs.resolve_expressive_archetype(st, "slur_archetype")
    clef_arch, keysig_arch, barline_arch = structural_glyphs.resolve_structural_archetypes(st)

    qrest = st.get("pause_archetype") or st.get("rest_archetype")
    if not qrest and isinstance(st.get("rest_archetype_weights"), dict) and st["rest_archetype_weights"]:
        qrest = max(st["rest_archetype_weights"].items(), key=lambda kv: float(kv[1]))[0]
    if not qrest:
        qrest = expressive_glyphs._stable_pick(
            f"{scribe_key}:qrest", glyph_variants.QUARTER_REST_ARCHETYPES
        )

    tremolo_style = st.get("tremolo_archetype")
    if not tremolo_style or str(tremolo_style) not in expressive_glyphs.TREMOLO_ARCHETYPES:
        tremolo_style = expressive_glyphs._stable_pick(
            f"{scribe_key}:tremolo_archetype", expressive_glyphs.TREMOLO_ARCHETYPES
        )

    m0_slope = st.get("tuplet_slope_mode")
    if not m0_slope:
        m0_slope = (
            "flat"
            if (tup_arch in ("continuous_over_bar", "headless_bar") or beam_slope == "horizontal_flat")
            else "beam_parallel"
        )
    m0_digit = st.get("tuplet_digit_style")
    if not m0_digit:
        if tup_arch == "ratio_colon_bracket":
            m0_digit = "ratio"
        elif l3_script in ("all_caps_copyist", "jazz_copyist"):
            m0_digit = "sans"
        else:
            m0_digit = "italic_number"

    spatial = meta.get("spatial_v6") if isinstance(meta.get("spatial_v6"), dict) else {}
    spacing_mode = str(
        spatial.get("hw_spacing_mode")
        or st.get("hw_spacing_mode")
        or "duration"
    )
    divider_mode = str(st.get("system_divider_mode") or "none")
    harm_style = st.get("chord_symbol_style")
    if harm_style in (None, "", "none"):
        harm_style = st.get("chord_font_style") or "auto"

    hm = meta.get("handoff_meta") if isinstance(meta.get("handoff_meta"), dict) else {}
    if "hide_empty_staves" in meta and meta["hide_empty_staves"] is not None:
        hide_empty_staves_val = bool(meta["hide_empty_staves"])
    elif "hide_empty_staves" in hm and hm["hide_empty_staves"] is not None:
        hide_empty_staves_val = bool(hm["hide_empty_staves"])
    elif meta.get("m10_cutaway_mode") is not None or st.get("m10_cutaway_mode") is not None:
        cut_mode = str(meta.get("m10_cutaway_mode") or st.get("m10_cutaway_mode") or "").strip().lower()
        hide_empty_staves_val = cut_mode in ("true", "1", "yes", "cutaway", "hide_empty", "hide_empty_staves")
    else:
        hide_empty_staves_val = bool(
            st.get("hide_empty_staves")
            or meta.get("frenched_collapse_empty_staves")
            or st.get("frenched_collapse_empty_staves")
        )

    out: Dict[str, Any] = {
        "schema": "micro_v6",
        "renderer": "hw_score_sim",
        "svg_perturbed": False,
        "hide_empty_staves": hide_empty_staves_val,
        "gt_invariance_ok": True,
        "manifold_mode": manifold_mode,
        "archetype_id": archetype_id,
        # M0 Tuplets
        "m0_bracket": str(st.get("tuplet_bracket_style") or tup_arch),
        "m0_slope": str(m0_slope),
        "m0_digit": str(m0_digit),
        # M1 Beams, Stems, Flags & Tremolos
        "m1_beam_slope": str(beam_slope),
        "m1_beam_style": str(styles.resolve_beam_archetype(st)),
        "m1_beam_grouping": str(styles.resolve_beam_grouping_mode(st)),
        "m1_french_beaming": bool(
            glyph_variants.resolve_french_beaming(st)
        ),
        "m1_flag_style": str(styles.resolve_flag_archetype(st)),
        "m1_stem_style": str(styles.resolve_stem_archetype(st)),
        "m1_tremolo_style": str(tremolo_style),
        # M2 Slurs, Ties & Hairpins
        "m2_slur_curve": str(slur_curve),
        "m2_slur_line": "dashed" if slur_curve == "dashed_editorial_slur" else "solid",
        "m2_tie_curve": str(expressive_glyphs.resolve_tie_archetype(st)),
        "m2_hairpin_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "hairpin_archetype")
        ),
        # M3 Clefs, Keys, Meters, Barlines & Braces
        "m3_clef_allograph": str(clef_arch),
        "m3_keysig_style": str(keysig_arch),
        "m3_meter_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "timesig_archetype")
        ),
        "m3_barline_style": str(barline_arch),
        "m3_brace_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "brace_archetype")
        ),
        # M4 Rests, Repeats, Voltas & Navigation
        "m4_qrest_style": str(qrest),
        "m4_mmrest_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "multibar_archetype")
        ),
        "m4_volta_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "volta_archetype")
        ),
        "m4_nav_style": str(expressive_glyphs._resolve_navigation_archetype(st)),
        # M5 Accidentals & Courtesy Enclosures
        "m5_caut_acc": str(
            expressive_glyphs.resolve_expressive_archetype(st, "courtesy_archetype")
        ),
        "m5_acc_style": str(keysig_arch),
        # M6 Dynamics, Articulations & Dots
        "m6_dyn_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "dynamic_archetype")
        ),
        "m6_artic_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "articulation_archetype")
        ),
        "m6_dot_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "dot_archetype")
        ),
        # M7 Grace, Arpeggios & Pedal
        "m7_grace_slash": str(
            expressive_glyphs.resolve_expressive_archetype(st, "grace_slash_archetype")
        ),
        "m7_arp_style": str(
            expressive_glyphs.resolve_expressive_archetype(st, "arpeggio_archetype")
        ),
        "m7_pedal_style": str(st.get("pedal_style") or "ped_line"),
        # M8 Lyrics & Harmony
        "m8_lyric_style": l3_script,
        "m8_harm_style": str(harm_style),
        # M9 Noteheads & Ledgers
        "m9_notehead_var": str(st.get("notehead_archetype") or "oval"),
        "m9_ledger_style": str(styles.resolve_ledger_style(st)),
        # M10 Staff Lines, Dividers, Measure Numbers, Spacing & Distractors
        "m10_staff_line_sp": round(float(st.get("staff_line_width_ratio", 0.085) or 0.085), 4),
        "m10_divider": divider_mode,
        "m10_mnum": str(st.get("measure_number_style") or "none"),
        "m10_spacing_mode": spacing_mode,
        "m10_distractors": distractors,
        "m10_page_size": page_size,
    }

    # Merge explicit renderer/motor_kinematics handoff micro_v6 fields if present
    hm = meta.get("handoff_meta") if isinstance(meta.get("handoff_meta"), dict) else {}
    if isinstance(hm.get("micro_v6"), dict):
        for k_hm, v_hm in hm["micro_v6"].items():
            if v_hm is not None:
                out[str(k_hm)] = v_hm

    return _nfc_deep(out)


def _staves_to_d3_tier_staves(num_staves: int) -> str:
    n = max(1, int(num_staves))
    if n == 1:
        return "T1_1st"
    if n == 2:
        return "T3_2st"
    if n == 4:
        return "T4_4st"
    if n in (3, 5, 6, 7):
        return "T5_3_5_7st"
    if n <= 19:
        return "T6_8_19st"
    if n <= 32:
        return "T7_20_32st"
    return "T8_33_52st"


def build_var10(
    meta: Dict[str, Any],
    style_dict: Optional[Dict[str, Any]] = None,
    *,
    domain: Optional[str] = None,
    capture: Optional[str] = None,
    purpose: Optional[str] = None,
    hw_meta: Optional[Dict[str, Any]] = None,
    photo_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v5 10D `var10` provenance dict."""
    st: Dict[str, Any] = {}
    if isinstance(meta.get("style_metadata"), dict):
        st.update(meta["style_metadata"])
    if isinstance(style_dict, dict) and len(style_dict) > 0:
        st.update(style_dict)

    explicit = meta.get("var10") if isinstance(meta.get("var10"), dict) else {}
    hm = dict(hw_meta) if isinstance(hw_meta, dict) else build_hw_meta(meta, st, photo_profile=photo_profile)

    eff_domain = str(domain or meta.get("domain") or "hw_sim").strip().lower()
    is_nc = eff_domain == "neg_control" or bool(meta.get("is_neg_control", False))
    eff_capture = str(capture or meta.get("capture") or "clean").strip().lower()
    page_w = int(meta.get("page_w", 1650))
    page_h = int(meta.get("page_h", 2200))
    orientation = "landscape" if page_w > page_h else "portrait"

    active_systems = [s for s in meta.get("systems", []) if not s.get("is_blank_prerule", False)]
    num_staves = max((len(s.get("staves", [])) for s in active_systems), default=1)
    l3_counts = meta.get("layer3_counts") if isinstance(meta.get("layer3_counts"), dict) else {}
    eff_purpose = str(purpose or meta.get("purpose") or "").strip().lower()

    # D2 era
    subera_l = str(hm.get("subera") or "").strip().lower()
    era_bucket_l = str(hm.get("era_bucket") or meta.get("era") or "").strip().lower()
    cand_era = subera_l if (subera_l and subera_l != "unknown") else era_bucket_l
    if cand_era in ("<=18c", "18c", "baroque", "classical", "historical_le18c"):
        d2 = "<=18c"
    elif cand_era in ("19c", "historical_19c"):
        d2 = "19c"
    elif "early_20c" in cand_era or "1900_1959" in cand_era:
        d2 = "early_20c_1900_1959"
    elif "contemp" in cand_era or "1960_2026" in cand_era or cand_era == "20c_21c":
        d2 = "contemporary_1960_2026"
    else:
        d2 = "unknown"

    # D1 genre
    style_blob = " ".join(
        str(x or "")
        for x in (
            st.get("modern_preset"),
            st.get("name"),
            meta.get("style"),
            st.get("description"),
            " ".join(str(t) for t in (st.get("tags") or [])),
        )
    ).lower()
    if explicit.get("genre"):
        d1 = str(explicit["genre"])
    elif "jazz" in style_blob or "swing" in style_blob or "bigband" in style_blob or "realbook" in style_blob or eff_purpose == "lead_sheet":
        d1 = "jazz_bigband"
    elif "folk" in style_blob or "pop" in style_blob or "hymn" in style_blob or "rock" in style_blob:
        d1 = "pop_rock_folk_hymnal"
    elif d2 in ("early_20c_1900_1959", "contemporary_1960_2026") or "modern" in style_blob or "contemporary" in style_blob:
        d1 = "contemporary_20c21c"
    elif d2 == "19c" or "romantic" in style_blob or "lieder" in style_blob:
        d1 = "romantic_art_song"
    else:
        d1 = "classical"

    # D3 tier_staves
    d3 = str(explicit.get("tier_staves") or _staves_to_d3_tier_staves(num_staves))

    # D4 engraver_style
    if explicit.get("engraver_style"):
        d4 = str(explicit["engraver_style"])
    elif eff_domain.startswith("real_hw"):
        d4 = "real_hw"
    else:
        d4 = "hw_sim"

    # D5 idiom
    if isinstance(explicit.get("idiom"), (list, tuple)) and explicit["idiom"]:
        d5 = [str(x) for x in explicit["idiom"]]
    else:
        idioms: List[str] = []
        has_lyr = int(l3_counts.get("lyrics", 0) or 0) > 0 or eff_purpose == "vocal_choral"
        has_harm = bool(meta.get("has_harm", False) or hm.get("has_harm", False))
        if has_harm and ("jazz" in style_blob or eff_purpose == "lead_sheet"):
            idioms.append("jazz_slash_mrep")
        if has_lyr:
            idioms.append("choral_vocal")
        if num_staves in (2, 3) and eff_purpose in ("solo_piano", "keyboard_organ_harp"):
            idioms.append("keyboard_organ_harp")
        if not idioms:
            idioms.append("standard_poly")
        d5 = idioms

    # D6 font_script
    if explicit.get("font_script"):
        d6 = str(explicit["font_script"])
    else:
        prose_txt = " ".join(
            str(b.get("text") or "")
            for b in (meta.get("prose_boxes") or [])
            if isinstance(b, dict)
            and map_prose_layout_class(b.get("class_name") or b.get("cls")) is not None
        )
        prose_txt_clean = re.sub(r"[\u0394\u2206\u2669-\u266f]", "", prose_txt)
        if re.search(r"[\u0370-\u03ff\u0400-\u04ff\u0590-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", prose_txt_clean):
            d6 = "nonlatin_unicode"
        elif re.search(r"[\u00c0-\u024f]", prose_txt_clean):
            d6 = "latin_ext_diacritics"
        else:
            d6 = "hw_script"

    # D7 scale_dpi
    if explicit.get("scale_dpi"):
        d7 = str(explicit["scale_dpi"])
    else:
        dpi_val = meta.get("dpi_bucket") or meta.get("dpi") or st.get("dpi")
        if dpi_val is not None:
            dv = float(dpi_val)
            if dv <= 145:
                d7 = "dpi_115_145"
            elif dv <= 185:
                d7 = "dpi_150_185"
            elif dv <= 240:
                d7 = "dpi_190_240"
            else:
                d7 = "dpi_250_300"
        else:
            w_cmp = min(page_w, page_h) if orientation == "landscape" else page_w
            if w_cmp < 1200:
                d7 = "dpi_115_145"
            elif w_cmp < 1650:
                d7 = "dpi_150_185"
            elif w_cmp < 2150:
                d7 = "dpi_190_240"
            else:
                d7 = "dpi_250_300"

    # D8 media_binding
    if explicit.get("media_binding"):
        d8 = str(explicit["media_binding"])
    else:
        binding = str(hm.get("binding") or "").lower()
        substrate = str(hm.get("substrate") or hm.get("paper_tone") or "").lower()
        if hm.get("is_tablet_stylus") or "tablet" in substrate or "eink" in substrate:
            d8 = "tablet_stylus_eink"
        elif (
            "spiral" in binding
            or "ring" in binding
            or "wire" in binding
            or "punch" in binding
            or "hole" in binding
            or "spiral" in substrate
        ):
            d8 = "spiral_3ring"
        elif "gutter" in binding or "book" in binding:
            d8 = "book_gutter_spread"
        elif "aged" in substrate or "archival" in substrate or "cream" in substrate or "rag" in substrate or d2 in ("<=18c", "19c"):
            d8 = "aged_archival_paper"
        else:
            d8 = "flat_clean_sheet"

    # D9 capture_geom
    if explicit.get("capture_geom"):
        d9 = str(explicit["capture_geom"])
    else:
        prof = str(hm.get("photo_profile") or "").lower()
        if "xerox" in prof or "photocopy" in prof:
            d9 = "xerox_scan"
        elif eff_capture == "photo":
            d9 = f"photo_{orientation}"
        else:
            d9 = f"clean_{orientation}"

    # D10 l3_control
    if explicit.get("l3_control"):
        d10 = str(explicit["l3_control"])
    elif is_nc:
        d10 = "neg_control"
    elif bool(meta.get("has_harm", False) or hm.get("has_harm", False)):
        d10 = "l3_harm_chords"
    elif int(l3_counts.get("lyrics", 0) or 0) > 0 or eff_purpose == "vocal_choral":
        d10 = "l3_lyrics_vocal"
    elif any(int(l3_counts.get(k, 0) or 0) > 0 for k in ("directions", "tempos", "rehearsals", "figured_bass")):
        d10 = "l3_dir_tempo_reh_fb"
    else:
        d10 = "l3_instrumental_pure"

    return _nfc_deep(
        {
            "genre": d1,
            "era": d2,
            "tier_staves": d3,
            "engraver_style": d4,
            "idiom": d5,
            "font_script": d6,
            "scale_dpi": d7,
            "media_binding": d8,
            "capture_geom": d9,
            "l3_control": d10,
        }
    )


def normalize_canonical_era(
    raw_era: Any,
    style_dict: Optional[Dict[str, Any]] = None,
) -> str:
    """Normalize any style/preset era string into VARIANCE.md §6.2 canonical era buckets.

    Returns one of: ``'<=18c'``, ``'19c'``, ``'20c_21c'``, ``'unknown'``.
    """
    st = style_dict or {}
    if st.get("modern_preset") or st.get("is_tablet_stylus"):
        return "20c_21c"
    txt = str(raw_era or st.get("era") or st.get("subera") or st.get("era_bucket") or "").strip().lower()
    if (not txt or txt == "unknown") and (st.get("subera") or st.get("era_bucket")):
        txt = str(st.get("subera") or st.get("era_bucket") or "").strip().lower()
    if not txt or txt == "unknown":
        return "unknown"
    if txt in ("<=18c", "19c", "20c_21c"):
        return txt

    kw_20c = (
        "20c", "21c", "modern", "jazz", "contemporary", "student", "film",
        "pop", "everyday", "vernacular", "studio", "mid_century", "avant_garde",
        "hollywood", "broadway", "tango", "bebop", "hardbop", "hard_bop",
        "blues", "funk", "folk_traditional",
    )
    kw_19c = ("19c", "19th", "romantic", "impressionist")
    kw_le18c = ("18c", "18th", "17c", "17th", "16c", "16th", "baroque", "classical", "renaissance", "early", "medieval")

    if txt == "archival":
        ancestry_parts: List[str] = []
        for field in ("subera", "era_bucket", "tags", "ancestry", "parent", "base_style", "pack", "name", "description", "paleography_notes"):
            val = st.get(field)
            if isinstance(val, (list, tuple, set)):
                ancestry_parts.extend(str(x) for x in val)
            elif val:
                ancestry_parts.append(str(val))
        blob = " ".join(ancestry_parts).lower()
        if re.search(r"(?:19|20)[0-9]0s", blob) or any(k in blob for k in kw_20c + ("wild_extreme", "coffee_stain")):
            return "20c_21c"
        if any(k in blob for k in kw_19c):
            return "19c"
        if any(k in blob for k in kw_le18c):
            return "<=18c"
        return "19c"

    if re.search(r"(?:19|20)[0-9]0s", txt) or any(k in txt for k in kw_20c):
        return "20c_21c"
    if any(k in txt for k in kw_19c):
        return "19c"
    if any(k in txt for k in kw_le18c):
        return "<=18c"
    for fallback_field in ("subera", "era_bucket"):
        fb_val = str(st.get(fallback_field) or "").strip().lower()
        if fb_val and fb_val != txt:
            res = normalize_canonical_era(fb_val, None)
            if res != "unknown":
                return res
    return "unknown"


def infer_instrumentation_tier(num_staves: int) -> str:
    """Map active staff count to VARIANCE.md §1.1 / v5 instrumentation tier."""
    n = max(1, int(num_staves))
    if n == 1:
        return "T1_solo"
    if n == 2:
        return "T3_keyboard"
    if n == 4:
        return "T4_quartet_satb"
    if n <= 7:
        return "T5_ensemble"
    if n <= 19:
        return "T6_large_band_orch"
    if n <= 32:
        return "T7_20_32st"
    return "T8_33_52st"


def _infer_purpose(parsed_score: ParsedScore, num_staves: int) -> str:
    has_harm = any(
        bool(getattr(m, "harmonies", None))
        for p in parsed_score.parts
        for m in p.measures
    )
    has_lyrics = any(
        isinstance(ev, object) and bool(getattr(ev, "lyrics", None))
        for p in parsed_score.parts
        for m in p.measures
        for ev in m.events
    )
    if has_harm and num_staves <= 2:
        return "lead_sheet"
    if has_lyrics:
        return "vocal_choral"
    if num_staves == 1:
        return "performance_part"
    if num_staves == 2:
        return "solo_piano"
    if num_staves == 4:
        return "chamber_quartet"
    return "conductor_score"


def to_canonical_row(
    meta_or_sample: Union[Dict[str, Any], RenderSample],
    *,
    image_path: Optional[str] = None,
    bekerns: Optional[Sequence[str]] = None,
    layer_mask: Optional[int] = None,
    domain: Optional[str] = None,
    license_id: Optional[str] = None,
    capture: Optional[str] = None,
    style_label: Optional[str] = None,
    purpose: Optional[str] = None,
    photo_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a VARIANCE.md §6.2 14-field Canonical Row Schema dict from a RenderSample or meta."""
    meta = _unwrap_meta(meta_or_sample)
    existing = meta.get("canonical_row") if isinstance(meta.get("canonical_row"), dict) else {}
    page_w = int(meta.get("page_w", 1650))
    page_h = int(meta.get("page_h", 2200))
    orientation = "landscape" if page_w > page_h else "portrait"

    active_systems = [s for s in meta.get("systems", []) if not s.get("is_blank_prerule", False)]
    num_staves = max((len(s.get("staves", [])) for s in active_systems), default=1)
    measures_ranges = [
        [int(s.get("measure_start", 0)), int(s.get("measure_end", 0))]
        for s in active_systems
        if int(s.get("measure_end", 0)) > int(s.get("measure_start", 0))
    ]

    repro = meta.get("reproducibility") or {}
    pkg_ver = str(repro.get("hw_score_sim_version") or "0.10.19")
    style_meta = meta.get("style_metadata") or {}
    era_val = normalize_canonical_era(meta.get("era") or style_meta.get("era"), style_meta)

    src = str(meta.get("source_path") or "")
    source_id = Path(src).stem if (src and not src.startswith("<")) else str(existing.get("source_id") or meta.get("score_title") or "inline_score")
    xml_sha = existing.get("xml_ref", {}).get("sha256") if isinstance(existing.get("xml_ref"), dict) else meta.get("xml_sha256")
    xml_ref: Optional[Dict[str, Any]] = (
        {
            "sha256": _nfc(xml_sha),
            "xml_entry": _nfc(Path(src).name if (src and not src.startswith("<")) else "inline.musicxml"),
            "page": [1, 1],
            "measures": measures_ranges,
        }
        if xml_sha
        else None
    )

    eff_layer_mask = int(layer_mask) if layer_mask is not None else int(existing.get("layer_mask", 15))
    eff_domain = _nfc(domain if domain is not None else existing.get("domain") or "hw_sim")
    eff_license = _nfc(license_id if license_id is not None else existing.get("license") or "CC0-1.0")
    eff_capture = _nfc(capture if capture is not None else existing.get("capture") or "clean")

    if isinstance(existing.get("hw_meta"), dict):
        hw_meta = dict(existing["hw_meta"])
        if photo_profile is not None:
            hw_meta["photo_profile"] = _nfc(photo_profile)
        cur_sub = str(hw_meta.get("subera") or "").strip()
        if cur_sub not in HW_META_SUBERAS:
            inferred_hm = build_hw_meta(meta, style_meta, photo_profile=photo_profile)
            hw_meta["subera"] = inferred_hm["subera"]
            if not hw_meta.get("era_bucket") or hw_meta.get("era_bucket") == "unknown":
                hw_meta["era_bucket"] = inferred_hm["era_bucket"]
        hw_meta = _nfc_deep(hw_meta)
    else:
        hw_meta = build_hw_meta(meta, style_meta, photo_profile=photo_profile)

    eff_bekerns = [_nfc(b) for b in (bekerns if bekerns is not None else existing.get("bekerns", []))]
    eff_purpose = _nfc(
        purpose
        if purpose is not None
        else existing.get("purpose") or meta.get("purpose") or "solo_piano"
    )
    eff_var10 = (
        _nfc_deep(dict(existing["var10"]))
        if isinstance(existing.get("var10"), dict)
        else (
            _nfc_deep(dict(meta["var10"]))
            if isinstance(meta.get("var10"), dict)
            else build_var10(
                meta,
                style_meta,
                domain=eff_domain,
                capture=eff_capture,
                purpose=eff_purpose,
                hw_meta=hw_meta,
                photo_profile=photo_profile,
            )
        )
    )
    eff_micro_v6 = (
        _nfc_deep(dict(existing["micro_v6"]))
        if isinstance(existing.get("micro_v6"), dict)
        else (
            _nfc_deep(dict(meta["micro_v6"]))
            if isinstance(meta.get("micro_v6"), dict)
            else build_micro_v6(meta, style_meta)
        )
    )

    return {
        "image": _nfc(image_path if image_path is not None else existing.get("image") or meta.get("file_name") or ""),
        "bekerns": eff_bekerns,
        "layer_mask": eff_layer_mask,
        "domain": eff_domain,
        "license": eff_license,
        "source_id": _nfc(source_id),
        "xml_ref": xml_ref,
        "generator": _nfc(f"hw-score-sim@{pkg_ver}"),
        "capture": eff_capture,
        "era": _nfc(era_val),
        "style": _nfc(style_label if style_label is not None else existing.get("style") or meta.get("style") or "unknown"),
        "purpose": eff_purpose,
        "tier": _nfc(existing.get("tier") or infer_instrumentation_tier(num_staves)),
        "orientation": _nfc(orientation),
        "hw_meta": dict(hw_meta),
        "var10": dict(eff_var10),
        "micro_v6": dict(eff_micro_v6),
    }

COORD_SYSTEM: Dict[str, str] = {
    "origin": "top_left",
    "units": "px",
    "bbox_format": "xyxy",
    "bezier_eval": "uniform_x_cubic",
}

COCO_CATEGORIES: Tuple[Dict[str, Any], ...] = (
    {"id": 1, "name": "system", "supercategory": "music_layout"},
    {"id": 2, "name": "staff", "supercategory": "music_layout"},
)


# ---------------------------------------------------------------------------
# Public Data Container
# ---------------------------------------------------------------------------


@dataclass
class RenderSample:
    """In-memory rendered handwritten score sample with ML-ready ground truth."""

    image: Image.Image
    meta: Dict[str, Any]
    musicxml_systems: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Geometry, Style & Serialization Helpers
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _eval_cubic_bezier_y(ctrl_pts: Sequence[Sequence[float]], t: float) -> float:
    if not ctrl_pts:
        return 0.0
    if len(ctrl_pts) == 4:
        mt = 1.0 - t
        return (
            (mt**3) * float(ctrl_pts[0][1])
            + 3.0 * (mt**2) * t * float(ctrl_pts[1][1])
            + 3.0 * mt * (t**2) * float(ctrl_pts[2][1])
            + (t**3) * float(ctrl_pts[3][1])
        )
    return (1.0 - t) * float(ctrl_pts[0][1]) + t * float(ctrl_pts[-1][1])


def _compute_staff_bbox_xyxy(
    staff: Dict[str, Any],
    page_w: int,
    page_h: int,
    n_samples: int = 33,
) -> List[float]:
    """Compute `[x0, y0, x1, y1]` enclosing the curved 1..8-line staff."""
    sp = float(staff.get("sp", 16.0))
    n_staff_lines = max(1, min(8, int(staff.get("staff_lines", 5) or 5)))
    half_span_sp = 1.0 if n_staff_lines == 1 else 0.5 * float(n_staff_lines - 1)
    ctrl_pts = staff.get("ctrl_pts") or []
    x_left = float(staff.get("x_left", ctrl_pts[0][0] if ctrl_pts else 0.0))
    x_right = float(staff.get("x_right", ctrl_pts[-1][0] if ctrl_pts else float(page_w)))

    if ctrl_pts:
        ys = [
            _eval_cubic_bezier_y(ctrl_pts, i / float(max(1, n_samples - 1)))
            for i in range(n_samples)
        ]
        xs = [float(pt[0]) for pt in ctrl_pts]
        y_min_c = min(ys)
        y_max_c = max(ys)
        x0 = min(x_left, min(xs))
        x1 = max(x_right, max(xs))
    else:
        yc = float(staff.get("y_center", page_h * 0.5))
        y_min_c = yc
        y_max_c = yc
        x0 = x_left
        x1 = x_right

    x0_c = _clamp(x0, 0.0, float(page_w))
    x1_c = _clamp(x1, 0.0, float(page_w))
    y0_c = _clamp(y_min_c - half_span_sp * sp, 0.0, float(page_h))
    y1_c = _clamp(y_max_c + half_span_sp * sp, 0.0, float(page_h))
    if x1_c <= x0_c:
        x1_c = min(float(page_w), x0_c + 1.0)
    if y1_c <= y0_c:
        y1_c = min(float(page_h), y0_c + 1.0)
    return [round(x0_c, 2), round(y0_c, 2), round(x1_c, 2), round(y1_c, 2)]


def _compute_system_bbox_xyxy(
    staves: Sequence[Dict[str, Any]],
    page_w: int,
    page_h: int,
) -> List[float]:
    """Compute `[x0, y0, x1, y1]` enclosing all staves in a system plus notation margin."""
    if not staves:
        return [0.0, 0.0, 0.0, 0.0]

    staff_boxes = [
        st["bbox_xyxy"] if "bbox_xyxy" in st else _compute_staff_bbox_xyxy(st, page_w, page_h)
        for st in staves
    ]
    sp = float(staves[0].get("sp", 16.0))
    x0 = _clamp(min(b[0] for b in staff_boxes) - 2.5 * sp, 0.0, float(page_w))
    y0 = _clamp(min(b[1] for b in staff_boxes) - 3.2 * sp, 0.0, float(page_h))
    x1 = _clamp(max(b[2] for b in staff_boxes) + 1.5 * sp, 0.0, float(page_w))
    y1 = _clamp(max(b[3] for b in staff_boxes) + 3.2 * sp, 0.0, float(page_h))
    if x1 <= x0:
        x1 = min(float(page_w), x0 + 1.0)
    if y1 <= y0:
        y1 = min(float(page_h), y0 + 1.0)
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def _json_safe(obj: Any) -> Any:
    """Recursively convert tuples/numpy scalars/paths to plain JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def _style_hash(style_dict: Dict[str, Any]) -> str:
    canonical = json.dumps(_json_safe(style_dict), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _extract_style_metadata(style_dict: Dict[str, Any], display_name: str) -> Dict[str, Any]:
    keys = (
        "era",
        "era_bucket",
        "subera",
        "modern_preset",
        "implement",
        "substrate",
        "paper_tone",
        "paper_binding_mode",
        "binding",
        "nib_width_px",
        "scribe_id",
        "font_family",
        "l3_script_style",
        "rehearsal_graphics_density",
        "is_tablet_stylus",
        "description",
        "notehead_archetype",
        "stem_archetype",
        "flag_archetype",
        "beam_archetype",
        "ledger_style",
        "clef_archetype",
        "keysig_archetype",
        "barline_archetype",
        "paper_type",
        "tags",
        "ink_rgb",
        "staff_ink_rgb",
        "paper_rgb",
        "stroke_scale",
        "wobble_px",
        "tremor_px",
        "slant_deg",
        "staff_curve_px",
        "staff_slope_deg",
        "ink_dropout",
        "paper_grain",
        "paper_mottle",
        "bleed_through",
        "manifold_mode",
        "archetype_id",
        "staff_contrast_mode",
        "ledger_weight_scale",
        "french_beaming",
        "sub_beam_thinning",
        "pedal_style",
        "system_divider_mode",
        "hw_spacing_mode",
        "wavy_tacet_prob",
        "winged_repeat_prob",
        "system_divider_prob",
        "old_quarter_rest_prob",
        "ornate_pedal_rosette_prob",
        "courtesy_accidental_prob",
        "vs_page_turn_prob",
        "boxed_bar_num_prob",
        "crossed_out_margin_bar_prob",
    )
    meta: Dict[str, Any] = {"name": display_name}
    for k in keys:
        if k in style_dict and style_dict[k] is not None:
            meta[k] = _json_safe(style_dict[k])
    return meta


def _resolve_custom_style(scribe_dict: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Validate and normalize a custom/sampled style dict without mutating global registry."""
    spec = copy.deepcopy(scribe_dict)
    display_name = str(spec.get("name") or "custom_scribe")

    parent_name = spec.get("extends")
    if parent_name is not None:
        base = styles.get_style(str(parent_name))
        spec.pop("extends", None)
        merged = copy.deepcopy(base)
        for k, v in spec.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = v
        spec = merged

    # Fill missing metadata defaults cleanly so partial custom dicts still validate if needed
    spec.setdefault("name", display_name)
    spec.setdefault("description", f"Custom scribe profile ({display_name}).")
    spec.setdefault("era", "custom")

    validated = styles.validate_style(spec, name=display_name)
    return display_name, validated


def _derive_item_seed(base_seed: int, index: int) -> int:
    payload = f"hw_score_sim:{int(base_seed)}:{int(index)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _is_inline_xml(value: Union[str, Path, ParsedScore]) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.lstrip()
    return stripped.startswith("<")


def _materialize_score_input(
    score_path_or_xml: Union[str, Path, ParsedScore],
    tmp_dir: Path,
) -> Tuple[Path, str, ParsedScore]:
    """Return `(fs_path, source_label, parsed_score)` for file path, inline XML, or ParsedScore."""
    if isinstance(score_path_or_xml, ParsedScore):
        tmp_xml = tmp_dir / "input_score.musicxml"
        export_score_to_musicxml(score_path_or_xml, tmp_xml)
        return tmp_xml, score_path_or_xml.source_path or "<ParsedScore>", copy.deepcopy(score_path_or_xml)

    if _is_inline_xml(score_path_or_xml):
        xml_text = str(score_path_or_xml)
        is_mscx = "<museScore" in xml_text or "<musescore" in xml_text.lower()
        ext = ".mscx" if is_mscx else ".musicxml"
        tmp_xml = tmp_dir / f"inline_score{ext}"
        tmp_xml.write_text(xml_text, encoding="utf-8")
        parsed = parse_score(tmp_xml)
        return tmp_xml, "<inline_xml>", parsed

    p = Path(score_path_or_xml)
    parsed = parse_score(p)
    return p, str(p), parsed


# ---------------------------------------------------------------------------
# In-Memory Rendering API
# ---------------------------------------------------------------------------


def render_sample(
    score_path_or_xml: Union[str, Path, ParsedScore],
    scribe: Union[str, Dict[str, Any]],
    *,
    seed: int = 42,
    page_w: int = 1650,
    page_h: int = 2200,
    max_parts: int = 52,
    include_musicxml: bool = True,
    clean_paper: bool = False,
    historical_clean: bool = False,
    historical_era: bool = False,
    omit_cont_header_prob: Optional[float] = None,
    omit_cont_time_prob: Optional[float] = None,
    sepia_mode: Optional[str] = None,
    verso_bleed: Optional[float] = None,
    dense_landscape: bool = False,
    scanner_margin_frac: Optional[float] = None,
    omit_continuation_clefs_keys: bool = False,
    allow_decorative_overlays: bool = False,
    substrate_mode: str = "standalone",
    tmp_dir: Optional[Union[str, Path]] = None,
    license_id: str = "CC0-1.0",
    capture: str = "clean",
    calibrated_preset: Optional[Union[str, Path, Dict[str, Any], bool]] = None,
    raw_anchor_prob: Optional[float] = None,
    real_paper_bank: Optional[Union[str, Path, Sequence[Any], bool]] = None,
    real_paper_prob: float = 1.0,
    hide_empty_staves: Optional[bool] = None,
    v47_keysig_18c19c_boost: bool = False,
    v47_mrep_inject_prob: float = 0.0,
    pre_composite_modulator: Optional[ribbon_ductus.PreCompositeModulator] = None,
) -> RenderSample:
    """Render a score in memory and return a `RenderSample` with schema-1.0 GT metadata.

    Parameters
    ----------
    score_path_or_xml:
        Path to a `.musicxml`/`.xml`/`.mxl`/`.mscx`/`.mscz` file, raw XML string, or `ParsedScore`.
    scribe:
        Either a registered style name (`str`) or a custom/sampled style `dict`.
        Custom dicts are never persisted to the global `styles.SCRIBE_STYLES` registry.
    seed:
        Deterministic RNG seed.
    page_w, page_h:
        Output page dimensions in pixels.
    include_musicxml:
        When True, generates pure-Python per-system MusicXML 3.1 strings via
        `export_score_to_musicxml`.
    clean_paper:
        When True, renders pure handwritten ink on flat white `[1.0, 1.0, 1.0]` paper,
        skipping manuscript paper textures and wet-ink/wear accidents.
    """
    if isinstance(scribe, str):
        display_name = scribe
        resolved_style = styles.get_style(scribe)
        render_style: Union[str, Dict[str, Any]] = scribe
    elif isinstance(scribe, dict):
        display_name, resolved_style = _resolve_custom_style(scribe)
        render_style = resolved_style
    else:
        raise TypeError(f"scribe must be a style name (str) or style dict, got {type(scribe).__name__}")

    # §5.2 Zero decorative non-GT text overlays for ML training exports unless caller opts in
    if not allow_decorative_overlays:
        sanitized_style = copy.deepcopy(resolved_style)
        if isinstance(scribe, str):
            sanitized_style["_source_style_name"] = scribe
        sanitized_style["overlay_density"] = 0.0
        sanitized_style["margin_annotations_prob"] = 0.0
        sanitized_style["chord_symbols_prob"] = 0.0
        sanitized_style["chord_symbol_style"] = "none"
        sanitized_style["annotation_persona"] = "none"
        sanitized_style["caret_callout_prob"] = 0.0
        resolved_style = sanitized_style
        render_style = sanitized_style

    tmp_parent = str(tmp_dir) if tmp_dir is not None else None
    if tmp_parent is not None:
        Path(tmp_parent).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hw_score_sim_mem_", dir=tmp_parent) as td:
        work_tmp_dir = Path(td)
        fs_score_path, source_label, parsed_score = _materialize_score_input(score_path_or_xml, work_tmp_dir)
        xml_sha256 = hashlib.sha256(fs_score_path.read_bytes()).hexdigest()
        out_png = work_tmp_dir / "render.png"

        raw_gt = renderer.render_score_handwritten(
            score_path=fs_score_path,
            style_name=render_style,
            out_png=out_png,
            seed=int(seed),
            page_w=int(page_w),
            page_h=int(page_h),
            max_parts=int(max_parts),
            export_train_dir=None,
            clean_paper=bool(clean_paper),
            historical_clean=bool(historical_clean),
            historical_era=bool(historical_era),
            omit_cont_header_prob=omit_cont_header_prob,
            omit_cont_time_prob=omit_cont_time_prob,
            sepia_mode=sepia_mode,
            verso_bleed=verso_bleed,
            dense_landscape=bool(dense_landscape),
            scanner_margin_frac=scanner_margin_frac,
            omit_continuation_clefs_keys=bool(omit_continuation_clefs_keys),
            allow_decorative_overlays=bool(allow_decorative_overlays),
            substrate_mode=str(substrate_mode),
            calibrated_preset=calibrated_preset,
            raw_anchor_prob=raw_anchor_prob,
            real_paper_bank=real_paper_bank,
            real_paper_prob=real_paper_prob,
            hide_empty_staves=hide_empty_staves,
            v47_keysig_18c19c_boost=bool(v47_keysig_18c19c_boost),
            v47_mrep_inject_prob=float(v47_mrep_inject_prob or 0.0),
            pre_composite_modulator=pre_composite_modulator,
        )

        # Synchronize any v47 injected measure repeats and cutaway setting onto parsed_score for MusicXML slices
        eff_hide_empty = bool(raw_gt.get("hide_empty_staves", False))
        mrep_injected_positions = raw_gt.get("mrep_injected_measures")
        if mrep_injected_positions:
            parsed_score = apply_v47_mrep_positions(
                parsed_score, mrep_injected_positions, inplace=False
            )
        else:
            parsed_score = copy.deepcopy(parsed_score)
        parsed_score.hide_empty_staves = eff_hide_empty

        # Load PIL image cleanly into memory before temp directory cleanup
        with Image.open(out_png) as opened:
            image = opened.convert("RGB").copy()
        eff_page_w, eff_page_h = image.size

        # Enrich systems & staves with xyxy bounding boxes and per-system MusicXML slices
        enriched_systems: List[Dict[str, Any]] = []
        musicxml_systems: List[str] = []
        max_measure_end = 0

        for sys_dict in raw_gt.get("systems", []):
            is_blank = bool(sys_dict.get("is_blank_prerule", False))
            m_start = int(sys_dict.get("measure_start", 0))
            m_end = int(sys_dict.get("measure_end", 0))
            if not is_blank:
                max_measure_end = max(max_measure_end, m_end)

            enriched_staves: List[Dict[str, Any]] = []
            for st in sys_dict.get("staves", []):
                st_copy = dict(st)
                st_copy["bbox_xyxy"] = _compute_staff_bbox_xyxy(st_copy, int(eff_page_w), int(eff_page_h))
                enriched_staves.append(st_copy)

            sys_bbox = _compute_system_bbox_xyxy(enriched_staves, int(eff_page_w), int(eff_page_h))

            mxml_index: Optional[int] = None
            if include_musicxml and not is_blank and m_end > m_start:
                mxml_index = len(musicxml_systems)
                slice_path = work_tmp_dir / f"sys_{int(sys_dict.get('system_index', mxml_index)):03d}.musicxml"
                sys_part_indices: Optional[List[int]] = None
                if enriched_staves and all("part_index" in st for st in enriched_staves):
                    sys_part_indices = [int(st["part_index"]) for st in enriched_staves]
                export_style = dict(resolved_style)
                export_style["hide_empty_staves"] = eff_hide_empty
                export_score_to_musicxml(
                    parsed_score,
                    slice_path,
                    measure_range=(m_start, m_end),
                    max_parts=int(max_parts),
                    style=export_style,
                    part_indices=sys_part_indices,
                )
                musicxml_systems.append(slice_path.read_text(encoding="utf-8"))

            enriched_systems.append(
                {
                    "system_index": int(sys_dict.get("system_index", len(enriched_systems))),
                    "measure_start": m_start,
                    "measure_end": m_end,
                    "is_blank_prerule": is_blank,
                    "part_indices": list(
                        sys_dict.get("part_indices")
                        or [int(st["part_index"]) for st in enriched_staves if "part_index" in st]
                    ),
                    "bbox_xyxy": sys_bbox,
                    "musicxml_index": mxml_index,
                    "staves": enriched_staves,
                }
            )

    total_measures = int(parsed_score.num_measures)
    truncated = bool(max_measure_end < total_measures)
    eff_num_staves = min(int(max_parts), max(1, len(parsed_score.parts)))
    inferred_purpose = _infer_purpose(parsed_score, eff_num_staves)
    inferred_tier = infer_instrumentation_tier(eff_num_staves)
    canonical_era = normalize_canonical_era(resolved_style.get("era"), resolved_style)
    orientation = "landscape" if int(eff_page_w) > int(eff_page_h) else "portrait"
    has_harm_score = any(
        bool(getattr(m, "harmonies", None))
        for p in parsed_score.parts[: int(max_parts)]
        for m in p.measures
    )
    has_chord_frame_score = any(
        getattr(h, "frame", None) is not None
        for p in parsed_score.parts[: int(max_parts)]
        for m in p.measures
        for h in getattr(m, "harmonies", ())
    )

    try:
        from . import __version__ as pkg_version
    except Exception:
        pkg_version = "0.10.19"

    post_style_meta = raw_gt.get("style_metadata")
    effective_style = dict(resolved_style)
    if isinstance(post_style_meta, dict):
        effective_style.update(post_style_meta)
    effective_style["hide_empty_staves"] = bool(eff_hide_empty)
    style_meta_out = _extract_style_metadata(effective_style, display_name)
    if isinstance(post_style_meta, dict):
        for k, v in post_style_meta.items():
            if k not in style_meta_out or style_meta_out[k] in (None, "", "unknown"):
                style_meta_out[k] = v
            elif k in (
                "paper_type", "paper_rgb", "ink_rgb", "implement", "substrate",
                "paper_binding_mode", "paper_background_grid", "scanner_border_mode",
                "non_periodic_tile", "l3_script_style", "slant_deg", "stroke_scale",
                "nib_min_ratio", "modern_preset", "is_tablet_stylus",
            ):
                style_meta_out[k] = v

    meta: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "coord_system": dict(COORD_SYSTEM),
        "reproducibility": {
            "seed": int(seed),
            "page_w": int(eff_page_w),
            "page_h": int(eff_page_h),
            "style_name": display_name,
            "style_hash": _style_hash(resolved_style),
            "score_source": source_label,
            "hw_score_sim_version": str(pkg_version),
        },
        "style_metadata": style_meta_out,
        "score_title": str(raw_gt.get("score_title", parsed_score.title)),
        "source_path": source_label,
        "xml_sha256": xml_sha256,
        "style": display_name,
        "seed": int(seed),
        "page_w": int(eff_page_w),
        "page_h": int(eff_page_h),
        "era": canonical_era,
        "license": str(license_id),
        "generator": f"hw-score-sim@{pkg_version}",
        "tier": inferred_tier,
        "orientation": orientation,
        "purpose": inferred_purpose,
        "l3_script_style": str(raw_gt.get("l3_script_style", "modern_mixed")),
        "layer3_counts": dict(raw_gt.get("layer3_counts", {})),
        "has_harm": bool(has_harm_score),
        "has_chord_frame": bool(has_chord_frame_score),
        "total_measures": total_measures,
        "rendered_measures": max_measure_end,
        "truncated": truncated,
        "omit_cont_header_prob": float(raw_gt.get("omit_cont_header_prob", 0.0)),
        "omit_cont_header": bool(raw_gt.get("omit_cont_header", False)),
        "historical_era": bool(raw_gt.get("historical_era", False)),
        "sepia_mode": str(raw_gt.get("sepia_mode", "none")),
        "dense_landscape": bool(raw_gt.get("dense_landscape", False)),
        "verso_bleed_alpha": raw_gt.get("verso_bleed_alpha"),
        "systems": enriched_systems,
    }
    if "manuscript_marks" in raw_gt:
        meta["manuscript_marks"] = raw_gt["manuscript_marks"]
    if "manuscript_summary" in raw_gt:
        meta["manuscript_summary"] = raw_gt["manuscript_summary"]
    if "handoff_meta" in raw_gt:
        meta["handoff_meta"] = raw_gt["handoff_meta"]
    if "spatial_v6" in raw_gt:
        meta["spatial_v6"] = raw_gt["spatial_v6"]
    if "phys_v7" in raw_gt:
        meta["phys_v7"] = raw_gt["phys_v7"]
    if "context_g5" in raw_gt:
        meta["context_g5"] = raw_gt["context_g5"]
    if "m10_distractors" in raw_gt:
        meta["m10_distractors"] = list(raw_gt["m10_distractors"])
    meta["hide_empty_staves"] = bool(eff_hide_empty)
    if "mrep_injected_measures" in raw_gt:
        meta["mrep_injected_measures"] = list(raw_gt["mrep_injected_measures"])
    meta["prose_boxes"] = _normalize_prose_boxes(raw_gt.get("prose_boxes", []))
    prose_gt_boxes = export_prose_gt_boxes(raw_gt, eff_page_w, eff_page_h)
    meta["prose_gt_boxes"] = prose_gt_boxes
    if isinstance(meta.get("context_g5"), dict):
        ctx_g5_copy = dict(meta["context_g5"])
        ctx_g5_copy["prose_gt_boxes"] = list(prose_gt_boxes)
        meta["context_g5"] = ctx_g5_copy
    meta["spatial_v6"] = build_spatial_v6(meta, effective_style)
    meta["phys_v7"] = build_phys_v7(meta, effective_style)
    meta["micro_v6"] = build_micro_v6(meta, effective_style)
    meta["hw_meta"] = build_hw_meta(meta, effective_style)
    meta["var10"] = build_var10(
        meta,
        effective_style,
        capture=capture,
        purpose=inferred_purpose,
        hw_meta=meta["hw_meta"],
    )
    meta["canonical_row"] = to_canonical_row(
        meta,
        license_id=license_id,
        capture=capture,
        purpose=inferred_purpose,
    )

    # Release transient float buffers from rendering promptly
    del raw_gt, parsed_score
    gc.collect()

    return RenderSample(image=image, meta=meta, musicxml_systems=musicxml_systems)


# ---------------------------------------------------------------------------
# Pure-Python COCO & YOLO Converters
# ---------------------------------------------------------------------------


def _ensure_system_and_staff_boxes(meta: Dict[str, Any]) -> Tuple[int, int, List[Dict[str, Any]]]:
    page_w = int(meta["page_w"])
    page_h = int(meta["page_h"])
    systems_out: List[Dict[str, Any]] = []
    for sys_item in meta.get("systems", []):
        staves_out: List[Dict[str, Any]] = []
        for st in sys_item.get("staves", []):
            st_copy = dict(st)
            if "bbox_xyxy" not in st_copy:
                st_copy["bbox_xyxy"] = _compute_staff_bbox_xyxy(st_copy, page_w, page_h)
            staves_out.append(st_copy)
        sys_copy = dict(sys_item)
        sys_copy["staves"] = staves_out
        if "bbox_xyxy" not in sys_copy:
            sys_copy["bbox_xyxy"] = _compute_system_bbox_xyxy(staves_out, page_w, page_h)
        systems_out.append(sys_copy)
    return page_w, page_h, systems_out


def _unwrap_meta(meta_or_sample: Union[Dict[str, Any], RenderSample]) -> Dict[str, Any]:
    if isinstance(meta_or_sample, RenderSample):
        return meta_or_sample.meta
    if isinstance(meta_or_sample, dict):
        return meta_or_sample
    raise TypeError(
        f"Expected RenderSample or metadata dict, got {type(meta_or_sample).__name__}"
    )


_PROSE_BOX_OPTIONAL_KEYS: Tuple[str, ...] = (
    "sys_idx",
    "measure_idx",
    "part_index",
    "verse",
)


def _normalize_prose_boxes(raw_boxes: Any) -> List[Dict[str, Any]]:
    """Normalize raw ``prose_boxes`` entries while preserving required and optional metadata."""
    if not raw_boxes or not isinstance(raw_boxes, Sequence) or isinstance(raw_boxes, (str, bytes)):
        return []
    out: List[Dict[str, Any]] = []
    for box in raw_boxes:
        if not isinstance(box, dict):
            continue
        try:
            x0 = float(box["x0"])
            y0 = float(box["y0"])
            x1 = float(box["x1"])
            y1 = float(box["y1"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        try:
            orient = float(box.get("orientation_deg", 0.0) or 0.0)
            if not math.isfinite(orient):
                orient = 0.0
        except (TypeError, ValueError):
            orient = 0.0
        text_val = _nfc(box["text"]) if box.get("text") is not None else ""
        class_val = _nfc(box.get("class_name") or box.get("cls") or "")
        if not text_val.strip() or not class_val.strip():
            continue
        rec: Dict[str, Any] = {
            "text": text_val,
            "class_name": class_val,
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
            "orientation_deg": float(orient),
        }
        for opt_k in _PROSE_BOX_OPTIONAL_KEYS:
            if opt_k in box and box[opt_k] is not None:
                rec[opt_k] = _json_safe(box[opt_k])
        out.append(rec)
    return out


def export_prose_gt_boxes(
    raw_gt: Union[Dict[str, Any], RenderSample, Sequence[Dict[str, Any]]],
    page_w: Optional[Union[int, float]] = None,
    page_h: Optional[Union[int, float]] = None,
) -> List[Dict[str, Any]]:
    """Export 11-class canonical ``ProseLayoutHead`` GT boxes (excluding ``chord_symbol`` & ``figured_bass``)."""
    return export_text_ocr_gt(raw_gt, page_w=page_w, page_h=page_h, canonical_11=True)


def export_text_ocr_gt(
    raw_gt: Union[Dict[str, Any], RenderSample, Sequence[Dict[str, Any]]],
    page_w: Optional[Union[int, float]] = None,
    page_h: Optional[Union[int, float]] = None,
    *,
    canonical_11: bool = False,
) -> List[Dict[str, Any]]:
    """Export normalized ``[x0/W, y0/H, x1/W, y1/H]`` and pixel bbox records from ``prose_boxes``.

    Accepts a raw renderer GT dict, ``RenderSample`` (or ``sample.meta``), or sequence of
    prose box dicts, returning records ready for OCR crop fine-tuning and ``ProseLayoutHead`` training.
    When ``canonical_11=True``, maps labels to the 11 canonical ``ProseLayoutHead`` classes and
    drops native-OMR tags (``chord_symbol``, ``figured_bass``, etc.).
    """
    if isinstance(raw_gt, RenderSample):
        source_meta = raw_gt.meta
        raw_boxes = source_meta.get("prose_boxes", [])
    elif isinstance(raw_gt, dict):
        source_meta = raw_gt
        raw_boxes = raw_gt.get("prose_boxes", [])
    elif isinstance(raw_gt, Sequence) and not isinstance(raw_gt, (str, bytes)):
        source_meta = {}
        raw_boxes = raw_gt
    else:
        raise TypeError(
            f"Expected dict, RenderSample, or prose_boxes sequence, got {type(raw_gt).__name__}"
        )

    eff_w = source_meta.get("page_w") if page_w is None else page_w
    eff_h = source_meta.get("page_h") if page_h is None else page_h
    if eff_w is None or eff_h is None:
        raise ValueError("page_w and page_h must be provided when not present on raw_gt")
    w_px = float(eff_w)
    h_px = float(eff_h)
    if not (math.isfinite(w_px) and math.isfinite(h_px)) or w_px <= 0.0 or h_px <= 0.0:
        raise ValueError(f"page_w and page_h must be finite and positive, got ({eff_w}, {eff_h})")

    records: List[Dict[str, Any]] = []
    for box in _normalize_prose_boxes(raw_boxes):
        if not str(box.get("text") or "").strip() or not str(box.get("class_name") or "").strip():
            continue
        out_cls = box["class_name"]
        if canonical_11:
            mapped = map_prose_layout_class(out_cls)
            if mapped is None:
                continue
            out_cls = mapped
        cx0 = _clamp(box["x0"], 0.0, w_px)
        cy0 = _clamp(box["y0"], 0.0, h_px)
        cx1 = _clamp(box["x1"], 0.0, w_px)
        cy1 = _clamp(box["y1"], 0.0, h_px)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        px0 = round(cx0, 2)
        py0 = round(cy0, 2)
        px1 = round(cx1, 2)
        py1 = round(cy1, 2)
        if px1 <= px0 or py1 <= py0:
            continue
        nx0 = round(cx0 / w_px, 6)
        ny0 = round(cy0 / h_px, 6)
        nx1 = round(cx1 / w_px, 6)
        ny1 = round(cy1 / h_px, 6)
        if nx1 <= nx0 or ny1 <= ny0:
            continue
        rec: Dict[str, Any] = {
            "text": box["text"],
            "class_name": out_cls,
            "x0": px0,
            "y0": py0,
            "x1": px1,
            "y1": py1,
            "bbox_px": [px0, py0, px1, py1],
            "bbox_norm": [nx0, ny0, nx1, ny1],
            "orientation_deg": round(float(box["orientation_deg"]), 2),
        }
        if canonical_11:
            rec["cls"] = out_cls
            rec["bbox"] = [nx0, ny0, nx1, ny1]
        for opt_k in _PROSE_BOX_OPTIONAL_KEYS:
            if opt_k in box:
                rec[opt_k] = box[opt_k]
        records.append(rec)
    return records


def to_coco_annotations(
    meta: Union[Dict[str, Any], RenderSample, Sequence[Union[Dict[str, Any], RenderSample]]],
    *,
    image_id: int = 1,
    file_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert a `RenderSample`, `RenderSample.meta` dict, or sequence of them into COCO format.

    Categories:
      - `1`: `system`
      - `2`: `staff`
    Bounding boxes follow COCO `[x, y, width, height]` pixel convention.
    """
    if isinstance(meta, (dict, RenderSample)):
        items: List[Dict[str, Any]] = [_unwrap_meta(meta)]
        single_mode = True
    elif isinstance(meta, Sequence) and not isinstance(meta, (str, bytes)):
        items = [_unwrap_meta(item) for item in meta]
        single_mode = False
    else:
        raise TypeError(
            f"Expected RenderSample, metadata dict, or sequence of them, got {type(meta).__name__}"
        )

    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    ann_id = 1
    schema_version = SCHEMA_VERSION

    for idx, item_meta in enumerate(items):
        cur_image_id = int(image_id) + idx
        schema_version = str(item_meta.get("schema_version", schema_version))
        page_w, page_h, systems_list = _ensure_system_and_staff_boxes(item_meta)
        resolved_name = (
            file_name
            if (single_mode and file_name)
            else str(item_meta.get("file_name") or f"image_{cur_image_id:06d}.png")
        )
        images.append(
            {
                "id": cur_image_id,
                "width": page_w,
                "height": page_h,
                "file_name": resolved_name,
            }
        )

        for sys_item in systems_list:
            sx0, sy0, sx1, sy1 = [float(v) for v in sys_item["bbox_xyxy"]]
            sw = round(max(0.0, sx1 - sx0), 2)
            sh = round(max(0.0, sy1 - sy0), 2)
            if sw > 0.0 and sh > 0.0:
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": cur_image_id,
                        "category_id": 1,
                        "bbox": [round(sx0, 2), round(sy0, 2), sw, sh],
                        "area": round(sw * sh, 2),
                        "iscrowd": 0,
                        "attributes": {
                            "system_index": int(sys_item.get("system_index", 0)),
                            "measure_start": int(sys_item.get("measure_start", 0)),
                            "measure_end": int(sys_item.get("measure_end", 0)),
                            "is_blank_prerule": bool(sys_item.get("is_blank_prerule", False)),
                        },
                    }
                )
                ann_id += 1

            for st in sys_item.get("staves", []):
                bx0, by0, bx1, by1 = [float(v) for v in st["bbox_xyxy"]]
                bw = round(max(0.0, bx1 - bx0), 2)
                bh = round(max(0.0, by1 - by0), 2)
                if bw > 0.0 and bh > 0.0:
                    annotations.append(
                        {
                            "id": ann_id,
                            "image_id": cur_image_id,
                            "category_id": 2,
                            "bbox": [round(bx0, 2), round(by0, 2), bw, bh],
                            "area": round(bw * bh, 2),
                            "iscrowd": 0,
                            "attributes": {
                                "system_index": int(sys_item.get("system_index", 0)),
                                "part_index": int(st.get("part_index", 0)),
                                "sp": float(st.get("sp", 16.0)),
                                "ctrl_pts": st.get("ctrl_pts", []),
                                "is_blank_prerule": bool(st.get("is_blank_prerule", False)),
                            },
                        }
                    )
                    ann_id += 1

    return {
        "info": {
            "description": "hw-score-sim synthetic handwritten sheet music annotations",
            "schema_version": schema_version,
        },
        "images": images,
        "annotations": annotations,
        "categories": [dict(c) for c in COCO_CATEGORIES],
    }


def to_yolo_labels(meta: Union[Dict[str, Any], RenderSample]) -> List[str]:
    """Convert a `RenderSample` or `RenderSample.meta` dict into normalized YOLO label lines.

    Classes:
      - `0`: `system`
      - `1`: `staff`
    Each line has the format: `class_id cx cy w h` with coordinates in `[0.0, 1.0]`.
    """
    resolved_meta = _unwrap_meta(meta)
    page_w, page_h, systems_list = _ensure_system_and_staff_boxes(resolved_meta)
    if page_w <= 0 or page_h <= 0:
        return []

    inv_w = 1.0 / float(page_w)
    inv_h = 1.0 / float(page_h)
    lines: List[str] = []

    def _append_box(class_id: int, box_xyxy: Sequence[float]) -> None:
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        bw = (x1 - x0) * inv_w
        bh = (y1 - y0) * inv_h
        if bw <= 0.0 or bh <= 0.0:
            return
        cx = _clamp((x0 + x1) * 0.5 * inv_w, 0.0, 1.0)
        cy = _clamp((y0 + y1) * 0.5 * inv_h, 0.0, 1.0)
        bw = _clamp(bw, 0.0, 1.0)
        bh = _clamp(bh, 0.0, 1.0)
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    for sys_item in systems_list:
        _append_box(0, sys_item["bbox_xyxy"])
        for st in sys_item.get("staves", []):
            _append_box(1, st["bbox_xyxy"])

    return lines


# ---------------------------------------------------------------------------
# Atomic Disk Export
# ---------------------------------------------------------------------------


def _atomic_tmp_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def _atomic_save_png(path: Path, image: Image.Image) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        image.save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def export_dataset_sample(
    sample: RenderSample,
    out_dir: Union[str, Path],
    stem: str,
    *,
    formats: Sequence[str] = ("json", "coco", "yolo", "musicxml"),
    image_id: int = 1,
) -> Dict[str, Any]:
    """Atomically write a `RenderSample` to disk (`*.tmp` + `os.replace`).

    Always writes `{stem}.png`, plus any requested formats from:
      - `"json"`     -> `{stem}.json`
      - `"coco"`     -> `{stem}.coco.json`
      - `"yolo"`     -> `{stem}.txt`
      - `"musicxml"` -> `{stem}_sys{idx:02d}.musicxml` (one per system slice)
    """
    valid_formats = {"json", "coco", "yolo", "musicxml", "canonical"}
    req_formats = tuple(str(f).lower() for f in formats)
    unknown = set(req_formats) - valid_formats
    if unknown:
        raise ValueError(f"Unsupported export format(s): {sorted(unknown)}. Valid: {sorted(valid_formats)}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: Dict[str, Any] = {}
    img_path = out_path / f"{stem}.png"
    _atomic_save_png(img_path, sample.image)
    written["image"] = str(img_path)

    if "json" in req_formats:
        json_path = out_path / f"{stem}.json"
        _atomic_write_text(json_path, json.dumps(_json_safe(sample.meta), indent=2))
        written["json"] = str(json_path)

    if "canonical" in req_formats:
        canon_path = out_path / f"{stem}.canonical.json"
        canon_row = to_canonical_row(sample.meta, image_path=str(img_path))
        _atomic_write_text(canon_path, json.dumps(_json_safe(canon_row), indent=2))
        written["canonical"] = str(canon_path)

    if "coco" in req_formats:
        coco_path = out_path / f"{stem}.coco.json"
        coco_payload = to_coco_annotations(sample.meta, image_id=image_id, file_name=img_path.name)
        _atomic_write_text(coco_path, json.dumps(coco_payload, indent=2))
        written["coco"] = str(coco_path)

    if "yolo" in req_formats:
        yolo_path = out_path / f"{stem}.txt"
        yolo_lines = to_yolo_labels(sample.meta)
        body = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
        _atomic_write_text(yolo_path, body)
        written["yolo"] = str(yolo_path)

    if "musicxml" in req_formats:
        mxml_paths: List[str] = []
        for idx, xml_str in enumerate(sample.musicxml_systems):
            mxml_path = out_path / f"{stem}_sys{idx:02d}.musicxml"
            _atomic_write_text(mxml_path, xml_str)
            mxml_paths.append(str(mxml_path))
        written["musicxml"] = mxml_paths

    return written


# ---------------------------------------------------------------------------
# PyTorch Dataset (Lazy-Torch) & HuggingFace Generator
# ---------------------------------------------------------------------------


def _select_scribe(
    scribes: Optional[
        Union[
            str,
            Dict[str, Any],
            Sequence[Union[str, Dict[str, Any]]],
            Callable[[int, int], Union[str, Dict[str, Any]]],
        ]
    ],
    index: int,
    item_seed: int,
    *,
    modern_era_ratio: float = 0.55,
    master_seed: int = 42,
) -> Union[str, Dict[str, Any]]:
    if scribes is None:
        from .sampler import ScribeSampler

        sampler = ScribeSampler(master_seed=int(master_seed), modern_era_ratio=float(modern_era_ratio))
        sampled_style, _ = sampler.sample(f"dataset_item_{index}", variant_idx=0)
        return sampled_style
    if isinstance(scribes, (str, dict)):
        return scribes
    if callable(scribes):
        return scribes(index, item_seed)
    seq = list(scribes)
    if not seq:
        raise ValueError("scribes sequence must not be empty")
    return seq[index % len(seq)]


class HandwrittenScoreDataset:
    """Lightweight, lazy-`torch` PyTorch-compatible Dataset for on-the-fly rendering.

    Does not import `torch` unless `return_tensors=True` is requested (or when wrapped in a
    PyTorch `DataLoader`, which only requires `__len__` and `__getitem__`).
    """

    def __init__(
        self,
        score_paths: Sequence[Union[str, Path, ParsedScore]],
        *,
        scribes: Optional[
            Union[
                str,
                Dict[str, Any],
                Sequence[Union[str, Dict[str, Any]]],
                Callable[[int, int], Union[str, Dict[str, Any]]],
            ]
        ] = None,
        seed: int = 42,
        page_w: int = 1650,
        page_h: int = 2200,
        max_parts: int = 52,
        modern_era_ratio: float = 0.55,
        include_musicxml: bool = True,
        return_tensors: bool = False,
        tmp_dir: Optional[Union[str, Path]] = None,
        transform: Optional[Callable[[RenderSample], Any]] = None,
    ) -> None:
        self.score_paths = list(score_paths)
        self.scribes = scribes
        self.seed = int(seed)
        self.page_w = int(page_w)
        self.page_h = int(page_h)
        self.max_parts = int(max_parts)
        self.modern_era_ratio = float(modern_era_ratio)
        self.include_musicxml = bool(include_musicxml)
        self.return_tensors = bool(return_tensors)
        self.tmp_dir = tmp_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.score_paths)

    def __getitem__(self, index: int) -> Any:
        if index < 0:
            index += len(self.score_paths)
        if index < 0 or index >= len(self.score_paths):
            raise IndexError(f"Dataset index {index} out of range for length {len(self.score_paths)}")

        item_seed = _derive_item_seed(self.seed, index)
        scribe = _select_scribe(
            self.scribes,
            index,
            item_seed,
            modern_era_ratio=self.modern_era_ratio,
            master_seed=self.seed,
        )
        sample = render_sample(
            self.score_paths[index],
            scribe,
            seed=item_seed,
            page_w=self.page_w,
            page_h=self.page_h,
            max_parts=self.max_parts,
            include_musicxml=self.include_musicxml,
            tmp_dir=self.tmp_dir,
        )

        if self.transform is not None:
            return self.transform(sample)

        if self.return_tensors:
            import numpy as np
            import torch  # Lazy import: only required when tensors are explicitly requested

            arr = np.asarray(sample.image, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            return {
                "image": img_tensor,
                "meta": sample.meta,
                "musicxml_systems": sample.musicxml_systems,
            }

        return sample


def to_hf_generator(
    score_paths: Sequence[Union[str, Path, ParsedScore]],
    *,
    scribes: Optional[
        Union[
            str,
            Dict[str, Any],
            Sequence[Union[str, Dict[str, Any]]],
            Callable[[int, int], Union[str, Dict[str, Any]]],
        ]
    ] = None,
    seed: int = 42,
    page_w: int = 1650,
    page_h: int = 2200,
    max_parts: int = 52,
    modern_era_ratio: float = 0.55,
    include_musicxml: bool = True,
    include_coco: bool = False,
    include_yolo: bool = False,
    tmp_dir: Optional[Union[str, Path]] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Generator yielding HuggingFace `datasets.Dataset.from_generator`-ready records.

    Usage with HuggingFace `datasets`::

        ds = datasets.Dataset.from_generator(
            to_hf_generator,
            gen_kwargs={"score_paths": paths, "seed": 42},
        )
    """
    limit = len(score_paths) if max_samples is None else min(len(score_paths), int(max_samples))
    for idx in range(limit):
        item_seed = _derive_item_seed(seed, idx)
        scribe = _select_scribe(
            scribes,
            idx,
            item_seed,
            modern_era_ratio=modern_era_ratio,
            master_seed=seed,
        )
        sample = render_sample(
            score_paths[idx],
            scribe,
            seed=item_seed,
            page_w=page_w,
            page_h=page_h,
            max_parts=max_parts,
            include_musicxml=include_musicxml,
            tmp_dir=tmp_dir,
        )
        record: Dict[str, Any] = {
            "image": sample.image,
            "score_source": str(sample.meta["source_path"]),
            "style": str(sample.meta["style"]),
            "seed": int(sample.meta["seed"]),
            "page_w": int(sample.meta["page_w"]),
            "page_h": int(sample.meta["page_h"]),
            "truncated": bool(sample.meta["truncated"]),
            "canonical_row_json": json.dumps(_json_safe(sample.meta["canonical_row"])),
            "meta_json": json.dumps(_json_safe(sample.meta)),
            "musicxml_systems": list(sample.musicxml_systems),
        }
        if include_coco:
            record["coco_json"] = json.dumps(to_coco_annotations(sample.meta, image_id=idx + 1))
        if include_yolo:
            record["yolo_labels"] = to_yolo_labels(sample.meta)
        yield record
