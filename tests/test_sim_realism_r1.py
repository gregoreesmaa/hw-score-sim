"""Unit tests for Sim-Realism Loop Round 1 upgrades.

Covers:
1. Borderless default on dense_landscape when scanner_border_mode == 'none'.
2. Physical ink mass, contrast & capillary edge feathering floors on weak/spindly styles.
3. Isotropic paper grain & macro illumination gradient on clean paper while keeping bright_white bright.
4. Tighter staff packing (sp >= 6.5 raw) and vertical pre-ruled fill on short scores.
"""
from __future__ import annotations

import numpy as np

from hw_score_sim.layout_quirks import make_manuscript_paper
from hw_score_sim.modern_presets import MODERN_PRESETS
from hw_score_sim.profile_resolver import (
    apply_dense_landscape_profile,
    resolve_page_and_expressive_profile,
)
from hw_score_sim.styles import get_style


def test_dense_landscape_borderless_by_default() -> None:
    base = get_style("wild_20c_ligeti_rapidograph_hairline")
    res = apply_dense_landscape_profile(base)
    assert float(res.get("scanner_margin_frac", 0.0)) == 0.0

    # Explicit scanner_margin_frac is still honored
    res_exp = apply_dense_landscape_profile(base, scanner_margin_frac=0.025)
    assert abs(float(res_exp["scanner_margin_frac"]) - 0.025) < 1e-6

    # Active scanner_border_mode gets a non-zero margin automatically
    res_bm = apply_dense_landscape_profile(dict(base, scanner_border_mode="asymmetric_dark"))
    assert 0.015 <= float(res_bm["scanner_margin_frac"]) <= 0.040


def test_physical_ink_mass_and_capillary_floor() -> None:
    # Historical 18c-19c iron-gall / dip-nib styles receive full archival physical realism floors
    bach_raw = get_style("bach_leipzig_late_quill")
    bach = {**bach_raw, **resolve_page_and_expressive_profile(bach_raw)}
    assert bach["stroke_scale"] >= 1.48
    assert 1.20 <= bach["notehead_scale"] <= 1.42
    assert 0.80 <= bach["notehead_aspect"] <= 1.22
    assert bach["notehead_fill_density"] >= 1.20
    assert 0.025 <= bach["ink_feather"] <= 0.066
    assert 0.38 <= bach["edge_crispness"] <= 0.59
    assert bach["rastrum_wobble"] >= 0.95
    assert 0.22 <= bach["staff_micro_gap_strength"] <= 0.36
    assert 0.58 <= bach["calligraphic_taper_strength"] <= 0.94
    assert bach["nib_anisotropy"] >= 0.42
    assert bach["beam_thickness_scale"] >= 1.40
    assert bach["staff_line_width_ratio"] >= 0.182
    assert bach["bar_width_var"] >= 0.19
    assert bach["stem_len_jitter_frac"] >= 0.10
    assert bach["ink_spatter_specks"] >= 45
    assert 0.015 <= bach["paper_illum_grad"] <= 0.035

    # Modern 20c-21c hairline & graphite pencil styles MUST NOT be forced into archival iron-gall!
    ligeti_raw = get_style("wild_20c_ligeti_rapidograph_hairline")
    ligeti = {**ligeti_raw, **resolve_page_and_expressive_profile(ligeti_raw)}
    assert ligeti["stroke_scale"] <= 0.65
    assert int(ligeti.get("ink_spatter_specks", 0) or 0) == 0
    assert ligeti.get("paper_laid_orientation") == "isotropic"

    evans_raw = get_style("hero_bill_evans_jazz_pencil")
    evans = {**evans_raw, **resolve_page_and_expressive_profile(evans_raw)}
    ir, ig, ib = evans["ink_rgb"]
    ilum = 0.299 * ir + 0.587 * ig + 0.114 * ib
    assert ilum >= 0.25, f"Graphite pencil luminance must stay true graphite, got {ilum:.3f}"
    assert int(evans.get("ink_spatter_specks", 0) or 0) == 0

    mahler = resolve_page_and_expressive_profile(get_style("wild_rom_mahler_conductor_blue"))
    assert mahler["notehead_aspect"] <= 1.22
    assert mahler["notehead_scale"] <= 1.42

    # Tablet stylus stays crisp
    tablet = resolve_page_and_expressive_profile(MODERN_PRESETS["modern_tablet_stylus"])
    assert float(tablet.get("ink_feather", 0.0)) <= 0.08


def test_variance_v5_anti_mode_collapse_across_234_styles() -> None:
    """VARIANCE.md v5 §3.2 hard CI guard: preserve hairline/chisel/bold nibs, graphite & modern wove."""
    from hw_score_sim.catalog import describe_style
    from hw_score_sim.modern_presets import get_modern_preset
    from hw_score_sim.styles import list_styles

    names = list_styles()
    n_hairline = 0
    n_chisel = 0
    n_bold = 0
    pencil_lums = []

    for name in names:
        desc = describe_style(name)
        raw = get_style(name)
        res = resolve_page_and_expressive_profile(raw)
        merged = {**raw, **res}

        ss = float(merged.get("stroke_scale", 1.0))
        nib_px = float(merged["nib_width_px"]) if merged.get("nib_width_px") is not None else ss * 2.0
        if nib_px <= 1.25:
            n_hairline += 1
        if nib_px >= 3.0:
            n_bold += 1
        if float(merged.get("nib_min_ratio", 0.7)) <= 0.42:
            n_chisel += 1

        if desc["era"] == "contemporary":
            assert int(merged.get("ink_spatter_specks", 0) or 0) == 0, f"{name} leaked archival spatter"
            assert float(merged.get("rastrum_wobble", 0.0)) == float(raw.get("rastrum_wobble", 0.0)), (
                f"{name} leaked forced rastrum_wobble"
            )

        if "pencil" in desc["implement"] or "pencil" in name.lower():
            ir, ig, ib = merged["ink_rgb"]
            pencil_lums.append(0.299 * ir + 0.587 * ig + 0.114 * ib)

    assert n_hairline / len(names) >= 0.10, f"Hairline share {n_hairline}/{len(names)} < 10%"
    assert n_chisel / len(names) >= 0.10, f"Chisel share {n_chisel}/{len(names)} < 10%"
    assert n_bold / len(names) >= 0.10, f"Bold share {n_bold}/{len(names)} < 10%"
    assert float(np.median(pencil_lums)) >= 0.24, f"Pencil median lum {np.median(pencil_lums):.3f} too dark"

    # Blue ballpoint preserves strong blue chroma
    bp = get_modern_preset("modern_ballpoint_blue", jitter=False)
    br, bg, bb = bp["ink_rgb"]
    assert bb > br + 0.15, f"Blue ballpoint lost blue chroma: {bp['ink_rgb']}"


def test_round10_era_isolated_calligraphy_and_modern_implement_physics() -> None:
    """Round 10A/10B strict isolation: archival clef calligraphy ONLY on 18c-19c; modern micro-physics ONLY on modern."""
    from hw_score_sim.modern_presets import get_modern_preset
    from hw_score_sim.stroke_engine import StrokeCanvas, draw_calligraphic_polyline

    bach_res = resolve_page_and_expressive_profile(get_style("bach_leipzig_late_quill"))
    assert 0.65 <= float(bach_res["archival_clef_calligraphy"]) <= 0.96
    assert float(bach_res["ink_pooling"]) >= 0.56
    assert float(bach_res["ink_mass"]) >= 0.50
    assert 0.28 <= float(bach_res["ink_granulation"]) <= 0.49
    assert 0.09 <= float(bach_res["ink_var"]) <= 0.16
    assert "ink_dip_period" not in bach_res
    assert 1.5 <= float(bach_res["system_slant_drift_deg"]) <= 3.1
    assert 0.55 <= float(bach_res["ledger_jitter_strength"]) <= 0.92
    assert float(bach_res["accidental_x_jitter_sp"]) >= 0.14
    assert 0.75 <= float(bach_res["beam_curve_px"]) <= 1.88
    assert 0.20 <= float(bach_res["quill_terminal_hook"]) <= 0.44
    assert 0.058 <= float(bach_res["archival_micro_grain"]) <= 0.086
    assert 0.22 <= float(bach_res["archival_ink_contrast_stretch"]) <= 0.40
    assert float(bach_res.get("archival_border_patina", 0.0) or 0.0) == 0.0
    assert 0.38 <= float(bach_res["edge_crispness"]) <= 0.59
    assert float(bach_res.get("glyph_tilt_jitter_deg", 0.0) or 0.0) == 0.0
    assert float(bach_res.get("pencil_tooth_skip", 0.0) or 0.0) == 0.0

    # Modern pencil gets granular paper-tooth skip + subtle casual drift/beam bow/tilt, NEVER archival bleed
    pen_raw = get_modern_preset("modern_pencil_hb", jitter=False)
    pen_res = resolve_page_and_expressive_profile(pen_raw)
    assert 0.45 <= float(pen_res["pencil_tooth_skip"]) <= 0.78
    assert 0.70 <= float(pen_res["system_slant_drift_deg"]) <= 1.65
    assert 0.25 <= float(pen_res["beam_curve_px"]) <= 0.88
    assert 2.0 <= float(pen_res["glyph_tilt_jitter_deg"]) <= 4.05
    assert 0.08 <= float(pen_res.get("stem_len_jitter_frac", 0.0) or 0.0) <= 0.20
    assert 0.020 <= float(pen_res.get("modern_paper_micro_grain", 0.0) or 0.0) <= 0.045
    assert float(pen_res.get("paper_mottle", 0.0) or 0.0) <= 0.031
    assert float(pen_res.get("paper_illum_grad", 0.0) or 0.0) <= 0.011
    assert float(pen_res.get("archival_clef_calligraphy", 0.0) or 0.0) == 0.0
    assert float(pen_res.get("quill_terminal_hook", 0.0) or 0.0) == 0.0
    assert float(pen_res.get("archival_micro_grain", 0.0) or 0.0) == 0.0
    assert float(pen_res.get("archival_border_patina", 0.0) or 0.0) == 0.0
    assert float(pen_res.get("archival_ink_contrast_stretch", 0.0) or 0.0) == 0.0
    assert float(pen_res.get("ledger_jitter_strength", 0.0) or 0.0) == 0.0
    assert int(pen_res.get("ink_spatter_specks", 0) or 0) == 0

    # Tablet stylus stays crisp with 0.0 slant drift, 0.0 beam bow, 0.0 glyph tilt, and 0.0 ledger jitter
    tab_res = resolve_page_and_expressive_profile(get_modern_preset("modern_tablet_stylus", jitter=False))
    assert float(tab_res.get("system_slant_drift_deg", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("beam_curve_px", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("glyph_tilt_jitter_deg", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("quill_terminal_hook", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("archival_micro_grain", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("archival_border_patina", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("archival_ink_contrast_stretch", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("ledger_jitter_strength", 0.0) or 0.0) == 0.0
    assert float(tab_res.get("archival_clef_calligraphy", 0.0) or 0.0) == 0.0

    # Modern ballpoint gets landing bead + dry-start micro-physics, NEVER archival clef calligraphy
    bp_raw = get_modern_preset("modern_ballpoint_blue", jitter=False)
    bp_res = resolve_page_and_expressive_profile(bp_raw)
    assert float(bp_res["ballpoint_glob_prob"]) >= 0.45
    assert float(bp_res.get("archival_clef_calligraphy", 0.0) or 0.0) == 0.0

    # Sharpie/marker gets ink-junction pooling, NEVER archival spatter
    sh_raw = get_style("nashville_session_sharpie")
    sh_res = resolve_page_and_expressive_profile(sh_raw)
    assert float(sh_res["ink_pooling"]) >= 0.42
    assert float(sh_res.get("archival_clef_calligraphy", 0.0) or 0.0) == 0.0

    # Smoke-test both new stroke_engine hooks deterministically
    pts = np.array([[20.0, 20.0], [80.0, 50.0], [140.0, 20.0]], dtype=np.float64)
    c1 = StrokeCanvas(180, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(5))
    c2 = StrokeCanvas(180, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(5))
    draw_calligraphic_polyline(c1, pts, (0.08, 0.06, 0.04), 3.0, {"archival_clef_calligraphy": 0.85, "nib_anisotropy": 0.55}, kind="clef")
    draw_calligraphic_polyline(c2, pts, (0.08, 0.06, 0.04), 3.0, {"archival_clef_calligraphy": 0.85, "nib_anisotropy": 0.55}, kind="clef")
    assert np.array_equal(c1.buf, c2.buf)

    cp1 = StrokeCanvas(180, 80, (0.97, 0.97, 0.96), rng=np.random.default_rng(6))
    cp2 = StrokeCanvas(180, 80, (0.97, 0.97, 0.96), rng=np.random.default_rng(6))
    draw_calligraphic_polyline(cp1, pts, (0.32, 0.33, 0.35), 2.2, {"implement": "pencil", "pencil_tooth_skip": 0.65}, kind="stem")
    draw_calligraphic_polyline(cp2, pts, (0.32, 0.33, 0.35), 2.2, {"implement": "pencil", "pencil_tooth_skip": 0.65}, kind="stem")
    assert np.array_equal(cp1.buf, cp2.buf)

    # Round 17A/18A/20A/22A: flag, rest, timesig, articulation, fermata, dynamic, tuplet, volta respond deterministically
    for k in ("flag", "rest", "timesig", "articulation", "fermata", "dynamic", "tuplet", "volta"):
        ca = StrokeCanvas(180, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(7))
        cb = StrokeCanvas(180, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(7))
        cc = StrokeCanvas(180, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(7))
        draw_calligraphic_polyline(ca, pts, (0.08, 0.06, 0.04), 3.0, {"archival_clef_calligraphy": 0.85, "nib_anisotropy": 0.55}, kind=k)
        draw_calligraphic_polyline(cb, pts, (0.08, 0.06, 0.04), 3.0, {"archival_clef_calligraphy": 0.85, "nib_anisotropy": 0.55}, kind=k)
        draw_calligraphic_polyline(cc, pts, (0.08, 0.06, 0.04), 3.0, {"archival_clef_calligraphy": 0.0, "nib_anisotropy": 0.55}, kind=k)
        assert np.array_equal(ca.buf, cb.buf), f"{k} non-deterministic"
        assert not np.array_equal(ca.buf, cc.buf), f"{k} did not respond to archival_clef_calligraphy"

    # Round 18A/18B: quill teardrop dots (historical) vs subtle oval (modern) vs pure circle (tablet)
    from hw_score_sim.expressive_glyphs import _quill_dot_params, draw_slur_variant
    from hw_score_sim.structural_glyphs import draw_barline_variant
    rx_h, ry_h, ang_h = _quill_dot_params(2.0, {"archival_clef_calligraphy": 0.85}, np.random.default_rng(8))
    assert rx_h / ry_h >= 1.12 and abs(ang_h) > 5.0
    rx_m, ry_m, _ = _quill_dot_params(2.0, {"glyph_tilt_jitter_deg": 3.0}, np.random.default_rng(8))
    assert 1.05 <= rx_m / ry_m <= 1.25
    rx_t, ry_t, ang_t = _quill_dot_params(2.0, {}, np.random.default_rng(8))
    assert rx_t == 2.0 and ry_t == 2.0 and ang_t == 0.0

    # Round 19A/19B: asymmetric slur/tie apex & hand-drawn repeat barline deterministic response
    cs1 = StrokeCanvas(220, 90, (0.96, 0.95, 0.93), rng=np.random.default_rng(9))
    cs2 = StrokeCanvas(220, 90, (0.96, 0.95, 0.93), rng=np.random.default_rng(9))
    cs0 = StrokeCanvas(220, 90, (0.96, 0.95, 0.93), rng=np.random.default_rng(9))
    draw_slur_variant(cs1, 20.0, 55.0, 200.0, 55.0, -1, 14.0, (0.08, 0.06, 0.04), {"archival_clef_calligraphy": 0.85}, np.random.default_rng(9), archetype="classic_tapered_arc")
    draw_slur_variant(cs2, 20.0, 55.0, 200.0, 55.0, -1, 14.0, (0.08, 0.06, 0.04), {"archival_clef_calligraphy": 0.85}, np.random.default_rng(9), archetype="classic_tapered_arc")
    draw_slur_variant(cs0, 20.0, 55.0, 200.0, 55.0, -1, 14.0, (0.08, 0.06, 0.04), {}, np.random.default_rng(9), archetype="classic_tapered_arc")
    assert np.array_equal(cs1.buf, cs2.buf) and not np.array_equal(cs1.buf, cs0.buf)

    cb1 = StrokeCanvas(120, 120, (0.96, 0.95, 0.93), rng=np.random.default_rng(10))
    cb0 = StrokeCanvas(120, 120, (0.96, 0.95, 0.93), rng=np.random.default_rng(10))
    draw_barline_variant(cb1, 60.0, 20.0, 96.0, 14.0, "repeat_end", "crisp_vertical", {"archival_clef_calligraphy": 0.85}, np.random.default_rng(10))
    draw_barline_variant(cb0, 60.0, 20.0, 96.0, 14.0, "repeat_end", "crisp_vertical", {}, np.random.default_rng(10))
    assert not np.array_equal(cb1.buf, cb0.buf)

    # Round 23A/23B: key-signature cadence & volta bracket deterministic response
    from hw_score_sim.structural_glyphs import draw_keysig_variant
    from hw_score_sim.expressive_glyphs import draw_arpeggio_variant, draw_grace_slash_variant
    ck1 = StrokeCanvas(180, 100, (0.96, 0.95, 0.93), rng=np.random.default_rng(11))
    ck0 = StrokeCanvas(180, 100, (0.96, 0.95, 0.93), rng=np.random.default_rng(11))
    yl = [30.0 + i * 10.0 for i in range(5)]
    draw_keysig_variant(ck1, 30.0, yl, 10.0, 3, "G", "classic_neat", {"archival_clef_calligraphy": 0.85}, np.random.default_rng(11))
    draw_keysig_variant(ck0, 30.0, yl, 10.0, 3, "G", "classic_neat", {}, np.random.default_rng(11))
    assert not np.array_equal(ck1.buf, ck0.buf)

    # Round 24A/24B: irregular arpeggio wave & grace slash deterministic response
    ca1 = StrokeCanvas(80, 140, (0.96, 0.95, 0.93), rng=np.random.default_rng(12))
    ca0 = StrokeCanvas(80, 140, (0.96, 0.95, 0.93), rng=np.random.default_rng(12))
    draw_arpeggio_variant(ca1, 40.0, 20.0, 120.0, 12.0, (0.08, 0.06, 0.04), {"archival_clef_calligraphy": 0.85}, np.random.default_rng(12), archetype="classic_wavy_roll")
    draw_arpeggio_variant(ca0, 40.0, 20.0, 120.0, 12.0, (0.08, 0.06, 0.04), {}, np.random.default_rng(12), archetype="classic_wavy_roll")
    assert not np.array_equal(ca1.buf, ca0.buf)

    cg1 = StrokeCanvas(80, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(13))
    cg0 = StrokeCanvas(80, 80, (0.96, 0.95, 0.93), rng=np.random.default_rng(13))
    draw_grace_slash_variant(cg1, 40.0, 40.0, 10.0, (0.08, 0.06, 0.04), {"archival_clef_calligraphy": 0.85}, np.random.default_rng(13))
    draw_grace_slash_variant(cg0, 40.0, 40.0, 10.0, (0.08, 0.06, 0.04), {}, np.random.default_rng(13))
    assert not np.array_equal(cg1.buf, cg0.buf)


def test_paper_macro_illum_and_bright_white_preserved() -> None:
    rng_a = np.random.default_rng(123)
    aged = make_manuscript_paper(
        512, 512, {"paper_type": "aged_rag", "paper_grain": 0.08, "paper_mottle": 0.12}, rng_a
    )
    assert 0.68 <= float(aged[:, :, 0].mean()) <= 0.88

    rng_w = np.random.default_rng(123)
    bright = make_manuscript_paper(
        512, 512, {"paper_type": "bright_white", "paper_grain": 0.04, "paper_mottle": 0.02}, rng_w
    )
    assert float(bright[:, :, 0].mean()) >= 0.92


def test_paper_laid_orientations_and_dark_historical_iron_gall() -> None:
    from hw_score_sim.profile_resolver import apply_historical_era_profile

    for orient in ("horizontal", "vertical", "isotropic"):
        p = make_manuscript_paper(
            256,
            256,
            {"paper_type": "aged_rag", "paper_grain": 0.09, "paper_mottle": 0.08, "paper_laid_orientation": orient},
            np.random.default_rng(7),
        )
        assert p.shape == (256, 256, 3)

    hist = apply_historical_era_profile(get_style("bach_leipzig_late_quill"))
    r, g, b = hist["ink_rgb"]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    assert 0.05 <= lum <= 0.19
    assert hist["stroke_opacity"] >= 0.92


def test_dry_rastrum_micro_gaps_and_calligraphic_taper() -> None:
    from hw_score_sim.stroke_engine import StrokeCanvas, draw_calligraphic_polyline, draw_staff_line

    c_solid = StrokeCanvas(300, 60, (0.95, 0.93, 0.88), rng=np.random.default_rng(42))
    c_gap = StrokeCanvas(300, 60, (0.95, 0.93, 0.88), rng=np.random.default_rng(42))
    draw_staff_line(c_solid, 10.0, 290.0, lambda x: np.full_like(x, 30.0, dtype=np.float64), (0.12, 0.10, 0.08), 2.2, {"staff_micro_gap_strength": 0.0})
    draw_staff_line(c_gap, 10.0, 290.0, lambda x: np.full_like(x, 30.0, dtype=np.float64), (0.12, 0.10, 0.08), 2.2, {"staff_micro_gap_strength": 0.70})
    row_solid = c_solid.buf[30, 20:280, :].mean(axis=1)
    row_gap = c_gap.buf[30, 20:280, :].mean(axis=1)
    # Micro-gap modulation increases horizontal luminance variance along the line while keeping it clearly visible
    assert float(row_gap.std()) > float(row_solid.std()) * 1.4
    assert float(row_gap.mean()) < 0.75

    # Calligraphic taper on beam & barline renders cleanly and deterministically
    pts = np.array([[20.0, 20.0], [220.0, 26.0]], dtype=np.float64)
    c_b1 = StrokeCanvas(260, 60, (0.95, 0.93, 0.88), rng=np.random.default_rng(9))
    c_b2 = StrokeCanvas(260, 60, (0.95, 0.93, 0.88), rng=np.random.default_rng(9))
    draw_calligraphic_polyline(c_b1, pts, (0.08, 0.07, 0.06), 5.0, {"calligraphic_taper_strength": 0.8, "nib_anisotropy": 0.5}, kind="beam")
    draw_calligraphic_polyline(c_b2, pts, (0.08, 0.07, 0.06), 5.0, {"calligraphic_taper_strength": 0.8, "nib_anisotropy": 0.5}, kind="beam")
    assert np.array_equal(c_b1.buf, c_b2.buf)
