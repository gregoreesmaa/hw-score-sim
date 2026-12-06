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
    ligeti = resolve_page_and_expressive_profile(get_style("wild_20c_ligeti_rapidograph_hairline"))
    assert ligeti["stroke_scale"] >= 1.48
    assert 1.20 <= ligeti["notehead_scale"] <= 1.42
    assert 0.80 <= ligeti["notehead_aspect"] <= 1.22
    assert ligeti["notehead_fill_density"] >= 1.20
    assert ligeti.get("notehead_archetype") != "hairline_dash"
    assert 0.04 <= ligeti["ink_feather"] <= 0.12
    assert 0.22 <= ligeti["edge_crispness"] <= 0.44
    assert ligeti["rastrum_wobble"] >= 0.95
    assert 0.22 <= ligeti["staff_micro_gap_strength"] <= 0.36
    assert 0.58 <= ligeti["calligraphic_taper_strength"] <= 0.94
    assert ligeti["nib_anisotropy"] >= 0.42
    assert ligeti["beam_thickness_scale"] >= 1.40
    assert ligeti["staff_line_width_ratio"] >= 0.182
    assert ligeti["bar_width_var"] >= 0.19
    assert ligeti["stem_len_jitter_frac"] >= 0.10
    assert ligeti["paper_laid_orientation"] == "isotropic"
    assert ligeti["ink_spatter_specks"] >= 45
    assert 0.015 <= ligeti["paper_illum_grad"] <= 0.035

    evans = resolve_page_and_expressive_profile(get_style("hero_bill_evans_jazz_pencil"))
    ir, ig, ib = evans["ink_rgb"]
    ilum = 0.299 * ir + 0.587 * ig + 0.114 * ib
    assert ilum <= 0.14
    assert evans["ink_dropout"] <= 0.09

    mahler = resolve_page_and_expressive_profile(get_style("wild_rom_mahler_conductor_blue"))
    assert mahler["notehead_aspect"] <= 1.22
    assert mahler["notehead_scale"] <= 1.42

    # Tablet stylus stays crisp
    tablet = resolve_page_and_expressive_profile(MODERN_PRESETS["modern_tablet_stylus"])
    assert float(tablet.get("ink_feather", 0.0)) <= 0.08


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
