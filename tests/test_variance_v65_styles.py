"""CPU unit tests for VARIANCE.md v6.5 Tier-1/Tier-2 BigBand, Copyist Shorthand
& Micro-Engraving Style Options in hw-score-sim (100% GT-invariant).

Covers all 9 parameterized style options:
  1. wavy_tacet_prob             — horizontal squiggly TACET line on full-tacet whole-rest bars
  2. winged_repeat_prob          — diagonal serif horns on repeat barline tips
  3. system_divider_prob         — bold '//' railroad-track system dividers in L/R inter-system margins
  4. old_quarter_rest_prob       — old-style reversed-eighth quarter rest allograph
  5. ornate_pedal_rosette_prob   — ornate floral rosette '*' piano pedal release
  6. courtesy_accidental_prob    — parenthesized '(♯)' / square-bracketed '[♮]' courtesy enclosures
  7. vs_page_turn_prob           — bottom-right italic 'V.S.' + curved page-turn arrow
  8. boxed_bar_num_prob          — boxed measure numbers (GT-safe)
  9. crossed_out_margin_bar_prob — lightly crossed-out extra bar stub strictly in margin (never touching GT)
"""

from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim import (
    expressive_glyphs,
    glyph_variants,
    manuscript_marks,
    ml_export,
    renderer,
    structural_glyphs,
    styles,
)
from hw_score_sim.sampler import ScribeSampler
from hw_score_sim.stroke_engine import StrokeCanvas


def _make_rich_v65_xml() -> str:
    """Build a compact 2-staff, 8-measure MusicXML 3.1 score exercising whole rests,
    quarter rests, accidentals, repeat barlines, and piano pedals across 2+ systems.
    """
    p1_measures: list[str] = []
    p2_measures: list[str] = []
    for m in range(1, 9):
        attrs1 = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        attrs2 = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>F</sign><line>4</line></clef></attributes>"
            if m == 1
            else ""
        )
        rep_l = (
            '<barline location="left"><bar-style>heavy-light</bar-style>'
            '<repeat direction="forward"/></barline>'
            if m in (1, 5)
            else ""
        )
        rep_r = (
            '<barline location="right"><bar-style>light-heavy</bar-style>'
            '<repeat direction="backward"/></barline>'
            if m in (4, 8)
            else ""
        )
        ped_s = (
            '<direction placement="below"><direction-type>'
            '<pedal type="start" line="yes" sign="yes"/></direction-type></direction>'
            if m in (1, 5)
            else ""
        )
        ped_e = (
            '<direction placement="below"><direction-type>'
            '<pedal type="stop" line="yes" sign="yes"/></direction-type></direction>'
            if m in (2, 6)
            else ""
        )
        if m in (2, 6):
            # Full-tacet whole-rest measure
            notes1 = "<note><rest/><duration>16</duration><voice>1</voice><type>whole</type></note>"
        else:
            notes1 = (
                "<note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch>"
                "<duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>"
                "<note><rest/><duration>4</duration><voice>1</voice><type>quarter</type></note>"
                "<note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch>"
                "<duration>4</duration><voice>1</voice><type>quarter</type><accidental>flat</accidental></note>"
                "<note><pitch><step>B</step><octave>4</octave></pitch>"
                "<duration>4</duration><voice>1</voice><type>quarter</type><accidental>natural</accidental></note>"
            )
        notes2 = (
            "<note><pitch><step>C</step><octave>3</octave></pitch>"
            "<duration>8</duration><voice>1</voice><type>half</type></note>"
            "<note><pitch><step>G</step><octave>3</octave></pitch>"
            "<duration>8</duration><voice>1</voice><type>half</type></note>"
        )
        p1_measures.append(f'<measure number="{m}">{rep_l}{attrs1}{notes1}{rep_r}</measure>')
        p2_measures.append(f'<measure number="{m}">{rep_l}{attrs2}{ped_s}{notes2}{ped_e}{rep_r}</measure>')

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        "<work><work-title>Variance V6.5 BigBand Copyist Suite</work-title></work>"
        "<part-list>"
        '<score-part id="P1"><part-name>Lead</part-name></score-part>'
        '<score-part id="P2"><part-name>Bass</part-name></score-part>'
        "</part-list>"
        f'<part id="P1">{"".join(p1_measures)}</part>'
        f'<part id="P2">{"".join(p2_measures)}</part>'
        "</score-partwise>"
    )


def _base_style(**overrides: float) -> dict:
    st = dict(styles.get_style("baroque_quill_neat"))
    st.update(overrides)
    return st


# ---------------------------------------------------------------------------
# 1. Direct Glyph-Level Tests (Clean Render + Determinism + Pixel Delta)
# ---------------------------------------------------------------------------


def test_wavy_tacet_line_glyph_and_full_page_gt_invariance() -> None:
    # Direct glyph test + determinism
    c1 = StrokeCanvas(300, 120, (0.96, 0.94, 0.90), rng=np.random.default_rng(11))
    c2 = StrokeCanvas(300, 120, (0.96, 0.94, 0.90), rng=np.random.default_rng(11))
    st = _base_style()
    glyph_variants.draw_wavy_tacet_line(c1, 40.0, 260.0, lambda _x: 60.0, 14.0, (0.1, 0.1, 0.1), st, np.random.default_rng(7))
    glyph_variants.draw_wavy_tacet_line(c2, 40.0, 260.0, lambda _x: 60.0, 14.0, (0.1, 0.1, 0.1), st, np.random.default_rng(7))
    assert np.array_equal(c1.to_uint8(), c2.to_uint8())
    assert int((c1.to_uint8().mean(axis=2) < 200).sum()) > 120

    # End-to-end full-page render preserves whole-rest GT identically
    xml = _make_rich_v65_xml()
    s_off = ml_export.render_sample(xml, _base_style(wavy_tacet_prob=0.0), seed=42, page_w=1000, page_h=1200, include_musicxml=True)
    s_on = ml_export.render_sample(xml, _base_style(wavy_tacet_prob=1.0), seed=42, page_w=1000, page_h=1200, include_musicxml=True)
    s_on2 = ml_export.render_sample(xml, _base_style(wavy_tacet_prob=1.0), seed=42, page_w=1000, page_h=1200, include_musicxml=True)

    assert np.array_equal(np.asarray(s_on.image), np.asarray(s_on2.image))
    assert not np.array_equal(np.asarray(s_off.image), np.asarray(s_on.image))
    assert s_on.meta["layer3_counts"]["wavy_tacet_bars"] >= 2
    assert s_off.meta["layer3_counts"]["wavy_tacet_bars"] == 0
    assert s_off.musicxml_systems == s_on.musicxml_systems
    assert len(s_on.musicxml_systems) >= 1


@pytest.mark.parametrize("kind", ("repeat_start", "repeat_end", "repeat_both"))
def test_winged_repeat_barlines_glyph_and_determinism(kind: str) -> None:
    st_off = _base_style(winged_repeat_prob=0.0)
    st_on = _base_style(winged_repeat_prob=1.0)
    c_off = StrokeCanvas(180, 180, (0.96, 0.94, 0.90), rng=np.random.default_rng(21))
    c_on1 = StrokeCanvas(180, 180, (0.96, 0.94, 0.90), rng=np.random.default_rng(21))
    c_on2 = StrokeCanvas(180, 180, (0.96, 0.94, 0.90), rng=np.random.default_rng(21))

    structural_glyphs.draw_barline_variant(c_off, 90.0, 50.0, 130.0, 14.0, kind, "crisp_vertical", st_off, np.random.default_rng(31))
    structural_glyphs.draw_barline_variant(c_on1, 90.0, 50.0, 130.0, 14.0, kind, "crisp_vertical", st_on, np.random.default_rng(31))
    structural_glyphs.draw_barline_variant(c_on2, 90.0, 50.0, 130.0, 14.0, kind, "crisp_vertical", st_on, np.random.default_rng(31))

    img_off = c_off.to_uint8()
    img_on1 = c_on1.to_uint8()
    img_on2 = c_on2.to_uint8()
    assert np.array_equal(img_on1, img_on2)
    # Wings add ink strictly outside [y_top, y_bot] (above y=48 and below y=132)
    above_delta = int((img_on1[:48, :, :].mean(axis=2) < 200).sum()) - int((img_off[:48, :, :].mean(axis=2) < 200).sum())
    below_delta = int((img_on1[132:, :, :].mean(axis=2) < 200).sum()) - int((img_off[132:, :, :].mean(axis=2) < 200).sum())
    assert above_delta > 10, f"Expected top wing ink for {kind}, got delta={above_delta}"
    assert below_delta > 10, f"Expected bottom wing ink for {kind}, got delta={below_delta}"


def test_old_reversed_eighth_quarter_rest_and_determinism() -> None:
    st_on = _base_style(old_quarter_rest_prob=1.0)
    st_off = _base_style(old_quarter_rest_prob=0.0, force_rest_archetype="lightning_z")
    c_off = StrokeCanvas(120, 120, (0.96, 0.94, 0.90), rng=np.random.default_rng(5))
    c_on1 = StrokeCanvas(120, 120, (0.96, 0.94, 0.90), rng=np.random.default_rng(5))
    c_on2 = StrokeCanvas(120, 120, (0.96, 0.94, 0.90), rng=np.random.default_rng(5))

    glyph_variants.draw_rest(c_off, "quarter", 60.0, 60.0, 15.0, (0.1, 0.1, 0.1), st_off, np.random.default_rng(9))
    glyph_variants.draw_rest(c_on1, "quarter", 60.0, 60.0, 15.0, (0.1, 0.1, 0.1), st_on, np.random.default_rng(9))
    glyph_variants.draw_rest(c_on2, "quarter", 60.0, 60.0, 15.0, (0.1, 0.1, 0.1), st_on, np.random.default_rng(9))

    assert np.array_equal(c_on1.to_uint8(), c_on2.to_uint8())
    assert not np.array_equal(c_off.to_uint8(), c_on1.to_uint8())
    assert int((c_on1.to_uint8().mean(axis=2) < 200).sum()) > 35


def test_ornate_pedal_rosette_glyph_and_full_page() -> None:
    c1 = StrokeCanvas(100, 100, (0.96, 0.94, 0.90), rng=np.random.default_rng(13))
    c2 = StrokeCanvas(100, 100, (0.96, 0.94, 0.90), rng=np.random.default_rng(13))
    st = _base_style()
    expressive_glyphs.draw_ornate_pedal_rosette(c1, 50.0, 50.0, 16.0, (0.1, 0.1, 0.1), st, np.random.default_rng(17))
    expressive_glyphs.draw_ornate_pedal_rosette(c2, 50.0, 50.0, 16.0, (0.1, 0.1, 0.1), st, np.random.default_rng(17))
    assert np.array_equal(c1.to_uint8(), c2.to_uint8())
    assert int((c1.to_uint8().mean(axis=2) < 200).sum()) > 45

    xml = _make_rich_v65_xml()
    s_on = ml_export.render_sample(xml, _base_style(ornate_pedal_rosette_prob=1.0), seed=55, page_w=1000, page_h=1200, include_musicxml=True)
    s_on2 = ml_export.render_sample(xml, _base_style(ornate_pedal_rosette_prob=1.0), seed=55, page_w=1000, page_h=1200, include_musicxml=True)
    assert np.array_equal(np.asarray(s_on.image), np.asarray(s_on2.image))
    assert s_on.meta["layer3_counts"]["ornate_pedal_rosettes"] >= 1


# ---------------------------------------------------------------------------
# 2. Full-Page Tests for Dividers, Courtesy Accidentals & Copyist Margin Distractors
# ---------------------------------------------------------------------------


def test_system_divider_prob_courtesy_accidentals_and_vs_page_turn() -> None:
    xml = _make_rich_v65_xml()
    s_base = ml_export.render_sample(xml, _base_style(), seed=88, page_w=950, page_h=1300, include_musicxml=True)
    s_v65 = ml_export.render_sample(
        xml,
        _base_style(
            system_divider_prob=1.0,
            courtesy_accidental_prob=1.0,
            vs_page_turn_prob=1.0,
            winged_repeat_prob=1.0,
        ),
        seed=88,
        page_w=950,
        page_h=1300,
        include_musicxml=True,
    )
    s_v65_rep = ml_export.render_sample(
        xml,
        _base_style(
            system_divider_prob=1.0,
            courtesy_accidental_prob=1.0,
            vs_page_turn_prob=1.0,
            winged_repeat_prob=1.0,
        ),
        seed=88,
        page_w=950,
        page_h=1300,
        include_musicxml=True,
    )

    assert np.array_equal(np.asarray(s_v65.image), np.asarray(s_v65_rep.image))
    assert not np.array_equal(np.asarray(s_base.image), np.asarray(s_v65.image))
    assert s_v65.meta["style_metadata"]["system_divider_mode"] == "left_right"
    assert s_v65.meta["layer3_counts"].get("system_dividers", 0) >= 2
    assert s_v65.meta["layer3_counts"]["courtesy_accidental_brackets"] >= 3
    assert s_v65.meta["layer3_counts"]["vs_page_turns"] == 1
    assert "volti_subito" in s_v65.meta.get("m10_distractors", [])
    assert s_base.musicxml_systems == s_v65.musicxml_systems


def test_boxed_bar_num_and_crossed_out_margin_bar_gt_safe() -> None:
    xml = _make_rich_v65_xml()
    st = _base_style(boxed_bar_num_prob=1.0, crossed_out_margin_bar_prob=1.0)
    s1 = ml_export.render_sample(xml, st, seed=103, page_w=1050, page_h=1450, include_musicxml=True)
    s2 = ml_export.render_sample(xml, st, seed=103, page_w=1050, page_h=1450, include_musicxml=True)
    assert np.array_equal(np.asarray(s1.image), np.asarray(s2.image))

    marks = s1.meta.get("manuscript_marks", [])
    boxed_mnums = [m for m in marks if m.get("layer") == "measure_numbers" and m.get("substyle") == "boxed"]
    margin_bars = [m for m in marks if m.get("kind") == "crossed_out_margin_bar"]
    assert len(boxed_mnums) >= 1, f"Expected boxed measure numbers, got marks={marks}"
    assert len(margin_bars) == 1, f"Expected 1 crossed-out margin bar stub, got {margin_bars}"
    assert margin_bars[0].get("text") is None

    # Verify crossed-out margin bar stub NEVER overlaps any real GT staff/measure box
    mb = margin_bars[0]["bbox_xyxy"]
    for sys_gt in s1.meta.get("systems", []):
        for st_gt in sys_gt.get("staves", []):
            sx0 = float(st_gt["x_left"])
            sx1 = float(st_gt["x_right"])
            sy_c = float(st_gt["y_center"])
            sp = float(st_gt["sp"])
            sy0 = sy_c - 2.0 * sp
            sy1 = sy_c + 2.0 * sp
            overlaps = (mb[0] < sx1) and (mb[2] > sx0) and (mb[1] < sy1) and (mb[3] > sy0)
            assert not overlaps, f"Margin bar {mb} overlapped real GT staff {(sx0, sy0, sx1, sy1)}"


# ---------------------------------------------------------------------------
# 3. Preset Randomization & Validation Contracts
# ---------------------------------------------------------------------------


def test_v65_style_defaults_randomized_and_validated() -> None:
    expected_keys = tuple(styles.VARIANCE_V65_STYLE_DEFAULTS.keys())
    assert len(expected_keys) == 9

    # sample_random_scribe populates all 9 keys with conservative probabilities in [0, 1]
    rnd_st = styles.sample_random_scribe(rng=np.random.default_rng(2026))
    for k in expected_keys:
        assert k in rnd_st, f"Missing {k} in sample_random_style"
        assert 0.0 <= float(rnd_st[k]) <= 1.0

    # ScribeSampler populates all 9 keys deterministically
    sampler = ScribeSampler(master_seed=2026)
    st_a, seed_a = sampler.sample("v65_score_0", 0)
    st_b, seed_b = sampler.sample("v65_score_0", 0)
    assert seed_a == seed_b
    for k in expected_keys:
        assert k in st_a, f"Missing {k} in ScribeSampler.sample"
        assert st_a[k] == st_b[k]
        assert 0.0 <= float(st_a[k]) <= 1.0

    # validate_style clamps out-of-range values cleanly
    clamped = styles.validate_style(_base_style(wavy_tacet_prob=2.5, winged_repeat_prob=-0.4))
    assert clamped["wavy_tacet_prob"] == 1.0
    assert clamped["winged_repeat_prob"] == 0.0
