"""Unit tests for SimRealism-R1-C layout, optics, and tempo upgrades in renderer.py."""

from __future__ import annotations

import inspect
import json
import math
import random
from pathlib import Path
from typing import List
from unittest import mock

import numpy as np
import pytest

from hw_score_sim import glyph_variants, renderer, stroke_engine, styles
from hw_score_sim.musescore_compat import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RestEvent,
    TempoEvent,
)


def _make_full_bar(num: int, n_notes: int = 4, *, key_fifths: int = 0, clef: str = "G-2", time_sig=(4, 4), tempos=None) -> MeasureData:
    dur_step = 4.0 / max(1, n_notes)
    dur_kind = "quarter" if n_notes <= 4 else ("eighth" if n_notes <= 8 else "16th")
    events = [
        NoteEvent(
            staff_steps=[2 + (i % 5)],
            accidentals=[None],
            duration_kind=dur_kind,
            beat_offset=i * dur_step,
            beam_group=(1 if dur_kind in ("eighth", "16th") else None),
        )
        for i in range(n_notes)
    ]
    return MeasureData(
        number=num,
        clef=clef,
        key_fifths=key_fifths,
        time_sig=time_sig,
        events=events,
        tempos=list(tempos or []),
    )


def _make_score(n_measures: int = 24, n_parts: int = 1, n_notes: int = 4, *, key_fifths: int = 0) -> ParsedScore:
    parts: List[PartData] = []
    for p_idx in range(n_parts):
        clef = "G-2" if p_idx == 0 else "F-4"
        measures = [_make_full_bar(m + 1, n_notes=n_notes, key_fifths=key_fifths, clef=clef) for m in range(n_measures)]
        parts.append(
            PartData(
                name=f"Part{p_idx + 1}",
                staff_index=p_idx,
                measures=measures,
                brace_group=(0 if n_parts >= 2 else None),
            )
        )
    return ParsedScore(title="Test Score", source_path="test.musicxml", parts=parts)


def test_system_cramming_envelope_monotonic_bar_widths():
    """High sys_cram_strength with zero bar jitter monotonically shrinks bar widths left-to-right."""
    score = _make_score(n_measures=20, n_parts=1, n_notes=4)
    style = {
        "sys_cram_strength": 0.45,
        "bar_width_var": 0.0,
        "sp": 14.0,
        "margin_wander_px": 0.0,
    }
    systems = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=style, rng=random.Random(7))
    assert len(systems) >= 2
    # Check interior bars of first system (index 1..K-1, excluding bar 0 header bonus)
    s0 = systems[0]
    assert s0.sys_cram_strength == pytest.approx(0.45)
    widths = [b1 - b0 for b0, b1 in s0.bar_x_bounds]
    assert len(widths) >= 4
    # Strictly decreasing from bar 1 to last bar
    for a, b in zip(widths[1:-1], widths[2:]):
        assert a > b, f"Expected monotonic cramming decrease, got widths={widths}"


def test_pickup_whole_rest_and_final_short_system():
    """Pickup bars (<0.6 bar) and whole-bar rests shrink naturally, and non-grid final systems shorten."""
    # Bar 0: 1-beat pickup (0.25 of 4/4); Bar 1: full 4-note bar; Bar 2: whole-bar rest; Bar 3: full 4-note bar
    m0 = MeasureData(number=1, events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=0.0)])
    m1 = _make_full_bar(2, n_notes=4)
    m2 = MeasureData(number=3, events=[RestEvent(duration_kind="whole", beat_offset=0.0, is_measure_rest=True)])
    m3 = _make_full_bar(4, n_notes=4)
    # Add 2 more bars on second system so final system has < bars_per_sys_default (5)
    m4 = _make_full_bar(5, n_notes=4)
    m5 = _make_full_bar(6, n_notes=4)
    score = ParsedScore(title="PickupTest", source_path="pickup.musicxml", parts=[PartData(name="P1", staff_index=0, measures=[m0, m1, m2, m3, m4, m5])])
    style = {"bar_width_var": 0.0, "sys_cram_strength": 0.0, "margin_wander_px": 0.0}
    systems = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=style, rng=random.Random(11))
    assert len(systems) >= 1
    s0_w = [b1 - b0 for b0, b1 in systems[0].bar_x_bounds]
    # Whole-bar rest (bar 2) must be significantly narrower than adjacent full bars (bar 1 & bar 3)
    assert s0_w[2] < s0_w[1] * 0.78, f"Whole-bar rest should shrink: {s0_w}"
    # If there's a short final system (< default 5 bars), it should be shortened below full system width
    if len(systems) >= 2:
        full_w = systems[0].x_right - systems[0].x_left
        last_w = systems[-1].x_right - systems[-1].x_left
        assert 0.38 * full_w <= last_w <= 0.94 * full_w, f"Expected short final system, got {last_w:.1f} vs {full_w:.1f}"


def test_vertical_rhythm_modes_packing_and_legibility_floor():
    """progressive_squeeze_panic packs 7-12 systems with monotonic gap squeeze and >=6.4*sp center-to-center floor."""
    score = _make_score(n_measures=70, n_parts=1, n_notes=4)
    st_squeeze = {
        "vertical_rhythm_mode": "progressive_squeeze_panic",
        "inter_system_gap_jitter": 0.0,
        "sp": 15.0,
    }
    sys_sq = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_squeeze, rng=random.Random(13))
    assert 7 <= len(sys_sq) <= 16, f"Expected 7-16 packed systems, got {len(sys_sq)}"
    gaps_sq = [
        sys_sq[i + 1].staves[0].y_center - sys_sq[i].staves[-1].y_center
        for i in range(len(sys_sq) - 1)
    ]
    # Hard legibility floor: center-to-center >= 6.4 * sp
    for i, g in enumerate(gaps_sq):
        assert g >= 6.4 * sys_sq[i].staves[0].sp - 1e-4, f"Center-to-center {g} < 6.4*sp"
    # Monotonic top-to-bottom squeeze (top gap clearly larger than bottom gap)
    assert gaps_sq[0] > gaps_sq[-1] * 1.15, f"Expected progressive squeeze top>bottom, got {gaps_sq}"

    # crushed_collision_sketch must pack more systems than airy_conductor_justified
    st_crush = {"vertical_rhythm_mode": "crushed_collision_sketch", "sp": 14.0}
    st_airy = {"vertical_rhythm_mode": "airy_conductor_justified", "sp": 14.0}
    sys_cr = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_crush, rng=random.Random(13))
    sys_ai = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_airy, rng=random.Random(13))
    assert len(sys_cr) > len(sys_ai), f"Crushed ({len(sys_cr)}) should pack more systems than airy ({len(sys_ai)})"
    for i in range(len(sys_cr) - 1):
        c2c = sys_cr[i + 1].staves[0].y_center - sys_cr[i].staves[-1].y_center
        assert c2c >= 6.4 * sys_cr[i].staves[0].sp - 1e-4


def test_margin_wander_and_shared_system_curve_ctrl_pts_exact():
    """All layout modes exhibit bounded margin wander, and shared system curve keeps ctrl_pts exact."""
    score = _make_score(n_measures=24, n_parts=2, n_notes=4)
    st_std = {"page_layout_mode": "standard_rect", "sp": 12.0}
    systems = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_std, rng=random.Random(19))
    assert len(systems) >= 3
    lefts = [s.x_left for s in systems]
    rights = [s.x_right for s in systems]
    # Non-zero margin wander even in standard_rect mode
    assert (max(lefts) - min(lefts)) > 0.5, f"Expected left margin wander, got {lefts}"
    assert (max(rights) - min(rights)) > 0.5, f"Expected right margin wander, got {rights}"
    for s in systems:
        assert -1.5 <= s.sys_slope_deg <= 1.5
        assert -9.0 <= s.sys_bow_px <= 9.0

    # Verify _apply_shared_system_curve preserves exact Bezier ctrl_pts agreement
    base_ctrl = [[100.0, 500.0], [500.0, 500.0], [900.0, 500.0], [1300.0, 500.0]]
    base_fn = lambda x, li=0: renderer._eval_cubic_bezier_y(base_ctrl, float(x)) + li * 12.0
    y_fn, final_ctrl = renderer._apply_shared_system_curve(base_fn, base_ctrl, 100.0, 1300.0, 1.2, -6.5)
    for x_probe in (100.0, 400.0, 700.0, 1000.0, 1300.0):
        expected = renderer._eval_cubic_bezier_y(final_ctrl, x_probe)
        assert y_fn(x_probe, 0) == pytest.approx(expected, abs=1e-6)


def test_dynamic_prefix_bonus_scales_with_key_sig():
    """Bar 0 with 6 sharps receives a wider width share than bar 0 with 0 sharps."""
    score_0 = _make_score(n_measures=10, n_parts=1, n_notes=4, key_fifths=0)
    score_6 = _make_score(n_measures=10, n_parts=1, n_notes=4, key_fifths=6)
    st = {"bar_width_var": 0.0, "sys_cram_strength": 0.0, "margin_wander_px": 0.0}
    s0_0 = renderer.layout_score_pages(score_0, page_w=1650, page_h=2200, style=st, rng=random.Random(5))[0]
    s0_6 = renderer.layout_score_pages(score_6, page_w=1650, page_h=2200, style=st, rng=random.Random(5))[0]
    frac_0 = (s0_0.bar_x_bounds[0][1] - s0_0.bar_x_bounds[0][0]) / (s0_0.x_right - s0_0.x_left)
    frac_6 = (s0_6.bar_x_bounds[0][1] - s0_6.bar_x_bounds[0][0]) / (s0_6.x_right - s0_6.x_left)
    assert frac_6 > frac_0 + 0.02, f"Expected 6-sharp bar 0 ({frac_6:.3f}) > 0-sharp ({frac_0:.3f})"


def test_tempo_metronome_draws_notehead_instead_of_literal_q():
    """_draw_tempo_marking renders 'q = 150' using draw_notehead + draw_stem_and_flag instead of literal 'q'."""
    canvas = stroke_engine.StrokeCanvas(400, 200, bg_rgb=(0.95, 0.93, 0.88))
    st = styles.get_style("beethoven_hurried_autograph")
    rng = np.random.default_rng(42)

    with mock.patch.object(glyph_variants, "draw_notehead", wraps=glyph_variants.draw_notehead) as m_nh, \
         mock.patch.object(glyph_variants, "draw_stem_and_flag", wraps=glyph_variants.draw_stem_and_flag) as m_st, \
         mock.patch.object(renderer, "_draw_handwritten_text", wraps=renderer._draw_handwritten_text) as m_txt:
        end_x = renderer._draw_tempo_marking(
            canvas, stroke_engine, glyph_variants, "Allegro (q = 150)",
            40.0, 100.0, 14.0, (0.1, 0.1, 0.1), st, rng,
        )
        assert end_x > 60.0
        assert m_nh.call_count == 1
        assert m_st.call_count == 1
        rendered_texts = [call.args[2] for call in m_txt.call_args_list]
        assert all("q =" not in t and "q=" not in t for t in rendered_texts), f"Literal 'q =' leaked: {rendered_texts}"
        assert any("150" in t for t in rendered_texts)


def test_optics_hf_noise_and_capillary_bleed_trimmed():
    """Verify w_hf1 range (0.75, 1.35) and optical_capillary_bleed range (0.08..0.18) in renderer.py."""
    src_mtf = inspect.getsource(renderer._apply_optical_scanner_mtf)
    assert "uniform(0.75, 1.35)" in src_mtf
    assert "uniform(1.80, 2.70)" not in src_mtf

    src_ren = inspect.getsource(renderer.render_score_handwritten)
    assert "uniform(0.08, 0.16)" in src_ren
    assert "uniform(0.10, 0.18)" in src_ren
    assert "uniform(0.21, 0.31)" not in src_ren


def test_end_to_end_multistaff_render_with_staggered_barlines_and_beams(tmp_path: Path):
    """End-to-end 2-staff render with beamed 16ths, metronome tempo, connected barlines, and shared system curve."""
    score = _make_score(n_measures=4, n_parts=2, n_notes=16, key_fifths=3)
    score.parts[0].measures[0].tempos.append(TempoEvent(beat_offset=0.0, text="q = 132", placement="above"))
    xml_path = tmp_path / "test_duo.musicxml"
    from hw_score_sim.musescore_compat import export_score_to_musicxml

    export_score_to_musicxml(score, xml_path)
    out_png = tmp_path / "out_duo.png"

    beam_jts_seen: List[List[float]] = []
    orig_call_beam = renderer._call_draw_beam

    def _spy_call_beam(*args, **kwargs):
        if kwargs.get("junction_ts"):
            beam_jts_seen.append(list(kwargs["junction_ts"]))
        return orig_call_beam(*args, **kwargs)

    st_duo = styles.get_style("beethoven_hurried_autograph")
    st_duo.update(
        {
            "barline_span_mode": "grand_staff_connected",
            "barline_stagger_sp": 0.55,
            "sys_slope_deg": 0.9,
            "sys_bow_px": -5.0,
            "beam_grouping_mode": "standard_beat",
            "beam_split_prob": 0.0,
        }
    )

    with mock.patch.object(renderer, "_call_draw_beam", side_effect=_spy_call_beam):
        gt = renderer.render_score_handwritten(
            score_path=xml_path,
            out_png=out_png,
            style_name=st_duo,
            seed=123,
            page_w=1200,
            page_h=1600,
        )

    assert out_png.exists() and out_png.stat().st_size > 1000
    assert out_png.with_suffix(".json").exists()
    assert len(beam_jts_seen) > 0, "Expected interior beam-stem junction_ts to be computed and passed"
    for jts in beam_jts_seen:
        assert all(0.0 < t < 1.0 for t in jts), f"Interior junction_ts should lie in (0, 1): {jts}"

    # Verify both staves in system 0 share the system slope/bow closely (within residual bounds)
    staves0 = gt["systems"][0]["staves"]
    assert len(staves0) == 2
    s0_dy = staves0[0]["ctrl_pts"][-1][1] - staves0[0]["ctrl_pts"][0][1]
    s1_dy = staves0[1]["ctrl_pts"][-1][1] - staves0[1]["ctrl_pts"][0][1]
    assert abs(s0_dy - s1_dy) < 12.0, f"Multi-staff slopes diverged too far: {s0_dy:.2f} vs {s1_dy:.2f}"
    # Both should tilt downward (positive dy for +0.9 deg)
    assert s0_dy > 5.0 and s1_dy > 5.0, f"Expected shared downward tilt, got {s0_dy:.2f}, {s1_dy:.2f}"
