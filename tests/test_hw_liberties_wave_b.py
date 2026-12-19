"""Integration & regression tests for Wave B Handwritten Stylistic Liberties (styles + renderer + bug fixes)."""

from __future__ import annotations

from pathlib import Path
import random
from unittest import mock

import numpy as np
from PIL import Image
import pytest

from hw_score_sim import (
    expressive_glyphs,
    glyph_variants,
    layout_quirks,
    manuscript_marks,
    musescore_compat,
    renderer,
    stroke_engine,
    structural_glyphs,
    styles,
)
from hw_score_sim.musescore_compat import (
    DynamicEvent,
    GlissandoSpan,
    HarmonyEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    PedalSpan,
    TempoEvent,
)


def _simple_score(
    *,
    clef: str = "G-2",
    n_measures: int = 8,
    articulations: tuple[str, ...] = (),
    dynamics: list[DynamicEvent] | None = None,
    tempos: list[TempoEvent] | None = None,
    harmonies: list[HarmonyEvent] | None = None,
    pedals: list[PedalSpan] | None = None,
    glissandos: list[GlissandoSpan] | None = None,
) -> ParsedScore:
    measures: list[MeasureData] = []
    for i in range(n_measures):
        ev0 = NoteEvent(
            staff_steps=[0],
            accidentals=[None],
            duration_kind="half",
            beat_offset=0.0,
            voice=1,
            articulations=list(articulations) if i == 0 else [],
        )
        ev1 = NoteEvent(
            staff_steps=[4],
            accidentals=[None],
            duration_kind="half",
            beat_offset=2.0,
            voice=1,
        )
        measures.append(
            MeasureData(
                number=i + 1,
                clef=clef,
                key_fifths=0,
                time_sig=(4, 4),
                events=[ev0, ev1],
                dynamics=list(dynamics) if (dynamics and i == 0) else [],
                tempos=list(tempos) if (tempos and i == 0) else [],
                harmonies=list(harmonies) if (harmonies and i == 0) else [],
            )
        )
    part = PartData(
        name="Piano",
        staff_index=1,
        measures=measures,
        pedals=list(pedals or []),
        glissandos=list(glissandos or []),
    )
    return ParsedScore(title="Wave B Test", source_path="wave_b_test.xml", parts=[part])


def test_sample_random_scribe_populates_all_wave_a_and_b_knobs() -> None:
    rng = np.random.default_rng(2026)
    required_keys = (
        "navigation_archetype",
        "tremolo_archetype",
        "bowing_archetype",
        "trill_symbol_style",
        "staccato_style",
        "marcato_upright_below_prob",
        "marcato_aspect",
        "mordent_style",
        "turn_style",
        "dynamic_letter_style",
        "dynamic_shared_ff_bar_prob",
        "dynamic_enclosure",
        "hairpin_arm_len_asym_sp",
        "multibar_numeral_frame",
        "timesig_numerator_only_prob",
        "measure_repeat_archetype",
        "mrep_numeral_mode",
        "multi_flag_connected_prob",
        "flag_left_on_downstem_prob",
        "breve_style",
        "slash_style",
        "x_head_aspect",
        "diamond_angle_deg",
        "ledger_asymmetry",
        "ledger_slant_sign",
        "double_sharp_style",
        "sharp_crossbar_tilt_deg",
        "flat_stem_height_sp",
        "flat_belly_fill_prob",
        "double_flat_kerning_sp",
        "microtone_style",
        "repeat_four_dots_prob",
        "repeat_bar_style",
        "repeat_wing_style",
        "percussion_clef_style",
        "eyeglasses_style",
        "conductor_arrow_kind",
        "measure_number_position",
        "measure_number_align",
        "measure_number_frame",
        "paper_binding_mode",
        "fermata_below_prob",
        "chord_shorthand_dialect",
        "staff_ruling_mode",
        "sp_drift_per_system",
        "system_gap_jitter_frac",
    )
    seen_binding: set[str] = set()
    seen_ruling: set[str] = set()
    seen_dialect: set[str] = set()
    for _ in range(30):
        sc = styles.sample_random_scribe(rng)
        for k in required_keys:
            assert k in sc, f"Missing Wave A/B key {k!r} in sample_random_scribe()"
        assert sc["navigation_archetype"] in expressive_glyphs.NAVIGATION_ARCHETYPES
        assert sc["tremolo_archetype"] in expressive_glyphs.TREMOLO_ARCHETYPES
        assert sc["bowing_archetype"] in expressive_glyphs.BOWING_ARCHETYPES
        assert sc["measure_repeat_archetype"] in glyph_variants.MEASURE_REPEAT_ARCHETYPES
        assert sc["mrep_numeral_mode"] in glyph_variants.MREP_NUMERAL_MODES
        assert sc["eyeglasses_style"] in manuscript_marks.EYEGLASSES_STYLES
        assert sc["measure_number_position"] in manuscript_marks.MEASURE_NUMBER_POSITIONS
        assert sc["measure_number_align"] in manuscript_marks.MEASURE_NUMBER_ALIGNS
        assert sc["measure_number_frame"] in manuscript_marks.MEASURE_NUMBER_FRAMES
        assert sc["paper_binding_mode"] in layout_quirks.PAPER_BINDING_MODES
        seen_binding.add(sc["paper_binding_mode"])
        seen_ruling.add(sc["staff_ruling_mode"])
        seen_dialect.add(sc["chord_shorthand_dialect"])

    assert len(seen_binding) >= 3
    assert "independent_lines" in seen_ruling or "freehand_rulerless_sketch" in seen_ruling
    assert len(seen_dialect) >= 2


def test_true_freehand_5_line_ruling_bypasses_rastrum(tmp_path: Path) -> None:
    score = _simple_score(n_measures=2)
    for mode in ("independent_lines", "freehand_rulerless_sketch"):
        st = dict(styles.get_style("beethoven_hurried_autograph"))
        st["staff_ruling_mode"] = mode
        st["rastrum_wobble"] = 2.0  # Previously forced use_rastrum=True!
        out_png = tmp_path / f"ruling_{mode}.png"
        with mock.patch.object(stroke_engine, "draw_rastrum_staff", wraps=stroke_engine.draw_rastrum_staff) as m_ras, \
             mock.patch.object(stroke_engine, "draw_staff_line", wraps=stroke_engine.draw_staff_line) as m_line:
            renderer.render_score(score, st, out_png, seed=42, page_w=900, page_h=600, clean_paper=True)
            assert m_ras.call_count == 0, f"{mode} erroneously routed to draw_rastrum_staff!"
            assert m_line.call_count >= 5, f"{mode} did not draw 5 independent staff lines!"


def test_sp_drift_per_system_and_system_gap_jitter_frac_wired() -> None:
    score = _simple_score(n_measures=16)
    st_drift = dict(styles.get_style("beethoven_hurried_autograph"))
    st_drift["sp_drift_per_system"] = 0.04
    st_drift["system_gap_jitter_frac"] = 0.25
    st_drift.pop("inter_system_gap_jitter", None)

    systems = renderer.layout_score_pages(score, page_w=1200, page_h=1600, style=st_drift, rng=random.Random(11))
    assert len(systems) >= 3
    sps = [s.staves[0].sp for s in systems if s.staves]
    assert sps[-1] > sps[0] + 0.3, f"sp_drift_per_system did not grow sp across systems: {sps}"
    assert all(sp_v >= 8.0 for sp_v in sps), f"sp fell below Nyquist floor: {sps}"

    # Verify negative drift respects Nyquist floor
    st_neg = dict(st_drift, sp_drift_per_system=-0.08)
    systems_neg = renderer.layout_score_pages(score, page_w=1200, page_h=1600, style=st_neg, rng=random.Random(11))
    sps_neg = [s.staves[0].sp for s in systems_neg if s.staves]
    assert all(sp_v >= 8.0 for sp_v in sps_neg), f"Negative sp drift dropped below Nyquist floor: {sps_neg}"


def test_inverted_below_staff_fermata(tmp_path: Path) -> None:
    score = _simple_score(clef="F-4", n_measures=2, articulations=("fermata",))
    st_above = dict(styles.get_style("beethoven_hurried_autograph"), fermata_below_prob=0.0, is_tablet_stylus=True)
    st_below = dict(styles.get_style("beethoven_hurried_autograph"), fermata_below_prob=1.0, is_tablet_stylus=True)

    calls_above: list[bool] = []
    calls_below: list[bool] = []
    orig = expressive_glyphs.draw_articulation_variant

    def _spy(buf_list):
        def _wrap(canvas, art, cx, cy, above, *args, **kwargs):
            if art == "fermata":
                buf_list.append(bool(above))
            return orig(canvas, art, cx, cy, above, *args, **kwargs)
        return _wrap

    with mock.patch.object(expressive_glyphs, "draw_articulation_variant", side_effect=_spy(calls_above)):
        renderer.render_score(score, st_above, tmp_path / "ferm_above.png", seed=55, page_w=900, page_h=600, clean_paper=True)
    with mock.patch.object(expressive_glyphs, "draw_articulation_variant", side_effect=_spy(calls_below)):
        renderer.render_score(score, st_below, tmp_path / "ferm_below.png", seed=55, page_w=900, page_h=600, clean_paper=True)

    assert calls_above == [True]
    assert calls_below == [False]


def test_glissando_text_rendered_and_chord_shorthand_dialects(tmp_path: Path) -> None:
    # 1. Glissando text ("gliss." / "port.") adds ink along the glissando
    sc_no_txt = _simple_score(
        n_measures=2,
        glissandos=[GlissandoSpan(0, 0, 0, 0, 1, 4, line_type="wavy", text="")],
    )
    sc_gliss = _simple_score(
        n_measures=2,
        glissandos=[GlissandoSpan(0, 0, 0, 0, 1, 4, line_type="wavy", text="gliss.")],
    )
    st = dict(styles.get_style("beethoven_hurried_autograph"), is_tablet_stylus=True, measure_numbers_prob=0.0)
    p0 = tmp_path / "gliss_none.png"
    p1 = tmp_path / "gliss_txt.png"
    renderer.render_score(sc_no_txt, st, p0, seed=71, page_w=900, page_h=500, clean_paper=True)
    renderer.render_score(sc_gliss, st, p1, seed=71, page_w=900, page_h=500, clean_paper=True)
    img0 = np.asarray(Image.open(p0).convert("RGB"), dtype=np.float32)
    img1 = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float32)
    diff = float(np.mean(np.abs(img0 - img1)))
    assert diff > 0.01, f"Glissando text 'gliss.' did not render visible ink (diff={diff})"

    # 2. Chord shorthand dialects transform quality suffixes cleanly
    assert renderer._format_chord_shorthand_dialect("Cmaj7", "standard") == "Cmaj7"
    assert renderer._format_chord_shorthand_dialect("Cmaj7", "realbook_symbol") == "CΔ7"
    assert renderer._format_chord_shorthand_dialect("Dm7b5/G", "realbook_symbol") == "Dø7/G"
    assert renderer._format_chord_shorthand_dialect("Dm7", "berklee_jazz") == "D-7"
    assert renderer._format_chord_shorthand_dialect("Cmaj7", "studio_compact") == "CM7"


def test_bass_clef_8va_and_8vb_octave_8_position() -> None:
    sp = 16.0
    yc = 100.0
    base = {"is_tablet_stylus": True}
    c_plain = stroke_engine.StrokeCanvas(120, 200, (1.0, 1.0, 1.0), rng=np.random.default_rng(0))
    c_8va = stroke_engine.StrokeCanvas(120, 200, (1.0, 1.0, 1.0), rng=np.random.default_rng(0))
    c_8vb = stroke_engine.StrokeCanvas(120, 200, (1.0, 1.0, 1.0), rng=np.random.default_rng(0))

    structural_glyphs.draw_clef_variant(c_plain, 60.0, yc, sp, "F-4", "classic_engraved", base, np.random.default_rng(1), color_rgb=(0.0, 0.0, 0.0))
    structural_glyphs.draw_clef_variant(c_8va, 60.0, yc, sp, "F-4-8va", "classic_engraved", base, np.random.default_rng(1), color_rgb=(0.0, 0.0, 0.0))
    structural_glyphs.draw_clef_variant(c_8vb, 60.0, yc, sp, "F-4-8vb", "classic_engraved", base, np.random.default_rng(1), color_rgb=(0.0, 0.0, 0.0))

    # Difference pixels isolate the '8' glyph
    diff_va = np.abs(c_8va.buf - c_plain.buf).mean(axis=2) > 0.05
    diff_vb = np.abs(c_8vb.buf - c_plain.buf).mean(axis=2) > 0.05
    ys_va = np.where(diff_va)[0]
    ys_vb = np.where(diff_vb)[0]
    assert len(ys_va) > 10 and len(ys_vb) > 10

    mean_y_va = float(np.mean(ys_va))
    mean_y_vb = float(np.mean(ys_vb))
    # Line 5 is yc - 2*sp = 68; line 1 is yc + 2*sp = 132.
    # F-4-8va '8' must sit cleanly ABOVE line 5 (between yc - 3.6*sp and yc - 2.1*sp), NOT below or drifting into upper staff!
    assert (yc - 3.6 * sp) < mean_y_va < (yc - 2.1 * sp), f"F-4-8va '8' misplaced at y={mean_y_va:.1f} (yc={yc}, sp={sp})"
    # F-4-8vb '8' must sit cleanly BELOW line 1 (between yc + 2.1*sp and yc + 3.6*sp)
    assert (yc + 2.1 * sp) < mean_y_vb < (yc + 3.6 * sp), f"F-4-8vb '8' misplaced at y={mean_y_vb:.1f} (yc={yc}, sp={sp})"


def test_lane_separation_harm_vs_dc_and_dyn_vs_pedal(tmp_path: Path) -> None:
    score = _simple_score(
        n_measures=2,
        dynamics=[DynamicEvent(beat_offset=0.0, text="mf", placement="below")],
        tempos=[TempoEvent(beat_offset=0.0, text="D.C. al Fine", placement="above")],
        harmonies=[HarmonyEvent(beat_offset=0.0, text="Cmaj7", placement="above")],
        pedals=[PedalSpan(kind="sustain", start_measure=0, start_beat=0.0, end_measure=1, end_beat=2.0)],
    )
    st = dict(styles.get_style("beethoven_hurried_autograph"), is_tablet_stylus=True, pedal_style="ornate_rosette")

    tempo_ys: list[float] = []
    harm_ys: list[float] = []
    dyn_ys: list[float] = []
    ped_ys: list[float] = []

    orig_tmp = renderer._draw_tempo_marking
    orig_harm = renderer._draw_harmony_symbol
    orig_dyn = renderer._draw_dynamic_marking
    orig_txt = renderer._draw_handwritten_text

    def _spy_tmp(canvas, sm, gm, text, x, y_base, *a, **kw):
        tempo_ys.append(float(y_base))
        return orig_tmp(canvas, sm, gm, text, x, y_base, *a, **kw)

    def _spy_harm(canvas, sm, text, x, y_base, *a, **kw):
        harm_ys.append(float(y_base))
        return orig_harm(canvas, sm, text, x, y_base, *a, **kw)

    def _spy_dyn(canvas, sm, text, cx, cy, *a, **kw):
        dyn_ys.append(float(cy))
        return orig_dyn(canvas, sm, text, cx, cy, *a, **kw)

    def _spy_txt(canvas, sm, text, x, y_base, *a, **kw):
        if str(text).strip() == "Ped.":
            ped_ys.append(float(y_base))
        return orig_txt(canvas, sm, text, x, y_base, *a, **kw)

    with mock.patch.object(renderer, "_draw_tempo_marking", side_effect=_spy_tmp), \
         mock.patch.object(renderer, "_draw_harmony_symbol", side_effect=_spy_harm), \
         mock.patch.object(renderer, "_draw_dynamic_marking", side_effect=_spy_dyn), \
         mock.patch.object(renderer, "_draw_handwritten_text", side_effect=_spy_txt):
        renderer.render_score(score, st, tmp_path / "lanes.png", seed=88, page_w=1000, page_h=700, clean_paper=True)

    assert tempo_ys and harm_ys and dyn_ys and ped_ys
    # D.C. al Fine must sit cleanly ABOVE Cmaj7 (>= 1.0*sp separation)
    assert harm_ys[0] - tempo_ys[0] >= 10.0, f"<harm> ({harm_ys[0]}) and D.C. ({tempo_ys[0]}) collided!"
    # Ped. must sit cleanly BELOW mf (>= 1.2*sp separation)
    assert ped_ys[0] - dyn_ys[0] >= 12.0, f"dyn ({dyn_ys[0]}) and Ped. ({ped_ys[0]}) collided!"
