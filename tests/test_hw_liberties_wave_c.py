"""Unit & integration tests for Wave C Structural & Real-World Manuscript Liberties."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from hw_score_sim import (
    expressive_glyphs,
    glyph_variants,
    manuscript_marks,
    renderer,
    stroke_engine,
    styles,
)
from hw_score_sim.musescore_compat import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RestEvent,
    TieSlurSpan,
)


def test_sample_random_scribe_populates_wave_c_knobs_and_era_gates() -> None:
    rng = np.random.default_rng(20261219)
    wave_c_keys = (
        "tie_archetype",
        "chord_tie_direction_mode",
        "tuplet_beamed_bracket_policy",
        "ledger_merge_prob",
        "beam_over_rest_prob",
        "beam_rest_stemlet_prob",
        "on_staff_whiteout_prob",
        "simile_unmarked_tuplet_prob",
    )
    seen_tie_arch: set[str] = set()
    seen_chord_mode: set[str] = set()
    seen_tup_policy: set[str] = set()

    for _ in range(40):
        sc = styles.sample_random_scribe(rng)
        for k in wave_c_keys:
            assert k in sc, f"Missing Wave C key {k!r} in sample_random_scribe()"
        assert sc["tie_archetype"] in expressive_glyphs.TIE_ARCHETYPES
        assert sc["tie_archetype"] not in ("dashed_editorial_slur", "overshoot_whip_slur")
        assert sc["chord_tie_direction_mode"] in expressive_glyphs.CHORD_TIE_DIRECTION_MODES
        assert sc["tuplet_beamed_bracket_policy"] in expressive_glyphs.TUPLET_BEAMED_BRACKET_POLICIES
        assert 0.0 <= float(sc["ledger_merge_prob"]) <= 0.55
        assert 0.0 <= float(sc["beam_over_rest_prob"]) <= 0.40
        assert 0.0 <= float(sc["beam_rest_stemlet_prob"]) <= 0.60
        assert 0.0 <= float(sc["on_staff_whiteout_prob"]) <= 0.12
        seen_tie_arch.add(sc["tie_archetype"])
        seen_chord_mode.add(sc["chord_tie_direction_mode"])
        seen_tup_policy.add(sc["tuplet_beamed_bracket_policy"])

    assert len(seen_tie_arch) >= 3
    assert len(seen_chord_mode) == 2
    assert len(seen_tup_policy) >= 2

    # Historical & tablet styles must get 0.0 on_staff_whiteout_prob
    hist_base = styles.get_style("beethoven_hurried_autograph")
    sc_hist = styles.sample_random_scribe(np.random.default_rng(7), base_style=hist_base)
    assert sc_hist["on_staff_whiteout_prob"] == 0.0

    # Modern non-tablet style gets 0.0..0.12
    mod_base = dict(styles.get_style("beethoven_hurried_autograph"), era="20c_jazz", name="modern_jazz_copyist", is_tablet_stylus=False)
    sc_mod = styles.sample_random_scribe(np.random.default_rng(7), base_style=mod_base)
    assert 0.0 <= float(sc_mod["on_staff_whiteout_prob"]) <= 0.12

    # Interpolation preserves Wave C discrete & numeric keys
    sa = dict(hist_base, tie_archetype="ultra_flat_tie", chord_tie_direction_mode="outer_opposing",
              tuplet_beamed_bracket_policy="omit_beamed_only", ledger_merge_prob=0.5,
              beam_over_rest_prob=0.4, beam_rest_stemlet_prob=0.6, on_staff_whiteout_prob=0.10)
    sb = dict(hist_base, tie_archetype="shallow_arc_tie", chord_tie_direction_mode="uniform_stem_opp",
              tuplet_beamed_bracket_policy="always", ledger_merge_prob=0.1,
              beam_over_rest_prob=0.0, beam_rest_stemlet_prob=0.2, on_staff_whiteout_prob=0.02)
    sm = styles.interpolate_styles(sa, sb, 0.5, rng=np.random.default_rng(1))
    assert sm["tie_archetype"] in ("ultra_flat_tie", "shallow_arc_tie")
    assert sm["chord_tie_direction_mode"] in ("outer_opposing", "uniform_stem_opp")
    assert sm["tuplet_beamed_bracket_policy"] in ("omit_beamed_only", "always")
    assert abs(float(sm["ledger_merge_prob"]) - 0.30) < 1e-3
    assert abs(float(sm["beam_over_rest_prob"]) - 0.20) < 1e-3
    assert abs(float(sm["on_staff_whiteout_prob"]) - 0.06) < 1e-3


def test_decoupled_tie_archetype_never_inherits_dashed_or_whip_slur() -> None:
    base = dict(styles.get_style("beethoven_hurried_autograph"), is_tablet_stylus=True)
    sp = 20.0

    # Even when slur_archetype is dashed_editorial_slur or overshoot_whip_slur, ties must NOT dash or whip!
    for slur_arch in ("dashed_editorial_slur", "overshoot_whip_slur"):
        st = dict(base, slur_archetype=slur_arch, tie_archetype="ultra_flat_tie")
        canvas = stroke_engine.StrokeCanvas(120, 260, (1.0, 1.0, 1.0))
        with mock.patch.object(
            expressive_glyphs, "draw_calligraphic_polyline", wraps=expressive_glyphs.draw_calligraphic_polyline
        ) as m_poly:
            expressive_glyphs.draw_slur_variant(
                canvas, 40.0, 60.0, 180.0, 60.0, -1, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(42), is_tie=True
            )
            # Dashed editorial slur draws >= 3 disjoint segments; a continuous tie draws 1-2 overlapping belly strokes
            assert m_poly.call_count <= 2, f"Tie erroneously inherited dashed_editorial_slur ({m_poly.call_count} strokes)"
            pts = m_poly.call_args_list[0].args[1]
            # Must not overshoot past x0-4..x1+4 (overshoot_whip_slur adds -0.35*sp / +0.45*sp = -7/+9 px)
            assert float(pts[:, 0].min()) >= 36.0
            assert float(pts[:, 0].max()) <= 184.0
            # ultra_flat_tie arch height must be low (<= 0.55*sp + tiny jitter, well below classic arc)
            arch_height = 60.0 - float(pts[:, 1].min())
            assert 0.20 * sp <= arch_height <= 0.62 * sp, f"ultra_flat_tie arch_height={arch_height:.2f} out of range for sp={sp}"

    # Verify all 4 TIE_ARCHETYPES render non-empty ink cleanly
    for t_arch in expressive_glyphs.TIE_ARCHETYPES:
        st = dict(base, tie_archetype=t_arch)
        canvas = stroke_engine.StrokeCanvas(120, 260, (1.0, 1.0, 1.0))
        expressive_glyphs.draw_slur_variant(
            canvas, 40.0, 60.0, 180.0, 60.0, -1, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(13), is_tie=True
        )
        assert float(canvas.buf.min()) < 0.85, f"Tie archetype {t_arch} drew no ink!"


def test_opposing_chord_double_ties_vs_uniform(tmp_path: Path) -> None:
    ev0 = NoteEvent(staff_steps=[2, 6], accidentals=[None, None], duration_kind="half", beat_offset=0.0, voice=1, stem_dir=1)
    ev1 = NoteEvent(staff_steps=[2, 6], accidentals=[None, None], duration_kind="half", beat_offset=2.0, voice=1, stem_dir=1)
    meas = MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=[ev0, ev1])
    ties = [
        TieSlurSpan(kind="tie", span_id=1, start_measure=0, start_event_idx=0, start_step=2, end_measure=0, end_event_idx=1, end_step=2, voice=1),
        TieSlurSpan(kind="tie", span_id=2, start_measure=0, start_event_idx=0, start_step=6, end_measure=0, end_event_idx=1, end_step=6, voice=1),
    ]
    score = ParsedScore(title="Chord Ties", source_path="ct.xml", parts=[PartData(name="P", staff_index=1, measures=[meas], ties=ties)])

    # outer_opposing: upper pitch (step 6) -> arch_dir=-1 (up), lower pitch (step 2) -> arch_dir=+1 (down)
    st_opp = dict(styles.get_style("beethoven_hurried_autograph"), chord_tie_direction_mode="outer_opposing")
    with mock.patch.object(expressive_glyphs, "draw_slur_variant", wraps=expressive_glyphs.draw_slur_variant) as m_slur:
        renderer.render_score(score, st_opp, tmp_path / "ties_opp.png", seed=10, page_w=900, page_h=500, clean_paper=True)
        tie_dirs = [c.args[5] for c in m_slur.call_args_list if c.kwargs.get("is_tie")]
        assert tie_dirs == [1, -1], f"Expected opposing dirs [1, -1] for steps [2, 6], got {tie_dirs}"

    # uniform_stem_opp: both ties arch uniformly opposite stem_dir=1 -> arch_dir=+1
    st_uni = dict(styles.get_style("beethoven_hurried_autograph"), chord_tie_direction_mode="uniform_stem_opp")
    with mock.patch.object(expressive_glyphs, "draw_slur_variant", wraps=expressive_glyphs.draw_slur_variant) as m_slur:
        renderer.render_score(score, st_uni, tmp_path / "ties_uni.png", seed=10, page_w=900, page_h=500, clean_paper=True)
        tie_dirs = [c.args[5] for c in m_slur.call_args_list if c.kwargs.get("is_tie")]
        assert tie_dirs == [1, 1], f"Expected uniform dirs [1, 1], got {tie_dirs}"


def test_tuplet_beamed_bracket_policy_omit_beamed_only_and_never(tmp_path: Path) -> None:
    # Measure 1: fully-beamed triplet (3 beamed eighth notes)
    beamed_evs = [
        NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="eighth", beat_offset=0.0, voice=1, beam_group=1, tuplet_id=1, tuplet_actual=3, tuplet_normal=2),
        NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="eighth", beat_offset=1.0 / 3.0, voice=1, beam_group=1, tuplet_id=1, tuplet_actual=3, tuplet_normal=2),
        NoteEvent(staff_steps=[5], accidentals=[None], duration_kind="eighth", beat_offset=2.0 / 3.0, voice=1, beam_group=1, tuplet_id=1, tuplet_actual=3, tuplet_normal=2),
    ]
    # Measure 2: rest-mixed triplet (note, rest, note)
    mixed_evs = [
        NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="eighth", beat_offset=0.0, voice=1, beam_group=None, tuplet_id=2, tuplet_actual=3, tuplet_normal=2),
        RestEvent(duration_kind="eighth", beat_offset=1.0 / 3.0, voice=1, tuplet_id=2, tuplet_actual=3, tuplet_normal=2),
        NoteEvent(staff_steps=[5], accidentals=[None], duration_kind="eighth", beat_offset=2.0 / 3.0, voice=1, beam_group=None, tuplet_id=2, tuplet_actual=3, tuplet_normal=2),
    ]
    score_beamed = ParsedScore(
        title="Beamed Tuplet", source_path="tb.xml",
        parts=[PartData(name="P", staff_index=1, measures=[MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=beamed_evs)])],
    )
    score_mixed = ParsedScore(
        title="Mixed Tuplet", source_path="tm.xml",
        parts=[PartData(name="P", staff_index=1, measures=[MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=mixed_evs)])],
    )

    st_omit = dict(
        styles.get_style("beethoven_hurried_autograph"),
        tuplet_archetype="classic_square_hook",
        tuplet_beamed_bracket_policy="omit_beamed_only",
        beam_grouping_mode="standard_beat",
        beam_split_to_flag_prob=0.0,
    )

    # Beamed triplet -> NO bracket polyline drawn
    with mock.patch.object(expressive_glyphs, "draw_calligraphic_polyline", wraps=expressive_glyphs.draw_calligraphic_polyline) as m_poly:
        renderer.render_score(score_beamed, st_omit, tmp_path / "tup_beamed_omit.png", seed=5, page_w=900, page_h=500, clean_paper=True)
        bracket_calls = [c for c in m_poly.call_args_list if c.kwargs.get("kind") == "tuplet"]
        assert len(bracket_calls) == 0, f"Beamed tuplet should omit bracket under omit_beamed_only, got {len(bracket_calls)} calls"

    # Rest-mixed triplet -> KEEPS bracket polyline!
    with mock.patch.object(expressive_glyphs, "draw_calligraphic_polyline", wraps=expressive_glyphs.draw_calligraphic_polyline) as m_poly:
        renderer.render_score(score_mixed, st_omit, tmp_path / "tup_mixed_keep.png", seed=5, page_w=900, page_h=500, clean_paper=True)
        bracket_calls = [c for c in m_poly.call_args_list if c.kwargs.get("kind") == "tuplet"]
        assert len(bracket_calls) >= 2, f"Rest-mixed tuplet should keep bracket under omit_beamed_only, got {len(bracket_calls)} calls"

    # Under "never", even rest-mixed triplet omits bracket
    st_never = dict(st_omit, tuplet_beamed_bracket_policy="never")
    with mock.patch.object(expressive_glyphs, "draw_calligraphic_polyline", wraps=expressive_glyphs.draw_calligraphic_polyline) as m_poly:
        renderer.render_score(score_mixed, st_never, tmp_path / "tup_mixed_never.png", seed=5, page_w=900, page_h=500, clean_paper=True)
        bracket_calls = [c for c in m_poly.call_args_list if c.kwargs.get("kind") == "tuplet"]
        assert len(bracket_calls) == 0


def test_merged_continuous_multi_note_ledger_lines(tmp_path: Path) -> None:
    # 4 consecutive close high-ledger 16th notes (all need ledger steps 10 and 12) in a realistic 4-measure system
    evs = [
        NoteEvent(staff_steps=[12], accidentals=[None], duration_kind="16th", beat_offset=i * 0.25, voice=1, beam_group=1)
        for i in range(4)
    ]
    evs.extend(
        NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=1.0 + i, voice=1)
        for i in range(3)
    )
    filler = [NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=float(i), voice=1) for i in range(4)]
    score = ParsedScore(
        title="Merged Ledgers", source_path="ml.xml",
        parts=[
            PartData(
                name="P",
                staff_index=1,
                measures=[
                    MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=evs),
                    MeasureData(number=2, clef="G-2", key_fifths=0, time_sig=(4, 4), events=list(filler)),
                    MeasureData(number=3, clef="G-2", key_fifths=0, time_sig=(4, 4), events=list(filler)),
                    MeasureData(number=4, clef="G-2", key_fifths=0, time_sig=(4, 4), events=list(filler)),
                ],
            )
        ],
    )
    st_merge = dict(styles.get_style("beethoven_hurried_autograph"), ledger_merge_prob=1.0)
    st_iso = dict(styles.get_style("beethoven_hurried_autograph"), ledger_merge_prob=0.0)

    with mock.patch.object(stroke_engine, "draw_calligraphic_polyline", wraps=stroke_engine.draw_calligraphic_polyline) as m_poly, \
         mock.patch.object(glyph_variants, "draw_ledger_line", wraps=glyph_variants.draw_ledger_line) as m_iso:
        gt_merge = renderer.render_score(score, st_merge, tmp_path / "ledger_merge.png", seed=9, page_w=900, page_h=500, clean_paper=True)
        merged_ledger_calls = [
            c for c in m_poly.call_args_list
            if c.kwargs.get("kind") == "ledger" and (float(c.kwargs["pts"][-1, 0]) - float(c.kwargs["pts"][0, 0])) > 30.0
        ]
        assert len(merged_ledger_calls) >= 2, f"Expected >=2 continuous merged ledger bars (steps 10 & 12), got {len(merged_ledger_calls)}"
        assert m_iso.call_count < 8, f"Expected merged ledger steps to skip isolated ticks (< 8), got {m_iso.call_count}"

    with mock.patch.object(glyph_variants, "draw_ledger_line", wraps=glyph_variants.draw_ledger_line) as m_iso_0:
        gt_iso = renderer.render_score(score, st_iso, tmp_path / "ledger_iso.png", seed=9, page_w=900, page_h=500, clean_paper=True)
        assert m_iso_0.call_count == 8  # 4 notes x 2 ledger lines each

    # 100% GT-preserving
    assert gt_merge["systems"] == gt_iso["systems"]


def test_beam_over_rest_and_optional_stemlets(tmp_path: Path) -> None:
    evs = [
        NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="eighth", beat_offset=0.0, voice=1, beam_group=None),
        RestEvent(duration_kind="eighth", beat_offset=0.5, voice=1),
        NoteEvent(staff_steps=[5], accidentals=[None], duration_kind="eighth", beat_offset=1.0, voice=1, beam_group=None),
        NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=1.5, voice=1, beam_group=None),
    ]
    st_off = dict(styles.get_style("beethoven_hurried_autograph"), beam_grouping_mode="standard_beat", beam_over_rest_prob=0.0)
    st_on = dict(st_off, beam_over_rest_prob=1.0, beam_rest_stemlet_prob=1.0)
    st_on_nostem = dict(st_off, beam_over_rest_prob=1.0, beam_rest_stemlet_prob=0.0)

    g_off = renderer.plan_measure_beam_groups(evs, st_off, np.random.default_rng(1))
    assert g_off[0] is None and g_off[1] is None and g_off[2] is None

    g_on = renderer.plan_measure_beam_groups(evs, st_on, np.random.default_rng(1))
    assert g_on[0] is not None and g_on[2] == g_on[0], f"Expected notes around interior rest to share beam group, got {g_on}"
    assert g_on[1] is None, "RestEvent entry in eff_beam_groups must remain None"
    assert isinstance(evs[1], RestEvent) and evs[1].duration_kind == "eighth"

    score = ParsedScore(
        title="Beam Over Rest", source_path="bor.xml",
        parts=[PartData(name="P", staff_index=1, measures=[MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=evs)])],
    )
    with mock.patch.object(glyph_variants, "draw_stem_and_flag", wraps=glyph_variants.draw_stem_and_flag) as m_stem_no:
        renderer.render_score(score, st_on_nostem, tmp_path / "bor_nostem.png", seed=12, page_w=900, page_h=500, clean_paper=True)
        n_stems_no = m_stem_no.call_count

    with mock.patch.object(glyph_variants, "draw_stem_and_flag", wraps=glyph_variants.draw_stem_and_flag) as m_stem_yes:
        renderer.render_score(score, st_on, tmp_path / "bor_stemlet.png", seed=12, page_w=900, page_h=500, clean_paper=True)
        n_stems_yes = m_stem_yes.call_count

    assert n_stems_yes == n_stems_no + 1, f"Expected +1 stemlet draw call when beam_rest_stemlet_prob=1.0 ({n_stems_yes} vs {n_stems_no})"


def test_on_staff_whiteout_patches_drawn_before_gt_notes(tmp_path: Path) -> None:
    evs = [
        NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="quarter", beat_offset=float(i), voice=1)
        for i in range(4)
    ]
    score = ParsedScore(
        title="Whiteout Test", source_path="wo.xml",
        parts=[PartData(name="P", staff_index=1, measures=[MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=evs)])],
    )
    st_wo = dict(
        styles.get_style("beethoven_hurried_autograph"),
        era="20c_jazz",
        on_staff_whiteout_prob=1.0,
    )
    call_order: list[str] = []

    orig_wo = manuscript_marks.apply_on_staff_whiteout_patches
    orig_nh = glyph_variants.draw_notehead

    def _wrapped_wo(*args, **kwargs):
        call_order.append("whiteout")
        return orig_wo(*args, **kwargs)

    def _wrapped_nh(*args, **kwargs):
        call_order.append("notehead")
        return orig_nh(*args, **kwargs)

    with mock.patch.object(manuscript_marks, "apply_on_staff_whiteout_patches", side_effect=_wrapped_wo), \
         mock.patch.object(glyph_variants, "draw_notehead", side_effect=_wrapped_nh):
        gt = renderer.render_score(score, st_wo, tmp_path / "on_staff_wo.png", seed=21, page_w=900, page_h=500, clean_paper=True)

    assert "whiteout" in call_order and "notehead" in call_order
    assert call_order.index("whiteout") < call_order.index("notehead"), (
        f"On-staff white-out must be painted BEFORE GT noteheads, got order {call_order[:6]}"
    )
    wo_marks = [m for m in gt.get("manuscript_marks", []) if m.get("kind") == "on_staff_whiteout_patch"]
    assert 1 <= len(wo_marks) <= 2, f"Expected 1-2 on_staff_whiteout_patch marks, got {len(wo_marks)}"


def test_simile_unmarked_tuplets_omits_subsequent_same_ratio_beamed_tuplets(tmp_path: Path) -> None:
    """After the first 1-2 tuplets on a page draw their numeral, omit numeral & bracket on subsequent same-ratio beamed tuplets while keeping exact GT."""
    measures: list[MeasureData] = []
    for m_idx in range(4):
        evs = [
            NoteEvent(
                staff_steps=[2 + (j % 3)],
                accidentals=[None],
                duration_kind="eighth",
                beat_offset=j / 3.0,
                voice=1,
                beam_group=1,
                tuplet_id=m_idx + 1,
                tuplet_actual=3,
                tuplet_normal=2,
            )
            for j in range(3)
        ] + [
            NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=1.0, voice=1),
            NoteEvent(staff_steps=[5], accidentals=[None], duration_kind="half", beat_offset=2.0, voice=1),
        ]
        measures.append(MeasureData(number=m_idx + 1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=evs))

    score = ParsedScore(
        title="Simile Triplets",
        source_path="simile_trip.xml",
        parts=[PartData(name="P", staff_index=1, measures=measures)],
    )
    base_st = dict(
        styles.get_style("beethoven_hurried_autograph"),
        beam_grouping_mode="standard_beat",
        beam_split_to_flag_prob=0.0,
    )
    st_off = dict(base_st, simile_unmarked_tuplet_prob=0.0)
    st_on = dict(base_st, simile_unmarked_tuplet_prob=1.0)

    with mock.patch.object(expressive_glyphs, "draw_tuplet_variant", wraps=expressive_glyphs.draw_tuplet_variant) as m_off:
        gt_off = renderer.render_score(score, st_off, tmp_path / "simile_off.png", seed=42, page_w=900, page_h=500, clean_paper=True)
        assert m_off.call_count == 4, f"Expected all 4 tuplets drawn when simile_unmarked_tuplet_prob=0.0, got {m_off.call_count}"

    with mock.patch.object(expressive_glyphs, "draw_tuplet_variant", wraps=expressive_glyphs.draw_tuplet_variant) as m_on:
        gt_on = renderer.render_score(score, st_on, tmp_path / "simile_on.png", seed=42, page_w=900, page_h=500, clean_paper=True)
        assert 1 <= m_on.call_count <= 2, (
            f"Expected only the first 1-2 tuplets drawn under simile_unmarked_tuplet_prob=1.0, got {m_on.call_count}"
        )

    # Exact 3:2 tuplet GT and active system layout must remain completely untouched
    assert len(gt_on["systems"]) == len(gt_off["systems"])
    assert gt_on["systems"][0] == gt_off["systems"][0]
    for meas in score.parts[0].measures:
        tup_evs = [ev for ev in meas.events if getattr(ev, "tuplet_actual", None) == 3]
        assert len(tup_evs) == 3
        assert all(getattr(ev, "tuplet_normal", None) == 2 for ev in tup_evs)

    # Verify era-appropriate sampling in sample_random_scribe()
    st_19c = dict(styles.get_style("beethoven_hurried_autograph"), era="19c_romantic", is_tablet_stylus=False)
    sc_19c = styles.sample_random_scribe(np.random.default_rng(123), base_style=st_19c)
    assert 0.20 <= float(sc_19c["simile_unmarked_tuplet_prob"]) <= 0.50

    st_tab = dict(styles.get_style("beethoven_hurried_autograph"), era="20c_modern", is_tablet_stylus=True)
    sc_tab = styles.sample_random_scribe(np.random.default_rng(123), base_style=st_tab)
    assert float(sc_tab["simile_unmarked_tuplet_prob"]) == 0.0
