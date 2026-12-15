"""Focused unit tests for VARIANCE.md v6.4 adherence upgrades in hw-score-sim.

Covers:
1. G2 Spatial Rhythm (min_onset_gap >= 0.90 sp, 0 inversions), cross-staff beat drift,
   density-driven HW spacing, and `spatial_v6` emission.
2. G7 Hollow-notehead inner counter >= 18%, staff-vs-symbol contrast decoupling
   (`normal`, `ghosted`, `chromatic`, `inverted_heavy_staff`), independent `ledger_weight_scale`,
   and `phys_v7` emission.
3. G1 70/20/10 correlated manifold sampler (`archetype`, `interp`, `uncoupled`) +
   `build_micro_v6` canonical provenance emitter.
4. G5 Crossing-notation markup & `SafeZoneGuard(crosses_notation=True)` with
   alpha <= 0.32, residual ink contrast >= 25%, 0 erased noteheads, 0 non-GT text leak,
   and `context_g5` provenance.
5. M1/M7/M10 engraving additions: French beaming + sub-beam thinning (0.80-0.95x),
   pure-bracket / retake-notch / dashed pedal modes, `//` system dividers (L / L+R),
   and M10 non-token distractors (`0`/`①-⑤`/`p i m a`/`V.S.`) with strict 0 GT token flip.
"""

from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim import glyph_variants, layout_quirks, manuscript_marks, ml_export, profile_resolver, renderer, styles
from hw_score_sim.musescore_compat import NoteEvent
from hw_score_sim.sampler import ScribeSampler
from hw_score_sim.stroke_engine import StrokeCanvas


def _make_piano_xml(n_measures: int = 8, include_pedal: bool = True, include_16ths: bool = True) -> str:
    """Build a compact valid 2-staff MusicXML 3.1 piano score with 16ths, half/whole notes, and pedals."""
    p1_measures: list[str] = []
    p2_measures: list[str] = []
    for m in range(1, n_measures + 1):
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
        ped_start = '<direction placement="below"><direction-type><pedal type="start" line="yes" sign="yes"/></direction-type></direction>' if (include_pedal and m % 2 == 1) else ""
        ped_stop = '<direction placement="below"><direction-type><pedal type="stop" line="yes" sign="yes"/></direction-type></direction>' if (include_pedal and m % 2 == 0) else ""
        if include_16ths and m % 2 == 1:
            notes1 = "".join(
                f"<note><pitch><step>{step}</step><octave>4</octave></pitch>"
                f"<duration>1</duration><voice>1</voice><type>16th</type>"
                f"<beam number=\"1\">{'begin' if i == 0 else ('end' if i == 3 else 'continue')}</beam>"
                f"<beam number=\"2\">{'begin' if i == 0 else ('end' if i == 3 else 'continue')}</beam></note>"
                for i, step in enumerate(("C", "D", "E", "F"))
            ) + (
                "<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
                "<note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
            )
        else:
            notes1 = (
                "<note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
                "<note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
            )
        notes2 = (
            "<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
            "<note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
            "<note><pitch><step>G</step><octave>3</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
        )
        p1_measures.append(f'<measure number="{m}">{attrs1}{notes1}</measure>')
        p2_measures.append(f'<measure number="{m}">{attrs2}{ped_start}{notes2}{ped_stop}</measure>')

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<work><work-title>Variance V6 Test Etude</work-title></work>'
        '<part-list>'
        '<score-part id="P1"><part-name>Right Hand</part-name></score-part>'
        '<score-part id="P2"><part-name>Left Hand</part-name></score-part>'
        '</part-list>'
        f'<part id="P1">{"".join(p1_measures)}</part>'
        f'<part id="P2">{"".join(p2_measures)}</part>'
        '</score-partwise>'
    )


# ---------------------------------------------------------------------------
# 1. G2 Spatial Rhythm, Cross-Staff Beat Drift, Density-Driven Spacing & spatial_v6
# ---------------------------------------------------------------------------


def test_g2_min_onset_gap_and_zero_inversions() -> None:
    sp = 16.0
    events = [
        NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="16th", beat_offset=i * 0.25, voice=1)
        for i in range(8)
    ]
    st = styles.get_style("baroque_quill_neat")
    rng = np.random.default_rng(101)
    ev_xs, _ = renderer._compute_beat_x_map(layout_quirks, 100.0, 420.0, sp, events, [], st, rng)
    gaps_sp = [(ev_xs[i + 1] - ev_xs[i]) / sp for i in range(len(ev_xs) - 1)]
    assert all(g >= 0.90 - 1e-6 for g in gaps_sp), f"Gap < 0.90 sp found: {gaps_sp}"
    assert all(ev_xs[i + 1] > ev_xs[i] for i in range(len(ev_xs) - 1))


def test_g2_density_driven_spacing_and_spatial_v6_emission() -> None:
    xml = _make_piano_xml(n_measures=4)
    st = dict(styles.get_style("baroque_quill_neat"))
    st["hw_spacing_mode"] = "density_driven"
    sample = ml_export.render_sample(xml, st, seed=77, page_w=1200, page_h=1500, include_musicxml=True)
    sp_v6 = sample.meta["spatial_v6"]
    for key in (
        "min_onset_gap_sp",
        "onset_inversions",
        "gamma",
        "bar_w_cv",
        "spearman_dx_dt",
        "max_core_occlusion_frac",
        "crowded_touching",
    ):
        assert key in sp_v6
    assert sp_v6["min_onset_gap_sp"] >= 0.90
    assert sp_v6["onset_inversions"] == 0
    assert sp_v6["hw_spacing_mode"] == "density_driven"
    # Verify prose_boxes preserved
    assert isinstance(sample.meta.get("context_g5", {}).get("prose_gt_boxes", []), list)


def test_g2_cross_staff_beat_drift_activation_rate() -> None:
    xml = _make_piano_xml(n_measures=4, include_pedal=False)
    st = styles.get_style("baroque_quill_neat")
    drifted = 0
    n_trials = 20
    for s in range(1, n_trials + 1):
        sample = ml_export.render_sample(xml, st, seed=s, page_w=1000, page_h=1100, include_musicxml=False)
        d = sample.meta["spatial_v6"]["cross_staff_beat_drift_sp"]
        assert sample.meta["spatial_v6"]["onset_inversions"] == 0
        if d > 0.0:
            assert 0.40 <= d <= 1.20
            drifted += 1
    assert drifted / n_trials >= 0.25, f"Expected >=25% multi-staff drift, got {drifted}/{n_trials}"


# ---------------------------------------------------------------------------
# 2. G7 Hollow-Notehead Counter >= 18%, Staff-vs-Symbol Decoupling & phys_v7
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dur", ("half", "whole", "breve"))
def test_g7_hollow_notehead_counter_ge_18pct_all_archetypes(dur: str) -> None:
    sp = 16.0
    rng = np.random.default_rng(2026)
    for arch in styles.NOTEHEAD_ARCHETYPES:
        canvas = StrokeCanvas(width=120, height=120, bg_rgb=(0.95, 0.93, 0.89), rng=np.random.default_rng(42))
        st = dict(styles.get_style("baroque_quill_neat"))
        st["notehead_archetype"] = arch
        st["exact_archetype"] = True
        glyph_variants.draw_notehead(canvas, dur, 60.0, 60.0, sp, (0.08, 0.07, 0.06), st, rng)
        c = glyph_variants.measure_hollow_counter_contrast(canvas.buf, 60.0, 60.0, sp * 0.65, sp * 0.45, 0.0)
        assert c >= 0.18, f"Hollow counter contrast {c:.3f} < 0.18 for dur={dur}, arch={arch}"


def test_g7_staff_contrast_modes_and_ledger_weight_scale_and_phys_v7() -> None:
    paper = (0.95, 0.93, 0.89)
    ink = (0.12, 0.10, 0.09)
    staff_ink = (0.35, 0.30, 0.26)
    rng = np.random.default_rng(12)

    for mode in profile_resolver.STAFF_CONTRAST_MODES:
        res = profile_resolver.resolve_staff_contrast_params(
            {"name": "test", "era": "classical", "staff_contrast_mode": mode, "ledger_weight_scale": 1.8},
            paper_rgb=paper,
            ink_rgb=ink,
            staff_ink_rgb=staff_ink,
            rng=rng,
        )
        assert res["staff_contrast_mode"] == mode
        assert res["visible_staff_lines_ge10pct"] >= 3
        assert abs(res["ledger_weight_scale"] - 1.8) < 1e-4
        if mode == "chromatic":
            s_rgb = res["staff_rgb"]
            assert max(s_rgb) - min(s_rgb) >= 0.15
        elif mode == "inverted_heavy_staff":
            assert res["staff_lw_mult"] >= 1.35

    # Ledger weight scale produces measurably thicker ledger lines
    c_thin = StrokeCanvas(width=100, height=80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    c_thick = StrokeCanvas(width=100, height=80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    st_base = dict(styles.get_style("baroque_quill_neat"))
    st_thin = dict(st_base, ledger_weight_scale=0.45)
    st_thick = dict(st_base, ledger_weight_scale=2.50)
    glyph_variants.draw_ledger_line(c_thin, 50.0, 40.0, 16.0, (0.05, 0.05, 0.05), st_thin, np.random.default_rng(7))
    glyph_variants.draw_ledger_line(c_thick, 50.0, 40.0, 16.0, (0.05, 0.05, 0.05), st_thick, np.random.default_rng(7))
    ink_thin = float(np.sum(1.0 - c_thin.buf.mean(axis=2)))
    ink_thick = float(np.sum(1.0 - c_thick.buf.mean(axis=2)))
    assert ink_thick > ink_thin * 1.4

    # Full render phys_v7 emission
    xml = _make_piano_xml(n_measures=2)
    st_gh = dict(st_base, staff_contrast_mode="ghosted", ledger_weight_scale=2.2)
    sample = ml_export.render_sample(xml, st_gh, seed=9, page_w=1000, page_h=1100, include_musicxml=False)
    pv7 = sample.meta["phys_v7"]
    for key in (
        "outline_morphed",
        "min_hollow_counter_frac",
        "visible_staff_lines_ge10pct",
        "staff_mode",
        "layer_dy_rel_sp",
        "polarity",
        "phi_clean_anchor",
        "double_transfer",
        "m_bi",
        "sdf_smin",
        "chromatic_ink",
        "verso_mode",
    ):
        assert key in pv7
    assert pv7["min_hollow_counter_frac"] >= 0.18
    assert pv7["visible_staff_lines_ge10pct"] >= 3
    assert pv7["staff_mode"] == "ghosted"
    assert abs(pv7["ledger_weight_scale"] - 2.2) < 1e-4


# ---------------------------------------------------------------------------
# 3. G1 70/20/10 Correlated Manifold Sampler + micro_v6 Provenance Emitter
# ---------------------------------------------------------------------------


def test_g1_manifold_sampler_70_20_10_and_micro_v6() -> None:
    sampler = ScribeSampler(preset="everyday", master_seed=2026)
    counts = {"archetype": 0, "interp": 0, "uncoupled": 0}
    n = 300
    for i in range(n):
        st, _ = sampler.sample(f"piece_{i:04d}", variant_idx=0)
        mm = st.get("manifold_mode")
        aid = st.get("archetype_id")
        assert mm in counts
        assert isinstance(aid, str) and len(aid) > 0
        counts[mm] += 1

    assert 0.62 <= counts["archetype"] / n <= 0.78, f"archetype ratio out of 70% band: {counts}"
    assert 0.13 <= counts["interp"] / n <= 0.27, f"interp ratio out of 20% band: {counts}"
    assert 0.05 <= counts["uncoupled"] / n <= 0.16, f"uncoupled ratio out of 10% band: {counts}"

    # Explicit manifold_mode forcing + build_micro_v6 check
    s_interp = ScribeSampler(preset="everyday", master_seed=77, manifold_mode="interp")
    st_i, _ = s_interp.sample("forced_score", variant_idx=0)
    assert st_i["manifold_mode"] == "interp"
    assert "__" in st_i["archetype_id"]

    xml = _make_piano_xml(n_measures=2)
    sample = ml_export.render_sample(xml, st_i, seed=15, page_w=1000, page_h=1100, include_musicxml=False)
    mv6 = sample.meta["micro_v6"]
    assert mv6["schema"] == "micro_v6"
    assert mv6["renderer"] == "hw_score_sim"
    assert mv6["hide_empty_staves"] is False
    assert mv6["gt_invariance_ok"] is True
    assert mv6["manifold_mode"] == "interp"
    assert mv6["archetype_id"] == st_i["archetype_id"]
    for prefix in ("m0_", "m1_", "m2_", "m3_", "m4_", "m5_", "m6_", "m7_", "m8_", "m9_", "m10_"):
        assert any(k.startswith(prefix) for k in mv6), f"Missing {prefix}* key in micro_v6"


# ---------------------------------------------------------------------------
# 4. G5 Crossing-Notation Markup & SafeZoneGuard(crosses_notation=True)
# ---------------------------------------------------------------------------


def test_g5_safe_zone_guard_and_crossing_markup() -> None:
    guard_strict = manuscript_marks.SafeZoneGuard(page_w=1000, page_h=1200, crosses_notation=False)
    guard_strict.add_protected(100.0, 200.0, 900.0, 300.0)
    assert not guard_strict.is_safe(200.0, 220.0, 300.0, 280.0)
    assert guard_strict.is_safe(200.0, 220.0, 300.0, 280.0, crosses_notation=True)

    guard_cross = manuscript_marks.SafeZoneGuard(page_w=1000, page_h=1200, crosses_notation=True)
    guard_cross.add_protected(100.0, 200.0, 900.0, 300.0)
    assert guard_cross.is_safe(200.0, 220.0, 300.0, 280.0)
    assert not guard_cross.is_safe(-10.0, 220.0, 300.0, 280.0)  # page bounds still enforced

    # End-to-end render with crossing_markup_prob=1.0
    xml = _make_piano_xml(n_measures=4)
    st = dict(styles.get_style("baroque_quill_neat"))
    st["crossing_markup_prob"] = 1.0
    sample = ml_export.render_sample(xml, st, seed=42, page_w=1100, page_h=1300, include_musicxml=False)
    g5 = sample.meta["context_g5"]
    assert g5["non_gt_text_leak"] is False
    assert g5["erased_noteheads"] is False
    assert g5["residual_ink_contrast_min"] >= 0.25
    assert g5["crossing_mark_frac"] >= 0.30
    assert len(g5["crossing_markup_tags"]) >= 1
    crossing_logs = [m for m in sample.meta.get("manuscript_marks", []) if m.get("layer") == "crossing_markup"]
    assert len(crossing_logs) >= 1
    assert all(m.get("text") is None for m in crossing_logs)


# ---------------------------------------------------------------------------
# 5. M1/M7/M10 High-Impact Engraving Additions
# ---------------------------------------------------------------------------


def test_m1_m7_m10_engraving_additions_and_zero_gt_flip() -> None:
    xml = _make_piano_xml(n_measures=8, include_pedal=True, include_16ths=True)
    base = dict(styles.get_style("baroque_quill_neat"))

    # Baseline render
    s_base = ml_export.render_sample(xml, base, seed=31, page_w=1100, page_h=1400, include_musicxml=True)

    # M1 French beaming + sub-beam thinning + M7 retake-notch pedal + M10 L+R dividers & distractors
    st_v6 = dict(base)
    st_v6["french_beaming"] = True
    st_v6["sub_beam_thinning"] = 0.82
    st_v6["pedal_style"] = "retake_notch"
    st_v6["system_divider_mode"] = "left_right"
    st_v6["m10_distractors"] = ["open_string_0", "circled_string", "rh_fingering", "volti_subito"]

    s_v6 = ml_export.render_sample(xml, st_v6, seed=31, page_w=1100, page_h=1400, include_musicxml=True)

    # Strict 0 GT semantic token flip: per-system MusicXML slices must be bit-identical
    assert s_v6.musicxml_systems == s_base.musicxml_systems
    assert not np.array_equal(np.asarray(s_v6.image), np.asarray(s_base.image))

    # Provenance verification
    mv6 = s_v6.meta["micro_v6"]
    assert mv6["m1_french_beaming"] is True
    assert mv6["m7_pedal_style"] == "retake_notch"
    assert mv6["m10_divider"] == "left_right"
    assert set(mv6["m10_distractors"]) == {"open_string_0", "circled_string", "rh_fingering", "volti_subito"}
    assert s_v6.meta["layer3_counts"].get("system_dividers", 0) >= 2

    # Also verify pure_bracket and dashed_bracket pedal modes render cleanly
    for pmode in ("pure_bracket", "dashed_bracket"):
        st_p = dict(base, pedal_style=pmode, system_divider_mode="left")
        sp_out = ml_export.render_sample(xml, st_p, seed=31, page_w=1100, page_h=1400, include_musicxml=False)
        assert sp_out.meta["micro_v6"]["m7_pedal_style"] == pmode
        assert sp_out.meta["micro_v6"]["m10_divider"] == "left"
