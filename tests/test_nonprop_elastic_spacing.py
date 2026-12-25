"""Focused unit tests for non-proportional column-elastic HW spacing (i46-05).

Verifies:
- ``quasi_uniform_elastic``, ``measure_cramped_elastic``, and upgraded
  ``density_driven`` render cleanly with ``onset_inversions == 0`` and
  ``min_onset_gap_sp >= 0.90``.
- Near-zero duration correlation (``|spearman_dx_dt| <= 0.25``, ``R^2(dx, log2(dt)) <= 0.08``)
  for ``quasi_uniform_elastic`` and ``measure_cramped_elastic`` vs ``> 0.50`` for ``duration``.
- ``measure_cramped_elastic`` creates wide opening beats and squeezed bar endings.
- ``density_driven`` uses Smashcima log-normal column-elastic multipliers.
- Full seed determinism across all non-proportional modes.
- ``modern_tablet_stylus`` stays locked to ``"duration"`` with zero phase lag.
- Per-column multi-staff phase lag stays bounded in ``[-1.2, +1.2] sp`` and respects explicit ``0.0``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim import layout_quirks, ml_export, renderer, styles
from hw_score_sim.musescore_compat import NoteEvent


def _make_mixed_duration_piano_xml(n_measures: int = 6) -> str:
    """Build a valid 2-staff MusicXML 3.1 score with 16ths, eighths, quarters, and half notes."""
    p1_measures: list[str] = []
    p2_measures: list[str] = []
    for m in range(1, n_measures + 1):
        a1 = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        a2 = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>F</sign><line>4</line></clef></attributes>"
            if m == 1
            else ""
        )
        notes1 = (
            "<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>"
            '<beam number="1">begin</beam><beam number="2">begin</beam></note>'
            "<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>"
            '<beam number="1">continue</beam><beam number="2">continue</beam></note>'
            "<note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>"
            '<beam number="1">continue</beam><beam number="2">continue</beam></note>'
            "<note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type>"
            '<beam number="1">end</beam><beam number="2">end</beam></note>'
            "<note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>"
            '<beam number="1">begin</beam></note>'
            "<note><pitch><step>A</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type>"
            '<beam number="1">end</beam></note>'
            "<note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
        )
        notes2 = (
            "<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
            "<note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
            "<note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
            "<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>"
        )
        p1_measures.append(f'<measure number="{m}">{a1}{notes1}</measure>')
        p2_measures.append(f'<measure number="{m}">{a2}{notes2}</measure>')

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<work><work-title>NonProp Elastic Spacing Test</work-title></work>'
        '<part-list>'
        '<score-part id="P1"><part-name>RH</part-name></score-part>'
        '<score-part id="P2"><part-name>LH</part-name></score-part>'
        '</part-list>'
        f'<part id="P1">{"".join(p1_measures)}</part>'
        f'<part id="P2">{"".join(p2_measures)}</part>'
        '</score-partwise>'
    )


@pytest.mark.parametrize("mode", ("quasi_uniform_elastic", "measure_cramped_elastic", "density_driven"))
def test_nonprop_elastic_modes_render_clean_and_deterministic(mode: str) -> None:
    xml = _make_mixed_duration_piano_xml(n_measures=4)
    st = dict(styles.get_style("baroque_quill_neat"))
    st["hw_spacing_mode"] = mode

    s1 = ml_export.render_sample(xml, st, seed=4242, page_w=1200, page_h=1400, include_musicxml=False)
    s2 = ml_export.render_sample(xml, st, seed=4242, page_w=1200, page_h=1400, include_musicxml=False)

    assert np.array_equal(np.asarray(s1.image), np.asarray(s2.image))
    sp_v6 = s1.meta["spatial_v6"]
    assert sp_v6["hw_spacing_mode"] == mode
    assert sp_v6["onset_inversions"] == 0
    assert sp_v6["min_onset_gap_sp"] >= 0.90
    assert "r2_dx_dt" in sp_v6
    assert 0.0 <= float(sp_v6["r2_dx_dt"]) <= 1.0
    assert 0.0 <= float(sp_v6["cross_staff_beat_drift_sp"]) <= 1.20


@pytest.mark.parametrize("mode", ("quasi_uniform_elastic", "measure_cramped_elastic", "density_driven"))
def test_nonprop_elastic_compute_quirky_note_positions_g2_and_determinism(mode: str) -> None:
    beats = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    durs = [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 2.0, 1.0]
    sp = 12.0
    st = dict(styles.get_style("baroque_quill_neat"), hw_spacing_mode=mode)

    xs1 = layout_quirks.compute_quirky_note_positions(
        beats, 100.0, 520.0, sp, st, np.random.default_rng(77), durations=durs
    )
    xs2 = layout_quirks.compute_quirky_note_positions(
        beats, 100.0, 520.0, sp, st, np.random.default_rng(77), durations=durs
    )
    assert xs1 == xs2
    gaps_sp = [(xs1[i + 1] - xs1[i]) / sp for i in range(len(xs1) - 1)]
    assert all(g >= 0.90 - 1e-6 for g in gaps_sp), f"{mode} violated min gap: {gaps_sp}"
    assert all(xs1[i + 1] > xs1[i] for i in range(len(xs1) - 1))


def test_r2_dx_dt_decoupled_for_nonprop_vs_duration_mode() -> None:
    # Mixed durations spanning 16x range (0.25 to 4.0 beats), randomized across bar positions
    # so bar-end cramming is not confounded with a single fixed duration ordering.
    base_durs = np.asarray([0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 1.0, 1.0, 2.0, 4.0], dtype=np.float64)
    sp = 10.0

    def _stats_for_mode(mode: str, n_trials: int = 80) -> tuple[float, float, float]:
        all_dx: list[float] = []
        all_log_dt: list[float] = []
        all_dt: list[float] = []
        all_cv: list[float] = []
        perm_rng = np.random.default_rng(777)
        for s in range(n_trials):
            durs_seq = perm_rng.permutation(base_durs)
            beats = np.concatenate(([0.0], np.cumsum(durs_seq))).tolist()
            durs = durs_seq.tolist() + [1.0]
            log_dt = np.log2(durs_seq)
            st = dict(
                styles.get_style("baroque_quill_neat"),
                hw_spacing_mode=mode,
                duration_spacing_gamma=1.0,
                spacing_jitter=0.05 if mode == "duration" else 0.20,
                end_bar_cram=0.0 if mode == "duration" else 0.15,
                bar_end_panic_strength=0.0,
            )
            xs = layout_quirks.compute_quirky_note_positions(
                beats, 100.0, 1100.0, sp, st, np.random.default_rng(1000 + s), durations=durs
            )
            dx = np.diff(np.asarray(xs, dtype=np.float64))
            all_dx.extend(dx.tolist())
            all_log_dt.extend(log_dt.tolist())
            all_dt.extend(durs_seq.tolist())
            all_cv.append(float(np.std(dx) / max(float(np.mean(dx)), 1e-6)))
        dx_arr = np.asarray(all_dx, dtype=np.float64)
        ldt_arr = np.asarray(all_log_dt, dtype=np.float64)
        dt_arr = np.asarray(all_dt, dtype=np.float64)
        r_lin = float(np.corrcoef(dx_arr, ldt_arr)[0, 1])
        r2 = r_lin * r_lin
        rx = np.argsort(np.argsort(dx_arr)).astype(np.float64)
        rt = np.argsort(np.argsort(dt_arr)).astype(np.float64)
        spearman = float(np.corrcoef(rx, rt)[0, 1])
        return spearman, r2, float(np.mean(all_cv))

    sp_dur, r2_dur, _ = _stats_for_mode("duration")
    sp_qu, r2_qu, cv_qu = _stats_for_mode("quasi_uniform_elastic")
    sp_mc, r2_mc, _ = _stats_for_mode("measure_cramped_elastic")
    sp_dd, r2_dd, cv_dd = _stats_for_mode("density_driven")

    assert sp_dur > 0.50 and r2_dur > 0.50
    assert abs(sp_qu) <= 0.25 and r2_qu <= 0.08
    assert abs(sp_mc) <= 0.25 and r2_mc <= 0.08
    assert abs(sp_dd) <= 0.25 and r2_dd <= 0.08
    # Column-elastic log-normal warping gives substantially higher interval CV than uniform(0.88, 1.14) (~0.075)
    assert cv_qu >= 0.22
    assert cv_dd >= 0.20


def test_measure_cramped_elastic_squeezes_final_third_vs_opening_third() -> None:
    beats = [float(i) for i in range(10)]
    durs = [1.0] * 10
    sp = 10.0
    opening_means: list[float] = []
    closing_means: list[float] = []

    for s in range(60):
        st = dict(
            styles.get_style("baroque_quill_neat"),
            hw_spacing_mode="measure_cramped_elastic",
        )
        xs = layout_quirks.compute_quirky_note_positions(
            beats, 100.0, 900.0, sp, st, np.random.default_rng(500 + s), durations=durs
        )
        gaps = np.diff(np.asarray(xs, dtype=np.float64))
        norm_gaps = gaps / max(float(np.mean(gaps)), 1e-6)
        opening_means.append(float(np.mean(norm_gaps[:3])))
        closing_means.append(float(np.mean(norm_gaps[-3:])))

    assert float(np.mean(closing_means)) < float(np.mean(opening_means)) * 0.75


def test_tablet_stylus_stays_untouched_and_explicit_zero_drift_respected() -> None:
    xml = _make_mixed_duration_piano_xml(n_measures=4)
    st_tab = dict(styles.get_style("baroque_quill_neat"))
    st_tab["is_tablet_stylus"] = True
    st_tab["substrate"] = "tablet_dark"
    st_tab["hw_spacing_mode"] = "quasi_uniform_elastic"
    s_tab = ml_export.render_sample(xml, st_tab, seed=19, page_w=1200, page_h=1400, include_musicxml=False)
    assert s_tab.meta["spatial_v6"]["hw_spacing_mode"] == "duration"
    assert s_tab.meta["spatial_v6"]["cross_staff_beat_drift_sp"] == 0.0

    # Explicit cross_staff_beat_drift_sp=0.0 is respected even in non-proportional mode
    st_zero = dict(
        styles.get_style("baroque_quill_neat"),
        hw_spacing_mode="quasi_uniform_elastic",
        cross_staff_beat_drift_sp=0.0,
    )
    s_zero = ml_export.render_sample(xml, st_zero, seed=19, page_w=1200, page_h=1400, include_musicxml=False)
    assert s_zero.meta["spatial_v6"]["cross_staff_beat_drift_sp"] == 0.0
    assert s_zero.meta["spatial_v6"]["hw_spacing_mode"] == "quasi_uniform_elastic"

    # Default multi-staff non-prop elastic enables bounded per-column phase lag (0.4..1.2 sp)
    st_auto = dict(
        styles.get_style("baroque_quill_neat"),
        hw_spacing_mode="measure_cramped_elastic",
    )
    s_auto = ml_export.render_sample(xml, st_auto, seed=19, page_w=1200, page_h=1400, include_musicxml=False)
    assert 0.40 <= float(s_auto.meta["spatial_v6"]["cross_staff_beat_drift_sp"]) <= 1.20
    assert s_auto.meta["spatial_v6"]["onset_inversions"] == 0


def test_beat_x_map_fallback_works_without_compute_quirky_note_positions() -> None:
    class _EmptyLayout:
        pass

    events = [
        NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="16th", beat_offset=i * 0.25, voice=1)
        for i in range(6)
    ]
    for mode in ("quasi_uniform_elastic", "measure_cramped_elastic", "density_driven"):
        st = dict(styles.get_style("baroque_quill_neat"), hw_spacing_mode=mode)
        ev_xs, _ = renderer._compute_beat_x_map(
            _EmptyLayout(), 100.0, 500.0, 12.0, events, [], st, np.random.default_rng(13)
        )
        assert len(ev_xs) == len(events)
        assert all(ev_xs[i + 1] - ev_xs[i] >= 0.90 * 12.0 - 1e-6 for i in range(len(ev_xs) - 1))
