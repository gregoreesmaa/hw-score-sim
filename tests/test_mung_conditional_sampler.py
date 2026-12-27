"""Unit and integration tests for BiomechanicalMotorSampler & B-spline staff curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hw_score_sim import layout_quirks, modern_presets, profile_resolver, renderer, styles
from hw_score_sim.mung_conditional_sampler import (
    CANONICAL_ERAS,
    HARD_PITCH_SLOP_MAX_SP,
    MAX_BSPLINE_AMPLITUDE_SP,
    MIN_ACCIDENTAL_X_OFFSET_SP,
    MIN_NOTE_COL_GAP_SP,
    OFFSET_KEYS,
    BiomechanicalMotorSampler,
    EmpiricalMungConditionalSampler,
    build_bspline_staff_y,
    clamp_monotonic_note_xs,
    normalize_scribe_era,
)


def test_sampler_determinism() -> None:
    assert EmpiricalMungConditionalSampler is BiomechanicalMotorSampler
    s1 = BiomechanicalMotorSampler()
    s2 = BiomechanicalMotorSampler()

    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)
    out1 = [
        s1.sample(
            stem_dir=1 if i % 2 == 0 else -1,
            beam_count=i % 3,
            staff_step=(i * 3 - 4),
            chord_size=1 + (i % 4),
            local_density=0.15 * (i % 7),
            scribe_era="romantic",
            rng=rng1,
        )
        for i in range(25)
    ]
    out2 = [
        s2.sample(
            stem_dir=1 if i % 2 == 0 else -1,
            beam_count=i % 3,
            staff_step=(i * 3 - 4),
            chord_size=1 + (i % 4),
            local_density=0.15 * (i % 7),
            scribe_era="romantic",
            rng=rng2,
        )
        for i in range(25)
    ]
    assert out1 == out2

    # Different seed produces different samples
    rng3 = np.random.default_rng(99999)
    out3 = s1.sample(stem_dir=1, beam_count=2, staff_step=4, chord_size=3, local_density=0.5, rng=rng3)
    assert out3 != out1[0]
    assert tuple(out3.keys()) == OFFSET_KEYS


def test_sampler_correlated_covariance() -> None:
    sampler = BiomechanicalMotorSampler()
    rng = np.random.default_rng(2026)
    n = 1200
    samples = [
        sampler.sample(
            stem_dir=1,
            beam_count=2,
            staff_step=4,
            chord_size=3,
            local_density=0.45,
            scribe_era="classical",
            rng=rng,
        )
        for _ in range(n)
    ]

    acc = np.array([s["accidental_x_offset_sp"] for s in samples])
    col = np.array([s["note_col_gap_sp"] for s in samples])
    gap = np.array([s["beam_junction_gap_sp"] for s in samples])

    corr_acc_col = float(np.corrcoef(acc, col)[0, 1])
    corr_gap_col = float(np.corrcoef(gap, col)[0, 1])
    assert corr_acc_col > 0.25, f"Expected positive accidental/col correlation, got {corr_acc_col:.3f}"
    assert corr_gap_col < -0.15, f"Expected negative beam-gap/col correlation, got {corr_gap_col:.3f}"


def test_dense_bars_compress_gaps_and_increase_beam_gap() -> None:
    sampler = BiomechanicalMotorSampler()
    rng_sparse = np.random.default_rng(101)
    rng_dense = np.random.default_rng(101)

    sparse = [
        sampler.sample(stem_dir=1, beam_count=1, staff_step=4, chord_size=2, local_density=0.10, rng=rng_sparse)
        for _ in range(400)
    ]
    dense = [
        sampler.sample(stem_dir=1, beam_count=1, staff_step=4, chord_size=2, local_density=0.92, rng=rng_dense)
        for _ in range(400)
    ]

    mean_col_sparse = float(np.mean([s["note_col_gap_sp"] for s in sparse]))
    mean_col_dense = float(np.mean([s["note_col_gap_sp"] for s in dense]))
    assert mean_col_dense < mean_col_sparse - 0.80

    mean_acc_sparse = float(np.mean([s["accidental_x_offset_sp"] for s in sparse]))
    mean_acc_dense = float(np.mean([s["accidental_x_offset_sp"] for s in dense]))
    assert mean_acc_dense < mean_acc_sparse - 0.15

    mean_gap_sparse = float(np.mean([s["beam_junction_gap_sp"] for s in sparse]))
    mean_gap_dense = float(np.mean([s["beam_junction_gap_sp"] for s in dense]))
    assert mean_gap_dense > mean_gap_sparse + 0.02


def test_ledger_lines_shorten_stems() -> None:
    sampler = BiomechanicalMotorSampler()
    for s_dir in (1, -1):
        rng_in = np.random.default_rng(42)
        rng_hi = np.random.default_rng(42)
        rng_lo = np.random.default_rng(42)

        in_staff = [
            sampler.sample(stem_dir=s_dir, beam_count=0, staff_step=4, chord_size=1, local_density=0.35, rng=rng_in)
            for _ in range(300)
        ]
        high_ledger = [
            sampler.sample(stem_dir=s_dir, beam_count=0, staff_step=13, chord_size=1, local_density=0.35, rng=rng_hi)
            for _ in range(300)
        ]
        low_ledger = [
            sampler.sample(stem_dir=s_dir, beam_count=0, staff_step=-5, chord_size=1, local_density=0.35, rng=rng_lo)
            for _ in range(300)
        ]

        m_in = float(np.mean([s["stem_len_sp"] for s in in_staff]))
        m_hi = float(np.mean([s["stem_len_sp"] for s in high_ledger]))
        m_lo = float(np.mean([s["stem_len_sp"] for s in low_ledger]))
        assert m_hi < m_in - 0.30, f"High ledger stem should shorten (dir={s_dir}): {m_hi:.3f} vs {m_in:.3f}"
        assert m_lo < m_in - 0.30, f"Low ledger stem should shorten (dir={s_dir}): {m_lo:.3f} vs {m_in:.3f}"


def test_stem_up_vs_stem_down_asymmetry_and_calibrated_range() -> None:
    sampler = BiomechanicalMotorSampler()
    for era in CANONICAL_ERAS:
        rng_u = np.random.default_rng(777)
        rng_d = np.random.default_rng(777)
        up = [
            sampler.sample(stem_dir="up", beam_count=0, staff_step=4, chord_size=1, local_density=0.35, scribe_era=era, rng=rng_u)
            for _ in range(400)
        ]
        dn = [
            sampler.sample(stem_dir="down", beam_count=0, staff_step=4, chord_size=1, local_density=0.35, scribe_era=era, rng=rng_d)
            for _ in range(400)
        ]
        m_up = float(np.mean([s["stem_len_sp"] for s in up]))
        m_dn = float(np.mean([s["stem_len_sp"] for s in dn]))
        assert 3.30 <= m_up <= 4.20, f"{era} stem_up mean {m_up:.3f} outside [3.3, 4.2]"
        assert 3.30 <= m_dn <= 4.20, f"{era} stem_down mean {m_dn:.3f} outside [3.3, 4.2]"
        assert abs(m_up - m_dn) >= 0.25, f"{era} stem_up vs stem_down asymmetry too small: {m_up:.3f} vs {m_dn:.3f}"


def test_beam_and_chord_structural_invariants() -> None:
    sampler = BiomechanicalMotorSampler(seed=314)
    unbeamed_single = sampler.sample(stem_dir=1, beam_count=0, staff_step=4, chord_size=1, local_density=0.8)
    assert unbeamed_single["beam_junction_gap_sp"] == 0.0
    assert unbeamed_single["chord_tilt_sp"] == 0.0

    # Multi-beam (16th/32nd) increases stem length vs single beam
    rng1 = np.random.default_rng(88)
    rng3 = np.random.default_rng(88)
    b1 = [sampler.sample(beam_count=1, rng=rng1)["stem_len_sp"] for _ in range(200)]
    b3 = [sampler.sample(beam_count=3, rng=rng3)["stem_len_sp"] for _ in range(200)]
    assert float(np.mean(b3)) > float(np.mean(b1)) + 0.30

    # Chord size >= 2 produces non-zero tilt
    ch = [sampler.sample(chord_size=4, local_density=0.3)["chord_tilt_sp"] for _ in range(50)]
    assert any(abs(v) > 1e-4 for v in ch)


def test_hard_pitch_slop_and_monotonic_collision_clamps() -> None:
    sampler = BiomechanicalMotorSampler()
    rng = np.random.default_rng(999)
    for _ in range(2000):
        out = sampler.sample(
            stem_dir=1 if rng.random() < 0.5 else -1,
            beam_count=int(rng.integers(0, 5)),
            staff_step=int(rng.integers(-6, 15)),
            chord_size=int(rng.integers(1, 6)),
            local_density=1.0,
            scribe_era="jazz",
            rng=rng,
        )
        assert abs(out["pitch_y_slop_sp"]) <= HARD_PITCH_SLOP_MAX_SP + 1e-12
        assert out["note_col_gap_sp"] >= MIN_NOTE_COL_GAP_SP - 1e-12
        assert out["accidental_x_offset_sp"] >= MIN_ACCIDENTAL_X_OFFSET_SP - 1e-12

    # Monotonic clamp utility on scrambled / colliding positions
    sp = 12.0
    xs_bad = [105.0, 102.0, 102.5, 198.0, 199.0]
    clamped = clamp_monotonic_note_xs(xs_bad, bar_x0=100.0, bar_x1=200.0, sp=sp)
    assert clamped[0] >= 100.0
    assert clamped[-1] <= 200.0
    for a, b in zip(clamped, clamped[1:]):
        assert b - a >= MIN_NOTE_COL_GAP_SP * sp - 1e-6


def test_all_registered_style_eras_normalize_cleanly() -> None:
    for spec in styles.SCRIBE_STYLES.values():
        norm = normalize_scribe_era(spec.get("era"))
        assert norm in CANONICAL_ERAS


def test_bspline_staff_determinism_bounds_smoothness_and_no_collision() -> None:
    x = np.linspace(40.0, 960.0, 240)
    sp = 12.0
    y_base = 200.0

    y1 = build_bspline_staff_y(x, y_base=y_base, sp=sp, rng=np.random.default_rng(55), n_knots=5, amplitude_sp=0.45)
    y2 = build_bspline_staff_y(x, y_base=y_base, sp=sp, rng=np.random.default_rng(55), n_knots=5, amplitude_sp=0.45)
    np.testing.assert_array_equal(y1, y2)

    # Strict convex-hull vertical bound
    dev = np.abs(y1 - y_base)
    assert float(np.max(dev)) <= 0.45 * sp + 1e-9
    assert float(np.max(dev)) > 0.05 * sp  # actually wanders

    # C^2 smoothness: second difference bounded smoothly (no jumps or hard-clip kinks)
    dx = float(x[1] - x[0])
    d2 = np.diff(y1, n=2) / (dx * dx)
    assert np.all(np.isfinite(d2))
    assert float(np.max(np.abs(np.diff(d2)))) < 0.01  # continuous curvature

    # Multi-inflection freehand wander across multiple seeds
    inflection_counts = []
    for seed in range(20):
        yc = build_bspline_staff_y(x, y_base=y_base, sp=sp, rng=np.random.default_rng(seed), n_knots=5, amplitude_sp=0.45)
        dy = np.diff(yc)
        signs = np.sign(dy)
        signs = signs[signs != 0]
        changes = int(np.sum(signs[1:] != signs[:-1])) if len(signs) >= 2 else 0
        inflection_counts.append(changes)
    assert max(inflection_counts) >= 2

    # Even with oversized amplitude_sp, hard cap prevents adjacent staves (6*sp apart) from colliding
    for seed in range(50):
        r1 = np.random.default_rng(seed * 2)
        r2 = np.random.default_rng(seed * 2 + 1)
        upper_center = build_bspline_staff_y(x, y_base=100.0, sp=sp, rng=r1, n_knots=5, amplitude_sp=2.5)
        lower_center = build_bspline_staff_y(x, y_base=100.0 + 6.0 * sp, sp=sp, rng=r2, n_knots=5, amplitude_sp=2.5)
        assert float(np.max(np.abs(upper_center - 100.0))) <= MAX_BSPLINE_AMPLITUDE_SP * sp + 1e-9
        upper_bot_line = upper_center + 2.0 * sp
        lower_top_line = lower_center - 2.0 * sp
        assert np.all(upper_bot_line < lower_top_line)


def test_bspline_edge_cases_and_validation() -> None:
    # Scalar and constant x
    val = build_bspline_staff_y(50.0, y_base=100.0, sp=10.0, rng=np.random.default_rng(1))
    assert isinstance(val, float)
    assert abs(val - 100.0) <= 0.45 * 10.0 + 1e-9

    empty = build_bspline_staff_y([], y_base=100.0, sp=10.0, rng=np.random.default_rng(1))
    assert isinstance(empty, np.ndarray) and empty.size == 0

    with pytest.raises(ValueError):
        build_bspline_staff_y([0.0, 10.0], y_base=100.0, sp=-1.0, rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        build_bspline_staff_y([0.0, 10.0], y_base=100.0, sp=10.0, rng=np.random.default_rng(1), n_knots=1)
    with pytest.raises(ValueError):
        BiomechanicalMotorSampler().sample(stem_dir=0)
    with pytest.raises(ValueError):
        BiomechanicalMotorSampler().sample(beam_count=-1)
    with pytest.raises(ValueError):
        BiomechanicalMotorSampler().sample(chord_size=0)


def test_layout_quirks_opt_in_bspline_hook_backwards_compatible() -> None:
    style_default = {"staff_curve_px": 4.0, "staff_slope_deg": 0.5, "sp_jitter_frac": 0.02}
    y_fn_def, ctrl_def, sp_out = layout_quirks.build_curved_staff_y(
        50.0, 950.0, 250.0, 12.0, style_default, np.random.default_rng(77)
    )
    assert sp_out == 12.0
    assert ctrl_def.shape == (4, 2)
    # Default path remains exact cubic Bezier at endpoints
    assert abs(y_fn_def(50.0, 0) - ctrl_def[0, 1]) < 1e-9
    assert abs(y_fn_def(950.0, 0) - ctrl_def[3, 1]) < 1e-9

    style_opt = {
        "staff_curve_px": 4.0,
        "staff_slope_deg": 0.5,
        "sp_jitter_frac": 0.02,
        "use_bspline_staff": True,
        "staff_bspline_knots": 5,
        "staff_bspline_amp_sp": 0.45,
    }
    y_fn_opt, ctrl_opt, _ = layout_quirks.build_curved_staff_y(
        50.0, 950.0, 250.0, 12.0, style_opt, np.random.default_rng(77)
    )
    # Bezier control points come from same prefix RNG draws; B-spline adds bounded wander
    np.testing.assert_allclose(ctrl_opt, ctrl_def)
    xs = np.linspace(50.0, 950.0, 100)
    diffs = np.abs(np.asarray(y_fn_opt(xs, 0)) - np.asarray(y_fn_def(xs, 0)))
    assert float(np.max(diffs)) <= 0.45 * 12.0 + 1e-9
    assert float(np.max(diffs)) > 0.02 * 12.0


_INTEGRATION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Solo</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>2</duration><type>eighth</type><accidental>sharp</accidental><beam number="1">begin</beam></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type><beam number="1">end</beam></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><chord/><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>6</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>
"""


def test_style_wiring_bspline_and_motor_sampler_probabilities() -> None:
    # 18c/19c/20c handwritten styles resolve 0.30 B-spline & 0.85 motor-coupling probs
    for name in ("baroque_quill_neat", "beethoven_hurried_autograph", "student_ballpoint_blue"):
        prof = profile_resolver.resolve_page_and_expressive_profile(styles.get_style(name))
        assert prof["use_bspline_staff_prob"] == pytest.approx(0.30)
        assert prof["use_motor_sampler_prob"] == pytest.approx(0.85)
        assert prof["motor_coupling_strength"] > 0.0

    # Random scribe sampling populates both probabilities (0.30 on HW, 0.0 on tablet)
    rnd_hw = styles.sample_random_scribe(rng=np.random.default_rng(11))
    assert rnd_hw["use_bspline_staff_prob"] == pytest.approx(0.30)
    assert rnd_hw["use_motor_sampler_prob"] == pytest.approx(0.85)

    # Clean paper & tablet stylus stay rigid (0.0)
    prof_clean = profile_resolver.resolve_page_and_expressive_profile(styles.get_style("beethoven_hurried_autograph"), clean_paper=True)
    assert prof_clean["use_bspline_staff_prob"] == 0.0
    assert prof_clean["use_motor_sampler_prob"] == 0.0

    tab = modern_presets.get_modern_preset("modern_tablet_stylus", seed=5, jitter=False)
    assert tab["use_bspline_staff_prob"] == 0.0
    assert tab["use_motor_sampler_prob"] == 0.0
    assert tab["use_bspline_staff"] is False
    assert tab["use_motor_sampler"] is False

    # Rigid modern printed preset has 0.0 B-spline prob unless freehand_ruled_pad
    blue = modern_presets.get_modern_preset("modern_ballpoint_blue", seed=5, jitter=False)
    assert blue["use_bspline_staff_prob"] == 0.0
    assert profile_resolver.resolve_page_and_expressive_profile(blue)["use_bspline_staff_prob"] == 0.0


def test_renderer_wiring_determinism_and_probabilistic_activation(tmp_path: Path) -> None:
    xml_path = tmp_path / "wired.musicxml"
    xml_path.write_text(_INTEGRATION_XML, encoding="utf-8")

    st_base = styles.get_style("beethoven_hurried_autograph")
    st_off = dict(st_base, use_bspline_staff=False, use_motor_sampler=False)
    st_on = dict(st_base, use_bspline_staff=True, use_motor_sampler=True, staff_bspline_amp_sp=0.45)

    png_on_a = tmp_path / "on_a.png"
    png_on_b = tmp_path / "on_b.png"
    png_off = tmp_path / "off.png"

    gt_on_a = renderer.render_score_handwritten(xml_path, st_on, png_on_a, seed=42, page_w=1000, page_h=500)
    gt_on_b = renderer.render_score_handwritten(xml_path, st_on, png_on_b, seed=42, page_w=1000, page_h=500)
    gt_off = renderer.render_score_handwritten(xml_path, st_off, png_off, seed=42, page_w=1000, page_h=500)

    # Exact determinism
    assert png_on_a.read_bytes() == png_on_b.read_bytes()
    assert gt_on_a["style_metadata"]["use_bspline_staff"] is True
    assert gt_on_a["style_metadata"]["use_motor_sampler"] is True
    assert gt_off["style_metadata"]["use_bspline_staff"] is False
    assert gt_off["style_metadata"]["use_motor_sampler"] is False
    # Actually changes pixels when enabled vs disabled
    assert png_on_a.read_bytes() != png_off.read_bytes()
    # Spatial G2 invariants hold
    assert gt_on_a["spatial_v6"]["min_onset_gap_sp"] >= 0.90
    assert gt_on_a["spatial_v6"]["onset_inversions"] == 0

    # Probabilistic activation across 30 seeds on HW style (~30% B-spline)
    bsp_hits = 0
    mot_hits = 0
    for s in range(30):
        gt_s = renderer.render_score_handwritten(
            xml_path,
            "beethoven_hurried_autograph",
            tmp_path / f"probe_{s}.png",
            seed=100 + s,
            page_w=800,
            page_h=400,
        )
        if gt_s["style_metadata"]["use_bspline_staff"]:
            bsp_hits += 1
        if gt_s["style_metadata"]["use_motor_sampler"]:
            mot_hits += 1
    assert 3 <= bsp_hits <= 16, f"Expected ~30% B-spline activation, got {bsp_hits}/30"
    assert mot_hits >= 18, f"Expected >=60% motor sampler activation, got {mot_hits}/30"

    # clean_paper & tablet stay rigid
    gt_clean = renderer.render_score_handwritten(
        xml_path, "beethoven_hurried_autograph", tmp_path / "clean.png", seed=42, page_w=800, page_h=400, clean_paper=True
    )
    assert gt_clean["style_metadata"]["use_bspline_staff"] is False
    assert gt_clean["style_metadata"]["use_motor_sampler"] is False


def test_stem_none_defaults_from_staff_middle_and_renders_with_motor_sampler(tmp_path: Path) -> None:
    """Notes with <stem>none</stem> (stem_dir=0) must default cleanly from staff-middle pitch for motor sampler."""
    from hw_score_sim import musescore_compat, renderer, styles

    # Unit check on _resolve_note_stem_dir helper directly
    ev_low = musescore_compat.NoteEvent(
        staff_steps=[1], accidentals=[None], duration_kind="quarter", beat_offset=0.0, stem_dir=0
    )
    ev_high = musescore_compat.NoteEvent(
        staff_steps=[7], accidentals=[None], duration_kind="quarter", beat_offset=1.0, stem_dir=0
    )
    ev_unset = musescore_compat.NoteEvent(
        staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=2.0, stem_dir=None
    )
    assert renderer._resolve_note_stem_dir(
        ev_low, beam_group_dir={}, eff_bg=None, is_percussion=False, has_multi_voice=False, n_staff_lines=5, center_step=4.0
    ) == 1
    assert renderer._resolve_note_stem_dir(
        ev_high, beam_group_dir={}, eff_bg=None, is_percussion=False, has_multi_voice=False, n_staff_lines=5, center_step=4.0
    ) == -1
    assert renderer._resolve_note_stem_dir(
        ev_unset, beam_group_dir={}, eff_bg=None, is_percussion=False, has_multi_voice=False, n_staff_lines=5, center_step=4.0
    ) == -1

    # End-to-end MusicXML render with <stem>none</stem> (both unbeamed and beamed) + motor sampler forced ON
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Test</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type><stem>none</stem></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type><stem>none</stem></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><stem>none</stem><beam number="1">begin</beam></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><stem>none</stem><beam number="1">end</beam></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "stem_none.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    st_on = dict(styles.get_style("beethoven_hurried_autograph"), use_motor_sampler=True)
    out_png = tmp_path / "stem_none.png"
    gt = renderer.render_score_handwritten(xml_path, st_on, out_png, seed=7, page_w=900, page_h=450)
    assert out_png.is_file()
    assert gt["style_metadata"]["use_motor_sampler"] is True
