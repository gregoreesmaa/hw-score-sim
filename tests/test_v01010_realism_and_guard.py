"""Unit tests for v0.10.10 archival scale, macro-layout, paper spectrum diversity, and polyline OOM guard."""

from __future__ import annotations

import inspect
import random
from pathlib import Path

import numpy as np

from hw_score_sim import modern_presets, profile_resolver, renderer, stroke_engine
from hw_score_sim.musescore_compat import parse_score


def _write_simple_score(path: Path, n_measures: int = 24) -> Path:
    ms = []
    for m in range(n_measures):
        attrs = (
            "<attributes><divisions>2</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 0
            else ""
        )
        ms.append(
            f'<measure number="{m + 1}">{attrs}'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">end</beam></note>'
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>'
            '<note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>'
            '<note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>'
            "</measure>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(ms)}</part></score-partwise>',
        encoding="utf-8",
    )
    return path


def test_v01010_polyline_point_count_guard_prevents_oom() -> None:
    """Runaway polylines, non-finite coords, and >8192 disc stamps are safely capped without OOM."""
    # 1. Runaway 1e9-length polyline in _resample_polyline
    runaway = np.array([[10.0, 20.0], [1.0e9, 1.0e9]], dtype=np.float64)
    res_pts, t_norm, _ = stroke_engine._resample_polyline(runaway, step_px=0.5)
    assert len(res_pts) == stroke_engine.MAX_POLYLINE_PTS
    assert len(t_norm) == stroke_engine.MAX_POLYLINE_PTS

    # 2. Non-finite coordinates are filtered cleanly
    nan_pts = np.array([[10.0, 20.0], [np.nan, 30.0], [np.inf, 40.0], [50.0, 60.0]], dtype=np.float64)
    res_nf, _, total_len = stroke_engine._resample_polyline(nan_pts, step_px=1.0)
    assert np.all(np.isfinite(res_nf))
    assert total_len > 10.0

    # 3. draw_calligraphic_polyline on runaway & 20k-point polylines completes safely
    canvas = stroke_engine.StrokeCanvas(width=128, height=128, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    stroke_engine.draw_calligraphic_polyline(canvas, runaway, (0.1, 0.1, 0.1), 2.0, {}, kind="generic")
    huge_poly = np.column_stack((np.linspace(10.0, 110.0, 20000), np.linspace(10.0, 110.0, 20000)))
    stroke_engine.draw_calligraphic_polyline(canvas, huge_poly, (0.1, 0.1, 0.1), 2.0, {}, kind="beam")
    assert float(canvas.buf.min()) < 0.8

    # 4. Direct _stamp_discs_to_canvas with 20k discs + out-of-bounds/NaN discs
    xs = np.linspace(-5000.0, 5000.0, 20000)
    ys = np.linspace(20.0, 100.0, 20000)
    xs[0] = np.nan
    radii = np.full(20000, 1.5, dtype=np.float64)
    alphas = np.ones(20000, dtype=np.float64)
    stroke_engine._stamp_discs_to_canvas(
        canvas, xs, ys, radii, alphas, np.array([0.1, 0.1, 0.1], dtype=np.float32), 0.9, 0.1
    )


def test_v01010_archival_sp_centering_and_macro_layout_diversity(tmp_path: Path) -> None:
    """Archival geometry trims large_scale_prob to ~0.11, centers sp@1024, and diversifies borders/headers/gaps."""
    sig = inspect.signature(profile_resolver.sample_archival_page_geometry)
    assert 0.10 <= float(sig.parameters["large_scale_prob"].default) <= 0.12

    score = parse_score(_write_simple_score(tmp_path / "s.musicxml", n_measures=32))
    sp_1024s = []
    borders = set()
    furns = set()
    jitters = []
    for i in range(120):
        pw, ph, layout = profile_resolver.sample_archival_page_geometry(9000 + i)
        st = profile_resolver.apply_dense_archival_profile(
            {"name": f"v01010_arch_{i:03d}", "era": "classical"},
            layout_profile=layout,
        )
        borders.add(st.get("scanner_border_mode"))
        furns.add(st.get("page_furniture_mode"))
        jitters.append(float(st.get("inter_system_gap_jitter", 0.0)))
        systems = renderer.layout_score_pages(score, page_w=pw, page_h=ph, style=st, rng=random.Random(100 + i))
        if systems and systems[0].staves:
            sp_1024 = systems[0].staves[0].sp * (1024.0 / float(max(pw, ph)))
            sp_1024s.append(sp_1024)

    sp_arr = np.asarray(sp_1024s)
    med_sp = float(np.median(sp_arr))
    assert 6.2 <= med_sp <= 9.2, f"Expected archival median sp@1024 in [6.2, 9.2], got {med_sp:.2f}"
    assert float(np.percentile(sp_arr, 90)) >= 9.0, "Preserve upper sp@1024 tail"
    assert len(borders) >= 4
    assert len(furns) >= 3
    assert min(jitters) >= 0.05 and max(jitters) <= 0.17

    # Non-uniform inter-system gaps when inter_system_gap_jitter > 0
    st_jit = {"inter_system_gap_jitter": 0.15, "dense_archival": True, "target_staves_per_page": 12}
    systems = renderer.layout_score_pages(score, page_w=1600, page_h=2200, style=st_jit, rng=random.Random(7))
    active = [s for s in systems if not s.is_blank_prerule]
    assert len(active) >= 4
    gaps = [active[k + 1].staves[0].y_center - active[k].staves[0].y_center for k in range(len(active) - 1)]
    assert float(np.std(gaps)) > 1.0


def test_v01010_paper_spectrum_and_sensor_grain_variance() -> None:
    """Archival and modern presets broaden paper grain/mottle & multi-scanner optical_sensor_grain variance."""
    grains, mottles, crisps = [], [], []
    for i in range(150):
        st = profile_resolver.apply_scan_ink_profile({"name": f"sc_var_{i:03d}", "era": "classical"})
        grains.append(float(st["paper_grain"]))
        mottles.append(float(st["paper_mottle"]))
        crisps.append(float(st["edge_crispness"]))
    assert max(grains) - min(grains) >= 0.07
    assert max(mottles) - min(mottles) >= 0.08
    assert max(crisps) <= 0.68

    mod_grains = [
        float(st["optical_sensor_grain"])
        for i in range(150)
        for st in [modern_presets.sample_modern_preset(seed=5000 + i, jitter=True)]
        if not st.get("is_tablet_stylus", False)
    ]
    assert 0.005 <= min(mod_grains) < 0.007 and 0.008 < max(mod_grains) <= 0.0095
