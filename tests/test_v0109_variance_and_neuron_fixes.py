"""Unit tests for v0.10.9 variance de-collapse and classifier-tell fixes."""

from __future__ import annotations

import inspect
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import glyph_variants, layout_quirks, modern_presets, profile_resolver, renderer, sampler, stroke_engine
from hw_score_sim.musescore_compat import parse_score


def _rgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0

    fx, fy, fz = _f(x), _f(y), _f(z)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def _write_multipart_score(path: Path, n_parts: int = 10, n_measures: int = 8) -> Path:
    part_list = "".join(f'<score-part id="P{p + 1}"><part-name>P{p + 1}</part-name></score-part>' for p in range(n_parts))
    parts_xml = []
    for p in range(n_parts):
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
        parts_xml.append(f'<part id="P{p + 1}">{"".join(ms)}</part>')
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<score-partwise version="3.1"><part-list>{part_list}</part-list>{"".join(parts_xml)}</score-partwise>',
        encoding="utf-8",
    )
    return path


def test_v0109_scan_ink_profile_multimodal_paper_bleed_illum_and_clamps() -> None:
    """apply_scan_ink_profile de-collapses paper L*a*b*, verso bleed, illum gradient, and stroke/staff clamps."""
    L_vals, C_vals, vb_vals, ig_vals, sw_vals, nhf_vals = [], [], [], [], [], []
    for i in range(400):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"v0109_arch_{i:04d}",
                "era": "classical",
                "staff_curve_px": 6.0,
                "rastrum_wobble": 3.0,
                "ink_dropout": 0.25,
                "ink_var": 0.30,
            }
        )
        L, a, b = _rgb_to_lab(st["paper_rgb"])
        L_vals.append(L)
        C_vals.append(math.hypot(a, b))
        vb_vals.append(float(st["bleed_through"]))
        ig_vals.append(float(st["paper_illum_grad"]))
        sw_vals.append(float(st["stroke_scale"]))
        nhf_vals.append(float(st["notehead_fill_density"]))
        assert float(st["staff_curve_px"]) == 4.5
        assert float(st["rastrum_wobble"]) == 1.8
        assert float(st["ink_dropout"]) == 0.10
        assert float(st["ink_var"]) == 0.18

    L_arr = np.asarray(L_vals)
    C_arr = np.asarray(C_vals)
    vb_arr = np.asarray(vb_vals)
    ig_arr = np.asarray(ig_vals)
    sw_arr = np.asarray(sw_vals)
    nhf_arr = np.asarray(nhf_vals)

    # Multi-modal archival paper prior
    assert 0.18 <= float(((L_arr >= 60.0) & (L_arr < 78.0)).mean()) <= 0.35
    assert 0.45 <= float(((L_arr >= 78.0) & (L_arr < 90.0)).mean()) <= 0.72
    assert 0.05 <= float((L_arr >= 90.0).mean()) <= 0.22
    assert 0.02 <= float((C_arr < 3.0).mean()) <= 0.16

    # Stochastic single-layer verso bleed-through (~65% clean, ~25% subtle [0.03,0.08], ~10% moderate [0.08,0.14])
    assert 0.55 <= float((vb_arr == 0.0).mean()) <= 0.75
    assert 0.15 <= float(((vb_arr >= 0.03) & (vb_arr <= 0.08)).mean()) <= 0.35
    assert 0.04 <= float(((vb_arr > 0.08) & (vb_arr <= 0.14)).mean()) <= 0.18

    # Bounded flatbed illumination gradient (<= 0.045)
    assert 0.55 <= float((ig_arr <= 0.025).mean()) <= 0.92
    assert 0.08 <= float((ig_arr > 0.025).mean()) <= 0.45

    # Calibrated archival stroke_scale [0.88, 1.38] and revived <0.72 scribble notehead branch
    assert float(sw_arr.min()) <= 0.92
    assert float(sw_arr.max()) >= 1.30
    assert float(nhf_arr.min()) <= 0.56
    assert float((nhf_arr < 0.72).mean()) >= 0.12


def test_v0109_modern_presets_decollapsed_stationery_and_morphology() -> None:
    """Modern presets eliminate bleached-white RGB~250 pages and jitter morphological/structural archetypes."""
    for name in modern_presets.MODERN_PRESET_NAMES:
        if name == "modern_tablet_stylus":
            continue
        base = modern_presets.get_modern_preset(name, jitter=False)
        assert max(base["paper_rgb"]) * 255.0 < 245.0

    rgb_maxes, vigs, igs = [], [], []
    aspects, fills, stem_lens, beam_thks, anisos, curves, slws = [], [], [], [], [], [], []
    stems, beams, nhs = set(), set(), set()
    gutter_cnt = 0
    cool_gray_cnt = 0
    for seed in range(300):
        st = modern_presets.sample_modern_preset(seed=2000 + seed, jitter=True)
        r, g, b = st["paper_rgb"]
        rgb_maxes.append(max(r, g, b) * 255.0)
        if abs(r - b) < 0.015:
            cool_gray_cnt += 1
        vigs.append(float(st["paper_vignette_scale"]))
        igs.append(float(st["paper_illum_grad"]))
        if "gutter" in str(st.get("paper_binding_mode", "")):
            gutter_cnt += 1
        aspects.append(float(st["notehead_aspect"]))
        fills.append(float(st["notehead_fill_density"]))
        stem_lens.append(float(st["stem_length_scale"]))
        beam_thks.append(float(st["beam_thickness_scale"]))
        anisos.append(float(st["nib_anisotropy"]))
        curves.append(float(st["staff_curve_px"]))
        slws.append(float(st["staff_line_width_ratio"]))
        stems.add(st["stem_archetype"])
        beams.add(st["beam_archetype"])
        nhs.add(st["notehead_archetype"])

    assert max(rgb_maxes) <= 255.0
    assert cool_gray_cnt / 300.0 >= 0.08
    assert 0.06 <= gutter_cnt / 300.0 <= 0.28
    assert min(vigs) <= 0.20 and max(vigs) >= 0.50
    assert min(igs) <= 0.006 and max(igs) >= 0.030
    assert min(aspects) < 0.65 and max(aspects) > 1.45
    assert min(fills) < 0.60 and max(fills) > 1.20
    assert min(stem_lens) < 0.82 and max(stem_lens) > 1.24
    assert min(beam_thks) < 0.75 and max(beam_thks) > 1.50
    assert min(anisos) < 0.05 and max(anisos) > 0.50
    assert min(curves) < 0.50 and max(curves) > 2.05
    assert min(slws) < 0.072 and max(slws) > 0.100
    assert len(stems) >= 6 and len(beams) >= 6 and len(nhs) >= 5

    # Modern page geometry includes ~30% oblong landscape & ~70% portrait (v0.10.12)
    mod_geos = [modern_presets.sample_modern_page_geometry(4000 + i) for i in range(300)]
    port_frac = sum(1 for w, h in mod_geos if h > w) / 300.0
    assert 0.62 <= port_frac <= 0.78


def test_v0109_staff_lines_break_fft_dirac_comb() -> None:
    """_get_staff_curve applies ±4-7% inter-line spacing jitter and independent per-line vertical wander."""
    rng = np.random.default_rng(109)
    y_fn, _, sp_out = renderer._get_staff_curve(
        layout_quirks,
        x_left=100.0,
        x_right=1500.0,
        y_center=400.0,
        sp=12.0,
        style={"staff_curve_px": 0.0, "staff_slope_deg": 0.0, "sp_jitter_frac": 0.0},
        np_rng=rng,
    )
    xs = np.linspace(100.0, 1500.0, 64)
    ys = np.stack([y_fn(xs, li) for li in (-2, -1, 0, 1, 2)], axis=0)  # (5, 64)
    gaps = np.diff(ys, axis=0)  # (4, 64)
    # 4 inter-line gaps are not identical (breaks periodic Dirac comb)
    mean_gaps = gaps.mean(axis=1)
    assert float(np.std(mean_gaps) / sp_out) > 0.015
    assert float(np.max(np.abs(mean_gaps - sp_out)) / sp_out) <= 0.12
    # Each gap varies smoothly along x (independent per-line vertical wander)
    assert float(np.mean(np.std(gaps, axis=1))) > 0.15


def test_v0109_stem_lean_breaks_zero_degree_vertical_tell() -> None:
    """draw_stem_and_flag allows realistic ±8-10° writer slant (not capped at ±2.8°)."""
    canvas = stroke_engine.StrokeCanvas(width=160, height=160, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    style = {
        "slant_deg": 9.5,
        "_page_stem_slant_bias": 0.0,
        "stem_archetype": "straight_classic",
        "wobble_px": 0.0,
        "tremor_px": 0.0,
        "ink_dropout": 0.0,
    }
    # Stem up from (80, 120) to (80, 40): dy = -80, +9.5° lean -> tip_x shifts right by ~80*tan(9.5°)*0.90 ≈ +12 px
    glyph_variants.draw_stem_and_flag(
        canvas=canvas,
        x=80.0,
        y0=120.0,
        y1=40.0,
        sp=16.0,
        flags=0,
        stem_up=True,
        color_rgb=(0.05, 0.05, 0.05),
        style=style,
        rng=np.random.default_rng(7),
        beamed=False,
        scale_length=False,
    )
    ink = 1.0 - canvas.buf.mean(axis=2)
    top_xs = np.where(ink[44:52, :].max(axis=0) > 0.2)[0]
    bot_xs = np.where(ink[110:118, :].max(axis=0) > 0.2)[0]
    assert len(top_xs) > 0 and len(bot_xs) > 0
    dx = float(top_xs.mean() - bot_xs.mean())
    angle_deg = math.degrees(math.atan2(dx, 66.0))
    assert 5.5 <= angle_deg <= 11.5, f"Expected realistic ~8-9° stem lean, got {angle_deg:.2f}° (dx={dx:.2f})"


def test_v0109_continuous_aspect_sp_margins_max_parts_and_crossouts(tmp_path: Path) -> None:
    """Verify continuous archival aspect ratios, sp_1024 [5.5, 13.5], widened margins, max_parts=12, and in-bar crossouts."""
    # 1. Continuous archival aspect ratios
    geos = [profile_resolver.sample_archival_page_geometry(6000 + i) for i in range(400)]
    ars = np.asarray([w / float(h) for w, h, _ in geos])
    assert 0.21 <= float(((ars >= 0.55) & (ars < 0.68)).mean()) <= 0.35
    assert 0.23 <= float(((ars >= 0.68) & (ars < 0.82)).mean()) <= 0.37
    assert 0.09 <= float(((ars >= 0.82) & (ars <= 1.18)).mean()) <= 0.20
    assert 0.21 <= float((ars >= 1.19).mean()) <= 0.35
    # No discrete 2200px lock
    assert len({max(w, h) for w, h, _ in geos}) > 30

    # 2. Default max_parts == 52 (52-staff orchestral conductor support)
    assert inspect.signature(renderer.layout_score_pages).parameters["max_parts"].default == 52
    assert inspect.signature(renderer.render_score_handwritten).parameters["max_parts"].default == 52
    score10 = parse_score(_write_multipart_score(tmp_path / "p10.musicxml", n_parts=10, n_measures=6))
    systems = renderer.layout_score_pages(score10, page_w=1650, page_h=2200, style={}, rng=random.Random(42))
    assert systems and len(systems[0].staves) == 10

    # 3. Widened margins, bars_per_sys [3, 11], sp_1024 without 7.2 ceiling, and in_bar_crossout_prob
    score1 = parse_score(_write_multipart_score(tmp_path / "p1.musicxml", n_parts=1, n_measures=24))
    sp_1024s, mls, mts, bps_vals, xout_vals = [], [], [], [], []
    for i in range(60):
        pw, ph, lay = profile_resolver.sample_archival_page_geometry(7000 + i)
        st = profile_resolver.apply_dense_archival_profile({"name": f"v0109_lay_{i}", "era": "classical"}, layout_profile=lay)
        mls.append(float(st["margin_left_frac"]))
        mts.append(float(st["margin_top_frac"]))
        bps_vals.append(int(st["dense_archival_bars_per_sys"]))
        xout_vals.append(float(st.get("in_bar_crossout_prob", 0.0)))
        syss = renderer.layout_score_pages(score1, page_w=pw, page_h=ph, style=st, rng=random.Random(10 + i))
        if syss:
            sp_1024s.append(float(syss[0].staves[0].sp) * (1024.0 / float(max(pw, ph))))

    assert min(sp_1024s) < 7.2 and max(sp_1024s) > 10.0
    assert min(mls) < 0.035 and max(mls) > 0.075
    assert min(mts) < 0.035 and max(mts) > 0.080
    assert min(bps_vals) <= 4 and max(bps_vals) >= 9
    assert any(0.02 <= x <= 0.06 for x in xout_vals)
    assert all(x <= 0.06 for x in xout_vals)
