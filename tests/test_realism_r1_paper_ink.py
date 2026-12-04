"""Unit and render-level tests for SimRealism-R1 paper/ink spectral & preset upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import layout_quirks, modern_presets, profile_resolver
from hw_score_sim.styles import get_style

_MINI_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">begin</beam></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">end</beam></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style></barline>
    </measure>
  </part>
</score-partwise>
"""


def _rgb_to_lab(rgb: tuple[float, float, float] | np.ndarray) -> tuple[float, float, float]:
    c = np.asarray(rgb, dtype=np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x / 0.95047), _f(y / 1.0), _f(z / 1.08883)
    L = float(np.mean(116.0 * fy - 16.0))
    a = float(np.mean(500.0 * (fx - fy)))
    b = float(np.mean(200.0 * (fy - fz)))
    return L, a, b


def _lum(rgb: tuple[float, float, float]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def test_warm_rosy_amber_paper_undertone() -> None:
    # 1. Core archival paper tints have warm rosy-amber CIE a* > 0.5 & realistic b*
    for ptype in ("aged_rag", "cream_manuscript"):
        L, a, b = _rgb_to_lab(layout_quirks._PAPER_TYPE_TINTS[ptype])
        assert a > 1.0, f"{ptype} should have warm rosy-amber a* > 1.0, got {a:.2f}"
        assert 12.0 <= b <= 21.0, f"{ptype} b* out of range: {b:.2f}"

        paper = layout_quirks.make_manuscript_paper(
            320, 320,
            {"paper_type": ptype, "paper_rgb": layout_quirks._PAPER_TYPE_TINTS[ptype], "bleed_through": 0.0},
            np.random.default_rng(17),
        )
        interior = paper[40:-40, 40:-40, :]
        _, a_p, b_p = _rgb_to_lab(interior)
        assert a_p > 0.5, f"Rendered {ptype} interior a*={a_p:.2f} <= 0.5"
        assert b_p > 10.0, f"Rendered {ptype} interior b*={b_p:.2f} <= 10.0"

    # 2. Sepia archival profile produces warm rosy-amber a* > 0.5
    a_vals = []
    for i in range(40):
        st = profile_resolver.apply_sepia_archival_profile(
            {"name": f"sep_{i}", "era": "classical"}, mode="aged"
        )
        _, a, b = _rgb_to_lab(st["paper_rgb"])
        a_vals.append(a)
        assert a > 0.5, f"sep_{i} a*={a:.2f}"
    assert float(np.mean(a_vals)) > 1.5

    # 3. Scan-ink stock priors center warm archival a* > 1.2 & b* > 11.0
    a_sc, b_sc = [], []
    for i in range(120):
        st = profile_resolver.apply_scan_ink_profile({"name": f"sc_{i}", "era": "classical"})
        _, a, b = _rgb_to_lab(st["paper_rgb"])
        a_sc.append(a)
        b_sc.append(b)
    assert float(np.mean(a_sc)) > 1.2, f"scan_ink mean a*={np.mean(a_sc):.2f}"
    assert float(np.mean(b_sc)) > 11.0, f"scan_ink mean b*={np.mean(b_sc):.2f}"

    # 4. Modern paper presets keep balanced warm/bright stock while tablet preset is pure digital
    raw_bright_paper = sum(
        1 for n in modern_presets.MODERN_PRESET_NAMES
        if n != "modern_tablet_stylus" and modern_presets.get_modern_preset(n, jitter=False)["paper_type"] == "bright_white"
    )
    assert raw_bright_paper == 0
    mod_a, mod_b = [], []
    for i in range(100):
        st = modern_presets.sample_modern_preset(seed=1000 + i, jitter=True)
        if st.get("is_tablet_stylus", False):
            continue
        _, a, b = _rgb_to_lab(st["paper_rgb"])
        mod_a.append(a)
        mod_b.append(b)
    assert float(np.mean(mod_a)) > 0.3, f"modern mean a*={np.mean(mod_a):.2f}"
    assert float(np.mean(mod_b)) > 4.0, f"modern mean b*={np.mean(mod_b):.2f}"


def test_interior_paper_luminance_unevenness_and_modern_grain() -> None:
    # 1. Paper luminance spatial std is modest while chroma patina stays non-zero
    paper = layout_quirks.make_manuscript_paper(
        512, 512,
        {
            "paper_type": "aged_rag",
            "paper_rgb": (0.89, 0.80, 0.67),
            "paper_mottle": 0.14,
            "paper_grain": 0.06,
            "paper_vignette_scale": 0.40,
            "paper_illum_grad": 0.02,
            "bleed_through": 0.0,
        },
        np.random.default_rng(42),
    )
    interior = paper[64:-64, 64:-64, :]
    lum_2d = 0.299 * interior[:, :, 0] + 0.587 * interior[:, :, 1] + 0.114 * interior[:, :, 2]
    # Downsample to 8x8 blocks to measure macro/mid interior luminance unevenness
    blocks = lum_2d.reshape(8, 48, 8, 48).mean(axis=(1, 3))
    paper_l_spatial_std = float(np.std(blocks) * 100.0)
    assert paper_l_spatial_std < 2.2, f"Interior paper_L_spatial_std too high: {paper_l_spatial_std:.2f}"
    # Chroma patina (R - B spatial variation) remains alive
    rb_std = float(np.std(interior[:, :, 0] - interior[:, :, 2]))
    assert rb_std > 0.005

    # 2. Scan-ink vignette and illumination gradient are capped
    for i in range(60):
        st = profile_resolver.apply_scan_ink_profile({"name": f"lum_{i}", "era": "romantic"})
        assert 0.10 <= st["paper_vignette_scale"] <= 0.65
        assert 0.0 <= st["paper_illum_grad"] <= 0.045

    # 3. Modern paper presets trim quiet-paper sensor grain & paper_grain (tablet preset has 0.0)
    for name in modern_presets.MODERN_PRESET_NAMES:
        raw = modern_presets.get_modern_preset(name, jitter=False)
        jit = modern_presets.get_modern_preset(name, seed=55, jitter=True)
        if name == "modern_tablet_stylus":
            assert raw["optical_sensor_grain"] == 0.0 and jit["optical_sensor_grain"] == 0.0
            assert raw["paper_grain"] == 0.0 and jit["paper_grain"] == 0.0
            assert jit["paper_vignette_scale"] == 0.0
            continue
        assert 0.005 <= raw["optical_sensor_grain"] <= 0.009
        assert raw["paper_grain"] <= 0.036
        assert 0.005 <= jit["optical_sensor_grain"] <= 0.009
        assert jit["paper_grain"] <= 0.036
        assert 0.10 <= jit["paper_vignette_scale"] <= 0.65
        assert 0.0 <= jit["paper_illum_grad"] <= 0.045


def test_single_layer_verso_bleed_and_distribution() -> None:
    # No double-stamped verso_bleed_strength anywhere
    zero_cnt, subtle_cnt, mod_cnt = 0, 0, 0
    n = 200
    for i in range(n):
        he = profile_resolver.apply_historical_era_profile({"name": f"he_{i}", "era": "classical"})
        assert he["verso_bleed_strength"] == 0.0
        va = he.get("verso_bleed_alpha") or 0.0
        if va == 0.0:
            zero_cnt += 1
        elif 0.04 <= va <= 0.11:
            subtle_cnt += 1
        elif 0.12 <= va <= 0.19:
            mod_cnt += 1
        else:
            pytest.fail(f"Unexpected verso_bleed_alpha={va}")

        sc = profile_resolver.apply_scan_ink_profile({"name": f"sc_{i}", "era": "classical"})
        assert sc["verso_bleed_strength"] == 0.0
        assert (sc.get("verso_bleed_alpha") or 0.0) <= 0.19

    assert 0.55 <= zero_cnt / n <= 0.75, f"Expected ~65% clean, got {zero_cnt / n:.2f}"
    assert 0.15 <= subtle_cnt / n <= 0.35, f"Expected ~25% subtle, got {subtle_cnt / n:.2f}"
    assert 0.04 <= mod_cnt / n <= 0.18, f"Expected ~10% moderate, got {mod_cnt / n:.2f}"

    res = profile_resolver.resolve_page_and_expressive_profile(get_style("beethoven_hurried_autograph"))
    assert res["verso_bleed_strength"] == 0.0


def test_no_ghost_ink_no_pure_black_and_relaxed_clamps(tmp_path: Path) -> None:
    # 1. Ink luminance & staff contrast across modern presets and archival resolvers
    for name in modern_presets.MODERN_PRESET_NAMES:
        for jitter in (False, True):
            st = modern_presets.get_modern_preset(name, seed=77, jitter=jitter)
            ink_l = _lum(st["ink_rgb"])
            assert 0.135 <= ink_l <= 0.30, f"{name} (jitter={jitter}) ink_lum={ink_l:.3f}"
            assert 0.76 <= st["stroke_opacity"] <= 0.92
            assert st["overlay_density"] == 0.0
            assert st["margin_annotations_prob"] == 0.0
            if name != "modern_ballpoint_blue":
                assert _lum(st["staff_ink_rgb"]) > ink_l + 0.08, f"{name} staff darker than ink!"
            assert 0.04 <= st["beam_junction_overshoot_sp"] <= 0.18
            assert 0.06 <= st["beam_edge_overhang_sp"] <= 0.24
            assert 0.04 <= st["stem_len_jitter_frac"] <= 0.11

    # Desaturated navy/indigo blue ballpoint (no neon blue)
    blue_jit = modern_presets.get_modern_preset("modern_ballpoint_blue", seed=12, jitter=True)
    r, g, b = blue_jit["ink_rgb"]
    assert b > g > r and b <= 0.47

    # Relaxed staff clamps in hairline & historical_clean & modern
    hl = profile_resolver.apply_hairline_ink_profile(
        {"name": "hl_test", "era": "classical", "staff_curve_px": 2.0, "staff_slope_deg": 0.45},
        mode="faint_sepia",
    )
    assert hl["staff_curve_px"] > 0.55
    assert hl["staff_slope_deg"] > 0.10

    sc = profile_resolver.apply_scan_ink_profile({"name": "sc_clamp", "era": "classical"})
    assert 0.88 <= sc["stroke_scale"] <= 1.38
    assert sc["ink_dropout"] <= 0.10
    assert 0.76 <= sc["stroke_opacity"] <= 0.92
    assert 0.135 <= _lum(sc["ink_rgb"]) <= 0.29
    assert _lum(sc["staff_ink_rgb"]) > _lum(sc["ink_rgb"]) + 0.08
    assert sc["overlay_density"] == 0.0
    assert sc["margin_annotations_prob"] == 0.0

    # 2. End-to-end render of modern_pencil_hb: no washed-out ghost ink (p5 in realistic [35, 95] on ink pixels)
    score_xml = tmp_path / "mini.musicxml"
    score_xml.write_text(_MINI_MUSICXML, encoding="utf-8")
    out_png = tmp_path / "pencil.png"
    modern_presets.render_modern_score(
        score_path=score_xml,
        preset_name="modern_pencil_hb",
        out_png=out_png,
        seed=42,
        page_w=1000,
        page_h=1300,
        jitter=True,
    )
    arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    interior = arr[80:-80, 80:-80, :]
    gray = 0.299 * interior[:, :, 0] + 0.587 * interior[:, :, 1] + 0.114 * interior[:, :, 2]
    ink_px = gray[gray < 180.0]
    assert ink_px.size > 500
    p5_ink = float(np.percentile(ink_px, 5))
    assert 35.0 <= p5_ink <= 110.0, f"modern_pencil_hb ink p5={p5_ink:.1f} out of realistic range (ghost ink or clipped black)"
