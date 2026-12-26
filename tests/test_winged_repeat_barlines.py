"""Tests for Real Book winged repeat barlines and mid-system double barlines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import modern_presets, structural_glyphs
from hw_score_sim.renderer import render_score_handwritten
from hw_score_sim.stroke_engine import StrokeCanvas

INK = (0.08, 0.08, 0.09)
BG = (0.96, 0.94, 0.90)


def _l1_diff(a: StrokeCanvas, b: StrokeCanvas) -> float:
    return float(np.abs(a.to_uint8().astype(np.float32) - b.to_uint8().astype(np.float32)).mean() / 255.0)


@pytest.mark.parametrize("kind", ("repeat_start", "repeat_end", "repeat_both"))
def test_realbook_horn_wing_style_renders_and_differs(kind: str) -> None:
    sp = 16.0
    y_top, y_bot = 48.0, 48.0 + 4.0 * sp
    base = {"is_tablet_stylus": True}

    c_off = StrokeCanvas(160, 160, BG, rng=np.random.default_rng(10))
    c_rb1 = StrokeCanvas(160, 160, BG, rng=np.random.default_rng(10))
    c_rb2 = StrokeCanvas(160, 160, BG, rng=np.random.default_rng(10))
    c_cur = StrokeCanvas(160, 160, BG, rng=np.random.default_rng(10))

    structural_glyphs.draw_barline_variant(
        c_off, 80.0, y_top, y_bot, sp, kind, "heavy_thick_marker",
        {**base, "winged_repeat_prob": 0.0}, np.random.default_rng(21), color_rgb=INK,
    )
    structural_glyphs.draw_barline_variant(
        c_rb1, 80.0, y_top, y_bot, sp, kind, "heavy_thick_marker",
        {**base, "winged_repeat_prob": 1.0, "repeat_wing_style": "realbook_horn"},
        np.random.default_rng(21), color_rgb=INK,
    )
    structural_glyphs.draw_barline_variant(
        c_rb2, 80.0, y_top, y_bot, sp, kind, "heavy_thick_marker",
        {**base, "winged_repeat_prob": 1.0, "repeat_wing_style": "realbook_horn"},
        np.random.default_rng(21), color_rgb=INK,
    )
    structural_glyphs.draw_barline_variant(
        c_cur, 80.0, y_top, y_bot, sp, kind, "heavy_thick_marker",
        {**base, "winged_repeat_prob": 1.0, "repeat_wing_style": "curved_horn"},
        np.random.default_rng(21), color_rgb=INK,
    )

    arr_off = c_off.to_uint8()
    arr_rb1 = c_rb1.to_uint8()
    assert np.array_equal(arr_rb1, c_rb2.to_uint8())
    assert _l1_diff(c_rb1, c_cur) > 0.0005

    # Wings place ink outside [y_top, y_bot] toward the expected dot side(s)
    above_on = int((arr_rb1[: int(y_top) - 3, :, :].mean(axis=2) < 200).sum())
    above_off = int((arr_off[: int(y_top) - 3, :, :].mean(axis=2) < 200).sum())
    below_on = int((arr_rb1[int(y_bot) + 4 :, :, :].mean(axis=2) < 200).sum())
    below_off = int((arr_off[int(y_bot) + 4 :, :, :].mean(axis=2) < 200).sum())
    assert above_on - above_off > 20
    assert below_on - below_off > 20

    # Directionality: repeat_start wings flare right (>80), repeat_end wings flare left (<80)
    top_band_diff = (arr_rb1[: int(y_top) - 4, :, :].mean(axis=2) < 200).astype(int) - (
        arr_off[: int(y_top) - 4, :, :].mean(axis=2) < 200
    ).astype(int)
    right_delta = int(top_band_diff[:, 88:].sum())
    left_delta = int(top_band_diff[:, :72].sum())
    if kind == "repeat_start":
        assert right_delta > 12 and left_delta == 0
    elif kind == "repeat_end":
        assert left_delta > 12 and right_delta == 0
    else:
        assert right_delta > 12 and left_delta > 12


def test_jazz_leadsheet_probabilistic_wings_respect_explicit_opt_out() -> None:
    jl = modern_presets.get_jazz_leadsheet_preset(seed=42, jitter=True)
    jl.pop("winged_repeat_prob", None)
    jl.pop("repeat_wing_style", None)

    winged_hits = 0
    for s in range(20):
        c = StrokeCanvas(140, 140, BG, rng=np.random.default_rng(s))
        structural_glyphs.draw_barline_variant(
            c, 80.0, 44.0, 100.0, 14.0, "repeat_end", "heavy_thick_marker",
            jl, np.random.default_rng(100 + s), color_rgb=INK,
        )
        c_no = StrokeCanvas(140, 140, BG, rng=np.random.default_rng(s))
        structural_glyphs.draw_barline_variant(
            c_no, 80.0, 44.0, 100.0, 14.0, "repeat_end", "heavy_thick_marker",
            {**jl, "winged_repeat_prob": 0.0}, np.random.default_rng(100 + s), color_rgb=INK,
        )
        if not np.array_equal(c.to_uint8(), c_no.to_uint8()):
            winged_hits += 1

    # Probabilistic Real Book default (~0.72) should trigger frequently without hitting 0%
    assert 6 <= winged_hits <= 20

    # Explicit winged_repeat_prob=0.0 must never draw wings
    c_zero = StrokeCanvas(140, 140, BG, rng=np.random.default_rng(5))
    structural_glyphs.draw_barline_variant(
        c_zero, 80.0, 44.0, 100.0, 14.0, "repeat_end", "heavy_thick_marker",
        {**jl, "winged_repeat_prob": 0.0}, np.random.default_rng(5), color_rgb=INK,
    )
    arr_z = c_zero.to_uint8()
    assert int((arr_z[:32, :72, :].mean(axis=2) < 200).sum()) == 0


def test_realbook_winged_repeat_and_midsystem_double_barline_e2e(tmp_path: Path) -> None:
    """Conception-style chart with |:, 1st ending :|, 2nd ending ||, and dense chromatic 8ths."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-5</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>
      <note><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>natural</accidental></note>
      <note><pitch><step>D</step><alter>-1</alter><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <note><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
      <note><rest/><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="3">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <note><pitch><step>D</step><alter>-1</alter><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <note><rest/><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
      <barline location="right"><bar-style>light-light</bar-style><ending number="2" type="discontinue"/></barline>
    </measure>
    <measure number="4">
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><accidental>sharp</accidental></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "conception_bars.musicxml"
    xml_path.write_text(xml, encoding="utf-8")

    st_off = modern_presets.get_jazz_leadsheet_preset(seed=7, jitter=True)
    st_off["winged_repeat_prob"] = 0.0
    st_on = modern_presets.get_jazz_leadsheet_preset(seed=7, jitter=True)
    st_on["winged_repeat_prob"] = 1.0
    st_on["repeat_wing_style"] = "realbook_horn"

    out_off = tmp_path / "off.png"
    out_on = tmp_path / "on.png"
    gt_off = render_score_handwritten(xml_path, st_off, out_off, seed=7, page_w=1600, page_h=700, clean_paper=True)
    gt_on = render_score_handwritten(xml_path, st_on, out_on, seed=7, page_w=1600, page_h=700, clean_paper=True)

    arr_off = np.asarray(Image.open(out_off).convert("RGB"), dtype=np.uint8)
    arr_on = np.asarray(Image.open(out_on).convert("RGB"), dtype=np.uint8)
    assert not np.array_equal(arr_off, arr_on)
    # System 0 has 4 bars, with mid-system double barline after bar 3 (index 2)
    sys0 = gt_on["systems"][0]
    assert len(sys0["bar_x_bounds"]) == 4
    # Double barline at end of bar 3 (index 2) must be preserved identically regardless of wings
    bx_double = int(round(float(sys0["bar_x_bounds"][2][1])))
    st0 = sys0["staves"][0]
    y0 = int(round(float(st0["y_center"]) - 2.0 * float(st0["sp"])))
    y1 = int(round(float(st0["y_center"]) + 2.0 * float(st0["sp"])))
    double_strip = arr_on[y0:y1, bx_double - 10 : bx_double + 10].mean(axis=2)
    assert int((double_strip < 180).sum()) > 30
