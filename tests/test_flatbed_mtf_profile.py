"""Unit tests for flatbed_archival_sharp MTF profile (7px staff-space sharpness preservation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim.renderer import render_score_handwritten


_DENSE_MXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>2</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>C</step><alter>1</alter><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><type>half</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _edge_sharpness_q99(png_path: Path) -> float:
    with Image.open(png_path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    gx = np.abs(g[:, 2:] - g[:, :-2])
    gy = np.abs(g[2:, :] - g[:-2, :])
    gmag = np.sqrt(gx[1:-1, :] ** 2 + gy[:, 1:-1] ** 2)
    return float(np.percentile(gmag, 99.0))


def test_flatbed_archival_sharp_preserves_higher_acutance_than_phone_soft(tmp_path: Path) -> None:
    mxml = tmp_path / "dense_7px.musicxml"
    mxml.write_text(_DENSE_MXML, encoding="utf-8")

    out_sharp = tmp_path / "flatbed_sharp.png"
    out_soft = tmp_path / "phone_soft.png"

    gt_sharp = render_score_handwritten(
        score_path=mxml,
        style_name="haydn_esterhazy_copyist",
        out_png=out_sharp,
        seed=77,
        page_w=1100,
        page_h=1500,
        dense_archival=True,
        scanner_mtf_profile="flatbed_archival_sharp",
    )
    gt_soft = render_score_handwritten(
        score_path=mxml,
        style_name="haydn_esterhazy_copyist",
        out_png=out_soft,
        seed=77,
        page_w=1100,
        page_h=1500,
        dense_archival=True,
        scanner_mtf_profile="phone_soft",
    )

    assert gt_sharp["scanner_mtf_profile"] == "flatbed_archival_sharp"
    assert gt_soft["scanner_mtf_profile"] == "phone_soft"

    sharp_q99 = _edge_sharpness_q99(out_sharp)
    soft_q99 = _edge_sharpness_q99(out_soft)
    assert sharp_q99 > soft_q99 * 1.08, (
        f"Expected flatbed_archival_sharp ({sharp_q99:.4f}) to be >8% sharper than phone_soft ({soft_q99:.4f})"
    )
