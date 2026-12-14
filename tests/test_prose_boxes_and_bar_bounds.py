"""Unit tests for pixel-exact handwritten prose_boxes and per-system bar_x_bounds GT export."""

from __future__ import annotations

from pathlib import Path

from hw_score_sim.renderer import render_score_handwritten
from hw_score_sim.styles import get_style


_SAMPLE_MXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Nocturne in E Minor</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Allegro q = 120</words></direction-type>
      </direction>
      <harmony>
        <root><root-step>E</root-step></root>
        <kind>minor</kind>
      </harmony>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>Moon</text></lyric>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>light</text></lyric>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>soft</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>ly</text></lyric>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
        <lyric number="1"><text>glows</text></lyric>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>4</duration><type>half</type>
        <lyric number="1"><text>now</text></lyric>
      </note>
    </measure>
    <measure number="3">
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>4</duration><type>half</type>
      </note>
    </measure>
    <measure number="4">
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>8</duration><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def test_prose_boxes_and_bar_x_bounds_exported_in_bounds(tmp_path: Path) -> None:
    mxml = tmp_path / "sample_prose.musicxml"
    mxml.write_text(_SAMPLE_MXML, encoding="utf-8")
    out_png = tmp_path / "sample_prose.png"

    style_cfg = dict(get_style("haydn_esterhazy_copyist"))
    style_cfg["page_furniture_mode"] = "classical_fair_copy_header"
    gt = render_score_handwritten(
        score_path=mxml,
        out_png=out_png,
        style_name=style_cfg,
        seed=42,
        page_w=1654,
        page_h=2339,
    )

    page_w = float(gt["page_w"])
    page_h = float(gt["page_h"])

    # 1. prose_boxes must be present, non-empty, well-typed, and strictly in-bounds
    prose_boxes = gt.get("prose_boxes")
    assert isinstance(prose_boxes, list) and len(prose_boxes) >= 6, f"Expected >=6 prose_boxes, got {prose_boxes}"

    seen_classes = set()
    for box in prose_boxes:
        assert {"x0", "y0", "x1", "y1", "class_name", "orientation_deg"} <= set(box.keys())
        x0, y0, x1, y1 = float(box["x0"]), float(box["y0"]), float(box["x1"]), float(box["y1"])
        assert 0.0 <= x0 < x1 <= page_w, f"Out-of-bounds x in {box}"
        assert 0.0 <= y0 < y1 <= page_h, f"Out-of-bounds y in {box}"
        assert isinstance(box["class_name"], str) and box["class_name"]
        assert -45.0 <= float(box["orientation_deg"]) <= 45.0
        seen_classes.add(box["class_name"])

    assert "title_header" in seen_classes
    assert "tempo_marking" in seen_classes
    assert "lyric_line" in seen_classes
    assert "chord_symbol" in seen_classes

    # 2. bar_x_bounds must be present on every non-blank system, monotonic, and in-bounds
    systems = gt.get("systems")
    assert isinstance(systems, list) and len(systems) >= 1
    non_blank = [s for s in systems if not s.get("is_blank_prerule")]
    assert non_blank
    total_bars = 0
    for sys_gt in non_blank:
        bar_bounds = sys_gt.get("bar_x_bounds")
        assert isinstance(bar_bounds, list) and len(bar_bounds) >= 1
        prev_x1 = -1.0
        for bx0, bx1 in bar_bounds:
            assert 0.0 <= bx0 < bx1 <= page_w
            assert bx0 >= prev_x1 - 1.0
            prev_x1 = bx1
            total_bars += 1
    assert total_bars == 4
