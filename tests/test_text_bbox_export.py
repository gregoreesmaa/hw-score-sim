"""Unit tests for prose_boxes SafeZoneGuard protection & text/OCR GT export."""

from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim import manuscript_marks, renderer, stroke_engine, styles
from hw_score_sim.ml_export import export_text_ocr_gt, render_sample


_SAMPLE_MXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Aria in D</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Soprano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>2</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Andante q = 84</words></direction-type>
      </direction>
      <harmony>
        <root><root-step>D</root-step></root>
        <kind>major</kind>
      </harmony>
      <note>
        <pitch><step>F</step><alter>1</alter><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>Sing</text></lyric>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>sweet</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
        <lyric number="1"><text>ly</text></lyric>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>8</duration><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _make_systems() -> list[renderer.SystemLayout]:
    x_left, x_right, sp = 140.0, 860.0, 12.0
    bw = (x_right - x_left) / 4.0
    bars = [(x_left + i * bw, x_left + (i + 1) * bw) for i in range(4)]
    return [
        renderer.SystemLayout(
            system_index=0,
            measure_start=0,
            measure_end=4,
            x_left=x_left,
            x_right=x_right,
            bar_x_bounds=bars,
            staves=[
                renderer.StaffLayout(
                    part_index=0,
                    part_name="P1",
                    brace_group=None,
                    x_left=x_left,
                    x_right=x_right,
                    y_center=220.0,
                    sp=sp,
                )
            ],
            is_blank_prerule=False,
            part_indices=[0],
        )
    ]


def _rects_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def test_safe_zone_guard_registers_prose_boxes_with_pad() -> None:
    systems = _make_systems()
    prose_boxes = [
        {"class_name": "part_label", "text": "Violin", "x0": 50.0, "y0": 205.0, "x1": 120.0, "y1": 230.0},
        {"class_name": "lyric_line", "text": "Moon", "x0": 200.0, "y0": 265.0, "x1": 260.0, "y1": 285.0},
        {"class_name": "chord_symbol", "text": "Em7", "x0": 200.0, "y0": 150.0, "x1": 250.0, "y1": 172.0},
        {"class_name": "tempo_marking", "text": "Allegro", "x0": 140.0, "y0": 140.0, "x1": 210.0, "y1": 165.0},
        {"class_name": "rehearsal_mark", "text": "A", "x0": 320.0, "y0": 140.0, "x1": 350.0, "y1": 168.0},
        {"class_name": "pedal", "text": "Ped.", "x0": 210.0, "y0": 295.0, "x1": 255.0, "y1": 318.0},
    ]

    guard = manuscript_marks.SafeZoneGuard.from_systems(
        1000, 700, systems, prose_boxes=prose_boxes, prose_pad=4.0
    )

    # Every prose rect and its 4px margin pad must be rejected
    for pb in prose_boxes:
        assert not guard.is_safe(pb["x0"], pb["y0"], pb["x1"], pb["y1"])
        assert not guard.is_safe(pb["x0"] - 3.0, pb["y0"] - 3.0, pb["x0"] - 1.0, pb["y0"] - 1.0)

    # Clear whitespace outside staves and prose boxes (+pad) remains safe
    assert guard.is_safe(500.0, 60.0, 560.0, 90.0)

    # Direct SafeZoneGuard constructor with prose_boxes also registers protected zones
    direct_guard = manuscript_marks.SafeZoneGuard(
        page_w=1000,
        page_h=700,
        prose_boxes=[{"x0": 400.0, "y0": 400.0, "x1": 460.0, "y1": 425.0}],
        prose_pad=5.0,
    )
    assert not direct_guard.is_safe(402.0, 402.0, 420.0, 420.0)
    assert not direct_guard.is_safe(396.0, 402.0, 399.0, 420.0)
    assert direct_guard.is_safe(380.0, 402.0, 394.0, 420.0)


def test_post_notation_measure_numbers_and_overlays_avoid_prose_boxes() -> None:
    systems = _make_systems()
    st_mnum = dict(styles.get_style("beethoven_hurried_autograph"))
    st_mnum.update(
        {
            "annotation_persona": "none",
            "overlay_density": 0.0,
            "rehearsal_graphics_density": 0.0,
            "eyeglasses_prob": 0.0,
            "breath_mark_prob": 0.0,
            "conductor_arrow_prob": 0.0,
            "measure_numbers_prob": 1.0,
            "measure_number_style": "pit_every_bar",
            "measure_number_position": "above_top",
            "scratch_out_prob": 0.0,
            "in_bar_crossout_prob": 0.0,
            "inline_bar_crossout_prob": 0.0,
            "crossed_out_margin_bar_prob": 0.0,
            "ink_blot_prob": 0.0,
            "quill_test_prob": 0.0,
            "palm_smear_prob": 0.0,
            "dog_ear_prob": 0.0,
            "whiteout_pasteover_prob": 0.0,
            "crossing_markup_prob": 0.0,
            "caret_callout_prob": 0.0,
            "chord_symbols_prob": 0.0,
        }
    )

    # Place prose boxes directly on top of measure-1 above_top (y ~ 179.8) and measure-1 pedal below_bottom (y ~ 272)
    # plus a wide tempo/rehearsal block on bar 2
    prose_boxes = [
        {"class_name": "tempo_marking", "text": "Allegro", "x0": 135.0, "y0": 165.0, "x1": 190.0, "y1": 188.0},
        {"class_name": "rehearsal_mark", "text": "A", "x0": 310.0, "y0": 150.0, "x1": 360.0, "y1": 192.0},
        {"class_name": "pedal", "text": "Ped.", "x0": 140.0, "y0": 255.0, "x1": 240.0, "y1": 285.0},
        {"class_name": "part_label", "text": "Piano", "x0": 60.0, "y0": 205.0, "x1": 125.0, "y1": 235.0},
    ]

    canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(77))
    marks: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        canvas,
        systems,
        st_mnum,
        np.random.default_rng(77),
        marks,
        clean_paper=True,
        allow_non_gt_text=False,
        prose_boxes=prose_boxes,
    )

    # Verify measure 1 (measure_index=0) relocated cleanly above tempo_marking without colliding
    mnums = [m for m in marks if m.get("layer") == "measure_numbers"]
    assert len(mnums) >= 3
    assert any(m.get("measure_index") == 0 for m in mnums)
    for m in mnums:
        mb = tuple(float(v) for v in m["bbox_xyxy"])
        for pb in prose_boxes:
            p_rect = (float(pb["x0"]), float(pb["y0"]), float(pb["x1"]), float(pb["y1"]))
            assert not _rects_intersect(mb, p_rect), f"Measure number {m} overlaps prose_box {pb}"

    # Verify overlays + rehearsal graphics + measure numbers together never overlap prose_boxes
    st_ov = dict(st_mnum)
    st_ov.update(
        {
            "annotation_persona": "piano_conservatory",
            "overlay_density": 1.0,
            "rehearsal_graphics_density": 1.0,
            "eyeglasses_prob": 1.0,
            "breath_mark_prob": 1.0,
            "conductor_arrow_prob": 1.0,
            "caret_callout_prob": 1.0,
        }
    )
    canvas_ov = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(79))
    marks_ov: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        canvas_ov,
        systems,
        st_ov,
        np.random.default_rng(79),
        marks_ov,
        clean_paper=True,
        allow_non_gt_text=True,
        prose_boxes=prose_boxes,
    )
    assert len(marks_ov) >= 2
    for m in marks_ov:
        mb = tuple(float(v) for v in m["bbox_xyxy"])
        for pb in prose_boxes:
            p_rect = (float(pb["x0"]), float(pb["y0"]), float(pb["x1"]), float(pb["y1"]))
            assert not _rects_intersect(mb, p_rect), f"Mark {m} overlaps prose_box {pb}"

    # If the entire local neighborhood of bar 0 above_top is covered, bar 0 measure number is rejected
    giant_block = [
        {"class_name": "tempo_marking", "text": "Molto Allegro", "x0": 100.0, "y0": 130.0, "x1": 250.0, "y1": 195.0}
    ]
    canvas2 = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(78))
    marks2: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        canvas2,
        systems,
        st_mnum,
        np.random.default_rng(78),
        marks2,
        clean_paper=True,
        allow_non_gt_text=False,
        prose_boxes=giant_block,
    )
    bar0_mnums = [m for m in marks2 if m.get("layer") == "measure_numbers" and m.get("measure_index") == 0]
    assert bar0_mnums == []


def test_export_text_ocr_gt_normalized_coords_and_metadata() -> None:
    raw_gt = {
        "page_w": 1000,
        "page_h": 2000,
        "prose_boxes": [
            {
                "text": "Cafe\u0301",  # decomposed -> should NFC-normalize
                "class_name": "lyric_line",
                "x0": 100.0,
                "y0": 500.0,
                "x1": 250.0,
                "y1": 540.0,
                "orientation_deg": 0.5,
                "sys_idx": 0,
                "measure_idx": 0,
                "part_index": 0,
                "verse": 1,
            },
            {
                "text": "Andante",
                "class_name": "tempo_marking",
                "x0": -10.0,  # clamped to 0
                "y0": 100.0,
                "x1": 1200.0,  # clamped to 1000
                "y1": 150.0,
                "orientation_deg": -1.25,
                "sys_idx": 1,
                "measure_idx": 3,
            },
            {
                "text": "degenerate",
                "class_name": "title_header",
                "x0": 50.0,
                "y0": 50.0,
                "x1": 50.0,  # zero width -> filtered
                "y1": 80.0,
                "orientation_deg": 0.0,
            },
        ],
    }

    records = export_text_ocr_gt(raw_gt, 1000, 2000)
    assert len(records) == 2

    r0 = records[0]
    assert r0["text"] == "Caf\u00e9"
    assert r0["class_name"] == "lyric_line"
    assert r0["bbox_px"] == [100.0, 500.0, 250.0, 540.0]
    assert r0["bbox_norm"] == [0.1, 0.25, 0.25, 0.27]
    assert r0["x0"] == 100.0 and r0["y0"] == 500.0 and r0["x1"] == 250.0 and r0["y1"] == 540.0
    assert r0["orientation_deg"] == 0.5
    assert r0["sys_idx"] == 0
    assert r0["measure_idx"] == 0
    assert r0["part_index"] == 0
    assert r0["verse"] == 1

    r1 = records[1]
    assert r1["bbox_px"] == [0.0, 100.0, 1000.0, 150.0]
    assert r1["bbox_norm"] == [0.0, 0.05, 1.0, 0.075]
    assert r1["orientation_deg"] == -1.25
    assert r1["sys_idx"] == 1
    assert r1["measure_idx"] == 3
    assert "part_index" not in r1
    assert "verse" not in r1

    with pytest.raises(ValueError):
        export_text_ocr_gt(raw_gt, 0, 2000)


def test_render_sample_propagates_prose_boxes_to_meta() -> None:
    style_cfg = dict(styles.get_style("haydn_esterhazy_copyist"))
    style_cfg["page_furniture_mode"] = "classical_fair_copy_header"
    sample = render_sample(
        _SAMPLE_MXML,
        style_cfg,
        seed=42,
        page_w=1200,
        page_h=1600,
        include_musicxml=False,
    )

    prose_boxes = sample.meta.get("prose_boxes")
    assert isinstance(prose_boxes, list) and len(prose_boxes) >= 5
    classes = {b["class_name"] for b in prose_boxes}
    assert "title_header" in classes
    assert "tempo_marking" in classes
    assert "lyric_line" in classes
    assert "chord_symbol" in classes

    ocr_records = export_text_ocr_gt(sample, sample.meta["page_w"], sample.meta["page_h"])
    assert len(ocr_records) == len(prose_boxes)
    for rec in ocr_records:
        nx0, ny0, nx1, ny1 = rec["bbox_norm"]
        assert 0.0 <= nx0 < nx1 <= 1.0
        assert 0.0 <= ny0 < ny1 <= 1.0
        px0, py0, px1, py1 = rec["bbox_px"]
        assert 0.0 <= px0 < px1 <= 1200.0
        assert 0.0 <= py0 < py1 <= 1600.0
        assert isinstance(rec["text"], str) and rec["text"] != ""
