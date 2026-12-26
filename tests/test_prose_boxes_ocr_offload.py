"""Unit tests for OCR-offload prose_boxes classification, tempo vs expression routing, and overlay/marginalia boxing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hw_score_sim import layout_quirks, manuscript_marks, stroke_engine
from hw_score_sim.ml_export import export_text_ocr_gt
from hw_score_sim.renderer import SystemLayout, StaffLayout, render_score_handwritten
from hw_score_sim.styles import get_style


_MXML_META_AND_WORDS = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work>
    <work-number>Op. 27, No. 2</work-number>
    <work-title>Sonata quasi una Fantasia</work-title>
  </work>
  <movement-title>I. Adagio sostenuto</movement-title>
  <identification>
    <creator type="composer">Ludwig van Beethoven</creator>
    <creator type="lyricist">Friedrich Schiller</creator>
    <rights>Public Domain Edition</rights>
  </identification>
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
      <direction placement="above">
        <direction-type><words>Allegro q = 120</words></direction-type>
      </direction>
      <direction placement="above">
        <direction-type><words>dolce</words></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><words>molto espress.</words></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
      </note>
    </measure>
    <measure number="2">
      <direction placement="above">
        <direction-type><words>con sord.</words></direction-type>
      </direction>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>8</duration><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""


_MXML_ARRANGER_ONLY = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work>
    <work-title>Traditional Carol</work-title>
  </work>
  <identification>
    <creator type="arranger">Franz Liszt</creator>
    <creator type="translator">Max Reger</creator>
  </identification>
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>8</duration><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _make_systems() -> list[SystemLayout]:
    x_left, x_right, sp = 140.0, 1060.0, 12.0
    bw = (x_right - x_left) / 4.0
    bars = [(x_left + i * bw, x_left + (i + 1) * bw) for i in range(4)]
    return [
        SystemLayout(
            system_index=0,
            measure_start=0,
            measure_end=4,
            x_left=x_left,
            x_right=x_right,
            bar_x_bounds=bars,
            staves=[
                StaffLayout(
                    part_index=0,
                    part_name="P1",
                    brace_group=None,
                    x_left=x_left,
                    x_right=x_right,
                    y_center=260.0,
                    sp=sp,
                )
            ],
            is_blank_prerule=False,
            part_indices=[0],
        ),
        SystemLayout(
            system_index=1,
            measure_start=4,
            measure_end=8,
            x_left=x_left,
            x_right=x_right,
            bar_x_bounds=bars,
            staves=[
                StaffLayout(
                    part_index=0,
                    part_name="P1",
                    brace_group=None,
                    x_left=x_left,
                    x_right=x_right,
                    y_center=520.0,
                    sp=sp,
                )
            ],
            is_blank_prerule=False,
            part_indices=[0],
        ),
    ]


@pytest.mark.parametrize("furn_mode", ["none", "classical_fair_copy_header"])
def test_subtitle_lyricist_and_words_vs_tempo_prose_classes(tmp_path: Path, furn_mode: str) -> None:
    mxml = tmp_path / f"meta_{furn_mode}.musicxml"
    mxml.write_text(_MXML_META_AND_WORDS, encoding="utf-8")
    out_png = tmp_path / f"meta_{furn_mode}.png"

    style_cfg = dict(get_style("beethoven_hurried_autograph"))
    style_cfg["page_furniture_mode"] = furn_mode
    style_cfg["script_style"] = "mixed_hand"
    gt = render_score_handwritten(
        score_path=mxml,
        style_name=style_cfg,
        out_png=out_png,
        seed=17,
        page_w=1200,
        page_h=1600,
        clean_paper=True,
    )

    boxes = gt["prose_boxes"]
    by_text = {b["text"]: b for b in boxes}

    # 1. Subtitle must be classified as 'subtitle', not 'title_header'
    sub_boxes = [b for b in boxes if b["class_name"] == "subtitle"]
    assert len(sub_boxes) == 1, f"Expected 1 subtitle box, got {boxes}"
    assert "Adagio sostenuto" in sub_boxes[0]["text"]
    assert "Op. 27, No. 2" in sub_boxes[0]["text"]
    title_boxes = [b for b in boxes if b["class_name"] == "title_header"]
    assert all("Adagio sostenuto" not in tb["text"] for tb in title_boxes)

    # 2. Left credit (lyricist) must be 'lyricist_arranger'; composer stays 'composer_credit'
    assert by_text["Friedrich Schiller"]["class_name"] == "lyricist_arranger"
    assert by_text["Ludwig van Beethoven"]["class_name"] == "composer_credit"

    # 3. Non-tempo <direction><words> ('dolce', 'molto espress.', 'con sord.') -> 'expression_text'
    #    True tempo/metronome ('Allegro q = 120') -> 'tempo_marking'
    assert by_text["Allegro q = 120"]["class_name"] == "tempo_marking"
    assert by_text["dolce"]["class_name"] == "expression_text"
    assert by_text["molto espress."]["class_name"] == "expression_text"
    assert by_text["con sord."]["class_name"] == "expression_text"

    # 4. All records pass export_text_ocr_gt normalization cleanly
    recs = export_text_ocr_gt(gt, gt["page_w"], gt["page_h"])
    assert len(recs) == len(boxes)


def test_arranger_only_and_translator_tagged_lyricist_arranger(tmp_path: Path) -> None:
    mxml = tmp_path / "arranger_only.musicxml"
    mxml.write_text(_MXML_ARRANGER_ONLY, encoding="utf-8")
    out_png = tmp_path / "arranger_only.png"

    style_cfg = dict(get_style("haydn_esterhazy_copyist"))
    style_cfg["page_furniture_mode"] = "classical_fair_copy_header"
    gt = render_score_handwritten(
        score_path=mxml,
        style_name=style_cfg,
        out_png=out_png,
        seed=23,
        page_w=1200,
        page_h=1600,
        clean_paper=True,
    )

    boxes = gt["prose_boxes"]
    la_boxes = [b for b in boxes if b["class_name"] == "lyricist_arranger"]
    la_texts = [b["text"] for b in la_boxes]
    assert any("Franz Liszt" in t for t in la_texts), f"Expected arranger in lyricist_arranger, got {boxes}"
    assert any("Max Reger" in t for t in la_texts), f"Expected translator in lyricist_arranger, got {boxes}"
    assert not [b for b in boxes if b["class_name"] == "composer_credit"]


@pytest.mark.parametrize(
    ("persona", "expected_classes", "expected_substrings"),
    [
        ("orchestral_conductor", {"section_header", "verbal_directive_comment"}, None),
        ("archival_librarian", {"copyright_footer"}, {"ARCHIV", "BIBL. MS", "ORCH. LIB"}),
        ("composer_working_draft", {"verbal_directive_comment"}, {"ossia?", "NB", "8va?", "legato", "bis", "coda?"}),
        ("film_studio_copyist", {"verbal_directive_comment"}, {":"}),
        ("jazz_realbook_chart", {"section_header"}, {"HEAD", "A", "B", "SOLO", "BRIDGE", "OUTRO"}),
        ("piano_conservatory", {"verbal_directive_comment"}, {"Ped."}),
    ],
)
def test_persona_overlays_record_prose_boxes_without_mutating_guard_input(
    persona: str,
    expected_classes: set[str],
    expected_substrings: set[str] | None,
) -> None:
    systems = _make_systems()
    st = dict(get_style("beethoven_hurried_autograph"))
    st.update(
        {
            "annotation_persona": persona,
            "overlay_density": 1.0,
            "rehearsal_graphics_density": 0.0,
            "measure_numbers_prob": 0.0,
            "chord_symbols_prob": 0.0,
            "caret_callout_prob": 0.0,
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
        }
    )
    existing_prose = [
        {"x0": 40.0, "y0": 40.0, "x1": 160.0, "y1": 70.0, "class_name": "title_header", "text": "Title"}
    ]
    canvas = stroke_engine.StrokeCanvas(1200, 900, (0.96, 0.95, 0.92), rng=np.random.default_rng(101))
    marks: list[dict] = []
    summary = manuscript_marks.apply_post_notation_manuscript_marks(
        canvas=canvas,
        systems=systems,
        style=st,
        rng=np.random.default_rng(101),
        marks_out=marks,
        clean_paper=True,
        allow_non_gt_text=True,
        prose_boxes=existing_prose,
    )

    # Caller's input prose_boxes list stays unmutated for SafeZoneGuard checks
    assert len(existing_prose) == 1

    ov_boxes = summary.get("overlay_prose_boxes") or []
    assert ov_boxes, f"Expected overlay_prose_boxes for persona={persona}"
    seen_classes = {b["class_name"] for b in ov_boxes}
    assert expected_classes <= seen_classes, f"Missing classes for {persona}: {seen_classes}"
    for b in ov_boxes:
        assert 0.0 <= b["x0"] < b["x1"] <= 1200.0
        assert 0.0 <= b["y0"] < b["y1"] <= 900.0
        assert str(b["text"]).strip()
    if expected_substrings is not None:
        assert any(any(sub in b["text"] for sub in expected_substrings) for b in ov_boxes)


def test_renderer_e2e_includes_persona_caret_and_margin_annotation_prose_boxes(tmp_path: Path) -> None:
    mxml = tmp_path / "e2e_overlays.musicxml"
    mxml.write_text(_MXML_META_AND_WORDS, encoding="utf-8")

    # 1. Archival librarian stamp via renderer -> copyright_footer box for stamp text
    st_arch = dict(get_style("beethoven_hurried_autograph"))
    st_arch.update(
        {
            "allow_non_gt_text": True,
            "annotation_persona": "archival_librarian",
            "overlay_density": 1.0,
            "caret_callout_prob": 0.0,
            "page_furniture_mode": "none",
        }
    )
    gt_arch = render_score_handwritten(
        score_path=mxml,
        style_name=st_arch,
        out_png=tmp_path / "arch.png",
        seed=31,
        page_w=1200,
        page_h=1600,
        clean_paper=True,
    )
    arch_classes = {b["class_name"] for b in gt_arch["prose_boxes"]}
    assert "copyright_footer" in arch_classes
    assert "subtitle" in arch_classes
    assert "lyricist_arranger" in arch_classes
    assert "expression_text" in arch_classes
    assert "tempo_marking" in arch_classes
    assert any(
        b["class_name"] == "copyright_footer" and b["text"] in {"ARCHIV", "BIBL. MS", "ORCH. LIB"}
        for b in gt_arch["prose_boxes"]
    )
    assert len(gt_arch["context_g5"]["prose_gt_boxes"]) == len(gt_arch["prose_boxes"])

    # 2. Orchestral conductor cues + rehearsal boxes via renderer -> section_header + verbal_directive_comment
    st_cond = dict(get_style("beethoven_hurried_autograph"))
    st_cond.update(
        {
            "allow_non_gt_text": True,
            "annotation_persona": "orchestral_conductor",
            "overlay_density": 1.0,
            "page_furniture_mode": "none",
        }
    )
    gt_cond = render_score_handwritten(
        score_path=mxml,
        style_name=st_cond,
        out_png=tmp_path / "cond.png",
        seed=37,
        page_w=1200,
        page_h=1600,
        clean_paper=True,
    )
    cond_ov_marks = [m for m in gt_cond.get("manuscript_marks", []) if m.get("layer") == "overlay_persona"]
    assert cond_ov_marks, "Expected orchestral_conductor overlay marks to be drawn"
    cond_boxes = gt_cond["prose_boxes"]
    for m in cond_ov_marks:
        expected_cls = "section_header" if m["kind"] == "rehearsal_box" else "verbal_directive_comment"
        assert any(
            b["class_name"] == expected_cls and b["text"] == m["text"]
            for b in cond_boxes
        ), f"Overlay mark {m} missing from prose_boxes"

    # 2. Legacy draw_margin_annotations via renderer (opt-in allow_decorative_overlays=True)
    st_margin = dict(get_style("beethoven_hurried_autograph"))
    st_margin.update(
        {
            "allow_non_gt_text": False,
            "annotation_persona": "none",
            "overlay_density": 0.0,
            "margin_annotations_prob": 1.0,
            "measure_numbers_prob": 0.0,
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
            "rehearsal_graphics_density": 0.0,
            "eyeglasses_prob": 0.0,
            "breath_mark_prob": 0.0,
            "conductor_arrow_prob": 0.0,
        }
    )
    gt_margin = render_score_handwritten(
        score_path=mxml,
        style_name=st_margin,
        out_png=tmp_path / "margin.png",
        seed=44,
        page_w=1200,
        page_h=1600,
        clean_paper=True,
        allow_decorative_overlays=True,
    )
    sec_boxes = [b for b in gt_margin["prose_boxes"] if b["class_name"] == "section_header"]
    assert len(sec_boxes) == 1
    assert sec_boxes[0]["text"] in {"A", "B", "C"}
    assert 0.0 <= sec_boxes[0]["x0"] < sec_boxes[0]["x1"] <= 1200.0
    assert 0.0 <= sec_boxes[0]["y0"] < sec_boxes[0]["y1"] <= 1600.0


def test_draw_margin_annotations_direct_records_only_boxed_rehearsal_mark() -> None:
    canvas = stroke_engine.StrokeCanvas(400, 300, (0.96, 0.95, 0.92), rng=np.random.default_rng(7))
    st = dict(get_style("beethoven_hurried_autograph"))
    prose_boxes: list[dict] = []
    drawn = layout_quirks.draw_margin_annotations(
        canvas, st, np.random.default_rng(8), staff_ys=[90.0, 200.0], sp=12.0, prose_boxes=prose_boxes
    )
    assert len(drawn) == 2
    assert drawn[0]["kind"] == "rehearsal_box"
    assert len(prose_boxes) == 1
    pb = prose_boxes[0]
    assert pb["class_name"] == "section_header"
    assert pb["text"] == drawn[0]["label"]
    assert [pb["x0"], pb["y0"], pb["x1"], pb["y1"]] == drawn[0]["bbox_xyxy"]


def test_caret_callout_and_overlay_chord_record_overlay_prose_boxes() -> None:
    systems = _make_systems()
    base_st = dict(get_style("beethoven_hurried_autograph"))
    base_st.update(
        {
            "annotation_persona": "none",
            "overlay_density": 0.0,
            "rehearsal_graphics_density": 0.0,
            "measure_numbers_prob": 0.0,
            "chord_symbols_prob": 0.0,
            "caret_callout_prob": 0.0,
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
        }
    )

    # 1. Layer 3 chord symbols
    st_ch = dict(base_st, chord_symbols_prob=1.0, chord_symbol_style="jazz_realbook")
    canvas_ch = stroke_engine.StrokeCanvas(1200, 900, (0.96, 0.95, 0.92), rng=np.random.default_rng(5))
    summary_ch = manuscript_marks.apply_post_notation_manuscript_marks(
        canvas=canvas_ch,
        systems=systems,
        style=st_ch,
        rng=np.random.default_rng(5),
        marks_out=[],
        clean_paper=True,
        allow_non_gt_text=True,
        prose_boxes=[],
    )
    assert any(b["class_name"] == "chord_symbol" for b in (summary_ch.get("overlay_prose_boxes") or []))

    # 2. Layer 6 caret callouts
    st_ca = dict(base_st, caret_callout_prob=1.0)
    canvas_ca = stroke_engine.StrokeCanvas(1200, 900, (0.96, 0.95, 0.92), rng=np.random.default_rng(6))
    summary_ca = manuscript_marks.apply_post_notation_manuscript_marks(
        canvas=canvas_ca,
        systems=systems,
        style=st_ca,
        rng=np.random.default_rng(6),
        marks_out=[],
        clean_paper=True,
        allow_non_gt_text=True,
        prose_boxes=[],
    )
    assert any(b["class_name"] == "verbal_directive_comment" for b in (summary_ca.get("overlay_prose_boxes") or []))

