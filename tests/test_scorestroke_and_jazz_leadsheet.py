"""Fast (<5s) unit tests for ScoreStroke MIT vector integration and `jazz_leadsheet` preset."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import (
    expressive_glyphs,
    glyph_variants,
    modern_presets as mp,
    renderer,
    rest_variants,
    scorestroke_vectors as sv,
    structural_glyphs,
    styles,
    unicode_text,
)
from hw_score_sim.stroke_engine import StrokeCanvas

_LEADSHEET_XML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtd/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Lead</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>G</root-step></root><kind text="maj7">major-seventh</kind></harmony>
      <direction placement="below"><direction-type><dynamics><mf/></dynamics></direction-type></direction>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>
      <harmony><root><root-step>E</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><accidental>sharp</accidental><duration>2</duration><type>quarter</type></note>
      <note><rest/><duration>2</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>A</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <harmony><root><root-step>D</root-step></root><kind text="7">dominant</kind></harmony>
      <note><rest/><duration>2</duration><type>quarter</type></note>
      <note><rest/><duration>2</duration><type>quarter</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style></barline>
    </measure>
  </part>
</score-partwise>
"""


def _write_mini_scorestroke_json(path: Path) -> Path:
    payload = {
        "metadata": {"dataset": "mini-fixture", "license": "MIT"},
        "classes": {
            "note_event": [
                {
                    "symbol_class": "note_event",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 1.0,
                    "strokes_norm": [
                        [[0.0, 0.45], [0.25, 0.05], [0.85, 0.0], [1.05, 0.42], [0.78, 0.85], [0.18, 0.86], [0.0, 0.45]],
                        [[0.95, 0.40], [0.98, -2.50]],
                    ],
                }
            ],
            "clef_treble": [
                {
                    "symbol_class": "clef_treble",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": -0.5,
                    "strokes_norm": [
                        [[0.8, 5.2], [1.1, 4.9], [0.9, 0.2], [1.5, 0.8], [0.3, 2.8], [1.6, 3.6], [0.7, 3.8], [0.8, 3.1]]
                    ],
                }
            ],
            "clef_bass": [
                {
                    "symbol_class": "clef_bass",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 0.3,
                    "strokes_norm": [
                        [[0.2, 0.9], [0.9, 0.2], [1.6, 1.0], [0.8, 2.6], [0.1, 3.1]],
                        [[2.0, 0.6], [2.1, 0.7]],
                        [[2.0, 1.6], [2.1, 1.7]],
                    ],
                }
            ],
            "clef_alto": [
                {
                    "symbol_class": "clef_alto",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 0.1,
                    "strokes_norm": [
                        [[0.1, 0.0], [0.1, 3.8]],
                        [[0.6, 0.0], [1.6, 0.9], [0.7, 1.9], [1.6, 2.9], [0.6, 3.8]],
                    ],
                }
            ],
            "accidental_flat": [
                {
                    "symbol_class": "accidental_flat",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 0.6,
                    "strokes_norm": [
                        [[0.1, 0.0], [0.1, 2.1], [0.75, 1.65], [0.65, 1.25], [0.1, 1.55]]
                    ],
                }
            ],
            "accidental_sharp": [
                {
                    "symbol_class": "accidental_sharp",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 0.5,
                    "strokes_norm": [
                        [[0.3, 0.0], [0.3, 1.9]],
                        [[0.9, 0.0], [0.9, 1.9]],
                        [[0.0, 0.7], [1.2, 0.5]],
                        [[0.0, 1.3], [1.2, 1.1]],
                    ],
                }
            ],
            "rest_quarter": [
                {
                    "symbol_class": "rest_quarter",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 0.8,
                    "strokes_norm": [
                        [[0.2, 0.0], [0.7, 0.6], [0.1, 1.1], [0.7, 1.7], [0.2, 2.1]]
                    ],
                }
            ],
            "rest_eighth": [
                {
                    "symbol_class": "rest_eighth",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 1.1,
                    "strokes_norm": [
                        [[0.2, 0.2], [0.9, 0.0], [0.4, 1.8]]
                    ],
                }
            ],
            "rest_half": [
                {
                    "symbol_class": "rest_half",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 1.7,
                    "strokes_norm": [
                        [[0.0, 0.1], [1.1, 0.1]]
                    ],
                }
            ],
            "slur_tie": [
                {
                    "symbol_class": "slur_tie",
                    "writer_id": "w1",
                    "era": "20c_21c",
                    "stroke_width_sp": 0.14,
                    "y_staff_offset_sp": 1.5,
                    "strokes_norm": [
                        [[0.0, 0.5], [1.4, 0.0], [2.8, 0.5]]
                    ],
                }
            ],
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_scorestroke_loader_determinism_and_uniqueness(tmp_path: Path) -> None:
    sv.clear_scorestroke_cache()
    ss_path = _write_mini_scorestroke_json(tmp_path / "scorestroke_mini.json")
    with mock.patch.dict(os.environ, {sv.DEFAULT_SCORESTROKE_ENV: str(ss_path)}):
        bank = sv.load_scorestroke_bank()
        assert bank.available is True
        assert bank.total_strokes > 0
        assert bank.has_class("note_event")
        assert bank.has_class("clef_treble")
        assert bank.has_class("accidental_sharp")
        assert bank.has_class("rest_quarter")

        # Same seed -> identical sampled strokes & kinematic jitter
        s1 = bank.sample_glyph_strokes("clef", "G", 80.0, 90.0, 14.0, np.random.default_rng(123))
        s2 = bank.sample_glyph_strokes("clef", "G", 80.0, 90.0, 14.0, np.random.default_rng(123))
        assert s1 is not None and s2 is not None
        assert len(s1) == len(s2)
        for a, b in zip(s1, s2):
            assert np.allclose(a, b)

        k1 = bank.sample_kinematic_jitter("dynamic", np.random.default_rng(77))
        k2 = bank.sample_kinematic_jitter("dynamic", np.random.default_rng(77))
        assert k1 == k2

        # Stateful rng never repeats identical glyph strokes
        rng = np.random.default_rng(999)
        p1 = bank.sample_glyph_strokes("notehead", "filled", 60.0, 60.0, 14.0, rng)
        p2 = bank.sample_glyph_strokes("notehead", "filled", 60.0, 60.0, 14.0, rng)
        assert p1 is not None and p2 is not None
        assert not np.allclose(p1[0], p2[0])
    sv.clear_scorestroke_cache()


def test_scorestroke_missing_file_graceful_fallback(tmp_path: Path) -> None:
    sv.clear_scorestroke_cache()
    missing = tmp_path / "does_not_exist.json"
    with mock.patch.dict(os.environ, {sv.DEFAULT_SCORESTROKE_ENV: str(missing)}):
        bank = sv.load_scorestroke_bank()
        assert bank.available is False
        assert bank.sample_glyph_strokes("notehead", "filled", 40.0, 40.0, 14.0, np.random.default_rng(1)) is None
        kin = bank.sample_kinematic_jitter("notehead", np.random.default_rng(1))
        assert kin["scale_x"] == 1.0 and kin["slant_delta_deg"] == 0.0

        # Corrupt JSON also falls back cleanly
        bad_file = tmp_path / "corrupt.json"
        bad_file.write_text("{not valid json", encoding="utf-8")
        bank_bad = sv.load_scorestroke_bank(bad_file, use_cache=False)
        assert bank_bad.available is False

        # All 5 glyph families render cleanly onto StrokeCanvas via procedural fallback
        style = dict(styles.get_style("baroque_quill_neat"))
        style["use_scorestroke_vectors"] = True
        style["scorestroke_blend"] = 1.0
        style["notehead_archetype"] = "oval"
        canvas = StrokeCanvas(260, 120, (0.98, 0.97, 0.94), rng=np.random.default_rng(5))
        rng = np.random.default_rng(12)
        glyph_variants.draw_notehead(canvas, "filled", 40.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        structural_glyphs.draw_clef_variant(canvas, 80.0, 60.0, 14.0, "G-2", "classic_engraved", style, rng)
        structural_glyphs.draw_accidental_variant(canvas, 120.0, 60.0, 14.0, "sharp", "classic_neat", style, rng)
        rest_variants.draw_pause_variant(canvas, "quarter", 160.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        expressive_glyphs.draw_dynamic_variant(canvas, "mf", 205.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        img = canvas.to_uint8()
        assert img.shape == (120, 260, 3)
        assert int((img.mean(axis=2) < 220).sum()) > 100
    sv.clear_scorestroke_cache()


def test_scorestroke_enriches_all_five_glyph_classes_when_present(tmp_path: Path) -> None:
    sv.clear_scorestroke_cache()
    ss_path = _write_mini_scorestroke_json(tmp_path / "scorestroke_mini.json")
    with mock.patch.dict(os.environ, {sv.DEFAULT_SCORESTROKE_ENV: str(ss_path)}):
        style = dict(styles.get_style("baroque_quill_neat"))
        style["use_scorestroke_vectors"] = True
        style["scorestroke_blend"] = 1.0
        style["notehead_archetype"] = "oval"

        canvas = StrokeCanvas(260, 120, (0.98, 0.97, 0.94), rng=np.random.default_rng(5))
        rng = np.random.default_rng(42)
        glyph_variants.draw_notehead(canvas, "filled", 40.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        structural_glyphs.draw_clef_variant(canvas, 80.0, 60.0, 14.0, "G-2", "classic_engraved", style, rng)
        structural_glyphs.draw_accidental_variant(canvas, 120.0, 60.0, 14.0, "flat", "classic_neat", style, rng)
        used_rest = rest_variants.draw_pause_variant(canvas, "quarter", 160.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        assert used_rest == "scorestroke_quarter"
        expressive_glyphs.draw_dynamic_variant(canvas, "f", 205.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        glyph_variants.draw_dynamic_text(canvas, "mp", 235.0, 60.0, 14.0, (0.1, 0.1, 0.1), style, rng)
        img = canvas.to_uint8()
        assert img.shape == (120, 260, 3)
        assert int((img.mean(axis=2) < 220).sum()) > 120
    sv.clear_scorestroke_cache()


def test_jazz_leadsheet_preset_properties_and_determinism() -> None:
    # Registry invariants preserved
    assert len(styles.list_styles()) == 239
    assert "jazz_leadsheet" in mp.MODERN_PRESET_NAMES

    base = mp.get_jazz_leadsheet_preset()
    styles.validate_style(base)
    assert base["name"] == "jazz_leadsheet"
    assert base["notehead_archetype"] == "slash"
    assert base["notehead_angle_deg"] <= -25.0
    assert base["stroke_scale"] >= 1.30
    assert base["beam_archetype"] == "thick_marker"
    assert base["l3_script_style"] == "jazz_copyist"
    assert base["chord_font_style"] == "jazz"
    assert base["use_scorestroke_vectors"] is True

    # Accessible via get_modern_preset & get_style aliases
    assert mp.get_modern_preset("jazz_leadsheet")["name"] == "jazz_leadsheet"
    assert styles.get_style("jazz_leadsheet")["name"] == "jazz_leadsheet"

    # Deterministic jitter & distinct warm_aged vs photocopy paper variants
    j1 = mp.get_jazz_leadsheet_preset(seed=101, jitter=True)
    j2 = mp.get_jazz_leadsheet_preset(seed=101, jitter=True)
    j3 = mp.get_jazz_leadsheet_preset(seed=102, jitter=True)
    assert j1 == j2
    assert j1["font_seed"] != j3["font_seed"]

    warm = mp.get_jazz_leadsheet_preset(seed=55, jitter=True, paper_variant="warm_aged")
    photo = mp.get_jazz_leadsheet_preset(seed=55, jitter=True, paper_variant="photocopy")
    assert warm["substrate"] == "aged_manila"
    assert warm["paper_rgb"][0] > warm["paper_rgb"][2] + 0.05
    assert photo["substrate"] == "photocopy_gray"
    assert abs(photo["paper_rgb"][0] - photo["paper_rgb"][2]) < 0.02


def test_jazz_font_resolution_and_fallback(tmp_path: Path) -> None:
    unicode_text._JAZZ_FONT_INDEX_CACHE.clear()
    missing_dir = tmp_path / "no_fonts_here"
    with mock.patch.dict(os.environ, {unicode_text.DEFAULT_OFL_MUSIC_FONTS_ENV: str(missing_dir)}):
        unicode_text._JAZZ_FONT_INDEX_CACHE.clear()
        res = unicode_text.resolve_jazz_font_for_text("Gmaj7", strict_open_fonts=True, seed=11)
        assert res is not None
        assert Path(res[0]).name.lower().endswith((".ttf", ".otf"))
        assert unicode_text.is_open_font_path(res[0])

    # If external OFL music pack is present on disk, jazz chord font prioritizes jazz/handwritten OFL fonts
    ext_dir = Path(r"D:\tmp\hw_score_sim_assets\fonts_ofl_music")
    if ext_dir.is_dir():
        unicode_text._JAZZ_FONT_INDEX_CACHE.clear()
        res_ext = unicode_text.resolve_jazz_font_for_text("Cmaj7", strict_open_fonts=True, seed=7)
        assert res_ext is not None
        assert Path(res_ext[0]).name.lower() in unicode_text.JAZZ_CHORD_FONT_CANDIDATES
        assert unicode_text.is_open_font_path(res_ext[0])
    unicode_text._JAZZ_FONT_INDEX_CACHE.clear()


def test_jazz_leadsheet_render_end_to_end_deterministic(tmp_path: Path) -> None:
    score_xml = tmp_path / "leadsheet.musicxml"
    score_xml.write_text(_LEADSHEET_XML, encoding="utf-8")

    out_a = tmp_path / "lead_a.png"
    out_b = tmp_path / "lead_b.png"

    gt_a = mp.render_jazz_leadsheet_score(
        score_xml, out_a, seed=2026, page_w=720, page_h=960, jitter=True, paper_variant="warm_aged"
    )
    gt_b = mp.render_jazz_leadsheet_score(
        score_xml, out_b, seed=2026, page_w=720, page_h=960, jitter=True, paper_variant="warm_aged"
    )
    assert out_a.is_file() and out_b.is_file()
    assert gt_a["modern_preset"] == "jazz_leadsheet"
    assert len(gt_a["systems"]) >= 1
    prose_classes = {b["class_name"] for b in gt_a.get("prose_boxes", [])}
    assert "chord_symbol" in prose_classes

    arr_a = np.asarray(Image.open(out_a).convert("RGB"), dtype=np.uint8)
    arr_b = np.asarray(Image.open(out_b).convert("RGB"), dtype=np.uint8)
    assert arr_a.shape == (960, 720, 3)
    assert arr_a.dtype == np.uint8
    assert np.array_equal(arr_a, arr_b)
    # Non-empty notation ink on warm paper
    lum = arr_a.mean(axis=2)
    assert int((lum < 150).sum()) > 1500
    assert float(np.percentile(lum, 90)) > 190.0


def test_jazz_slash_bass_chord_uses_stacked_diagonal_slash_hook() -> None:
    from hw_score_sim import renderer, stroke_engine

    sp = 16.0
    jazz_st = mp.get_jazz_leadsheet_preset(seed=17, jitter=False)
    jazz_st["chord_shorthand_dialect"] = "realbook_minus"

    c_diag = StrokeCanvas(240, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    boxes_diag: list = []
    with mock.patch.object(
        expressive_glyphs,
        "draw_stacked_diagonal_slash_chord",
        wraps=expressive_glyphs.draw_stacked_diagonal_slash_chord,
    ) as spy_diag:
        renderer._draw_harmony_symbol(
            c_diag,
            stroke_engine,
            "C#-9/F#",
            30.0,
            62.0,
            sp,
            (0.0, 0.0, 0.0),
            jazz_st,
            np.random.default_rng(13),
            prose_boxes=boxes_diag,
        )
        assert spy_diag.call_count == 1

        # Non-bass slash ('C6/9') and continuation slash ('/') must not trigger slash-bass hook
        renderer._draw_harmony_symbol(
            c_diag,
            stroke_engine,
            "C6/9",
            120.0,
            62.0,
            sp,
            (0.0, 0.0, 0.0),
            jazz_st,
            np.random.default_rng(14),
            prose_boxes=boxes_diag,
        )
        renderer._draw_harmony_symbol(
            c_diag,
            stroke_engine,
            "/",
            180.0,
            62.0,
            sp,
            (0.0, 0.0, 0.0),
            jazz_st,
            np.random.default_rng(15),
            prose_boxes=boxes_diag,
        )
        assert spy_diag.call_count == 1

        # Explicit horizontal_bar layout and non-jazz styles must bypass diagonal slash hook
        horiz_st = dict(jazz_st, chord_slash_layout="horizontal_bar")
        renderer._draw_harmony_symbol(
            StrokeCanvas(200, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(16)),
            stroke_engine,
            "F-/Ab",
            30.0,
            62.0,
            sp,
            (0.0, 0.0, 0.0),
            horiz_st,
            np.random.default_rng(17),
        )
        baroque_st = dict(styles.get_style("baroque_quill_neat"))
        renderer._draw_harmony_symbol(
            StrokeCanvas(200, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(18)),
            stroke_engine,
            "C/E",
            30.0,
            62.0,
            sp,
            (0.0, 0.0, 0.0),
            baroque_st,
            np.random.default_rng(19),
        )
        assert spy_diag.call_count == 1

    assert [b["text"] for b in boxes_diag] == ["C#-9/F#", "C6/9", "/"]
    assert float(boxes_diag[0]["y1"]) - float(boxes_diag[0]["y0"]) > 1.2 * sp
