"""Tests for Real Book chord typography, contrast, unicase exclusion, stroke uppercase, and MusicXML round-trip."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import modern_presets, musescore_compat, renderer, stroke_engine, unicode_text
from hw_score_sim.musescore_compat import (
    HarmonyEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    export_score_to_musicxml,
    parse_score,
)
from hw_score_sim.renderer import render_score_handwritten


def test_realbook_minus_and_superscript_dialects_exhaustive() -> None:
    fmt = renderer._format_chord_shorthand_dialect
    split = renderer._split_chord_superscript

    # Bare minor triads, minor-7th, half-dim, minor-major, alt dom, maj7, Unicode minus
    assert fmt("Em", "realbook_minus") == "E-"
    assert fmt("Emin", "realbook_minus") == "E-"
    assert fmt("Emi", "realbook_minus") == "E-"
    assert fmt("E\u2212", "realbook_minus") == "E-"
    assert fmt("E\u22127", "realbook_minus") == "E-7"
    assert fmt("Am7", "realbook_minus") == "A-7"
    assert fmt("F#m7b5", "realbook_minus") == "F#-7b5"
    assert fmt("F#ø7", "realbook_minus") == "F#-7b5"
    assert fmt("F#m7(b5)", "realbook_minus") == "F#-7b5"
    assert fmt("B7b9", "realbook_minus") == "B7b9"
    assert fmt("Gmaj7", "realbook_minus") == "Gmaj7"
    assert fmt("GΔ7", "realbook_minus") == "Gmaj7"
    assert fmt("CmMaj7", "realbook_minus") == "C-maj7"
    assert fmt("Cmadd9", "realbook_minus") == "C-add9"
    assert fmt("E-7/G", "realbook_minus") == "E-7/G"

    assert fmt("Em", "realbook_symbol") == "E-"
    assert fmt("F#m7b5", "realbook_symbol") == "F#ø7"
    assert fmt("Gmaj7", "realbook_symbol") == "GΔ7"

    assert split("E-") == ("E-", "", "")
    assert split("E-/G") == ("E-", "", "/G")
    assert split("E\u22127") == ("E-", "7", "")
    assert split("A-7") == ("A-", "7", "")
    assert split("F#-7b5") == ("F#-", "7b5", "")
    assert split("B7b9") == ("B", "7b9", "")
    assert split("Bb7") == ("Bb", "7", "")
    assert split("Eb") == ("Eb", "", "")
    assert split("Gmaj7") == ("G", "maj7", "")
    assert split("GΔ7") == ("G", "Δ7", "")
    assert split("F#ø7") == ("F#ø", "7", "")
    assert split("C6/9") == ("C", "6/9", "")


def test_unicase_fonts_excluded_from_chord_symbol_role() -> None:
    excluded = {"amaticsc-regular.ttf", "goldenage.otf", "permanentmarker-regular.ttf"}
    for s in range(30):
        res_hw = unicode_text.resolve_handwriting_font(
            "Bb7", tier="jazz_copyist", role="chord", seed=100 + s, strict_open_fonts=True
        )
        assert res_hw is not None
        assert Path(res_hw["font_path"]).name.lower() not in excluded

        res_jazz = unicode_text.resolve_jazz_font_for_text(
            "Eb", strict_open_fonts=True, seed=200 + s
        )
        assert res_jazz is not None
        assert Path(res_jazz[0]).name.lower() not in excluded


@pytest.mark.parametrize("chord_text", ["Bb7", "F#ø7", "E-7", "Cmaj7", "G7b9"])
@pytest.mark.parametrize("tier", ["jazz_copyist", "legible", "cursive"])
def test_unicase_fonts_excluded_across_chords_and_tiers(chord_text: str, tier: str) -> None:
    excluded = {"amaticsc-regular.ttf", "goldenage.otf", "permanentmarker-regular.ttf"}
    for s in range(10):
        res_hw = unicode_text.resolve_handwriting_font(
            chord_text, tier=tier, role="chord", seed=400 + s, strict_open_fonts=True
        )
        assert res_hw is not None
        assert Path(res_hw["font_path"]).name.lower() not in excluded

        res_jazz = unicode_text.resolve_jazz_font_for_text(
            chord_text, strict_open_fonts=True, seed=500 + s
        )
        assert res_jazz is not None
        assert Path(res_jazz[0]).name.lower() not in excluded


def test_stroke_only_chord_renders_true_uppercase_roots() -> None:
    for up, low in (("A", "a"), ("B", "b"), ("C", "c"), ("D", "d"), ("E", "e"), ("F", "f"), ("G", "g")):
        st_u, k_u, is_u = renderer._resolve_stroke_glyph(up)
        st_l, k_l, is_l = renderer._resolve_stroke_glyph(low)
        assert st_u is not None and st_l is not None
        assert is_u is True and is_l is False
        assert k_u == up and k_l == low
        assert st_u != st_l, f"Stroke font uppercase {up} must differ from lowercase {low}"


def test_realbook_minus_bar_is_horizontal_midheight_and_superscript_separated() -> None:
    sp = 16.0
    st = modern_presets.get_jazz_leadsheet_preset(seed=11, jitter=False)
    st["chord_shorthand_dialect"] = "realbook_minus"
    st["chord_superscript_prob"] = 1.0

    # 1. Bare minor triad E- places a clear mid-height horizontal minus bar (not baseline underscore)
    for pref in ("musejazztext.otf", "architectsdaughter-regular.ttf", None):
        cfg = dict(st)
        if pref is not None:
            cfg["preferred_chord_font"] = pref
        else:
            cfg["use_stroke_font_only"] = True

        # Render 'E' alone vs 'E-' with the exact same seed to isolate the minus bar pixels
        c_root = stroke_engine.StrokeCanvas(180, 90, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
        c_min = stroke_engine.StrokeCanvas(180, 90, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
        y_base = 65.0
        renderer._draw_harmony_symbol(c_root, stroke_engine, "E", 30.0, y_base, sp, (0.0, 0.0, 0.0), cfg, np.random.default_rng(5))
        renderer._draw_harmony_symbol(c_min, stroke_engine, "E-", 30.0, y_base, sp, (0.0, 0.0, 0.0), cfg, np.random.default_rng(5))
        arr_root = c_root.buf.mean(axis=2)
        arr_min = c_min.buf.mean(axis=2)
        root_ys = np.where(arr_root < 0.80)[0]
        diff_mask = (arr_root - arr_min) > 0.15
        diff_ys, diff_xs = np.where(diff_mask)
        assert len(diff_xs) > 10, f"Expected visible minus bar for pref={pref}"
        minus_w = float(diff_xs.max() - diff_xs.min() + 1)
        minus_h = float(diff_ys.max() - diff_ys.min() + 1)
        assert minus_w >= 1.6 * minus_h, f"Minus bar should be distinctly horizontal ({minus_w}x{minus_h})"
        root_top = float(root_ys.min())
        root_bot = float(root_ys.max())
        minus_yc = float(diff_ys.mean())
        rel_from_top = (minus_yc - root_top) / max(1.0, root_bot - root_top)
        assert 0.25 <= rel_from_top <= 0.65, f"Minus bar must sit at mid-height of root E, got rel={rel_from_top:.2f}"

        # 2. B7b9 superscript '7b9' sits clearly above baseline & does not overlap B
        c_b = stroke_engine.StrokeCanvas(180, 90, (1.0, 1.0, 1.0), rng=np.random.default_rng(2))
        c_b7b9 = stroke_engine.StrokeCanvas(180, 90, (1.0, 1.0, 1.0), rng=np.random.default_rng(2))
        renderer._draw_harmony_symbol(c_b, stroke_engine, "B", 30.0, y_base, sp, (0.0, 0.0, 0.0), cfg, np.random.default_rng(9))
        renderer._draw_harmony_symbol(c_b7b9, stroke_engine, "B7b9", 30.0, y_base, sp, (0.0, 0.0, 0.0), cfg, np.random.default_rng(9))
        ab = c_b.buf.mean(axis=2)
        ab9 = c_b7b9.buf.mean(axis=2)
        b_ys, b_xs = np.where(ab < 0.80)
        ext_ys, ext_xs = np.where((ab - ab9) > 0.15)
        assert len(ext_xs) > 15
        assert float(ext_xs.min()) >= float(b_xs.max()), "Superscript 7b9 collided horizontally into root B"
        b_mid_y = 0.5 * (float(b_ys.min()) + float(b_ys.max()))
        assert float(ext_ys.mean()) < b_mid_y, "Superscript 7b9 dropped below vertical midpoint of B"


def test_musicxml_harmony_roundtrip_parse_and_export_autumn_leaves(tmp_path: Path) -> None:
    xml_in = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>E</root-step></root><kind use-symbols="yes">minor-seventh</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="-7b5">half-diminished</kind></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>B</root-step></root><kind text="7b9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="3">
      <harmony><root><root-step>G</root-step></root><kind use-symbols="yes">major-seventh</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>C</root-step></root><kind>major-seventh</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""
    p_in = tmp_path / "in.musicxml"
    p_in.write_text(xml_in, encoding="utf-8")
    sc = parse_score(p_in)
    parsed_chords = [h.text for m in sc.parts[0].measures for h in m.harmonies]
    assert parsed_chords == ["Em", "E-7", "F#-7b5", "B7b9", "GΔ7", "Cmaj7"]

    p_out = tmp_path / "out.musicxml"
    export_score_to_musicxml(sc, p_out)
    sc2 = parse_score(p_out)
    re_chords = [h.text for m in sc2.parts[0].measures for h in m.harmonies]
    assert re_chords == parsed_chords

    # Programmatic HarmonyEvent(text=...) without pre-split root/kind also exports valid MusicXML
    prog_score = ParsedScore(
        title="Prog",
        source_path="<mem>",
        parts=[
            PartData(
                name="Lead",
                staff_index=0,
                measures=[
                    MeasureData(
                        number=1,
                        events=[
                            NoteEvent([4], [None], "half", beat_offset=0.0, voice=1),
                            NoteEvent([5], [None], "half", beat_offset=2.0, voice=1),
                        ],
                        harmonies=[
                            HarmonyEvent(beat_offset=0.0, text="E-"),
                            HarmonyEvent(beat_offset=2.0, text="F#-7b5"),
                        ],
                    ),
                    MeasureData(
                        number=2,
                        events=[
                            NoteEvent([6], [None], "half", beat_offset=0.0, voice=1),
                            NoteEvent([4], [None], "half", beat_offset=2.0, voice=1),
                        ],
                        harmonies=[
                            HarmonyEvent(beat_offset=0.0, text="B7b9"),
                            HarmonyEvent(beat_offset=2.0, text="N.C."),
                        ],
                    ),
                ],
            )
        ],
    )
    p_prog = tmp_path / "prog.musicxml"
    export_score_to_musicxml(prog_score, p_prog)
    root_xml = ET.parse(p_prog).getroot()
    harms = root_xml.findall(".//harmony")
    assert len(harms) == 4
    assert harms[0].findtext("root/root-step") == "E"
    assert harms[0].findtext("kind") == "minor"
    assert harms[1].findtext("root/root-step") == "F"
    assert harms[1].findtext("root/root-alter") == "1"
    assert harms[1].findtext("kind") == "half-diminished"
    assert harms[2].findtext("root/root-step") == "B"
    assert harms[2].findtext("kind") == "dominant"
    assert harms[2].findtext("degree/degree-value") == "9"
    assert harms[2].findtext("degree/degree-alter") == "-1"
    assert harms[3].findtext("kind") == "none"


def test_autumn_leaves_leadsheet_presets_and_2chords_per_bar_no_overlap(tmp_path: Path) -> None:
    base_jl = modern_presets.get_jazz_leadsheet_preset(jitter=False)
    assert base_jl["chord_shorthand_dialect"] == "realbook_minus"
    assert base_jl["chord_superscript_prob"] >= 0.80

    fl_base = modern_presets.get_modern_preset("modern_fineliner_jazz", jitter=False)
    assert fl_base["chord_shorthand_dialect"] == "realbook_minus"
    assert fl_base["chord_superscript_prob"] >= 0.75

    fl_dialects = {
        modern_presets.get_modern_preset("modern_fineliner_jazz", seed=300 + s, jitter=True)["chord_shorthand_dialect"]
        for s in range(25)
    }
    assert {"realbook_minus", "realbook_symbol"} <= fl_dialects

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><key><fifths>1</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="m7b5">half-diminished</kind></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>B</root-step></root><kind text="7b9">dominant</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>E</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>A</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="3">
      <harmony><root><root-step>D</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>G</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="4">
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    xp = tmp_path / "two_chords.musicxml"
    xp.write_text(xml, encoding="utf-8")
    st = modern_presets.get_jazz_leadsheet_preset(seed=17, jitter=True)
    st["chord_shorthand_dialect"] = "realbook_minus"
    st["chord_superscript_prob"] = 1.0
    out = tmp_path / "two_chords.png"
    gt = render_score_handwritten(xp, st, out, seed=17, page_w=1300, page_h=700, clean_paper=True)
    cboxes = [b for b in gt.get("prose_boxes", []) if b.get("class_name") == "chord_symbol"]
    assert [b["text"] for b in cboxes] == ["F#-7b5", "B7b9", "E-7", "A7", "D-7", "G7", "E-"]
    for i in range(len(cboxes) - 1):
        a, b = cboxes[i], cboxes[i + 1]
        if abs(float(a["y0"]) - float(b["y0"])) < 20.0:
            assert float(a["x1"]) < float(b["x0"]), f"Adjacent chords overlapped: {a} vs {b}"
