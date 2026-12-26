"""Exhaustive tests for chord shorthand dialects, Unicode/stroke glyphs, MusicXML harmony fixes, and layouts."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import modern_presets, musescore_compat, renderer, stroke_engine, styles, unicode_text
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


NEW_CHORD_GLYPHS = ("△", "▲", "∅", "⌀", "º", "−", "𝄪", "𝄫")


def test_unicode_text_detect_script_and_fallback_masks_zero_tofu() -> None:
    rng = np.random.default_rng(42)
    for ch in NEW_CHORD_GLYPHS:
        assert unicode_text.detect_script(ch) == "latin", f"{ch!r} must route to 'latin'"
        runs = unicode_text.segment_text_runs(f"C{ch}7")
        assert runs == [("latin", f"C{ch}7")]

        mask_hi, top_rel, left_rel, adv = unicode_text._render_symbol_fallback_mask_hi(ch, 36, False, rng)
        assert mask_hi.ndim == 2
        assert float(mask_hi.max()) > 0.5, f"Empty fallback mask for {ch!r}"
        assert float(mask_hi.sum()) > 5.0
        assert adv > 0.0
        assert top_rel < 0.0

        mask_word, adv_w, bbox = unicode_text.render_handwritten_word_mask(f"C{ch}7", None, 22.0, seed=17)
        assert float(mask_word.max()) > 0.2
        assert adv_w > 0.0
        assert bbox[2] > bbox[0] and bbox[3] > bbox[1]


def test_stroke_font_and_split_chord_superscript_all_glyphs() -> None:
    for ch in NEW_CHORD_GLYPHS:
        assert ch in renderer._STROKE_FONT, f"Missing {ch!r} in _STROKE_FONT"
        strokes, _key, _is_up = renderer._resolve_stroke_glyph(ch)
        assert strokes is not None and len(strokes) >= 1

    split = renderer._split_chord_superscript
    assert split("G△7") == ("G", "△7", "")
    assert split("G▲7") == ("G", "▲7", "")
    assert split("GMa7") == ("G", "Ma7", "")
    assert split("Gma7") == ("G", "ma7", "")
    assert split("G7M") == ("G", "7M", "")
    assert split("F#∅7") == ("F#∅", "7", "")
    assert split("F#⌀7") == ("F#⌀", "7", "")
    assert split("Bº7") == ("Bº", "7", "")
    assert split("E−7") == ("E-", "7", "")
    assert split("C𝄪m7") == ("C𝄪m", "7", "")
    assert split("B𝄫maj7") == ("B𝄫", "maj7", "")
    assert split("C6/9") == ("C", "6/9", "")
    assert split("C6/9/E") == ("C", "6/9", "/E")
    assert split("C7(b9/#11)") == ("C", "7(b9/#11)", "")
    assert split("C7(b9/#11)/G") == ("C", "7(b9/#11)", "/G")
    assert split("Cmaj") == ("Cmaj", "", "")
    assert split("CM") == ("CM", "", "")


def test_musescore_compat_harmony_bugs_and_use_symbols(tmp_path: Path) -> None:
    xml_in = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <harmony parentheses="yes"><root><root-step>D</root-step></root><kind>dominant</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="(omit3)">major</kind><degree><degree-value>3</degree-value><degree-alter>0</degree-alter><degree-type>subtract</degree-type></degree></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="69">major-sixth</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7-9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7(♭9)">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7+">augmented-seventh</kind><degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="m7(11)">minor-seventh</kind><degree><degree-value>11</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>C</root-step></root><kind>pedal</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="Cm7">minor-seventh</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="C|G7">major</kind></harmony>
      <harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="B♭m7">minor-seventh</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="C/E">major</kind><bass><bass-step>E</bass-step></bass></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="3">
      <harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">minor-seventh</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="9" use-symbols="yes">minor-ninth</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">major-seventh</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">half-diminished</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">diminished-seventh</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">dominant</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    p_xml = tmp_path / "harm_bugs.musicxml"
    p_xml.write_text(xml_in, encoding="utf-8")
    sc = parse_score(p_xml)
    ms = sc.parts[0].measures

    assert ms[0].harmonies[0].text == "D7"
    assert ms[0].harmonies[0].parentheses is True
    assert ms[0].harmonies[1].parentheses is False
    assert [h.text for h in ms[0].harmonies] == [
        "D7",
        "C(omit3)",
        "C69",
        "C7-9",
        "C7(♭9)",
        "C7+",
        "Cm7(11)",
    ]
    assert [h.text for h in ms[1].harmonies] == [
        "Cped",
        "Cm7",
        "C|G7",
        "B♭m7",
        "C/E",
    ]
    assert [h.text for h in ms[2].harmonies] == [
        "C-7",
        "C-9",
        "CΔ7",
        "Cø7",
        "C°7",
        "C7",
    ]

    # Round-trip parentheses and sus4/sus2/sus inference before dominant '7'
    prog = ParsedScore(
        title="SusParen",
        source_path="<mem>",
        parts=[
            PartData(
                name="Lead",
                staff_index=0,
                measures=[
                    MeasureData(
                        number=1,
                        events=[NoteEvent([4], [None], "whole", beat_offset=0.0, voice=1)],
                        harmonies=[
                            HarmonyEvent(beat_offset=0.0, text="D7", parentheses=True),
                            HarmonyEvent(beat_offset=1.0, text="G7sus4"),
                            HarmonyEvent(beat_offset=2.0, text="D9sus"),
                            HarmonyEvent(beat_offset=3.0, text="F7sus2"),
                        ],
                    )
                ],
            )
        ],
    )
    p_out = export_score_to_musicxml(prog, tmp_path / "sus_paren.musicxml")
    root = ET.parse(p_out).getroot()
    harms = root.findall(".//harmony")
    assert harms[0].attrib.get("parentheses") == "yes"
    assert harms[1].findtext("kind") == "suspended-fourth"
    assert harms[2].findtext("kind") == "suspended-fourth"
    assert harms[3].findtext("kind") == "suspended-second"
    sc_rt = parse_score(p_out)
    assert sc_rt.parts[0].measures[0].harmonies[0].parentheses is True


def test_shorthand_dialect_fixes_and_exhaustive_variants() -> None:
    fmt = renderer._format_chord_shorthand_dialect

    # Major triad vs Maj7 fixes
    assert fmt("Cmaj", "realbook_symbol") == "Cmaj"
    assert fmt("CM", "realbook_symbol") == "CM"
    assert fmt("CΔ", "realbook_minus") == "Cmaj7"
    assert fmt("CΔ/E", "realbook_minus") == "Cmaj7/E"

    # Slash-bass preservation vs 6/9 and altered tensions
    assert fmt("C6/9", "realbook_minus") == "C6/9"
    assert fmt("C6/9/E", "realbook_minus") == "C6/9/E"
    assert fmt("G7(b9/#11)", "realbook_symbol") == "G7(b9/#11)"
    assert fmt("G7(b9/#11)/D", "realbook_minus") == "G7(b9/#11)/D"

    # Exhaustive shorthand coverage across dialects
    assert fmt("Cmaj7", "realbook_symbol") == "CΔ7"
    assert fmt("Cmaj7", "unicode_engraved") == "C△7"
    assert fmt("Cmaj7", "realbook_triangle") == "C▲7"
    assert fmt("Cmaj7", "studio_compact") == "CM7"
    assert fmt("Cmaj7", "vintage_copyist") == "CMa7"
    assert fmt("Cmaj7", "fakebook_alt") == "Cma7"
    assert fmt("Cmaj7", "european_jazz") == "C7M"

    # Normalization back from all Maj7 symbols
    for src in ("CΔ", "C△7", "C▲7", "CM7", "CMa7", "Cma7", "C7M"):
        assert fmt(src, "realbook_minus") == "Cmaj7"

    # Minor & minor-major
    assert fmt("Dm", "european_jazz") == "Dmin"
    assert fmt("Dm", "vintage_copyist") == "Dmi"
    assert fmt("Dm", "unicode_engraved") == "D−"
    assert fmt("CmMaj7", "vintage_copyist") == "CmΔ7"
    assert fmt("CmMaj7", "realbook_symbol") == "C-Δ7"
    assert fmt("CmMaj7", "studio_compact") == "CmM7"
    assert fmt("Cmadd9", "realbook_minus") == "C-add9"

    # Half-diminished
    assert fmt("Bm7b5", "realbook_symbol") == "Bø7"
    assert fmt("Bm7b5", "realbook_triangle") == "BØ"
    assert fmt("Bm7b5", "fakebook_alt") == "BØ7"
    assert fmt("Bm7b5", "unicode_engraved") == "B∅7"
    assert fmt("Bm7b5", "european_jazz") == "Bm7(b5)"
    assert fmt("Bm7b5", "vintage_copyist") == "Bm7-5"
    for src in ("Bø", "BØ", "BØ7", "B∅7", "Bm7(b5)", "Bm7-5"):
        assert fmt(src, "realbook_minus") == "B-7b5"

    # Diminished
    assert fmt("Bdim", "realbook_symbol") == "B°"
    assert fmt("Bdim7", "realbook_symbol") == "B°7"
    assert fmt("Bdim", "berklee_jazz") == "Bo"
    assert fmt("Bdim7", "berklee_jazz") == "Bo7"
    assert fmt("Bdim7", "vintage_copyist") == "Bº7"

    # Augmented
    assert fmt("Caug7", "studio_compact") == "C7+"
    assert fmt("Caug7", "european_jazz") == "Caug7"

    # Vintage signs & Unicode accidentals
    assert fmt("G7b9", "vintage_copyist") == "G7-9"
    assert fmt("G7#9", "vintage_copyist") == "G7+9"
    assert fmt("G7b5", "vintage_copyist") == "G7-5"
    assert fmt("G7#5", "vintage_copyist") == "G7+5"
    assert fmt("G7#11", "vintage_copyist") == "G7+11"
    assert fmt("G7b13", "vintage_copyist") == "G7-13"
    assert fmt("G7b9", "unicode_engraved") == "G7(♭9)"
    assert fmt("G7#9", "unicode_engraved") == "G7(♯9)"

    # Sus & N.C.
    assert fmt("G7sus4", "realbook_minus") == "G7sus"
    assert fmt("D9sus4", "studio_compact") == "D9sus"
    assert fmt("N.C.", "studio_compact") == "NC"
    assert fmt("N.C.", "vintage_copyist") == "n.c."


def test_horizontal_bar_slash_stacked_alt_and_parenthesized_rendering(tmp_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <harmony parentheses="yes"><root><root-step>D</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>C</root-step></root><kind>major</kind><bass><bass-step>E</bass-step></bass></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>G</root-step></root><kind text="7(b9/#11)">dominant</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    p_xml = tmp_path / "layouts.musicxml"
    p_xml.write_text(xml, encoding="utf-8")

    # 1. Direct unit pixel checks for horizontal_bar slash, stacked alt, and parentheses
    sp = 16.0
    st = modern_presets.get_jazz_leadsheet_preset(seed=21, jitter=False)
    st["chord_slash_layout"] = "horizontal_bar"
    st["chord_stacked_alt_prob"] = 1.0
    st["chord_superscript_prob"] = 1.0
    styles.validate_style(st)

    # Horizontal bar slash chord: C over bar over E
    c_sl = stroke_engine.StrokeCanvas(180, 110, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    boxes_sl: list = []
    renderer._draw_harmony_symbol(
        c_sl, stroke_engine, "C/E", 50.0, 58.0, sp, (0.0, 0.0, 0.0), st, np.random.default_rng(3),
        prose_boxes=boxes_sl,
    )
    assert len(boxes_sl) == 1 and boxes_sl[0]["text"] == "C/E"
    arr_sl = c_sl.buf.mean(axis=2)
    ys_sl = np.where(arr_sl < 0.85)[0]
    # Must span vertically across top C, bar, and bottom E (> 1.4 * sp tall)
    assert float(ys_sl.max() - ys_sl.min()) > 1.4 * sp

    # Stacked alteration chord: G7(b9/#11) -> 2 vertical rows
    c_alt = stroke_engine.StrokeCanvas(220, 110, (1.0, 1.0, 1.0), rng=np.random.default_rng(2))
    boxes_alt: list = []
    renderer._draw_harmony_symbol(
        c_alt, stroke_engine, "G7(b9/#11)", 30.0, 62.0, sp, (0.0, 0.0, 0.0), st, np.random.default_rng(4),
        prose_boxes=boxes_alt,
    )
    assert len(boxes_alt) == 1 and boxes_alt[0]["text"] == "G7(b9/#11)"

    # Parenthesized chord: (D7)
    c_par = stroke_engine.StrokeCanvas(180, 100, (1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    boxes_par: list = []
    renderer._draw_harmony_symbol(
        c_par, stroke_engine, "D7", 40.0, 60.0, sp, (0.0, 0.0, 0.0), st, np.random.default_rng(5),
        prose_boxes=boxes_par, parentheses=True,
    )
    assert len(boxes_par) == 1 and boxes_par[0]["text"] == "(D7)"

    # 2. Full page render in both font mode and stroke-only mode
    for stroke_only in (False, True):
        cfg = dict(st)
        cfg["use_stroke_font_only"] = stroke_only
        out_png = tmp_path / f"layouts_stroke_{int(stroke_only)}.png"
        gt = render_score_handwritten(
            score_path=p_xml,
            style_name=cfg,
            out_png=out_png,
            seed=21,
            page_w=1200,
            page_h=750,
            clean_paper=True,
        )
        assert out_png.exists() and out_png.stat().st_size > 4000
        assert gt["layer3_counts"]["harmonies"] == 3
        chords = [b["text"] for b in gt.get("prose_boxes", []) if b.get("class_name") == "chord_symbol"]
        assert "(D7)" in chords
        assert "C/E" in chords
        assert "G7(b9/#11)" in chords
        # Ensure PNG actually has dark ink inside each chord box
        img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
        for b in gt.get("prose_boxes", []):
            if b.get("class_name") == "chord_symbol":
                patch = img[int(b["y0"]):int(b["y1"]) + 1, int(b["x0"]):int(b["x1"]) + 1]
                assert float(patch.min()) < 0.70


ALL_CHORD_UNICODE_GLYPHS = NEW_CHORD_GLYPHS + ("Δ", "∆", "♭", "♯", "♮", "°", "ø", "Ø")


@pytest.mark.parametrize("glyph", ALL_CHORD_UNICODE_GLYPHS)
def test_unicode_glyph_fallbacks_all_music_symbols_parameterized(glyph: str) -> None:
    """Every chord/accidental Unicode glyph routes to latin, renders non-empty fallback mask, and has stroke glyphs."""
    assert unicode_text.detect_script(glyph) == "latin"
    assert unicode_text.segment_text_runs(f"C{glyph}7") == [("latin", f"C{glyph}7")]
    rng = np.random.default_rng(101)
    mask_hi, top_rel, _left_rel, adv = unicode_text._render_symbol_fallback_mask_hi(glyph, 36, False, rng)
    assert mask_hi.ndim == 2 and float(mask_hi.max()) > 0.5 and float(mask_hi.sum()) > 5.0
    assert adv > 0.0 and top_rel < 0.0
    mask_word, adv_w, bbox = unicode_text.render_handwritten_word_mask(f"C{glyph}7", None, 22.0, seed=19)
    assert float(mask_word.max()) > 0.2 and adv_w > 0.0
    assert bbox[2] > bbox[0] and bbox[3] > bbox[1]


@pytest.mark.parametrize(
    "chord_text,via_attr",
    [
        ("D7", True),
        ("(F#m7b5)", False),
        ("B7b9/D#", True),
        ("(Cmaj7)", False),
    ],
)
def test_parenthesized_harmonies_parameterized(chord_text: str, via_attr: bool) -> None:
    """Parenthesized harmonies record '(...)' GT and draw visible '(' and ')' ink beyond inner chord bounds."""
    sp = 16.0
    st = modern_presets.get_jazz_leadsheet_preset(seed=31, jitter=False)
    st["chord_shorthand_dialect"] = "realbook_minus"
    inner = chord_text.strip("()")

    c_plain = stroke_engine.StrokeCanvas(260, 110, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    boxes_plain: list = []
    renderer._draw_harmony_symbol(
        c_plain, stroke_engine, inner, 50.0, 62.0, sp, (0.0, 0.0, 0.0), st, np.random.default_rng(8),
        prose_boxes=boxes_plain, parentheses=False,
    )

    c_paren = stroke_engine.StrokeCanvas(260, 110, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    boxes_paren: list = []
    renderer._draw_harmony_symbol(
        c_paren, stroke_engine, chord_text, 50.0, 62.0, sp, (0.0, 0.0, 0.0), st, np.random.default_rng(8),
        prose_boxes=boxes_paren, parentheses=via_attr,
    )
    assert len(boxes_paren) == 1
    assert boxes_paren[0]["text"].startswith("(") and boxes_paren[0]["text"].endswith(")")
    # Wider bounding box and additional right-edge ink from closing parenthesis
    assert float(boxes_paren[0]["x1"]) - float(boxes_paren[0]["x0"]) > (
        float(boxes_plain[0]["x1"]) - float(boxes_plain[0]["x0"]) + 0.35 * sp
    )
    arr_par = c_paren.buf.mean(axis=2)
    px0, py0, px1, py1 = (int(boxes_paren[0][k]) for k in ("x0", "y0", "x1", "y1"))
    assert float(arr_par[py0:py1 + 1, px0:min(px1 + 1, px0 + max(3, int(0.45 * sp)))].min()) < 0.70
    assert float(arr_par[py0:py1 + 1, max(px0, px1 - max(3, int(0.45 * sp))):px1 + 1].min()) < 0.70


@pytest.mark.parametrize("slash_chord", ["C/E", "F#-7b5/C", "Bbmaj7/D", "G7sus4/D"])
def test_horizontal_fraction_bar_slash_chords_parameterized(slash_chord: str) -> None:
    """Horizontal fraction-bar slash chords stack numerator, horizontal bar, and bass in 3 vertical bands."""
    sp = 16.0
    st = modern_presets.get_jazz_leadsheet_preset(seed=29, jitter=False)
    st["chord_slash_layout"] = "horizontal_bar"
    st["chord_superscript_prob"] = 1.0

    canvas = stroke_engine.StrokeCanvas(260, 130, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    boxes: list = []
    renderer._draw_harmony_symbol(
        canvas, stroke_engine, slash_chord, 45.0, 58.0, sp, (0.0, 0.0, 0.0), st, np.random.default_rng(13),
        prose_boxes=boxes,
    )
    assert len(boxes) == 1 and boxes[0]["text"] == renderer._format_chord_shorthand_dialect(
        slash_chord, st["chord_shorthand_dialect"]
    )
    arr = canvas.buf.mean(axis=2)
    ys, xs = np.where(arr < 0.80)
    assert float(ys.max() - ys.min()) > 1.35 * sp
    # Mid-band horizontal bar: row with wide horizontal ink coverage near vertical middle
    y_top, y_bot = int(ys.min()), int(ys.max())
    y_mid_lo = y_top + int(0.32 * (y_bot - y_top))
    y_mid_hi = y_top + int(0.72 * (y_bot - y_top))
    mid_row_ink = (arr[y_mid_lo:y_mid_hi, int(xs.min()):int(xs.max()) + 1] < 0.80).sum(axis=1)
    assert int(mid_row_ink.max()) >= int(0.35 * (int(xs.max()) - int(xs.min()) + 1))


@pytest.mark.parametrize(
    "alt_chord",
    [
        "G7(b9/#11)",
        "C7(#9,b13)",
        "F#7(b9)(#11)",
        "Bb7b9#11",
    ],
)
def test_stacked_two_row_alterations_parameterized(alt_chord: str) -> None:
    """Stacked alteration chords render two vertically separated ink rows vs single-row inline."""
    sp = 16.0
    st_stack = modern_presets.get_jazz_leadsheet_preset(seed=41, jitter=False)
    st_stack["chord_alt_layout"] = "stacked"
    st_stack["chord_stacked_alt_prob"] = 1.0
    st_stack["chord_superscript_prob"] = 1.0

    st_inline = dict(st_stack)
    st_inline["chord_alt_layout"] = "inline"
    st_inline["chord_stacked_alt_prob"] = 0.0

    c_stack = stroke_engine.StrokeCanvas(280, 130, (1.0, 1.0, 1.0), rng=np.random.default_rng(15))
    b_stack: list = []
    renderer._draw_harmony_symbol(
        c_stack, stroke_engine, alt_chord, 30.0, 66.0, sp, (0.0, 0.0, 0.0), st_stack, np.random.default_rng(17),
        prose_boxes=b_stack,
    )
    c_inline = stroke_engine.StrokeCanvas(280, 130, (1.0, 1.0, 1.0), rng=np.random.default_rng(15))
    b_inline: list = []
    renderer._draw_harmony_symbol(
        c_inline, stroke_engine, alt_chord, 30.0, 66.0, sp, (0.0, 0.0, 0.0), st_inline, np.random.default_rng(17),
        prose_boxes=b_inline,
    )
    assert len(b_stack) == 1 and b_stack[0]["text"] == alt_chord
    assert len(b_inline) == 1
    w_stack = float(b_stack[0]["x1"]) - float(b_stack[0]["x0"])
    w_inline = float(b_inline[0]["x1"]) - float(b_inline[0]["x0"])
    assert w_stack < w_inline - 0.35 * sp, (
        f"Expected stacked {alt_chord} width ({w_stack:.1f}) < inline width ({w_inline:.1f})"
    )

    # Verify stacked layout places ink in BOTH upper and lower vertical rows in the right alteration half
    y_base = 66.0
    arr_s = c_stack.buf.mean(axis=2)
    x0, x1 = int(b_stack[0]["x0"]), int(b_stack[0]["x1"])
    x_alt = x0 + int(0.55 * (x1 - x0))
    patch_s = arr_s[:, x_alt : x1 + 1]
    assert float(patch_s[: int(y_base - 0.25 * sp), :].min()) < 0.80, "Missing upper alteration row ink"
    assert float(patch_s[int(y_base - 0.10 * sp) :, :].min()) < 0.80, "Missing lower alteration row ink"
