"""Regression tests for Real Book 6th Ed. jazz chord shorthand, superscripts, and volta+chord layout."""

from __future__ import annotations

import numpy as np

from hw_score_sim import modern_presets, renderer, styles
from hw_score_sim.renderer import render_score_handwritten


def test_realbook_minus_dialect_formats_autumn_leaves_chords():
    fmt = renderer._format_chord_shorthand_dialect
    assert fmt("Am7", "realbook_minus") == "A-7"
    assert fmt("D7", "realbook_minus") == "D7"
    assert fmt("Gmaj7", "realbook_minus") == "Gmaj7"
    assert fmt("Cmaj7", "realbook_minus") == "Cmaj7"
    assert fmt("F#m7b5", "realbook_minus") == "F#-7b5"
    assert fmt("F#ø7", "realbook_minus") == "F#-7b5"
    assert fmt("B7b9", "realbook_minus") == "B7b9"
    assert fmt("Em", "realbook_minus") == "E-"
    assert fmt("Dm7/G", "realbook_minus") == "D-7/G"
    assert fmt("BbΔ7", "realbook_minus") == "Bbmaj7"


def test_split_chord_superscript_separates_base_ext_bass():
    split = renderer._split_chord_superscript
    assert split("A-7") == ("A-", "7", "")
    assert split("F#-7b5") == ("F#-", "7b5", "")
    assert split("Gmaj7") == ("G", "maj7", "")
    assert split("B7b9") == ("B", "7b9", "")
    assert split("E-7/G") == ("E-", "7", "/G")
    assert split("E-") == ("E-", "", "")


def test_jazz_leadsheet_jitter_includes_melody_noteheads_and_realbook_dialects():
    dialects = set()
    noteheads = set()
    sup_probs = []
    for s in range(30):
        st = modern_presets.get_jazz_leadsheet_preset(seed=100 + s, jitter=True)
        validated = styles.validate_style(st, name="jazz_leadsheet")
        assert validated["notehead_archetype"] in styles.NOTEHEAD_ARCHETYPES
        dialects.add(st["chord_shorthand_dialect"])
        noteheads.add(st["notehead_archetype"])
        sup_probs.append(st["chord_superscript_prob"])
    assert "realbook_minus" in dialects
    assert any(a in noteheads for a in ("oval", "compact", "broad_nib_lozenge", "teardrop"))
    assert "slash" in noteheads
    assert min(sup_probs) >= 0.70


def test_render_autumn_leaves_style_chords_with_voltas_and_2_chords_per_bar(tmp_path):
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>Autumn Leaves</work-title></work>
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="1">
      <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>
      <harmony><root><root-step>A</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><tie type="start"/><voice>1</voice><type>whole</type><notations><tied type="start"/></notations></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <harmony><root><root-step>B</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><tie type="stop"/><voice>1</voice><type>quarter</type><notations><tied type="stop"/></notations></note>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
      <note><pitch><step>D</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="3">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <harmony><root><root-step>E</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>A</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="2" type="discontinue"/></barline>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "autumn.musicxml"
    xml_path.write_text(xml, encoding="utf-8")

    st = modern_presets.get_jazz_leadsheet_preset(seed=7, jitter=True)
    st["chord_shorthand_dialect"] = "realbook_minus"
    st["chord_superscript_prob"] = 1.0
    out_png = tmp_path / "autumn_test.png"
    gt = render_score_handwritten(
        score_path=xml_path,
        style_name=st,
        out_png=out_png,
        seed=7,
        page_w=1200,
        page_h=700,
        substrate_mode="clean_for_degrade",
    )
    assert out_png.exists() and out_png.stat().st_size > 5000
    assert gt["layer3_counts"]["harmonies"] == 4
    chords = [b["text"] for b in gt.get("prose_boxes", []) if b.get("class_name") == "chord_symbol"]
    assert "A-7" in chords
    assert "B7" in chords
    assert "E-7" in chords
    assert "A7" in chords
    st2 = styles.sample_random_scribe(np.random.default_rng(123))
    assert st2["chord_shorthand_dialect"] in ("standard", "realbook_minus", "realbook_symbol", "berklee_jazz", "studio_compact")
