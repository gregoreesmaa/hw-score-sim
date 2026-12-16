"""Unit tests for v0.10.9 expressive MusicXML 3.1 export and historical C-1/C-2/F-3 clef support."""

from __future__ import annotations

import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from hw_score_sim.musescore_compat import (
    CLEF_BOTTOM_DIATONIC,
    FLAT_STEPS_BY_CLEF,
    SHARP_STEPS_BY_CLEF,
    DynamicEvent,
    HairpinSpan,
    MeasureData,
    NoteEvent,
    OttavaSpan,
    ParsedScore,
    PartData,
    RestEvent,
    VoltaBracket,
    _diatonic_to_staff_step,
    _mscx_clef_code,
    _staff_step_to_letter_octave,
    export_score_to_musicxml,
    parse_score,
)

_ASSEMBLY_SERIALIZE_CANDIDATES = [
    Path(r"C:\Users\grego\projects\sheet-music-converter\converter\assembly-serialize\target\release\assembly-serialize.exe"),
    Path(r"C:\Users\grego\projects\sheet-music-converter\target\release\assembly-serialize.exe"),
]


def _find_assembly_serialize() -> Path | None:
    for cand in _ASSEMBLY_SERIALIZE_CANDIDATES:
        if cand.exists():
            return cand
    return None


_EXPRESSIVE_SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Expressive Round-Trip</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left">
        <bar-style>heavy-light</bar-style>
        <repeat direction="forward"/>
      </barline>
      <direction placement="below">
        <direction-type><dynamics><mf/></dynamics></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><wedge type="crescendo" number="1"/></direction-type>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="down" size="8" number="1"/></direction-type>
      </direction>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>quarter</type>
        <notations>
          <slur type="start" number="1"/>
          <articulations><staccato/><accent/></articulations>
          <technical><down-bow/></technical>
        </notations>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>quarter</type>
        <notations>
          <articulations><tenuto/><staccatissimo/></articulations>
          <technical><up-bow/></technical>
        </notations>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>quarter</type>
        <notations>
          <slur type="stop" number="1"/>
          <articulations><strong-accent/><detached-legato/></articulations>
          <ornaments><trill-mark/><mordent/></ornaments>
        </notations>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration>
        <tie type="start"/>
        <voice>1</voice>
        <type>quarter</type>
        <notations>
          <tied type="start"/>
          <ornaments><inverted-mordent/><turn/><tremolo type="single">3</tremolo></ornaments>
        </notations>
      </note>
    </measure>
    <measure number="2">
      <barline location="left">
        <ending number="1" type="start">1.</ending>
      </barline>
      <direction placement="below">
        <direction-type><wedge type="stop" number="1"/></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><dynamics><ff/></dynamics></direction-type>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="stop" size="8" number="1"/></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration>
        <tie type="stop"/>
        <voice>1</voice>
        <type>quarter</type>
        <notations>
          <tied type="stop"/>
          <fermata/>
          <arpeggiate/>
        </notations>
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>quarter</type>
      </note>
      <direction placement="below">
        <direction-type><dynamics><sfz/></dynamics></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><wedge type="diminuendo" number="1"/></direction-type>
      </direction>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>quarter</type>
      </note>
      <note>
        <rest/>
        <duration>8</duration>
        <voice>1</voice>
        <type>half</type>
        <notations><fermata/></notations>
      </note>
      <direction placement="below">
        <direction-type><wedge type="stop" number="1"/></direction-type>
      </direction>
      <barline location="right">
        <bar-style>light-heavy</bar-style>
        <repeat direction="backward"/>
        <ending number="1" type="stop"/>
      </barline>
    </measure>
  </part>
</score-partwise>
"""


def test_expressive_musicxml_round_trip(tmp_path: Path) -> None:
    src = tmp_path / "in.musicxml"
    src.write_text(_EXPRESSIVE_SAMPLE_XML, encoding="utf-8")

    parsed = parse_score(src)
    out = export_score_to_musicxml(parsed, tmp_path / "out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))

    # 1. Dynamics
    dyn_tags = [child.tag for dyn in root.findall(".//direction/direction-type/dynamics") for child in dyn]
    assert dyn_tags == ["mf", "ff", "sfz"]

    # 2. Hairpins / wedges
    wedge_types = [w.attrib.get("type") for w in root.findall(".//direction/direction-type/wedge")]
    assert wedge_types == ["crescendo", "stop", "diminuendo", "stop"]

    # 3. Ottavas
    oct_pairs = [
        (o.attrib.get("type"), o.attrib.get("size"))
        for o in root.findall(".//direction/direction-type/octave-shift")
    ]
    assert oct_pairs == [("down", "8"), ("stop", "8")]

    # 4. Ties (<tie> before <voice> AND <notations><tied/>)
    notes = root.findall(".//part/measure/note")
    tie_starts = [n for n in notes if n.find("tie[@type='start']") is not None]
    tie_stops = [n for n in notes if n.find("tie[@type='stop']") is not None]
    assert len(tie_starts) == 1
    assert len(tie_stops) == 1
    assert tie_starts[0].find("notations/tied[@type='start']") is not None
    assert tie_stops[0].find("notations/tied[@type='stop']") is not None
    # Verify <tie> appears before <voice> per MusicXML 3.1 element order
    child_tags = [c.tag for c in tie_starts[0]]
    assert child_tags.index("tie") < child_tags.index("voice")

    # 5. Slurs
    slur_types = [s.attrib.get("type") for s in root.findall(".//notations/slur")]
    assert slur_types == ["start", "stop"]

    # 6. Articulations
    art_tags = {c.tag for a in root.findall(".//notations/articulations") for c in a}
    assert {"staccato", "accent", "tenuto", "staccatissimo", "strong-accent", "detached-legato"} <= art_tags

    # 7. Technical
    tech_tags = {c.tag for t in root.findall(".//notations/technical") for c in t}
    assert {"down-bow", "up-bow"} <= tech_tags

    # 8. Ornaments + tremolo
    orn_tags = {c.tag for o in root.findall(".//notations/ornaments") for c in o}
    assert {"trill-mark", "mordent", "inverted-mordent", "turn", "tremolo"} <= orn_tags
    trem_el = root.find(".//notations/ornaments/tremolo")
    assert trem_el is not None and trem_el.text == "3"

    # 9. Fermata (note + rest) and arpeggiate (only on root note of chord, not duplicated)
    fermatas = root.findall(".//notations/fermata")
    assert len(fermatas) == 2
    arps = root.findall(".//notations/arpeggiate")
    assert len(arps) == 1

    # 10. Repeat barlines & Volta ending
    fwd_rep = root.find(".//barline[@location='left']/repeat[@direction='forward']")
    bwd_rep = root.find(".//barline[@location='right']/repeat[@direction='backward']")
    assert fwd_rep is not None
    assert bwd_rep is not None
    assert root.findtext(".//barline[@location='right']/bar-style") == "light-heavy"
    end_start = root.find(".//barline[@location='left']/ending[@type='start']")
    end_stop = root.find(".//barline[@location='right']/ending[@type='stop']")
    assert end_start is not None and end_start.attrib.get("number") == "1"
    assert end_stop is not None and end_stop.attrib.get("number") == "1"

    # 11. Re-parsing the exported MusicXML preserves all expressive objects
    reparsed = parse_score(out)
    p0 = reparsed.parts[0]
    assert [d.text for d in p0.measures[0].dynamics] == ["mf"]
    assert [d.text for d in p0.measures[1].dynamics] == ["ff", "sfz"]
    assert len(p0.hairpins) == 2
    assert [h.kind for h in p0.hairpins] == ["crescendo", "diminuendo"]
    assert len(p0.ottavas) == 1
    assert p0.ottavas[0].kind == "down" and p0.ottavas[0].size == 8
    assert p0.measures[0].left_barline == "repeat_left"
    assert p0.measures[1].barline == "repeat_right"
    assert p0.measures[1].volta is not None


def test_measure_range_slice_clamps_cross_measure_hairpin_and_ottava(tmp_path: Path) -> None:
    measures = []
    for m_i in range(4):
        measures.append(
            MeasureData(
                number=m_i + 1,
                clef="G-2",
                time_sig=(4, 4),
                dynamics=[DynamicEvent(beat_offset=0.0, text="pp")] if m_i == 1 else [],
                events=[
                    NoteEvent(
                        staff_steps=[2],
                        accidentals=[None],
                        duration_kind="whole",
                        beat_offset=0.0,
                        pitches_info=[("G", 4, 0)],
                    )
                ],
                volta=VoltaBracket(text="1.", start_measure=0, end_measure=3, closed_right=True)
                if m_i in (1, 2)
                else None,
            )
        )
    part = PartData(
        name="Solo",
        staff_index=0,
        measures=measures,
        hairpins=[HairpinSpan(kind="crescendo", start_measure=0, start_beat=2.0, end_measure=3, end_beat=2.0)],
        ottavas=[OttavaSpan(kind="down", size=8, start_measure=0, start_beat=0.0, end_measure=3, end_beat=4.0)],
    )
    score = ParsedScore(title="Slice Clamp", source_path="synthetic", parts=[part])

    out = export_score_to_musicxml(score, tmp_path / "slice.musicxml", measure_range=(1, 3))
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    wedges = [w.attrib.get("type") for w in root.findall(".//wedge")]
    assert wedges == ["crescendo", "stop"]
    octs = [o.attrib.get("type") for o in root.findall(".//octave-shift")]
    assert octs == ["down", "stop"]
    assert root.find(".//dynamics/pp") is not None


def test_historical_clefs_c1_c2_f3_constants_parse_and_export(tmp_path: Path) -> None:
    # Check CLEF_BOTTOM_DIATONIC & key signature tables
    assert CLEF_BOTTOM_DIATONIC["C-1"] == 28  # C4 on line 1
    assert CLEF_BOTTOM_DIATONIC["C-2"] == 26  # A3 on line 1
    assert CLEF_BOTTOM_DIATONIC["F-3"] == 20  # B2 on line 1
    for clef in ("C-1", "C-2", "F-3"):
        assert clef in SHARP_STEPS_BY_CLEF and len(SHARP_STEPS_BY_CLEF[clef]) == 7
        assert clef in FLAT_STEPS_BY_CLEF and len(FLAT_STEPS_BY_CLEF[clef]) == 7

    # Exact diatonic staff-step mapping checks
    assert _diatonic_to_staff_step("C", 4, "C-1") == 0
    assert _diatonic_to_staff_step("G", 4, "C-1") == 4
    assert _staff_step_to_letter_octave(0, "C-1") == ("C", 4)
    assert _diatonic_to_staff_step("C", 4, "C-2") == 2
    assert _staff_step_to_letter_octave(2, "C-2") == ("C", 4)
    assert _diatonic_to_staff_step("F", 3, "F-3") == 4
    assert _staff_step_to_letter_octave(4, "F-3") == ("F", 3)

    # MSCX clef helper
    assert _mscx_clef_code("C1") == "C-1"
    assert _mscx_clef_code("C2") == "C-2"
    assert _mscx_clef_code("F3") == "F-3"

    # Full MusicXML parse -> export -> re-parse round-trip for C-1 (Soprano clef)
    c1_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Soprano Clef Test</work-title></work>
  <part-list><score-part id="P1"><part-name>Soprano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>C</sign><line>1</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>16</duration>
        <voice>1</voice>
        <type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    src = tmp_path / "c1.musicxml"
    src.write_text(c1_xml, encoding="utf-8")
    parsed = parse_score(src)
    assert parsed.parts[0].measures[0].clef == "C-1"
    ev = parsed.parts[0].measures[0].events[0]
    assert isinstance(ev, NoteEvent) and ev.staff_steps == [0]

    out = export_score_to_musicxml(parsed, tmp_path / "c1_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    assert root.findtext(".//attributes/clef/sign") == "C"
    assert root.findtext(".//attributes/clef/line") == "1"


def test_assembly_serialize_bekern_compatibility(tmp_path: Path) -> None:
    exe = _find_assembly_serialize()
    if exe is None:
        pytest.skip("assembly-serialize.exe not built in workspace")

    src = tmp_path / "expr_in.musicxml"
    src.write_text(_EXPRESSIVE_SAMPLE_XML, encoding="utf-8")
    parsed = parse_score(src)
    exported = export_score_to_musicxml(parsed, tmp_path / "expr_out.musicxml")

    out_dir = tmp_path / "bk_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(exe),
            "bekern",
            "--input",
            str(exported),
            "--out",
            str(out_dir),
            "--stem",
            "expr",
            "--measures",
            "1..2",
            "--v2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"assembly-serialize bekern failed: {proc.stderr}"
    tokens = (out_dir / "expr-bekern.txt").read_text(encoding="utf-8").split()

    # Verify expressive tokens survive into bekern+v2 ground truth!
    for expected_tok in (
        "dyn-mf",
        "dyn-ff",
        "dyn-sfz",
        "hairpin-cresc-start",
        "hairpin-dim-start",
        "hairpin-stop",
        "ottava-8va",
        "ottava-stop",
        "bar-repeat-left",
        "bar-repeat-right",
        "volta-1",
        "slur-start",
        "slur-stop",
        "tie-start",
        "tie-stop",
        "stacc",
        "accent",
        "tenuto",
        "art-staccatissimo",
        "art-down-bow",
        "art-up-bow",
        "art-trill",
        "art-mordent",
        "art-turn",
        "art-tremolo",
        "art-arpeggiate",
        "fermata",
    ):
        assert expected_tok in tokens, f"Missing expected bekern+v2 token {expected_tok!r} in {tokens}"


def test_mscx_pedal_spanner_and_multistaff_archival_expressive_render(tmp_path: Path) -> None:
    """Verify .mscx <Spanner type='Pedal'> parses & exports AND multi-staff archival presets render dynamics/wedges/slurs/pedals."""
    import numpy as np
    from hw_score_sim.renderer import render_score
    from hw_score_sim.styles import get_style

    mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="3.02">
  <Score>
    <Part>
      <Staff id="1"><StaffType group="pitched"/></Staff>
      <Staff id="2"><StaffType group="pitched"/></Staff>
      <trackName>Piano</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Clef><concertClefType>G</concertClefType></Clef>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Dynamic><subtype>f</subtype></Dynamic>
          <Spanner type="HairPin"><HairPin><subtype>0</subtype></HairPin><next><location><fractions>1/2</fractions></location></next></Spanner>
          <Spanner type="Slur"><Slur/><next><location><fractions>1/4</fractions></location></next></Spanner>
          <Chord><durationType>quarter</durationType><Note><pitch>72</pitch><tpc>14</tpc></Note></Chord>
          <Spanner type="Slur"><prev><location><fractions>-1/4</fractions></location></prev></Spanner>
          <Chord><durationType>quarter</durationType><Note><pitch>74</pitch><tpc>16</tpc></Note></Chord>
          <Spanner type="HairPin"><prev><location><fractions>-1/2</fractions></location></prev></Spanner>
          <Dynamic><subtype>p</subtype></Dynamic>
          <Chord><durationType>half</durationType><Note><pitch>76</pitch><tpc>18</tpc></Note></Chord>
        </voice>
      </Measure>
    </Staff>
    <Staff id="2">
      <Measure>
        <voice>
          <Clef><concertClefType>F</concertClefType></Clef>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Spanner type="Pedal"><Pedal><beginText>Ped.</beginText></Pedal><next><location><fractions>3/4</fractions></location></next></Spanner>
          <Chord><durationType>half</durationType><Note><pitch>48</pitch><tpc>14</tpc></Note></Chord>
          <Chord><durationType>quarter</durationType><Note><pitch>55</pitch><tpc>15</tpc></Note></Chord>
          <Spanner type="Pedal"><prev><location><fractions>-3/4</fractions></location></prev></Spanner>
          <Chord><durationType>quarter</durationType><Note><pitch>48</pitch><tpc>14</tpc></Note></Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"""
    src = tmp_path / "piano_expr.mscx"
    src.write_text(mscx, encoding="utf-8")
    parsed = parse_score(src)
    assert len(parsed.parts) == 2
    assert len(parsed.parts[0].hairpins) == 1
    assert len(parsed.parts[0].slurs) == 1
    assert len(parsed.parts[1].pedals) == 1
    assert parsed.parts[1].pedals[0].kind == "sustain"

    exported = export_score_to_musicxml(parsed, tmp_path / "piano_expr.musicxml")
    xml_txt = exported.read_text(encoding="utf-8")
    assert '<pedal type="start"' in xml_txt
    assert '<pedal type="stop"' in xml_txt
    assert '<wedge type="crescendo"' in xml_txt

    # Render with archival multi-staff preset and confirm expressive ink is drawn (differs from stripped score)
    from PIL import Image
    from hw_score_sim.renderer import render_score_handwritten

    out_expr = tmp_path / "piano_expr.png"
    render_score_handwritten(src, "chopin_delicate_salon", out_expr, seed=42, page_w=1200, page_h=1600)
    assert out_expr.exists()
    img_expr = np.asarray(Image.open(out_expr).convert("RGB"), dtype=np.int16)

    bare_xml = export_score_to_musicxml(parsed, tmp_path / "piano_bare_tmp.musicxml")
    parsed_bare = parse_score(bare_xml)
    for p in parsed_bare.parts:
        p.hairpins.clear()
        p.slurs.clear()
        p.pedals.clear()
        for m in p.measures:
            m.dynamics.clear()
    bare_clean = export_score_to_musicxml(parsed_bare, tmp_path / "piano_bare.musicxml")
    out_bare = tmp_path / "piano_bare.png"
    render_score_handwritten(bare_clean, "chopin_delicate_salon", out_bare, seed=42, page_w=1200, page_h=1600)
    img_bare = np.asarray(Image.open(out_bare).convert("RGB"), dtype=np.int16)
    diff_px = int((np.abs(img_expr - img_bare).max(axis=-1) > 10).sum())
    assert diff_px > 200, f"Expected expressive marks (dynamics/wedge/slur/pedal) to render visibly, got diff_px={diff_px}"

