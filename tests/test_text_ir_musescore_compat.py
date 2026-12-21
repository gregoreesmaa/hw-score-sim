"""Comprehensive tests for lossless textual Score IR & MusicXML/MSCX round-trips."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from hw_score_sim import musescore_compat as mc
from hw_score_sim.musescore_compat import (
    FiguredBassEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    PedalSpan,
    ScoreCredit,
    TempoEvent,
    VoltaBracket,
    export_score_to_musicxml,
    parse_score,
)


def _wrap_mxml(body: str, header: str = "", part_list: str = '<score-part id="P1"><part-name>Piano</part-name></score-part>') -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        f"{header}"
        f"<part-list>{part_list}</part-list>"
        f"{body}"
        "</score-partwise>"
    )


def test_score_metadata_and_credits_musicxml_roundtrip(tmp_path: Path) -> None:
    header = """
      <work>
        <work-number>Op. 27, No. 2</work-number>
        <work-title>Sonata quasi una fantasia</work-title>
      </work>
      <movement-number>I</movement-number>
      <movement-title>Adagio sostenuto</movement-title>
      <identification>
        <creator type="composer">Ludwig van Beethoven</creator>
        <creator type="lyricist">Friedrich Schiller</creator>
        <creator type="arranger">Franz Liszt</creator>
        <rights>Public Domain</rights>
        <rights>Edition 2026</rights>
      </identification>
      <credit page="1">
        <credit-type>title</credit-type>
        <credit-words default-x="600" default-y="1550" justify="center" halign="center" valign="top" font-style="normal" font-weight="bold" font-size="24">Sonata quasi una fantasia</credit-words>
      </credit>
      <credit page="1">
        <credit-type>subtitle</credit-type>
        <credit-words default-x="600" default-y="1490" justify="center" halign="center" valign="top" font-style="italic" font-size="14.5">Moonlight</credit-words>
      </credit>
    """
    body = """
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
        </measure>
      </part>
    """
    src = tmp_path / "meta.musicxml"
    src.write_text(_wrap_mxml(body, header=header), encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)

    assert sc.title == "Sonata quasi una fantasia"
    assert sc.work_title == "Sonata quasi una fantasia"
    assert sc.work_number == "Op. 27, No. 2"
    assert sc.movement_title == "Adagio sostenuto"
    assert sc.movement_number == "I"
    assert sc.creators == [
        ("composer", "Ludwig van Beethoven"),
        ("lyricist", "Friedrich Schiller"),
        ("arranger", "Franz Liszt"),
    ]
    assert sc.rights == ["Public Domain", "Edition 2026"]
    assert len(sc.credits) == 2

    c0, c1 = sc.credits
    assert c0 == ScoreCredit(
        text="Sonata quasi una fantasia",
        credit_type="title",
        page=1,
        default_x=600.0,
        default_y=1550.0,
        justify="center",
        halign="center",
        valign="top",
        font_style="normal",
        font_weight="bold",
        font_size=24.0,
    )
    assert c1.credit_type == "subtitle"
    assert c1.font_style == "italic"
    assert c1.font_size == 14.5

    # Round-trip export -> re-parse
    out = export_score_to_musicxml(sc, tmp_path / "meta_out.musicxml")
    mc._parse_score_cached.cache_clear()
    rt = parse_score(out)
    assert rt.work_title == sc.work_title
    assert rt.work_number == sc.work_number
    assert rt.movement_title == sc.movement_title
    assert rt.movement_number == sc.movement_number
    assert rt.creators == sc.creators
    assert rt.rights == sc.rights
    assert rt.credits == sc.credits


def test_score_metadata_and_vbox_mscx(tmp_path: Path) -> None:
    mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <metaTag name="workTitle">Nocturne</metaTag>
    <metaTag name="workNumber">Op. 9, No. 2</metaTag>
    <metaTag name="movementTitle">Andante</metaTag>
    <metaTag name="movementNumber">II</metaTag>
    <metaTag name="composer">F. Chopin</metaTag>
    <metaTag name="lyricist">Anon.</metaTag>
    <metaTag name="copyright">© 1832</metaTag>
    <Part>
      <Staff id="1"><defaultClef>G</defaultClef></Staff>
      <trackName>Piano</trackName>
      <Instrument><shortName>Pno.</shortName></Instrument>
    </Part>
    <Staff id="1">
      <VBox>
        <Text><style>title</style><bold>1</bold><size>22</size><align>center,top</align><text>Nocturne</text></Text>
        <Text><style>subtitle</style><italic>1</italic><size>13</size><text>For Piano Solo</text></Text>
        <Text><style>composer</style><text>F. Chopin</text></Text>
      </VBox>
      <Measure>
        <voice>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Chord><durationType>whole</durationType><Note><pitch>60</pitch><tpc>14</tpc></Note></Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"""
    src = tmp_path / "nocturne.mscx"
    src.write_text(mscx, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)

    assert sc.work_title == "Nocturne"
    assert sc.work_number == "Op. 9, No. 2"
    assert sc.movement_title == "Andante"
    assert sc.movement_number == "II"
    assert sc.creators == [("composer", "F. Chopin"), ("lyricist", "Anon.")]
    assert sc.rights == ["© 1832"]
    assert any(c.credit_type == "subtitle" and c.text == "For Piano Solo" and c.font_style == "italic" for c in sc.credits)
    assert any(c.credit_type == "title" and c.font_weight == "bold" and c.halign == "center" for c in sc.credits)
    assert sc.parts[0].abbreviation == "Pno."
    assert sc.parts[0].raw_part_name == "Piano"


def test_part_naming_abbreviations_and_no_staff_pollution(tmp_path: Path) -> None:
    part_list = """
      <score-part id="P1">
        <part-name>Piano</part-name>
        <part-abbreviation>Pno.</part-abbreviation>
      </score-part>
      <score-part id="P2">
        <part-name>Violoncello</part-name>
        <part-abbreviation>Vc.</part-abbreviation>
      </score-part>
    """
    body = """
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><staves>2</staves>
            <key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>
            <clef number="1"><sign>G</sign><line>2</line></clef>
            <clef number="2"><sign>F</sign><line>4</line></clef></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
          <backup><duration>16</duration></backup>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
        </measure>
      </part>
      <part id="P2">
        <measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>F</sign><line>4</line></clef></attributes>
          <note><pitch><step>G</step><octave>2</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
        </measure>
      </part>
    """
    src = tmp_path / "parts.musicxml"
    src.write_text(_wrap_mxml(body, part_list=part_list), encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)

    assert len(sc.parts) == 3
    assert sc.parts[0].name == "Piano (Staff 1)"
    assert sc.parts[0].raw_part_name == "Piano"
    assert sc.parts[0].abbreviation == "Pno."
    assert sc.parts[1].name == "Piano (Staff 2)"
    assert sc.parts[1].raw_part_name == "Piano"
    assert sc.parts[1].abbreviation == "Pno."
    assert sc.parts[2].name == "Violoncello"
    assert sc.parts[2].raw_part_name == "Violoncello"
    assert sc.parts[2].abbreviation == "Vc."

    out = export_score_to_musicxml(sc, tmp_path / "parts_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    exported_names = [el.text for el in root.findall(".//part-list/score-part/part-name")]
    exported_abbrs = [el.text for el in root.findall(".//part-list/score-part/part-abbreviation")]
    assert exported_names == ["Piano", "Violoncello"]
    assert all("(Staff" not in (n or "") for n in exported_names)
    assert exported_abbrs == ["Pno.", "Vc."]
    assert root.findall("part")[0].findtext("measure/attributes/staves") == "2"


def test_lossless_lyrics_elisions_and_syllabics_roundtrip(tmp_path: Path) -> None:
    body = """
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <note>
            <pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
            <lyric number="1">
              <syllabic>begin</syllabic><text>Hal</text>
            </lyric>
          </note>
          <note>
            <pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
            <lyric number="1">
              <syllabic>end</syllabic><text>le</text>
              <elision>‿</elision>
              <syllabic>begin</syllabic><text>lu</text>
            </lyric>
          </note>
          <note>
            <pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
            <lyric number="1">
              <syllabic>end</syllabic><text>jah</text>
              <extend type="start"/>
            </lyric>
          </note>
          <note>
            <pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
            <lyric number="1">
              <syllabic>single</syllabic><text>mi</text>
              <elision/>
              <syllabic>single</syllabic><text>la</text>
            </lyric>
            <lyric number="2">
              <syllabic>middle</syllabic><text>sec</text>
            </lyric>
          </note>
        </measure>
      </part>
    """
    src = tmp_path / "elision.musicxml"
    src.write_text(_wrap_mxml(body), encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)

    evs = [ev for ev in sc.parts[0].measures[0].events if isinstance(ev, NoteEvent)]
    assert evs[0].lyrics == [(1, "Hal-")]
    assert evs[0].lyric_syllabics == {1: "begin"}

    # Critical fix: second syllable after <elision> MUST NOT be dropped, and trailing syllabic is "begin" -> "-"
    assert evs[1].lyrics == [(1, "le‿lu-")]
    assert evs[1].lyric_syllabics == {1: "begin"}

    assert evs[2].lyrics == [(1, "jah")]
    assert evs[2].lyric_syllabics == {1: "end"}
    assert evs[2].lyric_extends == [(1, "start")]

    assert evs[3].lyrics == [(1, "mi‿la"), (2, "sec-")]
    assert evs[3].lyric_syllabics == {1: "single", 2: "middle"}

    # Round-trip preserves elision + exact syllabic 'middle' even without prior 'begin' on verse 2
    out = export_score_to_musicxml(sc, tmp_path / "elision_out.musicxml")
    mc._parse_score_cached.cache_clear()
    rt = parse_score(out)
    rt_evs = [ev for ev in rt.parts[0].measures[0].events if isinstance(ev, NoteEvent)]
    assert rt_evs[1].lyrics == [(1, "le‿lu-")]
    assert rt_evs[3].lyrics == [(1, "mi‿la"), (2, "sec-")]
    assert rt_evs[3].lyric_syllabics == {1: "single", 2: "middle"}


def test_offset_other_direction_and_full_metronome(tmp_path: Path) -> None:
    body = """
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <direction placement="above">
            <direction-type>
              <words font-weight="bold">Allegro</words>
            </direction-type>
            <direction-type>
              <metronome parentheses="yes">
                <beat-unit>quarter</beat-unit>
                <beat-unit-dot/>
                <beat-unit>half</beat-unit>
              </metronome>
            </direction-type>
          </direction>
          <direction placement="below">
            <direction-type>
              <words font-style="italic">dolce</words>
            </direction-type>
            <offset>2</offset>
          </direction>
          <direction placement="above">
            <direction-type>
              <other-direction font-style="italic">sul ponticello</other-direction>
            </direction-type>
            <offset>4</offset>
          </direction>
          <harmony placement="above">
            <root><root-step>C</root-step></root>
            <kind>minor-major</kind>
            <offset>4</offset>
          </harmony>
          <figured-bass placement="below" parentheses="yes">
            <figure><figure-number>6</figure-number><suffix>back-slash</suffix></figure>
            <offset>8</offset>
          </figured-bass>
          <direction placement="above">
            <direction-type>
              <metronome><beat-unit>breve</beat-unit><per-minute>30</per-minute></metronome>
            </direction-type>
          </direction>
          <direction placement="above">
            <direction-type>
              <metronome><beat-unit>32nd</beat-unit><per-minute>180</per-minute></metronome>
            </direction-type>
          </direction>
          <direction placement="above">
            <direction-type>
              <metronome><beat-unit>64th</beat-unit><per-minute>240</per-minute></metronome>
            </direction-type>
          </direction>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
        </measure>
      </part>
    """
    src = tmp_path / "dir_met.musicxml"
    src.write_text(_wrap_mxml(body), encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)

    m = sc.parts[0].measures[0]
    # Note remains at beat 0.0 (offset did not mutate beat_cursor)
    assert m.events[0].beat_offset == 0.0

    # Tempo / Words / Other-Direction
    assert m.tempos[0] == TempoEvent(
        beat_offset=0.0, text="Allegro", placement="above", kind="tempo", font_style=None, font_weight="bold"
    )
    assert m.tempos[1] == TempoEvent(
        beat_offset=0.0, text="(q. = h)", placement="above", kind="tempo", font_style=None, font_weight=None
    )
    assert m.tempos[2] == TempoEvent(
        beat_offset=0.5, text="dolce", placement="below", kind="words", font_style="italic", font_weight=None
    )
    assert m.tempos[3] == TempoEvent(
        beat_offset=1.0, text="sul ponticello", placement="above", kind="other", font_style="italic", font_weight=None
    )
    assert [t.text for t in m.tempos[4:]] == ["b = 30", "t = 180", "x = 240"]

    # Offset on harmony & figured-bass
    assert len(m.harmonies) == 1
    assert m.harmonies[0].beat_offset == 1.0
    assert m.harmonies[0].text == "CmMaj7"

    assert len(m.figured_bass) == 1
    assert m.figured_bass[0].beat_offset == 2.0
    assert m.figured_bass[0].figures == ["6\\"]
    assert m.figured_bass[0].parentheses is True

    # Round-trip export -> re-parse
    out = export_score_to_musicxml(sc, tmp_path / "dir_met_out.musicxml")
    out_txt = out.read_text(encoding="utf-8")
    root = ET.fromstring(out_txt)
    assert root.find(".//other-direction") is not None
    assert root.findtext(".//other-direction") == "sul ponticello"
    assert root.find(".//figured-bass[@parentheses='yes']") is not None
    assert root.findtext(".//figured-bass/figure/suffix") == "back-slash"

    mets = root.findall(".//metronome")
    assert len(mets) == 4
    assert mets[0].attrib.get("parentheses") == "yes"
    assert [el.text for el in mets[0].findall("beat-unit")] == ["quarter", "half"]
    assert mets[0].find("beat-unit-dot") is not None
    assert mets[0].find("per-minute") is None
    assert [m_el.findtext("beat-unit") for m_el in mets[1:]] == ["breve", "32nd", "64th"]

    mc._parse_score_cached.cache_clear()
    rt = parse_score(out)
    rt_m = rt.parts[0].measures[0]
    assert any(t.kind == "other" and t.text == "sul ponticello" for t in rt_m.tempos)
    assert any(t.text == "(q. = h)" for t in rt_m.tempos)
    assert rt_m.figured_bass[0].figures == ["6\\"]
    assert rt_m.figured_bass[0].parentheses is True


def test_pedal_harmony_figured_bass_and_volta_ir_extensions(tmp_path: Path) -> None:
    body = """
      <part id="P1">
        <measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <barline location="left">
            <ending number="1, 2" type="start">1st &amp; 2nd time</ending>
          </barline>
          <direction placement="above">
            <direction-type><pedal type="start" line="yes" sign="yes">Ped. spec.</pedal></direction-type>
          </direction>
          <harmony>
            <root><root-step>G</root-step></root>
            <kind>augmented-ninth</kind>
          </harmony>
          <harmony>
            <root><root-step>F</root-step></root>
            <kind>other</kind>
          </harmony>
          <harmony>
            <kind>none</kind>
          </harmony>
          <figured-bass>
            <figure><figure-number>5</figure-number><suffix>slash</suffix></figure>
            <figure><figure-number>4</figure-number><suffix>back-slash</suffix></figure>
          </figured-bass>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
          <direction placement="above">
            <direction-type><pedal type="stop" line="yes" sign="yes"/></direction-type>
          </direction>
          <barline location="right">
            <bar-style>light-heavy</bar-style>
            <repeat direction="backward"/>
            <ending number="1, 2" type="stop"/>
          </barline>
        </measure>
      </part>
    """
    src = tmp_path / "ext_ir.musicxml"
    src.write_text(_wrap_mxml(body), encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)

    # PedalSpan placement + text
    ped = sc.parts[0].pedals[0]
    assert ped.placement == "above"
    assert ped.text == "Ped. spec."

    # Harmony _KIND_MAP
    m = sc.parts[0].measures[0]
    assert [h.text for h in m.harmonies] == ["Gaug9", "F", "N.C."]

    # FiguredBass slash vs back-slash
    assert m.figured_bass[0].figures == ["5/", "4\\"]

    # VoltaBracket number & explicit ending.text without forced trailing '.'
    assert m.volta is not None
    assert m.volta.text == "1st & 2nd time"
    assert m.volta.number == "1, 2"

    # Round-trip
    out = export_score_to_musicxml(sc, tmp_path / "ext_ir_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    assert root.find(".//barline[@location='left']/ending").attrib.get("number") == "1, 2"
    assert root.findtext(".//barline[@location='left']/ending") == "1st & 2nd time"
    assert root.find(".//direction[@placement='above']/direction-type/pedal") is not None
    assert root.findtext(".//direction/direction-type/pedal[@type='start']") == "Ped. spec."
    assert [el.text for el in root.findall(".//figured-bass/figure/suffix")] == ["slash", "back-slash"]

    mc._parse_score_cached.cache_clear()
    rt = parse_score(out)
    assert rt.parts[0].pedals[0].placement == "above"
    assert rt.parts[0].pedals[0].text == "Ped. spec."
    assert rt.parts[0].measures[0].volta == VoltaBracket(
        text="1st & 2nd time", start_measure=0, end_measure=0, closed_right=True, number="1, 2"
    )
    assert rt.parts[0].measures[0].figured_bass[0].figures == ["5/", "4\\"]
