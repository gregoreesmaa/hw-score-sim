"""Targeted unit tests for Round-1 musescore_compat and renderer fixes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from hw_score_sim.musescore_compat import (
    DynamicEvent,
    HarmonyEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    PedalSpan,
    RehearsalEvent,
    RestEvent,
    TempoEvent,
    export_score_to_musicxml,
    parse_score,
)
from hw_score_sim.renderer import _part_has_active_content, layout_score_pages


def test_musicxml_source_part_id_and_whitespace_part_name_fallback(tmp_path: Path) -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <part-group type="start" number="1">
      <group-symbol>brace</group-symbol>
    </part-group>
    <score-part id="P1">
      <part-name>   </part-name>
    </score-part>
    <score-part id="P2">
      <part-name>Piano</part-name>
    </score-part>
    <part-group type="stop" number="1"/>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    src = tmp_path / "src.musicxml"
    src.write_text(xml_text, encoding="utf-8")
    parsed = parse_score(src)

    assert len(parsed.parts) == 3
    # Whitespace-only <part-name> must fall back to pid ("P1")
    assert parsed.parts[0].raw_part_name == "P1"
    assert parsed.parts[0].source_part_id == "P1"
    assert parsed.parts[1].source_part_id == "P1"
    assert parsed.parts[2].source_part_id == "P2"

    # Even if raw_part_name is forced identical across P1 and P2, distinct source_part_id prevents merging
    parsed.parts[0].raw_part_name = "Piano"
    parsed.parts[1].raw_part_name = "Piano"
    out_xml = export_score_to_musicxml(parsed, tmp_path / "out.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    assert len(root.findall("part")) == 2
    assert root.findall("part")[0].findtext("measure/attributes/staves") == "2"
    assert root.findall("part")[1].findtext("measure/attributes/staves") is None


def test_mscx_source_part_id_keeps_same_named_braced_parts_separate(tmp_path: Path) -> None:
    mscx_text = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="3.02">
  <Score>
    <Part>
      <Staff id="1"><defaultClef>G</defaultClef></Staff>
      <Staff id="2"><defaultClef>F</defaultClef></Staff>
      <trackName>Keyboard</trackName>
    </Part>
    <Part>
      <Staff id="3"><defaultClef>G</defaultClef></Staff>
      <Staff id="4"><defaultClef>F</defaultClef></Staff>
      <trackName>Keyboard</trackName>
    </Part>
    <Staff id="1"><Measure><voice><Chord><durationType>whole</durationType><Note><pitch>72</pitch></Note></Chord></voice></Measure></Staff>
    <Staff id="2"><Measure><voice><Chord><durationType>whole</durationType><Note><pitch>48</pitch></Note></Chord></voice></Measure></Staff>
    <Staff id="3"><Measure><voice><Chord><durationType>whole</durationType><Note><pitch>76</pitch></Note></Chord></voice></Measure></Staff>
    <Staff id="4"><Measure><voice><Chord><durationType>whole</durationType><Note><pitch>52</pitch></Note></Chord></voice></Measure></Staff>
  </Score>
</museScore>
"""
    src = tmp_path / "two_keyboards.mscx"
    src.write_text(mscx_text, encoding="utf-8")
    parsed = parse_score(src)
    assert len(parsed.parts) == 4
    assert parsed.parts[0].source_part_id == parsed.parts[1].source_part_id
    assert parsed.parts[2].source_part_id == parsed.parts[3].source_part_id
    assert parsed.parts[0].source_part_id != parsed.parts[2].source_part_id

    # Force identical brace_group to verify source_part_id alone keeps them separate
    for p in parsed.parts:
        p.brace_group = 0
    out_xml = export_score_to_musicxml(parsed, tmp_path / "out.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    assert len(root.findall("part")) == 2


def test_export_voice_stride_prevents_collision_above_four_voices(tmp_path: Path) -> None:
    rh_m = MeasureData(
        number=1,
        clef="G-2",
        events=[
            NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)]),
            NoteEvent(staff_steps=[6], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=5, pitches_info=[("D", 5, 0)]),
        ],
    )
    lh_m = MeasureData(
        number=1,
        clef="F-4",
        events=[
            NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("D", 3, 0)]),
        ],
    )
    score = ParsedScore(
        title="5-Voice Piano",
        source_path="synthetic",
        parts=[
            PartData(name="Piano (Staff 1)", staff_index=0, measures=[rh_m], brace_group=0, raw_part_name="Piano"),
            PartData(name="Piano (Staff 2)", staff_index=1, measures=[lh_m], brace_group=0, raw_part_name="Piano"),
        ],
    )
    out_xml = export_score_to_musicxml(score, tmp_path / "voices.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    notes = root.findall("part/measure/note")
    voices_by_staff = [(n.findtext("staff"), n.findtext("voice")) for n in notes]
    # max_voice_in_part == 5 -> voice_stride == 5 -> staff 1 uses 1 & 5, staff 2 uses 1 + 5 = 6
    assert voices_by_staff == [("1", "1"), ("1", "5"), ("2", "6")]


def test_export_empty_measure_and_tail_directions_preserve_exact_beat_positions(tmp_path: Path) -> None:
    # Staff 1: v_pos=0 has whole note at beat 0, plus voice=2 half note, plus directions at beats 1.0 & 3.0.
    # Staff 2: empty measure (not meas.events) with dynamic at beat 2.0 and pedal start/stop at beats 1.0..3.0.
    m_s1 = MeasureData(
        number=1,
        clef="G-2",
        dynamics=[DynamicEvent(beat_offset=1.0, text="f", placement="below")],
        harmonies=[HarmonyEvent(beat_offset=3.0, text="G7", root_step="G", kind="dominant")],
        events=[
            NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)]),
            NoteEvent(staff_steps=[0], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=2, pitches_info=[("E", 4, 0)]),
        ],
    )
    m_s2 = MeasureData(
        number=1,
        clef="F-4",
        dynamics=[DynamicEvent(beat_offset=2.0, text="pp", placement="above")],
        events=[],
    )
    score = ParsedScore(
        title="Direction Timing",
        source_path="synthetic",
        parts=[
            PartData(name="Piano (Staff 1)", staff_index=0, measures=[m_s1], brace_group=0, raw_part_name="Piano", source_part_id="P1"),
            PartData(
                name="Piano (Staff 2)",
                staff_index=1,
                measures=[m_s2],
                brace_group=0,
                raw_part_name="Piano",
                source_part_id="P1",
                pedals=[PedalSpan(kind="sustain", start_measure=0, start_beat=1.0, end_measure=0, end_beat=3.0)],
            ),
        ],
    )
    out_xml = export_score_to_musicxml(score, tmp_path / "dirs.musicxml")
    reparsed = parse_score(out_xml)

    s1_m0 = reparsed.parts[0].measures[0]
    assert len(s1_m0.dynamics) == 1
    assert abs(s1_m0.dynamics[0].beat_offset - 1.0) < 1e-3
    assert len(s1_m0.harmonies) == 1
    assert abs(s1_m0.harmonies[0].beat_offset - 3.0) < 1e-3
    # Voice 2 note must still sit at beat 0.0 (cursor_div restored after tail flush)
    v2_notes = [e for e in s1_m0.events if isinstance(e, NoteEvent) and e.voice == 2]
    assert len(v2_notes) == 1
    assert abs(v2_notes[0].beat_offset - 0.0) < 1e-3

    s2_m0 = reparsed.parts[1].measures[0]
    assert len(s2_m0.dynamics) == 1
    assert abs(s2_m0.dynamics[0].beat_offset - 2.0) < 1e-3
    assert len(reparsed.parts[1].pedals) == 1
    assert abs(reparsed.parts[1].pedals[0].start_beat - 1.0) < 1e-3
    assert abs(reparsed.parts[1].pedals[0].end_beat - 3.0) < 1e-3


def test_hide_empty_staves_fits_multiple_systems_without_early_page_abort() -> None:
    # 12-staff score: system 0 shows all 12 staves; measures 4..19 have only 2 active staves.
    # Full 12-staff system_h would NOT fit a second system on page_h=2200,
    # whereas 2-staff hidden-empty systems fit multiple systems cleanly.
    n_bars = 20
    parts = []
    for p_i in range(12):
        ms = []
        for m_i in range(n_bars):
            is_active = (m_i < 1) or (p_i in (2, 7))
            evs = (
                [NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)])]
                if is_active
                else [RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)]
            )
            ms.append(MeasureData(number=m_i + 1, clef="G-2", events=evs))
        parts.append(PartData(name=f"Inst {p_i + 1}", staff_index=p_i, measures=ms))

    score = ParsedScore(title="12-Staff Hide Empty", source_path="synthetic", parts=parts, hide_empty_staves=True)
    systems = layout_score_pages(score, page_w=1650, page_h=2200)
    active = [s for s in systems if not s.is_blank_prerule]
    assert len(active) >= 3, f"Expected >= 3 systems when hiding empty staves, got {len(active)}"
    assert len(active[0].staves) == 12
    for s in active[1:]:
        assert len(s.staves) == 2
        assert [st.part_index for st in s.staves] == [2, 7]


def test_part_has_active_content_keeps_resting_measures_with_expressive_marks() -> None:
    def _rest_meas(**kwargs) -> MeasureData:
        return MeasureData(
            number=1,
            events=[RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)],
            **kwargs,
        )

    assert _part_has_active_content(PartData(name="P", staff_index=0, measures=[_rest_meas(dynamics=[DynamicEvent(0.0, "p")])]), 0, 1)
    assert _part_has_active_content(PartData(name="P", staff_index=0, measures=[_rest_meas(rehearsals=[RehearsalEvent(0.0, "A")])]), 0, 1)
    assert _part_has_active_content(PartData(name="P", staff_index=0, measures=[_rest_meas(tempos=[TempoEvent(0.0, "Tacet")])]), 0, 1)
    assert _part_has_active_content(PartData(name="P", staff_index=0, measures=[_rest_meas(harmonies=[HarmonyEvent(0.0, "Cmaj7")])]), 0, 1)
    ferm_meas = MeasureData(
        number=1,
        events=[RestEvent(duration_kind="whole", is_measure_rest=True, voice=1, articulations=["fermata"])],
    )
    assert _part_has_active_content(PartData(name="P", staff_index=0, measures=[ferm_meas]), 0, 1)
    plain_rest = _rest_meas()
    assert not _part_has_active_content(PartData(name="P", staff_index=0, measures=[plain_rest]), 0, 1)


def test_max_parts_never_bisects_brace_group() -> None:
    ms = [MeasureData(number=1, events=[NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("G", 4, 0)])])]
    parts = [
        PartData(name="Voice", staff_index=0, measures=ms, brace_group=None, raw_part_name="Voice"),
        PartData(name="Piano (Staff 1)", staff_index=1, measures=ms, brace_group=0, raw_part_name="Piano"),
        PartData(name="Piano (Staff 2)", staff_index=2, measures=ms, brace_group=0, raw_part_name="Piano"),
    ]
    score = ParsedScore(title="Brace Slice", source_path="synthetic", parts=parts)

    # max_parts=2 cuts right between Piano Staff 1 and Staff 2 -> trims back to [Voice]
    sys_cut = layout_score_pages(score, max_parts=2)
    assert [st.part_index for st in sys_cut[0].staves] == [0]

    # When max_parts=1 cuts inside the very first brace_group, keep the group intact
    piano_only = ParsedScore(title="Piano", source_path="synthetic", parts=parts[1:])
    sys_piano = layout_score_pages(piano_only, max_parts=1)
    assert [st.part_index for st in sys_piano[0].staves] == [0, 1]
