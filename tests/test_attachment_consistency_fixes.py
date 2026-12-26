"""Regression tests for attachment & GT-vs-render consistency fixes in hw-score-sim."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from hw_score_sim.musescore_compat import export_score_to_musicxml, parse_score
from hw_score_sim.renderer import render_score_handwritten


def test_voice_plus_grand_staff_piano_not_braced(tmp_path: Path) -> None:
    """2-part Voice + 2-staff Piano (or Violin + 1-staff Piano) must never share a giant brace."""
    xml_vp = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
    <score-part id="P2"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_p = tmp_path / "voice_piano.musicxml"
    xml_p.write_text(xml_vp, encoding="utf-8")

    score = parse_score(xml_p)
    assert len(score.parts) == 3
    assert score.parts[0].brace_group is None
    assert score.parts[1].brace_group is not None
    assert score.parts[1].brace_group == score.parts[2].brace_group

    out_xml = export_score_to_musicxml(score, tmp_path / "reexport.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    brace_syms = [
        (pg.findtext("group-symbol") or "").strip().lower()
        for pg in root.findall("part-list/part-group")
    ]
    assert "brace" not in brace_syms

    gt = render_score_handwritten(
        xml_p,
        "baroque_quill_neat",
        tmp_path / "voice_piano.png",
        seed=7,
        clean_paper=True,
        page_w=1650,
        page_h=2200,
    )
    part_labels = [pb["text"] for pb in gt.get("prose_boxes", []) if pb.get("class_name") == "part_label"]
    assert "Voice" in part_labels
    assert "Piano" in part_labels

    # Also verify 1-staff Violin + 1-staff Piano does NOT get heuristically braced
    xml_vp_1st = xml_vp.replace("<part-name>Voice</part-name>", "<part-name>Violin</part-name>").replace(
        "<staves>2</staves>", "<staves>1</staves>"
    )
    xml_1st_p = tmp_path / "violin_piano_1st.musicxml"
    xml_1st_p.write_text(xml_vp_1st, encoding="utf-8")
    sc_1st = parse_score(xml_1st_p)
    assert sc_1st.parts[0].brace_group is None
    assert sc_1st.parts[1].brace_group is None

    # True split single-staff Piano RH + Piano LH still gets braced
    xml_split = xml_vp_1st.replace("<part-name>Violin</part-name>", "<part-name>Piano RH</part-name>").replace(
        "<part-name>Piano</part-name>", "<part-name>Piano LH</part-name>"
    )
    xml_split_p = tmp_path / "split_piano.musicxml"
    xml_split_p.write_text(xml_split, encoding="utf-8")
    sc_split = parse_score(xml_split_p)
    assert sc_split.parts[0].brace_group is not None
    assert sc_split.parts[0].brace_group == sc_split.parts[1].brace_group


def test_pedal_change_and_stop_omit_staff_fallback(tmp_path: Path) -> None:
    """<pedal type='change'|'stop'> omitting <staff> must close open pedal on staff 2."""
    xml_ped = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>2</staff></direction>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
      <direction placement="below"><direction-type><pedal type="change" line="yes"/></direction-type></direction>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
      <direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type></direction>
    </measure>
    <measure number="3">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "pedal_omit_staff.musicxml"
    p.write_text(xml_ped, encoding="utf-8")
    score = parse_score(p)
    assert score.parts[0].pedals == []
    peds = score.parts[1].pedals
    assert len(peds) == 2
    assert (peds[0].start_measure, peds[0].start_beat, peds[0].end_measure, peds[0].end_beat) == (0, 0.0, 0, 2.0)
    assert (peds[1].start_measure, peds[1].start_beat, peds[1].end_measure, peds[1].end_beat) == (0, 2.0, 1, 4.0)

    out_xml = export_score_to_musicxml(score, tmp_path / "pedal_out.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    ped_dirs = [
        (d.find("direction-type/pedal").attrib.get("type"), d.findtext("staff"))
        for d in root.findall("part/measure/direction")
        if d.find("direction-type/pedal") is not None
    ]
    assert ped_dirs == [("start", "2"), ("change", "2"), ("stop", "2")]


def test_volta_spanning_system_break_exports_discontinue(tmp_path: Path) -> None:
    """Multi-bar Volta cut at a system break must emit type='discontinue', then 'stop' on the final bar."""
    bars = []
    for m in range(1, 7):
        attr = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        bl_left = '<barline location="left"><ending number="1" type="start">1.</ending></barline>' if m == 3 else ""
        bl_right = '<barline location="right"><ending number="1" type="stop"/></barline>' if m == 5 else ""
        bars.append(
            f'<measure number="{m}">{attr}{bl_left}'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>'
            f"{bl_right}</measure>"
        )
    xml_v = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Solo</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(bars)}</part></score-partwise>'
    )
    p = tmp_path / "volta_split.musicxml"
    p.write_text(xml_v, encoding="utf-8")
    score = parse_score(p)

    sys0_xml = export_score_to_musicxml(score, tmp_path / "s0.musicxml", measure_range=(0, 4))
    r0 = ET.fromstring(sys0_xml.read_text(encoding="utf-8"))
    s0_endings = [(e.attrib.get("type"), e.attrib.get("number")) for e in r0.findall("part/measure/barline/ending")]
    assert s0_endings == [("start", "1"), ("discontinue", "1")]

    sys1_xml = export_score_to_musicxml(score, tmp_path / "s1.musicxml", measure_range=(4, 6))
    r1 = ET.fromstring(sys1_xml.read_text(encoding="utf-8"))
    s1_endings = [(e.attrib.get("type"), e.attrib.get("number")) for e in r1.findall("part/measure/barline/ending")]
    assert s1_endings == [("start", "1"), ("stop", "1")]


def test_multipart_volta_on_lower_part_renders_on_top_staff(tmp_path: Path) -> None:
    """When only a lower part carries <ending>, renderer still draws the volta bracket at system top."""
    xml_mp = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
    <score-part id="P2"><part-name>Cello</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>F</sign><line>4</line></clef></attributes>
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><ending number="1" type="stop"/></barline>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "lower_volta.musicxml"
    p.write_text(xml_mp, encoding="utf-8")
    gt = render_score_handwritten(p, "baroque_quill_neat", tmp_path / "lower_volta.png", seed=9, clean_paper=True)
    volta_boxes = [pb for pb in gt.get("prose_boxes", []) if pb.get("class_name") == "volta_label"]
    assert len(volta_boxes) >= 1
    assert volta_boxes[0]["text"] == "1."


def test_octave_shift_placement_and_below_nav_above_pedal(tmp_path: Path) -> None:
    """Upper-case octave-shift placement normalizes cleanly; below <segno/> & above <pedal> render on requested side."""
    xml_pl = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction placement="ABOVE"><direction-type><octave-shift type="down" size="8"/></direction-type></direction>
      <direction placement="below"><direction-type><segno/></direction-type></direction>
      <direction placement="above"><direction-type><pedal type="start" line="yes"/></direction-type></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <direction placement="ABOVE"><direction-type><octave-shift type="stop" size="8"/></direction-type></direction>
      <direction placement="above"><direction-type><pedal type="stop" line="yes"/></direction-type></direction>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "placements.musicxml"
    p.write_text(xml_pl, encoding="utf-8")
    sc = parse_score(p)
    assert sc.parts[0].ottavas[0].placement == "above"
    assert sc.parts[0].measures[0].navigations[0].placement == "below"
    assert sc.parts[0].pedals[0].placement == "above"

    gt = render_score_handwritten(p, "baroque_quill_neat", tmp_path / "placements.png", seed=11, clean_paper=True)
    staff_yc = float(gt["systems"][0]["staves"][0]["y_center"])
    nav_boxes = [pb for pb in gt.get("prose_boxes", []) if pb.get("class_name") == "navigation_mark"]
    ped_boxes = [pb for pb in gt.get("prose_boxes", []) if pb.get("class_name") == "pedal_text"]
    assert nav_boxes and float(nav_boxes[0]["y0"]) > staff_yc
    assert ped_boxes and float(ped_boxes[0]["y1"]) < staff_yc


@pytest.mark.parametrize(
    "part1_name,part2_name,p2_staves,expect_braced",
    [
        ("Voice", "Piano", 2, False),
        ("Soprano", "Klavier", 2, False),
        ("Flute", "Harpsichord", 1, False),
        ("Cello", "Organ", 1, False),
        ("Violin", "Piano", 1, False),
        ("Piano RH", "Piano LH", 1, True),
        ("Right Hand", "Keyboard", 1, True),
        ("Harp Upper", "Harp Lower", 1, True),
    ],
)
def test_keyboard_soloist_brace_exclusion_parameterized(
    tmp_path: Path,
    part1_name: str,
    part2_name: str,
    p2_staves: int,
    expect_braced: bool,
) -> None:
    """Only split single-staff keyboard pairs share a heuristic brace; soloist+keyboard never bleeds."""
    p2_clefs = (
        '<clef number="1"><sign>G</sign><line>2</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef>'
        if p2_staves == 2
        else '<clef><sign>F</sign><line>4</line></clef>'
    )
    p2_notes = (
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>'
        '<backup><duration>16</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>'
        if p2_staves == 2
        else '<note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>'
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>{part1_name}</part-name></score-part>
    <score-part id="P2"><part-name>{part2_name}</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>{p2_staves}</staves>{p2_clefs}</attributes>
      {p2_notes}
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "brace_param.musicxml"
    p.write_text(xml, encoding="utf-8")
    sc = parse_score(p)
    if expect_braced:
        assert len(sc.parts) == 2
        assert sc.parts[0].brace_group is not None
        assert sc.parts[0].brace_group == sc.parts[1].brace_group
    else:
        assert sc.parts[0].brace_group is None
        if p2_staves == 2:
            assert sc.parts[1].brace_group is not None
            assert sc.parts[1].brace_group == sc.parts[2].brace_group
        else:
            assert sc.parts[1].brace_group is None


@pytest.mark.parametrize("start_staff,end_type", [(1, "stop"), (2, "stop"), (2, "discontinue")])
def test_pedal_omit_staff_fallback_parameterized(
    tmp_path: Path,
    start_staff: int,
    end_type: str,
) -> None:
    """Pedal change/stop/discontinue omitting <staff> always closes the open pedal on start_staff."""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>{start_staff}</staff></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
      <direction placement="below"><direction-type><pedal type="change" line="yes"/></direction-type></direction>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
      <direction placement="below"><direction-type><pedal type="{end_type}" line="yes"/></direction-type></direction>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "ped_param.musicxml"
    p.write_text(xml, encoding="utf-8")
    sc = parse_score(p)
    target_idx = start_staff - 1
    other_idx = 1 - target_idx
    assert sc.parts[other_idx].pedals == []
    assert len(sc.parts[target_idx].pedals) == 2

    out_xml = export_score_to_musicxml(sc, tmp_path / "ped_param_out.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    ped_staves = [
        d.findtext("staff")
        for d in root.findall("part/measure/direction")
        if d.find("direction-type/pedal") is not None
    ]
    assert ped_staves == [str(start_staff), str(start_staff), str(start_staff)]


@pytest.mark.parametrize(
    "ending_num,start_m,end_m,split_m,closed_right",
    [
        ("1", 2, 5, 4, True),
        ("1, 2", 1, 4, 3, True),
        ("2", 2, 4, 3, False),
    ],
)
def test_volta_mid_break_discontinue_parameterized(
    tmp_path: Path,
    ending_num: str,
    start_m: int,
    end_m: int,
    split_m: int,
    closed_right: bool,
) -> None:
    """Any multi-bar volta split across a measure_range boundary emits type='discontinue' on the pre-break tail."""
    close_type = "stop" if closed_right else "discontinue"
    bars = []
    for m in range(1, 7):
        attr = (
            "<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        bl_l = f'<barline location="left"><ending number="{ending_num}" type="start">{ending_num}.</ending></barline>' if m == start_m else ""
        bl_r = f'<barline location="right"><ending number="{ending_num}" type="{close_type}"/></barline>' if m == end_m else ""
        bars.append(
            f'<measure number="{m}">{attr}{bl_l}'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>'
            f"{bl_r}</measure>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Solo</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(bars)}</part></score-partwise>'
    )
    p = tmp_path / "volta_param.musicxml"
    p.write_text(xml, encoding="utf-8")
    sc = parse_score(p)

    s0_xml = export_score_to_musicxml(sc, tmp_path / "s0.musicxml", measure_range=(0, split_m))
    r0 = ET.fromstring(s0_xml.read_text(encoding="utf-8"))
    e0 = [(e.attrib.get("type"), e.attrib.get("number")) for e in r0.findall("part/measure/barline/ending")]
    assert e0 == [("start", ending_num), ("discontinue", ending_num)]

    s1_xml = export_score_to_musicxml(sc, tmp_path / "s1.musicxml", measure_range=(split_m, 6))
    r1 = ET.fromstring(s1_xml.read_text(encoding="utf-8"))
    e1 = [(e.attrib.get("type"), e.attrib.get("number")) for e in r1.findall("part/measure/barline/ending")]
    assert e1 == [("start", ending_num), (close_type, ending_num)]
