"""Unit tests for Visual-vs-GT MusicXML re-export parity and collision/hazard fixes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import musescore_compat as mc
from hw_score_sim.musescore_compat import (
    DynamicEvent,
    HairpinSpan,
    HarmonyEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RehearsalEvent,
    RestEvent,
    export_score_to_musicxml,
    parse_score,
)
from hw_score_sim.renderer import _draw_rehearsal_mark, render_score_handwritten
from hw_score_sim.stroke_engine import StrokeCanvas
from hw_score_sim import stroke_engine
from hw_score_sim.styles import get_style


def _wrap(part_list_xml: str, parts_xml: str, title: str = "Parity Test") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        f"<work><work-title>{title}</work-title></work>"
        f"<part-list>{part_list_xml}</part-list>"
        f"{parts_xml}</score-partwise>"
    )


def _render_arr(xml_text: str, work_dir: Path, name: str, page_w: int = 900, page_h: int = 440) -> np.ndarray:
    xml_p = work_dir / f"{name}.musicxml"
    png_p = work_dir / f"{name}.png"
    xml_p.write_text(xml_text, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    render_score_handwritten(
        xml_p,
        "baroque_quill_neat",
        png_p,
        seed=42,
        page_w=page_w,
        page_h=page_h,
        clean_paper=True,
    )
    return np.asarray(Image.open(png_p).convert("RGB"), dtype=np.int16)


def _render_parsed_arr(score: ParsedScore, work_dir: Path, name: str, page_w: int = 1000, page_h: int = 460) -> np.ndarray:
    xml_p = work_dir / f"{name}.musicxml"
    png_p = work_dir / f"{name}.png"
    export_score_to_musicxml(score, xml_p)
    mc._parse_score_cached.cache_clear()
    render_score_handwritten(
        xml_p,
        "baroque_quill_neat",
        png_p,
        seed=42,
        page_w=page_w,
        page_h=page_h,
        clean_paper=True,
    )
    return np.asarray(Image.open(png_p).convert("RGB"), dtype=np.int16)


def test_microtones_reexport_parity(tmp_path: Path) -> None:
    xml = _wrap(
        '<score-part id="P1"><part-name>Violin</part-name></score-part>',
        """<part id="P1"><measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <note><pitch><step>C</step><alter>0.5</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>quarter-sharp</accidental></note>
          <note><pitch><step>D</step><alter>-0.5</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>quarter-flat</accidental></note>
          <note><pitch><step>E</step><alter>1.5</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>three-quarters-sharp</accidental></note>
          <note><pitch><step>F</step><alter>-1.5</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>three-quarters-flat</accidental></note>
        </measure></part>""",
    )
    src = tmp_path / "micro.musicxml"
    src.write_text(xml, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)
    out = export_score_to_musicxml(sc, tmp_path / "micro_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    accs = [el.text for el in root.findall(".//accidental")]
    assert accs == ["quarter-sharp", "quarter-flat", "three-quarters-sharp", "three-quarters-flat"]
    alters = [el.text for el in root.findall(".//pitch/alter")]
    assert alters == ["0.5", "-0.5", "1.5", "-1.5"]


def test_segno_coda_and_notations_reexport_parity(tmp_path: Path) -> None:
    xml = _wrap(
        '<score-part id="P1"><part-name>Solo</part-name></score-part>',
        """<part id="P1"><measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <direction placement="above"><direction-type><segno/></direction-type></direction>
          <note>
            <pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
            <notations>
              <articulations><soft-accent/></articulations>
              <technical><fingering>2</fingering></technical>
              <ornaments><trill-mark/><wavy-line type="start" number="1"/><tremolo type="start">3</tremolo></ornaments>
              <glissando type="start" number="1" line-type="wavy">gliss.</glissando>
            </notations>
          </note>
          <note>
            <pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
            <notations>
              <ornaments><wavy-line type="stop" number="1"/><tremolo type="stop">3</tremolo></ornaments>
              <glissando type="stop" number="1"/>
              <slide type="start" number="2" line-type="solid"/>
            </notations>
          </note>
          <direction placement="above"><direction-type><coda/></direction-type></direction>
          <note>
            <pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type>
            <notations><slide type="stop" number="2"/></notations>
          </note>
        </measure></part>""",
    )
    src = tmp_path / "notations.musicxml"
    src.write_text(xml, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)
    out = export_score_to_musicxml(sc, tmp_path / "notations_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))

    assert root.find(".//direction/direction-type/segno") is not None
    assert root.find(".//direction/direction-type/coda") is not None
    assert root.find(".//notations/articulations/soft-accent") is not None
    assert root.findtext(".//notations/technical/fingering") == "2"

    wls = [(el.attrib.get("type"), el.attrib.get("number")) for el in root.findall(".//ornaments/wavy-line")]
    assert wls == [("start", "1"), ("stop", "1")]

    trems = [(el.attrib.get("type"), el.text) for el in root.findall(".//ornaments/tremolo")]
    assert ("start", "3") in trems and ("stop", "3") in trems

    glisses = [(el.attrib.get("type"), el.attrib.get("line-type"), el.text) for el in root.findall(".//notations/glissando")]
    assert glisses == [("start", "wavy", "gliss."), ("stop", None, None)]

    slides = [(el.attrib.get("type"), el.attrib.get("line-type")) for el in root.findall(".//notations/slide")]
    assert slides == [("start", "solid"), ("stop", None)]


def test_stem_beam_and_mid_bar_clef_reexport_parity(tmp_path: Path) -> None:
    xml = _wrap(
        '<score-part id="P1"><part-name>Cello</part-name></score-part>',
        """<part id="P1"><measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>G</sign><line>2</line></clef></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><stem>up</stem><beam number="1">begin</beam></note>
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><stem>up</stem><beam number="1">end</beam></note>
          <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><stem>none</stem></note>
          <attributes><clef><sign>F</sign><line>4</line></clef></attributes>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>1</voice><type>half</type><stem>down</stem></note>
        </measure></part>""",
    )
    src = tmp_path / "stem_beam_clef.musicxml"
    src.write_text(xml, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)
    assert sc.parts[0].measures[0].start_clef == "G-2"
    assert any(c.kind == "clef" and c.value == "F-4" for c in sc.parts[0].measures[0].mid_changes)

    out = export_score_to_musicxml(sc, tmp_path / "stem_beam_clef_out.musicxml")
    txt = out.read_text(encoding="utf-8")
    root = ET.fromstring(txt)

    stems = [el.text for el in root.findall(".//note/stem")]
    assert stems == ["up", "up", "none", "down"]
    beams = [el.text for el in root.findall(".//note/beam")]
    assert beams == ["begin", "end"]

    clefs = [(c.findtext("sign"), c.findtext("line")) for c in root.findall(".//attributes/clef")]
    assert clefs == [("G", "2"), ("F", "4")]

    # Re-parse must preserve mid-bar clef change
    mc._parse_score_cached.cache_clear()
    sc_rt = parse_score(out)
    assert any(c.kind == "clef" and c.value == "F-4" for c in sc_rt.parts[0].measures[0].mid_changes)


def test_pedal_sost_uc_and_change_reexport_parity(tmp_path: Path) -> None:
    xml = _wrap(
        '<score-part id="P1"><part-name>Piano</part-name></score-part>',
        """<part id="P1"><measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>F</sign><line>4</line></clef></attributes>
          <direction placement="below"><direction-type><pedal type="start" line="yes" sign="yes"/></direction-type></direction>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
          <direction placement="below"><direction-type><pedal type="change" line="yes" sign="yes"/></direction-type></direction>
          <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
          <direction placement="below"><direction-type><pedal type="stop" line="yes" sign="yes"/></direction-type></direction>
          <direction placement="below"><direction-type><pedal type="start" sostenuto="yes" line="yes" sign="yes"/></direction-type></direction>
          <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
          <direction placement="below"><direction-type><pedal type="stop" sostenuto="yes" line="yes" sign="yes"/></direction-type></direction>
          <direction placement="below"><direction-type><pedal type="start" soft="yes" line="yes" sign="no"/></direction-type></direction>
          <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
          <direction placement="below"><direction-type><pedal type="stop" soft="yes" line="yes" sign="no"/></direction-type></direction>
        </measure></part>""",
    )
    src = tmp_path / "pedals.musicxml"
    src.write_text(xml, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)
    assert [p.kind for p in sc.parts[0].pedals] == ["sustain", "sustain", "sostenuto", "una-corda"]

    out = export_score_to_musicxml(sc, tmp_path / "pedals_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    ped_els = root.findall(".//direction/direction-type/pedal")
    ped_types = [p.attrib.get("type") for p in ped_els]
    assert "sostenuto" not in ped_types
    assert "una-corda" not in ped_types
    assert ped_types == ["start", "change", "stop", "start", "stop", "start", "stop"]
    assert ped_els[3].attrib.get("sostenuto") == "yes"
    assert ped_els[4].attrib.get("sostenuto") == "yes"
    assert ped_els[5].attrib.get("soft") == "yes"
    assert ped_els[6].attrib.get("soft") == "yes"


def test_part_group_slash_tab_tuning_metronome_lyrics_and_pickup_implicit(tmp_path: Path) -> None:
    xml = _wrap(
        """<part-group type="start" number="1"><group-symbol>brace</group-symbol><group-barline>yes</group-barline></part-group>
           <score-part id="P1"><part-name>Vocal</part-name></score-part>
           <score-part id="P2"><part-name>Guitar TAB</part-name></score-part>
           <part-group type="stop" number="1"/>""",
        """<part id="P1">
          <measure number="0" implicit="yes">
            <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
              <time><beats>4</beats><beat-type>4</beat-type></time>
              <clef><sign>G</sign><line>2</line></clef>
              <measure-style><slash type="start" use-stems="yes"/></measure-style></attributes>
            <direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>92</per-minute></metronome></direction-type></direction>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
              <lyric number="1"><syllabic>begin</syllabic><text>Hal</text></lyric></note>
          </measure>
          <measure number="1">
            <attributes><measure-style><slash type="stop"/></measure-style></attributes>
            <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
              <lyric number="1"><syllabic>middle</syllabic><text>le</text></lyric></note>
            <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
              <lyric number="1"><syllabic>end</syllabic><text>lujah</text><extend type="start"/></lyric></note>
            <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type>
              <lyric number="1"><extend type="stop"/></lyric></note>
          </measure>
        </part>
        <part id="P2">
          <measure number="0" implicit="yes">
            <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
              <time><beats>4</beats><beat-type>4</beat-type></time>
              <clef><sign>TAB</sign><line>4</line></clef>
              <staff-details>
                <staff-lines>4</staff-lines>
                <staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>1</tuning-octave></staff-tuning>
                <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>1</tuning-octave></staff-tuning>
                <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
                <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
              </staff-details>
            </attributes>
            <note><pitch><step>E</step><octave>1</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type>
              <notations><technical><string>4</string><fret>0</fret></technical></notations></note>
          </measure>
          <measure number="1">
            <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
          </measure>
        </part>""",
    )
    src = tmp_path / "full_bundle.musicxml"
    src.write_text(xml, encoding="utf-8")
    mc._parse_score_cached.cache_clear()
    sc = parse_score(src)
    out = export_score_to_musicxml(sc, tmp_path / "full_bundle_out.musicxml")
    root = ET.fromstring(out.read_text(encoding="utf-8"))

    # <part-group> brace
    assert root.findtext(".//part-list/part-group/group-symbol") == "brace"
    assert root.find(".//part-list/part-group[@type='stop']") is not None

    # Pickup implicit="yes"
    p1_m0 = root.find("./part[@id='P1']/measure[1]")
    assert p1_m0 is not None and p1_m0.attrib.get("implicit") == "yes"

    # <measure-style><slash type="start|stop"/>
    slash_types = [el.attrib.get("type") for el in root.findall("./part[@id='P1']//measure-style/slash")]
    assert slash_types == ["start", "stop"]

    # <metronome>
    met_el = root.find("./part[@id='P1']//metronome")
    assert met_el is not None
    assert met_el.findtext("beat-unit") == "quarter"
    assert met_el.find("beat-unit-dot") is not None
    assert met_el.findtext("per-minute") == "92"

    # Full <lyric> syllabic + <extend/>
    lyr_els = root.findall("./part[@id='P1']//note/lyric")
    assert len(lyr_els) == 4
    assert [el.findtext("syllabic") for el in lyr_els[:3]] == ["begin", "middle", "end"]
    assert lyr_els[2].find("extend") is not None and lyr_els[2].find("extend").attrib.get("type") == "start"
    assert lyr_els[3].find("text") is None
    assert lyr_els[3].find("extend") is not None and lyr_els[3].find("extend").attrib.get("type") == "stop"

    # TAB actual <line>4</line> (not hardcoded 5!) and <staff-tuning>
    p2_clef = root.find("./part[@id='P2']//attributes/clef")
    assert p2_clef is not None
    assert p2_clef.findtext("sign") == "TAB"
    assert p2_clef.findtext("line") == "4"
    tunings = [(t.attrib.get("line"), t.findtext("tuning-step"), t.findtext("tuning-octave")) for t in root.findall("./part[@id='P2']//staff-details/staff-tuning")]
    assert tunings == [("1", "E", "1"), ("2", "A", "1"), ("3", "D", "2"), ("4", "G", "2")]


def test_staff_hidden_rest_hidden_clef_none_and_tab7_tab8(tmp_path: Path) -> None:
    # 1. rest_hidden draws zero rest ink vs visible rest, and re-exports print-object="no"
    xml_rest_vis = _wrap(
        '<score-part id="P1"><part-name>P1</part-name></score-part>',
        """<part id="P1"><measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time>
            <clef><sign>none</sign></clef></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
          <note><rest/><duration>8</duration><voice>1</voice><type>half</type></note>
        </measure></part>""",
    )
    xml_rest_hid = xml_rest_vis.replace("<note><rest/>", '<note print-object="no"><rest/>')
    arr_vis = _render_arr(xml_rest_vis, tmp_path, "rest_vis")
    arr_hid = _render_arr(xml_rest_hid, tmp_path, "rest_hid")
    diff_rest = int(np.sum(np.max(np.abs(arr_vis - arr_hid), axis=-1) > 15))
    assert diff_rest > 20, "Hidden rest should differ visually from visible rest"

    sc_hid = parse_score(tmp_path / "rest_hid.musicxml")
    assert sc_hid.parts[0].measures[0].clef == "none"
    assert isinstance(sc_hid.parts[0].measures[0].events[1], RestEvent)
    assert sc_hid.parts[0].measures[0].events[1].hidden is True
    out_hid = export_score_to_musicxml(sc_hid, tmp_path / "rest_hid_out.musicxml")
    r_hid_root = ET.fromstring(out_hid.read_text(encoding="utf-8"))
    assert r_hid_root.findtext(".//clef/sign") == "none"
    rest_note = [n for n in r_hid_root.findall(".//note") if n.find("rest") is not None][0]
    assert rest_note.attrib.get("print-object") == "no"

    # 2. clef-none draws no clef vs G-2 clef
    xml_g2 = xml_rest_hid.replace("<clef><sign>none</sign></clef>", "<clef><sign>G</sign><line>2</line></clef>")
    arr_g2 = _render_arr(xml_g2, tmp_path, "clef_g2")
    assert int(np.sum(np.max(np.abs(arr_g2 - arr_hid), axis=-1) > 15)) > 40

    # 3. staff_hidden (<staff-details print-object="no"/>) hides staff lines on measure 2
    xml_cut_vis = _wrap(
        '<score-part id="P1"><part-name>P1</part-name></score-part>',
        """<part id="P1">
          <measure number="1">
            <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
              <time><beats>4</beats><beat-type>4</beat-type></time>
              <clef><sign>G</sign><line>2</line></clef></attributes>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
          </measure>
          <measure number="2">
            <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
          </measure>
        </part>""",
    )
    xml_cut_hid = xml_cut_vis.replace(
        '<measure number="2">',
        '<measure number="2"><attributes><staff-details print-object="no"/></attributes>',
    )
    arr_cut_vis = _render_arr(xml_cut_vis, tmp_path, "cut_vis")
    arr_cut_hid = _render_arr(xml_cut_hid, tmp_path, "cut_hid")
    assert int(np.sum(np.max(np.abs(arr_cut_vis - arr_cut_hid), axis=-1) > 15)) > 100
    sc_cut = parse_score(tmp_path / "cut_hid.musicxml")
    assert sc_cut.parts[0].measures[1].staff_hidden is True
    out_cut = export_score_to_musicxml(sc_cut, tmp_path / "cut_hid_out.musicxml")
    assert ET.fromstring(out_cut.read_text(encoding="utf-8")).find(".//measure[2]//staff-details[@print-object='no']") is not None

    # 4. 7-line and 8-line TAB (staff_lines <= 8)
    for n_lines in (7, 8):
        xml_tab = _wrap(
            '<score-part id="P1"><part-name>Extended TAB</part-name></score-part>',
            f"""<part id="P1"><measure number="1">
              <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
                <time><beats>4</beats><beat-type>4</beat-type></time>
                <clef><sign>TAB</sign><line>{n_lines}</line></clef>
                <staff-details><staff-lines>{n_lines}</staff-lines></staff-details></attributes>
              <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type>
                <notations><technical><string>{n_lines}</string><fret>3</fret></technical></notations></note>
            </measure></part>""",
        )
        arr_t = _render_arr(xml_tab, tmp_path, f"tab_{n_lines}", page_h=500)
        assert arr_t.shape[0] == 500
        sc_t = parse_score(tmp_path / f"tab_{n_lines}.musicxml")
        assert sc_t.parts[0].staff_lines == n_lines
        assert sc_t.parts[0].measures[0].clef == f"T-{n_lines}"
        out_t = export_score_to_musicxml(sc_t, tmp_path / f"tab_{n_lines}_out.musicxml")
        rt_root = ET.fromstring(out_t.read_text(encoding="utf-8"))
        assert rt_root.findtext(".//staff-details/staff-lines") == str(n_lines)
        assert rt_root.findtext(".//clef/line") == str(n_lines)


def test_rehearsal_diamond_bracket_and_collision_lifts(tmp_path: Path) -> None:
    style = get_style("baroque_quill_neat")
    ink = (0.08, 0.08, 0.08)

    def _draw_enc(enc: str, seed_i: int = 11, harm_xs=None) -> np.ndarray:
        c = StrokeCanvas(width=220, height=220, bg_rgb=(1.0, 1.0, 1.0))
        _draw_rehearsal_mark(
            c,
            stroke_engine,
            "A",
            enc,
            100.0,
            140.0,
            14.0,
            ink,
            style,
            np.random.default_rng(seed_i),
            above_harm_xs=harm_xs,
        )
        return c.buf.copy()

    buf_none = _draw_enc("none")
    buf_rect = _draw_enc("rectangle")
    buf_diam = _draw_enc("diamond")
    buf_brac = _draw_enc("bracket")

    assert int(np.sum(np.max(np.abs(buf_diam - buf_none), axis=-1) > 0.05)) > 30
    assert int(np.sum(np.max(np.abs(buf_brac - buf_none), axis=-1) > 0.05)) > 30
    assert int(np.sum(np.max(np.abs(buf_diam - buf_rect), axis=-1) > 0.05)) > 30
    assert int(np.sum(np.max(np.abs(buf_brac - buf_rect), axis=-1) > 0.05)) > 30

    # Collision lift with above_harm_xs at x=100.0 moves ink significantly higher (smaller y)
    buf_lifted = _draw_enc("rectangle", harm_xs=[100.0])
    ys_unlift = np.where(np.min(buf_rect, axis=-1) < 0.85)[0]
    ys_lifted = np.where(np.min(buf_lifted, axis=-1) < 0.85)[0]
    assert ys_lifted.mean() < ys_unlift.mean() - 12.0

    # End-to-end 4-bar score with beat-0 chord + rehearsal mark, plus dynamic + hairpin collision lift
    m0 = MeasureData(
        number=1,
        events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0)],
        harmonies=[HarmonyEvent(beat_offset=0.0, text="Cmaj7", root_step="C", kind="major-seventh")],
        rehearsals=[RehearsalEvent(beat_offset=0.0, text="A", enclosure="diamond")],
        dynamics=[DynamicEvent(beat_offset=0.0, text="p", placement="below")],
    )
    m_rest = [
        MeasureData(
            number=k + 2,
            events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0)],
        )
        for k in range(3)
    ]
    sc_base = ParsedScore(
        title="Collision Test",
        source_path="mem.musicxml",
        parts=[
            PartData(
                name="Piano",
                staff_index=0,
                measures=[m0] + m_rest,
                hairpins=[HairpinSpan(kind="crescendo", start_measure=0, start_beat=0.0, end_measure=3, end_beat=4.0)],
            )
        ],
    )
    arr_with_dyn = _render_parsed_arr(sc_base, tmp_path, "hp_with_dyn")

    # Compare hairpin y-band with vs without dynamic at beat 0 (hairpin must shift lower when dynamic is present)
    sc_no_dyn = ParsedScore(
        title="Collision Test",
        source_path="mem.musicxml",
        parts=[
            PartData(
                name="Piano",
                staff_index=0,
                measures=[
                    MeasureData(
                        number=1,
                        events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0)],
                        harmonies=[HarmonyEvent(beat_offset=0.0, text="Cmaj7", root_step="C", kind="major-seventh")],
                        rehearsals=[RehearsalEvent(beat_offset=0.0, text="A", enclosure="diamond")],
                    )
                ]
                + m_rest,
                hairpins=[HairpinSpan(kind="crescendo", start_measure=0, start_beat=0.0, end_measure=3, end_beat=4.0)],
            )
        ],
    )
    arr_no_dyn = _render_parsed_arr(sc_no_dyn, tmp_path, "hp_no_dyn")
    # Look at right half of the 4-bar system (measures 2..4 where no dynamic ink exists):
    # hairpin ink with dynamic must sit lower (larger y) than without dynamic!
    w_mid = arr_with_dyn.shape[1] // 2
    y_below_staff = 150
    only_with = (np.min(arr_with_dyn[y_below_staff:, w_mid:, :], axis=-1) < 200) & (np.min(arr_no_dyn[y_below_staff:, w_mid:, :], axis=-1) >= 200)
    only_no = (np.min(arr_no_dyn[y_below_staff:, w_mid:, :], axis=-1) < 200) & (np.min(arr_with_dyn[y_below_staff:, w_mid:, :], axis=-1) >= 200)
    ys_with = np.where(only_with)[0]
    ys_no = np.where(only_no)[0]
    assert ys_with.size > 20 and ys_no.size > 20
    assert ys_with.mean() > ys_no.mean() + 8.0
