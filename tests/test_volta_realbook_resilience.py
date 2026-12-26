"""Tests for Real Book volta stub rendering, chord-under-volta skyline layout, and MusicXML export resilience."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import expressive_glyphs, modern_presets, musescore_compat, renderer, styles
from hw_score_sim.musescore_compat import export_score_to_musicxml, parse_score
from hw_score_sim.renderer import render_score_handwritten


def _autumn_leaves_volta_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtd/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>Autumn Leaves</work-title></work>
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>C</root-step></root><kind text="maj7">major-seventh</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="m7b5">half-diminished</kind></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration><tie type="start"/><voice>1</voice><type>whole</type><notations><tied type="start"/></notations></note>
    </measure>
    <measure number="3">
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <harmony><root><root-step>B</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/><voice>1</voice><type>quarter</type><notations><tied type="stop"/></notations></note>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
      <note><pitch><step>D</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
    </measure>
    <measure number="4">
      <harmony><root><root-step>E</root-step></root><kind text="m">minor</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="5">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <harmony><root><root-step>B</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <barline location="right"><ending number="2" type="discontinue"/></barline>
    </measure>
    <measure number="6">
      <harmony><root><root-step>E</root-step></root><kind text="m">minor</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _boxes_overlap(a: dict, b: dict) -> bool:
    return (
        float(a["x0"]) < float(b["x1"])
        and float(a["x1"]) > float(b["x0"])
        and float(a["y0"]) < float(b["y1"])
        and float(a["y1"]) > float(b["y0"])
    )


def test_realbook_stub_volta_and_chord_nested_layout(tmp_path: Path) -> None:
    """Real Book stub voltas render short open-right brackets with chord symbols tucked cleanly underneath."""
    xml_path = tmp_path / "autumn_volta.musicxml"
    xml_path.write_text(_autumn_leaves_volta_xml(), encoding="utf-8")

    st = modern_presets.get_jazz_leadsheet_preset(seed=11, jitter=False)
    st["volta_archetype"] = "classic_open_right"
    st["volta_hook_style"] = "vertical_realbook"
    st["volta_stub_prob"] = 1.0
    st["volta_open_right_prob"] = 1.0
    st["chord_shorthand_dialect"] = "realbook_minus"

    out_png = tmp_path / "realbook_stub.png"
    gt = render_score_handwritten(
        score_path=xml_path,
        style_name=st,
        out_png=out_png,
        seed=11,
        page_w=1600,
        page_h=1100,
        clean_paper=True,
    )
    assert out_png.exists()

    volta_boxes = [b for b in gt.get("prose_boxes", []) if b.get("class_name") == "volta_label"]
    chord_boxes = [b for b in gt.get("prose_boxes", []) if b.get("class_name") == "chord_symbol"]
    assert {b["text"] for b in volta_boxes} == {"1.", "2."}

    # Neither volta label overlaps any chord symbol
    for vb in volta_boxes:
        for cb in chord_boxes:
            assert not _boxes_overlap(vb, cb), f"Volta label {vb} overlapped chord {cb}"

    # Check that B7 sits directly beneath/right of 1. and 2. inside the volta bracket
    img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
    for vb in volta_boxes:
        m_idx = int(vb["measure_idx"])
        chords_m = [cb for cb in chord_boxes if int(cb.get("measure_idx", -1)) == m_idx]
        assert len(chords_m) == 1
        cb = chords_m[0]
        assert cb["text"] == "B7"
        assert float(cb["x0"]) > float(vb["x1"]) - 1.0
        # Tight vertical alignment: chord sits alongside/below the volta label, not miles below
        sp = float(gt["systems"][int(vb["sys_idx"])]["staves"][0]["sp"])
        assert abs(float(cb["y0"]) - float(vb["y0"])) < 2.2 * sp

        # Roof stroke pixels must appear directly above B7
        cx_mid = int(round(0.5 * (float(cb["x0"]) + float(cb["x1"]))))
        y_scan0 = max(0, int(round(float(vb["y0"]) - 1.4 * sp)))
        y_scan1 = max(y_scan0 + 1, int(round(float(cb["y0"]) - 1.0)))
        col_min = float(img[y_scan0:y_scan1, max(0, cx_mid - 2):cx_mid + 3].min())
        assert col_min < 0.70, f"Expected volta roof stroke directly above chord B7 in measure {m_idx}"

    # Bar 4 (2nd bar of 1. ending) must NOT draw a volta roof above its chord when stub mode is active
    sys0 = gt["systems"][0]
    if len(sys0.get("bar_bounds", [])) >= 4:
        m4_ch = [cb for cb in chord_boxes if int(cb.get("measure_idx", -1)) == 3]
        if m4_ch:
            cb4 = m4_ch[0]
            sp = float(sys0["staves"][0]["sp"])
            cx4 = int(round(0.5 * (float(cb4["x0"]) + float(cb4["x1"]))))
            ya = max(0, int(round(float(cb4["y0"]) - 1.6 * sp)))
            yb = max(ya + 1, int(round(float(cb4["y0"]) - 0.35 * sp)))
            assert float(img[ya:yb, max(0, cx4 - 2):cx4 + 3].min()) > 0.90, "Stub volta bled onto 2nd bar of ending"


def test_full_multibar_closed_box_diversity_still_works(tmp_path: Path) -> None:
    """Setting volta_stub_prob=0 and closed_box_both_hooks draws full multi-bar bracket with right hook."""
    xml_path = tmp_path / "full_volta.musicxml"
    xml_path.write_text(_autumn_leaves_volta_xml(), encoding="utf-8")

    st = modern_presets.get_jazz_leadsheet_preset(seed=5, jitter=False)
    st["volta_archetype"] = "closed_box_both_hooks"
    st["volta_hook_style"] = "classic"
    st["volta_stub_prob"] = 0.0
    st["volta_open_right_prob"] = 0.0

    out_png = tmp_path / "full_volta.png"
    gt = render_score_handwritten(
        score_path=xml_path,
        style_name=st,
        out_png=out_png,
        seed=5,
        page_w=1600,
        page_h=1100,
        clean_paper=True,
    )
    img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
    sys0 = gt["systems"][0]
    m4_ch = [cb for cb in gt["prose_boxes"] if cb.get("class_name") == "chord_symbol" and int(cb.get("measure_idx", -1)) == 3]
    assert m4_ch
    sp = float(sys0["staves"][0]["sp"])
    vb1 = [b for b in gt["prose_boxes"] if b.get("class_name") == "volta_label" and b["text"] == "1."][0]
    # Full multi-bar roof must extend across measure 4 above E-
    cx4 = int(round(0.5 * (float(m4_ch[0]["x0"]) + float(m4_ch[0]["x1"]))))
    ya = max(0, int(round(float(vb1["y0"]) - 1.2 * sp)))
    yb = max(ya + 1, int(round(float(m4_ch[0]["y0"]) - 1.0)))
    assert float(img[ya:yb, max(0, cx4 - 3):cx4 + 4].min()) < 0.70


def test_volta_at_system_start_clears_clef_and_keysig(tmp_path: Path) -> None:
    """When a volta begins at bar 0 of a new system, the bracket & numeral start past the clef/key sig."""
    bars = []
    for m in range(1, 9):
        attr = (
            "<attributes><divisions>4</divisions><key><fifths>3</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        bl_l = '<barline location="left"><ending number="2" type="start">2.</ending></barline>' if m == 5 else ""
        bl_r = '<barline location="right"><ending number="2" type="discontinue"/></barline>' if m == 5 else ""
        bars.append(
            f'<measure number="{m}">{attr}{bl_l}'
            '<harmony><root><root-step>B</root-step></root><kind text="7">dominant</kind></harmony>'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>'
            f"{bl_r}</measure>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(bars)}</part></score-partwise>'
    )
    p = tmp_path / "sys_start_volta.musicxml"
    p.write_text(xml, encoding="utf-8")

    st = modern_presets.get_jazz_leadsheet_preset(seed=19, jitter=True)
    gt = render_score_handwritten(
        p, st, tmp_path / "sys_start_volta.png", seed=19, page_w=1100, page_h=1200, clean_paper=True
    )
    v2 = [b for b in gt.get("prose_boxes", []) if b.get("class_name") == "volta_label" and b["text"] == "2."]
    assert len(v2) == 1
    sys_idx = int(v2[0]["sys_idx"])
    sys_info = gt["systems"][sys_idx]
    sp = float(sys_info["staves"][0]["sp"])
    if int(v2[0]["measure_idx"]) == int(sys_info["measure_start"]):
        # Must sit clearly right of the system clef + 3-sharp key signature
        assert float(v2[0]["x0"]) > float(sys_info["x_left"]) + 3.0 * sp


def test_musicxml_unclosed_ending_and_mscx_endhooktype(tmp_path: Path) -> None:
    """Unclosed <ending type='start'> clamps to start_measure; MSCX endHookType=0 preserves closed_right=False."""
    # 1. Unclosed MusicXML 2nd ending must NOT stretch across measures 2, 3, 4
    xml_unclosed = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    p_xml = tmp_path / "unclosed_v2.musicxml"
    p_xml.write_text(xml_unclosed, encoding="utf-8")
    sc = parse_score(p_xml)
    ms = sc.parts[0].measures
    assert ms[1].volta is not None
    assert ms[1].volta.start_measure == 1 and ms[1].volta.end_measure == 1
    assert ms[1].volta.closed_right is False
    assert ms[2].volta is None
    assert ms[3].volta is None

    out_xml = export_score_to_musicxml(sc, tmp_path / "unclosed_out.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    endings = [(e.attrib.get("number"), e.attrib.get("type")) for e in root.findall(".//barline/ending")]
    assert endings == [("1", "start"), ("1", "stop"), ("2", "start"), ("2", "discontinue")]

    # 2. MSCX Volta with endHookType=0 parses closed_right=False
    mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="3.02">
  <Score>
    <Part><Staff id="1"><StaffType group="pitched"/></Staff></Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Clef><concertClefType>G</concertClefType></Clef>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Spanner type="Volta">
            <Volta><endHookType>0</endHookType><beginText>2.</beginText><endings>2</endings></Volta>
            <next><location><measures>1</measures></location></next>
          </Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>72</pitch></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Volta"><prev><location><measures>-1</measures></location></prev></Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>74</pitch></Note></Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"""
    p_mscx = tmp_path / "open_volta.mscx"
    p_mscx.write_text(mscx, encoding="utf-8")
    sc_m = parse_score(p_mscx)
    assert sc_m.parts[0].measures[0].volta is not None
    assert sc_m.parts[0].measures[0].volta.closed_right is False
    assert sc_m.parts[0].measures[0].volta.text == "2."


def test_jazz_volta_diversity_defaults_and_presets() -> None:
    """Jazz presets and sample_random_scribe expose rich Real Book volta stub & hook diversity."""
    base = modern_presets.get_jazz_leadsheet_preset()
    styles.validate_style(base)
    assert base["volta_stub_prob"] >= 0.70
    assert base["volta_open_right_prob"] >= 0.80
    assert base["volta_hook_style"] == "vertical_realbook"

    hooks_seen = set()
    archs_seen = set()
    for s in range(30):
        st = modern_presets.get_jazz_leadsheet_preset(seed=300 + s, jitter=True)
        styles.validate_style(st)
        assert st["volta_stub_prob"] >= 0.65
        assert st["volta_open_right_prob"] >= 0.70
        hooks_seen.add(st["volta_hook_style"])
        archs_seen.add(st["volta_archetype"])
    assert {"vertical_realbook", "angled"} <= hooks_seen
    assert len(archs_seen) >= 2

    # sample_random_scribe with jazz base_style preserves high Real Book stub rate
    rng = np.random.default_rng(77)
    st_rand = styles.sample_random_scribe(rng, base_style="modern_jazz_lead_sheet")
    styles.validate_style(st_rand)
    assert st_rand["volta_stub_prob"] >= 0.50
    assert st_rand["volta_hook_style"] in expressive_glyphs.VOLTA_HOOK_STYLES


@pytest.mark.parametrize(
    "ending_num,ending_label,chord_text,hook_style",
    [
        ("1", "1.", "B7", "vertical_realbook"),
        ("2", "2.", "F#-7b5", "angled"),
        ("1, 2", "1, 2", "Cmaj7", "classic"),
    ],
)
def test_realbook_stub_volta_chord_nesting_parameterized(
    tmp_path: Path,
    ending_num: str,
    ending_label: str,
    chord_text: str,
    hook_style: str,
) -> None:
    """Open-right stub voltas nest chord symbols cleanly underneath across labels and hook styles."""
    root_step = chord_text[0]
    root_alt = "1" if "#" in chord_text[:2] else "0"
    kind_map = {"B7": "dominant", "F#-7b5": "half-diminished", "Cmaj7": "major-seventh"}
    kind = kind_map[chord_text]
    kind_attr = {"B7": "7", "F#-7b5": "m7b5", "Cmaj7": "maj7"}[chord_text]
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="{ending_num}" type="start">{ending_label}</ending></barline>
      <harmony><root><root-step>{root_step}</root-step><root-alter>{root_alt}</root-alter></root><kind text="{kind_attr}">{kind}</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><ending number="{ending_num}" type="discontinue"/></barline>
    </measure>
  </part>
</score-partwise>
"""
    xp = tmp_path / "stub_param.musicxml"
    xp.write_text(xml, encoding="utf-8")
    st = modern_presets.get_jazz_leadsheet_preset(seed=13, jitter=False)
    st["volta_archetype"] = "classic_open_right"
    st["volta_hook_style"] = hook_style
    st["volta_stub_prob"] = 1.0
    st["volta_open_right_prob"] = 1.0
    st["chord_shorthand_dialect"] = "realbook_minus"

    out_png = tmp_path / "stub_param.png"
    gt = render_score_handwritten(xp, st, out_png, seed=13, page_w=1300, page_h=800, clean_paper=True)
    vbs = [b for b in gt.get("prose_boxes", []) if b.get("class_name") == "volta_label"]
    cbs = [b for b in gt.get("prose_boxes", []) if b.get("class_name") == "chord_symbol"]
    assert len(vbs) == 1 and vbs[0]["text"] == ending_label
    assert len(cbs) == 1 and cbs[0]["text"] == chord_text
    assert not _boxes_overlap(vbs[0], cbs[0])

    img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
    sp = float(gt["systems"][int(vbs[0]["sys_idx"])]["staves"][0]["sp"])
    cx_mid = int(round(0.5 * (float(cbs[0]["x0"]) + float(cbs[0]["x1"]))))
    y0 = max(0, int(round(float(vbs[0]["y0"]) - 1.5 * sp)))
    y1 = max(y0 + 1, int(round(float(cbs[0]["y0"]) - 1.0)))
    assert float(img[y0:y1, max(0, cx_mid - 2):cx_mid + 3].min()) < 0.70
