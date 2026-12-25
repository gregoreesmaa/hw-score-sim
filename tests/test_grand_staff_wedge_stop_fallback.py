"""Tests for Tribunal-5A: cross-staff <wedge type="stop"> fallback on 2-staff grand-staff piano."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim.musescore_compat import parse_score
from hw_score_sim.renderer import render_score_handwritten


def _grand_staff_piano_xml(*, include_wedge: bool = True, wedge_kind: str = "crescendo", wedge_num: str | None = None) -> str:
    num_attr = f' number="{wedge_num}"' if wedge_num is not None else ""
    wedge_start = (
        f"""
      <direction placement="below">
        <direction-type>
          <wedge type="{wedge_kind}"{num_attr}/>
        </direction-type>
        <staff>2</staff>
      </direction>"""
        if include_wedge
        else ""
    )
    # Intentionally omit <staff> on <wedge type="stop"> so MusicXML defaults d_staff to 1
    wedge_stop = (
        f"""
      <direction placement="below">
        <direction-type>
          <wedge type="stop"{num_attr}/>
        </direction-type>
      </direction>"""
        if include_wedge
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1">
      <part-name>Piano</part-name>
    </score-part>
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
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>whole</type>
        <staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>{wedge_start}
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>2</duration>
        <voice>5</voice>
        <type>half</type>
        <staff>2</staff>
      </note>
      <note>
        <pitch><step>G</step><octave>3</octave></pitch>
        <duration>2</duration>
        <voice>5</voice>
        <type>half</type>
        <staff>2</staff>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>whole</type>
        <staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>E</step><octave>3</octave></pitch>
        <duration>2</duration>
        <voice>5</voice>
        <type>half</type>
        <staff>2</staff>
      </note>{wedge_stop}
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>2</duration>
        <voice>5</voice>
        <type>half</type>
        <staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def test_staff2_wedge_closed_by_staff_omitted_stop_parses_and_renders(tmp_path: Path) -> None:
    xml_with = tmp_path / "piano_wedge.musicxml"
    xml_without = tmp_path / "piano_no_wedge.musicxml"
    xml_with.write_text(_grand_staff_piano_xml(include_wedge=True, wedge_kind="crescendo"), encoding="utf-8")
    xml_without.write_text(_grand_staff_piano_xml(include_wedge=False), encoding="utf-8")

    score_with = parse_score(xml_with)
    assert len(score_with.parts) == 2
    assert len(score_with.parts[0].hairpins) == 0
    assert len(score_with.parts[1].hairpins) == 1
    hp = score_with.parts[1].hairpins[0]
    assert hp.kind == "crescendo"
    assert hp.start_measure == 0
    assert hp.start_beat == 0.0
    assert hp.end_measure == 1
    assert hp.end_beat == 2.0

    # Render both scores with identical seed and verify the hairpin actually draws ink on the PNG
    score_without = parse_score(xml_without)
    png_with = tmp_path / "with_wedge.png"
    png_without = tmp_path / "without_wedge.png"
    render_score_handwritten(
        score_with,
        "baroque_quill_neat",
        png_with,
        seed=42,
        page_w=1650,
        page_h=1200,
        clean_paper=True,
    )
    render_score_handwritten(
        score_without,
        "baroque_quill_neat",
        png_without,
        seed=42,
        page_w=1650,
        page_h=1200,
        clean_paper=True,
    )

    arr_with = np.asarray(Image.open(png_with).convert("L"), dtype=np.int16)
    arr_without = np.asarray(Image.open(png_without).convert("L"), dtype=np.int16)
    diff_pixels = int(np.sum(np.abs(arr_with - arr_without) > 20))
    assert diff_pixels > 100, f"Expected rendered hairpin ink pixels, got only {diff_pixels} differing pixels"


def test_staff2_diminuendo_numbered_wedge_stop_fallback(tmp_path: Path) -> None:
    xml_path = tmp_path / "piano_dim_num2.musicxml"
    xml_path.write_text(
        _grand_staff_piano_xml(include_wedge=True, wedge_kind="diminuendo", wedge_num="2"),
        encoding="utf-8",
    )
    score = parse_score(xml_path)
    assert len(score.parts[0].hairpins) == 0
    assert len(score.parts[1].hairpins) == 1
    assert score.parts[1].hairpins[0].kind == "diminuendo"


def test_exact_staff_match_takes_priority_over_cross_staff_fallback(tmp_path: Path) -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type><wedge type="crescendo" number="1"/></direction-type>
        <staff>1</staff>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <direction placement="below">
        <direction-type><wedge type="stop" number="1"/></direction-type>
        <staff>1</staff>
      </direction>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <direction placement="below">
        <direction-type><wedge type="diminuendo" number="1"/></direction-type>
        <staff>2</staff>
      </direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>4</duration><voice>5</voice><type>whole</type><staff>2</staff>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>G</step><octave>2</octave></pitch>
        <duration>2</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
      <direction placement="below">
        <direction-type><wedge type="stop" number="1"/></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>2</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "piano_both_staves.musicxml"
    xml_path.write_text(xml_text, encoding="utf-8")
    score = parse_score(xml_path)
    assert len(score.parts[0].hairpins) == 1
    assert score.parts[0].hairpins[0].kind == "crescendo"
    assert score.parts[0].hairpins[0].end_measure == 0
    assert score.parts[0].hairpins[0].end_beat == 2.0

    assert len(score.parts[1].hairpins) == 1
    assert score.parts[1].hairpins[0].kind == "diminuendo"
    assert score.parts[1].hairpins[0].end_measure == 1
    assert score.parts[1].hairpins[0].end_beat == 2.0


def _grand_staff_piano_ottava_xml(
    *,
    oct_type: str = "up",
    oct_size: int = 8,
    oct_num: str | None = None,
) -> str:
    num_attr = f' number="{oct_num}"' if oct_num is not None else ""
    placement = "above" if oct_type == "down" else "below"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1">
      <part-name>Piano</part-name>
    </score-part>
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
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>whole</type>
        <staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <direction placement="{placement}">
        <direction-type>
          <octave-shift type="{oct_type}" size="{oct_size}"{num_attr}/>
        </direction-type>
        <staff>2</staff>
      </direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>4</duration>
        <voice>5</voice>
        <type>whole</type>
        <staff>2</staff>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration>
        <voice>1</voice>
        <type>whole</type>
        <staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>E</step><octave>3</octave></pitch>
        <duration>2</duration>
        <voice>5</voice>
        <type>half</type>
        <staff>2</staff>
      </note>
      <direction placement="{placement}">
        <direction-type>
          <octave-shift type="stop" size="{oct_size}"{num_attr}/>
        </direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>2</duration>
        <voice>5</voice>
        <type>half</type>
        <staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def test_staff2_ottava_closed_by_staff_omitted_stop_fallback(tmp_path: Path) -> None:
    xml_path = tmp_path / "piano_ottava.musicxml"
    xml_path.write_text(_grand_staff_piano_ottava_xml(oct_type="up", oct_size=8), encoding="utf-8")

    score = parse_score(xml_path)
    assert len(score.parts) == 2
    assert len(score.parts[0].ottavas) == 0
    assert len(score.parts[1].ottavas) == 1
    ott = score.parts[1].ottavas[0]
    assert ott.kind == "up"
    assert ott.size == 8
    assert ott.start_measure == 0
    assert ott.start_beat == 0.0
    assert ott.end_measure == 1
    assert ott.end_beat == 2.0


def test_staff2_numbered_ottava_stop_fallback(tmp_path: Path) -> None:
    xml_path = tmp_path / "piano_ottava_num2.musicxml"
    xml_path.write_text(
        _grand_staff_piano_ottava_xml(oct_type="down", oct_size=15, oct_num="2"),
        encoding="utf-8",
    )
    score = parse_score(xml_path)
    assert len(score.parts[0].ottavas) == 0
    assert len(score.parts[1].ottavas) == 1
    assert score.parts[1].ottavas[0].kind == "down"
    assert score.parts[1].ottavas[0].size == 15


def test_exact_staff_match_takes_priority_for_ottava_stop(tmp_path: Path) -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><octave-shift type="down" size="8" number="1"/></direction-type>
        <staff>1</staff>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <direction placement="above">
        <direction-type><octave-shift type="stop" size="8" number="1"/></direction-type>
        <staff>1</staff>
      </direction>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <direction placement="below">
        <direction-type><octave-shift type="up" size="8" number="1"/></direction-type>
        <staff>2</staff>
      </direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>4</duration><voice>5</voice><type>whole</type><staff>2</staff>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>G</step><octave>2</octave></pitch>
        <duration>2</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
      <direction placement="below">
        <direction-type><octave-shift type="stop" size="8" number="1"/></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>2</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "piano_both_staves_ottava.musicxml"
    xml_path.write_text(xml_text, encoding="utf-8")
    score = parse_score(xml_path)
    assert len(score.parts[0].ottavas) == 1
    assert score.parts[0].ottavas[0].kind == "down"
    assert score.parts[0].ottavas[0].end_measure == 0
    assert score.parts[0].ottavas[0].end_beat == 2.0

    assert len(score.parts[1].ottavas) == 1
    assert score.parts[1].ottavas[0].kind == "up"
    assert score.parts[1].ottavas[0].end_measure == 1
    assert score.parts[1].ottavas[0].end_beat == 2.0
