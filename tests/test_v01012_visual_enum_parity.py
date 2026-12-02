"""Regression tests for v0.10.12 visual <-> MusicXML/MSCX parity fixes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from hw_score_sim import expressive_glyphs, renderer, structural_glyphs, styles
from hw_score_sim.musescore_compat import (
    export_score_to_musicxml,
    parse_score,
)
from hw_score_sim.stroke_engine import StrokeCanvas, draw_calligraphic_polyline


INK_DARK = (0.08, 0.08, 0.10)
BASE_STYLE = {
    "nib_angle_deg": 35.0,
    "nib_ratio": 2.4,
    "wobble_px": 0.25,
    "tremor_px": 0.05,
    "slant_deg": 4.0,
    "ink_rgb": INK_DARK,
}


def _blank_canvas(w: int = 240, h: int = 240) -> StrokeCanvas:
    return StrokeCanvas(w, h, (1.0, 1.0, 1.0))


def _ink_mask(canvas: StrokeCanvas) -> np.ndarray:
    img = canvas.to_uint8()
    return np.any(img < 245, axis=2)


def _ink_count(canvas: StrokeCanvas) -> int:
    return int(_ink_mask(canvas).sum())


def _ink_centroid_y(canvas: StrokeCanvas) -> float:
    mask = _ink_mask(canvas)
    ys = np.nonzero(mask)[0]
    assert len(ys) > 0, "Expected non-zero ink pixels on canvas"
    return float(ys.mean())


# ---------------------------------------------------------------------------
# 1. CRITICAL 2.3: Non-standard clef vertical positioning (C-1, C-2, C-4, F-3)
# ---------------------------------------------------------------------------


def test_clef_line_vertical_positioning() -> None:
    sp = 16.0
    yc = 120.0
    centroids: dict[str, float] = {}
    for clef_kind in ("C-1", "C-2", "C-3", "C-4", "F-3", "F-4"):
        c = _blank_canvas(240, 260)
        rng = np.random.default_rng(42)
        structural_glyphs.draw_clef_variant(
            c, 120.0, yc, sp, clef_kind, "classic_engraved", BASE_STYLE, rng, color_rgb=INK_DARK
        )
        centroids[clef_kind] = _ink_centroid_y(c)

    # Higher staff line -> smaller y (higher on page). Each line step is ~1.0 * sp.
    assert abs((centroids["C-3"] - centroids["C-4"]) - sp) < 3.0
    assert abs((centroids["C-2"] - centroids["C-3"]) - sp) < 3.0
    assert abs((centroids["C-1"] - centroids["C-3"]) - 2.0 * sp) < 3.5
    assert abs((centroids["F-3"] - centroids["F-4"]) - sp) < 3.0


# ---------------------------------------------------------------------------
# 2. CRITICAL 2.1: Ottava brackets (8va / 8vb / 15ma / 15mb) rendered
# ---------------------------------------------------------------------------


def _make_ottava_musicxml(with_ottava: bool) -> str:
    ottava_start = (
        '<direction placement="above"><direction-type>'
        '<octave-shift type="down" size="8" number="1"/>'
        "</direction-type></direction>"
        if with_ottava
        else ""
    )
    ottava_stop = (
        '<direction placement="above"><direction-type>'
        '<octave-shift type="stop" size="8" number="1"/>'
        "</direction-type></direction>"
        if with_ottava
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      {ottava_start}
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
      {ottava_stop}
    </measure>
  </part>
</score-partwise>"""


def test_ottava_brackets_render_pixels(tmp_path: Path) -> None:
    xml_no = tmp_path / "no_ottava.musicxml"
    xml_yes = tmp_path / "with_ottava.musicxml"
    xml_no.write_text(_make_ottava_musicxml(False), encoding="utf-8")
    xml_yes.write_text(_make_ottava_musicxml(True), encoding="utf-8")

    png_no = tmp_path / "no_ottava.png"
    png_yes = tmp_path / "with_ottava.png"

    renderer.render_score_handwritten(xml_no, "romantic_copyist_oblong", png_no, seed=7, clean_paper=True)
    renderer.render_score_handwritten(xml_yes, "romantic_copyist_oblong", png_yes, seed=7, clean_paper=True)

    from PIL import Image

    arr_no = np.asarray(Image.open(png_no).convert("RGB"))
    arr_yes = np.asarray(Image.open(png_yes).convert("RGB"))
    diff_px = int(np.any(np.abs(arr_yes.astype(int) - arr_no.astype(int)) > 15, axis=2).sum())
    assert diff_px > 120, f"Expected ottava 8va text + dashed bracket + hook to draw pixels, got diff_px={diff_px}"


# ---------------------------------------------------------------------------
# 3. CRITICAL 2.2: Missing articulations & arpeggiate wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "art",
    [
        "detached-legato",
        "up-bow",
        "down-bow",
        "inverted_turn",
        "tremolo",
        "tremolo-1",
        "tremolo-2",
        "tremolo-3",
        "tremolo-4",
    ],
)
def test_articulation_variants_draw_pixels(art: str) -> None:
    c = _blank_canvas(160, 160)
    rng = np.random.default_rng(123)
    expressive_glyphs.draw_articulation_variant(
        c, art, 80.0, 80.0, True, 16.0, INK_DARK, BASE_STYLE, rng, archetype="classic_engraved"
    )
    assert _ink_count(c) > 25, f"Expected articulation '{art}' to draw visible ink"


def test_tremolo_slash_count_scales_ink() -> None:
    counts = {}
    for k in (1, 3):
        c = _blank_canvas(160, 160)
        rng = np.random.default_rng(55)
        expressive_glyphs.draw_articulation_variant(
            c, f"tremolo-{k}", 80.0, 80.0, True, 16.0, INK_DARK, BASE_STYLE, rng, archetype="classic_engraved"
        )
        counts[k] = _ink_count(c)
    assert counts[3] > counts[1] * 2.0


def test_arpeggiate_chord_renders_pixels(tmp_path: Path) -> None:
    def _chord_xml(with_arp: bool) -> str:
        arp_tag = "<notations><arpeggiate/></notations>" if with_arp else ""
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration><type>whole</type>
        {arp_tag}
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>4</duration><type>whole</type>
      </note>
      <note>
        <chord/>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>"""

    p_no = tmp_path / "no_arp.musicxml"
    p_yes = tmp_path / "with_arp.musicxml"
    p_no.write_text(_chord_xml(False), encoding="utf-8")
    p_yes.write_text(_chord_xml(True), encoding="utf-8")

    png_no = tmp_path / "no_arp.png"
    png_yes = tmp_path / "with_arp.png"
    renderer.render_score_handwritten(p_no, "romantic_copyist_oblong", png_no, seed=19, clean_paper=True)
    renderer.render_score_handwritten(p_yes, "romantic_copyist_oblong", png_yes, seed=19, clean_paper=True)

    from PIL import Image

    arr_no = np.asarray(Image.open(png_no).convert("RGB"))
    arr_yes = np.asarray(Image.open(png_yes).convert("RGB"))
    diff_px = int(np.any(np.abs(arr_yes.astype(int) - arr_no.astype(int)) > 15, axis=2).sum())
    assert diff_px > 40, f"Expected arpeggiate squiggle to draw pixels on chord, got diff_px={diff_px}"


# ---------------------------------------------------------------------------
# 4. CRITICAL 1.2: Multi-<words> join & TempoEvent placement preservation
# ---------------------------------------------------------------------------


def test_multi_words_and_placement_roundtrip(tmp_path: Path) -> None:
    xml_src = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type>
          <words>Allegro</words>
          <words>ma non troppo</words>
        </direction-type>
      </direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
    src_path = tmp_path / "multi_words.musicxml"
    src_path.write_text(xml_src, encoding="utf-8")

    score = parse_score(src_path)
    tempos = score.parts[0].measures[0].tempos
    assert len(tempos) == 1
    assert tempos[0].text == "Allegro ma non troppo"
    assert tempos[0].placement == "below"

    out_xml = tmp_path / "out.musicxml"
    export_score_to_musicxml(score, out_xml)
    root = ET.parse(out_xml).getroot()
    dir_el = root.find(".//direction")
    assert dir_el is not None
    assert dir_el.attrib.get("placement") == "below"
    words_el = dir_el.find("direction-type/words")
    assert words_el is not None and words_el.text == "Allegro ma non troppo"


# ---------------------------------------------------------------------------
# 5. HIGH 1.4: time_symbol preservation & render/XML sync
# ---------------------------------------------------------------------------


def test_time_symbol_musicxml_and_mscx_roundtrip(tmp_path: Path) -> None:
    xml_src = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time symbol="common"><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes>
        <time symbol="cut"><beats>2</beats><beat-type>2</beat-type></time>
      </attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "ts_sym.musicxml"
    p.write_text(xml_src, encoding="utf-8")
    score = parse_score(p)
    assert score.parts[0].measures[0].time_symbol == "common"
    assert score.parts[0].measures[1].time_symbol == "cut"

    out_xml = tmp_path / "ts_sym_out.musicxml"
    export_score_to_musicxml(score, out_xml)
    root = ET.parse(out_xml).getroot()
    times = root.findall(".//time")
    assert [t.attrib.get("symbol") for t in times] == ["common", "cut"]

    # MSCX subtype 1 (common) & 2 (cut)
    mscx_src = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="3.02">
  <Score>
    <Part><Staff id="1"></Staff><trackName>Piano</trackName></Part>
    <Staff id="1">
      <Measure><voice>
        <TimeSig><sigN>4</sigN><sigD>4</sigD><subtype>1</subtype></TimeSig>
        <Chord><durationType>whole</durationType><Note><pitch>60</pitch></Note></Chord>
      </voice></Measure>
      <Measure><voice>
        <TimeSig><sigN>2</sigN><sigD>2</sigD><subtype>2</subtype></TimeSig>
        <Chord><durationType>whole</durationType><Note><pitch>62</pitch></Note></Chord>
      </voice></Measure>
    </Staff>
  </Score>
</museScore>"""
    mp = tmp_path / "ts_sym.mscx"
    mp.write_text(mscx_src, encoding="utf-8")
    mscore = parse_score(mp)
    assert mscore.parts[0].measures[0].time_symbol == "common"
    assert mscore.parts[0].measures[1].time_symbol == "cut"


def test_timesig_archetype_override_syncs_to_exported_xml(tmp_path: Path) -> None:
    xml_src = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "plain_4_4.musicxml"
    p.write_text(xml_src, encoding="utf-8")
    score = parse_score(p)
    assert score.parts[0].measures[0].time_symbol is None

    st_common = dict(styles.get_style("romantic_copyist_oblong"))
    st_common["timesig_archetype"] = "common_cut_c_symbol"

    out_xml = tmp_path / "synced.musicxml"
    export_score_to_musicxml(score, out_xml, style=st_common)
    t_el = ET.parse(out_xml).getroot().find(".//time")
    assert t_el is not None
    assert t_el.attrib.get("symbol") == "common"


# ---------------------------------------------------------------------------
# 6. HIGH 2.5: 'n' (niente) & unknown dynamic fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dyn", ["n", "niente", "molto", "subito p", "§"])
def test_dynamic_niente_and_fallback_draw_pixels(dyn: str) -> None:
    c = _blank_canvas(240, 120)
    rng = np.random.default_rng(99)
    expressive_glyphs.draw_dynamic_variant(
        c, dyn, 120.0, 60.0, 16.0, INK_DARK, BASE_STYLE, rng, archetype="classic_italic_engraved"
    )
    assert _ink_count(c) >= 15, f"Expected dynamic '{dyn}' to draw visible ink"


# ---------------------------------------------------------------------------
# 7. HIGH 2.6: Extended punctuation & Unicode Latin diacritics in _STROKE_FONT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ch", list('#/+*^[]():?;"&%'))
def test_extended_punctuation_in_stroke_font(ch: str) -> None:
    c = _blank_canvas(100, 100)
    rng = np.random.default_rng(11)
    renderer._draw_handwritten_text(c, renderer.stroke_engine, ch, 25.0, 65.0, 24.0, INK_DARK, BASE_STYLE, rng)
    assert _ink_count(c) >= 8, f"Expected punctuation '{ch}' to render non-zero ink"


def test_unicode_diacritics_and_typography_normalization() -> None:
    # Accented letters must draw visible ink AND strictly more ink than unaccented base
    for accented, base in (("é", "e"), ("è", "e"), ("ê", "e"), ("ä", "a"), ("ö", "o"), ("ü", "u"), ("ç", "c"), ("ñ", "n")):
        c_acc = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
        c_base = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
        renderer._draw_handwritten_text(
            c_acc, renderer.stroke_engine, accented, 30.0, 75.0, 26.0, INK_DARK, BASE_STYLE, np.random.default_rng(7)
        )
        renderer._draw_handwritten_text(
            c_base, renderer.stroke_engine, base, 30.0, 75.0, 26.0, INK_DARK, BASE_STYLE, np.random.default_rng(7)
        )
        assert _ink_count(c_acc) > _ink_count(c_base), f"Expected '{accented}' to draw diacritic strokes over '{base}'"

    # Ligature ß -> ss and typographic punctuation ’ “ ” – —
    for txt in ("ß", "’", "“", "”", "–", "—", "Schöne Grüße — l’âme"):
        c = _blank_canvas(420, 120)
        renderer._draw_handwritten_text(
            c, renderer.stroke_engine, txt, 20.0, 75.0, 22.0, INK_DARK, BASE_STYLE, np.random.default_rng(3)
        )
        assert _ink_count(c) > 10, f"Expected '{txt}' to render non-zero ink"
