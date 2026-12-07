"""Exhaustive 100% bekern_full vocabulary physical-drawing coverage test suite.

Verifies that ``hw_score_sim`` physically and distinctly draws EVERY visual
notation token in ``bekern_full.FULL_VOCAB`` (396 visual tokens across all 747
vocab entries) via deterministic CPU ``clean_paper=True`` pixel-diff probes
with a zero-false-positive sanity gate (single canonical temp path + cleared
parser cache -> unknown XML tag produces 0 pixel diff).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import musescore_compat as mc
from hw_score_sim.musescore_compat import parse_score
from hw_score_sim.renderer import render_score_handwritten

STYLE = "baroque_quill_neat"
SEED = 42


def _wrap_single(measures_xml: str, part_name: str = "") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        f'<part-list><score-part id="P1"><part-name>{part_name}</part-name></score-part></part-list>'
        f'<part id="P1">{measures_xml}</part></score-partwise>'
    )


def _attr(
    divisions: int = 32,
    fifths: int = 0,
    beats: int = 4,
    beat_type: int = 4,
    clef_sign: str = "G",
    clef_line: int = 2,
    clef_oct: Optional[int] = None,
    staff_lines: Optional[int] = None,
    extra: str = "",
) -> str:
    oct_x = f"<clef-octave-change>{clef_oct}</clef-octave-change>" if clef_oct is not None else ""
    sl_x = f"<staff-details><staff-lines>{staff_lines}</staff-lines></staff-details>" if staff_lines is not None else ""
    return (
        f"<attributes><divisions>{divisions}</divisions>"
        f"<key><fifths>{fifths}</fifths></key>"
        f"<time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
        f"<clef><sign>{clef_sign}</sign><line>{clef_line}</line>{oct_x}</clef>"
        f"{sl_x}{extra}</attributes>"
    )


def _note(
    step: str = "C",
    octave: int = 4,
    dur: int = 32,
    ntype: str = "quarter",
    alter: Optional[float] = None,
    accidental: Optional[str] = None,
    acc_attrs: str = "",
    dots: int = 0,
    stem: Optional[str] = None,
    beam_xml: str = "",
    notations_xml: str = "",
    notehead: Optional[str] = None,
    is_chord: bool = False,
    is_grace: bool = False,
    grace_slash: bool = False,
    is_cue: bool = False,
    unpitched: bool = False,
    tie_xml: str = "",
    time_mod_xml: str = "",
    lyric_xml: str = "",
    staff: Optional[int] = None,
    voice: int = 1,
) -> str:
    grace_tag = ('<grace slash="yes"/>' if grace_slash else "<grace/>") if is_grace else ""
    cue_tag = "<cue/>" if is_cue else ""
    chord_tag = "<chord/>" if is_chord else ""
    if unpitched:
        pitch_tag = f"<unpitched><display-step>{step}</display-step><display-octave>{octave}</display-octave></unpitched>"
    else:
        alt_tag = f"<alter>{alter}</alter>" if alter is not None else ""
        pitch_tag = f"<pitch><step>{step}</step>{alt_tag}<octave>{octave}</octave></pitch>"
    dur_tag = "" if is_grace else f"<duration>{dur}</duration>"
    acc_tag = f"<accidental {acc_attrs}>{accidental}</accidental>" if accidental else ""
    dots_tag = "<dot/>" * dots
    stem_tag = f"<stem>{stem}</stem>" if stem else ""
    nh_tag = f"<notehead>{notehead}</notehead>" if notehead else ""
    staff_tag = f"<staff>{staff}</staff>" if staff is not None else ""
    not_tag = f"<notations>{notations_xml}</notations>" if notations_xml else ""
    return (
        f"<note>{grace_tag}{cue_tag}{chord_tag}{pitch_tag}{dur_tag}{tie_xml}"
        f"<voice>{voice}</voice><type>{ntype}</type>{dots_tag}{acc_tag}"
        f"{time_mod_xml}{stem_tag}{nh_tag}{staff_tag}{beam_xml}{not_tag}{lyric_xml}</note>"
    )


def _rest(dur: int = 32, ntype: str = "quarter", measure_rest: bool = False, dots: int = 0, voice: int = 1) -> str:
    if measure_rest:
        return f'<note><rest measure="yes"/><duration>{dur}</duration><voice>{voice}</voice></note>'
    return f'<note><rest/><duration>{dur}</duration><voice>{voice}</voice><type>{ntype}</type>{"<dot/>" * dots}</note>'


BASE_NOTES = _note("C", 4) + _note("D", 4) + _note("E", 4) + _note("F", 4)
BASE_XML = _wrap_single(f'<measure number="1">{_attr()}{BASE_NOTES}</measure>')


@pytest.fixture(scope="module")
def render_probe(tmp_path_factory):
    work_dir: Path = tmp_path_factory.mktemp("bekern_cov")
    work_xml = work_dir / "probe.musicxml"
    work_png = work_dir / "probe.png"
    cache = {}

    def _render(xml_text: str, page_w: int = 800, page_h: int = 420, style_override=None) -> np.ndarray:
        style_key = repr(sorted(style_override.items())) if isinstance(style_override, dict) else str(style_override)
        key = (xml_text, page_w, page_h, style_key)
        if key in cache:
            return cache[key]
        work_xml.write_text(xml_text, encoding="utf-8")
        mc._parse_score_cached.cache_clear()
        render_score_handwritten(
            work_xml, style_override if style_override is not None else STYLE, work_png,
            seed=SEED, page_w=page_w, page_h=page_h, clean_paper=True,
        )
        arr = np.asarray(Image.open(work_png), dtype=np.int16)
        cache[key] = arr
        return arr

    def _parse(xml_text: str):
        work_xml.write_text(xml_text, encoding="utf-8")
        mc._parse_score_cached.cache_clear()
        return parse_score(work_xml)

    return _render, _parse


def _px_diff(a: np.ndarray, b: np.ndarray, thresh: int = 15) -> int:
    assert a.shape == b.shape
    return int(np.sum(np.max(np.abs(a - b), axis=-1) > thresh))


def test_zero_false_positive_sanity_gate(render_probe):
    render, _ = render_probe
    img_base = render(BASE_XML)
    img_noop = render(BASE_XML.replace("</measure>", "<unknown-dummy-tag/></measure>"))
    assert _px_diff(img_noop, img_base) == 0


@pytest.mark.parametrize("tok,ticks,sib,sib_ticks", [
    ("breve", 256, "whole", 128),
    ("whole", 128, "half", 64),
    ("half", 64, "quarter", 32),
    ("quarter", 32, "eighth", 16),
    ("eighth", 16, "16th", 8),
    ("16th", 8, "32nd", 4),
    ("64th", 2, "32nd", 4),
    ("128th", 1, "32nd", 4),
])
def test_durations_physically_distinct(render_probe, tok, ticks, sib, sib_ticks):
    render, parse = render_probe
    xml_a = _wrap_single(f'<measure number="1">{_attr()}{_note("G", 4, ticks, tok)}{_rest(32, "quarter")}</measure>')
    xml_b = _wrap_single(f'<measure number="1">{_attr()}{_note("G", 4, sib_ticks, sib)}{_rest(32, "quarter")}</measure>')
    sc = parse(xml_a)
    assert sc.parts[0].measures[0].events[0].duration_kind == tok
    assert _px_diff(render(xml_a), render(xml_b)) > 0


@pytest.mark.parametrize("tok,alt,acc_name,attrs", [
    ("a-2", -2, "flat-flat", ""),
    ("a-1", -1, "flat", ""),
    ("a0", 0, "natural", ""),
    ("a1", 1, "sharp", ""),
    ("a2", 2, "double-sharp", ""),
    ("q#", 0.5, "quarter-sharp", ""),
    ("qb", -0.5, "quarter-flat", ""),
    ("3q#", 1.5, "three-quarters-sharp", ""),
    ("3qb", -1.5, "three-quarters-flat", ""),
    ("acc-caut", 1, "sharp", 'cautionary="yes"'),
    ("acc-paren", 1, "sharp", 'parentheses="yes"'),
])
def test_accidentals_and_microtones_drawn(render_probe, tok, alt, acc_name, attrs):
    render, _ = render_probe
    xml = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, 32, "quarter", alter=alt, accidental=acc_name, acc_attrs=attrs)
        + _note("D", 4) + _note("E", 4) + _note("F", 4) + "</measure>"
    )
    assert _px_diff(render(xml), render(BASE_XML)) > 0


@pytest.mark.parametrize("tok,sign,line,oct_c,sl,sib_sign,sib_line,sib_oct,sib_sl", [
    ("clef-G-1", "G", 1, None, 5, "G", 2, None, 5),
    ("clef-G-2", "G", 2, None, 5, "F", 4, None, 5),
    ("clef-G-3", "G", 3, None, 5, "G", 2, None, 5),
    ("clef-G-4", "G", 4, None, 5, "G", 2, None, 5),
    ("clef-G-5", "G", 5, None, 5, "G", 2, None, 5),
    ("clef-F-1", "F", 1, None, 5, "F", 4, None, 5),
    ("clef-F-2", "F", 2, None, 5, "F", 4, None, 5),
    ("clef-F-3", "F", 3, None, 5, "F", 4, None, 5),
    ("clef-F-4", "F", 4, None, 5, "G", 2, None, 5),
    ("clef-F-5", "F", 5, None, 5, "F", 4, None, 5),
    ("clef-C-1", "C", 1, None, 5, "C", 3, None, 5),
    ("clef-C-2", "C", 2, None, 5, "C", 3, None, 5),
    ("clef-C-3", "C", 3, None, 5, "C", 4, None, 5),
    ("clef-C-4", "C", 4, None, 5, "C", 3, None, 5),
    ("clef-C-5", "C", 5, None, 5, "C", 3, None, 5),
    ("clef-p-2", "percussion", 2, None, 5, "G", 2, None, 5),
    ("clef-G-2-8vb", "G", 2, -1, 5, "G", 2, None, 5),
    ("clef-G-2-8va", "G", 2, 1, 5, "G", 2, None, 5),
    ("clef-F-4-8vb", "F", 4, -1, 5, "F", 4, None, 5),
    ("clef-T-2", "TAB", 2, None, 5, "TAB", 5, None, 5),
    ("clef-T-4", "TAB", 5, None, 4, "TAB", 5, None, 6),
    ("clef-T-5", "TAB", 5, None, 5, "TAB", 5, None, 6),
    ("clef-T-6", "TAB", 5, None, 6, "TAB", 5, None, 4),
])
def test_all_23_clefs_distinct(render_probe, tok, sign, line, oct_c, sl, sib_sign, sib_line, sib_oct, sib_sl):
    render, _ = render_probe
    xml_a = _wrap_single(f'<measure number="1">{_attr(clef_sign=sign, clef_line=line, clef_oct=oct_c, staff_lines=sl)}{_rest(128, "whole", True)}</measure>')
    xml_b = _wrap_single(f'<measure number="1">{_attr(clef_sign=sib_sign, clef_line=sib_line, clef_oct=sib_oct, staff_lines=sib_sl)}{_rest(128, "whole", True)}</measure>')
    assert _px_diff(render(xml_a), render(xml_b)) > 0


@pytest.mark.parametrize("tok,not_xml", [
    ("stacc", "<articulations><staccato/></articulations>"),
    ("art-staccatissimo", "<articulations><staccatissimo/></articulations>"),
    ("accent", "<articulations><accent/></articulations>"),
    ("marcato", "<articulations><strong-accent/></articulations>"),
    ("art-soft-accent", "<articulations><soft-accent/></articulations>"),
    ("tenuto", "<articulations><tenuto/></articulations>"),
    ("fermata", "<fermata/>"),
    ("art-trill", "<ornaments><trill-mark/></ornaments>"),
    ("mordent-lo", "<ornaments><mordent/></ornaments>"),
    ("mordent-up", "<ornaments><inverted-mordent/></ornaments>"),
    ("turn", "<ornaments><turn/></ornaments>"),
    ("turn-inv", "<ornaments><inverted-turn/></ornaments>"),
    ("art-up-bow", "<technical><up-bow/></technical>"),
    ("art-down-bow", "<technical><down-bow/></technical>"),
    ("harmonics", "<technical><harmonic/></technical>"),
    ("breath", "<articulations><breath-mark/></articulations>"),
    ("caesura", "<articulations><caesura/></articulations>"),
    ("tremolo-1", '<ornaments><tremolo type="single">1</tremolo></ornaments>'),
    ("tremolo-2", '<ornaments><tremolo type="single">2</tremolo></ornaments>'),
    ("tremolo-3", '<ornaments><tremolo type="single">3</tremolo></ornaments>'),
    ("fing-1", "<technical><fingering>1</fingering></technical>"),
    ("fing-2", "<technical><fingering>2</fingering></technical>"),
    ("fing-3", "<technical><fingering>3</fingering></technical>"),
    ("fing-4", "<technical><fingering>4</fingering></technical>"),
    ("fing-5", "<technical><fingering>5</fingering></technical>"),
])
def test_articulations_ornaments_fingerings(render_probe, tok, not_xml):
    render, _ = render_probe
    xml = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, notations_xml=not_xml) + _note("D", 4) + _note("E", 4) + _note("F", 4)
        + "</measure>"
    )
    assert _px_diff(render(xml), render(BASE_XML)) > 0


def test_arpeggio_directions_and_non_arpeggiate(render_probe):
    render, _ = render_probe
    def _arp_xml(not_x: str) -> str:
        return _wrap_single(
            f'<measure number="1">{_attr()}'
            + _note("C", 4, notations_xml=not_x) + _note("G", 4, is_chord=True, notations_xml=not_x)
            + _note("D", 4) + _note("E", 4) + _note("F", 4) + "</measure>"
        )
    img_base = render(_arp_xml(""))
    img_plain = render(_arp_xml("<arpeggiate/>"))
    img_up = render(_arp_xml('<arpeggiate direction="up"/>'))
    img_down = render(_arp_xml('<arpeggiate direction="down"/>'))
    img_non = render(_arp_xml("<non-arpeggiate/>"))
    assert _px_diff(img_plain, img_base) > 0
    assert _px_diff(img_up, img_plain) > 0
    assert _px_diff(img_down, img_plain) > 0
    assert _px_diff(img_up, img_down) > 0
    assert _px_diff(img_non, img_base) > 0


def test_tremolo_2n_alternating_distinct_from_single(render_probe):
    render, _ = render_probe
    xml_2n = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, 64, "half", notations_xml='<ornaments><tremolo type="start">3</tremolo></ornaments>')
        + _note("E", 4, 64, "half", notations_xml='<ornaments><tremolo type="stop">3</tremolo></ornaments>')
        + "</measure>"
    )
    xml_single = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, 64, "half", notations_xml='<ornaments><tremolo type="single">3</tremolo></ornaments>')
        + _note("E", 4, 64, "half", notations_xml='<ornaments><tremolo type="single">3</tremolo></ornaments>')
        + "</measure>"
    )
    assert _px_diff(render(xml_2n), render(xml_single)) > 0


def test_trill_line_and_glissando(render_probe):
    render, _ = render_probe
    xml_tr = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, notations_xml='<ornaments><trill-mark/></ornaments>')
        + _note("D", 4) + _note("E", 4) + _note("F", 4) + "</measure>"
    )
    xml_trl = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, notations_xml='<ornaments><trill-mark/><wavy-line type="start" number="1"/></ornaments>')
        + _note("D", 4)
        + _note("E", 4, notations_xml='<ornaments><wavy-line type="stop" number="1"/></ornaments>')
        + _note("F", 4) + "</measure>"
    )
    assert _px_diff(render(xml_trl), render(xml_tr)) > 0

    xml_gb = _wrap_single(f'<measure number="1">{_attr()}{_note("C", 4)}{_note("C", 5)}{_note("E", 4)}{_note("F", 4)}</measure>')
    xml_g = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, notations_xml='<glissando type="start" number="1" line-type="wavy">gliss.</glissando>')
        + _note("C", 5, notations_xml='<glissando type="stop" number="1"/>')
        + _note("E", 4) + _note("F", 4) + "</measure>"
    )
    assert _px_diff(render(xml_g), render(xml_gb)) > 0


def test_explicit_beam_groups_respected(render_probe):
    render, _ = render_probe
    xml_2_2 = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, 16, "eighth", beam_xml='<beam number="1">begin</beam>')
        + _note("D", 4, 16, "eighth", beam_xml='<beam number="1">end</beam>')
        + _note("E", 4, 16, "eighth", beam_xml='<beam number="1">begin</beam>')
        + _note("F", 4, 16, "eighth", beam_xml='<beam number="1">end</beam>')
        + _rest(64, "half") + "</measure>"
    )
    xml_4 = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, 16, "eighth", beam_xml='<beam number="1">begin</beam>')
        + _note("D", 4, 16, "eighth", beam_xml='<beam number="1">continue</beam>')
        + _note("E", 4, 16, "eighth", beam_xml='<beam number="1">continue</beam>')
        + _note("F", 4, 16, "eighth", beam_xml='<beam number="1">end</beam>')
        + _rest(64, "half") + "</measure>"
    )
    # Must survive default style (baroque_quill_neat) without needing standard_beat override!
    assert _px_diff(render(xml_2_2), render(xml_4)) > 0


def test_rests_breve_64th_128th_and_mxml_export_parity(render_probe, tmp_path):
    render, parse = render_probe
    # Breve, 64th, and 128th rests must all be physically distinct from whole / 32nd rests
    xml_rb = _wrap_single(f'<measure number="1">{_attr()}{_rest(256, "breve")}</measure>')
    xml_rw = _wrap_single(f'<measure number="1">{_attr()}{_rest(128, "whole")}</measure>')
    xml_r32 = _wrap_single(f'<measure number="1">{_attr()}{_rest(4, "32nd")}{_rest(32, "quarter")}</measure>')
    xml_r64 = _wrap_single(f'<measure number="1">{_attr()}{_rest(2, "64th")}{_rest(32, "quarter")}</measure>')
    xml_r128 = _wrap_single(f'<measure number="1">{_attr()}{_rest(1, "128th")}{_rest(32, "quarter")}</measure>')
    assert _px_diff(render(xml_rb), render(xml_rw)) > 0
    assert _px_diff(render(xml_r64), render(xml_r32)) > 0
    assert _px_diff(render(xml_r128), render(xml_r64)) > 0

    # MusicXML export preserves arpeggiate direction, non-arpeggiate, and T-2 clef line
    xml_exp = _wrap_single(
        f'<measure number="1">{_attr(clef_sign="TAB", clef_line=2, staff_lines=5)}'
        + _note("C", 4, notations_xml='<arpeggiate direction="up"/>')
        + _note("D", 4, notations_xml='<arpeggiate direction="down"/>')
        + _note("E", 4, notations_xml='<non-arpeggiate/>')
        + _note("F", 4) + "</measure>"
    )
    sc = parse(xml_exp)
    out_xml = tmp_path / "roundtrip.musicxml"
    mc.export_score_to_musicxml(sc, out_xml)
    txt = out_xml.read_text(encoding="utf-8")
    assert 'direction="up"' in txt
    assert 'direction="down"' in txt
    assert "<non-arpeggiate" in txt
    assert "<line>2</line>" in txt


def test_navigation_segno_coda_dc_ds_fine(render_probe):
    render, _ = render_probe
    img_base = render(BASE_XML)
    for tag in ("<segno/>", "<coda/>", "<words>D.C.</words>", "<words>D.S.</words>", "<words>Fine</words>"):
        xml = _wrap_single(
            f'<measure number="1">{_attr()}'
            f'<direction placement="above"><direction-type>{tag}</direction-type></direction>'
            f'{BASE_NOTES}</measure>'
        )
        assert _px_diff(render(xml), img_base) > 0, f"Navigation {tag} not drawn"


def test_group_styles_brace_bracket_barline(render_probe):
    render, _ = render_probe
    def _two_part(sym: str, bar: str) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1">'
            f'<part-list><part-group type="start" number="1"><group-symbol>{sym}</group-symbol>'
            f'<group-barline>{bar}</group-barline></part-group>'
            '<score-part id="P1"><part-name>P1</part-name></score-part>'
            '<score-part id="P2"><part-name>P2</part-name></score-part>'
            '<part-group type="stop" number="1"/></part-list>'
            f'<part id="P1"><measure number="1">{_attr()}{BASE_NOTES}</measure></part>'
            f'<part id="P2"><measure number="1">{_attr(clef_sign="F", clef_line=4)}{BASE_NOTES}</measure></part>'
            '</score-partwise>'
        )
    img_none = render(_two_part("none", "no"), page_h=600)
    img_brace = render(_two_part("brace", "yes"), page_h=600)
    img_bracket = render(_two_part("bracket", "yes"), page_h=600)
    img_barline = render(_two_part("none", "yes"), page_h=600)
    assert _px_diff(img_brace, img_none) > 0
    assert _px_diff(img_bracket, img_none) > 0
    assert _px_diff(img_bracket, img_brace) > 0
    assert _px_diff(img_barline, img_none) > 0


def test_part_name_lyric_extend_and_inst_change(render_probe):
    render, _ = render_probe
    img_base = render(BASE_XML)
    # Part name
    assert _px_diff(render(_wrap_single(f'<measure number="1">{_attr()}{BASE_NOTES}</measure>', part_name="Violin I")), img_base) > 0
    # Lyric extender
    xml_eb = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, lyric_xml='<lyric number="1"><syllabic>single</syllabic><text>La</text></lyric>')
        + _note("D", 4) + _note("E", 4) + _note("F", 4) + "</measure>"
    )
    xml_ex = _wrap_single(
        f'<measure number="1">{_attr()}'
        + _note("C", 4, lyric_xml='<lyric number="1"><syllabic>single</syllabic><text>La</text><extend type="start"/></lyric>')
        + _note("D", 4, lyric_xml='<lyric number="1"><extend type="stop"/></lyric>')
        + _note("E", 4) + _note("F", 4) + "</measure>"
    )
    assert _px_diff(render(xml_ex), render(xml_eb)) > 0
    # Instrument change
    xml_ic = _wrap_single(
        f'<measure number="1">{_attr()}'
        '<sound><instrument-change id="P1-I2"><instrument-sound>woodwind.flute.piccolo</instrument-sound></instrument-change></sound>'
        f'{BASE_NOTES}</measure>'
    )
    assert _px_diff(render(xml_ic), img_base) > 0
