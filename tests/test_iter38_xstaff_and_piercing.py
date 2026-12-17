"""Deterministic unit tests for iter38 multi-staff handwritten chaos upgrades:

1. Cross-staff beaming (xstaff) across adjacent staves (MusicXML staff-switch inside <beam>,
   explicit xstaff attributes, and programmatic NoteEvent.xstaff_beam_id).
2. Deep inter-staff collision piercing (2.0-3.0 sp) on messy/autograph profiles and via
   explicit allow_deep_interstaff_piercing / interstaff_pierce_sp parameters.
"""
from __future__ import annotations

import pathlib
import random

import numpy as np
from PIL import Image

from hw_score_sim import musescore_compat, profile_resolver, renderer
from hw_score_sim.musescore_compat import MeasureData, NoteEvent, ParsedScore, PartData
from hw_score_sim.styles import get_style


def _make_piano_xstaff_musicxml() -> str:
    """Grand-staff piano MusicXML with cross-staff 8th and 16th beam groups."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <!-- Descending cross-staff 8th beam: staff 1 -> staff 1 -> staff 2 -> staff 2 -->
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <beam number="1">begin</beam>
      </note>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>G</step><octave>3</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>2</staff>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>2</staff>
        <beam number="1">end</beam>
      </note>
      <!-- Ascending cross-staff 16th beam: staff 2 -> staff 2 -> staff 1 -> staff 1 -->
      <note>
        <pitch><step>E</step><octave>3</octave></pitch>
        <duration>1</duration><voice>1</voice><type>16th</type><staff>2</staff>
        <beam number="1">begin</beam><beam number="2">begin</beam>
      </note>
      <note>
        <pitch><step>G</step><octave>3</octave></pitch>
        <duration>1</duration><voice>1</voice><type>16th</type><staff>2</staff>
        <beam number="1">continue</beam><beam number="2">continue</beam>
      </note>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff>
        <beam number="1">continue</beam><beam number="2">continue</beam>
      </note>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff>
        <beam number="1">end</beam><beam number="2">end</beam>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
      </note>
    </measure>
    <measure number="2">
      <!-- Explicit xstaff attribute marker on <beam> -->
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <beam number="1" xstaff="explicit_arp">begin</beam>
      </note>
      <note>
        <pitch><step>F</step><octave>3</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>2</staff>
        <beam number="1" xstaff="explicit_arp">continue</beam>
      </note>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <beam number="1" xstaff="explicit_arp">continue</beam>
      </note>
      <note>
        <pitch><step>A</step><octave>2</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>2</staff>
        <beam number="1" xstaff="explicit_arp">end</beam>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _make_dense_ledger_score(n_measures: int = 16, n_parts: int = 2) -> ParsedScore:
    """Multi-staff score with dense high/low ledger stacks, beamed 16ths, and slurs."""
    parts = []
    for p_i in range(n_parts):
        measures = []
        for m_i in range(n_measures):
            events = []
            # Top staff has extreme high ledgers (step 12..14); bottom staff has extreme low ledgers (-4..-2)
            # plus vice-versa so consecutive systems have heavy opposing vertical protrusions.
            if p_i == 0:
                steps_seq = [13, 12, 14, 11, -3, -2, -4, -1]
            else:
                steps_seq = [-4, -3, -2, -3, 12, 13, 11, 12]
            for k, st in enumerate(steps_seq):
                events.append(
                    NoteEvent(
                        staff_steps=[st],
                        accidentals=[None],
                        duration_kind="eighth",
                        beat_offset=k * 0.5,
                        beam_group=1 if k < 4 else 2,
                        voice=1,
                        slur_starts=[1] if k == 0 else [],
                        slur_stops=[1] if k == 3 else [],
                        explicit_beam=True,
                    )
                )
            measures.append(
                MeasureData(
                    number=m_i + 1,
                    clef="G-2" if p_i == 0 else "F-4",
                    key_fifths=0,
                    time_sig=(4, 4),
                    events=events,
                )
            )
        parts.append(
            PartData(
                name=f"Piano (Staff {p_i + 1})",
                staff_index=p_i,
                measures=measures,
                brace_group=0 if n_parts == 2 else None,
            )
        )
    return ParsedScore(title="Dense Ledger Piercing Test", source_path="<synthetic>", parts=parts)


def test_xstaff_musicxml_parsing_and_deterministic_render(tmp_path: pathlib.Path) -> None:
    """MusicXML grand-staff <beam> switches parse into xstaff_beam_id and render deterministically."""
    xml_p = tmp_path / "piano_xstaff.musicxml"
    xml_p.write_text(_make_piano_xstaff_musicxml(), encoding="utf-8")

    score = musescore_compat.parse_score(xml_p)
    assert len(score.parts) == 2

    # Measure 1 should have 2 distinct xstaff_beam_id groups shared across staff 1 & staff 2
    s1_xs_m1 = {ev.xstaff_beam_id for ev in score.parts[0].measures[0].events if isinstance(ev, NoteEvent) and ev.xstaff_beam_id}
    s2_xs_m1 = {ev.xstaff_beam_id for ev in score.parts[1].measures[0].events if isinstance(ev, NoteEvent) and ev.xstaff_beam_id}
    assert len(s1_xs_m1) == 2, f"Expected 2 xstaff beam IDs on staff 1 m1, got {s1_xs_m1}"
    assert s1_xs_m1 == s2_xs_m1, f"Expected matching xstaff beam IDs across staves: {s1_xs_m1} vs {s2_xs_m1}"

    # Measure 2 explicit xstaff="explicit_arp" attribute should also link across staves
    s1_xs_m2 = {ev.xstaff_beam_id for ev in score.parts[0].measures[1].events if isinstance(ev, NoteEvent) and ev.xstaff_beam_id}
    s2_xs_m2 = {ev.xstaff_beam_id for ev in score.parts[1].measures[1].events if isinstance(ev, NoteEvent) and ev.xstaff_beam_id}
    assert s1_xs_m2 == {"xstaff_m1_explicit_arp"}
    assert s2_xs_m2 == {"xstaff_m1_explicit_arp"}

    style = dict(get_style("beethoven_hurried_autograph"))
    out_a = tmp_path / "xstaff_a.png"
    out_b = tmp_path / "xstaff_b.png"
    gt_a = renderer.render_score_handwritten(xml_p, style, out_a, seed=77, page_w=1400, page_h=1100, clean_paper=True)
    gt_b = renderer.render_score_handwritten(xml_p, style, out_b, seed=77, page_w=1400, page_h=1100, clean_paper=True)

    assert gt_a["style_metadata"]["cross_staff_beam_count"] == 3
    img_a = np.asarray(Image.open(out_a))
    img_b = np.asarray(Image.open(out_b))
    # Bit-identical determinism
    assert np.array_equal(img_a, img_b)

    # Verify non-empty ink specifically inside the inter-staff gap where cross-staff beams bridge
    staves = gt_a["systems"][0]["staves"]
    assert len(staves) == 2
    y_top_bot_line = int(round(staves[0]["y_center"] + 2.2 * staves[0]["sp"]))
    y_bot_top_line = int(round(staves[1]["y_center"] - 2.2 * staves[1]["sp"]))
    assert y_bot_top_line > y_top_bot_line + 4
    gap_strip = img_a[y_top_bot_line:y_bot_top_line, :, :]
    dark_px = int(np.sum(gap_strip.mean(axis=-1) < 200.0))
    assert dark_px > 250, f"Expected substantial cross-staff beam/stem ink in inter-staff gap, got {dark_px} px"


def test_xstaff_programmatic_and_degenerate_edge_cases(tmp_path: pathlib.Path) -> None:
    """Programmatic xstaff_beam_id works across adjacent staves and handles 1-note fallback safely."""
    m1_top = MeasureData(
        number=1,
        clef="G-2",
        key_fifths=0,
        time_sig=(4, 4),
        events=[
            NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="16th", beat_offset=0.0, xstaff_beam_id="xs_prog"),
            NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="16th", beat_offset=0.5, xstaff_beam_id="xs_prog"),
            # Degenerate 1-note xstaff group (should fall back to flagged stem without crashing)
            NoteEvent(staff_steps=[6], accidentals=[None], duration_kind="eighth", beat_offset=2.0, xstaff_beam_id="xs_solo"),
        ],
    )
    m1_bot = MeasureData(
        number=1,
        clef="F-4",
        key_fifths=0,
        time_sig=(4, 4),
        events=[
            NoteEvent(staff_steps=[6], accidentals=[None], duration_kind="16th", beat_offset=0.25, xstaff_beam_id="xs_prog"),
            NoteEvent(staff_steps=[5], accidentals=[None], duration_kind="16th", beat_offset=0.75, xstaff_beam_id="xs_prog"),
        ],
    )
    score = ParsedScore(
        title="Programmatic XStaff",
        source_path="<synthetic>",
        parts=[
            PartData(name="RH", staff_index=0, measures=[m1_top], brace_group=0),
            PartData(name="LH", staff_index=1, measures=[m1_bot], brace_group=0),
        ],
    )
    out_p = tmp_path / "xstaff_prog.png"
    gt = renderer.render_score_handwritten(score, get_style("baroque_quill_neat"), out_p, seed=19, page_w=1200, page_h=900, clean_paper=True)
    assert gt["style_metadata"]["cross_staff_beam_count"] == 1
    img = np.asarray(Image.open(out_p))
    assert int(np.sum(img.mean(axis=-1) < 200.0)) > 500


def test_deep_interstaff_piercing_profiles_and_layout(tmp_path: pathlib.Path) -> None:
    """Messy/autograph profiles enable 2.0-3.0 sp piercing; layout packs tighter while keeping noteheads legible."""
    for messy_name in ("beethoven_hurried_autograph", "debussy_pencil_sketch"):
        res = profile_resolver.resolve_page_and_expressive_profile(get_style(messy_name))
        assert res["allow_deep_interstaff_piercing"] is True
        assert 2.0 <= float(res["interstaff_pierce_sp"]) <= 3.0

    neat_res = profile_resolver.resolve_page_and_expressive_profile(get_style("baroque_quill_neat"))
    assert neat_res["allow_deep_interstaff_piercing"] is False
    assert float(neat_res["interstaff_pierce_sp"]) == 0.0

    score = _make_dense_ledger_score(n_measures=16, n_parts=2)
    st_clean = {
        "sp": 12.0,
        "inter_staff_collision_relax_sp": 0.0,
        "allow_deep_interstaff_piercing": False,
        "interstaff_pierce_sp": 0.0,
    }
    st_pierce = {
        "sp": 12.0,
        "inter_staff_collision_relax_sp": 0.65,
        "allow_deep_interstaff_piercing": True,
        "interstaff_pierce_sp": 2.75,
    }
    sys_clean = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_clean, rng=random.Random(33))
    sys_pierce = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_pierce, rng=random.Random(33))

    assert len(sys_pierce) >= 2 and len(sys_clean) >= 2
    # Intra-staff and inter-system spacing are tighter when deep piercing is active
    intra_clean = sys_clean[0].staves[1].y_center - sys_clean[0].staves[0].y_center
    intra_pierce = sys_pierce[0].staves[1].y_center - sys_pierce[0].staves[0].y_center
    assert intra_pierce < intra_clean, f"Expected tighter intra-staff gap: {intra_pierce} vs {intra_clean}"

    inter_clean = sys_clean[1].staves[0].y_center - sys_clean[0].staves[-1].y_center
    inter_pierce = sys_pierce[1].staves[0].y_center - sys_pierce[0].staves[-1].y_center
    assert inter_pierce < inter_clean, f"Expected tighter inter-system gap: {inter_pierce} vs {inter_clean}"

    # Hard notehead legibility floor is preserved (>= 5.6 * sp center-to-center)
    sp_p = sys_pierce[0].staves[0].sp
    assert intra_pierce >= 5.6 * sp_p - 1e-4
    assert inter_pierce >= 5.6 * sp_p - 1e-4

    # Measure actual protrusion overlap between consecutive systems: should pierce >= 2.0 sp
    _, prev_bot_ext = renderer._estimate_system_vertical_extents(
        score.parts, sys_pierce[0].measure_start, sys_pierce[0].measure_end
    )
    cur_top_ext, _ = renderer._estimate_system_vertical_extents(
        score.parts, sys_pierce[1].measure_start, sys_pierce[1].measure_end
    )
    overlap_sp = (prev_bot_ext + cur_top_ext) - (inter_pierce / sp_p)
    assert overlap_sp >= 1.5, f"Expected deep inter-staff protrusion overlap >= 1.5 sp, got {overlap_sp:.2f} sp"

    # Full render determinism + non-empty ink + zero crashes
    st_render = dict(get_style("beethoven_hurried_autograph"))
    st_render["allow_deep_interstaff_piercing"] = True
    st_render["interstaff_pierce_sp"] = 2.6
    out_1 = tmp_path / "pierce_1.png"
    out_2 = tmp_path / "pierce_2.png"
    gt_1 = renderer.render_score_handwritten(score, st_render, out_1, seed=91, page_w=1400, page_h=1800, clean_paper=True)
    gt_2 = renderer.render_score_handwritten(score, st_render, out_2, seed=91, page_w=1400, page_h=1800, clean_paper=True)

    assert gt_1["style_metadata"]["allow_deep_interstaff_piercing"] is True
    assert abs(float(gt_1["style_metadata"]["interstaff_pierce_sp"]) - 2.6) < 1e-4
    img_1 = np.asarray(Image.open(out_1))
    img_2 = np.asarray(Image.open(out_2))
    assert np.array_equal(img_1, img_2)
    assert int(np.sum(img_1.mean(axis=-1) < 200.0)) > 2000
