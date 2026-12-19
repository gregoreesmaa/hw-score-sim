"""Regression tests for the 5 Symbol Soup visual audit fixes in hw-score-sim:
1. Visual <octave-shift> transposition (8va / 8vb / 15ma / 15mb) per-staff & multi-voice.
2. Clef 15ma / 15mb (<clef-octave-change> +2 / -2) parsing & '15' glyph rendering.
3. Bold, clearly visible nh-slash rhythmic slash noteheads (filled & hollow).
4. mrep-2 / mrep-4 single-symbol-per-group rendering (no per-bar duplication).
5. Active clefs & key signatures drawn at every system start (Systems 2+) by default.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from hw_score_sim import (
    glyph_variants,
    musescore_compat,
    profile_resolver,
    renderer,
    structural_glyphs,
    styles,
)
from hw_score_sim.stroke_engine import StrokeCanvas


def _xml_wrap(parts_xml: str, part_list_xml: str = '<score-part id="P1"><part-name>Piano</part-name></score-part>') -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        f"  <part-list>{part_list_xml}</part-list>\n"
        f"{parts_xml}\n"
        "</score-partwise>\n"
    )


def _note_xml(step: str, octave: int, dur: int = 4, ntype: str = "quarter", voice: int = 1, staff: int = 1, nh: str | None = None) -> str:
    nh_el = f"<notehead>{nh}</notehead>" if nh else ""
    return (
        f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch>"
        f"<duration>{dur}</duration><voice>{voice}</voice><type>{ntype}</type>"
        f"{nh_el}<staff>{staff}</staff></note>"
    )


# ---------------------------------------------------------------------------
# 1. Visual <octave-shift> transposition (8va / 8vb / 15ma / 15mb)
# ---------------------------------------------------------------------------


def test_octave_shift_visual_transposition_all_four_types_and_roundtrip(tmp_path: Path) -> None:
    """8va (-7), 15ma (-14), 8vb (+7), 15mb (+14) visually shift staff_steps while preserving sounding pitches_info."""
    # G-2 bottom line = E4 (diatonic 30).
    # C5 = diatonic 35 -> raw step 5; C6 = 42 -> raw 12; C7 = 49 -> raw 19; C4 = 28 -> raw -2; C3 = 21 -> raw -9.
    xml = _xml_wrap(
        """
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><octave-shift type="down" size="8"/></direction-type></direction>
      """
        + _note_xml("C", 6)
        + """
      <direction><direction-type><octave-shift type="stop" size="8"/></direction-type></direction>
      <direction placement="above"><direction-type><octave-shift type="down" size="15"/></direction-type></direction>
      """
        + _note_xml("C", 7)
        + """
      <direction><direction-type><octave-shift type="stop" size="15"/></direction-type></direction>
      <direction placement="below"><direction-type><octave-shift type="up" size="8"/></direction-type></direction>
      """
        + _note_xml("C", 4)
        + """
      <direction><direction-type><octave-shift type="stop" size="8"/></direction-type></direction>
      <direction placement="below"><direction-type><octave-shift type="up" size="15"/></direction-type></direction>
      """
        + _note_xml("C", 3)
        + """
      <direction><direction-type><octave-shift type="stop" size="15"/></direction-type></direction>
    </measure>
    <measure number="2">
      """
        + _note_xml("C", 5)
        + _note_xml("C", 5)
        + _note_xml("C", 5)
        + _note_xml("C", 5)
        + """
    </measure>
  </part>
"""
    )
    xml_p = tmp_path / "ottava_all4.musicxml"
    xml_p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(xml_p)
    m1_notes = [ev for ev in score.parts[0].measures[0].events if isinstance(ev, musescore_compat.NoteEvent)]
    assert len(m1_notes) == 4
    # All 4 notes should visually land on C5 (staff_step == 5) after 8va/15ma/8vb/15mb transposition!
    assert [n.staff_steps[0] for n in m1_notes] == [5, 5, 5, 5]
    # Sounding pitches_info must remain exact (C6, C7, C4, C3) for lossless MusicXML round-trip
    assert [n.pitches_info[0] for n in m1_notes] == [("C", 6, 0), ("C", 7, 0), ("C", 4, 0), ("C", 3, 0)]

    # Measure 2 after stop must be unshifted (C5 -> step 5)
    m2_notes = [ev for ev in score.parts[0].measures[1].events if isinstance(ev, musescore_compat.NoteEvent)]
    assert [n.staff_steps[0] for n in m2_notes] == [5, 5, 5, 5]

    # Exported MusicXML must still contain sounding octaves 6, 7, 4, 3
    out_xml = tmp_path / "exported.musicxml"
    musescore_compat.export_score_to_musicxml(score, out_xml)
    exported = out_xml.read_text(encoding="utf-8")
    assert "<octave>6</octave>" in exported
    assert "<octave>7</octave>" in exported
    assert "<octave>3</octave>" in exported


def test_octave_shift_per_staff_isolation_and_multivoice_backup(tmp_path: Path) -> None:
    """Octave shift on Staff 1 shifts Voice 1 AND Voice 2 (after <backup>), without shifting Staff 2."""
    xml = _xml_wrap(
        """
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="above"><direction-type><octave-shift type="down" size="8"/></direction-type><staff>1</staff></direction>
      """
        + _note_xml("C", 6, dur=16, ntype="whole", voice=1, staff=1)
        + """
      <direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>1</staff></direction>
      <backup><duration>16</duration></backup>
      """
        + _note_xml("G", 5, dur=16, ntype="whole", voice=2, staff=1)
        + """
      <backup><duration>16</duration></backup>
      """
        + _note_xml("C", 3, dur=16, ntype="whole", voice=5, staff=2)
        + """
    </measure>
  </part>
"""
    )
    xml_p = tmp_path / "ottava_2staff.musicxml"
    xml_p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(xml_p)
    assert len(score.parts) == 2

    s1_notes = [ev for ev in score.parts[0].measures[0].events if isinstance(ev, musescore_compat.NoteEvent)]
    # Staff 1: Voice 1 C6 -> drawn as C5 (step 5); Voice 2 G5 (raw 9) -> drawn as G4 (step 2)
    by_voice = {n.voice: n.staff_steps[0] for n in s1_notes}
    assert by_voice[1] == 5
    assert by_voice[2] == 2

    # Staff 2 (bass clef F-4, bottom line G2=18): C3=21 -> step 3, unaffected by Staff 1 ottava
    s2_notes = [ev for ev in score.parts[1].measures[0].events if isinstance(ev, musescore_compat.NoteEvent)]
    assert s2_notes[0].staff_steps[0] == 3


# ---------------------------------------------------------------------------
# 2. Clef 15ma / 15mb (<clef-octave-change> +2 / -2)
# ---------------------------------------------------------------------------


def test_clef_15ma_15mb_parsing_and_glyph_rendering(tmp_path: Path) -> None:
    """<clef-octave-change> +2 / -2 maps to 15ma/15mb and renders '15' (not '8') above/below the clef."""
    xml = _xml_wrap(
        """
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <clef><sign>G</sign><line>2</line><clef-octave-change>2</clef-octave-change></clef>
      </attributes>
      """
        + _note_xml("E", 6, dur=16, ntype="whole")
        + """
    </measure>
    <measure number="2">
      <attributes>
        <clef><sign>G</sign><line>2</line><clef-octave-change>-2</clef-octave-change></clef>
      </attributes>
      """
        + _note_xml("E", 2, dur=16, ntype="whole")
        + """
    </measure>
  </part>
"""
    )
    xml_p = tmp_path / "clef_15.musicxml"
    xml_p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(xml_p)
    m1, m2 = score.parts[0].measures[0], score.parts[0].measures[1]
    assert m1.clef == "G-2-15ma"
    assert m2.clef == "G-2-15mb"
    assert musescore_compat.clef_octave_shift(m1.clef) == 2
    assert musescore_compat.clef_octave_shift(m2.clef) == -2
    assert musescore_compat.base_clef_code(m1.clef) == "G-2"
    assert musescore_compat.base_clef_code(m2.clef) == "G-2"
    # E6 on G-2-15ma bottom line = step 0; E2 on G-2-15mb bottom line = step 0
    assert m1.events[0].staff_steps == [0]
    assert m2.events[0].staff_steps == [0]

    # Structural clef parser must distinguish ±2 from ±1
    assert structural_glyphs._parse_clef_spec("G-2-15ma") == ("G", 2, 2)
    assert structural_glyphs._parse_clef_spec("G-2-15mb") == ("G", 2, -2)
    assert structural_glyphs._parse_clef_spec("G-2-8va") == ("G", 2, 1)
    assert structural_glyphs._parse_clef_spec("G-2-8vb") == ("G", 2, -1)

    # Render G-2-15ma vs G-2-8va and verify '15' above the clef differs and is wider than '8'
    st = dict(styles.get_style("baroque_quill_neat"))
    st["scorestroke_blend"] = 0.0
    sp = 20.0
    cx, yc = 120.0, 160.0

    def _render_clef_arr(clef_code: str) -> np.ndarray:
        c = StrokeCanvas(240, 320, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
        structural_glyphs.draw_clef_variant(
            c, cx, yc, sp, clef_code, "classic_engraved", st, np.random.default_rng(7), color_rgb=(0.05, 0.05, 0.05)
        )
        return c.to_uint8().astype(np.float32) / 255.0

    arr_plain = _render_clef_arr("G-2")
    arr_15ma = _render_clef_arr("G-2-15ma")
    arr_8va = _render_clef_arr("G-2-8va")
    arr_15mb = _render_clef_arr("G-2-15mb")
    arr_8vb = _render_clef_arr("G-2-8vb")

    # Isolate the octave numeral pixels above/below the clef by subtracting plain G-2 ink
    plain_ink = arr_plain.mean(axis=2) < 0.85
    # Region above G-clef (8va / 15ma)
    y_top0, y_top1 = int(yc - 5.2 * sp), int(yc - 2.6 * sp)
    mask_15ma = (arr_15ma[y_top0:y_top1, :].mean(axis=2) < 0.85) & ~plain_ink[y_top0:y_top1, :]
    mask_8va = (arr_8va[y_top0:y_top1, :].mean(axis=2) < 0.85) & ~plain_ink[y_top0:y_top1, :]
    assert mask_15ma.sum() > mask_8va.sum() * 1.25, "15ma should draw two digits ('15'), strictly more ink than '8'"
    xs_15ma = np.where(mask_15ma)[1]
    xs_8va = np.where(mask_8va)[1]
    w_15ma = float(np.percentile(xs_15ma, 98) - np.percentile(xs_15ma, 2))
    w_8va = float(np.percentile(xs_8va, 98) - np.percentile(xs_8va, 2))
    assert w_15ma > w_8va * 1.25

    # Region below G-clef (8vb / 15mb)
    y_bot0, y_bot1 = int(yc + 2.0 * sp), int(yc + 4.4 * sp)
    mask_15mb = (arr_15mb[y_bot0:y_bot1, :].mean(axis=2) < 0.85) & ~plain_ink[y_bot0:y_bot1, :]
    mask_8vb = (arr_8vb[y_bot0:y_bot1, :].mean(axis=2) < 0.85) & ~plain_ink[y_bot0:y_bot1, :]
    assert mask_15mb.sum() > mask_8vb.sum() * 1.25
    xs_15mb = np.where(mask_15mb)[1]
    xs_8vb = np.where(mask_8vb)[1]
    w_15mb = float(np.percentile(xs_15mb, 98) - np.percentile(xs_15mb, 2))
    w_8vb = float(np.percentile(xs_8vb, 98) - np.percentile(xs_8vb, 2))
    assert w_15mb > w_8vb * 1.25


# ---------------------------------------------------------------------------
# 3. Bold, clearly visible nh-slash noteheads
# ---------------------------------------------------------------------------


def test_slash_notehead_is_bold_and_clearly_visible() -> None:
    """Filled and hollow nh-slash noteheads must be bold (~1.0-1.2+ sp wide, ~1.5-2.0 sp tall), not hairlines."""
    st = dict(styles.get_style("modern_jazz_lead_sheet"))
    sp = 16.0
    for dk, min_ink_ratio in (("quarter", 0.55), ("half", 0.35)):
        c = StrokeCanvas(120, 120, bg_rgb=(1.0, 1.0, 1.0))
        glyph_variants.draw_notehead(
            canvas=c,
            duration_kind=dk,
            cx=60.0,
            cy=60.0,
            sp=sp,
            color_rgb=(0.05, 0.05, 0.05),
            style=st,
            rng=np.random.default_rng(11),
            notehead_shape="slash",
        )
        mask = (c.to_uint8().astype(np.float32) / 255.0).mean(axis=2) < 0.75
        ys, xs = np.where(mask)
        assert len(ys) > 0
        h_sp = float(ys.max() - ys.min()) / sp
        w_sp = float(xs.max() - xs.min()) / sp
        ink_area_sp2 = float(mask.sum()) / (sp * sp)
        assert 1.45 <= h_sp <= 2.35, f"Expected slash ({dk}) height ~1.5-2.0 sp, got {h_sp:.2f} sp"
        assert 0.95 <= w_sp <= 2.25, f"Expected slash ({dk}) width >= 1.0 sp, got {w_sp:.2f} sp"
        assert ink_area_sp2 >= min_ink_ratio, f"Slash ({dk}) too faint/hairline: {ink_area_sp2:.2f} sp^2"


# ---------------------------------------------------------------------------
# 4. mrep-2 / mrep-4 duplicate rendering
# ---------------------------------------------------------------------------


def test_plan_measure_repeat_anchors_groups_and_splits() -> None:
    """1-bar repeats draw per bar; 2-bar & 4-bar repeats draw ONCE per group on the center barline."""
    def _ms(vals: list[int]) -> list[SimpleNamespace]:
        return [SimpleNamespace(measure_repeat=v, multi_bar_rest=0) for v in vals]

    # 1-bar: every bar centered
    assert renderer._plan_measure_repeat_anchors(_ms([0, 1, 1, 0]), 0, 4) == {1: (1, False), 2: (1, False)}
    # 2-bar: single pair [1, 2] -> drawn ONCE at right barline of bar 1
    assert renderer._plan_measure_repeat_anchors(_ms([0, 2, 2, 0]), 0, 4) == {1: (2, True)}
    # Two consecutive 2-bar groups [0,1] and [2,3] -> drawn ONCE per pair
    assert renderer._plan_measure_repeat_anchors(_ms([2, 2, 2, 2]), 0, 4) == {0: (2, True), 2: (2, True)}
    # 4-bar: single quad [1, 2, 3, 4] -> drawn ONCE at right barline of bar 2 (between bars 2 & 3)
    assert renderer._plan_measure_repeat_anchors(_ms([0, 4, 4, 4, 4, 0]), 0, 6) == {2: (4, True)}
    # System break splitting a 2-bar repeat between bar 1 (sys0) and bar 2 (sys1):
    assert renderer._plan_measure_repeat_anchors(_ms([0, 2, 2, 0]), 0, 2) == {1: (2, False)}
    assert renderer._plan_measure_repeat_anchors(_ms([0, 2, 2, 0]), 2, 4) == {}


def test_mrep2_and_mrep4_render_once_per_group(tmp_path: Path) -> None:
    """Full render of a score with one 2-bar repeat and one 4-bar repeat draws exactly 2 repeat glyphs total."""
    xml = _xml_wrap(
        """
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      """
        + _note_xml("C", 5, dur=16, ntype="whole")
        + """
    </measure>
    <measure number="2">
      <attributes><measure-style><measure-repeat type="start">2</measure-repeat></measure-style></attributes>
      """
        + _note_xml("C", 5, dur=16, ntype="whole")
        + """
    </measure>
    <measure number="3">
      """
        + _note_xml("C", 5, dur=16, ntype="whole")
        + """
    </measure>
    <measure number="4">
      <attributes><measure-style><measure-repeat type="stop"/></measure-style></attributes>
      """
        + _note_xml("D", 5, dur=16, ntype="whole")
        + """
    </measure>
    <measure number="5">
      <attributes><measure-style><measure-repeat type="start">4</measure-repeat></measure-style></attributes>
      """
        + _note_xml("D", 5, dur=16, ntype="whole")
        + """
    </measure>
    <measure number="6">""" + _note_xml("D", 5, dur=16, ntype="whole") + """</measure>
    <measure number="7">""" + _note_xml("D", 5, dur=16, ntype="whole") + """</measure>
    <measure number="8">""" + _note_xml("D", 5, dur=16, ntype="whole") + """</measure>
    <measure number="9">
      <attributes><measure-style><measure-repeat type="stop"/></measure-style></attributes>
      """
        + _note_xml("E", 5, dur=16, ntype="whole")
        + """
    </measure>
  </part>
"""
    )
    xml_p = tmp_path / "mrep_2_4.musicxml"
    xml_p.write_text(xml, encoding="utf-8")
    out_png = tmp_path / "mrep_2_4.png"
    gt = renderer.render_score_handwritten(
        xml_p,
        "baroque_quill_neat",
        out_png,
        seed=42,
        page_w=1600,
        page_h=1200,
        clean_paper=True,
    )
    assert gt["layer3_counts"]["ditto_repeats"] == 2, (
        f"Expected 2 ditto_repeats (1 for mrep-2 + 1 for mrep-4), got {gt['layer3_counts']['ditto_repeats']}"
    )


# ---------------------------------------------------------------------------
# 5. Active clefs & key signatures drawn on Systems 2-6 by default
# ---------------------------------------------------------------------------


def test_systems_2_through_n_draw_clefs_and_keysigs_by_default(tmp_path: Path) -> None:
    """Multi-staff scores draw active clefs & key signatures on every system start (Systems 2+) by default."""
    measures_xml = []
    for m in range(1, 25):
        attrs = (
            "<attributes><divisions>4</divisions><key><fifths>2</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
            if m == 1
            else ""
        )
        measures_xml.append(
            f'<measure number="{m}">{attrs}'
            + _note_xml("A", 4, voice=1, staff=1) * 4
            + "<backup><duration>16</duration></backup>"
            + _note_xml("D", 3, voice=5, staff=2) * 4
            + "</measure>"
        )
    xml = _xml_wrap(f'<part id="P1">{"".join(measures_xml)}</part>')
    xml_p = tmp_path / "multistaff_sys2_6.musicxml"
    xml_p.write_text(xml, encoding="utf-8")

    # Verify all archival / landscape / historical profiles default omit_cont_header_prob to 0.0
    base_st = styles.get_style("mozart_flowing_cursive")
    for prof_st in (
        profile_resolver.resolve_page_and_expressive_profile(base_st, historical_clean=True),
        profile_resolver.apply_dense_landscape_profile(base_st),
        profile_resolver.apply_dense_archival_profile(base_st, layout_profile="dense_quartet"),
    ):
        assert float(prof_st["omit_cont_header_prob"]) == 0.0

    # Render multi-system multi-staff page with historical_clean=True across seeds that previously triggered omit
    out_png = tmp_path / "sys2_6.png"
    gt = renderer.render_score_handwritten(
        xml_p,
        "baroque_quill_neat",
        out_png,
        seed=13,
        page_w=1600,
        page_h=2200,
        clean_paper=True,
        historical_clean=True,
    )
    assert gt["omit_cont_header"] is False
    active_systems = [s for s in gt["systems"] if not s.get("is_blank_prerule", False)]
    assert len(active_systems) >= 3

    arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    # Every staff on Systems 2+ must have clear clef + 2-sharp key-signature ink in the left header zone
    for sys_i, sys_d in enumerate(active_systems[1:], start=1):
        for st_i, st_d in enumerate(sys_d["staves"]):
            sp = float(st_d["sp"])
            yc = float(st_d["y_center"])
            xl = float(st_d["x_left"])
            x0 = int(max(0, xl + sp * 0.4))
            x1 = int(min(arr.shape[1], xl + sp * 4.8))
            y0 = int(max(0, yc - sp * 3.0))
            y1 = int(min(arr.shape[0], yc + sp * 3.0))
            dark_px = int((arr[y0:y1, x0:x1].mean(axis=2) < 195.0).sum())
            # Staff lines alone cover ~5 * (x1 - x0) * 1px; clef + 2 sharps add substantial extra ink
            assert dark_px > int(6.5 * (x1 - x0)), (
                f"System {sys_i + 1} staff {st_i + 1} appears missing clef/key-sig ink (dark_px={dark_px})"
            )
