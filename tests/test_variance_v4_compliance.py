"""Comprehensive VARIANCE.md v4 strict compliance test suite (HWSimVar 01-10)."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from hw_score_sim import (
    glyph_variants,
    manuscript_marks,
    ml_export,
    modern_presets,
    musescore_compat,
    profile_resolver,
    renderer,
    stroke_engine,
    styles,
    unicode_text,
)


# ---------------------------------------------------------------------------
# Fixtures: MusicXML builders for v4 features
# ---------------------------------------------------------------------------

_RICH_V4_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>V4 Compliance Suite</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Guitar TAB</part-name></score-part>
    <score-part id="P2"><part-name>Piano</part-name></score-part>
    <score-part id="P3"><part-name>Drums</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>TAB</sign><line>5</line></clef>
        <staff-details><staff-lines>6</staff-lines></staff-details>
        <transpose><diatonic>0</diatonic><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <harmony>
        <root><root-step>G</root-step></root>
        <kind text="">major</kind>
        <frame>
          <frame-strings>6</frame-strings>
          <frame-frets>4</frame-frets>
          <first-fret>1</first-fret>
          <frame-note><string>6</string><fret>3</fret></frame-note>
          <frame-note><string>5</string><fret>2</fret></frame-note>
          <frame-note><string>1</string><fret>3</fret></frame-note>
        </frame>
      </harmony>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations>
          <technical>
            <string>1</string><fret>5</fret>
            <hammer-on number="1" type="start">H</hammer-on>
          </technical>
        </notations>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations>
          <technical>
            <string>1</string><fret>8</fret>
            <hammer-on number="1" type="stop"/>
            <bend><bend-alter>2</bend-alter></bend>
          </technical>
        </notations>
      </note>
      <note>
        <cue/>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><technical><string>2</string><fret>10</fret></technical></notations>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><technical><string>2</string><fret>12</fret></technical></notations>
      </note>
    </measure>
    <measure number="2">
      <attributes>
        <measure-style><measure-repeat type="start">1</measure-repeat></measure-style>
      </attributes>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>8</duration><type>whole</type>
      </note>
    </measure>
    <measure number="3">
      <attributes>
        <measure-style><multiple-rest>4</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>8</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type><pedal type="start" line="yes" sign="yes"/></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
        <notehead>diamond</notehead>
        <notations>
          <technical><harmonic/></technical>
          <articulations><breath-mark/></articulations>
        </notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><type>half</type>
        <notehead>slash</notehead>
        <notations>
          <articulations><caesura/></articulations>
        </notations>
      </note>
      <direction placement="below">
        <direction-type><pedal type="stop" line="yes" sign="yes"/></direction-type>
      </direction>
    </measure>
    <measure number="2">
      <note><rest measure="yes"/><duration>8</duration></note>
    </measure>
    <measure number="3">
      <note><rest measure="yes"/><duration>8</duration></note>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign><line>2</line></clef>
        <staff-details><staff-lines>5</staff-lines></staff-details>
      </attributes>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><type>half</type>
        <notehead>x</notehead>
      </note>
      <note>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>4</duration><type>half</type>
      </note>
    </measure>
    <measure number="2">
      <note><rest measure="yes"/><duration>8</duration></note>
    </measure>
    <measure number="3">
      <note><rest measure="yes"/><duration>8</duration></note>
    </measure>
  </part>
</score-partwise>
"""


# ---------------------------------------------------------------------------
# 1. musescore_compat: TAB, multi-rest, measure-repeat, cue, pedal, frame,
#    transpose, unpitched clef guard, part_indices cutaway, max_parts=24
# ---------------------------------------------------------------------------


def test_musescore_compat_v4_parsing_and_export(tmp_path: Path) -> None:
    xml_path = tmp_path / "v4_rich.musicxml"
    xml_path.write_text(_RICH_V4_MUSICXML, encoding="utf-8")

    score = musescore_compat.parse_score(xml_path)
    assert len(score.parts) == 3

    # Part 1: 6-line TAB, transpose, harmony<frame>, hopo, bend, cue, measure-repeat, multiple-rest
    p_tab = score.parts[0]
    assert p_tab.staff_lines == 6
    m1 = p_tab.measures[0]
    assert m1.clef == "T-6"
    assert m1.transpose == (0, 0, -1)
    assert len(m1.harmonies) == 1
    assert m1.harmonies[0].frame is not None
    assert m1.harmonies[0].frame.strings == 6
    assert len(m1.harmonies[0].frame.notes) == 3

    n0, n1, n2 = m1.events[0], m1.events[1], m1.events[2]
    assert isinstance(n0, musescore_compat.NoteEvent)
    assert n0.strings == [1] and n0.frets == [5]
    assert (1, "hammer-on") in n0.hopo_starts
    assert 1 in n1.hopo_stops
    assert n1.bends and n1.bends[0] is not None and n1.bends[0][0] == pytest.approx(2.0)
    assert n2.is_cue is True

    assert p_tab.measures[1].measure_repeat == 1
    assert p_tab.measures[2].multi_bar_rest == 4

    # Part 2: pedal span + noteheads + harmonic/breath-mark/caesura
    p_pno = score.parts[1]
    assert len(p_pno.pedals) == 1
    assert p_pno.pedals[0].kind == "sustain"
    p_m1 = p_pno.measures[0]
    assert "harmonic" in p_m1.events[0].articulations
    assert "breath-mark" in p_m1.events[0].articulations
    assert "caesura" in p_m1.events[1].articulations

    # Part 3: unpitched percussion clef guard
    p_drm = score.parts[2]
    assert p_drm.measures[0].clef.startswith("percussion")
    assert all(ev.unpitched for ev in p_drm.measures[0].events if isinstance(ev, musescore_compat.NoteEvent))

    # Export with part_indices cutaway (only parts 0 and 2)
    cut_xml = musescore_compat.export_score_to_musicxml(
        score,
        tmp_path / "cutaway.musicxml",
        measure_range=(0, 2),
        part_indices=[0, 2],
    )
    reparsed = musescore_compat.parse_score(cut_xml)
    assert len(reparsed.parts) == 2
    assert reparsed.parts[0].staff_lines == 6
    assert reparsed.parts[0].measures[1].measure_repeat == 1


def test_musescore_compat_and_renderer_max_parts_24(tmp_path: Path) -> None:
    parts = [
        musescore_compat.PartData(
            name=f"Inst{i + 1}",
            staff_index=i,
            measures=[
                musescore_compat.MeasureData(
                    number=1,
                    events=[musescore_compat.NoteEvent([4], [None], "whole")],
                )
            ],
        )
        for i in range(20)
    ]
    score = musescore_compat.ParsedScore(title="Orch20", source_path="<mem>", parts=parts)
    out_xml = musescore_compat.export_score_to_musicxml(score, tmp_path / "orch20.musicxml")
    reparsed = musescore_compat.parse_score(out_xml)
    assert len(reparsed.parts) == 20

    systems = renderer.layout_score_pages(score, page_w=1650, page_h=2400)
    assert len(systems) >= 1
    assert len(systems[0].staves) == 20
    assert systems[0].part_indices == list(range(20))


def test_conductor_52_parts_canvas_sizing_and_non_overlapping_staves(tmp_path: Path) -> None:
    parts = [
        musescore_compat.PartData(
            name=f"Inst{i + 1}",
            staff_index=i,
            measures=[
                musescore_compat.MeasureData(
                    number=1,
                    events=[musescore_compat.NoteEvent([4], [None], "whole")],
                ),
                musescore_compat.MeasureData(
                    number=2,
                    events=[musescore_compat.NoteEvent([5], [None], "whole")],
                ),
            ],
        )
        for i in range(52)
    ]
    score = musescore_compat.ParsedScore(title="Orch52", source_path="<mem>", parts=parts)
    out_xml = musescore_compat.export_score_to_musicxml(score, tmp_path / "orch52.musicxml")
    reparsed = musescore_compat.parse_score(out_xml)
    assert len(reparsed.parts) == 52

    cw, ch = renderer.resolve_conductor_page_size(52, 1650, 2200)
    assert ch >= 2900
    assert cw >= 1650

    systems = renderer.layout_score_pages(reparsed, page_w=cw, page_h=ch)
    assert len(systems) >= 1
    staves = systems[0].staves
    assert len(staves) == 52
    for a, b in zip(staves, staves[1:]):
        assert (b.y_center - a.y_center) >= (4.0 * a.sp + 2.0 * a.sp)

    out_png = tmp_path / "orch52.png"
    gt = renderer.render_score_handwritten(
        out_xml,
        "baroque_quill_neat",
        out_png,
        seed=77,
        page_w=1650,
        page_h=2200,
        clean_paper=True,
    )
    assert out_png.is_file()
    assert int(gt["page_h"]) == ch
    assert int(gt["page_w"]) == cw
    assert len(gt["systems"]) >= 1
    assert len(gt["systems"][0]["staves"]) == 52


# ---------------------------------------------------------------------------
# 2. ml_export: 12-key hw_meta, T1..T6 tiers, NFC normalization, fallback
# ---------------------------------------------------------------------------


def test_ml_export_12_key_hw_meta_tiers_nfc_and_fallback() -> None:
    assert ml_export.infer_instrumentation_tier(1) == "T1_solo"
    assert ml_export.infer_instrumentation_tier(2) == "T3_keyboard"
    assert ml_export.infer_instrumentation_tier(3) == "T5_ensemble"
    assert ml_export.infer_instrumentation_tier(4) == "T4_quartet_satb"
    assert ml_export.infer_instrumentation_tier(6) == "T5_ensemble"
    assert ml_export.infer_instrumentation_tier(12) == "T6_large_band_orch"
    assert ml_export.infer_instrumentation_tier(24) == "T7_20_32st"
    assert ml_export.infer_instrumentation_tier(40) == "T8_33_52st"

    # NFD decomposed accent in style_metadata must be NFC-normalized in build_hw_meta()
    nfd_name = unicodedata.normalize("NFD", "E\u0301tude_Scribe")
    meta_only = {
        "style": nfd_name,
        "era": "modern_20c_21c",
        "layer3_counts": {"harmonies": 2, "chord_frames": 1},
        "verso_bleed_alpha": 0.12,
        "style_metadata": {
            "preset_name": "modern_fineliner_jazz",
            "modern_preset": "modern_fineliner_jazz",
            "era_bucket": "contemporary_1960_2026",
            "subera": "contemporary_1960_2026",
            "substrate": "cream_manuscript",
            "paper_tone": "warm_cream",
            "binding": "wire_spiral_left",
            "implement": "fineliner",
            "nib_width_px": 2.4,
            "slant_deg": 7.5,
            "scribe_id": nfd_name,
            "is_tablet_stylus": False,
            "font_family": "all_caps_copyist",
        },
    }
    hw_meta = ml_export.build_hw_meta(meta_only, style_dict=None, photo_profile="phone_warm")
    canonical_12 = {
        "era_bucket",
        "substrate",
        "paper_tone",
        "binding",
        "implement",
        "nib_width_px",
        "slant_deg",
        "scribe_id",
        "has_harm",
        "is_tablet_stylus",
        "font_family",
        "photo_profile",
    }
    assert canonical_12.issubset(set(hw_meta.keys()))
    assert hw_meta["has_harm"] is True
    assert hw_meta["has_chord_frame"] is True
    assert hw_meta["has_verso_bleed"] is True
    assert hw_meta["photo_profile"] == "phone_warm"
    assert unicodedata.is_normalized("NFC", hw_meta["scribe_id"])


# ---------------------------------------------------------------------------
# 3. stroke_engine / structural_glyphs / glyph_variants
# ---------------------------------------------------------------------------


def test_stroke_engine_smooth_ink_dip_and_glyph_variants() -> None:
    rng = np.random.default_rng(123)
    canvas = stroke_engine.StrokeCanvas(320, 240, (0.98, 0.97, 0.94), rng=rng, non_periodic_tile=True)
    st = dict(styles.get_style("baroque_quill_neat"))
    st["ink_dip_period"] = 20

    # Smooth C1 ink dip curve returns (opacity_mult, extra_dropout)
    dips = [canvas.advance_ink_dip(st) for _ in range(45)]
    op_vals = [float(d[0]) for d in dips]
    drop_vals = [float(d[1]) for d in dips]
    assert all(0.60 <= v <= 1.12 for v in op_vals)
    assert all(0.0 <= v <= 0.25 for v in drop_vals)
    assert max(op_vals) - min(op_vals) > 0.20
    assert max(drop_vals) > 0.10

    # Distinct pixel renders for nh-slash, nh-diamond, nh-triangle, nh-square
    shapes = ("nh-slash", "nh-diamond", "nh-triangle", "nh-square")
    patches = {}
    for sh in shapes:
        c = stroke_engine.StrokeCanvas(80, 80, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
        glyph_variants.draw_notehead(c, "quarter", 40.0, 40.0, 14.0, (0.1, 0.1, 0.1), st, np.random.default_rng(7), notehead_shape=sh)
        patches[sh] = c.buf.copy()
        assert float(1.0 - patches[sh].mean()) > 0.003, f"{sh} rendered blank"
    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            diff = float(np.abs(patches[shapes[i]] - patches[shapes[j]]).mean())
            assert diff > 0.002, f"{shapes[i]} and {shapes[j]} look identical (diff={diff:.5f})"

    # TAB clef render (T-6) + 1/2/4-bar measure repeats + fret/hopo/bend/chord_frame
    c2 = stroke_engine.StrokeCanvas(320, 200, (1.0, 1.0, 1.0), rng=np.random.default_rng(9))
    glyph_variants.draw_clef(c2, "T-6", 35.0, 100.0, 14.0, (0.1, 0.1, 0.1), st, np.random.default_rng(9))
    for bars, cx in ((1, 90.0), (2, 140.0), (4, 195.0)):
        glyph_variants.draw_measure_repeat(c2, cx, 100.0, 14.0, bars, (0.1, 0.1, 0.1), st, np.random.default_rng(9))
    glyph_variants.draw_fret_number(c2, 12, 235.0, 100.0, 14.0, (0.1, 0.1, 0.1), (1.0, 1.0, 1.0), st, np.random.default_rng(9))
    glyph_variants.draw_hopo_arc(c2, 235.0, 92.0, 265.0, 92.0, "H", True, 14.0, (0.1, 0.1, 0.1), st, np.random.default_rng(9))
    glyph_variants.draw_bend_arrow(c2, 275.0, 100.0, 2.0, False, True, 14.0, (0.1, 0.1, 0.1), st, np.random.default_rng(9))
    frame = musescore_compat.ChordFrame(strings=6, frets=4, first_fret=1, notes=[(6, 3, None), (5, 2, None), (1, 3, None)])
    glyph_variants.draw_chord_frame(c2, frame, 260.0, 60.0, 12.0, (0.1, 0.1, 0.1), st, np.random.default_rng(9))
    assert float(1.0 - c2.buf.mean()) > 0.015


# ---------------------------------------------------------------------------
# 4. modern_presets / profile_resolver / manuscript_marks / unicode_text
# ---------------------------------------------------------------------------


def test_presets_profile_resolver_marks_and_unicode_v4() -> None:
    # Tablet stylus weight > 0 (actually sampled by sample_modern_preset)
    sampled_names = [modern_presets.sample_modern_preset(seed=1000 + i, jitter=False)["modern_preset"] for i in range(300)]
    assert sampled_names.count("modern_tablet_stylus") >= 5

    # Archival contrast / ink_dip_period de-clamped + book_gutter_shadow preserved
    base_st = dict(styles.get_style("beethoven_hurried_autograph"))
    base_st["paper_binding_mode"] = "book_gutter_shadow_left"
    base_st["ink_dip_period"] = 0
    san = profile_resolver.sanitize_historical_clean_style(base_st)
    assert san["ink_dip_period"] >= 18

    da = profile_resolver.apply_dense_archival_profile(base_st, layout_profile="compact_12")
    assert da["paper_binding_mode"] == "book_gutter_shadow_left"
    sc = profile_resolver.apply_scan_ink_profile(base_st)
    assert sc["paper_binding_mode"] == "book_gutter_shadow_left"

    # allow_non_gt_text=False -> ZERO stealth [vi- / -de] / OUT text leaks
    c_mk = stroke_engine.StrokeCanvas(900, 600, (0.95, 0.93, 0.89), rng=np.random.default_rng(17))
    marks_out: list = []
    mk_style = dict(styles.get_style("beethoven_hurried_autograph"))
    mk_style.update(
        {
            "overlay_density": 0.9,
            "annotation_persona": "orchestral_conductor",
            "cancellation_prob": 1.0,
            "caret_callout_prob": 1.0,
        }
    )
    dummy_sys = [
        renderer.SystemLayout(
            system_index=0,
            measure_start=0,
            measure_end=4,
            x_left=80.0,
            x_right=820.0,
            bar_x_bounds=[(80.0, 265.0), (265.0, 450.0), (450.0, 635.0), (635.0, 820.0)],
            staves=[
                renderer.StaffLayout(
                    part_index=0, part_name="P1", brace_group=None,
                    x_left=80.0, x_right=820.0, y_center=180.0, sp=12.0,
                )
            ],
            is_blank_prerule=False,
            part_indices=[0],
        )
    ]
    manuscript_marks.apply_post_notation_manuscript_marks(
        c_mk, dummy_sys, mk_style, np.random.default_rng(17), marks_out,
        clean_paper=False, allow_non_gt_text=False,
    )
    for m in marks_out:
        if m.get("layer") != "measure_numbers":
            assert m.get("text") is None, f"Non-GT text leak: {m}"

    # Multi-font OFL permutation for Cyrillic & Greek varies across seeds
    cyr_firsts = {unicode_text.permute_script_fonts("cyrillic", seed=s, strict_open_fonts=True)[0] for s in range(30)}
    grk_firsts = {unicode_text.permute_script_fonts("greek", seed=s, strict_open_fonts=True)[0] for s in range(30)}
    assert len(cyr_firsts) >= 2, f"Cyrillic OFL fonts collapsed to 1: {cyr_firsts}"
    assert len(grk_firsts) >= 2, f"Greek OFL fonts collapsed to 1: {grk_firsts}"


# ---------------------------------------------------------------------------
# 5. renderer.py end-to-end: style_metadata, non_periodic_tile=True default,
#    is_tablet_stylus guard, rich TAB/cue/pedal/frame/measure-repeat render
# ---------------------------------------------------------------------------


def test_renderer_v4_end_to_end_and_tablet_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xml_path = tmp_path / "v4_e2e.musicxml"
    xml_path.write_text(_RICH_V4_MUSICXML, encoding="utf-8")

    # 1. Default render emits style_metadata, non_periodic_tile=True, chord_frames, part_indices
    out_png = tmp_path / "e2e_default.png"
    gt = renderer.render_score_handwritten(
        xml_path,
        modern_presets.get_modern_preset("modern_fineliner_jazz", seed=42, jitter=True),
        out_png,
        seed=42,
        page_w=1200,
        page_h=1500,
    )
    assert out_png.exists()
    assert "style_metadata" in gt
    sm = gt["style_metadata"]
    assert sm["non_periodic_tile"] is True
    assert sm["preset_name"] == "modern_fineliner_jazz"
    assert gt["layer3_counts"]["chord_frames"] >= 1
    assert gt["layer3_counts"]["ditto_repeats"] >= 1
    assert gt["systems"][0]["part_indices"] == [0, 1, 2]
    assert gt["systems"][0]["staves"][0]["staff_lines"] == 6

    # build_hw_meta works from gt payload alone (style_metadata fallback)
    hw_meta = ml_export.build_hw_meta(gt)
    assert hw_meta["has_chord_frame"] is True
    assert hw_meta["has_harm"] is True
    assert "fineliner" in hw_meta["implement"]

    # 2. Tablet stylus guard skips apply_pre_ink_manuscript_layers
    pre_ink_calls = []
    orig_pre = manuscript_marks.apply_pre_ink_manuscript_layers

    def _spy_pre(*args, **kwargs):
        pre_ink_calls.append(1)
        return orig_pre(*args, **kwargs)

    monkeypatch.setattr(manuscript_marks, "apply_pre_ink_manuscript_layers", _spy_pre)
    tab_style = modern_presets.get_modern_preset("modern_tablet_stylus", seed=55, jitter=True)
    gt_tab = renderer.render_score_handwritten(
        xml_path,
        tab_style,
        tmp_path / "e2e_tablet.png",
        seed=55,
        page_w=1000,
        page_h=1200,
    )
    assert len(pre_ink_calls) == 0, "apply_pre_ink_manuscript_layers must be skipped on tablet stylus pages"
    assert gt_tab["style_metadata"]["is_tablet_stylus"] is True
