"""Targeted regression tests for V8-04 blind-review fixes in hw-score-sim."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from hw_score_sim import (
    cli,
    expressive_glyphs,
    layout_quirks,
    manuscript_marks,
    ml_export,
    modern_presets,
    musescore_compat,
    renderer,
    stroke_engine,
    styles,
)
from hw_score_sim.stroke_engine import StrokeCanvas


_MULTI_SYSTEM_JAZZ_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>V8-04 Jazz Review</work-title></work>
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>C</root-step></root><kind>major-seventh</kind><bass><bass-step>G</bass-step></bass></harmony>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>F</root-step></root><kind>minor</kind><bass><bass-step>A</bass-step><bass-alter>-1</bass-alter></bass></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="5">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="6">
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def test_sample_v70_variance_options_guards_historical_eras_and_romantic_copyist() -> None:
    rng = np.random.default_rng(123)
    rom = dict(styles.get_style("romantic_copyist_oblong"))
    rom.pop("omit_cont_header_prob", None)
    opts_rom = styles.sample_v70_variance_options(rom, rng)
    assert opts_rom["omit_cont_header_prob"] == 0.0

    for hist_era in ("baroque", "classical", "romantic", "18c", "19c", "archival", "renaissance"):
        st_hist = {"name": f"{hist_era}_copyist_hand", "era": hist_era}
        opts_h = styles.sample_v70_variance_options(st_hist, np.random.default_rng(9))
        assert opts_h["omit_cont_header_prob"] == 0.0

    for jazz_name in ("jazz_copyist_chart", "all_caps_copyist_lead", "modern_jazz_lead_sheet"):
        st_j = {"name": jazz_name, "era": "20c_21c"}
        opts_j = styles.sample_v70_variance_options(st_j, np.random.default_rng(11))
        assert 0.08 <= opts_j["omit_cont_header_prob"] <= 0.15


def test_explicit_zero_omit_cont_header_prob_respected(tmp_path: Path) -> None:
    xml_path = tmp_path / "jazz_explicit_zero.musicxml"
    xml_path.write_text(_MULTI_SYSTEM_JAZZ_XML, encoding="utf-8")
    st = dict(modern_presets.get_jazz_leadsheet_preset(seed=17, jitter=False))
    st["omit_cont_header_prob"] = 0.0

    # Force layout into 2+ systems via narrow width and verify continuation headers are NOT omitted.
    for seed in (1, 2, 3, 4, 5):
        gt = renderer.render_score_handwritten(
            xml_path,
            st,
            tmp_path / f"out_{seed}.png",
            seed=seed,
            page_w=700,
            page_h=1200,
            clean_paper=True,
        )
        assert gt["omit_cont_header_prob"] == 0.0
        assert gt["omit_cont_header"] is False


def test_build_var10_delta_chord_and_punch_binding() -> None:
    meta_delta = {
        "page_w": 1200,
        "page_h": 1600,
        "era": "20c_21c",
        "systems": [{"is_blank_prerule": False, "staves": [{}]}],
        "prose_boxes": [
            {"class_name": "chord_symbol", "text": "C\u03947", "x0": 10.0, "y0": 10.0, "x1": 50.0, "y1": 30.0},
            {"class_name": "verbal_directive_comment", "text": "play C\u03947 softly", "x0": 10.0, "y0": 40.0, "x1": 120.0, "y1": 60.0},
        ],
    }
    v10 = ml_export.build_var10(meta_delta, {"modern_preset": "jazz_leadsheet"}, hw_meta={"binding": "three_hole_punch", "substrate": "bright_white"})
    assert v10["font_script"] == "hw_script"
    assert v10["media_binding"] == "spiral_3ring"

    v10_euro = ml_export.build_var10(meta_delta, {"modern_preset": "jazz_leadsheet"}, hw_meta={"binding": "two_hole_euro", "substrate": "bright_white"})
    assert v10_euro["media_binding"] == "spiral_3ring"

    v10_spiral_sub = ml_export.build_var10(meta_delta, {"modern_preset": "student_notebook"}, hw_meta={"binding": "none", "substrate": "spiral_notebook"})
    assert v10_spiral_sub["media_binding"] == "spiral_3ring"

    meta_greek = {
        "page_w": 1200,
        "page_h": 1600,
        "systems": [{"is_blank_prerule": False, "staves": [{}]}],
        "prose_boxes": [
            {"class_name": "title", "text": "\u0391\u03b8\u03ae\u03bd\u03b1", "x0": 10.0, "y0": 10.0, "x1": 80.0, "y1": 30.0},
        ],
    }
    assert ml_export.build_var10(meta_greek)["font_script"] == "nonlatin_unicode"


def test_unified_prose_gt_boxes_excludes_ottava_and_pedal() -> None:
    assert manuscript_marks.PROSE_LAYOUT_CLASSES is ml_export.PROSE_LAYOUT_CLASSES
    assert manuscript_marks.map_prose_layout_class is ml_export.map_prose_layout_class
    assert manuscript_marks._EXCLUDED_NON_PROSE_TAGS is ml_export._EXCLUDED_NON_PROSE_TAGS

    boxes = [
        {"class_name": "title_header", "text": "Nocturne", "x0": 100.0, "y0": 40.0, "x1": 400.0, "y1": 80.0},
        {"class_name": "expression_text", "text": "dolce", "x0": 100.0, "y0": 120.0, "x1": 180.0, "y1": 145.0},
        {"class_name": "ottava_label", "text": "8va", "x0": 200.0, "y0": 100.0, "x1": 240.0, "y1": 120.0},
        {"class_name": "pedal_text", "text": "Ped.", "x0": 200.0, "y0": 320.0, "x1": 250.0, "y1": 345.0},
        {"class_name": "chord_symbol", "text": "Cm7", "x0": 300.0, "y0": 100.0, "x1": 350.0, "y1": 125.0},
        {"class_name": "figured_bass", "text": "6/4", "x0": 300.0, "y0": 320.0, "x1": 340.0, "y1": 350.0},
        {"class_name": "navigation_mark", "text": "D.C. al Fine", "x0": 420.0, "y0": 100.0, "x1": 520.0, "y1": 125.0},
    ]
    canon = manuscript_marks.canonicalize_prose_gt_boxes(boxes)
    exported = ml_export.export_prose_gt_boxes(boxes, page_w=1000, page_h=1200)
    assert [b["class_name"] for b in canon] == ["title", "verbal_directive_comment"]
    assert [b["class_name"] for b in exported] == ["title", "verbal_directive_comment"]
    assert [b["text"] for b in exported] == ["Nocturne", "dolce"]


def test_resolve_note_stem_dir_grace_and_polyphonic_voice_parity(tmp_path: Path) -> None:
    grace_high = musescore_compat.NoteEvent(
        staff_steps=[8], accidentals=[None], duration_kind="eighth", beat_offset=0.0, stem_dir=-1, is_grace=True
    )
    assert renderer._resolve_note_stem_dir(
        grace_high,
        beam_group_dir={},
        eff_bg=None,
        is_percussion=False,
        has_multi_voice=False,
        n_staff_lines=5,
        center_step=4.0,
        force_grace_up=True,
    ) == 1

    # Non-percussion polyphonic measure with unset stem_dir uses voice parity (v1=+1, v2=-1)
    v1_high = musescore_compat.NoteEvent(
        staff_steps=[7], accidentals=[None], duration_kind="quarter", beat_offset=0.0, stem_dir=0, voice=1
    )
    v2_low = musescore_compat.NoteEvent(
        staff_steps=[1], accidentals=[None], duration_kind="quarter", beat_offset=0.0, stem_dir=0, voice=2
    )
    assert renderer._resolve_note_stem_dir(
        v1_high, beam_group_dir={}, eff_bg=None, is_percussion=False, has_multi_voice=True, n_staff_lines=5, center_step=4.0
    ) == 1
    assert renderer._resolve_note_stem_dir(
        v2_low, beam_group_dir={}, eff_bg=None, is_percussion=False, has_multi_voice=True, n_staff_lines=5, center_step=4.0
    ) == -1

    # End-to-end motor_sampler receives force_grace_up=+1 and mixed beam_group stem_dir=-1
    ev_grace = musescore_compat.NoteEvent(
        staff_steps=[7], accidentals=[None], duration_kind="eighth", beat_offset=0.0, stem_dir=-1, is_grace=True
    )
    ev_b0 = musescore_compat.NoteEvent(
        staff_steps=[2], accidentals=[None], duration_kind="eighth", beat_offset=0.0, beam_group=1, stem_dir=0, voice=1
    )
    ev_b1 = musescore_compat.NoteEvent(
        staff_steps=[3], accidentals=[None], duration_kind="eighth", beat_offset=0.5, beam_group=1, stem_dir=-1, voice=1
    )
    meas = musescore_compat.MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=[ev_grace, ev_b0, ev_b1])
    score = musescore_compat.ParsedScore(
        title="Motor Parity",
        source_path="<inline>",
        parts=[musescore_compat.PartData(name="P1", staff_index=0, measures=[meas])],
    )
    captured_contexts: list[list[dict]] = []
    from hw_score_sim import mung_conditional_sampler

    orig_sampler_cls = mung_conditional_sampler.BiomechanicalMotorSampler

    class _SpySampler(orig_sampler_cls):  # type: ignore[misc]
        def sample_sequence(self, contexts, rng=None):
            captured_contexts.append(list(contexts))
            return super().sample_sequence(contexts, rng=rng)

    st = dict(styles.get_style("beethoven_hurried_autograph"), use_motor_sampler=True)
    with mock.patch.object(mung_conditional_sampler, "BiomechanicalMotorSampler", _SpySampler):
        renderer.render_score_handwritten(score, st, tmp_path / "motor_parity.png", seed=7, page_w=800, page_h=450)
    assert captured_contexts
    ctxs = captured_contexts[0]
    assert ctxs[0]["stem_dir"] == 1
    assert ctxs[1]["stem_dir"] == -1
    assert ctxs[2]["stem_dir"] == -1


def test_format_volta_label_volta_hook_shape_and_validate_style() -> None:
    rng = np.random.default_rng(5)
    assert expressive_glyphs.format_volta_label("1.", {"volta_label_format": "bare"}, rng) == "1"
    assert expressive_glyphs.format_volta_label("2", {"volta_label_format": "ordinal"}, rng) == "2nd"
    assert expressive_glyphs.format_volta_label("1.", {"volta_label_format": "dot"}, rng) == "1."
    assert expressive_glyphs.format_volta_label("1-3.", {"volta_label_format": "range_bare"}, rng) == "1-3"
    assert expressive_glyphs.format_volta_label("1,2", {"volta_label_format": "comma_dot"}, rng) == "1, 2."

    base_st = styles.get_style("baroque_quill_neat")
    for hk in ("flared", "chamfered"):
        spec = dict(base_st, volta_hook_style=hk)
        validated = styles.validate_style(spec, name=f"test_{hk}")
        assert validated["volta_hook_style"] == hk

    def _draw_with_shape(shape: str) -> np.ndarray:
        c = StrokeCanvas(260, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
        st = dict(styles.get_style("baroque_quill_neat"), volta_hook_style="classic", volta_hook_shape=shape)
        expressive_glyphs.draw_volta_variant(
            c, 30.0, 220.0, 35.0, "1.", True, True, 16.0, (0.0, 0.0, 0.0), st,
            np.random.default_rng(3),
            text_fn=lambda s, x, y, sz: None,
            archetype="classic_open_right",
        )
        return c.to_uint8()

    img_straight = _draw_with_shape("straight")
    img_flared = _draw_with_shape("flared")
    img_chamfered = _draw_with_shape("chamfered")
    assert not np.array_equal(img_straight, img_flared)
    assert not np.array_equal(img_straight, img_chamfered)
    assert not np.array_equal(img_flared, img_chamfered)


def test_tuplet_note_unit_prob() -> None:
    st_off = dict(styles.get_style("baroque_quill_neat"), tuplet_note_unit_prob=0.0)
    st_on = dict(styles.get_style("baroque_quill_neat"), tuplet_note_unit_prob=1.0)
    c_off = StrokeCanvas(260, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    c_on = StrokeCanvas(260, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    expressive_glyphs.draw_tuplet_variant(
        c_off, 30.0, 70.0, 220.0, 70.0, 3, True, 16.0, (0.0, 0.0, 0.0), st_off,
        np.random.default_rng(9), archetype="ratio_colon_bracket", normal_num=2,
    )
    expressive_glyphs.draw_tuplet_variant(
        c_on, 30.0, 70.0, 220.0, 70.0, 3, True, 16.0, (0.0, 0.0, 0.0), st_on,
        np.random.default_rng(9), archetype="ratio_colon_bracket", normal_num=2,
    )
    assert not np.array_equal(c_off.to_uint8(), c_on.to_uint8())


def test_two_hole_euro_and_spiral_notebook_hole_exclusion() -> None:
    w, h = 400, 600
    base = {
        "paper_rgb": (0.98, 0.98, 0.98),
        "paper_grain": 0.0,
        "paper_mottle": 0.0,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
        "stain_prob": 0.0,
        "paper_type": "spiral_notebook",
    }
    img_euro = layout_quirks.make_manuscript_paper(w, h, dict(base, paper_binding_mode="two_hole_euro"), np.random.default_rng(2))
    img_3hole = layout_quirks.make_manuscript_paper(w, h, dict(base, paper_binding_mode="three_hole_punch"), np.random.default_rng(2))

    # Left spiral-notebook small punch holes sit at x ~= 0.025*w = 10 px, y ~= 0.083*h = 50 px
    # whereas two_hole_euro sits at y=0.35h,0.65h and three_hole_punch sits at y=0.14h,0.50h,0.86h.
    # Verify y=50 px near left edge has NO dark spiral punch hole when two_hole_euro or three_hole_punch is active.
    assert float(img_euro[int(h * 0.083), int(w * 0.025)].mean()) > 0.65
    assert float(img_3hole[int(h * 0.083), int(w * 0.025)].mean()) > 0.65
    # Verify two_hole_euro punches dark holes at y=0.35h and y=0.65h (x=0.032w) and NOT at y=0.50h
    hx = int(round(w * 0.032))
    assert float(img_euro[int(h * 0.35), hx].mean()) < 0.35
    assert float(img_euro[int(h * 0.65), hx].mean()) < 0.35
    assert float(img_euro[int(h * 0.50), hx].mean()) > 0.65


def test_gel_pen_and_student_notebook_render_cleanly() -> None:
    for preset_name in ("gel_pen", "student_notebook"):
        st = modern_presets.get_modern_preset(preset_name, seed=21, jitter=False)
        sample = ml_export.render_sample(_MULTI_SYSTEM_JAZZ_XML, st, seed=21, page_w=900, page_h=1200)
        assert sample.image.size == (900, 1200)
        assert sample.meta["var10"]["era"] == "contemporary_1960_2026"


def test_inline_chord_slash_layout_and_diag_slash_skyline_height(tmp_path: Path) -> None:
    sp = 16.0
    jazz_inline = dict(modern_presets.get_jazz_leadsheet_preset(seed=17, jitter=False), chord_slash_layout="inline")
    with mock.patch.object(
        expressive_glyphs,
        "draw_stacked_diagonal_slash_chord",
        wraps=expressive_glyphs.draw_stacked_diagonal_slash_chord,
    ) as spy_diag:
        renderer._draw_harmony_symbol(
            StrokeCanvas(240, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(11)),
            stroke_engine,
            "C#-9/F#",
            30.0,
            62.0,
            sp,
            (0.0, 0.0, 0.0),
            jazz_inline,
            np.random.default_rng(13),
        )
        assert spy_diag.call_count == 0

    # Render stacked diagonal slash-bass chord alongside a tempo mark on the same measure
    # and verify StaffSkyline reserves >= 2.4 * sp height (no overlap between chord & tempo boxes).
    xml_overlap = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><words>Medium Swing q = 132</words></direction-type></direction>
      <harmony><root><root-step>C</root-step></root><kind>minor-ninth</kind><bass><bass-step>F</bass-step><bass-alter>1</bass-alter></bass></harmony>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_overlap_path = tmp_path / "diag_skyline.musicxml"
    xml_overlap_path.write_text(xml_overlap, encoding="utf-8")
    jazz_auto = modern_presets.get_jazz_leadsheet_preset(seed=17, jitter=False)
    jazz_auto.pop("chord_slash_layout", None)
    gt = renderer.render_score_handwritten(
        xml_overlap_path, jazz_auto, tmp_path / "diag_skyline.png", seed=17, page_w=1000, page_h=650, clean_paper=True
    )
    chords = [b for b in gt["prose_boxes"] if b["class_name"] == "chord_symbol"]
    tempos = [b for b in gt["prose_boxes"] if b["class_name"] == "tempo_marking"]
    assert chords and tempos
    c_box = chords[0]
    t_box = tempos[0]
    x_overlap = min(c_box["x1"], t_box["x1"]) - max(c_box["x0"], t_box["x0"])
    y_overlap = min(c_box["y1"], t_box["y1"]) - max(c_box["y0"], t_box["y0"])
    assert not (x_overlap > 2.0 and y_overlap > 2.0)


def test_26_staff_multi_verse_intra_gap_fits_within_page(tmp_path: Path) -> None:
    parts = []
    for p_i in range(26):
        lyrics = [(1, "la"), (2, "le"), (3, "li")] if p_i < 4 else []
        ev = musescore_compat.NoteEvent(
            staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, lyrics=lyrics
        )
        meas = musescore_compat.MeasureData(number=1, clef="G-2", key_fifths=0, time_sig=(4, 4), events=[ev])
        parts.append(musescore_compat.PartData(name=f"P{p_i + 1}", staff_index=p_i, measures=[meas]))
    score = musescore_compat.ParsedScore(title="26st Multi-Verse", source_path="<inline>", parts=parts)
    gt = renderer.render_score_handwritten(
        score, "beethoven_hurried_autograph", tmp_path / "26st.png", seed=42, page_w=1650, page_h=2200, clean_paper=True
    )
    page_h = float(gt["page_h"])
    for sys_gt in gt["systems"]:
        if sys_gt.get("is_blank_prerule"):
            continue
        for st_gt in sys_gt["staves"]:
            assert float(st_gt["y_center"]) + 2.0 * float(st_gt["sp"]) <= page_h


def test_cli_explicit_styles_and_styles_all_without_modern_ratio(tmp_path: Path) -> None:
    xml_path = tmp_path / "cli_explicit.musicxml"
    xml_path.write_text(_MULTI_SYSTEM_JAZZ_XML, encoding="utf-8")

    # Explicit --styles matching the old default_styles_arg must render those exact 3 styles (not 5 sampler draws)
    out_exp = tmp_path / "out_exp"
    rc = cli.main(
        [
            "--input", str(xml_path),
            "--out-dir", str(out_exp),
            "--styles", "beethoven_hurried_autograph,debussy_pencil_sketch,student_ballpoint_blue",
            "--page-w", "600",
            "--page-h", "800",
            "--clean-paper",
        ]
    )
    assert rc == 0
    assert sorted(p.name for p in out_exp.glob("*.png")) == [
        "cli_explicit__beethoven_hurried_autograph.png",
        "cli_explicit__debussy_pencil_sketch.png",
        "cli_explicit__student_ballpoint_blue.png",
    ]

    # --styles all without --modern-era-ratio must NOT hijack into ScribeSampler;
    # verify render_specs length equals all registered + modern preset styles via mock.
    rendered_names: list[str] = []

    def _fake_render(*, style_name, out_png, **_kwargs):
        rendered_names.append(Path(out_png).stem)
        return {"systems": []}

    with mock.patch.object(renderer, "render_score_handwritten", side_effect=_fake_render):
        rc_all = cli.main(
            [
                "--input", str(xml_path),
                "--out-dir", str(tmp_path / "out_all"),
                "--styles", "all",
                "--clean-paper",
            ]
        )
    assert rc_all == 0
    expected_styles = set(styles.list_styles()) | set(modern_presets.MODERN_PRESET_NAMES)
    assert len(rendered_names) == len(expected_styles)
