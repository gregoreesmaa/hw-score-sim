"""Regression tests for Real Book 6th Ed. jazz chord shorthand, superscripts, and volta+chord layout."""

from __future__ import annotations

import numpy as np

from hw_score_sim import modern_presets, renderer, styles
from hw_score_sim.renderer import render_score_handwritten


def test_realbook_minus_dialect_formats_autumn_leaves_chords():
    fmt = renderer._format_chord_shorthand_dialect
    assert fmt("Am7", "realbook_minus") == "A-7"
    assert fmt("D7", "realbook_minus") == "D7"
    assert fmt("Gmaj7", "realbook_minus") == "Gmaj7"
    assert fmt("Cmaj7", "realbook_minus") == "Cmaj7"
    assert fmt("F#m7b5", "realbook_minus") == "F#-7b5"
    assert fmt("F#ø7", "realbook_minus") == "F#-7b5"
    assert fmt("B7b9", "realbook_minus") == "B7b9"
    assert fmt("Em", "realbook_minus") == "E-"
    assert fmt("Dm7/G", "realbook_minus") == "D-7/G"
    assert fmt("BbΔ7", "realbook_minus") == "Bbmaj7"


def test_split_chord_superscript_separates_base_ext_bass():
    split = renderer._split_chord_superscript
    assert split("A-7") == ("A-", "7", "")
    assert split("F#-7b5") == ("F#-", "7b5", "")
    assert split("Gmaj7") == ("G", "maj7", "")
    assert split("B7b9") == ("B", "7b9", "")
    assert split("E-7/G") == ("E-", "7", "/G")
    assert split("E-") == ("E-", "", "")


def test_jazz_leadsheet_jitter_includes_melody_noteheads_and_realbook_dialects():
    dialects = set()
    noteheads = set()
    sup_probs = []
    for s in range(30):
        st = modern_presets.get_jazz_leadsheet_preset(seed=100 + s, jitter=True)
        validated = styles.validate_style(st, name="jazz_leadsheet")
        assert validated["notehead_archetype"] in styles.NOTEHEAD_ARCHETYPES
        dialects.add(st["chord_shorthand_dialect"])
        noteheads.add(st["notehead_archetype"])
        sup_probs.append(st["chord_superscript_prob"])
    assert "realbook_minus" in dialects
    assert any(a in noteheads for a in ("oval", "compact", "broad_nib_lozenge", "teardrop"))
    assert "slash" in noteheads
    assert min(sup_probs) >= 0.70


def test_render_autumn_leaves_style_chords_with_voltas_and_2_chords_per_bar(tmp_path):
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>Autumn Leaves</work-title></work>
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="1">
      <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>
      <harmony><root><root-step>A</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><tie type="start"/><voice>1</voice><type>whole</type><notations><tied type="start"/></notations></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <harmony><root><root-step>B</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><tie type="stop"/><voice>1</voice><type>quarter</type><notations><tied type="stop"/></notations></note>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
      <note><pitch><step>D</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="3">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <harmony><root><root-step>E</root-step></root><kind text="m7">minor-seventh</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>A</root-step></root><kind text="7">dominant</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="2" type="discontinue"/></barline>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "autumn.musicxml"
    xml_path.write_text(xml, encoding="utf-8")

    st = modern_presets.get_jazz_leadsheet_preset(seed=7, jitter=True)
    st["chord_shorthand_dialect"] = "realbook_minus"
    st["chord_superscript_prob"] = 1.0
    out_png = tmp_path / "autumn_test.png"
    gt = render_score_handwritten(
        score_path=xml_path,
        style_name=st,
        out_png=out_png,
        seed=7,
        page_w=1200,
        page_h=700,
        substrate_mode="clean_for_degrade",
    )
    assert out_png.exists() and out_png.stat().st_size > 5000
    assert gt["layer3_counts"]["harmonies"] == 4
    chords = [b["text"] for b in gt.get("prose_boxes", []) if b.get("class_name") == "chord_symbol"]
    assert "A-7" in chords
    assert "B7" in chords
    assert "E-7" in chords
    assert "A7" in chords
    st2 = styles.sample_random_scribe(np.random.default_rng(123))
    assert st2["chord_shorthand_dialect"] in ("standard", "realbook_minus", "realbook_symbol", "berklee_jazz", "studio_compact")


def test_v5_chords_metronomes_tempos_and_voltas_across_fonts(tmp_path):
    """Verify v5 chord dialects/superscripts/N.C., metronome equations/ca./ranges, and open/hooked voltas."""
    from hw_score_sim import expressive_glyphs, musescore_compat, stroke_engine

    # 1. N.C. parsing + no duplicate degree suffix when kind@text already contains alteration
    xml_chords = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <direction placement="above">
        <direction-type><words>(MED. JAZZ)</words></direction-type>
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>ca. 96</per-minute></metronome></direction-type>
      </direction>
      <harmony><root><root-step text="">C</root-step></root><kind text="N.C.">none</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>B</root-step></root><kind text="7b9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <direction placement="above">
        <direction-type><words>Allegro</words></direction-type>
        <direction-type><metronome><beat-unit>half</beat-unit><per-minute>60</per-minute></metronome></direction-type>
      </direction>
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="ø7">half-diminished</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>D</root-step></root><kind text="7">dominant</kind><degree><degree-value>11</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="Δ7">major-seventh</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="">major</kind><bass><bass-step>E</bass-step></bass></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <barline location="right"><ending number="2" type="discontinue"/></barline>
    </measure>
    <measure number="3">
      <direction placement="above">
        <direction-type><words>Andante</words></direction-type>
        <direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>84</per-minute></metronome></direction-type>
      </direction>
      <harmony><root><root-step>G</root-step></root><kind text="7alt">dominant</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="6/9">major-sixth</kind></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="4">
      <direction placement="above">
        <direction-type><metronome><beat-unit>eighth</beat-unit><per-minute>108–120</per-minute></metronome></direction-type>
      </direction>
      <harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="sus4">suspended-fourth</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    xp = tmp_path / "v5_realbook_tempo.musicxml"
    xp.write_text(xml_chords, encoding="utf-8")
    parsed = musescore_compat.parse_score(xp)
    m0_harms = [h.text for h in parsed.parts[0].measures[0].harmonies]
    assert m0_harms == ["N.C.", "B7b9"]
    assert parsed.parts[0].measures[0].volta is not None and parsed.parts[0].measures[0].volta.closed_right is True
    assert parsed.parts[0].measures[1].volta is not None and parsed.parts[0].measures[1].volta.closed_right is False

    # 2. _METRONOME_RE matches all required metronome forms (incl. two-codepoint half note, ca., ranges)
    for met_s in ("♩ = 120", "𝅗𝅥 = 60", "♩. = 84", "♪ = 160", "q = ca. 96", "e = 108–120", "(MED. JAZZ) q = 140"):
        assert renderer._METRONOME_RE.search(met_s) is not None, f"Failed _METRONOME_RE on {met_s!r}"

    # 3. Render across multiple handwritten font seeds & dialects (and stroke-only fallback)
    for idx, dialect in enumerate(("standard", "realbook_symbol", "realbook_minus")):
        st = modern_presets.get_jazz_leadsheet_preset(seed=20 + idx, jitter=True)
        st["chord_shorthand_dialect"] = dialect
        st["chord_superscript_prob"] = 1.0 if idx != 1 else 0.0
        st["font_seed"] = 1000 + idx * 17
        if idx == 2:
            st["use_stroke_font_only"] = True
        out_png = tmp_path / f"v5_{dialect}.png"
        gt = render_score_handwritten(
            score_path=xp,
            style_name=st,
            out_png=out_png,
            seed=20 + idx,
            page_w=1350,
            page_h=850,
            substrate_mode="clean_for_degrade",
        )
        assert out_png.exists() and out_png.stat().st_size > 5000
        assert gt["layer3_counts"]["harmonies"] == 9
        pb_classes = {b.get("class_name") for b in gt.get("prose_boxes", [])}
        assert {"chord_symbol", "tempo_marking", "volta_label"} <= pb_classes

    # 4. Open-ended volta (draw_right_hook=False) never draws a right hook even under closed_box_both_hooks
    c_open = stroke_engine.StrokeCanvas(200, 80, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    expressive_glyphs.draw_volta_variant(
        c_open, 20.0, 180.0, 20.0, "2.", True, False, 12.0, (0.0, 0.0, 0.0),
        {"volta_archetype": "closed_box_both_hooks"}, np.random.default_rng(1),
        text_fn=lambda *a, **k: None, archetype="closed_box_both_hooks",
    )
    # Right edge below roof (x near 180, y in [30, 34]) must remain pure white when draw_right_hook=False
    right_strip = c_open.buf[28:35, 176:185]
    assert float(right_strip.min()) > 0.98, "Open-ended volta drew a spurious right hook"



def test_conductor_25_to_52_staff_min_sp_floor_6_5():
    from hw_score_sim import musescore_compat

    assert renderer.MIN_STAFF_SPACE_RAW_PX == 6.5

    ms = [
        musescore_compat.MeasureData(
            number=1,
            events=[musescore_compat.NoteEvent([4], [None], "whole", beat_offset=0.0, voice=1)],
        )
    ]
    for n_parts in (25, 32, 52):
        parts = [musescore_compat.PartData(name=f"P{i+1}", staff_index=i, measures=list(ms)) for i in range(n_parts)]
        score = musescore_compat.ParsedScore(title=f"Orch{n_parts}", source_path="<mem>", parts=parts)
        for style_kw in (
            {},
            {"dense_archival": True, "render_score_metadata": False},
            {"dense_landscape": True, "render_score_metadata": False},
        ):
            systems = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=style_kw)
            active = [s for s in systems if not s.is_blank_prerule]
            assert active
            for st in active[0].staves:
                assert st.sp >= 6.5, f"n_parts={n_parts} style={style_kw} shrunk sp={st.sp} < 6.5"


def test_min_staff_space_6_5_enforced_across_dense_archival_landscape_and_drift():
    from hw_score_sim import musescore_compat

    ms = [
        musescore_compat.MeasureData(
            number=m,
            events=[musescore_compat.NoteEvent([4], [None], "whole", beat_offset=0.0, voice=1)],
        )
        for m in range(1, 25)
    ]
    for n_parts in (4, 12, 20):
        parts = [musescore_compat.PartData(name=f"P{i+1}", staff_index=i, measures=list(ms)) for i in range(n_parts)]
        score = musescore_compat.ParsedScore(title=f"Dense{n_parts}", source_path="<mem>", parts=parts)
        for style_kw in (
            {"dense_landscape": True, "target_staves_per_page": 24, "sp_drift_per_system": -0.08, "sp_jitter_frac": 0.12, "render_score_metadata": False},
            {"dense_archival": True, "dense_archival_fill_page": True, "target_staves_per_page": 24, "sp_drift_per_system": -0.08, "sp_jitter_frac": 0.12, "render_score_metadata": False},
        ):
            systems = renderer.layout_score_pages(score, page_w=1024, page_h=1024, style=style_kw)
            active = [s for s in systems if not s.is_blank_prerule]
            assert active
            for sys_lay in active:
                for st in sys_lay.staves:
                    assert st.sp >= 6.5, f"n_parts={n_parts} style={style_kw} shrunk sp={st.sp} < 6.5"


def test_sp_floor_1024_preserved_for_le19_staves_and_6_5_for_20plus():
    from hw_score_sim import musescore_compat

    ms = [
        musescore_compat.MeasureData(
            number=m,
            events=[musescore_compat.NoteEvent([4], [None], "whole", beat_offset=0.0, voice=1)],
        )
        for m in range(1, 9)
    ]
    # n_staves <= 19 on 2480x1754 preserves sp * (1024 / 2480) >= 4.5 (sp >= 10.898)
    for n_parts in (4, 12, 19):
        parts = [musescore_compat.PartData(name=f"P{i+1}", staff_index=i, measures=list(ms)) for i in range(n_parts)]
        score = musescore_compat.ParsedScore(title=f"HighRes{n_parts}", source_path="<mem>", parts=parts)
        for style_kw in (
            {"dense_landscape": True, "target_staves_per_page": 24, "sp_drift_per_system": -0.08, "render_score_metadata": False},
            {"dense_archival": True, "target_staves_per_page": 24, "sp_drift_per_system": -0.08, "render_score_metadata": False},
        ):
            systems = renderer.layout_score_pages(score, page_w=2480, page_h=1754, style=style_kw)
            active = [s for s in systems if not s.is_blank_prerule]
            assert active
            for sys_lay in active:
                for st in sys_lay.staves:
                    sp_1024 = st.sp * (1024.0 / 2480.0)
                    assert sp_1024 >= 4.5 - 1e-6, f"n_parts={n_parts} style={style_kw} sp@1024={sp_1024:.3f} < 4.5"

    # n_staves >= 20 keeps >= 6.5 raw floor (Gear-2 high-res crop)
    parts24 = [musescore_compat.PartData(name=f"P{i+1}", staff_index=i, measures=list(ms)) for i in range(24)]
    score24 = musescore_compat.ParsedScore(title="Gear2_24", source_path="<mem>", parts=parts24)
    sys24 = renderer.layout_score_pages(
        score24,
        page_w=2480,
        page_h=1754,
        style={"dense_landscape": True, "target_staves_per_page": 24, "render_score_metadata": False},
    )
    active24 = [s for s in sys24 if not s.is_blank_prerule]
    assert active24
    for st in active24[0].staves:
        assert st.sp >= 6.5


def test_round5_conductor_width_cap_2480_17plus_and_squeeze_floor():
    from hw_score_sim import musescore_compat

    assert renderer.MAX_WIDTH_PX == 2480

    # 17..24 staves on short landscape canvas get scaled by resolve_conductor_page_size, capped <= 2480
    w24, h24 = renderer.resolve_conductor_page_size(24, 1754, 1240)
    assert h24 > 1240
    assert w24 <= 2480

    # 52 staves on 2480x1800 wide canvas stay <= 2480 width
    w52, h52 = renderer.resolve_conductor_page_size(52, 2480, 1800)
    assert w52 <= 2480
    assert h52 >= 2900

    # progressive_squeeze_panic respects sp_floor = 4.5 * max(w, h) / 1024 on wide landscape pages
    ms = [
        musescore_compat.MeasureData(
            number=m,
            events=[musescore_compat.NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=1)],
        )
        for m in range(1, 25)
    ]
    score = musescore_compat.ParsedScore(
        title="Squeeze1",
        source_path="<mem>",
        parts=[musescore_compat.PartData(name="P1", staff_index=0, measures=ms)],
    )
    systems = renderer.layout_score_pages(
        score,
        page_w=2480,
        page_h=1400,
        style={"vertical_rhythm_mode": "progressive_squeeze_panic", "render_score_metadata": False},
    )
    active = [s for s in systems if not s.is_blank_prerule]
    assert active
    exp_floor = 4.5 * 2480.0 / 1024.0
    for st in active[0].staves:
        assert st.sp >= exp_floor - 1e-6
