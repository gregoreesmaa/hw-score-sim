"""Regression tests for the 8 Cycle-2 sim50_r2 GT-fidelity bug fixes (Round 51)."""
from __future__ import annotations

import pathlib
import numpy as np

from hw_score_sim import glyph_variants, musescore_compat, renderer, structural_glyphs
from hw_score_sim.ml_export import render_sample
from hw_score_sim.stroke_engine import StrokeCanvas
from hw_score_sim.styles import get_style


def test_bug2_1_voice_5_does_not_collide_with_voice_1_on_same_staff(tmp_path: pathlib.Path) -> None:
    """Bug 2-1: Cross-staff voice=5 arriving on staff 1 must allocate voice=2 when voice=1 is active."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "voice5.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(p)
    m1 = score.parts[0].measures[0]
    voices = sorted({ev.voice for ev in m1.events})
    assert voices == [1, 2], f"voice=5 collided with voice=1 on staff 1: got voices={voices}"


def test_bug2_2_clef_8va_placed_cleanly_above_g_clef_finial() -> None:
    """Bug 2-2: 8va '8' must sit cleanly ABOVE the G-clef top finial (y < yc - 3.3*sp)."""
    st = get_style("baroque_quill_neat")
    sp = 16.0
    yc = 140.0
    c_base = StrokeCanvas(140, 280, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    c_8va = StrokeCanvas(140, 280, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    structural_glyphs.draw_clef_variant(c_base, 70.0, yc, sp, "G-2", "classic_engraved", st, np.random.default_rng(11))
    structural_glyphs.draw_clef_variant(c_8va, 70.0, yc, sp, "G-2-8va", "classic_engraved", st, np.random.default_rng(11))
    diff = np.abs(c_8va.buf - c_base.buf).mean(axis=2)
    ys = np.where(diff > 0.15)[0]
    assert len(ys) >= 15
    assert float(ys.mean()) < yc - 3.3 * sp, f"8va '8' embedded in G-clef finial: y_mean={ys.mean():.1f}, yc={yc}"


def test_bug2_3_collapsed_beam_group_does_not_explode_vertically(tmp_path: pathlib.Path) -> None:
    """Bug 2-3: Extremely cramped 16th/32nd measure under end_bar_cram must NOT shoot vertical black streaks."""
    notes = "".join(
        f'<note><pitch><step>{"CDEFGABC"[i % 8]}</step><octave>5</octave></pitch>'
        f'<duration>1</duration><type>32nd</type><beam number="1">{"begin" if i == 0 else ("end" if i == 15 else "continue")}</beam>'
        f'<beam number="2">{"begin" if i == 0 else ("end" if i == 15 else "continue")}</beam>'
        f'<beam number="3">{"begin" if i == 0 else ("end" if i == 15 else "continue")}</beam></note>'
        for i in range(16)
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>8</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
    {notes}
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "cram.musicxml"
    p.write_text(xml, encoding="utf-8")
    st = get_style("beethoven_hurried_autograph")
    st["end_bar_cram"] = 0.85
    sample = render_sample(p, st, seed=7, page_w=600, page_h=900, clean_paper=True)
    arr = np.asarray(sample.image, dtype=np.float32).mean(axis=2)
    # Bottom half of page (well below the single staff) must have ZERO vertical beam-explosion streaks
    bottom_dark = int((arr[600:, :] < 120.0).sum())
    assert bottom_dark == 0, f"Beam explosion leaked {bottom_dark} dark pixels into bottom of page!"


def test_bug2_4_tuplet_normal_propagates_to_draw_tuplet_variant(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Bug 2-4: tuplet_normal (e.g. 6:4) must propagate through tuplet_groups into draw_tuplet_variant."""
    notes = "".join(
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><type>16th</type>'
        '<time-modification><actual-notes>6</actual-notes><normal-notes>4</normal-notes></time-modification>'
        + ('<notations><tuplet type="start" number="1"/></notations>' if i == 0 else ('<notations><tuplet type="stop" number="1"/></notations>' if i == 5 else ""))
        + "</note>"
        for i in range(6)
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
    {notes}
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "tup64.musicxml"
    p.write_text(xml, encoding="utf-8")
    seen = []
    orig = renderer.expressive_glyphs.draw_tuplet_variant

    def _spy(*args, **kwargs):
        seen.append((args[5], kwargs.get("normal_num")))
        return orig(*args, **kwargs)

    monkeypatch.setattr(renderer.expressive_glyphs, "draw_tuplet_variant", _spy)
    st = get_style("baroque_quill_neat")
    st["tuplet_archetype"] = "ratio_colon_bracket"
    render_sample(p, st, seed=5, page_w=900, page_h=500, clean_paper=True)
    assert seen and seen[0] == (6, 4), f"Expected tuplet (6, 4) passed to draw_tuplet_variant, got {seen}"


def test_bug2_5_high_dpi_landscape_sp_respects_nyquist_floor(tmp_path: pathlib.Path) -> None:
    """Bug 2-5: High-DPI 2880x2160 6-staff landscape score must keep sp >= 12.6 px (4.5 px @ 1024)."""
    parts_list = "".join(f'<score-part id="P{i}"><part-name>P{i}</part-name></score-part>' for i in range(1, 7))
    parts_body = "".join(
        f'<part id="P{i}"><measure number="1"><attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>'
        f'<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note></measure></part>'
        for i in range(1, 7)
    )
    xml = f'<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1"><part-list>{parts_list}</part-list>{parts_body}</score-partwise>'
    p = tmp_path / "land6.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(p)
    systems = renderer.layout_score_pages(score, page_w=2880, page_h=2160, style=get_style("baroque_quill_neat"))
    sp = float(systems[0].staves[0].sp)
    assert sp >= 4.5 * 2880.0 / 1024.0 - 0.05, f"High-DPI sp too small: {sp:.2f} px (Nyquist floor 12.66 px)"


def test_bug2_6_pinprick_dot_hollow_and_filled_legibility_floor() -> None:
    """Bug 2-6: pinprick_dot noteheads with low notehead_scale must remain clearly legible (not 0.25px ghosts)."""
    st = get_style("romantic_copyist_oblong")
    st["notehead_archetype"] = "pinprick_dot"
    st["notehead_scale"] = 0.54
    for dur in ("quarter", "half", "whole"):
        c = StrokeCanvas(80, 80, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
        glyph_variants.draw_notehead(c, dur, 40.0, 40.0, 12.0, (0.05, 0.05, 0.05), st, np.random.default_rng(7))
        dark_px = int((c.buf.mean(axis=2) < 0.70).sum())
        assert dark_px >= 12, f"pinprick_dot {dur} collapsed to invisible ghost ({dark_px} dark px)"


def test_bug2_7_all_flags_vocal_preserves_beams_on_dense_instrumental_32nd_runs() -> None:
    """Bug 2-7: all_flags_vocal must fall back to beaming on dense lyric-free 16th/32nd runs."""
    evs = [
        musescore_compat.NoteEvent(
            beat_offset=i * 0.125,
            duration_kind="32nd",
            staff_steps=[i % 7],
            accidentals=[None],
            beam_group=1,
            voice=1,
        )
        for i in range(8)
    ]
    st = {"beam_grouping_mode": "all_flags_vocal"}
    groups = renderer.plan_measure_beam_groups(evs, st, np.random.default_rng(3))
    assert any(g is not None for g in groups), "all_flags_vocal unbeamed a dense lyric-free 32nd instrumental run!"


def test_bug2_8_whole_note_tremolo_renders_slashes(tmp_path: pathlib.Path) -> None:
    """Bug 2-8: Whole/breve notes with tremolo-N must render visible tremolo slashes (not silently skip)."""
    def _xml(with_trem: bool) -> str:
        trem = '<notations><ornaments><tremolo type="single">3</tremolo></ornaments></notations>' if with_trem else ""
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Vln</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><type>whole</type>{trem}</note>
  </measure></part>
</score-partwise>
"""
    p_t = tmp_path / "trem.musicxml"
    p_p = tmp_path / "plain.musicxml"
    p_t.write_text(_xml(True), encoding="utf-8")
    p_p.write_text(_xml(False), encoding="utf-8")
    st = get_style("baroque_quill_neat")
    s_t = render_sample(p_t, st, seed=19, page_w=800, page_h=500, clean_paper=True)
    s_p = render_sample(p_p, st, seed=19, page_w=800, page_h=500, clean_paper=True)
    diff = np.abs(np.asarray(s_t.image, dtype=np.float32) - np.asarray(s_p.image, dtype=np.float32)).mean(axis=2)
    changed_px = int((diff > 25.0).sum())
    assert changed_px >= 25, f"Whole-note tremolo was skipped ({changed_px} changed px)"
