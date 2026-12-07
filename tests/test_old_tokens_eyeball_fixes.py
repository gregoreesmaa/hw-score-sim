"""Regression tests for all 11 OldTok-Eye-01..10 GT-fidelity fixes."""
from __future__ import annotations

import pathlib
import numpy as np

from hw_score_sim import expressive_glyphs, glyph_variants, layout_quirks, renderer
from hw_score_sim.ml_export import render_sample
from hw_score_sim.stroke_engine import StrokeCanvas
from hw_score_sim.styles import get_style


def test_fix1_even_staff_line_counts_preserve_half_integer_line_idx() -> None:
    """Fix 1: build_curved_staff_y must NOT truncate ±0.5 to 0 (lines-2/4/6 & T-4/T-6 TAB)."""
    sp = 16.0
    st = get_style("baroque_quill_neat")
    y_fn, _, _ = layout_quirks.build_curved_staff_y(
        x0=50.0, x1=650.0, y_center=200.0, sp=sp, style=st, rng=np.random.default_rng(7)
    )
    # 2-line staff (-0.5, +0.5)
    y_neg = float(y_fn(300.0, -0.5))
    y_pos = float(y_fn(300.0, 0.5))
    assert abs((y_pos - y_neg) - sp) < 3.5, f"str-3/str-4 collapsed! y(-0.5)={y_neg:.1f}, y(+0.5)={y_pos:.1f}"

    # 6-line guitar TAB (-2.5 .. +2.5) must produce 6 strictly increasing y positions
    ys6 = [float(y_fn(300.0, li)) for li in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)]
    diffs = np.diff(ys6)
    assert np.all(diffs > sp * 0.65), f"6-line staff collapsed lines: ys={ys6}, diffs={diffs}"


def test_fix2_dense_keysig_7_does_not_rewind_note1_over_timesig(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Fix 2: Dense key+7 + 4/4 header must never rewind cursor_x backwards onto time signature."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes>
      <divisions>4</divisions>
      <key><fifths>7</fifths></key>
      <time><beats>4</beats><beat-type>4</beat-type></time>
      <clef><sign>G</sign><line>2</line></clef>
    </attributes>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "key7.musicxml"
    p.write_text(xml, encoding="utf-8")

    ts_xs: list[float] = []
    nh_xs: list[float] = []
    orig_ts = glyph_variants.draw_time_sig
    orig_nh = glyph_variants.draw_notehead

    def _spy_ts(*args, **kwargs):
        cx = kwargs.get("cx", args[3] if len(args) > 3 else 0.0)
        ts_xs.append(float(cx))
        return orig_ts(*args, **kwargs)

    def _spy_nh(*args, **kwargs):
        cx = kwargs.get("cx", args[2] if len(args) > 2 else 0.0)
        nh_xs.append(float(cx))
        return orig_nh(*args, **kwargs)

    monkeypatch.setattr(glyph_variants, "draw_time_sig", _spy_ts)
    monkeypatch.setattr(glyph_variants, "draw_notehead", _spy_nh)
    render_sample(p, get_style("baroque_quill_neat"), seed=11, page_w=760, page_h=400, clean_paper=True)
    assert ts_xs and nh_xs
    assert nh_xs[0] > ts_xs[0] + 12.0, f"Note 1 rewound onto time sig! ts_x={ts_xs[0]:.1f}, note1_x={nh_xs[0]:.1f}"


def test_fix3_two_digit_timesig_digits_do_not_overlap(monkeypatch) -> None:
    """Fix 3: 2-digit time signatures (e.g. 32/4) space digits cleanly >= 1.0*sp*sx apart."""
    st = get_style("baroque_quill_neat")
    sp = 16.0
    xs_seen: list[tuple[str, float]] = []
    orig_d = expressive_glyphs._draw_ts_digit

    def _spy_d(canvas, ch, x, y, *args, **kwargs):
        xs_seen.append((ch, float(x)))
        return orig_d(canvas, ch, x, y, *args, **kwargs)

    monkeypatch.setattr(expressive_glyphs, "_draw_ts_digit", _spy_d)
    c = StrokeCanvas(160, 160, (1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    expressive_glyphs.draw_time_sig_variant(
        c, 32, 4, 80.0, 80.0, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(5), archetype="classic_engraved"
    )
    # First two drawn digits are '3' and '2'
    assert len(xs_seen) >= 2 and xs_seen[0][0] == "3" and xs_seen[1][0] == "2"
    dx = xs_seen[1][1] - xs_seen[0][1]
    assert dx >= sp * 0.95, f"2-digit time sig digits too close/overlapping: dx={dx:.1f} < {sp * 0.95:.1f}"


def test_fix4_backwards_7_hook_quarter_rest_hooks_rightward() -> None:
    """Fix 4: backwards_7_hook quarter rest must extend its top hook RIGHTWARD (not a forwards '7')."""
    st = dict(get_style("baroque_quill_neat"))
    sp = 16.0
    cx, cy = 60.0, 60.0
    c = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(19))
    glyph_variants._draw_quarter_rest_archetype(
        c, "backwards_7_hook", cx, cy, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(19)
    )
    gray = c.buf.mean(axis=2)
    # Inspect the top bar band (y in [cy - 1.6*sp, cy - 0.9*sp]): rightward hook has ink right of cx
    y0, y1 = int(cy - 1.6 * sp), int(cy - 0.9 * sp)
    top_right_ink = float((gray[y0:y1, int(cx + 2):int(cx + 0.8 * sp)] < 0.7).sum())
    assert top_right_ink >= 8.0, f"backwards_7_hook missing rightward top hook! top_right_ink={top_right_ink}"


def test_fix5_extreme_high_octave_c8_does_not_clip_top_edge(tmp_path: pathlib.Path) -> None:
    """Fix 5: Extreme high oct_8 (C8) on system 0 must push y_cursor down so top row y=0 is clean."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes>
      <divisions>4</divisions>
      <time><beats>4</beats><beat-type>4</beat-type></time>
      <clef><sign>G</sign><line>2</line></clef>
    </attributes>
    <note><pitch><step>C</step><octave>8</octave></pitch><duration>16</duration><type>whole</type></note>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "oct8.musicxml"
    p.write_text(xml, encoding="utf-8")
    sample = render_sample(p, get_style("baroque_quill_neat"), seed=3, page_w=800, page_h=500, clean_paper=True)
    arr = np.asarray(sample.image, dtype=np.float32).mean(axis=2)
    top_edge_dark = int((arr[0:2, :] < 180.0).sum())
    assert top_edge_dark == 0, f"C8 clipped off top edge y=0! top_edge_dark={top_edge_dark}"


def test_fix6_repeat_left_drawn_after_clef_key_time_on_measure_1(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Fix 6: bar-repeat-left on measure 1 must be drawn AFTER clef/key/time, not before."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>
    <attributes>
      <divisions>4</divisions>
      <key><fifths>2</fifths></key>
      <time><beats>4</beats><beat-type>4</beat-type></time>
      <clef><sign>G</sign><line>2</line></clef>
    </attributes>
    <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><type>whole</type></note>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "rep_left.musicxml"
    p.write_text(xml, encoding="utf-8")

    ts_xs: list[float] = []
    rep_xs: list[float] = []
    orig_ts = glyph_variants.draw_time_sig
    orig_bl = glyph_variants.draw_barline

    def _spy_ts(*args, **kwargs):
        ts_xs.append(float(kwargs.get("cx", args[3] if len(args) > 3 else 0.0)))
        return orig_ts(*args, **kwargs)

    def _spy_bl(*args, **kwargs):
        kind = kwargs.get("kind", args[5] if len(args) > 5 else "")
        if kind == "repeat-left":
            rep_xs.append(float(kwargs.get("x", args[1] if len(args) > 1 else 0.0)))
        return orig_bl(*args, **kwargs)

    monkeypatch.setattr(glyph_variants, "draw_time_sig", _spy_ts)
    monkeypatch.setattr(glyph_variants, "draw_barline", _spy_bl)
    render_sample(p, get_style("baroque_quill_neat"), seed=7, page_w=800, page_h=400, clean_paper=True)
    assert ts_xs and rep_xs
    assert rep_xs[0] > ts_xs[0], f"repeat-left drawn BEFORE time sig! rep_x={rep_xs[0]:.1f} <= ts_x={ts_xs[0]:.1f}"


def test_fix7_courtesy_brackets_do_not_collide_with_accidental() -> None:
    """Fix 7: Courtesy parentheses/brackets must sit clear of the central accidental."""
    st = get_style("baroque_quill_neat")
    sp = 16.0
    cx, cy = 60.0, 60.0
    c = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(13))
    expressive_glyphs.draw_courtesy_brackets_variant(
        c, cx, cy, sp, False, (0.05, 0.05, 0.05), st, np.random.default_rng(13), archetype="classic_curved_parens"
    )
    gray = c.buf.mean(axis=2)
    # Central accidental zone [cx - 0.55*sp, cx + 0.55*sp] must be completely ink-free!
    x0, x1 = int(cx - 0.55 * sp), int(cx + 0.55 * sp)
    center_dark = int((gray[int(cy - sp):int(cy + sp), x0:x1] < 0.75).sum())
    assert center_dark == 0, f"Courtesy brackets collided with central accidental zone! dark_px={center_dark}"


def test_fix8_dynamics_and_hairpins_clear_low_c4_notes(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Fix 8: Dynamics and hairpins below low C4 must be pushed clear of the notehead."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes>
      <divisions>4</divisions>
      <time><beats>4</beats><beat-type>4</beat-type></time>
      <clef><sign>G</sign><line>2</line></clef>
    </attributes>
    <direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type></direction>
    <direction placement="below"><direction-type><wedge type="crescendo"/></direction-type></direction>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><type>half</type></note>
    <note><pitch><step>B</step><octave>3</octave></pitch><duration>8</duration><type>half</type></note>
    <direction placement="below"><direction-type><wedge type="stop"/></direction-type></direction>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "dyn_low.musicxml"
    p.write_text(xml, encoding="utf-8")

    nh_ys: list[float] = []
    dyn_ys: list[float] = []
    hp_ys: list[float] = []
    orig_nh = glyph_variants.draw_notehead
    orig_dyn = renderer._draw_dynamic_marking
    orig_hp = renderer._draw_hairpin

    def _spy_nh(*args, **kwargs):
        nh_ys.append(float(kwargs.get("cy", args[3] if len(args) > 3 else 0.0)))
        return orig_nh(*args, **kwargs)

    def _spy_dyn(*args, **kwargs):
        dyn_ys.append(float(args[4]))
        return orig_dyn(*args, **kwargs)

    def _spy_hp(*args, **kwargs):
        hp_ys.append(float(args[5]))
        return orig_hp(*args, **kwargs)

    monkeypatch.setattr(glyph_variants, "draw_notehead", _spy_nh)
    monkeypatch.setattr(renderer, "_draw_dynamic_marking", _spy_dyn)
    monkeypatch.setattr(renderer, "_draw_hairpin", _spy_hp)
    render_sample(p, get_style("baroque_quill_neat"), seed=15, page_w=800, page_h=500, clean_paper=True)
    assert nh_ys and dyn_ys and hp_ys
    lowest_nh = max(nh_ys)
    assert dyn_ys[0] > lowest_nh + 10.0, f"Dynamic collided with low note! dyn_y={dyn_ys[0]:.1f}, note_y={lowest_nh:.1f}"
    assert hp_ys[0] > lowest_nh + 10.0, f"Hairpin collided with low note! hp_y={hp_ys[0]:.1f}, note_y={lowest_nh:.1f}"


def test_fix9_staccatissimo_filled_wedge_and_ornaments_above_staff(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Fix 9: staccatissimo is a filled narrow wedge; mordent/turn render above staff."""
    st = get_style("baroque_quill_neat")
    sp = 16.0
    c_st = StrokeCanvas(80, 80, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    expressive_glyphs.draw_articulation_variant(
        c_st, "staccatissimo", 40.0, 40.0, True, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(7)
    )
    # Interior center of the wedge must be dark (filled), not hollow like open-chevron marcato
    gray_st = c_st.buf.mean(axis=2)
    center_min = float(gray_st[30:48, 37:44].min())
    assert center_min < 0.25, f"staccatissimo wedge not solidly filled! center_min={center_min:.3f}"

    # Verify mordent & turn are placed above staff (above=True)
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><type>half</type>
      <notations><ornaments><mordent/></ornaments></notations></note>
    <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><type>half</type>
      <notations><ornaments><turn/></ornaments></notations></note>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "ornaments.musicxml"
    p.write_text(xml, encoding="utf-8")
    seen_arts: list[tuple[str, bool]] = []
    orig_art = renderer._draw_articulation

    def _spy_art(canvas, smod, art, x, y, above, *args, **kwargs):
        seen_arts.append((art, bool(above)))
        return orig_art(canvas, smod, art, x, y, above, *args, **kwargs)

    monkeypatch.setattr(renderer, "_draw_articulation", _spy_art)
    render_sample(p, st, seed=9, page_w=800, page_h=400, clean_paper=True)
    assert ("mordent", True) in seen_arts, f"mordent not drawn above staff: {seen_arts}"
    assert ("turn", True) in seen_arts, f"turn not drawn above staff: {seen_arts}"


def test_fix10_rehearsal_and_harmony_never_clip_top_edge(tmp_path: pathlib.Path) -> None:
    """Fix 10: <reh> rehearsal box and <harm> chord symbol on system 0 must not clip at y=0."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
    <direction placement="above"><direction-type><rehearsal enclosure="rectangle">A</rehearsal></direction-type></direction>
    <harmony><root><root-step>C</root-step></root><kind>major-seventh</kind></harmony>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><type>whole</type></note>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "reh_harm.musicxml"
    p.write_text(xml, encoding="utf-8")
    sample = render_sample(p, get_style("baroque_quill_neat"), seed=17, page_w=800, page_h=360, clean_paper=True)
    arr = np.asarray(sample.image, dtype=np.float32).mean(axis=2)
    top_edge_dark = int((arr[0:2, :] < 180.0).sum())
    assert top_edge_dark == 0, f"<reh>/<harm> clipped off top edge y=0! top_edge_dark={top_edge_dark}"


def test_fix11_beat0_grace_note_headroom_and_visible_slash(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Fix 11: Beat-0 grace note gets left headroom and visible grace-slash stroke."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
    <note><grace slash="yes"/><pitch><step>D</step><octave>5</octave></pitch><type>eighth</type></note>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><type>whole</type></note>
  </measure></part>
</score-partwise>
"""
    p = tmp_path / "grace0.musicxml"
    p.write_text(xml, encoding="utf-8")
    nh_xs: list[float] = []
    slash_called: list[bool] = []
    orig_nh = glyph_variants.draw_notehead
    orig_gs = expressive_glyphs.draw_grace_slash_variant

    def _spy_nh(*args, **kwargs):
        nh_xs.append(float(kwargs.get("cx", args[2] if len(args) > 2 else 0.0)))
        return orig_nh(*args, **kwargs)

    def _spy_gs(*args, **kwargs):
        slash_called.append(True)
        return orig_gs(*args, **kwargs)

    monkeypatch.setattr(glyph_variants, "draw_notehead", _spy_nh)
    monkeypatch.setattr(expressive_glyphs, "draw_grace_slash_variant", _spy_gs)
    render_sample(p, get_style("baroque_quill_neat"), seed=23, page_w=800, page_h=400, clean_paper=True)
    assert len(nh_xs) == 2 and slash_called
    assert nh_xs[1] > nh_xs[0] + 6.0, f"Beat-0 grace note collided with main note: grace_x={nh_xs[0]:.1f}, main_x={nh_xs[1]:.1f}"
