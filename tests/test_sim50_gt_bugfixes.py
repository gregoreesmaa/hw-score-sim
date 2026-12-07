"""Regression tests for the 6 sim50_variance_diag GT-corruption bug fixes (Round 45)."""
from __future__ import annotations

import pathlib
import numpy as np

from hw_score_sim import expressive_glyphs, glyph_variants, structural_glyphs
from hw_score_sim.ml_export import render_sample
from hw_score_sim.stroke_engine import StrokeCanvas
from hw_score_sim.styles import get_style


def _make_dotted_xml(dotted: bool) -> str:
    dot_tag = "<dot/>" if dotted else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>{6 if dotted else 4}</duration><type>quarter</type>{dot_tag}</note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>{12 if dotted else 8}</duration><type>half</type>{dot_tag}</note>
    </measure>
  </part>
</score-partwise>
"""


def test_bug1_augmentation_dots_render_without_accidentals(tmp_path: pathlib.Path) -> None:
    """Bug 1: Dotted notes without explicit accidentals MUST render visible augmentation dots."""
    xml_dot = tmp_path / "dotted.musicxml"
    xml_plain = tmp_path / "plain.musicxml"
    xml_dot.write_text(_make_dotted_xml(True), encoding="utf-8")
    xml_plain.write_text(_make_dotted_xml(False), encoding="utf-8")

    st = get_style("baroque_quill_neat")
    st["dot_archetype"] = "tiny_pinprick"
    s_dot = render_sample(xml_dot, st, seed=42, page_w=1000, page_h=500, clean_paper=True)
    s_plain = render_sample(xml_plain, st, seed=42, page_w=1000, page_h=500, clean_paper=True)

    arr_dot = np.asarray(s_dot.image, dtype=np.float32).mean(axis=2)
    arr_plain = np.asarray(s_plain.image, dtype=np.float32).mean(axis=2)
    # Dotted render must deposit clear additional dark ink pixels for the two augmentation dots
    extra_dark = int(((arr_dot < 180.0) & (arr_plain >= 220.0)).sum())
    assert extra_dark >= 18, f"Expected visible augmentation dots without accidentals, got only {extra_dark} extra dark px"

    # Also verify tiny_pinprick dot floor directly
    c = StrokeCanvas(64, 64, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    expressive_glyphs.draw_augmentation_dot_variant(
        c, 32.0, 32.0, 14.0, (0.08, 0.08, 0.08), st, np.random.default_rng(7), archetype="tiny_pinprick"
    )
    dot_ink = int((c.buf.mean(axis=2) < 0.7).sum())
    assert dot_ink >= 9, f"tiny_pinprick augmentation dot too faint/small ({dot_ink} dark px)"


def test_bug2_clef_g2_8va_vs_8vb_parsing_and_render_position() -> None:
    """Bug 2: G-2-8va must parse as octave_shift=+1 and render '8' ABOVE the clef (not 8vb)."""
    assert structural_glyphs._parse_clef_spec("G-2-8va") == ("G", 2, 1)
    assert structural_glyphs._parse_clef_spec("clef-G-2-8va") == ("G", 2, 1)
    assert structural_glyphs._parse_clef_spec("G-2-8vb") == ("G", 2, -1)
    assert structural_glyphs._parse_clef_spec("clef-G-2-8vb") == ("G", 2, -1)
    assert structural_glyphs._parse_clef_spec("G-2-8") == ("G", 2, -1)
    assert structural_glyphs._parse_clef_spec("G-2+8") == ("G", 2, 1)

    st = get_style("baroque_quill_neat")
    sp = 16.0
    yc = 120.0
    c_base = StrokeCanvas(120, 240, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    c_8va = StrokeCanvas(120, 240, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    c_8vb = StrokeCanvas(120, 240, (1.0, 1.0, 1.0), rng=np.random.default_rng(11))

    structural_glyphs.draw_clef_variant(c_base, 60.0, yc, sp, "G-2", "classic_engraved", st, np.random.default_rng(11))
    structural_glyphs.draw_clef_variant(c_8va, 60.0, yc, sp, "G-2-8va", "classic_engraved", st, np.random.default_rng(11))
    structural_glyphs.draw_clef_variant(c_8vb, 60.0, yc, sp, "G-2-8vb", "classic_engraved", st, np.random.default_rng(11))

    diff_va = np.abs(c_8va.buf - c_base.buf).mean(axis=2)
    diff_vb = np.abs(c_8vb.buf - c_base.buf).mean(axis=2)
    ys_va = np.where(diff_va > 0.15)[0]
    ys_vb = np.where(diff_vb > 0.15)[0]
    assert len(ys_va) >= 15, f"8va digit barely rendered ({len(ys_va)} px)"
    assert len(ys_vb) >= 15, f"8vb digit barely rendered ({len(ys_vb)} px)"
    assert float(ys_va.mean()) < yc - 1.5 * sp, f"8va digit not ABOVE clef (y={ys_va.mean():.1f}, yc={yc})"
    assert float(ys_vb.mean()) > yc + 1.5 * sp, f"8vb digit not BELOW clef (y={ys_vb.mean():.1f}, yc={yc})"


def test_bug3_sixteenth_double_beam_clear_white_gap() -> None:
    """Bug 3: 16th-note double beams under tight_crammed_bars & thick_marker must keep a clear white gap."""
    sp = 16.0
    for b_arch in ("tight_crammed_bars", "thick_marker", "straight_classic"):
        st = get_style("baroque_quill_neat")
        st["beam_archetype"] = b_arch
        st["_multi_beam"] = True
        step = max(glyph_variants.get_beam_spacing_sp(st) * sp, sp * 0.68)
        assert step >= sp * 0.64, f"{b_arch} beam_step too tight: {step / sp:.2f} sp"

        c = StrokeCanvas(220, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(5))
        y0 = 40.0
        y1 = y0 + step
        glyph_variants.draw_beam(c, 30.0, y0, 190.0, y0, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(5))
        glyph_variants.draw_beam(c, 30.0, y1, 190.0, y1, sp, (0.05, 0.05, 0.05), st, np.random.default_rng(6))

        # Check horizontal middle band [60:160] for a clear bright white gap row between y0 and y1
        profile = c.buf[int(y0) : int(y1) + 1, 60:160, :].mean(axis=(1, 2))
        assert float(profile[0]) < 0.60 and float(profile[-1]) < 0.60, f"{b_arch}: beam rows not dark"
        assert float(profile[1:-1].max()) > 0.85, (
            f"{b_arch}: 16th double beams fused with no clear white gap (max gap lum={profile[1:-1].max():.3f})"
        )


def test_bug4_left_handed_backslant_solid_noteheads_and_clamped_barlines() -> None:
    """Bug 4: left_handed_backslant must NOT draw hollow diamonds on filled notes or giant diagonal barlines."""
    st = get_style("left_handed_backslant")
    assert st["notehead_archetype"] != "hollow_diamond"

    # Render a tall 600px multi-staff barline under left_handed_backslant and verify horizontal drift is bounded
    sp = 12.0
    c = StrokeCanvas(300, 660, (1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    glyph_variants.draw_barline(c, 150.0, 30.0, 630.0, sp, "single", (0.1, 0.1, 0.1), st, np.random.default_rng(3))
    xs_dark = np.where(c.buf.mean(axis=2) < 0.75)[1]
    assert len(xs_dark) > 100
    x_span = float(xs_dark.max() - xs_dark.min())
    assert x_span <= sp * 3.5, f"Multi-staff barline drifted into diagonal slash: x_span={x_span:.1f}px (sp={sp})"


def test_bug5_wild_ext_red_conductor_layer_reasonable_proportions() -> None:
    """Bug 5: wild_ext_red_conductor_layer must use realistic proportions without grotesque 3-4x blobs."""
    st = get_style("wild_ext_red_conductor_layer")
    assert float(st["stroke_scale"]) <= 1.25
    assert float(st["notehead_scale"]) <= 1.15
    assert float(st["notehead_aspect"]) <= 1.20
    assert float(st.get("margin_annotations_prob", 0.0)) == 0.0


def test_bug6_wild_ext_6b_carpenter_pencil_dark_graphite_contrast() -> None:
    """Bug 6: wild_ext_6b_carpenter_pencil must render rich dark 6B graphite (not pale light gray)."""
    st = get_style("wild_ext_6b_carpenter_pencil")
    ink_lum = float(np.mean(st["ink_rgb"]))
    assert ink_lum <= 0.12, f"6B carpenter pencil ink too pale: {st['ink_rgb']}"
    assert float(st["grain_strength"]) <= 0.45
    assert float(st["ink_dropout"]) <= 0.10

    paper = tuple(float(v) for v in st["paper_rgb"])
    c = StrokeCanvas(80, 80, paper, rng=np.random.default_rng(9))
    glyph_variants.draw_notehead(c, "quarter", 40.0, 40.0, 16.0, tuple(st["ink_rgb"]), st, np.random.default_rng(9))
    gray = c.buf.mean(axis=2)
    paper_lum = float(np.mean(paper))
    darkest = float(np.percentile(gray, 2))
    assert paper_lum - darkest >= 0.55, f"6B carpenter pencil contrast too faint ({paper_lum - darkest:.3f})"
