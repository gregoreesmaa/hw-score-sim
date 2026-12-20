"""Regression tests for the Cycle-3 sim50_r3 GT-fidelity bug fixes (BUG 3-2, 3-3, 3-4)."""
from __future__ import annotations

import numpy as np

from hw_score_sim import expressive_glyphs, glyph_variants, layout_quirks, structural_glyphs
from hw_score_sim.stroke_engine import StrokeCanvas
from hw_score_sim.styles import get_style


def test_bug3_2_dense_24_note_measure_no_right_edge_collapse() -> None:
    """Bug 3-2: Dense 24-note measure retains 0.35 cram floor without right-edge collapse."""
    sp = 12.0
    n = 24
    beats = np.linspace(0.0, 4.0, n, endpoint=False)
    # Tight measure width: usable_w / (n * sp) <= 1.25 -> 0.35 attenuation floor
    x_min, x_max = 100.0, 420.0
    style = {
        "end_bar_cram": 0.90,
        "bar_end_panic_strength": 0.90,
        "bar_end_panic_start": 0.60,
        "spacing_jitter": 0.05,
    }
    xs = layout_quirks.compute_quirky_note_positions(
        beats, x_min, x_max, sp, style, np.random.default_rng(42)
    )
    assert len(xs) == n
    diffs = np.diff(xs)
    assert np.all(diffs > 0.0), f"Non-monotonic x positions: min diff = {diffs.min()}"
    assert float(diffs.min()) >= 0.58 * sp, (
        f"Minimum notehead separation violated: min_diff={diffs.min():.2f} < 0.58*sp={0.58 * sp:.2f}"
    )
    # Rightmost 6 gaps must exhibit realistic burst-crowding without collapsing
    left_mean = float(diffs[:6].mean())
    right_mean = float(diffs[-6:].mean())
    assert right_mean < left_mean, (
        f"Expected burst-crowding on dense 24-note bar: left_mean={left_mean:.2f}, right_mean={right_mean:.2f}"
    )
    assert right_mean >= 0.45 * left_mean, (
        f"Right-edge pile-up detected on dense 24-note bar: left_mean={left_mean:.2f}, right_mean={right_mean:.2f}"
    )


def test_bug3_2_nonstandard_tuplet_ratio_always_renders_colon_ratio(monkeypatch) -> None:
    """Bug 3-2: Non-standard tuplet ratio (e.g. 3:4) must render '3:4' regardless of archetype."""
    st = get_style("baroque_quill_neat")
    sp = 16.0
    orig_digit = expressive_glyphs._draw_ts_digit
    for arch in ("classic_bracket", "numeral_only_bare", "slur_arc_tuplet", "continuous_over_bar"):
        drawn_digits: list[tuple[str, float]] = []

        def _spy_digit(canvas, ch, lx, ym, sz, *args, **kwargs):
            drawn_digits.append((ch, float(sz)))
            return orig_digit(canvas, ch, lx, ym, sz, *args, **kwargs)

        monkeypatch.setattr(expressive_glyphs, "_draw_ts_digit", _spy_digit)
        c = StrokeCanvas(260, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
        expressive_glyphs.draw_tuplet_variant(
            c, 40.0, 60.0, 180.0, 60.0, 3, True, sp, (0.05, 0.05, 0.05), st,
            np.random.default_rng(7), archetype=arch, normal_num=4,
        )
        digits_str = "".join(ch for ch, _ in drawn_digits)
        assert digits_str == "34", f"archetype={arch}: expected '3:4' digits '34', got '{digits_str}'"

    # Verify dense narrow span (< 3.2 * sp) scales numeral font size down below 0.56 * sp
    narrow_sizes: list[float] = []

    def _spy_narrow(canvas, ch, lx, ym, sz, *args, **kwargs):
        narrow_sizes.append(float(sz))
        return orig_digit(canvas, ch, lx, ym, sz, *args, **kwargs)

    monkeypatch.setattr(expressive_glyphs, "_draw_ts_digit", _spy_narrow)
    c_narrow = StrokeCanvas(160, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(9))
    expressive_glyphs.draw_tuplet_variant(
        c_narrow, 60.0, 60.0, 60.0 + sp * 1.5, 60.0, 6, True, sp, (0.05, 0.05, 0.05), st,
        np.random.default_rng(9), archetype="ratio_colon_bracket", normal_num=4,
    )
    assert narrow_sizes and max(narrow_sizes) < sp * 0.56, (
        f"Narrow tuplet numeral did not scale down: sizes={narrow_sizes}, sp={sp}"
    )


def test_bug3_3_multi_beam_tapered_wedge_and_ribbon_preserve_white_gap() -> None:
    """Bug 3-3: Multi-beam tapered_wedge & calligraphic_ribbon must leave a clear white gap between beams."""
    sp = 16.0
    base_st = get_style("choral_director_red_pencil")
    beam_sep = glyph_variants.get_beam_spacing_sp(base_st) * sp
    for arch in ("tapered_wedge", "calligraphic_ribbon"):
        st = dict(base_st)
        st["beam_archetype"] = arch
        st["_multi_beam"] = True
        c = StrokeCanvas(260, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(13))
        y1 = 46.0
        y2 = y1 + beam_sep
        glyph_variants.draw_beam(
            c, 30.0, y1, 220.0, y1, sp, (0.75, 0.12, 0.12), st, np.random.default_rng(13)
        )
        glyph_variants.draw_beam(
            c, 30.0, y2, 220.0, y2, sp, (0.75, 0.12, 0.12), st, np.random.default_rng(14)
        )
        # Check columns across the interior of the beam span: there must be a bright paper row
        # between y1 and y2 (maximum luma > 0.85 along the gap) across >= 70% of columns.
        gray = c.buf.mean(axis=2)
        yi0 = int(round(y1)) + 1
        yi1 = int(round(y2))
        assert yi1 > yi0, "Invalid beam separation geometry"
        mid_strip = gray[yi0:yi1, 45:205]
        max_per_col = mid_strip.max(axis=0)
        clear_frac = float((max_per_col > 0.85).mean())
        assert clear_frac >= 0.70, (
            f"Multi-beam '{arch}' fused beams into solid wedge! clear_gap_frac={clear_frac:.3f}"
        )


def test_bug3_4_sharpie_chisel_notehead_span_and_keysig_separation() -> None:
    """Bug 3-4: wild_ext_sharpie_chisel notehead vertical span <= 1.35*sp and key+4 sharps stay separated."""
    sp = 16.0
    st = get_style("wild_ext_sharpie_chisel")
    for arch in ("broad_nib_lozenge", "ink_blot"):
        st_nh = dict(st)
        st_nh["notehead_archetype"] = arch
        st_nh["exact_archetype"] = True
        for seed in range(6):
            c = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(seed))
            glyph_variants.draw_notehead(
                c, "quarter", 60.0, 60.0, sp, (0.05, 0.05, 0.05), st_nh, np.random.default_rng(seed)
            )
            gray = c.buf.mean(axis=2)
            ys = np.where(gray < 0.75)[0]
            assert len(ys) > 10
            v_span = float(ys.max() - ys.min() + 1)
            assert v_span <= 1.35 * sp, (
                f"Sharpie chisel '{arch}' seed={seed} oversized vertical span: {v_span:.1f} px > {1.35 * sp:.1f} px"
            )

    # Key+4 sharps (F# C# G# D#) must stay as 4 separated glyphs, not one solid black smudge
    c_ks = StrokeCanvas(240, 140, (1.0, 1.0, 1.0), rng=np.random.default_rng(21))
    xs_sharp = [50.0, 72.0, 94.0, 116.0]
    ys_sharp = [48.0, 72.0, 40.0, 64.0]
    for sx, sy in zip(xs_sharp, ys_sharp):
        structural_glyphs.draw_accidental_variant(
            c_ks, sx, sy, sp, "sharp", "classic_neat", st, np.random.default_rng(21), color_rgb=(0.05, 0.05, 0.05)
        )
    gray_ks = c_ks.buf.mean(axis=2)
    # Between adjacent sharp centers, verify ink does not clot into a solid wall (vertical ink density < 0.55)
    for i in range(len(xs_sharp) - 1):
        mid_x = int(round(0.5 * (xs_sharp[i] + xs_sharp[i + 1])))
        col_slice = gray_ks[30:95, max(0, mid_x - 1): mid_x + 2]
        dark_frac = float((col_slice < 0.55).mean())
        assert dark_frac < 0.55, (
            f"Sharpie chisel key+4 sharps clotted between sharp {i} and {i+1}: dark_frac={dark_frac:.3f}"
        )
