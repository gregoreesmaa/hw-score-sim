"""Regression tests for Scout FS-5 biomechanical realism fixes."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np

from hw_score_sim import expressive_glyphs, glyph_variants, layout_quirks
from hw_score_sim.stroke_engine import StrokeCanvas, draw_calligraphic_polyline


def test_cram_atten_floor_preserves_dense_burst_crowding_and_separation() -> None:
    """Dense beamed bars keep >=0.35 cram floor without onset inversions or <0.58*sp collisions."""
    sp = 12.0
    n = 24
    beats = np.linspace(0.0, 4.0, n, endpoint=False)
    style = {
        "end_bar_cram": 0.75,
        "bar_end_panic_strength": 0.65,
        "bar_end_panic_start": 0.60,
        "spacing_jitter": 0.02,
    }
    ratios = []
    for seed in range(10):
        xs = layout_quirks.compute_quirky_note_positions(
            beats, 100.0, 420.0, sp, style, np.random.default_rng(seed)
        )
        diffs = np.diff(xs)
        assert np.all(diffs > 0.0)
        assert float(diffs.min()) >= 0.58 * sp
        ratios.append(float(diffs[-6:].mean() / diffs[:6].mean()))
    assert float(np.mean(ratios)) < 0.85

    # Clean/zero-cram style still avoids artificial cramming
    xs_clean = layout_quirks.compute_quirky_note_positions(
        beats, 100.0, 420.0, sp,
        {"end_bar_cram": 0.0, "bar_end_panic_strength": 0.0, "spacing_jitter": 0.0},
        np.random.default_rng(0),
    )
    diffs_clean = np.diff(xs_clean)
    assert abs(float(diffs_clean[-6:].mean() / diffs_clean[:6].mean()) - 1.0) < 0.05


def test_slur_inverse_velocity_width_profile_vs_broad_prior_thick_belly() -> None:
    """Standard HW slurs use inverse-velocity wrist-sweep; heavy_broad_nib_crescent & tablet keep thick belly."""
    t_eval = np.array([0.08, 0.50, 0.92], dtype=np.float64)

    for arch in ("classic_tapered_arc", "flat_hurried_bridge", "overshoot_whip_slur", "shallow_arc_tie"):
        c = StrokeCanvas(200, 90, (1.0, 1.0, 1.0), rng=np.random.default_rng(5))
        with patch("hw_score_sim.expressive_glyphs.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
            expressive_glyphs.draw_slur_variant(
                c, 20.0, 55.0, 180.0, 55.0, -1, 14.0, (0.1, 0.1, 0.1),
                {"end_bar_cram": 0.25, "wobble_px": 0.8}, np.random.default_rng(5),
                is_tie=(arch == "shallow_arc_tie"), archetype=arch,
            )
            assert spy.call_count == 1
            wp = spy.call_args.kwargs.get("width_profile")
            assert wp is not None, f"Missing width_profile for {arch}"
            vals = np.asarray(wp(t_eval), dtype=np.float64)
            assert vals[1] < vals[0] and vals[1] < vals[2], (
                f"Expected thinner mid-span for HW {arch}, got {vals.tolist()}"
            )

    # Broad-prior diversity: heavy_broad_nib_crescent & tablet_stylus retain thick-belly profile
    for arch, st in (
        ("heavy_broad_nib_crescent", {}),
        ("classic_tapered_arc", {"is_tablet_stylus": True}),
    ):
        c = StrokeCanvas(200, 90, (1.0, 1.0, 1.0), rng=np.random.default_rng(5))
        with patch("hw_score_sim.expressive_glyphs.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
            expressive_glyphs.draw_slur_variant(
                c, 20.0, 55.0, 180.0, 55.0, -1, 14.0, (0.1, 0.1, 0.1),
                st, np.random.default_rng(5), archetype=arch,
            )
            wp = spy.call_args.kwargs.get("width_profile")
            assert wp is not None
            vals = np.asarray(wp(t_eval), dtype=np.float64)
            assert vals[1] > vals[0] and vals[1] > vals[2], (
                f"Expected thick mid-span for {arch}/{st}, got {vals.tolist()}"
            )


def test_default_within_page_allograph_mix_prob_capped_for_scribe_coherence() -> None:
    """Default within-page allograph mixing is capped <= 0.15 even on fast 16th/32nd runs."""
    called_archs: list[str] = []
    orig_fn = glyph_variants._draw_blob_with_fill_density

    def _spy(*args, **kwargs):
        called_archs.append(kwargs.get("arch", "oval"))
        return orig_fn(*args, **kwargs)

    c = StrokeCanvas(80, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    with patch("hw_score_sim.glyph_variants._draw_blob_with_fill_density", side_effect=_spy):
        for s in range(200):
            glyph_variants.draw_notehead(
                c, "16th", 40.0, 40.0, 14.0, (0.1, 0.1, 0.1),
                {"notehead_archetype": "oval", "exact_archetype": False, "wobble_px": 1.4},
                np.random.default_rng(500 + s),
            )
    # Note: heavy_wedge neighbor bypasses _draw_blob_with_fill_density, so count oval hits directly.
    oval_frac = sum(1 for a in called_archs if a == "oval") / 200.0
    assert oval_frac >= 0.79, f"Dominant hand archetype too diluted on default fast run: oval_frac={oval_frac:.3f}"
