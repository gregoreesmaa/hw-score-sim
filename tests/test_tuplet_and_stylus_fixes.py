"""Unit tests for sloped/notehead-side tuplets, split_curved_arc/headless_bar,
style-matched upright/italic tuplet digits, and tablet-stylus implement physics.
"""

from __future__ import annotations

import numpy as np

from hw_score_sim import expressive_glyphs, modern_presets, renderer, stroke_engine


def test_sloped_tuplet_brackets_and_clearance() -> None:
    """Beamed tuplets should get sloped brackets (~55%), clamped to |slope|<=0.35,
    and cleanly clear all intermediate noteheads/stems.
    """
    sp = 14.0
    # Rising beamed triplet with an intermediate peak that the bracket must clear.
    t_items = [
        (100.0, 120.0, 180.0, 3, 1, 2, True),
        (135.0, 95.0, 175.0, 3, 1, 2, True),
        (170.0, 70.0, 140.0, 3, 1, 2, True),
    ]
    rng = np.random.default_rng(12345)
    n_trials = 400
    n_sloped = 0
    for _ in range(n_trials):
        tx0, ty0, tx1, ty1, above = renderer._compute_tuplet_bracket_geometry(t_items, sp, rng)
        dx = tx1 - tx0
        slope = (ty1 - ty0) / dx
        assert abs(slope) <= 0.35 + 1e-9
        if abs(ty1 - ty0) > 1e-6:
            n_sloped += 1
        # Verify clearance against every item (including intermediate peak).
        for it in t_items:
            u = float(np.clip((it[0] - tx0) / dx, 0.0, 1.0))
            y_line = ty0 + u * (ty1 - ty0)
            if above:
                assert y_line <= it[1] - sp * 0.35 + 1e-6
            else:
                assert y_line >= it[2] + sp * 0.35 - 1e-6

    sloped_frac = n_sloped / n_trials
    assert 0.42 <= sloped_frac <= 0.68, f"Expected ~55% sloped beamed tuplets, got {sloped_frac:.3f}"


def test_sloped_tuplet_clamps_steep_slope_and_keeps_unbeamed_flat() -> None:
    """Very steep beamed tuplets must clamp |slope| <= 0.35; unbeamed tuplets stay flat."""
    sp = 14.0
    steep_beamed = [
        (100.0, 200.0, 260.0, 3, 1, 2, True),
        (130.0, 40.0, 100.0, 3, 1, 2, True),
    ]
    rng = np.random.default_rng(77)
    saw_clamped = False
    for _ in range(100):
        tx0, ty0, tx1, ty1, _ = renderer._compute_tuplet_bracket_geometry(steep_beamed, sp, rng)
        slope = (ty1 - ty0) / (tx1 - tx0)
        assert abs(slope) <= 0.35 + 1e-9
        if abs(abs(slope) - 0.35) < 1e-6:
            saw_clamped = True
    assert saw_clamped, "Expected steep beamed tuplet slope to clamp at 0.35"

    unbeamed = [
        (100.0, 120.0, 180.0, 3, 1, 2, False),
        (160.0, 80.0, 140.0, 3, 1, 2, False),
    ]
    for _ in range(50):
        tx0, ty0, tx1, ty1, _ = renderer._compute_tuplet_bracket_geometry(unbeamed, sp, rng)
        assert ty0 == ty1


def test_notehead_side_tuplet_placement_rate() -> None:
    """~25-30% of tuplets should flip to notehead-side placement while clearing noteheads."""
    sp = 14.0
    # Predominantly stem-up (sdir_avg > 0 -> default above=True; flipped -> above=False)
    t_items = [
        (100.0, 100.0, 170.0, 3, 1, 2, True),
        (140.0, 100.0, 170.0, 3, 1, 2, True),
        (180.0, 100.0, 170.0, 3, 1, 2, True),
    ]
    rng = np.random.default_rng(2026)
    n_trials = 500
    n_flipped = 0
    for _ in range(n_trials):
        tx0, ty0, tx1, ty1, above = renderer._compute_tuplet_bracket_geometry(t_items, sp, rng)
        if not above:
            n_flipped += 1
            assert ty0 >= 170.0 + sp * 0.35 - 1e-6
            assert ty1 >= 170.0 + sp * 0.35 - 1e-6
    flip_frac = n_flipped / n_trials
    assert 0.20 <= flip_frac <= 0.36, f"Expected ~28% notehead-side flips, got {flip_frac:.3f}"


def test_split_curved_arc_and_headless_bar_archetypes() -> None:
    """split_curved_arc and headless_bar must be registered and draw valid ink strokes."""
    assert "split_curved_arc" in expressive_glyphs.TUPLET_ARCHETYPES
    assert "headless_bar" in expressive_glyphs.TUPLET_ARCHETYPES

    style = modern_presets.get_modern_preset("modern_tablet_stylus", jitter=False)
    ink = (0.1, 0.1, 0.1)

    for arch in ("split_curved_arc", "headless_bar"):
        for above in (True, False):
            canvas = stroke_engine.StrokeCanvas(240, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(42))
            rng = np.random.default_rng(42)
            expressive_glyphs.draw_tuplet_variant(
                canvas, 30.0, 60.0, 200.0, 48.0, 3, above, 14.0, ink, style, rng, archetype=arch
            )
            img = canvas.to_uint8()
            dark_pixels = int(np.sum(img.mean(axis=2) < 230))
            assert dark_pixels > 40, f"{arch} (above={above}) drew too few pixels ({dark_pixels})"


def test_tuplet_digits_match_style_archetype_upright_slant_and_scale(monkeypatch) -> None:
    """Tuplet numerals must inherit scribe timesig_archetype, sample upright 0 deg (~35%)
    vs italic 6..14 deg (~65%), and span num_scale in [0.45, 0.82].
    """
    seen_calls: list[tuple[str, float, float]] = []
    orig_draw_digit = expressive_glyphs._draw_ts_digit

    def _spy(canvas, digit, cx, cy, digit_sp, color_rgb, style, rng, sx, sy, w_mult, extra_slant, arch):
        seen_calls.append((arch, float(extra_slant), float(digit_sp)))
        return orig_draw_digit(canvas, digit, cx, cy, digit_sp, color_rgb, style, rng, sx, sy, w_mult, extra_slant, arch)

    monkeypatch.setattr(expressive_glyphs, "_draw_ts_digit", _spy)

    sp = 14.0
    style = {
        "name": "jazz_realbook_sketch",
        "timesig_archetype": "jazz_realbook_chisel",
        "tuplet_archetype": "split_curved_arc",
    }
    canvas = stroke_engine.StrokeCanvas(240, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(99))
    rng = np.random.default_rng(99)
    n_trials = 300
    for _ in range(n_trials):
        expressive_glyphs.draw_tuplet_variant(
            canvas, 30.0, 55.0, 190.0, 55.0, 3, True, sp, (0.1, 0.1, 0.1), style, rng
        )

    assert len(seen_calls) == n_trials
    archs = {c[0] for c in seen_calls}
    assert archs == {"jazz_realbook_chisel"}, f"Expected style-matched archetype, got {archs}"

    slants = [c[1] for c in seen_calls]
    upright_frac = sum(1 for s in slants if s == 0.0) / n_trials
    assert 0.24 <= upright_frac <= 0.46, f"Expected ~35% upright digits, got {upright_frac:.3f}"
    italic_slants = [s for s in slants if s != 0.0]
    assert italic_slants and min(italic_slants) >= 6.0 and max(italic_slants) <= 14.0

    scales = [c[2] / sp for c in seen_calls]
    assert min(scales) >= 0.45 - 1e-6
    assert max(scales) <= 0.82 + 1e-6
    assert max(scales) > 0.72, f"Expected num_scale to expand beyond 0.62 up to 0.82, got max={max(scales):.3f}"


def test_modern_tablet_stylus_infers_stylus_implement() -> None:
    """modern_tablet_stylus must infer 'stylus' (not 'quill' or 'pencil') in stroke_engine."""
    preset = modern_presets.get_modern_preset("modern_tablet_stylus", jitter=False)
    assert stroke_engine._infer_implement(preset) == "stylus"
    assert stroke_engine._infer_implement({"implement": "tablet_stylus"}) == "stylus"
    assert stroke_engine._infer_implement({"name": "ipad_stylus_clean"}) == "stylus"
    assert stroke_engine._infer_implement({"is_tablet_stylus": True}) == "stylus"

    canvas = stroke_engine.StrokeCanvas(64, 64, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    assert canvas.resolve_implement(preset) == "stylus"

    stylus_thin = stroke_engine._resolve_upstroke_thin(preset, "stylus", 0.72)
    quill_thin = stroke_engine._resolve_upstroke_thin(preset, "quill", 0.72)
    assert 0.0 < stylus_thin < quill_thin
