"""Unit tests for SimRealism-R1-03 & 04 Calligraphy & Stroke-Physics Upgrades."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from hw_score_sim.expressive_glyphs import draw_slur_variant
from hw_score_sim.glyph_variants import (
    NOTEHEAD_ARCHETYPES,
    NOTEHEAD_FAMILY_NEIGHBORS,
    _draw_blob_with_fill_density,
    draw_beam,
    draw_notehead,
    draw_rest,
    draw_slur_or_tie,
    draw_stem_and_flag,
)
from hw_score_sim.stroke_engine import (
    StrokeCanvas,
    _apply_ink_feather,
    _infer_implement,
    _resolve_upstroke_thin,
    draw_calligraphic_polyline,
    draw_filled_blob,
)
from hw_score_sim.structural_glyphs import (
    CLEF_ARCHETYPES,
    _transform_pts,
    draw_accidental_variant,
    draw_barline_variant,
    draw_clef_variant,
)
from hw_score_sim.styles import BEAM_ARCHETYPES


def _ink_mask(canvas: StrokeCanvas, thresh: float = 0.08) -> np.ndarray:
    """Boolean mask of inked pixels on a white (1.0) canvas."""
    gray = canvas.buf.mean(axis=2)
    return (1.0 - gray) > thresh


def _ink_mass(canvas: StrokeCanvas) -> float:
    """Total darkness (sum of 1 - luminance) on a white canvas."""
    return float(np.sum(1.0 - canvas.buf.mean(axis=2)))


# ---------------------------------------------------------------------------
# 1. stroke_engine.py: halo trim, upstroke/downstroke, ballpoint/pencil,
#    junction_ts, width_profile, unified draw_filled_blob shoulder+granulation
# ---------------------------------------------------------------------------


def test_trimmed_capillary_halo_gain():
    rng = np.random.default_rng(101)
    canvas = StrokeCanvas(64, 64, bg_rgb=(1.0, 1.0, 1.0), rng=rng)
    patch = np.zeros((32, 32), dtype=np.float32)
    patch[12:20, 12:20] = 1.0
    out = _apply_ink_feather(patch, canvas, 0, 0, 32, 32, ink_feather=0.8, edge_crispness=0.0)
    # Outer ring (outside core) should be non-zero yet bounded well below old 0.55x gain.
    outer = out.copy()
    outer[12:20, 12:20] = 0.0
    assert float(outer.max()) > 0.02
    assert float(outer.max()) < 0.38


def test_upstroke_thin_by_implement_and_directional_nib_physics():
    assert 0.15 <= _resolve_upstroke_thin({}, "quill", 0.25) <= 0.32
    assert 0.08 <= _resolve_upstroke_thin({}, "pencil", 0.35) <= 0.15
    assert _resolve_upstroke_thin({}, "marker", 0.90) == 0.0
    assert _infer_implement({"name": "modern_ballpoint_blue"}) == "ballpoint"
    assert _infer_implement({"name": "modern_pencil_hb"}) == "pencil"
    assert _infer_implement({"name": "modern_fineliner_jazz"}) == "marker"
    assert _infer_implement({"name": "baroque_quill_neat"}) == "quill"

    base_style = {
        "name": "baroque_quill_neat",
        "nib_angle_deg": 0.0,  # symmetric for vertical up vs down
        "nib_min_ratio": 0.35,
        "wobble_px": 0.0,
        "tremor_px": 0.0,
        "pressure_var": 0.0,
        "ink_pooling": 0.0,
        "ink_dropout": 0.0,
        "grain_strength": 0.0,
        "ink_var": 0.0,
        "taper_start": 0.0,
        "taper_end": 0.0,
    }
    pts_down = np.array([[40.0, 10.0], [40.0, 90.0]], dtype=np.float64)
    pts_up = np.array([[40.0, 90.0], [40.0, 10.0]], dtype=np.float64)

    c_down = StrokeCanvas(80, 100, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    c_up = StrokeCanvas(80, 100, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    draw_calligraphic_polyline(c_down, pts_down, (0.05, 0.05, 0.05), 6.0, base_style)
    draw_calligraphic_polyline(c_up, pts_up, (0.05, 0.05, 0.05), 6.0, base_style)
    assert _ink_mass(c_down) > _ink_mass(c_up) * 1.15

    # Marker has upstroke_thin=0.0 -> down and up strokes have nearly identical ink mass
    marker_style = dict(base_style, name="modern_fineliner_jazz", nib_min_ratio=0.92)
    cm_down = StrokeCanvas(80, 100, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    cm_up = StrokeCanvas(80, 100, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    draw_calligraphic_polyline(cm_down, pts_down, (0.05, 0.05, 0.05), 6.0, marker_style)
    draw_calligraphic_polyline(cm_up, pts_up, (0.05, 0.05, 0.05), 6.0, marker_style)
    ratio = _ink_mass(cm_down) / max(1e-6, _ink_mass(cm_up))
    assert 0.94 <= ratio <= 1.06


def test_ballpoint_dry_start_and_paste_glob_and_pencil_striation():
    pts = np.array([[10.0, 40.0], [90.0, 40.0], [90.0, 100.0]], dtype=np.float64)
    bp_base = {
        "name": "modern_ballpoint_blue",
        "wobble_px": 0.0,
        "tremor_px": 0.0,
        "pressure_var": 0.0,
        "ink_pooling": 0.0,
        "ink_dropout": 0.0,
        "grain_strength": 0.0,
        "ink_var": 0.0,
        "taper_start": 0.0,
        "taper_end": 0.0,
    }
    # Dry start: first 8 px should be lighter than mid-stroke
    c_dry = StrokeCanvas(120, 120, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(42))
    draw_calligraphic_polyline(
        c_dry, pts, (0.1, 0.2, 0.5), 4.0,
        dict(bp_base, ballpoint_dry_start_prob=1.0, ballpoint_glob_prob=0.0),
    )
    start_dark = float(np.sum(1.0 - c_dry.buf[35:45, 10:15].mean(axis=2)))
    mid_dark = float(np.sum(1.0 - c_dry.buf[35:45, 45:50].mean(axis=2)))
    assert start_dark < mid_dark * 0.85

    # Start paste glob: start region gets extra ink mass
    c_glob = StrokeCanvas(120, 120, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(42))
    draw_calligraphic_polyline(
        c_glob, pts, (0.1, 0.2, 0.5), 4.0,
        dict(bp_base, ballpoint_dry_start_prob=0.0, ballpoint_glob_prob=1.0),
    )
    glob_start_dark = float(np.sum(1.0 - c_glob.buf[34:46, 8:16].mean(axis=2)))
    assert glob_start_dark > start_dark * 1.25

    # Graphite pencil directional micro-striation when grain_strength >= 0.35 and ink_pooling <= 0.05
    p_pts = np.array([[10.0, 40.0], [110.0, 40.0]], dtype=np.float64)
    pencil_style = {
        "name": "modern_pencil_hb",
        "grain_strength": 0.55,
        "ink_pooling": 0.0,
        "wobble_px": 0.0,
        "tremor_px": 0.0,
        "pressure_var": 0.0,
        "ink_dropout": 0.0,
        "ink_var": 0.0,
    }
    c_pen = StrokeCanvas(120, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    c_nop = StrokeCanvas(120, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    draw_calligraphic_polyline(c_pen, p_pts, (0.25, 0.25, 0.27), 8.0, pencil_style)
    draw_calligraphic_polyline(c_nop, p_pts, (0.25, 0.25, 0.27), 8.0, dict(pencil_style, ink_pooling=0.10))
    assert float(np.mean(np.abs(c_pen.buf - c_nop.buf))) > 1e-4


def test_junction_ts_and_width_profile_in_polyline_and_beam():
    pts = np.array([[10.0, 40.0], [150.0, 40.0]], dtype=np.float64)
    st = {
        "wobble_px": 0.0,
        "tremor_px": 0.0,
        "pressure_var": 0.0,
        "ink_pooling": 0.55,
        "ink_dropout": 0.0,
        "grain_strength": 0.0,
        "ink_var": 0.0,
        "taper_start": 0.0,
        "taper_end": 0.0,
        "nib_min_ratio": 0.90,
    }
    # junction_ts adds localized ink pooling & width swell around t=0.5 (x=80)
    c_plain = StrokeCanvas(160, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    c_junc = StrokeCanvas(160, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    draw_calligraphic_polyline(c_plain, pts, (0.1, 0.1, 0.1), 5.0, st, junction_ts=None)
    draw_calligraphic_polyline(c_junc, pts, (0.1, 0.1, 0.1), 5.0, st, junction_ts=[0.5])
    j_zone_plain = float(np.sum(1.0 - c_plain.buf[30:50, 74:86].mean(axis=2)))
    j_zone_junc = float(np.sum(1.0 - c_junc.buf[30:50, 74:86].mean(axis=2)))
    assert j_zone_junc > j_zone_plain * 1.03

    # width_profile modulates width smoothly in a single pass
    c_wp = StrokeCanvas(160, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    draw_calligraphic_polyline(
        c_wp, pts, (0.1, 0.1, 0.1), 6.0, st,
        width_profile=lambda t_arr: 1.8 - 1.4 * t_arr,
    )
    left_mass = float(np.sum(1.0 - c_wp.buf[20:60, 15:55].mean(axis=2)))
    right_mass = float(np.sum(1.0 - c_wp.buf[20:60, 105:145].mean(axis=2)))
    assert left_mass > right_mass * 2.0

    # draw_beam accepts junction_ts across all archetypes and tapered_wedge uses a single call
    c_tw = StrokeCanvas(180, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(9))
    with patch("hw_score_sim.glyph_variants.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
        draw_beam(
            c_tw, 20.0, 40.0, 160.0, 40.0, 16.0, (0.1, 0.1, 0.1),
            {"beam_archetype": "tapered_wedge", "ink_pooling": 0.4},
            np.random.default_rng(9),
            junction_ts=[0.25, 0.75],
        )
        assert spy.call_count == 1
        assert spy.call_args.kwargs.get("junction_ts") == [0.25, 0.75]
        assert spy.call_args.kwargs.get("width_profile") is not None

    for b_arch in BEAM_ARCHETYPES:
        cb = StrokeCanvas(180, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(13))
        draw_beam(
            cb, 20.0, 40.0, 150.0, 42.0, 14.0, (0.1, 0.1, 0.1),
            {"beam_archetype": b_arch, "ink_pooling": 0.35},
            np.random.default_rng(13),
            junction_ts=[0.3, 0.7],
        )
        assert _ink_mass(cb) > 10.0


def test_draw_filled_blob_unified_shoulder_and_granulation():
    c_soft = StrokeCanvas(64, 64, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    c_hard = StrokeCanvas(64, 64, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    draw_filled_blob(
        c_soft, 32.0, 32.0, 10.0, 7.0, -25.0, (0.1, 0.1, 0.1),
        {"ink_shoulder": 3.0, "ink_granulation": 0.0, "ink_pooling": 0.0, "grain_strength": 0.0, "ink_dropout": 0.0, "wobble_px": 0.0},
    )
    draw_filled_blob(
        c_hard, 32.0, 32.0, 10.0, 7.0, -25.0, (0.1, 0.1, 0.1),
        {"ink_shoulder": 0.0, "edge_crispness": 1.0, "ink_granulation": 0.0, "ink_pooling": 0.0, "grain_strength": 0.0, "ink_dropout": 0.0, "wobble_px": 0.0},
    )
    gray_soft = 1.0 - c_soft.buf.mean(axis=2)
    gray_hard = 1.0 - c_hard.buf.mean(axis=2)
    mid_soft = int(np.sum((gray_soft > 0.08) & (gray_soft < 0.75)))
    mid_hard = int(np.sum((gray_hard > 0.08) & (gray_hard < 0.75)))
    assert mid_soft > mid_hard

    # Granulation introduces internal core pigment variance
    c_gran = StrokeCanvas(64, 64, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    draw_filled_blob(
        c_gran, 32.0, 32.0, 12.0, 9.0, -25.0, (0.1, 0.1, 0.1),
        {"ink_shoulder": 2.4, "ink_granulation": 0.75, "ink_pooling": 0.0, "grain_strength": 0.0, "ink_dropout": 0.0, "wobble_px": 0.0},
    )
    core_std_gran = float(np.std(c_gran.buf[28:36, 26:38]))
    core_std_flat = float(np.std(c_soft.buf[28:36, 26:38]))
    assert core_std_gran > core_std_flat + 0.005


# ---------------------------------------------------------------------------
# 2. glyph_variants.py: pen-gesture noteheads, allograph mixing, rest_variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["spiral", "dab"])
@pytest.mark.parametrize("arch", ["oval", "compact", "teardrop"])
def test_pen_gesture_filled_notehead_centroid_and_area(mode: str, arch: str):
    sp = 16.0
    rx, ry = sp * 0.62, sp * 0.45
    nx, ny = 48.0, 48.0
    ref_area = math.pi * rx * ry

    dx_list = []
    dy_list = []
    area_ratios = []
    for seed in range(12):
        rng = np.random.default_rng(200 + seed)
        canvas = StrokeCanvas(96, 96, bg_rgb=(1.0, 1.0, 1.0), rng=rng)
        style = {
            "pen_gesture_notehead_prob": 1.0,
            "pen_gesture_mode": mode,
            "wobble_px": 0.6,
            "tremor_px": 0.15,
            "ink_dropout": 0.05,
            "grain_strength": 0.05,
        }
        _draw_blob_with_fill_density(canvas, nx, ny, rx, ry, -28.0, (0.1, 0.1, 0.1), style, rng, 1.0, sp, arch=arch)
        mask = _ink_mask(canvas, thresh=0.15)
        ys, xs = np.nonzero(mask)
        assert len(xs) > 0
        # Mean centroid across instances stays tightly centered within +-0.025*sp
        dx_list.append(float(np.mean(xs)) - nx)
        dy_list.append(float(np.mean(ys)) - ny)
        area_ratios.append(float(np.sum(mask)) / ref_area)

    assert abs(float(np.mean(dx_list))) <= 0.025 * sp + 0.35
    assert abs(float(np.mean(dy_list))) <= 0.025 * sp + 0.35
    assert float(np.min(area_ratios)) >= 0.85


def test_intra_page_allograph_mixing_and_exact_archetype():
    assert set(NOTEHEAD_FAMILY_NEIGHBORS.keys()) == set(NOTEHEAD_ARCHETYPES)
    for k, nbrs in NOTEHEAD_FAMILY_NEIGHBORS.items():
        assert len(nbrs) >= 2
        for n in nbrs:
            assert n in NOTEHEAD_ARCHETYPES and n != k

    # exact_archetype=True -> never mixes away from forced archetype
    c_exact = StrokeCanvas(80, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    called_archs = []
    orig_fn = _draw_blob_with_fill_density

    def _spy(*args, **kwargs):
        called_archs.append(kwargs.get("arch", "oval"))
        return orig_fn(*args, **kwargs)

    with patch("hw_score_sim.glyph_variants._draw_blob_with_fill_density", side_effect=_spy):
        for s in range(30):
            draw_notehead(
                c_exact, "16th", 40.0, 40.0, 14.0, (0.1, 0.1, 0.1),
                {"notehead_archetype": "oval", "exact_archetype": True},
                np.random.default_rng(s),
            )
    assert all(a == "oval" for a in called_archs)

    # exact_archetype=False on 16th run mixes neighbors with boosted probability
    c_mix = StrokeCanvas(80, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(2))
    called_archs.clear()
    with patch("hw_score_sim.glyph_variants._draw_blob_with_fill_density", side_effect=_spy):
        for s in range(60):
            draw_notehead(
                c_mix, "16th", 40.0, 40.0, 14.0, (0.1, 0.1, 0.1),
                {"notehead_archetype": "oval", "exact_archetype": False, "allograph_mix_prob": 0.25},
                np.random.default_rng(100 + s),
            )
    # Some calls switch to compact/teardrop (which hit _draw_blob_with_fill_density) or heavy_wedge (polyline)
    non_oval_count = 60 - sum(1 for a in called_archs if a == "oval")
    assert 10 <= non_oval_count <= 45


def test_rest_variants_wired_by_default_across_eras():
    for era in ("baroque", "classical", "romantic", "jazz", "modern_20c_21c"):
        for rtype in ("whole", "half", "quarter", "eighth", "16th", "32nd"):
            canvas = StrokeCanvas(96, 96, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(17))
            with patch("hw_score_sim.glyph_variants.draw_pause_variant", wraps=__import__("hw_score_sim.rest_variants", fromlist=["draw_pause_variant"]).draw_pause_variant) as spy:
                draw_rest(canvas, rtype, 48.0, 48.0, 14.0, (0.1, 0.1, 0.1), {"era": era}, np.random.default_rng(17))
                assert spy.call_count == 1
            assert _ink_mass(canvas) > 5.0


def test_single_pass_stems_and_slurs():
    # tapered_quill and whip_taper stems each issue exactly 1 draw_calligraphic_polyline call
    for s_arch in ("tapered_quill", "whip_taper"):
        canvas = StrokeCanvas(80, 120, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(4))
        with patch("hw_score_sim.glyph_variants.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
            draw_stem_and_flag(
                canvas, 40.0, 90.0, 30.0, 14.0, 0, True, (0.1, 0.1, 0.1),
                {"stem_archetype": s_arch}, np.random.default_rng(4),
            )
            assert spy.call_count == 1
            assert spy.call_args.kwargs.get("width_profile") is not None

    # draw_slur_or_tie uses single-pass width_profile
    c_slur = StrokeCanvas(160, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(6))
    with patch("hw_score_sim.glyph_variants.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
        draw_slur_or_tie(c_slur, 20.0, 50.0, 140.0, 50.0, 14.0, True, (0.1, 0.1, 0.1), {}, np.random.default_rng(6))
        assert spy.call_count == 1
        assert spy.call_args.kwargs.get("width_profile") is not None

    # expressive_glyphs.draw_slur_variant uses single-pass width_profile for classic/high/heavy
    for slur_arch in ("classic_tapered_arc", "high_romantic_dome", "heavy_broad_nib_crescent"):
        c_sv = StrokeCanvas(160, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(8))
        with patch("hw_score_sim.expressive_glyphs.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
            draw_slur_variant(c_sv, 20.0, 50.0, 140.0, 50.0, -1, 14.0, (0.1, 0.1, 0.1), {}, np.random.default_rng(8), archetype=slur_arch)
            assert spy.call_count == 1
            assert spy.call_args.kwargs.get("width_profile") is not None


# ---------------------------------------------------------------------------
# 3. structural_glyphs.py: _transform_pts jitter, tapered_quill_bar,
#    natural/sharp/flat/clef allograph expansion
# ---------------------------------------------------------------------------


def test_transform_pts_per_instance_scale_slant_offset_jitter():
    base = np.array([[-0.5, -1.0], [0.5, -1.0], [0.5, 1.0], [-0.5, 1.0]], dtype=np.float64)
    p1 = _transform_pts(base, 50.0, 50.0, 14.0, np.random.default_rng(1), jitter_sp=0.0)
    p2 = _transform_pts(base, 50.0, 50.0, 14.0, np.random.default_rng(2), jitter_sp=0.0)
    # Even with jitter_sp=0, per-instance scale/slant/offset jitter prevents cloning
    assert float(np.max(np.abs(p1 - p2))) > 0.25


def test_tapered_quill_bar_single_pass_width_profile():
    canvas = StrokeCanvas(60, 120, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(12))
    with patch("hw_score_sim.structural_glyphs.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
        draw_barline_variant(canvas, 30.0, 20.0, 100.0, 14.0, "single", "tapered_quill_bar", {}, np.random.default_rng(12))
        assert spy.call_count == 1
        assert spy.call_args.kwargs.get("width_profile") is not None
    assert _ink_mass(canvas) > 15.0


def test_expanded_natural_sharp_flat_and_clef_allographs():
    # All 4 natural variants render distinct, non-empty glyphs
    nat_imgs = []
    for nv in ("asymmetric_tilted", "overshoot_corners", "open_cursive_l7", "broad_nib_heavy_bars"):
        c = StrokeCanvas(80, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(31))
        draw_accidental_variant(c, 40.0, 40.0, 14.0, "natural", "classic_neat", {"natural_variant": nv}, np.random.default_rng(31))
        assert _ink_mass(c) > 8.0
        nat_imgs.append(c.buf.copy())
    # Pairwise distinct
    for i in range(len(nat_imgs)):
        for j in range(i + 1, len(nat_imgs)):
            assert float(np.mean(np.abs(nat_imgs[i] - nat_imgs[j]))) > 1e-3

    # Sharp and flat render cleanly with per-stroke jitter / bowed stem + open bowl
    for kind in ("sharp", "flat"):
        c1 = StrokeCanvas(80, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(41))
        c2 = StrokeCanvas(80, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(42))
        draw_accidental_variant(c1, 40.0, 40.0, 14.0, kind, "classic_neat", {}, np.random.default_rng(41))
        draw_accidental_variant(c2, 40.0, 40.0, 14.0, kind, "classic_neat", {}, np.random.default_rng(42))
        assert _ink_mass(c1) > 8.0 and _ink_mass(c2) > 8.0
        assert float(np.mean(np.abs(c1.buf - c2.buf))) > 1e-3

    # 2-stroke hurried G-clef
    cg = StrokeCanvas(96, 128, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(50))
    with patch("hw_score_sim.structural_glyphs.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
        draw_clef_variant(
            cg, 48.0, 64.0, 14.0, "G-2", "hurried_single_loop",
            {"hurried_two_stroke_g_clef": True}, np.random.default_rng(50),
        )
        assert spy.call_count == 2
    assert _ink_mass(cg) > 20.0

    # Slanted-tick bass-clef dots
    cf = StrokeCanvas(96, 128, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(51))
    with patch("hw_score_sim.structural_glyphs.draw_calligraphic_polyline", wraps=draw_calligraphic_polyline) as spy:
        draw_clef_variant(
            cf, 48.0, 64.0, 14.0, "F-4", "hurried_single_loop",
            {"bass_clef_slanted_ticks": True}, np.random.default_rng(51),
        )
        # 1 body stroke + 2 slanted tick dots
        assert spy.call_count == 3
    assert _ink_mass(cf) > 15.0

    # Differentiated fallthrough C-clefs
    c_archs = ("beethoven_wild_slash", "chopin_delicate_spiral", "jazz_realbook_bold", "calligraphic_broad_nib")
    c_imgs = []
    for arch in c_archs:
        cc = StrokeCanvas(96, 128, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(60))
        draw_clef_variant(cc, 48.0, 64.0, 14.0, "C-3", arch, {}, np.random.default_rng(60))
        assert _ink_mass(cc) > 15.0
        c_imgs.append(cc.buf.copy())
    for i in range(len(c_imgs)):
        for j in range(i + 1, len(c_imgs)):
            assert float(np.mean(np.abs(c_imgs[i] - c_imgs[j]))) > 1e-3
