"""Unit tests for Wave A-3 of Handwritten Stylistic Liberties (hw-score-sim)."""

from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim import glyph_variants as gv
from hw_score_sim import structural_glyphs as sg
from hw_score_sim.stroke_engine import StrokeCanvas

INK = (0.08, 0.08, 0.10)
BG = (1.0, 1.0, 1.0)


def _canvas(w: int, h: int) -> StrokeCanvas:
    return StrokeCanvas(w, h, BG, rng=np.random.default_rng(0))


def _ink_mask(canvas: StrokeCanvas) -> np.ndarray:
    return np.mean(canvas.buf, axis=2) < 0.92


def _ink_count(canvas: StrokeCanvas) -> int:
    return int(_ink_mask(canvas).sum())


def _l1_diff(c1: StrokeCanvas, c2: StrokeCanvas) -> float:
    return float(np.mean(np.abs(c1.buf - c2.buf)))


def _ink_x_span(canvas: StrokeCanvas) -> float:
    xs = np.where(_ink_mask(canvas))[1]
    assert len(xs) > 0
    return float(xs.max() - xs.min())


def _ink_x_com(canvas: StrokeCanvas) -> float:
    mask = _ink_mask(canvas)
    xs = np.where(mask)[1]
    assert len(xs) > 0
    return float(np.mean(xs))


def _ink_y_min(canvas: StrokeCanvas) -> float:
    ys = np.where(_ink_mask(canvas))[0]
    assert len(ys) > 0
    return float(ys.min())


# ---------------------------------------------------------------------------
# 1. Measure-repeat archetypes & numeral modes
# ---------------------------------------------------------------------------


def test_measure_repeat_archetypes_all_render_and_distinct() -> None:
    expected = (
        "classic_percent",
        "dotless_slash",
        "hollow_ring_percent",
        "heavy_jazz_marker",
        "four_dot_archival",
        "curved_s_slash",
    )
    assert gv.MEASURE_REPEAT_ARCHETYPES == expected
    canvases = {}
    for arch in gv.MEASURE_REPEAT_ARCHETYPES:
        c = _canvas(160, 140)
        gv.draw_measure_repeat(
            c, 80.0, 80.0, 14.0, 1, INK,
            {"measure_repeat_archetype": arch, "wobble_px": 0.2},
            np.random.default_rng(101),
        )
        assert _ink_count(c) > 60, f"archetype {arch} drew too little ink"
        canvases[arch] = c

    names = list(canvases.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = _l1_diff(canvases[names[i]], canvases[names[j]])
            assert diff > 0.001, f"{names[i]} and {names[j]} are not visually distinct (diff={diff})"

    # Backwards-compatible default matches explicit classic_percent + always
    c_def = _canvas(160, 140)
    c_exp = _canvas(160, 140)
    gv.draw_measure_repeat(c_def, 80.0, 80.0, 14.0, 2, INK, {}, np.random.default_rng(77))
    gv.draw_measure_repeat(
        c_exp, 80.0, 80.0, 14.0, 2, INK,
        {"measure_repeat_archetype": "classic_percent", "mrep_numeral_mode": "always"},
        np.random.default_rng(77),
    )
    assert np.allclose(c_def.buf, c_exp.buf)


def test_measure_repeat_numeral_modes() -> None:
    sp = 14.0
    cy = 90.0
    # Upper numeral region: y < cy - 1.7 * sp
    y_cut = int(cy - 1.7 * sp)

    c_always = _canvas(160, 140)
    c_unnum2 = _canvas(160, 140)
    c_unnum4 = _canvas(160, 140)
    c_brack = _canvas(160, 140)
    c_circ = _canvas(160, 140)

    gv.draw_measure_repeat(c_always, 80.0, cy, sp, 2, INK, {"mrep_numeral_mode": "always"}, np.random.default_rng(11))
    gv.draw_measure_repeat(c_unnum2, 80.0, cy, sp, 2, INK, {"mrep_numeral_mode": "unnumbered_2bar"}, np.random.default_rng(11))
    gv.draw_measure_repeat(c_unnum4, 80.0, cy, sp, 4, INK, {"mrep_numeral_mode": "unnumbered_2bar"}, np.random.default_rng(11))
    gv.draw_measure_repeat(c_brack, 80.0, cy, sp, 2, INK, {"mrep_numeral_mode": "bracketed_above"}, np.random.default_rng(11))
    gv.draw_measure_repeat(c_circ, 80.0, cy, sp, 2, INK, {"mrep_numeral_mode": "circled_numeral"}, np.random.default_rng(11))

    top_always = int(_ink_mask(c_always)[:y_cut, :].sum())
    top_unnum2 = int(_ink_mask(c_unnum2)[:y_cut, :].sum())
    top_unnum4 = int(_ink_mask(c_unnum4)[:y_cut, :].sum())
    top_brack = int(_ink_mask(c_brack)[:y_cut, :].sum())
    top_circ = int(_ink_mask(c_circ)[:y_cut, :].sum())

    assert top_always > 15
    assert top_unnum2 == 0
    assert top_unnum4 > 15
    assert top_brack > top_always + 15
    assert top_circ > top_always + 15
    assert _l1_diff(c_brack, c_circ) > 0.001


# ---------------------------------------------------------------------------
# 2. Flags & special notehead morphology
# ---------------------------------------------------------------------------


def test_flags_connected_and_left_on_downstem() -> None:
    sp = 14.0
    # Connected multi-flag (16th / 32nd) vs standard separate flags
    c_sep = _canvas(120, 140)
    c_conn = _canvas(120, 140)
    gv.draw_stem_and_flag(
        c_sep, 60.0, 100.0, 45.0, sp, 2, True, INK,
        {"multi_flag_connected_prob": 0.0, "is_tablet_stylus": True},
        np.random.default_rng(21),
    )
    gv.draw_stem_and_flag(
        c_conn, 60.0, 100.0, 45.0, sp, 2, True, INK,
        {"multi_flag_connected_prob": 1.0, "is_tablet_stylus": True},
        np.random.default_rng(21),
    )
    assert _ink_count(c_conn) > 40
    assert _l1_diff(c_sep, c_conn) > 0.001

    # Left-side flag on down-stem moves ink left of x=60
    c_right = _canvas(120, 140)
    c_left = _canvas(120, 140)
    gv.draw_stem_and_flag(
        c_right, 60.0, 35.0, 95.0, sp, 1, False, INK,
        {"flag_left_on_downstem_prob": 0.0, "is_tablet_stylus": True},
        np.random.default_rng(22),
    )
    gv.draw_stem_and_flag(
        c_left, 60.0, 35.0, 95.0, sp, 1, False, INK,
        {"flag_left_on_downstem_prob": 1.0, "is_tablet_stylus": True},
        np.random.default_rng(22),
    )
    # Check flag region near tip (y in 65..110)
    right_flag_x = np.where(_ink_mask(c_right)[65:115, :])[1]
    left_flag_x = np.where(_ink_mask(c_left)[65:115, :])[1]
    assert float(np.mean(right_flag_x)) > 61.5
    assert float(np.mean(left_flag_x)) < 58.5

    # Up-stem ignores flag_left_on_downstem_prob
    c_up0 = _canvas(120, 140)
    c_up1 = _canvas(120, 140)
    gv.draw_stem_and_flag(
        c_up0, 60.0, 100.0, 45.0, sp, 1, True, INK,
        {"flag_left_on_downstem_prob": 0.0, "is_tablet_stylus": True},
        np.random.default_rng(23),
    )
    gv.draw_stem_and_flag(
        c_up1, 60.0, 100.0, 45.0, sp, 1, True, INK,
        {"flag_left_on_downstem_prob": 1.0, "is_tablet_stylus": True},
        np.random.default_rng(23),
    )
    assert np.allclose(c_up0.buf, c_up1.buf)


def test_notehead_breve_slash_x_diamond_morphology() -> None:
    sp = 16.0
    # Breve styles
    breve_c = {}
    for bs in ("double_bar_oval", "single_bar_oval", "box_rect"):
        c = _canvas(100, 80)
        gv.draw_notehead(c, "breve", 50.0, 40.0, sp, INK, {"breve_style": bs, "exact_archetype": True}, np.random.default_rng(31))
        assert _ink_count(c) > 50
        breve_c[bs] = c
    assert _l1_diff(breve_c["double_bar_oval"], breve_c["single_bar_oval"]) > 0.001
    assert _l1_diff(breve_c["double_bar_oval"], breve_c["box_rect"]) > 0.001
    assert _l1_diff(breve_c["single_bar_oval"], breve_c["box_rect"]) > 0.001

    # Slash styles (filled & half)
    slash_c = {}
    for ss in ("parallelogram", "single_chisel", "thin_hollow"):
        c = _canvas(100, 90)
        gv.draw_notehead(c, "quarter", 50.0, 45.0, sp, INK, {"slash_style": ss}, np.random.default_rng(32), notehead_shape="nh-slash")
        assert _ink_count(c) > 40
        slash_c[ss] = c
    assert _l1_diff(slash_c["parallelogram"], slash_c["single_chisel"]) > 0.001
    assert _l1_diff(slash_c["parallelogram"], slash_c["thin_hollow"]) > 0.002
    assert _l1_diff(slash_c["single_chisel"], slash_c["thin_hollow"]) > 0.002
    # Bold parallelogram keeps high ink density
    assert _ink_count(slash_c["parallelogram"]) > _ink_count(slash_c["thin_hollow"])

    # x_head_aspect
    c_xn = _canvas(100, 80)
    c_xw = _canvas(100, 80)
    gv.draw_notehead(c_xn, "quarter", 50.0, 40.0, sp, INK, {"x_head_aspect": 0.65}, np.random.default_rng(33), notehead_shape="nh-x")
    gv.draw_notehead(c_xw, "quarter", 50.0, 40.0, sp, INK, {"x_head_aspect": 1.35}, np.random.default_rng(33), notehead_shape="nh-x")
    assert _ink_x_span(c_xw) > _ink_x_span(c_xn) + 6.0

    # diamond_angle_deg
    c_dn = _canvas(100, 80)
    c_dp = _canvas(100, 80)
    gv.draw_notehead(c_dn, "half", 50.0, 40.0, sp, INK, {"diamond_angle_deg": -20.0}, np.random.default_rng(34), notehead_shape="nh-diamond")
    gv.draw_notehead(c_dp, "half", 50.0, 40.0, sp, INK, {"diamond_angle_deg": 5.0}, np.random.default_rng(34), notehead_shape="nh-diamond")
    assert _l1_diff(c_dn, c_dp) > 0.001


def test_ledger_asymmetry_and_signed_slant() -> None:
    sp = 16.0
    c_l = _canvas(120, 60)
    c_r = _canvas(120, 60)
    gv.draw_ledger_line(c_l, 60.0, 30.0, sp, INK, {"ledger_style": "crisp", "ledger_asymmetry": -0.35, "is_tablet_stylus": True}, np.random.default_rng(41))
    gv.draw_ledger_line(c_r, 60.0, 30.0, sp, INK, {"ledger_style": "crisp", "ledger_asymmetry": 0.45, "is_tablet_stylus": True}, np.random.default_rng(41))
    assert _ink_x_com(c_r) > _ink_x_com(c_l) + 6.0

    # Signed slant: positive (+6..+14) slopes down-right (right y > left y); negative (-15..-8) slopes up-right (right y < left y)
    c_neg = _canvas(120, 60)
    c_pos = _canvas(120, 60)
    gv.draw_ledger_line(c_neg, 60.0, 30.0, sp, INK, {"ledger_style": "slanted", "ledger_slant_sign": -1, "is_tablet_stylus": True}, np.random.default_rng(42))
    gv.draw_ledger_line(c_pos, 60.0, 30.0, sp, INK, {"ledger_style": "slanted", "ledger_slant_sign": 1, "is_tablet_stylus": True}, np.random.default_rng(42))
    neg_ys_l = np.where(_ink_mask(c_neg)[:, :55])[0]
    neg_ys_r = np.where(_ink_mask(c_neg)[:, 65:])[0]
    pos_ys_l = np.where(_ink_mask(c_pos)[:, :55])[0]
    pos_ys_r = np.where(_ink_mask(c_pos)[:, 65:])[0]
    assert float(np.mean(neg_ys_r)) < float(np.mean(neg_ys_l)) - 1.5
    assert float(np.mean(pos_ys_r)) > float(np.mean(pos_ys_l)) + 1.5


# ---------------------------------------------------------------------------
# 3. Accidentals
# ---------------------------------------------------------------------------


def test_accidental_wave_a3_variants() -> None:
    sp = 16.0
    base = {"is_tablet_stylus": True}

    # double_sharp_style
    ds_c = {}
    for ds in ("classic_blobs", "bare_x", "double_hash", "serif_cross"):
        c = _canvas(100, 100)
        sg.draw_accidental_variant(c, 50.0, 50.0, sp, "double_sharp", "classic_neat", {**base, "double_sharp_style": ds}, np.random.default_rng(51), color_rgb=INK)
        assert _ink_count(c) > 25
        ds_c[ds] = c
    ds_names = list(ds_c.keys())
    for i in range(len(ds_names)):
        for j in range(i + 1, len(ds_names)):
            assert _l1_diff(ds_c[ds_names[i]], ds_c[ds_names[j]]) > 0.001

    # sharp_crossbar_tilt_deg
    c_sh_neg = _canvas(100, 100)
    c_sh_pos = _canvas(100, 100)
    sg.draw_accidental_variant(c_sh_neg, 50.0, 50.0, sp, "sharp", "classic_neat", {**base, "sharp_crossbar_tilt_deg": -4.0}, np.random.default_rng(52), color_rgb=INK)
    sg.draw_accidental_variant(c_sh_pos, 50.0, 50.0, sp, "sharp", "classic_neat", {**base, "sharp_crossbar_tilt_deg": 22.0}, np.random.default_rng(52), color_rgb=INK)
    assert _l1_diff(c_sh_neg, c_sh_pos) > 0.001

    # flat_stem_height_sp
    c_fl_short = _canvas(100, 100)
    c_fl_tall = _canvas(100, 100)
    sg.draw_accidental_variant(c_fl_short, 50.0, 60.0, sp, "flat", "classic_neat", {**base, "flat_stem_height_sp": 1.05}, np.random.default_rng(53), color_rgb=INK)
    sg.draw_accidental_variant(c_fl_tall, 50.0, 60.0, sp, "flat", "classic_neat", {**base, "flat_stem_height_sp": 1.95}, np.random.default_rng(53), color_rgb=INK)
    assert _ink_y_min(c_fl_tall) < _ink_y_min(c_fl_short) - 8.0

    # flat_belly_fill_prob
    c_fl_hollow = _canvas(100, 100)
    c_fl_filled = _canvas(100, 100)
    sg.draw_accidental_variant(c_fl_hollow, 50.0, 60.0, sp, "flat", "classic_neat", {**base, "flat_belly_fill_prob": 0.0}, np.random.default_rng(54), color_rgb=INK)
    sg.draw_accidental_variant(c_fl_filled, 50.0, 60.0, sp, "flat", "classic_neat", {**base, "flat_belly_fill_prob": 1.0}, np.random.default_rng(54), color_rgb=INK)
    assert _ink_count(c_fl_filled) > _ink_count(c_fl_hollow) + 12

    # double_flat_kerning_sp
    c_df_tight = _canvas(100, 100)
    c_df_wide = _canvas(100, 100)
    sg.draw_accidental_variant(c_df_tight, 50.0, 60.0, sp, "double_flat", "classic_neat", {**base, "double_flat_kerning_sp": 0.18}, np.random.default_rng(55), color_rgb=INK)
    sg.draw_accidental_variant(c_df_wide, 50.0, 60.0, sp, "double_flat", "classic_neat", {**base, "double_flat_kerning_sp": 0.44}, np.random.default_rng(55), color_rgb=INK)
    assert _ink_x_span(c_df_wide) > _ink_x_span(c_df_tight) + 4.0

    # microtone_style
    for mk in ("quarter_sharp", "three_quarters_sharp", "quarter_flat", "three_quarters_flat"):
        c_sz = _canvas(100, 110)
        c_ar = _canvas(100, 110)
        c_sl = _canvas(100, 110)
        sg.draw_accidental_variant(c_sz, 50.0, 60.0, sp, mk, "classic_neat", {**base, "microtone_style": "stein_zimmermann"}, np.random.default_rng(56), color_rgb=INK)
        sg.draw_accidental_variant(c_ar, 50.0, 60.0, sp, mk, "classic_neat", {**base, "microtone_style": "arrowed"}, np.random.default_rng(56), color_rgb=INK)
        sg.draw_accidental_variant(c_sl, 50.0, 60.0, sp, mk, "classic_neat", {**base, "microtone_style": "slashed_flat"}, np.random.default_rng(56), color_rgb=INK)
        assert _ink_count(c_sz) > 20
        assert _ink_count(c_ar) > 20
        assert _ink_count(c_sl) > 20
        assert _l1_diff(c_sz, c_ar) > 0.001
        if "flat" in mk:
            assert _l1_diff(c_sz, c_sl) > 0.001
            assert _l1_diff(c_ar, c_sl) > 0.001


# ---------------------------------------------------------------------------
# 4. Clefs & repeat barlines
# ---------------------------------------------------------------------------


def test_repeat_four_dots_bar_styles_and_wing_styles() -> None:
    sp = 14.0
    y_top, y_bot = 40.0, 40.0 + 4.0 * sp
    base = {"is_tablet_stylus": True}

    # repeat_four_dots_prob
    c2 = _canvas(120, 140)
    c4 = _canvas(120, 140)
    sg.draw_barline_variant(c2, 60.0, y_top, y_bot, sp, "repeat_start", "crisp_vertical", {**base, "repeat_four_dots_prob": 0.0}, np.random.default_rng(61), color_rgb=INK)
    sg.draw_barline_variant(c4, 60.0, y_top, y_bot, sp, "repeat_start", "crisp_vertical", {**base, "repeat_four_dots_prob": 1.0}, np.random.default_rng(61), color_rgb=INK)
    assert _ink_count(c4) > _ink_count(c2) + 15

    # repeat_bar_style
    for bkind in ("repeat_start", "repeat_end", "repeat_both"):
        b_canv = {}
        for rbs in ("standard", "single_bar", "double_thin", "heavy_center"):
            c = _canvas(120, 140)
            sg.draw_barline_variant(c, 60.0, y_top, y_bot, sp, bkind, "crisp_vertical", {**base, "repeat_bar_style": rbs}, np.random.default_rng(62), color_rgb=INK)
            assert _ink_count(c) > 40
            b_canv[rbs] = c
        rbs_names = list(b_canv.keys())
        for i in range(len(rbs_names)):
            for j in range(i + 1, len(rbs_names)):
                assert _l1_diff(b_canv[rbs_names[i]], b_canv[rbs_names[j]]) > 0.0008

    # repeat_wing_style
    w_canv = {}
    for ws in ("curved_horn", "square_bracket", "filled_wedge"):
        c = _canvas(120, 140)
        sg.draw_barline_variant(
            c, 60.0, y_top, y_bot, sp, "repeat_start", "crisp_vertical",
            {**base, "winged_repeat_prob": 1.0, "repeat_wing_style": ws},
            np.random.default_rng(63), color_rgb=INK,
        )
        assert _ink_count(c) > 60
        w_canv[ws] = c
    assert _l1_diff(w_canv["curved_horn"], w_canv["square_bracket"]) > 0.001
    assert _l1_diff(w_canv["curved_horn"], w_canv["filled_wedge"]) > 0.001
    assert _l1_diff(w_canv["square_bracket"], w_canv["filled_wedge"]) > 0.001


def test_new_clef_archetypes_and_percussion_clef_styles() -> None:
    sp = 14.0
    base = {"is_tablet_stylus": True}

    for new_arch in ("historical_h_c_clef", "closed_loop_bass", "vertical_slash_bass"):
        assert new_arch in sg.CLEF_ARCHETYPES

    # historical_h_c_clef distinct from classic_engraved on C-3
    c_c_cls = _canvas(100, 120)
    c_c_h = _canvas(100, 120)
    sg.draw_clef_variant(c_c_cls, 50.0, 60.0, sp, "C-3", "classic_engraved", base, np.random.default_rng(71), color_rgb=INK)
    sg.draw_clef_variant(c_c_h, 50.0, 60.0, sp, "C-3", "historical_h_c_clef", base, np.random.default_rng(71), color_rgb=INK)
    assert _ink_count(c_c_h) > 50
    assert _l1_diff(c_c_cls, c_c_h) > 0.003

    # closed_loop_bass & vertical_slash_bass distinct from classic_engraved & each other on F-4
    c_f_cls = _canvas(100, 120)
    c_f_loop = _canvas(100, 120)
    c_f_slash = _canvas(100, 120)
    sg.draw_clef_variant(c_f_cls, 50.0, 60.0, sp, "F-4", "classic_engraved", base, np.random.default_rng(72), color_rgb=INK)
    sg.draw_clef_variant(c_f_loop, 50.0, 60.0, sp, "F-4", "closed_loop_bass", base, np.random.default_rng(72), color_rgb=INK)
    sg.draw_clef_variant(c_f_slash, 50.0, 60.0, sp, "F-4", "vertical_slash_bass", base, np.random.default_rng(72), color_rgb=INK)
    assert _ink_count(c_f_loop) > 40
    assert _ink_count(c_f_slash) > 30
    assert _l1_diff(c_f_cls, c_f_loop) > 0.002
    assert _l1_diff(c_f_cls, c_f_slash) > 0.002
    assert _l1_diff(c_f_loop, c_f_slash) > 0.002

    # Percussion clef styles
    p_canv = {}
    for ps in ("double_bar", "hollow_box", "double_slash", "heavy_block"):
        c = _canvas(100, 100)
        sg.draw_clef_variant(c, 50.0, 50.0, sp, "clef-p-2", "classic_engraved", {**base, "percussion_clef_style": ps}, np.random.default_rng(73), color_rgb=INK)
        assert _ink_count(c) > 40
        p_canv[ps] = c
    p_names = list(p_canv.keys())
    for i in range(len(p_names)):
        for j in range(i + 1, len(p_names)):
            assert _l1_diff(p_canv[p_names[i]], p_canv[p_names[j]]) > 0.002
