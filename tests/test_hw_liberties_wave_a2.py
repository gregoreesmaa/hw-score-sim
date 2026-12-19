"""Unit tests for Wave A-2 Handwritten Stylistic Liberties (expressive_glyphs + rest_variants)."""

from __future__ import annotations

import unittest

import numpy as np

from hw_score_sim import expressive_glyphs as eg
from hw_score_sim.rest_variants import (
    ALL_NEW_PAUSE_ARCHETYPES,
    BAR_REST_ARCHETYPES,
    FLAGGED_REST_ARCHETYPES,
    NEW_QUARTER_REST_ARCHETYPES,
    PAUSE_ARCHETYPE_DESCRIPTIONS,
    draw_pause_variant,
)
from hw_score_sim.stroke_engine import StrokeCanvas


PAPER_BG = (0.98, 0.96, 0.92)
INK_RGB = (0.10, 0.09, 0.08)

BASE_STYLE = {
    "name": "wave_a2_test_scribe",
    "era": "romantic",
    "ink_rgb": INK_RGB,
    "nib_angle_deg": 30.0,
    "nib_min_ratio": 0.35,
    "stroke_scale": 1.0,
    "wobble_px": 0.30,
    "tremor_px": 0.12,
    "ink_dropout": 0.0,
    "grain_strength": 0.02,
    "ink_var": 0.02,
    "ink_pooling": 0.18,
    "slant_deg": 0.0,
    "is_tablet_stylus": True,  # Disable position-seeded micro-jitter for clean deterministic comparisons
}


def _ink_mask(canvas: StrokeCanvas, bg: tuple[float, float, float] = PAPER_BG) -> np.ndarray:
    bg_arr = np.asarray(bg, dtype=np.float32).reshape(1, 1, 3)
    return np.abs(canvas.buf - bg_arr).mean(axis=2) > 0.04


def _ink_pixels(canvas: StrokeCanvas) -> int:
    return int(_ink_mask(canvas).sum())


def _l1_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


class TestWaveA2NavigationArchetypes(unittest.TestCase):
    def test_navigation_registry_and_pairwise_distinct(self) -> None:
        expected = (
            "classic_serif",
            "jazz_chisel_bold",
            "boxed_nav_glyph",
            "circled_segno_target_coda",
            "hurried_sketch",
        )
        self.assertEqual(eg.NAVIGATION_ARCHETYPES, expected)
        sp = 18.0
        for kind in ("segno", "coda"):
            renders: dict[str, np.ndarray] = {}
            for arch in eg.NAVIGATION_ARCHETYPES:
                rng = np.random.default_rng(101)
                c = StrokeCanvas(120, 120, PAPER_BG, rng=rng)
                eg.draw_navigation_glyph(c, kind, 60.0, 60.0, sp, INK_RGB, BASE_STYLE, rng, archetype=arch)
                self.assertGreater(_ink_pixels(c), 40, f"{kind}/{arch} produced too little ink")
                renders[arch] = c.buf.copy()
            for i in range(len(expected)):
                for j in range(i + 1, len(expected)):
                    d = _l1_diff(renders[expected[i]], renders[expected[j]])
                    self.assertGreater(d, 0.0012, f"{kind}: {expected[i]} vs {expected[j]} too similar ({d:.6f})")

        # Backwards-compatible call without archetype kwarg
        rng = np.random.default_rng(102)
        c_def = StrokeCanvas(120, 120, PAPER_BG, rng=rng)
        eg.draw_navigation_glyph(c_def, "segno", 60.0, 60.0, sp, INK_RGB, BASE_STYLE, rng)
        self.assertGreater(_ink_pixels(c_def), 40)


class TestWaveA2TremoloAndBowing(unittest.TestCase):
    def test_tremolo_archetypes_all_render_and_distinct(self) -> None:
        expected = (
            "classic_stem_slash",
            "z_buzz_unmeasured",
            "steep_45",
            "flat_bar",
            "floating_side",
            "curved_quill",
            "heavy_wedge",
        )
        self.assertEqual(eg.TREMOLO_ARCHETYPES, expected)
        sp = 20.0
        renders: dict[str, np.ndarray] = {}
        for arch in expected:
            rng = np.random.default_rng(201)
            c = StrokeCanvas(120, 120, PAPER_BG, rng=rng)
            eg.draw_articulation_variant(
                c, "tremolo-3", 60.0, 60.0, True, sp, INK_RGB, BASE_STYLE, rng,
                tremolo_archetype=arch,
            )
            self.assertGreater(_ink_pixels(c), 30, f"tremolo/{arch} too little ink")
            renders[arch] = c.buf.copy()
        for i in range(len(expected)):
            for j in range(i + 1, len(expected)):
                d = _l1_diff(renders[expected[i]], renders[expected[j]])
                self.assertGreater(d, 0.0010, f"tremolo: {expected[i]} vs {expected[j]} too similar ({d:.6f})")

    def test_bowing_archetypes_and_downbow_tilt(self) -> None:
        expected = (
            "engraved_thick_top",
            "filled_block_downbow",
            "thin_arch",
            "splayed_legs",
            "tall_narrow_v",
            "asymmetric_swoop_v",
        )
        self.assertEqual(eg.BOWING_ARCHETYPES, expected)
        sp = 20.0
        for art in ("down-bow", "up-bow"):
            renders: dict[str, np.ndarray] = {}
            for arch in expected:
                rng = np.random.default_rng(202)
                c = StrokeCanvas(100, 100, PAPER_BG, rng=rng)
                eg.draw_articulation_variant(
                    c, art, 50.0, 50.0, True, sp, INK_RGB, BASE_STYLE, rng,
                    bowing_archetype=arch,
                )
                self.assertGreater(_ink_pixels(c), 25, f"{art}/{arch} too little ink")
                renders[arch] = c.buf.copy()
            for i in range(len(expected)):
                for j in range(i + 1, len(expected)):
                    d = _l1_diff(renders[expected[i]], renders[expected[j]])
                    self.assertGreater(d, 0.0008, f"{art}: {expected[i]} vs {expected[j]} too similar ({d:.6f})")

        # Verify down-bow rotates with art_tilt (archival_clef_calligraphy / glyph_tilt_jitter_deg)
        tilted_style = dict(BASE_STYLE, glyph_tilt_jitter_deg=8.0)
        rng0 = np.random.default_rng(777)
        c0 = StrokeCanvas(100, 100, PAPER_BG, rng=np.random.default_rng(777))
        eg.draw_articulation_variant(c0, "down-bow", 50.0, 50.0, True, sp, INK_RGB, BASE_STYLE, rng0)
        rng1 = np.random.default_rng(777)
        c1 = StrokeCanvas(100, 100, PAPER_BG, rng=np.random.default_rng(777))
        eg.draw_articulation_variant(c1, "down-bow", 50.0, 50.0, True, sp, INK_RGB, tilted_style, rng1)
        self.assertGreater(_l1_diff(c0.buf, c1.buf), 0.0005, "down-bow did not respond to art_tilt")


class TestWaveA2DynamicsArticulationsArpeggioHairpinCourtesy(unittest.TestCase):
    def test_dynamic_letter_styles_shared_ff_and_enclosures(self) -> None:
        sp = 18.0
        # Letter styles on 'mp'
        style_renders = {}
        for ls in ("cursive", "upright_block", "open_loop_p"):
            rng = np.random.default_rng(301)
            c = StrokeCanvas(140, 100, PAPER_BG, rng=rng)
            eg.draw_dynamic_variant(
                c, "mp", 70.0, 50.0, sp, INK_RGB, BASE_STYLE, rng,
                archetype="classic_italic_engraved", dynamic_letter_style=ls,
            )
            self.assertGreater(_ink_pixels(c), 40)
            style_renders[ls] = c.buf.copy()
        self.assertGreater(_l1_diff(style_renders["cursive"], style_renders["upright_block"]), 0.002)
        self.assertGreater(_l1_diff(style_renders["cursive"], style_renders["open_loop_p"]), 0.0008)

        # Shared ff bar
        c_sep = StrokeCanvas(140, 100, PAPER_BG, rng=np.random.default_rng(302))
        eg.draw_dynamic_variant(
            c_sep, "fff", 70.0, 50.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(302),
            archetype="classic_italic_engraved", dynamic_shared_ff_bar_prob=0.0,
        )
        c_shr = StrokeCanvas(140, 100, PAPER_BG, rng=np.random.default_rng(302))
        eg.draw_dynamic_variant(
            c_shr, "fff", 70.0, 50.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(302),
            archetype="classic_italic_engraved", dynamic_shared_ff_bar_prob=1.0,
        )
        self.assertGreater(_l1_diff(c_sep.buf, c_shr.buf), 0.0015)

        # Enclosures
        enc_renders = {}
        for enc in ("none", "box", "circle", "parens"):
            rng = np.random.default_rng(303)
            c = StrokeCanvas(160, 120, PAPER_BG, rng=rng)
            eg.draw_dynamic_variant(
                c, "mf", 80.0, 60.0, sp, INK_RGB, BASE_STYLE, rng,
                archetype="classic_italic_engraved", dynamic_enclosure=enc,
            )
            enc_renders[enc] = c.buf.copy()
        encs = ("none", "box", "circle", "parens")
        for i in range(len(encs)):
            for j in range(i + 1, len(encs)):
                self.assertGreater(_l1_diff(enc_renders[encs[i]], enc_renders[encs[j]]), 0.002)

    def test_trill_styles_vertical_tick_staccato_marcato_mordent_turn(self) -> None:
        sp = 18.0
        # Trill symbol styles
        trill_styles = ("tr", "tr_dot", "t_dot", "t_bare", "script_tr", "baroque_plus")
        t_renders = {}
        for ts in trill_styles:
            rng = np.random.default_rng(401)
            c = StrokeCanvas(120, 100, PAPER_BG, rng=rng)
            eg.draw_articulation_variant(
                c, "trill", 60.0, 50.0, True, sp, INK_RGB, BASE_STYLE, rng,
                archetype="classic_engraved", trill_symbol_style=ts,
            )
            self.assertGreater(_ink_pixels(c), 18, f"trill/{ts} produced too little ink")
            t_renders[ts] = c.buf.copy()
        for i in range(len(trill_styles)):
            for j in range(i + 1, len(trill_styles)):
                d = _l1_diff(t_renders[trill_styles[i]], t_renders[trill_styles[j]])
                self.assertGreater(d, 0.0005, f"trill: {trill_styles[i]} vs {trill_styles[j]} too similar ({d:.6f})")

        # Vertical tick staccato
        c_vt = StrokeCanvas(80, 80, PAPER_BG, rng=np.random.default_rng(402))
        eg.draw_articulation_variant(
            c_vt, "staccato", 40.0, 40.0, True, sp, INK_RGB, BASE_STYLE, np.random.default_rng(402),
            staccato_style="vertical_tick",
        )
        ys, xs = np.where(_ink_mask(c_vt))
        self.assertGreater(len(ys), 5)
        self.assertGreater(int(ys.max() - ys.min()), int(xs.max() - xs.min()))

        # Marcato upright below + aspect
        c_down = StrokeCanvas(80, 80, PAPER_BG, rng=np.random.default_rng(403))
        eg.draw_articulation_variant(
            c_down, "marcato", 40.0, 40.0, False, sp, INK_RGB, BASE_STYLE, np.random.default_rng(403),
            marcato_upright_below_prob=0.0,
        )
        c_up_below = StrokeCanvas(80, 80, PAPER_BG, rng=np.random.default_rng(403))
        eg.draw_articulation_variant(
            c_up_below, "marcato", 40.0, 40.0, False, sp, INK_RGB, BASE_STYLE, np.random.default_rng(403),
            marcato_upright_below_prob=1.0,
        )
        self.assertGreater(_l1_diff(c_down.buf, c_up_below.buf), 0.002)

        asp_renders = {}
        for asp in ("squat", "standard", "tall_steeple"):
            c_m = StrokeCanvas(80, 80, PAPER_BG, rng=np.random.default_rng(404))
            eg.draw_articulation_variant(
                c_m, "marcato", 40.0, 40.0, True, sp, INK_RGB, BASE_STYLE, np.random.default_rng(404),
                marcato_aspect=asp,
            )
            asp_renders[asp] = c_m.buf.copy()
        self.assertGreater(_l1_diff(asp_renders["squat"], asp_renders["standard"]), 0.001)
        self.assertGreater(_l1_diff(asp_renders["tall_steeple"], asp_renders["standard"]), 0.001)

        # Mordent & turn styles with art_tilt
        c_m1 = StrokeCanvas(100, 80, PAPER_BG, rng=np.random.default_rng(405))
        eg.draw_articulation_variant(
            c_m1, "mordent", 50.0, 40.0, True, sp, INK_RGB, BASE_STYLE, np.random.default_rng(405),
            mordent_style="classic",
        )
        c_m2 = StrokeCanvas(100, 80, PAPER_BG, rng=np.random.default_rng(405))
        eg.draw_articulation_variant(
            c_m2, "mordent", 50.0, 40.0, True, sp, INK_RGB, BASE_STYLE, np.random.default_rng(405),
            mordent_style="long_trill_mordent",
        )
        self.assertGreater(_l1_diff(c_m1.buf, c_m2.buf), 0.001)

        c_t1 = StrokeCanvas(100, 80, PAPER_BG, rng=np.random.default_rng(406))
        eg.draw_articulation_variant(
            c_t1, "turn", 50.0, 40.0, True, sp, INK_RGB, BASE_STYLE, np.random.default_rng(406),
            turn_style="classic",
        )
        c_t2 = StrokeCanvas(100, 80, PAPER_BG, rng=np.random.default_rng(406))
        eg.draw_articulation_variant(
            c_t2, "turn", 50.0, 40.0, True, sp, INK_RGB, BASE_STYLE, np.random.default_rng(406),
            turn_style="vertical_s",
        )
        self.assertGreater(_l1_diff(c_t1.buf, c_t2.buf), 0.002)

    def test_arpeggio_bracket_and_curved_arc(self) -> None:
        self.assertIn("bracket_non_arp_roll", eg.ARPEGGIO_ARCHETYPES)
        self.assertIn("curved_roll_arc", eg.ARPEGGIO_ARCHETYPES)
        sp = 18.0
        renders = {}
        for arch in ("classic_sinusoid_wave", "bracket_non_arp_roll", "curved_roll_arc"):
            rng = np.random.default_rng(501)
            c = StrokeCanvas(80, 140, PAPER_BG, rng=rng)
            eg.draw_arpeggio_variant(c, 40.0, 20.0, 120.0, sp, INK_RGB, BASE_STYLE, rng, archetype=arch)
            self.assertGreater(_ink_pixels(c), 40)
            renders[arch] = c.buf.copy()
        self.assertGreater(_l1_diff(renders["classic_sinusoid_wave"], renders["bracket_non_arp_roll"]), 0.003)
        self.assertGreater(_l1_diff(renders["classic_sinusoid_wave"], renders["curved_roll_arc"]), 0.003)
        self.assertGreater(_l1_diff(renders["bracket_non_arp_roll"], renders["curved_roll_arc"]), 0.003)

    def test_hairpin_niente_gt_leak_fix_and_arm_asym(self) -> None:
        sp = 20.0
        # Even with archetype="niente_circle_vertex", niente=False MUST NOT draw a circle left of x0!
        c_no = StrokeCanvas(180, 80, PAPER_BG, rng=np.random.default_rng(601))
        eg.draw_hairpin_variant(
            c_no, "cresc", 40.0, 150.0, 40.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(601),
            archetype="niente_circle_vertex", niente=False,
        )
        mask_no = _ink_mask(c_no)
        self.assertEqual(int(mask_no[:, :36].sum()), 0, "GT leak: niente circle was drawn with niente=False!")

        c_yes = StrokeCanvas(180, 80, PAPER_BG, rng=np.random.default_rng(601))
        eg.draw_hairpin_variant(
            c_yes, "cresc", 40.0, 150.0, 40.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(601),
            archetype="niente_circle_vertex", niente=True,
        )
        mask_yes = _ink_mask(c_yes)
        self.assertGreater(int(mask_yes[:, :37].sum()), 8, "niente=True failed to draw niente circle!")

        # Arm length asymmetry
        c_sym = StrokeCanvas(200, 80, PAPER_BG, rng=np.random.default_rng(602))
        eg.draw_hairpin_variant(
            c_sym, "cresc", 30.0, 150.0, 40.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(602),
            archetype="classic_straight_wedge", hairpin_arm_len_asym_sp=0.0,
        )
        c_asym = StrokeCanvas(200, 80, PAPER_BG, rng=np.random.default_rng(602))
        eg.draw_hairpin_variant(
            c_asym, "cresc", 30.0, 150.0, 40.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(602),
            archetype="classic_straight_wedge", hairpin_arm_len_asym_sp=0.9,
        )
        self.assertGreater(_l1_diff(c_sym.buf, c_asym.buf), 0.001)

    def test_courtesy_brackets_classic_thin_parens_alias(self) -> None:
        sp = 18.0
        c1 = StrokeCanvas(100, 100, PAPER_BG, rng=np.random.default_rng(701))
        eg.draw_courtesy_brackets_variant(
            c1, 50.0, 50.0, sp, False, INK_RGB, BASE_STYLE, np.random.default_rng(701),
            archetype="classic_round_parens",
        )
        c2 = StrokeCanvas(100, 100, PAPER_BG, rng=np.random.default_rng(701))
        eg.draw_courtesy_brackets_variant(
            c2, 50.0, 50.0, sp, False, INK_RGB, BASE_STYLE, np.random.default_rng(701),
            archetype="classic_thin_parens",
        )
        self.assertAlmostEqual(_l1_diff(c1.buf, c2.buf), 0.0, places=6)


class TestWaveA2MultibarAndTimeSig(unittest.TestCase):
    def test_multibar_new_archetypes_frames_and_timesig_arch(self) -> None:
        self.assertIn("kirchenpause_additive_blocks", eg.MULTIBAR_ARCHETYPES)
        self.assertIn("serifless_diagonal_beam", eg.MULTIBAR_ARCHETYPES)
        sp = 16.0
        renders = {}
        for arch in ("classic_h_bar", "slanted_diagonal_bar", "kirchenpause_additive_blocks", "serifless_diagonal_beam"):
            rng = np.random.default_rng(801)
            c = StrokeCanvas(200, 160, PAPER_BG, rng=rng)
            eg.draw_multibar_rest_variant(c, 20.0, 180.0, 100.0, 7, sp, INK_RGB, BASE_STYLE, rng, archetype=arch)
            self.assertGreater(_ink_pixels(c), 80)
            renders[arch] = c.buf.copy()
        self.assertGreater(_l1_diff(renders["classic_h_bar"], renders["kirchenpause_additive_blocks"]), 0.003)
        self.assertGreater(_l1_diff(renders["slanted_diagonal_bar"], renders["serifless_diagonal_beam"]), 0.001)

        # Numeral frames
        f_renders = {}
        for frm in ("bare", "circled", "boxed", "underlined"):
            rng = np.random.default_rng(802)
            c = StrokeCanvas(200, 160, PAPER_BG, rng=rng)
            eg.draw_multibar_rest_variant(
                c, 20.0, 180.0, 100.0, 12, sp, INK_RGB, BASE_STYLE, rng,
                archetype="classic_h_bar", multibar_numeral_frame=frm,
            )
            f_renders[frm] = c.buf.copy()
        frms = ("bare", "circled", "boxed", "underlined")
        for i in range(len(frms)):
            for j in range(i + 1, len(frms)):
                self.assertGreater(_l1_diff(f_renders[frms[i]], f_renders[frms[j]]), 0.001)

        # timesig_archetype kwarg replaces hardcoded classic_engraved
        c_ts1 = StrokeCanvas(200, 160, PAPER_BG, rng=np.random.default_rng(803))
        eg.draw_multibar_rest_variant(
            c_ts1, 20.0, 180.0, 100.0, 47, sp, INK_RGB, BASE_STYLE, np.random.default_rng(803),
            archetype="classic_h_bar", timesig_archetype="classic_engraved",
        )
        c_ts2 = StrokeCanvas(200, 160, PAPER_BG, rng=np.random.default_rng(803))
        eg.draw_multibar_rest_variant(
            c_ts2, 20.0, 180.0, 100.0, 47, sp, INK_RGB, BASE_STYLE, np.random.default_rng(803),
            archetype="classic_h_bar", timesig_archetype="jazz_realbook_chisel",
        )
        self.assertGreater(_l1_diff(c_ts1.buf, c_ts2.buf), 0.0005)

    def test_timesig_numerator_only_and_inline_diagonal_fraction(self) -> None:
        self.assertIn("inline_diagonal_fraction", eg.TIMESIG_ARCHETYPES)
        sp = 18.0
        c_full = StrokeCanvas(120, 120, PAPER_BG, rng=np.random.default_rng(901))
        eg.draw_time_sig_variant(
            c_full, 3, 4, 60.0, 60.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(901),
            archetype="classic_engraved", numerator_only=False,
        )
        c_num = StrokeCanvas(120, 120, PAPER_BG, rng=np.random.default_rng(901))
        eg.draw_time_sig_variant(
            c_num, 3, 4, 60.0, 60.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(901),
            archetype="classic_engraved", numerator_only=True,
        )
        self.assertGreater(_ink_pixels(c_num), 40)
        self.assertGreater(_l1_diff(c_full.buf, c_num.buf), 0.005)

        c_inl = StrokeCanvas(120, 120, PAPER_BG, rng=np.random.default_rng(901))
        eg.draw_time_sig_variant(
            c_inl, 3, 4, 60.0, 60.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(901),
            archetype="inline_diagonal_fraction",
        )
        self.assertGreater(_ink_pixels(c_inl), 40)
        self.assertGreater(_l1_diff(c_full.buf, c_inl.buf), 0.005)


class TestWaveA2RestLiberties(unittest.TestCase):
    def test_new_rest_archetypes_registered_described_and_render(self) -> None:
        self.assertIn("vertical_hanging_tick", BAR_REST_ARCHETYPES)
        self.assertIn("compact_square_blot", BAR_REST_ARCHETYPES)
        self.assertIn("crossed_z_copyist", NEW_QUARTER_REST_ARCHETYPES)
        self.assertIn("continuous_cursive_ribbon", FLAGGED_REST_ARCHETYPES)
        self.assertIn("upright_vertical_77", FLAGGED_REST_ARCHETYPES)
        self.assertEqual(set(ALL_NEW_PAUSE_ARCHETYPES), set(PAUSE_ARCHETYPE_DESCRIPTIONS.keys()))

        sp = 18.0
        # Bar rests + fermatas
        for arch in ("vertical_hanging_tick", "compact_square_blot"):
            for kind in ("whole", "half", "fermata"):
                rng = np.random.default_rng(1001)
                c = StrokeCanvas(110, 110, PAPER_BG, rng=rng)
                used = draw_pause_variant(c, kind, 55.0, 55.0, sp, INK_RGB, BASE_STYLE, rng, archetype=arch)
                self.assertEqual(used, arch)
                self.assertGreater(_ink_pixels(c), 15, f"{kind}/{arch} too little ink")

        c_bar1 = StrokeCanvas(110, 110, PAPER_BG, rng=np.random.default_rng(1002))
        draw_pause_variant(c_bar1, "whole", 55.0, 55.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1002), archetype="vertical_hanging_tick")
        c_bar2 = StrokeCanvas(110, 110, PAPER_BG, rng=np.random.default_rng(1002))
        draw_pause_variant(c_bar2, "whole", 55.0, 55.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1002), archetype="compact_square_blot")
        c_bar3 = StrokeCanvas(110, 110, PAPER_BG, rng=np.random.default_rng(1002))
        draw_pause_variant(c_bar3, "whole", 55.0, 55.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1002), archetype="crisp_engraved_block")
        self.assertGreater(_l1_diff(c_bar1.buf, c_bar2.buf), 0.002)
        self.assertGreater(_l1_diff(c_bar1.buf, c_bar3.buf), 0.002)
        self.assertGreater(_l1_diff(c_bar2.buf, c_bar3.buf), 0.002)

        # Quarter rest: crossed_z_copyist vs stravinsky_geometric_z
        c_q1 = StrokeCanvas(110, 130, PAPER_BG, rng=np.random.default_rng(1003))
        used_q = draw_pause_variant(c_q1, "quarter", 55.0, 65.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1003), archetype="crossed_z_copyist")
        self.assertEqual(used_q, "crossed_z_copyist")
        self.assertGreater(_ink_pixels(c_q1), 30)
        c_q2 = StrokeCanvas(110, 130, PAPER_BG, rng=np.random.default_rng(1003))
        draw_pause_variant(c_q2, "quarter", 55.0, 65.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1003), archetype="stravinsky_geometric_z")
        self.assertGreater(_l1_diff(c_q1.buf, c_q2.buf), 0.002)

        # Flagged rests
        for arch in ("continuous_cursive_ribbon", "upright_vertical_77"):
            for kind in ("eighth", "16th", "32nd"):
                rng = np.random.default_rng(1004)
                c = StrokeCanvas(110, 140, PAPER_BG, rng=rng)
                used_f = draw_pause_variant(c, kind, 55.0, 70.0, sp, INK_RGB, BASE_STYLE, rng, archetype=arch)
                self.assertEqual(used_f, arch)
                self.assertGreater(_ink_pixels(c), 25, f"{kind}/{arch} too little ink")

        c_f1 = StrokeCanvas(110, 140, PAPER_BG, rng=np.random.default_rng(1005))
        draw_pause_variant(c_f1, "16th", 55.0, 70.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1005), archetype="continuous_cursive_ribbon")
        c_f2 = StrokeCanvas(110, 140, PAPER_BG, rng=np.random.default_rng(1005))
        draw_pause_variant(c_f2, "16th", 55.0, 70.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1005), archetype="upright_vertical_77")
        c_f3 = StrokeCanvas(110, 140, PAPER_BG, rng=np.random.default_rng(1005))
        draw_pause_variant(c_f3, "16th", 55.0, 70.0, sp, INK_RGB, BASE_STYLE, np.random.default_rng(1005), archetype="classic_dot_slash")
        self.assertGreater(_l1_diff(c_f1.buf, c_f2.buf), 0.002)
        self.assertGreater(_l1_diff(c_f1.buf, c_f3.buf), 0.002)
        self.assertGreater(_l1_diff(c_f2.buf, c_f3.buf), 0.002)


if __name__ == "__main__":
    unittest.main()
