"""Unit tests for `substrate_mode='clean_for_degrade'` and `handoff_meta`."""

from __future__ import annotations

import json
import pathlib
import tempfile
import time
import unittest

import numpy as np
from PIL import Image

from hw_score_sim import cli, manuscript_marks, modern_presets, render_sample, render_score_handwritten, stroke_engine
from hw_score_sim.styles import get_style


class TestCleanForDegradeHandoff(unittest.TestCase):
    def _write_score(self, td: str) -> pathlib.Path:
        xml_p = pathlib.Path(td) / "score.musicxml"
        xml_p.write_text(cli.SHOWCASE_MUSICXML, encoding="utf-8")
        return xml_p

    def test_clean_for_degrade_pure_white_margins_and_skips_paper_mtf_wear(self) -> None:
        st = get_style("beethoven_hurried_autograph")
        st["fold_crease_prob"] = 1.0
        st["foxing_cluster_prob"] = 1.0
        st["dog_ear_prob"] = 1.0
        st["iron_gall_corrosion_prob"] = 1.0
        st["scanner_margin_frac"] = 0.035
        st["scanner_border_mode"] = "asymmetric_dark"
        st["paper_binding_mode"] = "three_hole_punch"
        st["paper_border_mode"] = "none"
        st["ink_spatter_specks"] = 0
        st["ink_blot_prob"] = 0.0
        st["palm_smear_prob"] = 0.0

        with tempfile.TemporaryDirectory() as td:
            xml_p = self._write_score(td)
            out_p = pathlib.Path(td) / "clean_handoff.png"
            gt = render_score_handwritten(
                xml_p,
                st,
                out_p,
                seed=101,
                page_w=1200,
                page_h=900,
                substrate_mode="clean_for_degrade",
            )
            arr = np.asarray(Image.open(out_p), dtype=np.float32) / 255.0

            # Pure white background (>= 0.995) in corners and outer margins (no aging/foxing/scanner-bed/holes)
            for patch in (
                arr[:16, :16],
                arr[:16, -16:],
                arr[-16:, :16],
                arr[-16:, -16:],
            ):
                self.assertGreaterEqual(float(patch.mean()), 0.995)
                self.assertGreaterEqual(float(patch.min()), 0.99)

            # Ink must actually be drawn
            self.assertLess(float(arr.mean()), 0.995)

            # Scanner MTF forced to "none" and iron-gall corrosion skipped
            self.assertEqual(gt["scanner_mtf_profile"], "none")
            self.assertEqual(gt["substrate_mode"], "clean_for_degrade")
            self.assertEqual(gt["layer3_counts"]["iron_gall_corrosion"], 0)

            # Paper wear marks must be absent
            forbidden_wear = {"fold_crease", "foxing_cluster", "dog_ear_fold", "page_turn_thumb_smudge", "mirrored_verso_bleed"}
            drawn_kinds = {m.get("kind") for m in gt.get("manuscript_marks", [])}
            self.assertTrue(drawn_kinds.isdisjoint(forbidden_wear), f"Unexpected paper wear marks: {drawn_kinds}")

            # Margin clearance still reserved for binding / scanner border
            hm = gt["handoff_meta"]
            self.assertEqual(hm["substrate_mode"], "clean_for_degrade")
            self.assertEqual(hm["surface_mode"], "paper")
            self.assertTrue(hm["ink_defects_baked"])
            self.assertGreater(hm["margin_clearance_px"]["left"], 20.0)
            self.assertGreater(hm["margin_clearance_px"]["top"], 10.0)

            # Saved JSON matches returned dict
            disk_gt = json.loads(out_p.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(disk_gt["handoff_meta"], hm)

    def test_clean_for_degrade_retains_pen_defects_blots_frames_and_crossouts(self) -> None:
        # Pencil/graphite style with high grain, dry brush, dip depletion, blots, cross-out, and pre-ruled frame
        st = get_style("debussy_pencil_sketch")
        st["grain_strength"] = 0.55
        st["dry_brush"] = 0.35
        st["ink_dip_period"] = 18
        st["ink_blot_prob"] = 1.0
        st["scratch_out_prob"] = 1.0
        st["ink_spatter_specks"] = 40
        st["paper_border_mode"] = "single_rule_frame"
        st["dog_ear_prob"] = 1.0

        with tempfile.TemporaryDirectory() as td:
            xml_p = self._write_score(td)
            out_p = pathlib.Path(td) / "gritty_clean.png"
            gt = render_score_handwritten(
                xml_p,
                st,
                out_p,
                seed=77,
                page_w=1200,
                page_h=900,
                substrate_mode="clean_for_degrade",
            )
            arr = np.asarray(Image.open(out_p), dtype=np.float32) / 255.0
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

            # Ink pixels must exhibit non-trivial tonal variance (tooth modulation / dry brush / graphite striation)
            ink_px = gray[gray < 0.92]
            self.assertGreater(int(ink_px.size), 500)
            self.assertGreater(float(ink_px.std()), 0.05)

            # Pre-ruled music frame drawn at ~3.2% / 2.8% inset
            by0 = max(12, int(round(900 * 0.028)))
            bx0 = max(12, int(round(1200 * 0.032)))
            frame_strip = gray[by0 : by0 + 2, bx0 + 20 : bx0 + 200]
            self.assertLess(float(frame_strip.mean()), 0.92)

            # Scribe-time ink blot is preserved while dog-ear is skipped
            drawn_kinds = {m.get("kind") for m in gt.get("manuscript_marks", [])}
            self.assertIn("ink_blot", drawn_kinds)
            self.assertNotIn("dog_ear_fold", drawn_kinds)
            self.assertNotIn("page_turn_thumb_smudge", drawn_kinds)

    def test_handoff_meta_schema_eras_profiles_and_tablet_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xml_p = self._write_score(td)

            # 1. 18c Baroque archival
            gt_18c = render_score_handwritten(
                xml_p,
                "baroque_quill_neat",
                pathlib.Path(td) / "baroque.png",
                seed=11,
                page_w=1000,
                page_h=750,
                substrate_mode="clean_for_degrade",
            )
            hm_18c = gt_18c["handoff_meta"]
            self.assertEqual(hm_18c["era"], "18c")
            self.assertEqual(hm_18c["surface_mode"], "paper")
            self.assertEqual(hm_18c["suggested_profile"], "archival-flatbed-scan")
            bx0, by0, bx1, by1 = hm_18c["safe_content_bbox"]
            self.assertGreaterEqual(bx0, 0.0)
            self.assertGreaterEqual(by0, 0.0)
            self.assertLessEqual(bx1, 1000.0)
            self.assertLessEqual(by1, 750.0)
            self.assertGreater(bx1, bx0)
            self.assertGreater(by1, by0)
            for key in ("left", "right", "top", "bottom"):
                self.assertIn(key, hm_18c["margin_clearance_px"])
                self.assertGreaterEqual(hm_18c["margin_clearance_px"][key], 0.0)

            # 2. Tablet light
            tab_light = modern_presets.get_modern_preset("modern_tablet_stylus", seed=1, jitter=False)
            tab_light["substrate"] = "tablet_white"
            tab_light["paper_rgb"] = (1.0, 1.0, 1.0)
            gt_tl = render_score_handwritten(
                xml_p,
                tab_light,
                pathlib.Path(td) / "tab_light.png",
                seed=12,
                page_w=1000,
                page_h=750,
                substrate_mode="clean_for_degrade",
            )
            self.assertEqual(gt_tl["handoff_meta"]["surface_mode"], "tablet_light")
            self.assertEqual(gt_tl["handoff_meta"]["suggested_profile"], "tablet-screen")
            self.assertEqual(gt_tl["handoff_meta"]["era"], "20c_21c")

            # 3. Tablet dark (preserves dark canvas so light strokes remain visible)
            tab_dark = modern_presets.get_modern_preset("modern_tablet_stylus", seed=2, jitter=False)
            tab_dark["substrate"] = "tablet_dark"
            tab_dark["paper_rgb"] = (0.0706, 0.0706, 0.0706)
            tab_dark["ink_rgb"] = (0.92, 0.92, 0.94)
            tab_dark["staff_ink_rgb"] = (0.48, 0.48, 0.50)
            out_td = pathlib.Path(td) / "tab_dark.png"
            gt_td = render_score_handwritten(
                xml_p,
                tab_dark,
                out_td,
                seed=13,
                page_w=1000,
                page_h=750,
                substrate_mode="clean_for_degrade",
            )
            self.assertEqual(gt_td["handoff_meta"]["surface_mode"], "tablet_dark")
            self.assertEqual(gt_td["handoff_meta"]["suggested_profile"], "tablet-screen")
            dark_arr = np.asarray(Image.open(out_td), dtype=np.float32) / 255.0
            self.assertLess(float(dark_arr[:12, :12].mean()), 0.15)
            self.assertGreater(float(dark_arr.max()), 0.70)

    def test_standalone_backwards_compatible_and_clean_for_degrade_faster(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xml_p = self._write_score(td)
            out_s1 = pathlib.Path(td) / "standalone_1.png"
            out_s2 = pathlib.Path(td) / "standalone_2.png"
            out_c = pathlib.Path(td) / "clean_fast.png"

            t0 = time.perf_counter()
            gt_s1 = render_score_handwritten(
                xml_p,
                "beethoven_hurried_autograph",
                out_s1,
                seed=42,
                page_w=1650,
                page_h=2200,
                substrate_mode="standalone",
            )
            t_standalone = time.perf_counter() - t0

            gt_s2 = render_score_handwritten(
                xml_p,
                "beethoven_hurried_autograph",
                out_s2,
                seed=42,
                page_w=1650,
                page_h=2200,
            )
            # Default == explicit standalone bit-exact
            self.assertEqual(out_s1.read_bytes(), out_s2.read_bytes())
            self.assertEqual(gt_s1["handoff_meta"]["substrate_mode"], "standalone")
            self.assertEqual(gt_s2["handoff_meta"]["substrate_mode"], "standalone")

            t1 = time.perf_counter()
            gt_c = render_score_handwritten(
                xml_p,
                "beethoven_hurried_autograph",
                out_c,
                seed=42,
                page_w=1650,
                page_h=2200,
                substrate_mode="clean_for_degrade",
            )
            t_clean = time.perf_counter() - t1

            self.assertEqual(gt_c["handoff_meta"]["substrate_mode"], "clean_for_degrade")
            self.assertLess(
                t_clean,
                t_standalone,
                f"Expected clean_for_degrade ({t_clean:.3f}s) to be faster than standalone ({t_standalone:.3f}s)",
            )

    def test_invalid_substrate_mode_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xml_p = self._write_score(td)
            with self.assertRaises(ValueError):
                render_score_handwritten(
                    xml_p,
                    "beethoven_hurried_autograph",
                    pathlib.Path(td) / "bad.png",
                    substrate_mode="invalid_mode",
                )

    def test_cli_and_render_sample_substrate_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xml_p = self._write_score(td)
            sample = render_sample(
                xml_p,
                "student_ballpoint_blue",
                seed=5,
                page_w=1000,
                page_h=700,
                substrate_mode="clean_for_degrade",
            )
            self.assertEqual(sample.meta["handoff_meta"]["substrate_mode"], "clean_for_degrade")
            self.assertEqual(sample.meta["handoff_meta"]["suggested_profile"], "phone-photo")
            s_arr = np.asarray(sample.image, dtype=np.float32) / 255.0
            self.assertGreaterEqual(float(s_arr[:12, :12].mean()), 0.995)

            out_dir = pathlib.Path(td) / "cli_out"
            rc = cli.main(
                [
                    "--input",
                    str(xml_p),
                    "--styles",
                    "beethoven_hurried_autograph",
                    "--out-dir",
                    str(out_dir),
                    "--page-w",
                    "1000",
                    "--page-h",
                    "700",
                    "--substrate-mode",
                    "clean_for_degrade",
                ]
            )
            self.assertEqual(rc, 0)
            gt_json = out_dir / "score__beethoven_hurried_autograph.json"
            self.assertTrue(gt_json.exists())
            payload = json.loads(gt_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["handoff_meta"]["substrate_mode"], "clean_for_degrade")
            self.assertEqual(payload["scanner_mtf_profile"], "none")

    def test_dead_duplicate_verso_bleed_removed_from_pre_ink_layers(self) -> None:
        rng = np.random.default_rng(7)
        canvas = stroke_engine.StrokeCanvas(256, 256, (1.0, 1.0, 1.0), rng=rng)
        marks: list[dict] = []
        manuscript_marks.apply_pre_ink_manuscript_layers(
            canvas,
            {"verso_bleed_strength": 0.85, "fold_crease_prob": 0.0, "foxing_cluster_prob": 0.0},
            rng,
            marks,
        )
        self.assertEqual(marks, [])
        self.assertTrue(np.allclose(canvas.buf, 1.0))


if __name__ == "__main__":
    unittest.main()
