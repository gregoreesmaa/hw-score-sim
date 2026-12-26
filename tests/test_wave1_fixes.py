"""Unit tests for Wave-1 fixes across ml_export and renderer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hw_score_sim.ml_export import _compute_staff_bbox_xyxy, normalize_canonical_era
from hw_score_sim.musescore_compat import MeasureData, NoteEvent, ParsedScore, PartData
from hw_score_sim.renderer import (
    _wrap_staff_line_aperiodic,
    layout_score_pages,
    render_score,
)
from hw_score_sim.styles import SCRIBE_STYLES, get_style


class TestWave1Fixes(unittest.TestCase):
    def test_era_normalization_all_234_styles_zero_unknown(self) -> None:
        unknowns = [
            (name, st.get("era"))
            for name, st in SCRIBE_STYLES.items()
            if normalize_canonical_era(st.get("era"), st) == "unknown"
        ]
        self.assertEqual(unknowns, [], f"Unexpected unknown eras: {unknowns}")
        self.assertGreaterEqual(len(SCRIBE_STYLES), 234)

    def test_era_normalization_specific_periods_and_archival(self) -> None:
        for decade_era in ("1920s_tin_pan_alley", "1940s_bebop", "1960s_hardbop", "1990s_game_soundtrack"):
            self.assertEqual(normalize_canonical_era(decade_era), "20c_21c")
        for mod_era in (
            "mid_century",
            "avant_garde",
            "golden_age_hollywood",
            "mid_century_broadway",
            "1940s_tango",
            "bebop",
            "hardbop",
            "hard_bop",
            "1960s_blues_soul",
            "1970s_afrobeat_funk",
            "folk_traditional",
        ):
            self.assertEqual(normalize_canonical_era(mod_era), "20c_21c")
        self.assertEqual(normalize_canonical_era("medieval"), "<=18c")
        self.assertEqual(
            normalize_canonical_era("archival", {"era": "archival", "tags": ["wild_extreme", "coffee_stain"]}),
            "20c_21c",
        )
        self.assertEqual(
            normalize_canonical_era("archival", {"era": "archival", "tags": ["baroque", "18c"]}),
            "<=18c",
        )
        self.assertEqual(normalize_canonical_era("archival", {"era": "archival"}), "19c")

    def test_staff_lines_bbox_scaling(self) -> None:
        sp = 20.0
        yc = 200.0
        for n_lines, expected_half_sp in ((1, 1.0), (4, 1.5), (5, 2.0), (6, 2.5), (8, 3.5)):
            bbox = _compute_staff_bbox_xyxy(
                {"sp": sp, "y_center": yc, "x_left": 50.0, "x_right": 550.0, "staff_lines": n_lines},
                page_w=800,
                page_h=1000,
            )
            self.assertAlmostEqual(bbox[1], yc - expected_half_sp * sp, places=4)
            self.assertAlmostEqual(bbox[3], yc + expected_half_sp * sp, places=4)

    def test_empty_score_blank_prerule_no_crash(self) -> None:
        empty_score = ParsedScore(title="Empty Blank Prerule Test", source_path="<inline>", parts=[])
        style = dict(get_style("beethoven_hurried_autograph"))
        style["blank_prerule_prob"] = 1.0
        style["bottom_blank_staves_count"] = 2
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "empty_prerule.png"
            meta = render_score(
                empty_score,
                style,
                out_png,
                seed=7,
                page_w=600,
                page_h=800,
            )
            self.assertTrue(out_png.exists())
            self.assertGreaterEqual(meta.get("n_blank_prerule_staves", 0), 1)

    def test_calibrated_preset_not_clobbered_by_historical_clean(self) -> None:
        score = ParsedScore(
            title="Calibration Preservation Test",
            source_path="<inline>",
            parts=[
                PartData(
                    name="Violin",
                    staff_index=0,
                    measures=[
                        MeasureData(
                            number=1,
                            clef="G-2",
                            time_sig=(4, 4),
                            events=[
                                NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="quarter", beat_offset=0.0),
                                NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="quarter", beat_offset=1.0),
                            ],
                        )
                    ],
                )
            ],
        )
        preset = {
            "schema": "hw_calibrated_preset_v1",
            "eras": {
                "19c": {
                    "knobs": {
                        "stroke_scale": {"mean": 1.88, "std": 0.0, "min": 1.88, "max": 1.88},
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            preset_path = Path(td) / "cal.json"
            preset_path.write_text(json.dumps(preset), encoding="utf-8")
            out_png = Path(td) / "cal_out.png"
            meta = render_score(
                score,
                "beethoven_hurried_autograph",
                out_png,
                seed=11,
                page_w=600,
                page_h=800,
                historical_clean=True,
                historical_era="19c",
                calibrated_preset=preset_path,
                raw_anchor_prob=0.25,
            )
            st_meta = meta["style_metadata"]
            self.assertEqual(st_meta["calibration_mode"], "calibrated")
            self.assertAlmostEqual(float(st_meta["stroke_scale"]), 1.88, places=4)

    def test_aperiodic_staff_center_line_stays_synced_and_x_right_matches_bar_bounds(self) -> None:
        rng = np.random.default_rng(42)
        base_fn = lambda x, li=0: 100.0 + 0.05 * float(x) + float(li) * 16.0
        wrapped = _wrap_staff_line_aperiodic(base_fn, 50.0, 550.0, 16.0, rng)
        for x in (50.0, 175.0, 300.0, 550.0):
            self.assertAlmostEqual(float(wrapped(x, 0)), float(base_fn(x, 0)), places=9)

        score = ParsedScore(
            title="Layout & Time Symbol Test",
            source_path="<inline>",
            parts=[
                PartData(
                    name="Piano",
                    staff_index=0,
                    measures=[
                        MeasureData(
                            number=1,
                            clef="G-2",
                            time_sig=(4, 4),
                            events=[
                                NoteEvent(
                                    staff_steps=[2],
                                    accidentals=[None],
                                    duration_kind="eighth",
                                    beat_offset=0.0,
                                    beam_group=1,
                                    is_cue=True,
                                    dots=1,
                                ),
                                NoteEvent(
                                    staff_steps=[3],
                                    accidentals=[None],
                                    duration_kind="eighth",
                                    beat_offset=0.5,
                                    beam_group=1,
                                    is_cue=True,
                                ),
                            ],
                        )
                    ],
                )
            ],
        )
        style = dict(get_style("beethoven_hurried_autograph"))
        style["time_sig_style"] = "common_cut"
        systems = layout_score_pages(score, page_w=700, page_h=900, style=style)
        active = [s for s in systems if not s.is_blank_prerule]
        self.assertTrue(active)
        for s in active:
            if s.bar_x_bounds:
                self.assertAlmostEqual(s.x_right, s.bar_x_bounds[-1][1], places=6)
                for st in s.staves:
                    self.assertAlmostEqual(st.x_right, s.bar_x_bounds[-1][1], places=6)

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "cue_ts.png"
            render_score(score, style, out_png, seed=19, page_w=700, page_h=900)
            self.assertIsNone(score.parts[0].measures[0].time_symbol)
