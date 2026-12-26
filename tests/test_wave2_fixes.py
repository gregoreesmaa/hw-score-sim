"""Unit tests for Wave-2 fixes across musescore_compat, renderer, ml_export,
profile_resolver, real_hw_calibration, sampler, and unicode_text.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from hw_score_sim import glyph_variants, profile_resolver, real_hw_calibration, unicode_text
from hw_score_sim.ml_export import _compute_staff_bbox_xyxy, normalize_canonical_era
from hw_score_sim.musescore_compat import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RestEvent,
    _parse_mscx_xml,
    parse_score,
)
from hw_score_sim.renderer import render_score
from hw_score_sim.sampler import ScribeSampler
from hw_score_sim.styles import get_style


class TestWave2MuseScoreCompat(unittest.TestCase):
    def test_collapse_multi_bar_rests_remaps_all_spanners_and_multistaff_voltas(self) -> None:
        musicxml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
        <measure-style><multiple-rest>3</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest measure="yes"/><duration>4</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><rest measure="yes"/><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest measure="yes"/><duration>4</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="3">
      <note><rest measure="yes"/><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest measure="yes"/><duration>4</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="4">
      <barline location="left">
        <ending number="1" type="start">1.</ending>
      </barline>
      <direction placement="below">
        <direction-type><wedge type="crescendo"/></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="down" size="8"/></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="below">
        <direction-type><pedal type="start" line="yes"/></direction-type>
        <staff>2</staff>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
        <notations>
          <ornaments>
            <wavy-line type="start" number="1"/>
            <tremolo type="start">3</tremolo>
          </ornaments>
          <glissando type="start" number="1"/>
        </notations>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>half</type><staff>1</staff>
        <notations>
          <ornaments>
            <tremolo type="stop">3</tremolo>
          </ornaments>
          <glissando type="stop" number="1"/>
        </notations>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>4</duration><voice>5</voice><type>whole</type><staff>2</staff>
      </note>
    </measure>
    <measure number="5">
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff>
        <notations>
          <ornaments><wavy-line type="stop" number="1"/></ornaments>
        </notations>
      </note>
      <direction placement="below">
        <direction-type><wedge type="stop"/></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="stop" size="8"/></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="below">
        <direction-type><pedal type="stop" line="yes"/></direction-type>
        <staff>2</staff>
      </direction>
      <barline location="right">
        <ending number="1" type="stop"/>
      </barline>
    </measure>
  </part>
</score-partwise>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mbr_spanners.musicxml"
            p.write_text(musicxml, encoding="utf-8")
            score = parse_score(p)

        self.assertEqual(len(score.parts), 2)
        rh, lh = score.parts[0], score.parts[1]
        # 5 original bars collapsed to 3 bars: [MBR(3), bar4, bar5]
        self.assertEqual(len(rh.measures), 3)
        self.assertEqual(len(lh.measures), 3)
        self.assertEqual(rh.measures[0].multi_bar_rest, 3)

        self.assertEqual(len(rh.hairpins), 1)
        self.assertEqual((rh.hairpins[0].start_measure, rh.hairpins[0].end_measure), (1, 2))
        self.assertEqual(len(rh.ottavas), 1)
        self.assertEqual((rh.ottavas[0].start_measure, rh.ottavas[0].end_measure), (1, 2))
        self.assertEqual(len(rh.tremolo_spans), 1)
        self.assertEqual((rh.tremolo_spans[0].start_measure, rh.tremolo_spans[0].end_measure), (1, 1))
        self.assertEqual(len(rh.trill_lines), 1)
        self.assertEqual((rh.trill_lines[0].start_measure, rh.trill_lines[0].end_measure), (1, 2))
        self.assertEqual(len(rh.glissandos), 1)
        self.assertEqual((rh.glissandos[0].start_measure, rh.glissandos[0].end_measure), (1, 1))
        self.assertEqual(len(lh.pedals), 1)
        self.assertEqual((lh.pedals[0].start_measure, lh.pedals[0].end_measure), (1, 2))

        for part in (rh, lh):
            self.assertIsNotNone(part.measures[1].volta)
            self.assertIsNotNone(part.measures[2].volta)
            self.assertEqual((part.measures[1].volta.start_measure, part.measures[1].volta.end_measure), (1, 2))
            self.assertEqual((part.measures[2].volta.start_measure, part.measures[2].volta.end_measure), (1, 2))

    def test_parse_mscx_small_sets_is_cue(self) -> None:
        mscx = b"""<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <Part>
      <Staff id="1"/>
      <trackName>Flute</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Rest>
            <small>1</small>
            <durationType>quarter</durationType>
          </Rest>
          <Chord>
            <small>1</small>
            <durationType>quarter</durationType>
            <Note><pitch>72</pitch><tpc>14</tpc></Note>
          </Chord>
          <Chord>
            <durationType>quarter</durationType>
            <Note><small>1</small><pitch>74</pitch><tpc>16</tpc></Note>
          </Chord>
          <Chord>
            <small>0</small>
            <durationType>quarter</durationType>
            <Note><pitch>76</pitch><tpc>18</tpc></Note>
          </Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"""
        score = _parse_mscx_xml(mscx, "<inline.mscx>")
        evs = score.parts[0].measures[0].events
        self.assertEqual(len(evs), 4)
        self.assertIsInstance(evs[0], RestEvent)
        self.assertTrue(evs[0].is_cue)
        self.assertIsInstance(evs[1], NoteEvent)
        self.assertTrue(evs[1].is_cue)
        self.assertTrue(evs[2].is_cue)
        self.assertFalse(evs[3].is_cue)


class TestWave2Renderer(unittest.TestCase):
    def test_multi_bar_rest_queues_measure_annotations(self) -> None:
        from hw_score_sim.musescore_compat import DynamicEvent, RehearsalEvent, TempoEvent

        score = ParsedScore(
            title="MBR Annotations",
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
                            multi_bar_rest=4,
                            events=[RestEvent(duration_kind="whole", is_measure_rest=True, multi_measure_count=4)],
                            dynamics=[DynamicEvent(beat_offset=0.0, text="pp", placement="below")],
                            tempos=[TempoEvent(beat_offset=0.0, text="Adagio", placement="above")],
                            rehearsals=[RehearsalEvent(beat_offset=0.0, text="A", placement="above")],
                        ),
                        MeasureData(
                            number=2,
                            clef="G-2",
                            time_sig=(4, 4),
                            events=[NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="whole", beat_offset=0.0)],
                        ),
                    ],
                )
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "mbr_ann.png"
            meta = render_score(score, get_style("beethoven_hurried_autograph"), out_png, seed=5, page_w=900, page_h=500)
        texts = [pb.get("text", "") for pb in meta.get("prose_boxes", [])]
        self.assertTrue(any("Adagio" in t for t in texts), f"Missing Adagio tempo in prose_boxes: {texts}")
        self.assertTrue(any(t == "A" for t in texts), f"Missing rehearsal A in prose_boxes: {texts}")

    def test_calibrated_override_and_preserve_calibrated_keys(self) -> None:
        score = ParsedScore(
            title="Calibrated Override Test",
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
                            events=[NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="quarter", beat_offset=0.0)],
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
                        "stroke_scale": {"mean": 1.82, "std": 0.0, "min": 1.82, "max": 1.82},
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            preset_path = Path(td) / "cal.json"
            preset_path.write_text(json.dumps(preset), encoding="utf-8")

            # Uncalibrated explicit dict with calibrated_preset supplied -> calibrated_override_existing=True
            uncal_dict = dict(get_style("beethoven_hurried_autograph"))
            uncal_dict.pop("_source_style_name", None)
            uncal_dict["name"] = "custom_uncal"
            uncal_dict["stroke_scale"] = 1.0
            meta1 = render_score(
                score,
                uncal_dict,
                Path(td) / "u1.png",
                seed=11,
                page_w=600,
                page_h=450,
                calibrated_preset=preset_path,
                raw_anchor_prob=0.0,
            )
            self.assertEqual(meta1["style_metadata"]["calibration_mode"], "calibrated")
            self.assertAlmostEqual(float(meta1["style_metadata"]["stroke_scale"]), 1.82, places=4)

            # Pre-calibrated dict passed with historical_clean=True -> _calibrated_keys restored
            pre_cal_dict = dict(get_style("beethoven_hurried_autograph"))
            pre_cal_dict["stroke_scale"] = 1.77
            pre_cal_dict["_calibration_mode"] = "calibrated"
            pre_cal_dict["_calibrated_keys"] = ["stroke_scale"]
            meta2 = render_score(
                score,
                pre_cal_dict,
                Path(td) / "u2.png",
                seed=11,
                page_w=600,
                page_h=450,
                historical_clean=True,
            )
            self.assertEqual(meta2["style_metadata"]["calibration_mode"], "calibrated")
            self.assertAlmostEqual(float(meta2["style_metadata"]["stroke_scale"]), 1.77, places=4)

    def test_unbeamed_cue_note_passes_eff_sp_to_draw_stem_and_flag(self) -> None:
        score = ParsedScore(
            title="Cue Stem Flag Test",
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
                                NoteEvent(
                                    staff_steps=[2],
                                    accidentals=[None],
                                    duration_kind="eighth",
                                    beat_offset=0.0,
                                    beam_group=None,
                                    is_cue=True,
                                ),
                                NoteEvent(
                                    staff_steps=[4],
                                    accidentals=[None],
                                    duration_kind="eighth",
                                    beat_offset=1.0,
                                    beam_group=None,
                                    is_cue=False,
                                ),
                            ],
                        )
                    ],
                )
            ],
        )
        seen_sp: list[float] = []
        orig_fn = glyph_variants.draw_stem_and_flag

        def _spy(*args, **kwargs):
            seen_sp.append(float(kwargs["sp"]))
            return orig_fn(*args, **kwargs)

        style = dict(get_style("modern_jazz_lead_sheet"))
        style["ligature_prob"] = 0.0
        with tempfile.TemporaryDirectory() as td, mock.patch.object(glyph_variants, "draw_stem_and_flag", side_effect=_spy):
            render_score(score, style, Path(td) / "cue_flag.png", seed=3, page_w=700, page_h=450)
        self.assertEqual(len(seen_sp), 2)
        self.assertAlmostEqual(seen_sp[0], seen_sp[1] * 0.70, places=3)

    def test_volta_vx0_checks_previous_measure_barline(self) -> None:
        from hw_score_sim import expressive_glyphs
        from hw_score_sim.musescore_compat import VoltaBracket

        def _render_with_prev_barline(barline_kind: str) -> float:
            vb = VoltaBracket(text="1.", start_measure=1, end_measure=1, closed_right=True, number="1")
            score = ParsedScore(
                title="Volta Prev Barline",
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
                                barline=barline_kind,
                                events=[NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="whole", beat_offset=0.0)],
                            ),
                            MeasureData(
                                number=2,
                                clef="G-2",
                                time_sig=(4, 4),
                                volta=vb,
                                events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0)],
                            ),
                        ],
                    )
                ],
            )
            captured_vx0: list[float] = []
            orig_vb = expressive_glyphs.draw_volta_variant

            def _spy_vb(*args, **kwargs):
                x0_val = kwargs["x0"] if "x0" in kwargs else args[1]
                captured_vx0.append(float(x0_val))
                return orig_vb(*args, **kwargs)

            with tempfile.TemporaryDirectory() as td, mock.patch.object(expressive_glyphs, "draw_volta_variant", side_effect=_spy_vb):
                render_score(score, get_style("modern_jazz_lead_sheet"), Path(td) / f"v_{barline_kind}.png", seed=9, page_w=900, page_h=500)
            self.assertEqual(len(captured_vx0), 1)
            return captured_vx0[0]

        vx0_single = _render_with_prev_barline("single")
        vx0_repeat = _render_with_prev_barline("repeat_right")
        self.assertGreater(vx0_repeat, vx0_single + 0.5)


class TestWave2MetadataAndResolvers(unittest.TestCase):
    def test_ml_export_single_line_bbox_and_era_fields(self) -> None:
        bbox = _compute_staff_bbox_xyxy(
            {"sp": 20.0, "y_center": 200.0, "x_left": 50.0, "x_right": 550.0, "staff_lines": 1},
            page_w=800,
            page_h=1000,
        )
        self.assertAlmostEqual(bbox[1], 180.0, places=4)
        self.assertAlmostEqual(bbox[3], 220.0, places=4)

        self.assertEqual(normalize_canonical_era(None, {"is_tablet_stylus": True}), "20c_21c")
        self.assertEqual(normalize_canonical_era(None, {"subera": "historical_19c"}), "19c")
        self.assertEqual(normalize_canonical_era("unknown", {"era_bucket": "<=18c"}), "<=18c")
        self.assertEqual(normalize_canonical_era("archival", {"era": "archival", "subera": "historical_le18c"}), "<=18c")
        for ord_le18 in ("16th", "17th", "18th", "18th_century"):
            self.assertEqual(normalize_canonical_era(ord_le18), "<=18c")
        self.assertEqual(normalize_canonical_era("19th_century"), "19c")

    def test_profile_resolver_scan_ink_guard_none_safety_and_tuplet_eras(self) -> None:
        # scan_ink_profile preserved against archival realism floor
        scanned = profile_resolver.apply_scan_ink_profile({"name": "bach_test", "era": "classical"}, bold=0.5)
        res = profile_resolver.resolve_page_and_expressive_profile(scanned)
        self.assertNotIn("staff_line_width_ratio", res)
        self.assertNotIn("ink_rgb", res)

        # Explicit None keys must not raise TypeError in apply_historical_era_profile / apply_sepia_archival_profile
        none_style = {
            "name": "none_safe_test",
            "era": "romantic",
            "ink_rgb": None,
            "stroke_opacity": None,
            "ink_var": None,
            "ink_pooling": None,
            "ink_feather": None,
            "scratch_out_prob": None,
            "in_bar_crossout_prob": None,
            "paper_grain": None,
            "paper_mottle": None,
            "iron_gall_corrosion_prob": None,
            "stroke_scale": None,
            "ink_dropout": None,
        }
        he = profile_resolver.apply_historical_era_profile(none_style)
        self.assertIn("ink_rgb", he)
        sep = profile_resolver.apply_sepia_archival_profile(none_style, mode="aged")
        self.assertIn("stroke_opacity", sep)

        # simile_unmarked_tuplet_prob era coverage
        base_tuplet_st = dict(get_style("beethoven_hurried_autograph"))
        base_tuplet_st.pop("simile_unmarked_tuplet_prob", None)
        r_imp = profile_resolver.resolve_page_and_expressive_profile(dict(base_tuplet_st, era="impressionist"))
        self.assertAlmostEqual(float(r_imp["simile_unmarked_tuplet_prob"]), 0.30, places=4)
        for mod_era in ("modernist", "mid_century", "contemporary"):
            r_mod = profile_resolver.resolve_page_and_expressive_profile(dict(base_tuplet_st, era=mod_era))
            self.assertAlmostEqual(float(r_mod["simile_unmarked_tuplet_prob"]), 0.15, places=4)

    def test_real_hw_calibration_era_delegation_and_none_std(self) -> None:
        self.assertEqual(real_hw_calibration.normalize_calibration_era("all"), "all")
        self.assertEqual(real_hw_calibration.normalize_calibration_era("18th"), "<=18c")
        self.assertEqual(real_hw_calibration.normalize_calibration_era("15c"), "<=18c")
        self.assertEqual(real_hw_calibration.normalize_calibration_era("modernist"), "20c_21c")
        self.assertEqual(real_hw_calibration.normalize_calibration_era(None, "ca. 1842"), "19c")
        self.assertEqual(real_hw_calibration.normalize_calibration_era(None, "c. 1765"), "<=18c")
        self.assertEqual(real_hw_calibration.normalize_calibration_era(None, "circa 1928"), "20c_21c")

        preset = {
            "schema": "hw_calibrated_preset_v1",
            "eras": {
                "19c": {
                    "knobs": {
                        "stroke_scale": {"mean": 1.2, "std": 0.05, "min": 0.8, "max": 1.8},
                    },
                    "color_stats": {
                        "paper_rgb": {"mean": [0.90, 0.86, 0.78], "std": None},
                        "ink_rgb": {"mean": [0.15, 0.12, 0.09], "std": None},
                    },
                }
            },
        }
        cal_modes = []
        for s_cal in range(16):
            overrides, mode = real_hw_calibration.sample_calibrated_style_overrides(
                {"name": "cal_none_std", "era": "19c"},
                preset,
                seed=s_cal,
                raw_anchor_prob=0.25,
            )
            cal_modes.append(mode)
            if mode == "calibrated":
                self.assertIn("paper_rgb", overrides)
                self.assertIn("ink_rgb", overrides)
        self.assertIn("calibrated", cal_modes)

    def test_sampler_archival_era_and_in_bar_crossout_cap(self) -> None:
        sampler_arch = ScribeSampler("wild_archive", master_seed=123, archival_diversity=True)
        for i in range(40):
            st, _ = sampler_arch.sample(f"piece_{i}", i)
            self.assertLessEqual(float(st.get("in_bar_crossout_prob", 0.0)), 0.06)

        # Modern 20c_21c preset with historical_era=True must NOT trigger archival overrides
        mod_sampler = ScribeSampler("wild_archive", master_seed=7, historical_era=True)
        base_mod = dict(get_style("modern_jazz_lead_sheet"))
        with mock.patch.object(mod_sampler, "sample", wraps=mod_sampler.sample):
            # Force modern era via sample_random_scribe mock
            with mock.patch("hw_score_sim.sampler.sample_random_scribe", return_value=dict(base_mod)):
                st_mod, _ = mod_sampler.sample("jazz", 0)
        self.assertFalse(bool(st_mod.get("historical_era", False)))

    def test_unicode_text_strict_open_fonts_paths_hints_and_threadsafe_cache(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(unicode_text.is_strict_open_fonts(None))
        with mock.patch.dict(os.environ, {"HWSIM_STRICT_OPEN_FONTS": "0"}):
            self.assertFalse(unicode_text.is_strict_open_fonts(None))

        self.assertFalse(
            unicode_text.is_open_font_path(r"C:\Users\alice\AppData\Local\Microsoft\Windows\Fonts\CustomFont.ttf")
        )
        self.assertFalse(unicode_text.is_open_font_path("/tmp/freestyle_custom.ttf"))
        self.assertFalse(unicode_text.is_open_font_path("/tmp/inkfree_script.ttf"))
        self.assertTrue(unicode_text.is_open_font_path("/tmp/FreeSans.ttf"))

        # Concurrent _load_pil_font calls across threads must not raise or corrupt cache
        font_res = unicode_text.resolve_font_for_char("A", "latin", strict_open_fonts=True)
        self.assertIsNotNone(font_res)
        fpath, fidx = font_res

        def _load(sz: int):
            return unicode_text._load_pil_font(fpath, fidx, sz)

        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_load, [12 + (i % 10) for i in range(64)]))
        self.assertTrue(all(r is not None for r in results))
        self.assertLessEqual(len(unicode_text._PIL_FONT_CACHE), unicode_text._PIL_FONT_CACHE_MAX)
