"""Regression unit tests for Wave-3 fixes across musescore_compat, renderer, and unicode_text."""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from hw_score_sim import glyph_variants, ml_export, renderer, unicode_text
from hw_score_sim.musescore_compat import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    _parse_mscx_xml,
    parse_score,
)
from hw_score_sim.styles import get_style


class TestWave3MuseScoreCompat(unittest.TestCase):
    def test_mscx_volta_prev_clears_closing_measure_and_unclosed_volta_clamps_to_start(self) -> None:
        # Case A: Volta opens in m1 (idx 1) and <prev/> closes it at start of m3 (idx 3) -> spans m1..m2 only
        mscx_closed = b"""<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <Part>
      <Staff id="1"/>
      <trackName>Violin</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>60</pitch><tpc>14</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Volta">
            <Volta><beginText>1.</beginText><endings>1</endings></Volta>
            <next><location><measures>2</measures></location></next>
          </Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>62</pitch><tpc>16</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>64</pitch><tpc>18</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Volta">
            <prev><location><measures>-2</measures></location></prev>
          </Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>65</pitch><tpc>13</tpc></Note></Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"""
        score_closed = _parse_mscx_xml(mscx_closed, "<inline_closed.mscx>")
        ms_closed = score_closed.parts[0].measures
        self.assertEqual(len(ms_closed), 4)
        self.assertIsNone(ms_closed[0].volta)
        self.assertIsNotNone(ms_closed[1].volta)
        self.assertIs(ms_closed[1].volta, ms_closed[2].volta)
        self.assertEqual((ms_closed[1].volta.start_measure, ms_closed[1].volta.end_measure), (1, 2))
        self.assertIsNone(ms_closed[3].volta)

        # Case B: Unclosed Volta opened at m1 (idx 1) with no <prev/> -> clamped to start_measure (1, 1)
        mscx_open = b"""<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <Part>
      <Staff id="1"/>
      <trackName>Violin</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>60</pitch><tpc>14</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Volta">
            <Volta><beginText>2.</beginText><endings>2</endings></Volta>
            <next><location><measures>2</measures></location></next>
          </Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>64</pitch><tpc>18</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>67</pitch><tpc>15</tpc></Note></Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"""
        score_open = _parse_mscx_xml(mscx_open, "<inline_open.mscx>")
        ms_open = score_open.parts[0].measures
        self.assertEqual(len(ms_open), 3)
        self.assertIsNone(ms_open[0].volta)
        self.assertIsNotNone(ms_open[1].volta)
        self.assertEqual((ms_open[1].volta.start_measure, ms_open[1].volta.end_measure), (1, 1))
        self.assertFalse(ms_open[1].volta.closed_right)
        self.assertIsNone(ms_open[2].volta)

    def test_mscx_volta_back_to_back_next_and_mid_measure_prev(self) -> None:
        # Back-to-back <next> at m1 and m3 closes prior volta at m2 (closed_right=False),
        # and <prev> after notes in m4 (beat_cursor > 1e-4) closes second volta at m4.
        mscx = b"""<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <Part>
      <Staff id="1"/>
      <trackName>Violin</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>60</pitch><tpc>14</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Volta">
            <Volta><beginText>1.</beginText><endings>1</endings></Volta>
            <next><location><measures>2</measures></location></next>
          </Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>62</pitch><tpc>16</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>64</pitch><tpc>18</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Volta">
            <Volta><beginText>2.</beginText><endings>2</endings></Volta>
            <next><location><measures>2</measures></location></next>
          </Spanner>
          <Chord><durationType>whole</durationType><Note><pitch>65</pitch><tpc>13</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Chord><durationType>whole</durationType><Note><pitch>67</pitch><tpc>15</tpc></Note></Chord>
          <Spanner type="Volta">
            <prev><location><measures>-1</measures></location></prev>
          </Spanner>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"""
        score = _parse_mscx_xml(mscx, "<inline_back_to_back.mscx>")
        ms = score.parts[0].measures
        self.assertEqual(len(ms), 5)
        self.assertIsNone(ms[0].volta)
        self.assertIsNotNone(ms[1].volta)
        self.assertIs(ms[1].volta, ms[2].volta)
        self.assertEqual((ms[1].volta.start_measure, ms[1].volta.end_measure), (1, 2))
        self.assertFalse(ms[1].volta.closed_right)
        self.assertIsNotNone(ms[3].volta)
        self.assertIsNot(ms[3].volta, ms[1].volta)
        self.assertIs(ms[3].volta, ms[4].volta)
        self.assertEqual((ms[3].volta.start_measure, ms[3].volta.end_measure), (3, 4))
        self.assertTrue(ms[3].volta.closed_right)

    def test_musicxml_implicit_tuplet_ignores_chord_and_grace_notes(self) -> None:
        musicxml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>6</divisions>
        <clef><sign>G</sign><line>2</line></clef>
        <time><beats>2</beats><beat-type>4</beat-type></time>
      </attributes>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type>
      </note>
      <note>
        <grace/>
        <pitch><step>F</step><octave>5</octave></pitch>
        <voice>1</voice><type>16th</type>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>6</duration><voice>1</voice><type>quarter</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "implicit_tuplet_chord_grace.musicxml"
            p.write_text(musicxml, encoding="utf-8")
            score = parse_score(p)

        evs = score.parts[0].measures[0].events
        # [chord(C5,E5), grace(F5), D5, E5, G5]
        self.assertEqual(len(evs), 5)
        n0, g1, n2, n3, n4 = evs
        self.assertFalse(n0.is_grace)
        self.assertEqual(len(n0.staff_steps), 2)
        self.assertTrue(g1.is_grace)
        self.assertIsNone(g1.tuplet_id)
        self.assertIsNone(g1.tuplet_pos)
        self.assertIsNotNone(n0.tuplet_id)
        self.assertEqual(n0.tuplet_id, n2.tuplet_id)
        self.assertEqual(n0.tuplet_id, n3.tuplet_id)
        self.assertEqual([n0.tuplet_pos, n2.tuplet_pos, n3.tuplet_pos], ["start", "middle", "stop"])
        self.assertIsNone(n4.tuplet_id)


class TestWave3Renderer(unittest.TestCase):
    def test_round52_micro_timing_jitter_preserves_voice_alignment_and_grace_notes(self) -> None:
        score = ParsedScore(
            title="Polyphonic Micro-Timing Test",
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
                                # Voice 1: grace + beats 0, 1, 2, 3
                                NoteEvent(staff_steps=[6], accidentals=[None], duration_kind="16th", beat_offset=0.0, voice=1, is_grace=True),
                                NoteEvent(staff_steps=[7], accidentals=[None], duration_kind="quarter", beat_offset=0.0, voice=1),
                                NoteEvent(staff_steps=[8], accidentals=[None], duration_kind="quarter", beat_offset=1.0, voice=1),
                                NoteEvent(staff_steps=[9], accidentals=[None], duration_kind="quarter", beat_offset=2.0, voice=1),
                                NoteEvent(staff_steps=[10], accidentals=[None], duration_kind="quarter", beat_offset=3.0, voice=1),
                                # Voice 2: beats 0, 2 (placed after Voice 1 in meas.events)
                                NoteEvent(staff_steps=[0], accidentals=[None], duration_kind="half", beat_offset=0.0, voice=2),
                                NoteEvent(staff_steps=[1], accidentals=[None], duration_kind="half", beat_offset=2.0, voice=2),
                            ],
                        )
                    ],
                )
            ],
        )

        drawn: list[tuple[float, float]] = []
        orig_draw = glyph_variants.draw_notehead

        def _spy_draw(*args, **kwargs):
            cx = float(kwargs["cx"] if "cx" in kwargs else args[1])
            cy = float(kwargs["cy"] if "cy" in kwargs else args[2])
            drawn.append((cx, cy))
            return orig_draw(*args, **kwargs)

        style = dict(get_style("beethoven_hurried_autograph"))
        style["dense_archival"] = False
        style.pop("hairline_ink_mode", None)
        style["motor_physics_prob"] = 0.0

        with tempfile.TemporaryDirectory() as td, mock.patch.object(glyph_variants, "draw_notehead", side_effect=_spy_draw):
            renderer.render_score(score, style, Path(td) / "r52.png", seed=17, page_w=900, page_h=500)

        # 7 NoteEvents rendered: grace(0), v1 beats 0..3 (1..4), v2 beats 0, 2 (5..6)
        self.assertEqual(len(drawn), 7)
        grace_x = drawn[0][0]
        v1_xs = [drawn[1][0], drawn[2][0], drawn[3][0], drawn[4][0]]
        v2_xs = [drawn[5][0], drawn[6][0]]
        self.assertLess(grace_x, v1_xs[0])
        self.assertEqual(v1_xs, sorted(v1_xs))
        self.assertEqual(v2_xs, sorted(v2_xs))
        # Voice 2 beat 0 must stay before Voice 1 beat 1 (never teleport past Voice 1!)
        self.assertLess(v2_xs[0], v1_xs[1])
        # Voice 2 beat 2 must stay before Voice 1 beat 3
        self.assertLess(v2_xs[1], v1_xs[3])

    def test_calibrated_override_env_and_preserved_over_ink_profiles(self) -> None:
        score = ParsedScore(
            title="Calibrated Ink Profile Test",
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
                        "stroke_scale": {"mean": 1.66, "std": 0.0, "min": 1.66, "max": 1.66},
                        "bleed_through": {"mean": 0.14, "std": 0.0, "min": 0.14, "max": 0.14},
                    },
                    "color_stats": {
                        "paper_rgb": {"mean": [0.91, 0.87, 0.79], "std": None},
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            preset_path = Path(td) / "cal_env.json"
            preset_path.write_text(json.dumps(preset), encoding="utf-8")

            uncal_dict = dict(get_style("beethoven_hurried_autograph"))
            uncal_dict.pop("_source_style_name", None)
            uncal_dict["name"] = "custom_no_source_name"
            uncal_dict["stroke_scale"] = 1.0
            uncal_dict["bleed_through"] = 0.0

            # 1) Env var HWSIM_CALIBRATED_PRESET with calibrated_preset=None triggers calibrated_override_existing
            #    and survives apply_hairline_ink_profile
            with mock.patch.dict(os.environ, {"HWSIM_CALIBRATED_PRESET": str(preset_path)}):
                meta_hl = renderer.render_score(
                    score,
                    dict(uncal_dict),
                    Path(td) / "hl.png",
                    seed=13,
                    page_w=600,
                    page_h=450,
                    raw_anchor_prob=0.0,
                    ink_contrast_mode="faint_sepia",
                )
            self.assertEqual(meta_hl["style_metadata"]["calibration_mode"], "calibrated")
            self.assertAlmostEqual(float(meta_hl["style_metadata"]["stroke_scale"]), 1.66, places=4)
            self.assertAlmostEqual(float(meta_hl["style_metadata"]["bleed_through"]), 0.14, places=4)
            for c_got, c_mu in zip(meta_hl["style_metadata"]["paper_rgb"], (0.91, 0.87, 0.79)):
                self.assertAlmostEqual(float(c_got), c_mu, delta=0.06)

            # 2) Pre-calibrated keys also survive scan_ink_profile
            scan_dict = dict(uncal_dict)
            scan_dict["scan_ink_profile"] = 0.85
            meta_sc = renderer.render_score(
                score,
                scan_dict,
                Path(td) / "sc.png",
                seed=13,
                page_w=600,
                page_h=450,
                calibrated_preset=preset_path,
                raw_anchor_prob=0.0,
            )
            self.assertEqual(meta_sc["style_metadata"]["calibration_mode"], "calibrated")
            self.assertAlmostEqual(float(meta_sc["style_metadata"]["stroke_scale"]), 1.66, places=4)
            self.assertAlmostEqual(float(meta_sc["style_metadata"]["bleed_through"]), 0.14, places=4)
            for c_got, c_mu in zip(meta_sc["style_metadata"]["paper_rgb"], (0.91, 0.87, 0.79)):
                self.assertAlmostEqual(float(c_got), c_mu, delta=0.06)

    def test_safe_content_bbox_uses_ctrl_pts_staff_lines_and_notation_margin(self) -> None:
        sp = 20.0
        # Curved 8-line staff whose Bezier bows sharply up to y=120 and down to y=280
        ctrl_pts = [[100.0, 200.0], [300.0, 80.0], [500.0, 320.0], [700.0, 200.0]]
        st_lay = renderer.StaffLayout(
            part_index=0,
            part_name="Percussion",
            brace_group=None,
            x_left=100.0,
            x_right=700.0,
            y_center=200.0,
            sp=sp,
            ctrl_pts=ctrl_pts,
            staff_lines=8,
        )
        sys_lay = renderer.SystemLayout(
            system_index=0,
            measure_start=0,
            measure_end=1,
            x_left=100.0,
            x_right=700.0,
            bar_x_bounds=[(100.0, 700.0)],
            staves=[st_lay],
        )
        bbox, margins = renderer._compute_safe_content_bbox_and_margins([sys_lay], [], page_w=1000, page_h=1000)

        staff_box = ml_export._compute_staff_bbox_xyxy(
            {"sp": sp, "y_center": 200.0, "x_left": 100.0, "x_right": 700.0, "staff_lines": 8, "ctrl_pts": ctrl_pts},
            page_w=1000,
            page_h=1000,
        )
        expected_sys_box = ml_export._compute_system_bbox_xyxy(
            [{"sp": sp, "y_center": 200.0, "x_left": 100.0, "x_right": 700.0, "staff_lines": 8, "ctrl_pts": ctrl_pts, "bbox_xyxy": staff_box}],
            page_w=1000,
            page_h=1000,
        )
        self.assertEqual(bbox, expected_sys_box)
        self.assertAlmostEqual(bbox[0], 100.0 - 2.5 * sp, places=2)
        self.assertAlmostEqual(bbox[2], 700.0 + 1.5 * sp, places=2)
        self.assertLessEqual(bbox[1], staff_box[1] - 3.2 * sp + 1e-2)
        self.assertGreaterEqual(bbox[3], staff_box[3] + 3.2 * sp - 1e-2)
        self.assertAlmostEqual(margins["top"], bbox[1], places=2)

        # 1-line staff uses half_span_sp=1.0 (matching ml_export._compute_staff_bbox_xyxy)
        st_1 = renderer.StaffLayout(
            part_index=0,
            part_name="Triangle",
            brace_group=None,
            x_left=100.0,
            x_right=500.0,
            y_center=300.0,
            sp=sp,
            ctrl_pts=[],
            staff_lines=1,
        )
        sys_1 = renderer.SystemLayout(
            system_index=0,
            measure_start=0,
            measure_end=1,
            x_left=100.0,
            x_right=500.0,
            bar_x_bounds=[(100.0, 500.0)],
            staves=[st_1],
        )
        bbox_1, _ = renderer._compute_safe_content_bbox_and_margins([sys_1], [], page_w=1000, page_h=1000)
        self.assertAlmostEqual(bbox_1[1], 300.0 - (1.0 + 3.2) * sp, places=2)
        self.assertAlmostEqual(bbox_1[3], 300.0 + (1.0 + 3.2) * sp, places=2)


class TestWave3UnicodeTextStrictOpenDefault(unittest.TestCase):
    def test_strict_open_fonts_defaults_to_none_and_renderer_passes_through(self) -> None:
        self.assertIsNone(inspect.signature(unicode_text.resolve_handwriting_font).parameters["strict_open_fonts"].default)
        self.assertIsNone(inspect.signature(unicode_text.render_handwritten_word_mask).parameters["strict_open_fonts"].default)

        seen_res: list[object] = []
        seen_mask: list[object] = []
        orig_res = unicode_text.resolve_handwriting_font
        orig_mask = unicode_text.render_handwritten_word_mask

        def _spy_res(*args, **kwargs):
            seen_res.append(kwargs.get("strict_open_fonts", "MISSING"))
            return orig_res(*args, **kwargs)

        def _spy_mask(*args, **kwargs):
            seen_mask.append(kwargs.get("strict_open_fonts", "MISSING"))
            return orig_mask(*args, **kwargs)

        canvas = renderer.stroke_engine.StrokeCanvas(320, 120, (1.0, 1.0, 1.0))
        style = dict(get_style("beethoven_hurried_autograph"))
        style.pop("strict_open_fonts", None)
        style["use_stroke_only"] = False

        with (
            mock.patch.dict(os.environ, {"HWSIM_STRICT_OPEN_FONTS": "0"}),
            mock.patch.object(unicode_text, "resolve_handwriting_font", side_effect=_spy_res),
            mock.patch.object(unicode_text, "render_handwritten_word_mask", side_effect=_spy_mask),
        ):
            renderer._draw_handwritten_text(
                canvas,
                renderer.stroke_engine,
                "Allegro",
                x=20.0,
                y_baseline=60.0,
                size_px=18.0,
                ink_rgb=(0.1, 0.1, 0.1),
                style=style,
                np_rng=np.random.default_rng(1),
            )

        self.assertTrue(seen_res and all(v is None for v in seen_res), f"Expected None in resolve_handwriting_font, got {seen_res}")
        self.assertTrue(seen_mask and all(v is None for v in seen_mask), f"Expected None in render_handwritten_word_mask, got {seen_mask}")


class TestFrenchedCollapseEmptyStaves(unittest.TestCase):
    def _build_frenched_score(self, n_parts: int, frenched_part: int, hidden_bars: set[int], n_bars: int) -> ParsedScore:
        parts: list[PartData] = []
        for p_i in range(n_parts):
            measures: list[MeasureData] = []
            for m_i in range(n_bars):
                is_frenched_hidden = (p_i == frenched_part) and (m_i in hidden_bars)
                ev = (
                    renderer.RestEvent(duration_kind="whole", is_measure_rest=True)
                    if is_frenched_hidden
                    else NoteEvent(
                        staff_steps=[4],
                        accidentals=[None],
                        duration_kind="whole",
                        beat_offset=0.0,
                    )
                )
                measures.append(
                    MeasureData(
                        number=m_i + 1,
                        clef="G-2",
                        key_fifths=0,
                        time_sig=(4, 4),
                        events=[ev],
                        staff_hidden=is_frenched_hidden,
                    )
                )
            parts.append(PartData(name=f"Inst {p_i + 1}", staff_index=p_i, abbreviation=f"I{p_i + 1}", measures=measures))
        return ParsedScore(title="Frenched Test", source_path="<inline_frenched>", parts=parts)

    def test_frenched_collapse_empty_staves_layout_and_render(self) -> None:
        # Case A: 6-part score with 3 systems -> 5 -> 6 -> 5 vertical contraction on 1 page
        style = dict(get_style("beethoven_hurried_autograph"))
        style["intra_gap_mult"] = 0.55
        style["inter_system_gap_mult"] = 0.55
        style["sp_jitter_frac"] = 0.0

        # Probe system measure splits, then hide part 3 on systems 0 and 2 (leaving system 1 visible)
        probe_score = self._build_frenched_score(n_parts=6, frenched_part=3, hidden_bars=set(), n_bars=12)
        probe_sys = [
            s for s in renderer.layout_score_pages(
                probe_score, page_w=1650, page_h=2200, style=dict(style), rng=__import__("random").Random(7)
            )
            if not s.is_blank_prerule
        ]
        self.assertEqual(len(probe_sys), 3)
        hidden_0_2 = set(range(probe_sys[0].measure_start, probe_sys[0].measure_end)) | set(
            range(probe_sys[2].measure_start, probe_sys[2].measure_end)
        )
        score_3sys = self._build_frenched_score(n_parts=6, frenched_part=3, hidden_bars=hidden_0_2, n_bars=12)

        # Default (disabled): leaves 6 rows in all 3 systems
        sys_default = renderer.layout_score_pages(
            score_3sys, page_w=1650, page_h=2200, style=dict(style), rng=__import__("random").Random(7)
        )
        active_default = [s for s in sys_default if not s.is_blank_prerule]
        self.assertEqual(len(active_default), 3)
        self.assertEqual([len(s.staves) for s in active_default], [6, 6, 6])

        # Enabled via kwarg: collapses hidden Frenched row -> 5 -> 6 -> 5
        sys_kw = renderer.layout_score_pages(
            score_3sys,
            page_w=1650,
            page_h=2200,
            style=dict(style),
            rng=__import__("random").Random(7),
            frenched_collapse_empty_staves=True,
        )
        active_kw = [s for s in sys_kw if not s.is_blank_prerule]
        self.assertEqual(len(active_kw), 3)
        self.assertEqual([len(s.staves) for s in active_kw], [5, 6, 5])
        self.assertNotIn(3, [st.part_index for st in active_kw[0].staves])
        self.assertIn(3, [st.part_index for st in active_kw[1].staves])
        self.assertNotIn(3, [st.part_index for st in active_kw[2].staves])

        # No blank white gap between part 2 and part 4 on contracted 5-staff systems
        step_01 = active_kw[0].staves[1].y_center - active_kw[0].staves[0].y_center
        step_2_4 = active_kw[0].staves[3].y_center - active_kw[0].staves[2].y_center
        self.assertAlmostEqual(step_2_4, step_01, places=3)

        # Case B: 14-part Big Band 13 -> 14 contraction via style.get("frenched_collapse_empty_staves", False)
        probe_14 = self._build_frenched_score(n_parts=14, frenched_part=11, hidden_bars=set(), n_bars=8)
        style_14 = dict(style)
        style_14["sp_scale_mult"] = 0.58
        style_14["margin_top_frac"] = 0.03
        style_14["margin_bottom_frac"] = 0.03
        style_14["inter_staff_collision_relax_sp"] = 0.8
        probe_14_sys = [
            s for s in renderer.layout_score_pages(
                probe_14, page_w=1650, page_h=2200, style=dict(style_14), rng=__import__("random").Random(7)
            )
            if not s.is_blank_prerule
        ]
        self.assertEqual(len(probe_14_sys), 2)
        score_14 = self._build_frenched_score(
            n_parts=14,
            frenched_part=11,
            hidden_bars=set(range(probe_14_sys[0].measure_start, probe_14_sys[0].measure_end)),
            n_bars=8,
        )
        style_14["frenched_collapse_empty_staves"] = True
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "frenched_13_14.png"
            res = renderer.render_score_handwritten(
                score_14,
                style_14,
                out_png,
                seed=7,
                page_w=1650,
                page_h=2200,
                clean_paper=True,
            )
            self.assertTrue(out_png.is_file())
            gt = json.loads(out_png.with_suffix(".json").read_text(encoding="utf-8"))
            gt_active = [s for s in gt["systems"] if not s.get("is_blank_prerule")]
            self.assertEqual([len(s["staves"]) for s in gt_active], [13, 14])
            self.assertNotIn(11, gt_active[0]["part_indices"])
            self.assertIn(11, gt_active[1]["part_indices"])
            step14_01 = gt_active[0]["staves"][1]["y_center"] - gt_active[0]["staves"][0]["y_center"]
            step14_gap = gt_active[0]["staves"][11]["y_center"] - gt_active[0]["staves"][10]["y_center"]
            self.assertAlmostEqual(step14_gap, step14_01, places=2)
            self.assertEqual(len(gt_active), 2)
            self.assertTrue(out_png.with_suffix(".json").is_file())
            self.assertIsInstance(res, dict)
