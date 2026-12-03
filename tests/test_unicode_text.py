"""Tests for script-aware Non-Latin Unicode handwriting support (Cyrillic, Greek, CJK, RTL)."""

from __future__ import annotations

import pathlib
import tempfile
import unicodedata
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from hw_score_sim import (
    _substrate_cal,
    get_style,
    render_score_handwritten,
    stroke_engine,
    unicode_text,
)
from hw_score_sim.renderer import _draw_handwritten_text
from hw_score_sim.stroke_engine import StrokeCanvas

INK = (0.12, 0.10, 0.08)

MULTILINGUAL_LYRICS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>Мир</text></lyric></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>Κύριε</text></lyric></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>さくら</text></lyric></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>아리랑</text></lyric></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>明月</text></lyric></note>
      <note><pitch><step>A</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>سلام</text></lyric></note>
      <note><pitch><step>B</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>שלום</text></lyric></note>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>1</duration><type>quarter</type><lyric number="1"><text>la</text></lyric></note>
    </measure>
  </part>
</score-partwise>
"""


class TestUnicodeTextSupport(unittest.TestCase):
    def test_nfc_normalization_and_script_detection(self) -> None:
        # Decomposed Cyrillic 'й' (и + combining breve) -> composed NFC 'й'
        decomposed_cyr = "\u0438\u0306"
        self.assertEqual(unicode_text.normalize_nfc(decomposed_cyr), "\u0439")
        # Decomposed Greek 'ά' -> composed NFC 'ά'
        decomposed_grk = "\u03b1\u0301"
        self.assertEqual(unicode_text.normalize_nfc(decomposed_grk), "\u03ac")

        self.assertEqual(unicode_text.detect_script("Ж"), "cyrillic")
        self.assertEqual(unicode_text.detect_script("Ω"), "greek")
        self.assertEqual(unicode_text.detect_script("さ"), "cjk_jp")
        self.assertEqual(unicode_text.detect_script("한"), "cjk_kr")
        self.assertEqual(unicode_text.detect_script("月"), "cjk_zh")
        self.assertEqual(unicode_text.detect_script("س"), "arabic")
        self.assertEqual(unicode_text.detect_script("ש"), "hebrew")
        self.assertEqual(unicode_text.detect_script("A"), "latin")

        # Mixed script segmentation preserves order & upgrades Han with Kana -> cjk_jp
        runs = unicode_text.segment_text_runs("Allegro — Скерцо")
        scripts = [sc for sc, _ in runs]
        self.assertIn("latin", scripts)
        self.assertIn("cyrillic", scripts)

        jp_runs = unicode_text.segment_text_runs("さくら桜")
        self.assertEqual(jp_runs, [("cjk_jp", "さくら桜")])

    def test_arabic_shaping_and_rtl_reversal(self) -> None:
        shaped = unicode_text.shape_arabic_basic("سلام")
        # Must use Presentation Forms-B (including Lam-Alef ligature \ufefc)
        self.assertIn("\ufefc", shaped)
        self.assertNotEqual(shaped, "سلام")

        # Combining mark stays attached to its base character after RTL reversal
        with_mark = "ש\u05b8לו\u05b9ם"
        rev = unicode_text._reverse_rtl_clusters(with_mark)
        self.assertTrue(rev.endswith("ש\u05b8"))

    def test_cmap_zero_tofu_resolution(self) -> None:
        # On any desktop/CI OS with standard fonts, Cyrillic/Greek resolve to a font whose cmap covers the char
        for ch, script in (("Д", "cyrillic"), ("Ω", "greek"), ("月", "cjk_zh"), ("س", "arabic"), ("ש", "hebrew")):
            res = unicode_text.resolve_font_for_char(ch, script)
            if res is not None:
                path, idx = res
                cmap = unicode_text.read_sfnt_cmap(path, idx)
                self.assertIn(ord(ch), cmap, f"Resolved font {path} missing U+{ord(ch):04X}")

    def test_all_scripts_render_visible_unique_deterministic_ink(self) -> None:
        style = get_style("beethoven_hurried_autograph")
        samples = [
            ("cyrillic", "Приве\u0301т"),
            ("greek", "Κύριε"),
            ("cjk_jp", "さくら"),
            ("cjk_kr", "아리랑"),
            ("cjk_zh", "明月"),
            ("arabic", "سلام"),
            ("hebrew", "שלום"),
        ]
        for label, txt in samples:
            with self.subTest(script=label):
                # Determinism check
                c1 = StrokeCanvas(120, 320, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
                end1 = _draw_handwritten_text(
                    c1, stroke_engine, txt, 24.0, 72.0, 26.0, INK, style, np.random.default_rng(123)
                )
                c2 = StrokeCanvas(120, 320, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
                end2 = _draw_handwritten_text(
                    c2, stroke_engine, txt, 24.0, 72.0, 26.0, INK, style, np.random.default_rng(123)
                )
                self.assertGreater(end1, 24.0, f"{label}: cursor did not advance")
                u1, u2 = c1.to_uint8(), c2.to_uint8()
                np.testing.assert_array_equal(u1, u2)
                dark_px = int((u1.mean(axis=-1) < 230).sum())
                self.assertGreater(dark_px, 25, f"{label}: expected visible ink pixels, got {dark_px}")

                # Uniqueness check: different RNG draw -> never pixel-identical
                c3 = StrokeCanvas(120, 320, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
                _draw_handwritten_text(
                    c3, stroke_engine, txt, 24.0, 72.0, 26.0, INK, style, np.random.default_rng(456)
                )
                u3 = c3.to_uint8()
                self.assertGreater(
                    int(np.abs(u1.astype(np.int16) - u3.astype(np.int16)).sum()),
                    0,
                    f"{label}: consecutive instances were pixel-identical!",
                )

    def test_zero_tofu_fallback_when_no_system_fonts(self) -> None:
        style = get_style("baroque_quill_neat")
        with mock.patch.object(unicode_text, "_get_font_file_index", return_value={}):
            c = StrokeCanvas(100, 240, (1.0, 1.0, 1.0))
            end_x = _draw_handwritten_text(
                c, stroke_engine, "Ж月سلام", 20.0, 64.0, 24.0, INK, style, np.random.default_rng(99)
            )
            self.assertGreater(end_x, 20.0)
            dark_px = int((c.to_uint8().mean(axis=-1) < 235).sum())
            self.assertGreater(dark_px, 20)

    def test_e2e_multilingual_score_preserves_substrate_cal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xml_p = pathlib.Path(td) / "multi.musicxml"
            out_p = pathlib.Path(td) / "multi.png"
            xml_p.write_text(MULTILINGUAL_LYRICS_XML, encoding="utf-8")
            render_score_handwritten(
                xml_p,
                out_png=out_p,
                style_name="beethoven_hurried_autograph",
                seed=42,
                page_w=1200,
                page_h=1200,
            )
            self.assertTrue(out_p.is_file())
            res = _substrate_cal._measure_spectral_response(Image.open(out_p))
            self.assertTrue(res["calibrated"], f"Substrate cal failed: {res}")
            self.assertGreaterEqual(res["z_score"], 6.5, f"z_score={res['z_score']}")


if __name__ == "__main__":
    unittest.main()
