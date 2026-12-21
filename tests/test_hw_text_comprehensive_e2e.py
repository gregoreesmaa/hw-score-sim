"""Comprehensive E2E tests for handwritten text, fonts, OCR GT export, and SafeZoneGuard."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hw_score_sim import manuscript_marks, modern_presets, stroke_engine, styles, unicode_text
from hw_score_sim.ml_export import export_text_ocr_gt, render_sample


# ---------------------------------------------------------------------------
# 1. Handwriting font registry: >= 110 fonts, 3 tiers, permissive licenses
# ---------------------------------------------------------------------------


def test_handwriting_font_registry_count_tiers_and_licenses() -> None:
    all_fonts = unicode_text.list_handwriting_fonts(strict_open_fonts=True)
    assert len(all_fonts) >= 110, f"Expected >= 110 open handwriting fonts, got {len(all_fonts)}"

    allowed_licenses = {"OFL-1.1", "Apache-2.0"}
    for entry in all_fonts:
        lic = str(entry.get("license") or "").strip()
        assert lic in allowed_licenses, f"Unexpected license {lic!r} for font {entry.get('basename')}"
        assert unicode_text.is_open_font_path(entry["path"]), f"Non-open path: {entry['path']}"

    for tier in ("legible", "cursive", "scrawled"):
        tier_fonts = unicode_text.list_handwriting_fonts(tier=tier, strict_open_fonts=True)
        assert len(tier_fonts) >= 20, f"Expected >= 20 fonts in tier {tier!r}, got {len(tier_fonts)}"


# ---------------------------------------------------------------------------
# 2. Zero-tofu rendering across Estonian, German, French, Italian, Polish, Jazz
# ---------------------------------------------------------------------------


MULTILINGUAL_AND_CHORD_CASES = [
    ("estonian", "Õnnepäev ööbik šarm žürii õäöüšž"),
    ("german", "Frühlingstraum Grüße Straße äöüß"),
    ("french", "Chœur d'été déjà reçu naïve éèêçàùœ"),
    ("italian", "Più mosso così virtù città àèéìòù"),
    ("polish", "Żółć gęślą jaźń ąćęłńóśźż"),
    ("jazz_chords", "CΔ7 B♭maj7 F#m7♭5 Dø7 G7#9 © 1954"),
]


@pytest.mark.parametrize("lang,text", MULTILINGUAL_AND_CHORD_CASES)
def test_zero_tofu_multilingual_and_jazz_chord_rendering(lang: str, text: str) -> None:
    for idx, tier in enumerate(("legible", "cursive", "scrawled")):
        seed = 100 + idx
        resolved = unicode_text.resolve_handwriting_font(
            text, tier=tier, role="prose", seed=seed, strict_open_fonts=True
        )
        assert resolved is not None, f"Failed to resolve font for {lang} ({tier})"
        primary_cmap = unicode_text.read_sfnt_cmap(resolved["font_path"], 0)
        fb_map = resolved["fallback_map"]

        for ch in text:
            if ch.isspace():
                continue
            if ord(ch) in primary_cmap:
                continue
            assert ch in fb_map, f"{lang} ({tier}): missing char {ch!r} from fallback_map"
            fb_path = fb_map[ch]
            if fb_path is not None:
                assert unicode_text.is_open_font_path(fb_path)
                assert unicode_text.font_covers_text(fb_path, ch)

        mask, adv, bbox = unicode_text.render_handwritten_word_mask(
            text,
            resolved["font_path"],
            28.0,
            tier=tier,
            seed=seed,
            slant_deg=5.0,
            fallback_font_path=resolved["fallback_map"],
        )
        assert mask.ndim == 2 and mask.dtype == np.float32
        assert np.isfinite(mask).all()
        assert adv > 20.0
        assert int((mask > 0.05).sum()) > 50, f"{lang} ({tier}): rendered ink too sparse"
        x0, y0, x1, y1 = bbox
        h, w = mask.shape
        assert 0.0 <= x0 < x1 <= float(w)
        assert 0.0 <= y0 < y1 <= float(h)


# ---------------------------------------------------------------------------
# 3. export_text_ocr_gt filtering, rounding degeneracy guard, & metadata
# ---------------------------------------------------------------------------


def test_export_text_ocr_gt_filters_empty_and_post_rounding_degenerate_boxes() -> None:
    raw_gt = {
        "page_w": 1000,
        "page_h": 1400,
        "prose_boxes": [
            {
                "text": "Õnnepäev",
                "class_name": "lyric_line",
                "x0": 120.123,
                "y0": 400.456,
                "x1": 240.789,
                "y1": 430.987,
                "sys_idx": 0,
                "measure_idx": 1,
                "part_index": 0,
                "verse": 1,
            },
            # Empty text / empty class_name -> filtered out
            {"text": "", "class_name": "lyric_line", "x0": 10, "y0": 10, "x1": 50, "y1": 30},
            {"text": "   ", "class_name": "lyric_line", "x0": 10, "y0": 10, "x1": 50, "y1": 30},
            {"text": "Allegro", "class_name": "", "x0": 10, "y0": 10, "x1": 50, "y1": 30},
            # Positive pre-rounding width, but rounds to px0 == px1 (100.00 == 100.00) -> filtered!
            {"text": "tiny_w", "class_name": "chord_symbol", "x0": 100.001, "y0": 200.0, "x1": 100.004, "y1": 220.0},
            # Positive pre-rounding height, but rounds to py0 == py1 (200.00 == 200.00) -> filtered!
            {"text": "tiny_h", "class_name": "chord_symbol", "x0": 100.0, "y0": 200.001, "x1": 150.0, "y1": 200.004},
            # Non-finite coordinates -> filtered!
            {"text": "bad_nan", "class_name": "tempo_marking", "x0": float("nan"), "y0": 10, "x1": 50, "y1": 30},
        ],
    }

    records = export_text_ocr_gt(raw_gt)
    assert len(records) == 1
    rec = records[0]
    assert rec["text"] == "Õnnepäev"
    assert rec["class_name"] == "lyric_line"
    assert rec["sys_idx"] == 0
    assert rec["measure_idx"] == 1
    px0, py0, px1, py1 = rec["bbox_px"]
    nx0, ny0, nx1, ny1 = rec["bbox_norm"]
    assert 0.0 <= px0 < px1 <= 1000.0
    assert 0.0 <= py0 < py1 <= 1400.0
    assert 0.0 <= nx0 < nx1 <= 1.0
    assert 0.0 <= ny0 < ny1 <= 1.0


# ---------------------------------------------------------------------------
# 4. SafeZoneGuard: NaN/Inf rejection, inverted coords, & prose_boxes protection
# ---------------------------------------------------------------------------


def test_safe_zone_guard_nan_inverted_and_prose_protection() -> None:
    prose = [
        {"class_name": "chord_symbol", "text": "CΔ7", "x0": 200.0, "y0": 120.0, "x1": 260.0, "y1": 150.0},
        {"class_name": "lyric_line", "text": "Chœur", "x0": 300.0, "y0": 320.0, "x1": 380.0, "y1": 350.0},
    ]
    guard = manuscript_marks.SafeZoneGuard(page_w=1000, page_h=1200, prose_boxes=prose, prose_pad=5.0)

    # Reject NaN / Inf in is_safe
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert not guard.is_safe(bad, 50.0, 100.0, 100.0)
        assert not guard.is_safe(50.0, bad, 100.0, 100.0)
        assert not guard.is_safe(50.0, 50.0, bad, 100.0)
        assert not guard.is_safe(50.0, 50.0, 100.0, bad)

    # add_protected ignores NaN/Inf without corrupting protected zones
    before_count = len(guard.protected)
    guard.add_protected(float("nan"), 10.0, 50.0, 50.0)
    guard.add_protected(10.0, float("inf"), 50.0, 50.0)
    assert len(guard.protected) == before_count

    # add_protected normalizes inverted coords (x1 < x0, y1 < y0)
    guard.add_protected(580.0, 560.0, 500.0, 500.0, pad=4.0)
    assert len(guard.protected) == before_count + 1
    assert not guard.is_safe(520.0, 520.0, 540.0, 540.0)

    # is_safe normalizes inverted query coords both when unsafe and when safe
    assert not guard.is_safe(250.0, 145.0, 210.0, 125.0)  # overlaps CΔ7 prose_box
    assert not guard.is_safe(297.0, 340.0, 296.0, 330.0)  # inside 5px pad of Chœur prose_box
    assert guard.is_safe(700.0, 700.0, 650.0, 650.0)      # clear whitespace, inverted coords


# ---------------------------------------------------------------------------
# 5. Full End-to-End Renders: Jazz Lead-Sheet, Multilingual 2-Verse Lied, Continuo
# ---------------------------------------------------------------------------


_JAZZ_LEADSHEET_MXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Midnight in Tallinn</work-title></work>
  <credit page="1">
    <credit-type>composer</credit-type>
    <credit-words>Arr. E. Parker © 1954</credit-words>
  </credit>
  <part-list>
    <score-part id="P1"><part-name>Tenor Sax</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>-2</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>
      <direction placement="above">
        <direction-type><rehearsal>A</rehearsal></direction-type>
      </direction>
      <direction placement="above">
        <direction-type><words>Medium Swing</words></direction-type>
      </direction>
      <harmony>
        <root><root-step>B</root-step><root-alter>-1</root-alter></root>
        <kind text="Δ7">major-seventh</kind>
      </harmony>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <harmony>
        <root><root-step>G</root-step></root>
        <kind text="m7">minor-seventh</kind>
      </harmony>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="1" type="start">1.</ending></barline>
      <harmony>
        <root><root-step>C</root-step></root>
        <kind text="m7">minor-seventh</kind>
      </harmony>
      <note><pitch><step>E</step><alter>-1</alter><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <harmony>
        <root><root-step>F</root-step></root>
        <kind text="7#9">dominant</kind>
      </harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="3">
      <barline location="left"><ending number="2" type="start">2.</ending></barline>
      <harmony>
        <root><root-step>B</root-step><root-alter>-1</root-alter></root>
        <kind text="maj7">major-seventh</kind>
        <bass><bass-step>D</bass-step></bass>
      </harmony>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>8</duration><type>whole</type></note>
      <direction placement="above">
        <direction-type><words>Fine</words></direction-type>
      </direction>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="2" type="discontinue"/></barline>
    </measure>
  </part>
</score-partwise>
"""


_MULTILINGUAL_LIED_MXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Frühlingslied &amp; Õnnepäev</work-title></work>
  <credit page="1">
    <credit-type>composer</credit-type>
    <credit-words>F. Schubert</credit-words>
  </credit>
  <part-list>
    <score-part id="P1"><part-name>Singstimme</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Langsam, träumend</words></direction-type>
      </direction>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>Õnne</text></lyric>
        <lyric number="2"><text>Chœur</text></lyric>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>süß</text></lyric>
        <lyric number="2"><text>Più</text></lyric>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>grüßt</text></lyric>
        <lyric number="2"><text>Żółć</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <lyric number="1"><text>šarm</text></lyric>
        <lyric number="2"><text>naïve</text></lyric>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>8</duration><type>whole</type>
        <lyric number="1"><text>räk</text></lyric>
        <lyric number="2"><text>jaźń</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
"""


_CONTINUO_MXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Sonata da Chiesa</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Basso Continuo</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Adagio</words></direction-type>
      </direction>
      <figured-bass>
        <figure><figure-number>6</figure-number></figure>
        <figure><figure-number>4</figure-number></figure>
      </figured-bass>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><type>half</type></note>
      <figured-bass>
        <figure><prefix>sharp</prefix><figure-number>6</figure-number></figure>
        <figure><figure-number>5</figure-number></figure>
      </figured-bass>
      <note><pitch><step>B</step><octave>2</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="2">
      <figured-bass>
        <figure><figure-number>7</figure-number><extend/></figure>
      </figured-bass>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _assert_valid_ocr_records(sample_meta: dict, page_w: int, page_h: int) -> list[dict]:
    records = export_text_ocr_gt(sample_meta, page_w, page_h)
    assert len(records) > 0
    for rec in records:
        assert isinstance(rec["text"], str) and rec["text"].strip() != ""
        assert isinstance(rec["class_name"], str) and rec["class_name"].strip() != ""
        px0, py0, px1, py1 = rec["bbox_px"]
        nx0, ny0, nx1, ny1 = rec["bbox_norm"]
        assert 0.0 <= px0 < px1 <= float(page_w)
        assert 0.0 <= py0 < py1 <= float(page_h)
        assert 0.0 <= nx0 < nx1 <= 1.0
        assert 0.0 <= ny0 < ny1 <= 1.0
    return records


def test_e2e_jazz_leadsheet_render_and_prose_boxes() -> None:
    style_cfg = modern_presets.get_jazz_leadsheet_preset(seed=21, jitter=True)
    style_cfg["page_furniture_mode"] = "jazz_realbook_chart"
    sample = render_sample(
        _JAZZ_LEADSHEET_MXML,
        style_cfg,
        seed=21,
        page_w=1300,
        page_h=1700,
        include_musicxml=False,
    )
    arr = np.asarray(sample.image)
    assert arr.shape == (1700, 1300, 3)
    assert int((arr.mean(axis=2) < 200).sum()) > 1000

    records = _assert_valid_ocr_records(sample.meta, 1300, 1700)
    classes = {r["class_name"] for r in records}
    assert {"title_header", "chord_symbol", "tempo_marking", "rehearsal_mark", "volta_label"} <= classes

    chord_recs = [r for r in records if r["class_name"] == "chord_symbol"]
    assert len(chord_recs) >= 4
    assert all("sys_idx" in r and "measure_idx" in r for r in chord_recs)


def test_e2e_multilingual_two_verse_lied_render_and_prose_boxes() -> None:
    style_cfg = dict(styles.get_style("schubert_dense_lieder"))
    style_cfg["page_furniture_mode"] = "classical_fair_copy_header"
    sample = render_sample(
        _MULTILINGUAL_LIED_MXML,
        style_cfg,
        seed=33,
        page_w=1300,
        page_h=1700,
        include_musicxml=False,
    )
    arr = np.asarray(sample.image)
    assert arr.shape == (1700, 1300, 3)
    assert int((arr.mean(axis=2) < 200).sum()) > 1000

    records = _assert_valid_ocr_records(sample.meta, 1300, 1700)
    classes = {r["class_name"] for r in records}
    assert {"title_header", "tempo_marking", "lyric_line"} <= classes

    lyric_recs = [r for r in records if r["class_name"] == "lyric_line"]
    assert len(lyric_recs) >= 8
    verses_seen = {r.get("verse") for r in lyric_recs}
    assert {1, 2} <= verses_seen
    assert all("sys_idx" in r and "measure_idx" in r for r in lyric_recs)


def test_e2e_continuo_figured_bass_render_and_prose_boxes() -> None:
    style_cfg = dict(styles.get_style("baroque_quill_neat"))
    style_cfg["page_furniture_mode"] = "classical_fair_copy_header"
    sample = render_sample(
        _CONTINUO_MXML,
        style_cfg,
        seed=44,
        page_w=1300,
        page_h=1700,
        include_musicxml=False,
    )
    arr = np.asarray(sample.image)
    assert arr.shape == (1700, 1300, 3)
    assert int((arr.mean(axis=2) < 200).sum()) > 800

    records = _assert_valid_ocr_records(sample.meta, 1300, 1700)
    classes = {r["class_name"] for r in records}
    assert {"title_header", "tempo_marking", "figured_bass"} <= classes

    fb_recs = [r for r in records if r["class_name"] == "figured_bass"]
    assert len(fb_recs) >= 3
    assert all("sys_idx" in r and "measure_idx" in r for r in fb_recs)
