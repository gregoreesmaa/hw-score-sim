"""Unit tests for SimRealism Round-2 (v0.10.19) glyph, bar-rest, beam, margin, and handwritten text upgrades."""

from __future__ import annotations

import random
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from hw_score_sim import glyph_variants, modern_presets, renderer, rest_variants, stroke_engine
from hw_score_sim.musescore_compat import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RestEvent,
    TempoEvent,
    export_score_to_musicxml,
)


def _inked_pixels(canvas: stroke_engine.StrokeCanvas, bg: float = 1.0, thresh: float = 0.08) -> np.ndarray:
    """Return (N, 3) RGB values of pixels significantly darker than white background."""
    mask = (bg - canvas.buf.mean(axis=2)) > thresh
    return canvas.buf[mask]


# ---------------------------------------------------------------------------
# 1. Tell #1 — Matching-Ink Handwritten Lyrics, Titles, Tempos & Clearance
# ---------------------------------------------------------------------------


def test_lyrics_titles_tempos_match_active_blue_ballpoint_ink():
    """On modern_ballpoint_blue, lyrics, titles, and tempos MUST render in blue ballpoint ink (never black/gray)."""
    bp_style = dict(modern_presets.MODERN_PRESETS["modern_ballpoint_blue"])
    blue_rgb = bp_style["ink_rgb"]
    assert blue_rgb[2] > blue_rgb[0] + 0.25, "Expected blue ballpoint ink_rgb"

    # 1a. Lyric syllable via _draw_handwritten_text
    c_lyr = stroke_engine.StrokeCanvas(260, 110, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    end_x = renderer._draw_handwritten_text(
        c_lyr, stroke_engine, "Al-le-lu-ia", 20.0, 68.0, 22.0, blue_rgb, bp_style, np.random.default_rng(7), sp=16.0
    )
    assert end_x > 80.0
    pix = _inked_pixels(c_lyr)
    assert len(pix) >= 80, "Expected visible lyric ink"
    mean_rgb = pix.mean(axis=0)
    assert mean_rgb[2] > mean_rgb[0] + 0.08, f"Lyric ink should be blue, got mean RGB={mean_rgb}"
    assert mean_rgb[2] > mean_rgb[1] + 0.05, f"Lyric ink should be blue, got mean RGB={mean_rgb}"

    # 1b. Tempo marking via _draw_tempo_marking
    c_tmp = stroke_engine.StrokeCanvas(340, 110, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(11))
    renderer._draw_tempo_marking(
        c_tmp, stroke_engine, glyph_variants, "Allegro (q = 120)", 20.0, 68.0, 16.0, blue_rgb, bp_style, np.random.default_rng(11)
    )
    pix_t = _inked_pixels(c_tmp)
    assert len(pix_t) >= 80
    mean_t = pix_t.mean(axis=0)
    assert mean_t[2] > mean_t[0] + 0.08, f"Tempo ink should be blue, got mean RGB={mean_t}"

    # 1c. Title via _draw_page_furniture
    score = ParsedScore(
        title="Blue Waltz",
        source_path="blue.musicxml",
        parts=[PartData(name="P1", staff_index=0, measures=[MeasureData(number=1, events=[])])],
    )
    st_furn = dict(bp_style, page_furniture_mode="classical_fair_copy_header")
    systems = renderer.layout_score_pages(score, page_w=1000, page_h=1200, style=st_furn, rng=random.Random(3))
    c_tit = stroke_engine.StrokeCanvas(1000, 300, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(3))
    renderer._draw_page_furniture(c_tit, score, systems, st_furn, np.random.default_rng(3), ink_rgb=blue_rgb)
    pix_f = _inked_pixels(c_tit)
    assert len(pix_f) >= 80
    mean_f = pix_f.mean(axis=0)
    assert mean_f[2] > mean_f[0] + 0.08, f"Title ink should be blue, got mean RGB={mean_f}"


def test_lyric_vertical_collision_clearance_on_low_beamed_chords(tmp_path: Path):
    """Lyrics beneath low downward-stemmed beamed chords clear the noteheads and beams without overlap."""
    # Chord with avg_step >= 4.0 (so downward stem_dir=-1 survives MusicXML round-trip)
    # and lowest notehead at step 1 (yc + 1.5*sp), so downward stem + beam reaches ~yc + 4.8*sp!
    events = [
        NoteEvent(
            staff_steps=[1, 5, 8],
            accidentals=[None, None, None],
            duration_kind="eighth",
            beat_offset=i * 0.5,
            beam_group=1,
            stem_dir=-1,
            lyrics=[(1, f"Syl{i}")],
        )
        for i in range(4)
    ]
    score = ParsedScore(
        title="LyricClearance",
        source_path="lc.musicxml",
        parts=[PartData(name="P1", staff_index=0, measures=[MeasureData(number=1, events=events)])],
    )
    xml_path = tmp_path / "lc.musicxml"
    export_score_to_musicxml(score, xml_path)
    out_png = tmp_path / "lc.png"

    lyric_ys = []
    orig_txt = renderer._draw_handwritten_text

    def _spy_txt(*args, **kwargs):
        if len(args) >= 5 and str(args[2]).startswith("Syl"):
            lyric_ys.append(float(args[4]))
        return orig_txt(*args, **kwargs)

    st = dict(modern_presets.MODERN_PRESETS["modern_fineliner_jazz"])
    st["page_furniture_mode"] = "none"
    with mock.patch.object(renderer, "_draw_handwritten_text", side_effect=_spy_txt):
        gt = renderer.render_score_handwritten(
            score_path=xml_path,
            out_png=out_png,
            style_name=st,
            seed=42,
            page_w=1200,
            page_h=1400,
            clean_paper=True,
        )

    assert len(lyric_ys) == 4
    st0 = gt["systems"][0]["staves"][0]
    yc = float(st0["y_center"])
    sp = float(st0["sp"])
    # Old hardcoded lyric baseline was yc + 4.25 * sp; with downward stems + beams from step 0
    # (yc + 2.0*sp + ~3.3*sp stem = yc + 5.3*sp), lyrics must be pushed well below yc + 5.5*sp!
    for ly in lyric_ys:
        assert ly > yc + 5.8 * sp, f"Lyric y={ly:.1f} collided with low downward stem/beam (yc={yc:.1f}, sp={sp:.1f})"


def test_non_latin_unicode_zero_regressions_with_active_pen_ink():
    """Cyrillic, Greek, CJK, and RTL text still render cleanly in active pen ink with zero regressions."""
    bp_style = dict(modern_presets.MODERN_PRESETS["modern_ballpoint_blue"])
    blue_rgb = bp_style["ink_rgb"]
    samples = ("Привет мир", "Καλημέρα", "さくら", "مرحبا")
    for idx, txt in enumerate(samples):
        c = stroke_engine.StrokeCanvas(340, 120, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(100 + idx))
        end_x = renderer._draw_handwritten_text(
            c, stroke_engine, txt, 20.0, 72.0, 22.0, blue_rgb, bp_style, np.random.default_rng(100 + idx), sp=16.0
        )
        assert end_x > 35.0, f"Non-Latin text {txt!r} did not advance cursor"
        pix = _inked_pixels(c)
        assert len(pix) >= 30, f"Non-Latin text {txt!r} produced too little ink"
        mean_rgb = pix.mean(axis=0)
        assert mean_rgb[2] > mean_rgb[0] + 0.06, f"Non-Latin {txt!r} should match blue pen ink, got {mean_rgb}"


# ---------------------------------------------------------------------------
# 2. Tell #4 — Compact Bar-Rests & Crisp Stacked Chord Clusters
# ---------------------------------------------------------------------------


def test_historical_bar_rests_are_compact_hanging_bars_not_giant_slashes():
    """All BAR_REST_ARCHETYPES on historical presets render as compact horizontal bars (not steep '/' slashes)."""
    sp = 18.0
    hist_style = {
        "name": "v08_dense_18c_fair_copy",
        "era": "classical",
        "wobble_px": 0.45,
        "ink_pooling": 0.35,
    }
    for arch in rest_variants.BAR_REST_ARCHETYPES:
        for kind in ("whole", "half"):
            rng = np.random.default_rng(77)
            c = stroke_engine.StrokeCanvas(120, 120, bg_rgb=(1.0, 1.0, 1.0), rng=rng)
            rest_variants.draw_pause_variant(c, kind, 60.0, 60.0, sp, (0.1, 0.1, 0.1), hist_style, rng, archetype=arch)
            mask = (1.0 - c.buf.mean(axis=2)) > 0.12
            ys, xs = np.nonzero(mask)
            assert len(xs) > 15, f"{arch}/{kind} produced no ink"
            bw = float(xs.max() - xs.min() + 1)
            bh = float(ys.max() - ys.min() + 1)
            # Must be compact (height <= 0.90*sp, width <= 1.55*sp) and horizontal bar archetypes wider than tall
            assert bh <= 0.90 * sp, f"{arch}/{kind} too tall ({bh:.1f}px vs sp={sp})"
            assert bw <= 1.55 * sp, f"{arch}/{kind} too wide ({bw:.1f}px vs sp={sp})"
            if arch not in ("vertical_hanging_tick", "compact_square_blot"):
                assert bw > bh * 1.35, f"{arch}/{kind} aspect too steep/slash-like (w={bw:.1f}, h={bh:.1f})"


def test_dense_stacked_chord_reduces_scale_and_preserves_seconds_offset(tmp_path: Path):
    """Dense chords on fineliner_jazz slightly reduce notehead scale and preserve crisp horizontal offset on seconds."""
    # Chord containing a second (steps 3 and 4) plus a third (step 6)
    chord_ev = NoteEvent(
        staff_steps=[3, 4, 6],
        accidentals=[None, None, None],
        duration_kind="quarter",
        beat_offset=0.0,
        stem_dir=1,
    )
    single_ev = NoteEvent(
        staff_steps=[4],
        accidentals=[None],
        duration_kind="quarter",
        beat_offset=1.0,
        stem_dir=1,
    )
    score = ParsedScore(
        title="DenseChord",
        source_path="dc.musicxml",
        parts=[PartData(name="P1", staff_index=0, measures=[MeasureData(number=1, events=[chord_ev, single_ev])])],
    )
    xml_path = tmp_path / "dc.musicxml"
    export_score_to_musicxml(score, xml_path)
    out_png = tmp_path / "dc.png"

    calls = []
    orig_nh = glyph_variants.draw_notehead

    def _spy_nh(*args, **kwargs):
        calls.append((float(kwargs["cx"]), float(kwargs["cy"]), float(kwargs["style"].get("notehead_scale", 1.0)), bool(kwargs["style"].get("_in_dense_chord", False))))
        return orig_nh(*args, **kwargs)

    st = dict(modern_presets.MODERN_PRESETS["modern_fineliner_jazz"])
    st["page_furniture_mode"] = "none"
    with mock.patch.object(glyph_variants, "draw_notehead", side_effect=_spy_nh):
        gt = renderer.render_score_handwritten(
            score_path=xml_path,
            out_png=out_png,
            style_name=st,
            seed=21,
            page_w=1000,
            page_h=1200,
            clean_paper=True,
        )

    assert len(calls) == 4  # 3 chord heads + 1 single head
    sp = float(gt["systems"][0]["staves"][0]["sp"])
    chord_calls = calls[:3]
    single_call = calls[3]
    # All 3 chord heads should have _in_dense_chord=True and reduced notehead_scale vs single note
    for _, _, sc, in_dense in chord_calls:
        assert in_dense is True
        assert sc < single_call[2] * 0.94, f"Expected reduced chord scale ({sc:.3f}) < single ({single_call[2]:.3f})"
    # The second (steps 3 and 4) must have crisp horizontal separation >= 0.95 * sp
    xs_sec = [chord_calls[0][0], chord_calls[1][0]]
    assert abs(xs_sec[1] - xs_sec[0]) >= 0.95 * sp, f"Second chord heads overlapped: dx={abs(xs_sec[1]-xs_sec[0]):.1f} vs sp={sp:.1f}"


# ---------------------------------------------------------------------------
# 3. Tell #2 — Continuous Beams Without Ink-Splatter Confetti
# ---------------------------------------------------------------------------


def test_dense_18c_beams_stay_continuous_without_confetti():
    """draw_beam caps dropout/feather and avoids gapped_broken fragmentation on short 16th sub-beams."""
    sp = 14.0
    c = stroke_engine.StrokeCanvas(180, 80, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(9))
    st = {
        "beam_archetype": "gapped_broken",
        "ink_dropout": 0.45,
        "ink_feather": 0.65,
        "ink_pooling": 0.35,
    }
    # Short secondary 16th beam (length = 2.2 * sp < 2.8 * sp guard) must remain continuous (no confetti gap!)
    glyph_variants.draw_beam(c, 30.0, 40.0, 30.0 + 2.2 * sp, 40.0, sp, (0.12, 0.09, 0.07), st, np.random.default_rng(9))
    mask = (1.0 - c.buf.mean(axis=2)) > 0.12
    col_ink = mask.any(axis=0)
    x_start, x_end = int(30 + 2), int(30 + 2.2 * sp - 2)
    coverage = float(col_ink[x_start:x_end].mean())
    assert coverage >= 0.92, f"Short 16th beam fragmented into confetti (coverage={coverage:.2f})"


# ---------------------------------------------------------------------------
# 4. Lift ink_area_frac (Tighter Safe Margins) & sp@1024 >= 4.5
# ---------------------------------------------------------------------------


def test_tighter_safe_margins_and_sp1024_floor():
    """Default outer margins tighten safely for higher ink coverage while strictly keeping sp@1024 >= 4.5."""
    measures = [
        MeasureData(
            number=m + 1,
            events=[NoteEvent(staff_steps=[2 + (i % 5)], accidentals=[None], duration_kind="quarter", beat_offset=float(i)) for i in range(4)],
        )
        for m in range(40)
    ]
    score = ParsedScore(title="MarginTest", source_path="m.musicxml", parts=[PartData(name="P1", staff_index=0, measures=measures)])

    # Standard layout without binding should have generous staff width (>= 86% of page_w)
    sys_std = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style={"margin_wander_px": 0.0}, rng=random.Random(5))
    assert len(sys_std) >= 4
    width_frac = (sys_std[0].x_right - sys_std[0].x_left) / 1650.0
    assert width_frac >= 0.86, f"Expected tighter outer margins (width_frac={width_frac:.3f} >= 0.86)"

    # Dense archival fill_page layout must still strictly satisfy sp@1024 >= 4.5
    st_dense = {
        "dense_archival": True,
        "dense_archival_fill_page": True,
        "target_staves_per_page": 18,
    }
    sys_dense = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_dense, rng=random.Random(5))
    assert len(sys_dense) >= 1
    sp_at_1024 = sys_dense[0].staves[0].sp * (1024.0 / 2200.0)
    assert sp_at_1024 >= 4.5, f"Violated sp@1024 >= 4.5 floor: got {sp_at_1024:.3f}"
