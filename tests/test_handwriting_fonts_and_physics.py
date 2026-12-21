"""Tests for zero-tofu handwriting font discovery, manifest/cmap resolution, and handwriting physics."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from hw_score_sim import renderer, unicode_text


# ---------------------------------------------------------------------------
# 1. Script classification: musical & chord symbols before Greek range
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sym", ["Δ", "∆", "♭", "♯", "♮", "°", "ø", "©"])
def test_musical_and_chord_symbols_classify_as_latin(sym: str) -> None:
    assert unicode_text.detect_script(sym) == "latin"


@pytest.mark.parametrize(
    "expr",
    [
        "CΔ7",
        "C∆7",
        "B♭maj7",
        "F♯m7♭5",
        "B♮",
        "F#-7b5",
        "C°7",
        "Dø7",
        "© 1954",
    ],
)
def test_chord_and_copyright_runs_never_fragment_into_greek_or_other(expr: str) -> None:
    runs = unicode_text.segment_text_runs(expr)
    assert runs == [("latin", expr)], f"Unexpected fragmentation for {expr!r}: {runs}"


def test_real_greek_text_still_classifies_as_greek() -> None:
    assert unicode_text.detect_script("Ω") == "greek"
    assert unicode_text.detect_script("α") == "greek"
    assert unicode_text.segment_text_runs("Κύριε") == [("greek", "Κύριε")]


# ---------------------------------------------------------------------------
# 2. Bundled font discovery, manifest & dynamic cmap indexing, tier resolution
# ---------------------------------------------------------------------------


def test_bundled_open_font_dirs_includes_handwriting_pack_and_manifest_fallback(tmp_path: Path) -> None:
    # Populate a simulated fonts_ofl_handwriting directory using real bundled OFL TTFs
    bundled_ofl = Path(renderer.__file__).resolve().parent / "fonts_ofl"
    hw_dir = tmp_path / "fonts_ofl_handwriting"
    hw_dir.mkdir()
    shutil.copy2(bundled_ofl / "Caveat-Regular.ttf", hw_dir / "CustomScrawl-Regular.ttf")
    shutil.copy2(bundled_ofl / "Kalam-Regular.ttf", hw_dir / "CustomLegible-Regular.ttf")

    # Case A: WITHOUT FONT_MANIFEST.json -> dynamic read_sfnt_cmap indexing works cleanly
    with mock.patch.dict(os.environ, {"HWSIM_OPEN_FONTS_DIR": str(hw_dir)}):
        unicode_text._HANDWRITING_REGISTRY_CACHE.clear()
        fonts_no_manifest = unicode_text.list_handwriting_fonts(strict_open_fonts=True)
        names_no_manifest = {f["basename"] for f in fonts_no_manifest}
        assert "customscrawl-regular.ttf" in names_no_manifest
        assert "customlegible-regular.ttf" in names_no_manifest
        assert any(f["source"] == "dynamic_cmap" for f in fonts_no_manifest)

    # Case B: WITH FONT_MANIFEST.json -> manifest tier & role metadata overrides
    manifest = {
        "fonts": [
            {
                "file": "CustomScrawl-Regular.ttf",
                "tier": "scrawled",
                "roles": ["prose", "lyric"],
                "family": "Custom Scrawl",
                "verified_license": "OFL-1.1",
            },
            {
                "file": "CustomLegible-Regular.ttf",
                "tier": "legible",
                "roles": ["tempo", "chord"],
                "family": "Custom Legible",
                "verified_license": "OFL-1.1",
            },
        ]
    }
    (hw_dir / "FONT_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")

    with mock.patch.dict(os.environ, {"HWSIM_OPEN_FONTS_DIR": str(hw_dir)}):
        unicode_text._HANDWRITING_REGISTRY_CACHE.clear()
        scrawled_fonts = unicode_text.list_handwriting_fonts(tier="scrawled", strict_open_fonts=True)
        by_base = {f["basename"]: f for f in scrawled_fonts}
        assert "customscrawl-regular.ttf" in by_base
        assert by_base["customscrawl-regular.ttf"]["source"] == "manifest"
        assert by_base["customscrawl-regular.ttf"]["family"] == "Custom Scrawl"

    unicode_text._HANDWRITING_REGISTRY_CACHE.clear()


@pytest.mark.parametrize(
    "tier",
    ["legible", "cursive", "scrawled", "jazz_copyist", "historical_cursive"],
)
def test_list_and_resolve_handwriting_fonts_all_tiers(tier: str) -> None:
    entries = unicode_text.list_handwriting_fonts(tier=tier, strict_open_fonts=True)
    assert len(entries) >= 1, f"Expected >= 1 open font for tier={tier!r}"
    for e in entries:
        assert unicode_text.is_open_font_path(e["path"])

    res = unicode_text.resolve_handwriting_font("Allegro", tier=tier, role="tempo", seed=7, strict_open_fonts=True)
    assert res is not None
    assert res["tier"] == tier
    assert Path(res["font_path"]).is_file()
    assert unicode_text.is_open_font_path(res["font_path"])


def test_resolve_handwriting_font_auto_draws_across_all_three_legibility_tiers() -> None:
    seen_tiers = set()
    for s in range(40):
        res = unicode_text.resolve_handwriting_font("Andante", tier="auto", role="prose", seed=s, strict_open_fonts=True)
        assert res is not None
        seen_tiers.add(res["tier"])
    assert {"legible", "cursive", "scrawled"}.issubset(seen_tiers), f"Missing tiers in auto draw: {seen_tiers}"


def test_resolve_handwriting_font_determinism_and_page_consistency() -> None:
    words = ["Allegro", "ma", "non", "troppo", "šarm", "Wrocław", "CΔ7", "B♭maj7"]
    picked_paths = []
    for w in words:
        r1 = unicode_text.resolve_handwriting_font(w, tier="cursive", role="tempo", seed=123, strict_open_fonts=True)
        r2 = unicode_text.resolve_handwriting_font(w, tier="cursive", role="tempo", seed=123, strict_open_fonts=True)
        assert r1 is not None and r2 is not None
        assert r1 == r2
        picked_paths.append(r1["font_path"])
    # Fixes per-word font-switching bug: same (seed, tier, role) keeps the exact same primary font!
    assert len(set(picked_paths)) == 1, f"Primary font switched across words: {picked_paths}"


EUROPEAN_AND_CHORD_SAMPLES = [
    ("estonian", "õäöüšž ÕÄÖÜŠŽ"),
    ("german", "äöüß ÄÖÜ"),
    ("french", "éèêçàùœ ÉÈÊÇÀÙŒ"),
    ("italian", "àèéìòù ÀÈÉÌÒÙ"),
    ("polish", "ąćęłńóśźż ĄĆĘŁŃÓŚŹŻ"),
    ("chords", "F#-7b5 CΔ7 C∆7 B♭maj7 F♯m7♭5 B♮ © 1954"),
]


@pytest.mark.parametrize("lang,sample", EUROPEAN_AND_CHORD_SAMPLES)
def test_zero_tofu_coverage_european_languages_and_chords(lang: str, sample: str) -> None:
    for seed in (0, 3, 11, 29):
        res = unicode_text.resolve_handwriting_font(
            sample, tier="auto", role="prose", seed=seed, strict_open_fonts=True
        )
        assert res is not None, f"Failed font resolution for {lang} seed={seed}"
        primary_path = res["font_path"]
        primary_cmap = unicode_text.read_sfnt_cmap(primary_path, 0)
        fb_map = res["fallback_map"]

        for ch in sample:
            if ch.isspace():
                continue
            if ord(ch) in primary_cmap:
                continue
            assert ch in fb_map, f"{lang}: missing char {ch!r} (U+{ord(ch):04X}) absent from fallback_map"
            fb_path = fb_map[ch]
            if fb_path is not None:
                assert unicode_text.is_open_font_path(fb_path)
                assert unicode_text.font_covers_text(fb_path, ch), (
                    f"{lang}: fallback font {fb_path} does not cover {ch!r}"
                )


# ---------------------------------------------------------------------------
# 3. Per-character handwriting physics & exact tight bounding box
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tier", ["legible", "cursive", "scrawled"])
def test_render_handwritten_word_mask_tight_bbox_and_ink_tiers(tier: str) -> None:
    resolved = unicode_text.resolve_handwriting_font("Allegro", tier=tier, seed=5, strict_open_fonts=True)
    assert resolved is not None

    mask, adv, bbox = unicode_text.render_handwritten_word_mask(
        "Allegro",
        resolved["font_path"],
        28.0,
        tier=tier,
        seed=5,
        slant_deg=8.0,
        fallback_font_path=resolved["fallback_map"],
    )
    assert mask.ndim == 2
    assert mask.dtype == np.float32
    assert float(mask.min()) >= 0.0
    assert float(mask.max()) <= 1.0
    assert adv > 20.0

    ink_pixels = int((mask > 0.05).sum())
    assert ink_pixels > 40, f"tier={tier}: expected substantial ink, got {ink_pixels}"

    x0, y0, x1, y1 = bbox
    h, w = mask.shape
    assert 0.0 <= x0 < x1 <= float(w)
    assert 0.0 <= y0 < y1 <= float(h)

    ix0, iy0, ix1, iy1 = int(x0), int(y0), int(x1), int(y1)
    # Exact tight bbox: nonzero ink touches all 4 boundaries, zero ink strictly outside
    assert float(mask[iy0, ix0:ix1].max()) > 0.0
    assert float(mask[iy1 - 1, ix0:ix1].max()) > 0.0
    assert float(mask[iy0:iy1, ix0].max()) > 0.0
    assert float(mask[iy0:iy1, ix1 - 1].max()) > 0.0
    if iy0 > 0:
        assert float(mask[:iy0, :].max()) == 0.0
    if iy1 < h:
        assert float(mask[iy1:, :].max()) == 0.0
    if ix0 > 0:
        assert float(mask[:, :ix0].max()) == 0.0
    if ix1 < w:
        assert float(mask[:, ix1:].max()) == 0.0


def test_render_handwritten_word_mask_legible_vs_scrawled_variance() -> None:
    resolved = unicode_text.resolve_handwriting_font(
        "Allegro ma non troppo", tier="legible", seed=17, strict_open_fonts=True
    )
    assert resolved is not None
    fp = resolved["font_path"]

    m_leg, adv_leg, bb_leg = unicode_text.render_handwritten_word_mask(
        "Allegro ma non troppo", fp, 30.0, tier="legible", seed=17, slant_deg=4.0
    )
    m_scr, adv_scr, bb_scr = unicode_text.render_handwritten_word_mask(
        "Allegro ma non troppo", fp, 30.0, tier="scrawled", seed=17, slant_deg=4.0
    )

    # Determinism check
    m_leg_2, adv_leg_2, bb_leg_2 = unicode_text.render_handwritten_word_mask(
        "Allegro ma non troppo", fp, 30.0, tier="legible", seed=17, slant_deg=4.0
    )
    np.testing.assert_array_equal(m_leg, m_leg_2)
    assert adv_leg == adv_leg_2
    assert bb_leg == bb_leg_2

    # Different seeds produce non-identical masks
    m_leg_other, _, _ = unicode_text.render_handwritten_word_mask(
        "Allegro ma non troppo", fp, 30.0, tier="legible", seed=99, slant_deg=4.0
    )
    assert m_leg.shape != m_leg_other.shape or float(np.abs(m_leg - m_leg_other).sum()) > 1.0

    # Scrawled should show stronger fast-stroke thinning/pressure dropout & visual divergence from legible
    ink_leg = m_leg[m_leg > 0.05]
    ink_scr = m_scr[m_scr > 0.05]
    assert ink_leg.size > 80 and ink_scr.size > 80
    # Normalized ink variation (CV = std/mean) is higher in scrawled due to pressure dropout + stroke thinning
    cv_leg = float(ink_leg.std()) / max(1e-4, float(ink_leg.mean()))
    cv_scr = float(ink_scr.std()) / max(1e-4, float(ink_scr.mean()))
    assert cv_scr > cv_leg * 1.02 or float(ink_scr.mean()) < float(ink_leg.mean()) * 0.92
    assert m_leg.shape != m_scr.shape or float(np.abs(m_leg - m_scr).sum()) > 5.0
    # Scrawled negative kerning bias vs legible positive kerning bias -> tighter or distinct advance
    assert adv_scr != adv_leg
    # Scrawled vertical bbox spread should be at least comparable or taller from stronger baseline jitter
    leg_h = bb_leg[3] - bb_leg[1]
    scr_h = bb_scr[3] - bb_scr[1]
    assert scr_h >= leg_h * 0.95


def test_real_100plus_handwriting_pack_loaded_with_manifest() -> None:
    all_hw = unicode_text.list_handwriting_fonts(strict_open_fonts=True)
    assert len(all_hw) >= 100, f"Expected 100+ handwriting fonts indexed, got {len(all_hw)}"
    for tier in ("legible", "cursive", "scrawled"):
        t_fonts = unicode_text.list_handwriting_fonts(tier=tier, strict_open_fonts=True)
        assert len(t_fonts) >= 20, f"Expected >= 20 fonts in tier={tier!r}, got {len(t_fonts)}"


@pytest.mark.parametrize("lang,sample", EUROPEAN_AND_CHORD_SAMPLES)
def test_render_handwritten_word_mask_zero_tofu_end_to_end(lang: str, sample: str) -> None:
    res = unicode_text.resolve_handwriting_font(
        sample, tier="cursive", role="chord" if lang == "chords" else "prose", seed=21, strict_open_fonts=True
    )
    assert res is not None
    mask, adv, bbox = unicode_text.render_handwritten_word_mask(
        sample,
        res["font_path"],
        26.0,
        tier="cursive",
        seed=21,
        slant_deg=6.0,
        fallback_font_path=res["fallback_map"],
    )
    assert adv > 20.0
    assert int((mask > 0.05).sum()) > 40, f"{lang}: missing visible ink"
    assert bbox[2] > bbox[0] and bbox[3] > bbox[1]


def test_render_handwritten_word_mask_chord_symbol_vector_fallback_without_music_fonts(tmp_path: Path) -> None:
    bundled_ofl = Path(renderer.__file__).resolve().parent / "fonts_ofl"
    # Force an isolated directory with only Caveat (which lacks Δ, ♭, ♯, ♮) & no music font pack
    iso_dir = tmp_path / "only_caveat"
    iso_dir.mkdir()
    shutil.copy2(bundled_ofl / "Caveat-Regular.ttf", iso_dir / "Caveat-Regular.ttf")

    with mock.patch.dict(
        os.environ,
        {
            "HWSIM_OPEN_FONTS_DIR": str(iso_dir),
            unicode_text.DEFAULT_OFL_MUSIC_FONTS_ENV: str(tmp_path / "empty_music"),
        },
    ):
        unicode_text._HANDWRITING_REGISTRY_CACHE.clear()
        mask, adv, bbox = unicode_text.render_handwritten_word_mask(
            "CΔ7 B♭ B♯ B♮",
            iso_dir / "Caveat-Regular.ttf",
            28.0,
            tier="cursive",
            seed=42,
        )
        assert adv > 40.0
        assert int((mask > 0.05).sum()) > 60
        assert bbox[2] > bbox[0] and bbox[3] > bbox[1]

    unicode_text._HANDWRITING_REGISTRY_CACHE.clear()
