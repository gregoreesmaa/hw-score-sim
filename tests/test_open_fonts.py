"""Tests for bundled SIL OFL 1.1 handwriting fonts and strict_open_fonts mode."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest

from hw_score_sim import renderer, unicode_text


EXPECTED_OFL_TTFS = {
    "Caveat-Regular.ttf",
    "DancingScript-Regular.ttf",
    "IndieFlower-Regular.ttf",
    "Kalam-Regular.ttf",
    "PatrickHand-Regular.ttf",
    "ReenieBeanie-Regular.ttf",
    "MarckScript-Regular.ttf",
    "Neucha-Regular.ttf",
    "GFSDidot-Regular.ttf",
    "GentiumPlus-Regular.ttf",
    "ZenKurenaido-Regular.ttf",
    "MaShanZheng-Regular.ttf",
    "NanumPenScript-Regular.ttf",
    "AmaticSC-Regular.ttf",
    "DavidLibre-Regular.ttf",
    "ArefRuqaa-Regular.ttf",
    "Amiri-Regular.ttf",
}


def test_bundled_ofl_fonts_and_license_present() -> None:
    fonts_dir = Path(renderer.__file__).resolve().parent / "fonts_ofl"
    assert fonts_dir.is_dir(), f"Missing bundled fonts_ofl dir: {fonts_dir}"
    present = {p.name for p in fonts_dir.glob("*.ttf")}
    assert EXPECTED_OFL_TTFS.issubset(present), f"Missing TTFs: {EXPECTED_OFL_TTFS - present}"
    ofl_txt = fonts_dir / "OFL-1.1.txt"
    assert ofl_txt.is_file(), "Missing OFL-1.1.txt"
    text = ofl_txt.read_text(encoding="utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1" in text


@pytest.mark.parametrize(
    "script_mode,italic,expected_basename",
    [
        ("cursive_kurrent", False, "dancingscript-regular.ttf"),
        ("cursive_kurrent", True, "dancingscript-regular.ttf"),
        ("modern_mixed", False, "caveat-regular.ttf"),
        ("modern_mixed", True, "dancingscript-regular.ttf"),
        ("all_caps_copyist", False, "patrickhand-regular.ttf"),
    ],
)
def test_latin_handwritten_prefers_bundled_ofl_fonts(
    script_mode: str,
    italic: bool,
    expected_basename: str,
) -> None:
    res = renderer._resolve_latin_handwritten_font("Allegro", script_mode, italic=italic)
    assert res is not None
    font_path, font_idx = res
    assert font_idx == 0
    assert Path(font_path).name.lower() == expected_basename
    assert unicode_text.is_open_font_path(font_path)


def test_cyrillic_and_greek_prefer_bundled_ofl_fonts() -> None:
    cyr = unicode_text.resolve_font_for_char("Ж", "cyrillic")
    assert cyr is not None
    assert Path(cyr[0]).name.lower() == "caveat-regular.ttf"
    assert unicode_text.is_open_font_path(cyr[0])

    grk = unicode_text.resolve_font_for_char("Ω", "greek")
    assert grk is not None
    assert Path(grk[0]).name.lower() in (
        "gfsdidot-regular.ttf",
        "gentiumplus-regular.ttf",
        "patrickhand-regular.ttf",
        "reeniebeanie-regular.ttf",
    )
    assert unicode_text.is_open_font_path(grk[0])


def test_strict_open_fonts_refuses_proprietary_windows_fonts() -> None:
    fake_proprietary_index = {
        "segoesc.ttf": r"C:\Windows\Fonts\segoesc.ttf",
        "segoepr.ttf": r"C:\Windows\Fonts\segoepr.ttf",
        "gabriola.ttf": r"C:\Windows\Fonts\gabriola.ttf",
        "segoeui.ttf": r"C:\Windows\Fonts\segoeui.ttf",
    }
    assert not unicode_text.is_open_font_path(r"C:\Windows\Fonts\segoesc.ttf")
    assert not unicode_text.is_open_font_path(r"C:\Windows\Fonts\segoeui.ttf")

    with mock.patch.object(
        unicode_text, "_get_font_file_index", return_value=fake_proprietary_index
    ):
        assert (
            renderer._resolve_latin_handwritten_font(
                "Allegro", "modern_mixed", strict_open_fonts=True
            )
            is None
        )
        assert (
            unicode_text.resolve_font_for_char(
                "Ж", "cyrillic", strict_open_fonts=True
            )
            is None
        )
        with mock.patch.dict(os.environ, {"HWSIM_STRICT_OPEN_FONTS": "1"}):
            assert unicode_text.is_strict_open_fonts()
            assert (
                renderer._resolve_latin_handwritten_font("Allegro", "cursive_kurrent")
                is None
            )
            assert unicode_text.resolve_font_for_char("Ж", "cyrillic") is None


@pytest.mark.parametrize(
    "script,sample_text",
    [
        ("cyrillic", "АллегроЧайковскийпесняЖ"),
        ("greek", "ΑλλέγκροΜουσικήΤραγούδι"),
        ("cjk_jp", "あいうえおアイウエオ音楽歌曲"),
        ("cjk_zh", "音乐歌曲春夏秋冬明月"),
        ("cjk_kr", "음악노래사랑마음피아노"),
        ("hebrew", "שיראהבהמוזיקהשלום"),
        ("arabic", "موسيقىأغنيةحبسلام"),
    ],
)
def test_multilingual_scripts_zero_tofu_under_strict_open_fonts(
    script: str,
    sample_text: str,
) -> None:
    """Every non-Latin script resolves 100% from bundled SIL-OFL-1.1 fonts with 0 tofu."""
    fonts_dir = (Path(renderer.__file__).resolve().parent / "fonts_ofl").resolve()
    for ch in sample_text:
        res = unicode_text.resolve_font_for_char(ch, script, strict_open_fonts=True)
        assert res is not None, f"Tofu fallback for script={script!r} char={ch!r} (U+{ord(ch):04X})"
        font_path, _ = res
        assert unicode_text.is_open_font_path(font_path)
        assert Path(font_path).resolve().is_relative_to(fonts_dir), (
            f"Expected bundled fonts_ofl font for {script!r} {ch!r}, got {font_path}"
        )

