"""Unit tests for handwriting legibility-tier & real-metadata style knobs."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from hw_score_sim import modern_presets as mp
from hw_score_sim import profile_resolver as pr
from hw_score_sim import styles
from hw_score_sim.catalog import list_historical_styles

_JAZZ_STUDIO_COPYIST_STYLES = (
    "real_book_1970s_felt_tip",
    "hollywood_ozalid_vellum",
    "broadway_pit_copyist_chisel",
    "big_band_arranger_pencil",
    "nashville_session_sharpie",
)


def test_default_text_style_knobs_present_and_valid() -> None:
    expected = {
        "text_legibility_tier": "auto",
        "render_score_metadata": True,
        "lyrics_font_tier": "auto",
        "header_font_tier": "auto",
        "chord_font_tier": "auto",
        "preserve_lyric_case": True,
    }
    assert styles.TEXT_LEGIBILITY_TIERS == ("auto", "legible", "cursive", "scrawled")
    assert styles.SAMPLED_TEXT_LEGIBILITY_TIERS == ("legible", "cursive", "scrawled")

    # Built-in & pack styles in SCRIBE_STYLES
    for name in ("baroque_quill_neat", "beethoven_hurried_autograph", "modern_jazz_lead_sheet", *_JAZZ_STUDIO_COPYIST_STYLES):
        st = styles.get_style(name)
        for k, v in expected.items():
            assert st[k] == v, f"{name}.{k} expected {v!r}, got {st.get(k)!r}"

    # Raw dict passed to get_style() receives backwards-compatible defaults without mutating input
    raw = {"name": "custom_partial", "era": "classical"}
    copied = styles.get_style(raw)
    for k, v in expected.items():
        assert copied[k] == v
        assert k not in raw

    # Modern presets + jazz_leadsheet
    for pname in (*mp.MODERN_PRESET_NAMES, "jazz_leadsheet"):
        pst = mp.get_modern_preset(pname, jitter=False)
        for k, v in expected.items():
            assert pst[k] == v, f"{pname}.{k} expected {v!r}, got {pst.get(k)!r}"

    # Validation accepts all tiers and rejects invalid values
    base = styles.get_style("baroque_quill_neat")
    for tier in styles.TEXT_LEGIBILITY_TIERS:
        v_st = styles.validate_style(
            dict(
                base,
                text_legibility_tier=tier,
                lyrics_font_tier=tier,
                header_font_tier=tier,
                chord_font_tier=tier,
                render_score_metadata=False,
                preserve_lyric_case=False,
            ),
            name="valid_tiers",
        )
        assert v_st["text_legibility_tier"] == tier
        assert v_st["render_score_metadata"] is False
        assert v_st["preserve_lyric_case"] is False

    for bad_key in ("text_legibility_tier", "lyrics_font_tier", "header_font_tier", "chord_font_tier"):
        with pytest.raises(ValueError):
            styles.validate_style(dict(base, **{bad_key: "illegible_garbage"}), name="bad_tier")


def test_deterministic_seeded_legibility_sampling_historical_vs_modern() -> None:
    # 1. Historical / archival 18c-19c distribution: ~20% legible, ~45% cursive, ~35% scrawled
    hist_base = styles.get_style("beethoven_hurried_autograph")
    hist_a = styles.sample_random_scribe(np.random.default_rng(1234), base_style=hist_base)
    hist_b = styles.sample_random_scribe(np.random.default_rng(1234), base_style=hist_base)
    assert hist_a["text_legibility_tier"] == hist_b["text_legibility_tier"]

    hist_counts: Counter[str] = Counter()
    for i in range(400):
        s = styles.sample_random_scribe(np.random.default_rng(10000 + i), base_style=hist_base)
        t = s["text_legibility_tier"]
        assert t in styles.SAMPLED_TEXT_LEGIBILITY_TIERS
        hist_counts[t] += 1

    assert set(hist_counts.keys()) == {"legible", "cursive", "scrawled"}
    assert 0.12 <= hist_counts["legible"] / 400.0 <= 0.28
    assert 0.35 <= hist_counts["cursive"] / 400.0 <= 0.55
    assert 0.25 <= hist_counts["scrawled"] / 400.0 <= 0.45

    # Also verify profile_resolver across all historical styles covers all 3 tiers deterministically
    res_hist_tiers = {
        pr.resolve_page_and_expressive_profile(styles.get_style(n))["text_legibility_tier"]
        for n in list_historical_styles()
    }
    assert res_hist_tiers == {"legible", "cursive", "scrawled"}

    # 2. 20c-21c modern / jazz / lead-sheet / tablet distribution: ~50% legible, ~30% cursive, ~20% scrawled
    for preset_name in ("modern_pencil_hb", "modern_fineliner_jazz", "modern_tablet_stylus", "jazz_leadsheet"):
        p1 = mp.get_modern_preset(preset_name, seed=777, jitter=True)
        p2 = mp.get_modern_preset(preset_name, seed=777, jitter=True)
        assert p1["text_legibility_tier"] == p2["text_legibility_tier"]
        seen = {
            mp.get_modern_preset(preset_name, seed=200 + i, jitter=True)["text_legibility_tier"]
            for i in range(60)
        }
        assert seen == {"legible", "cursive", "scrawled"}, f"{preset_name} missing tier(s): {seen}"

    mod_counts: Counter[str] = Counter()
    for i in range(400):
        ms = mp.sample_modern_preset(seed=20000 + i, jitter=True)
        t = ms["text_legibility_tier"]
        assert t in styles.SAMPLED_TEXT_LEGIBILITY_TIERS
        mod_counts[t] += 1

    assert set(mod_counts.keys()) == {"legible", "cursive", "scrawled"}
    assert 0.42 <= mod_counts["legible"] / 400.0 <= 0.58
    assert 0.22 <= mod_counts["cursive"] / 400.0 <= 0.38
    assert 0.13 <= mod_counts["scrawled"] / 400.0 <= 0.28


def test_render_score_metadata_and_overrides_survive_sanitization() -> None:
    base = styles.get_style("beethoven_hurried_autograph")
    assert base["render_score_metadata"] is True

    # Survives sanitize_historical_clean_style
    hc = pr.sanitize_historical_clean_style(base)
    assert hc["render_score_metadata"] is True
    assert hc["preserve_lyric_case"] is True
    assert hc["text_legibility_tier"] in styles.SAMPLED_TEXT_LEGIBILITY_TIERS

    # Survives apply_historical_era_profile
    he = pr.apply_historical_era_profile(base)
    assert he["render_score_metadata"] is True
    assert he["text_legibility_tier"] in styles.SAMPLED_TEXT_LEGIBILITY_TIERS

    # Survives apply_dense_landscape_profile even though page_furniture_mode == "none"
    dl = pr.apply_dense_landscape_profile(base)
    assert dl["page_furniture_mode"] == "none"
    assert dl["render_score_metadata"] is True
    assert dl["text_legibility_tier"] in styles.SAMPLED_TEXT_LEGIBILITY_TIERS

    # Survives apply_dense_archival_profile
    da = pr.apply_dense_archival_profile(base)
    assert da["render_score_metadata"] is True
    assert da["text_legibility_tier"] in styles.SAMPLED_TEXT_LEGIBILITY_TIERS

    # Survives resolve_page_and_expressive_profile with historical_clean=True and dense_landscape=True
    res = pr.resolve_page_and_expressive_profile(base, historical_clean=True, dense_landscape=True)
    assert res["page_furniture_mode"] == "none"
    assert res["render_score_metadata"] is True
    assert res["text_legibility_tier"] in styles.SAMPLED_TEXT_LEGIBILITY_TIERS

    # Explicit overrides are preserved verbatim
    custom = dict(
        base,
        text_legibility_tier="scrawled",
        render_score_metadata=False,
        preserve_lyric_case=False,
        lyrics_font_tier="legible",
        header_font_tier="cursive",
        chord_font_tier="scrawled",
    )
    res_custom = pr.resolve_page_and_expressive_profile(custom, historical_clean=True, dense_landscape=True)
    assert res_custom["text_legibility_tier"] == "scrawled"
    assert res_custom["render_score_metadata"] is False
    assert res_custom["preserve_lyric_case"] is False
    assert res_custom["lyrics_font_tier"] == "legible"
    assert res_custom["header_font_tier"] == "cursive"
    assert res_custom["chord_font_tier"] == "scrawled"

    # Explicit text_legibility_tier preserved through sample_random_scribe
    sampled_explicit = styles.sample_random_scribe(np.random.default_rng(5), base_style=custom)
    assert sampled_explicit["text_legibility_tier"] == "scrawled"
    assert sampled_explicit["render_score_metadata"] is False
    assert sampled_explicit["preserve_lyric_case"] is False


def test_jazz_studio_copyist_and_jazz_presets_set_chord_font_style() -> None:
    for jname in (*_JAZZ_STUDIO_COPYIST_STYLES, "modern_jazz_lead_sheet"):
        st = styles.get_style(jname)
        assert st["chord_font_style"] == "jazz", f"{jname} should default chord_font_style='jazz'"
        res = pr.resolve_page_and_expressive_profile(st)
        assert res["chord_font_style"] == "jazz"

    # modern_fineliner_jazz & jazz_leadsheet
    for pname in ("modern_fineliner_jazz", "jazz_leadsheet"):
        pst = mp.get_modern_preset(pname, jitter=False)
        assert pst["chord_font_style"] == "jazz"
        pst_j = mp.get_modern_preset(pname, seed=42, jitter=True)
        assert pst_j["chord_font_style"] == "jazz"
        res_p = pr.resolve_page_and_expressive_profile(pst_j)
        assert res_p["chord_font_style"] == "jazz"

    # Historical sanitization strips jazz chord_font_style back to 'none'
    hist_cleaned = pr.sanitize_historical_clean_style(styles.get_style("real_book_1970s_felt_tip"))
    assert hist_cleaned["chord_font_style"] == "none"
