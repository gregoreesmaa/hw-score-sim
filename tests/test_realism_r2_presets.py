"""Unit and render-level tests for SimRealism-R2 (v0.10.19) preset calibrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import modern_presets, profile_resolver, render_score_handwritten
from hw_score_sim.styles import get_style

_TEST_MUSICXML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<score-partwise version="3.1">'
    '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
    '<part id="P1">'
    + "".join(
        f'<measure number="{m}">'
        + (
            "<attributes><divisions>2</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        + "".join(
            f"<note><pitch><step>{s}</step><octave>4</octave></pitch>"
            "<duration>1</duration><type>eighth</type></note>"
            for s in ("C", "D", "E", "F", "G", "A", "B", "C")
        )
        + "</measure>"
        for m in range(1, 21)
    )
    + "</part></score-partwise>"
)


def _rgb_to_lab(rgb: tuple[float, float, float] | np.ndarray) -> tuple[float, float, float]:
    c = np.asarray(rgb, dtype=np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x / 0.95047), _f(y / 1.0), _f(z / 1.08883)
    return (
        float(np.mean(116.0 * fy - 16.0)),
        float(np.mean(500.0 * (fx - fy))),
        float(np.mean(200.0 * (fy - fz))),
    )


def _lum(rgb: tuple[float, float, float]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def test_schubert_dense_lieder_and_sepia_aged_no_ghost_ink(tmp_path: Path) -> None:
    sch = get_style("schubert_dense_lieder")
    assert _lum(sch["ink_rgb"]) <= 0.16
    assert sch["stroke_scale"] >= 1.0
    assert sch["stroke_opacity"] >= 0.85
    assert sch["bleed_through"] <= 0.10

    # sepia_mode="aged" enforces strong archival ink density floor across styles
    for i in range(40):
        st = profile_resolver.apply_sepia_archival_profile(
            {"name": f"aged_{i}", "era": "romantic", "stroke_scale": 0.75, "stroke_opacity": 0.55},
            mode="aged",
        )
        assert _lum(st["ink_rgb"]) <= 0.21, f"aged_{i} ink too pale: {st['ink_rgb']}"
        assert st["stroke_opacity"] >= 0.83
        assert st["stroke_scale"] >= 0.96
        assert st["ink_dropout"] <= 0.08

    # End-to-end render of schubert_dense_lieder + sepia_mode="aged" has no ghost ink
    xml_path = tmp_path / "schubert.musicxml"
    xml_path.write_text(_TEST_MUSICXML, encoding="utf-8")
    out_png = tmp_path / "schubert_aged.png"
    render_score_handwritten(
        xml_path,
        "schubert_dense_lieder",
        out_png,
        seed=42,
        page_w=1100,
        page_h=1400,
        sepia_mode="aged",
    )
    arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    interior = arr[80:-80, 80:-80, :]
    gray = 0.299 * interior[:, :, 0] + 0.587 * interior[:, :, 1] + 0.114 * interior[:, :, 2]
    p50 = float(np.percentile(gray, 50))
    ink_px = gray[gray < p50 - 30.0]
    assert ink_px.size > 1000
    p5_ink = float(np.percentile(ink_px, 5))
    assert p5_ink <= 130.0, f"schubert_dense_lieder aged ghost ink: p5_ink={p5_ink:.1f}"
    assert p50 - p5_ink >= 110.0, f"schubert_dense_lieder aged low contrast: {p50 - p5_ink:.1f}"


def test_verso_bleed_alpha_trimmed_hist() -> None:
    n = 300
    he_zero, sc_zero = 0, 0
    he_alphas, sc_alphas = [], []
    for i in range(n):
        he = profile_resolver.apply_historical_era_profile({"name": f"r2_he_{i}", "era": "classical"})
        assert he["verso_bleed_strength"] == 0.0
        va = float(he.get("verso_bleed_alpha") or 0.0)
        if va == 0.0:
            he_zero += 1
        assert va <= 0.145, f"he verso_bleed_alpha too high: {va}"
        he_alphas.append(va)

        sc = profile_resolver.apply_scan_ink_profile({"name": f"r2_sc_{i}", "era": "classical"})
        assert sc["verso_bleed_strength"] == 0.0
        sva = float(sc.get("verso_bleed_alpha") or 0.0)
        if sva == 0.0:
            sc_zero += 1
        assert sva <= 0.145, f"sc verso_bleed_alpha too high: {sva}"
        sc_alphas.append(sva)

    assert he_zero / n >= 0.68, f"Expected >=68% clean in historical_era, got {he_zero / n:.2f}"
    assert sc_zero / n >= 0.68, f"Expected >=68% clean in scan_ink, got {sc_zero / n:.2f}"
    assert float(np.mean(he_alphas)) <= 0.025
    assert float(np.mean(sc_alphas)) <= 0.025


def test_modern_ballpoint_blue_soft_staves_and_warm_20c21c_paper(tmp_path: Path) -> None:
    # 1. All 5 modern presets (raw & jittered) have softened staff luminance >= 0.35 and staff_opacity in [0.65, 0.82]
    for name in modern_presets.MODERN_PRESET_NAMES:
        for jitter in (False, True):
            st = modern_presets.get_modern_preset(name, seed=42, jitter=jitter)
            s_lum = _lum(st["staff_ink_rgb"])
            assert 0.35 <= s_lum <= 0.56, f"{name} (jitter={jitter}) staff_lum={s_lum:.3f}"
            assert 0.65 <= st["staff_opacity"] <= 0.82
            assert st["optical_psf_sigma"] <= 0.58
            assert st["optical_capillary_bleed"] <= 0.12
            assert st["overlay_density"] == 0.0
            assert st["margin_annotations_prob"] == 0.0

    # 2. Modern 20c-21c sampled paper stock has healthy multi-modal bright-white + warm-cream spread
    a_vals, b_vals, eff_contrasts = [], [], []
    for i in range(200):
        st = modern_presets.sample_modern_preset(seed=2000 + i, jitter=True)
        if st.get("is_tablet_stylus", False):
            continue
        pL, pa, pb = _rgb_to_lab(st["paper_rgb"])
        op = float(st["stroke_opacity"])
        blended = tuple(op * st["ink_rgb"][c] + (1.0 - op) * st["paper_rgb"][c] for c in range(3))
        iL, _, _ = _rgb_to_lab(blended)
        a_vals.append(pa)
        b_vals.append(pb)
        eff_contrasts.append(pL - iL)

    assert 4.5 <= float(np.mean(b_vals)) <= 14.5, f"modern paper b*={np.mean(b_vals):.2f}"
    assert 0.4 <= float(np.mean(a_vals)) <= 2.4, f"modern paper a*={np.mean(a_vals):.2f}"
    assert float(np.std(b_vals)) >= 3.0, f"modern paper b* variance collapsed: {np.std(b_vals):.2f}"
    assert 40.0 <= float(np.mean(eff_contrasts)) <= 56.0, f"modern L* contrast={np.mean(eff_contrasts):.2f}"

    # 3. End-to-end render of modern_ballpoint_blue has softened staff_hp_min in [-58, -20]
    xml_path = tmp_path / "blue.musicxml"
    xml_path.write_text(_TEST_MUSICXML, encoding="utf-8")
    out_png = tmp_path / "mod_blue.png"
    modern_presets.render_modern_score(
        xml_path,
        "modern_ballpoint_blue",
        out_png,
        seed=42,
        page_w=1100,
        page_h=1400,
        jitter=True,
    )
    arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    interior = arr[80:-80, 80:-80, :]
    gray = 0.299 * interior[:, :, 0] + 0.587 * interior[:, :, 1] + 0.114 * interior[:, :, 2]
    row_m = gray.mean(axis=1)
    k = np.ones(25, dtype=np.float32) / 25.0
    row_sm = np.convolve(np.pad(row_m, 12, mode="edge"), k, mode="valid")
    staff_hp_min = float((row_m - row_sm).min())
    assert -58.0 <= staff_hp_min <= -20.0, f"modern_ballpoint_blue staff_hp_min={staff_hp_min:.1f} out of range"
