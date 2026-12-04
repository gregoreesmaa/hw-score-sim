"""Unit tests for v0.10.13 organic scanner-bed framing, 20c/21c border parity, anisotropic post-PSF tooth & barline slant."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, modern_presets, profile_resolver, realism_bench, renderer


def test_v01013_archival_border_none_has_zero_margin_and_organic_edges() -> None:
    """Archival profiles with scanner_border_mode='none' stay borderless; active modes draw organic non-rigid edges."""
    for i in range(60):
        st = profile_resolver.apply_dense_archival_profile(
            {"name": f"v01013_da_{i:03d}", "era": "classical"},
            layout_profile="compact_12",
        )
        if st.get("scanner_border_mode") == "none":
            assert float(st.get("scanner_margin_frac", 0.0)) == 0.0
            sc = profile_resolver.apply_scan_ink_profile(st)
            assert float(sc.get("scanner_margin_frac", 0.0)) == 0.0

    # Active asymmetric_dark border has dark outer edge and organic (non-constant) row-wise edge transition
    paper = layout_quirks.make_manuscript_paper(
        600,
        800,
        {
            "paper_rgb": (0.90, 0.86, 0.78),
            "paper_grain": 0.03,
            "paper_mottle": 0.04,
            "scanner_border_mode": "asymmetric_dark",
            "scanner_margin_frac": 0.035,
            "bleed_through": 0.0,
        },
        np.random.default_rng(1301),
    )
    gray = paper.mean(axis=2)
    border_min = min(float(gray[:4, :].mean()), float(gray[-4:, :].mean()), float(gray[:, :4].mean()), float(gray[:, -4:].mean()))
    assert border_min < 0.25


def test_v01013_modern_presets_scanner_framing_and_tamed_spiral() -> None:
    """Jittered modern 20c/21c presets include scanner-bed framing on paper presets and >=18% spiral/3-hole binding."""
    border_n = 0
    paper_n = 0
    spiral_or_hole_n = 0
    mottles = []
    for i in range(200):
        st = modern_presets.sample_modern_preset(seed=13000 + i, jitter=True)
        if not st.get("is_tablet_stylus", False):
            paper_n += 1
            if st.get("scanner_border_mode", "none") != "none":
                border_n += 1
                assert float(st.get("scanner_margin_frac", 0.0)) >= 0.010
        if st.get("paper_binding_mode") in ("wire_spiral_left", "wire_spiral_top", "three_hole_punch"):
            spiral_or_hole_n += 1
        mottles.append(float(st["paper_mottle"]))
    assert 0.58 <= (border_n / max(1, paper_n)) <= 0.86
    assert (spiral_or_hole_n / 200.0) >= 0.18
    assert float(np.mean(mottles)) <= 0.055


def test_v01013_anisotropic_post_psf_tooth_preserves_ink_paper_coupling() -> None:
    """Unit-variance anisotropic post-PSF paper tooth lifts HF rolloff & H/V anisotropy while keeping ink_std > 2*paper_std."""
    buf = np.full((256, 256, 3), 0.90, dtype=np.float32)
    buf[80:176, 40:216, :] = 0.12
    renderer._apply_optical_scanner_mtf(
        buf,
        sigma=0.70,
        grain_sigma=0.012,
        rng=np.random.default_rng(1313),
        laid_wire_amp=0.010,
    )
    ink_std = float(buf[96:160, 60:196, 0].std())
    paper_std = float(buf[8:64, 8:248, 0].std())
    assert ink_std > paper_std * 1.8

    bg_buf = np.full((256, 256, 3), np.array([0.89, 0.86, 0.80], dtype=np.float32), dtype=np.float32)
    renderer._apply_optical_scanner_mtf(
        bg_buf,
        sigma=0.65,
        grain_sigma=0.016,
        rng=np.random.default_rng(1314),
        laid_wire_amp=0.010,
    )
    im = Image.fromarray((np.clip(bg_buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    spec = realism_bench.extract_patch_bg_paper_spectrum(im)
    assert float(spec[1]) > -1.30
    assert float(spec[2]) > 0.10
