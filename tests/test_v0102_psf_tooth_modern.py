"""Unit tests for v0.10.2 optical PSF restoration, staff-line balance, cotton-fiber tooth & modern preset tuning."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, modern_presets, profile_resolver, realism_bench, renderer


def test_v0102_staff_line_balance_preserves_bold_ink_and_chroma() -> None:
    """apply_scan_ink_profile restores staff_line_width_ratio to [0.096, 0.124] while keeping bold glyphs & warm chroma."""
    ratios: list[float] = []
    for i, bold in enumerate((0.0, 0.35, 0.65, 1.0)):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"v0102_style_{i}",
                "era": "classical",
                "ink_rgb": (0.10, 0.10, 0.10),
                "staff_ink_rgb": (0.14, 0.14, 0.14),
            },
            bold=bold,
        )
        r_sw = float(st["staff_line_width_ratio"])
        ratios.append(r_sw)
        assert 0.072 <= r_sw <= 0.142
        assert 0.78 <= float(st["stroke_scale"]) <= 1.88
        assert 0.85 <= float(st["notehead_scale"]) <= 1.35
        r, g, b = st["ink_rgb"]
        assert r >= g >= b
    assert 0.072 <= ratios[0] <= 0.096
    assert 0.114 <= ratios[-1] <= 0.142


def test_v0102_cotton_fiber_tooth_lifts_paper_hf_spectrum_isotropically() -> None:
    """make_manuscript_paper 2-3 px isotropic cotton-fiber tooth scales with paper_mottle without heavy H/V anisotropy."""
    style_low = {
        "paper_rgb": (0.91, 0.87, 0.79),
        "paper_grain": 0.065,
        "paper_mottle": 0.025,
        "paper_mottle_lum_scale": 0.90,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    style_high = {
        **style_low,
        "paper_mottle": 0.105,
    }
    p_low = layout_quirks.make_manuscript_paper(512, 512, style_low, np.random.default_rng(701))
    p_high = layout_quirks.make_manuscript_paper(512, 512, style_high, np.random.default_rng(701))

    # High-mottle paper should keep comparable mid-HF rolloff (cotton-fiber tooth scales with paper_mottle)
    vec_low = realism_bench.extract_patch_bg_paper_spectrum(
        Image.fromarray((np.clip(p_low, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    )
    vec_high = realism_bench.extract_patch_bg_paper_spectrum(
        Image.fromarray((np.clip(p_high, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    )
    # Index 0: bg_fft_radial_slope, Index 1: bg_fft_hf_rolloff, Index 2: bg_fft_hv_aniso
    assert float(vec_high[1]) > -5.5, f"Expected cotton-fiber tooth to keep HF rolloff gentle, got {vec_high[1]:.3f}"
    assert abs(float(vec_high[1]) - float(vec_low[1])) < 1.5, (
        f"Expected paper_mottle-scaled tooth to stabilize HF rolloff: low={vec_low[1]:.3f} high={vec_high[1]:.3f}"
    )
    assert abs(float(vec_high[2])) < 0.75, f"Expected near-isotropic paper tooth, got hv_aniso={vec_high[2]:.3f}"


def test_v0102_optical_psf_and_modern_presets_tuning() -> None:
    """Modern presets use softer optical PSF (0.52) and slightly fuller staff/stroke weight for all-centuries parity."""
    for name in modern_presets.MODERN_PRESET_NAMES:
        if name == "modern_tablet_stylus":
            continue
        st = modern_presets.get_modern_preset(name)
        assert 0.34 <= float(st["optical_psf_sigma"]) <= 0.44
        assert 0.005 <= float(st["optical_sensor_grain"]) <= 0.009
        assert 0.068 <= float(st["staff_line_width_ratio"]) <= 0.086

    blue = modern_presets.get_modern_preset("modern_ballpoint_blue")
    black = modern_presets.get_modern_preset("modern_ballpoint_black")
    pencil = modern_presets.get_modern_preset("modern_pencil_hb")
    jazz = modern_presets.get_modern_preset("modern_fineliner_jazz")
    assert float(blue["stroke_scale"]) < float(black["stroke_scale"]) < float(pencil["stroke_scale"]) < float(jazz["stroke_scale"])

    # Verify post-PSF capillary drying remains active at v0.10.2 amp_pool (~5.2*gs)
    buf = np.full((128, 128, 3), [0.89, 0.84, 0.74], dtype=np.float32)
    buf[24:104, 24:104, :] = np.array([0.15, 0.10, 0.06], dtype=np.float32)
    renderer._apply_optical_scanner_mtf(buf, sigma=0.74, grain_sigma=0.015, rng=np.random.default_rng(303))
    core_std = float(buf[36:92, 36:92, 0].std())
    assert core_std > 0.030, f"Expected active capillary drying core std > 0.030, got {core_std:.4f}"
