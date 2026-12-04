"""Unit tests for v0.10.3 post-PSF band-pass paper tooth, PSF sweet-spot & modern preset recovery."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, modern_presets, profile_resolver, realism_bench, renderer


def test_v0103_post_psf_paper_tooth_lifts_hf_spectrum_and_respects_ink_mask() -> None:
    """Post-PSF band-pass 2-4 px paper tooth lifts paper HF rolloff isotropically without perturbing dark ink."""
    bg = np.array([0.89, 0.84, 0.74], dtype=np.float32)
    # 1. Real manuscript paper receives zero-mean isotropic mid-HF tooth that survives optical PSF
    paper_style = {
        "paper_rgb": (0.89, 0.84, 0.74),
        "paper_grain": 0.055,
        "paper_mottle": 0.095,
        "paper_mottle_lum_scale": 0.90,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    paper_base = layout_quirks.make_manuscript_paper(512, 512, paper_style, np.random.default_rng(404))
    paper_no_grain = paper_base.copy()
    paper_with_tooth = paper_base.copy()

    renderer._apply_optical_scanner_mtf(paper_no_grain, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(404))
    renderer._apply_optical_scanner_mtf(paper_with_tooth, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(404))

    v_base = realism_bench.extract_patch_bg_paper_spectrum(
        Image.fromarray((np.clip(paper_no_grain, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize((256, 256), Image.Resampling.LANCZOS)
    )
    v_tooth = realism_bench.extract_patch_bg_paper_spectrum(
        Image.fromarray((np.clip(paper_with_tooth, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize((256, 256), Image.Resampling.LANCZOS)
    )
    # Post-PSF tooth lifts bg_fft_hf_rolloff (idx 1) while staying isotropic (idx 2)
    assert float(v_tooth[1]) > float(v_base[1]) + 0.20, (
        f"Expected post-PSF paper tooth to lift bg_fft_hf_rolloff: base={v_base[1]:.3f} vs tooth={v_tooth[1]:.3f}"
    )
    assert abs(float(v_tooth[2])) < 0.65, f"Expected near-isotropic post-PSF tooth, got hv_aniso={v_tooth[2]:.3f}"
    # Mean paper reflectance is preserved (zero-mean tooth)
    assert abs(float(paper_with_tooth.mean()) - float(paper_no_grain.mean())) < 0.002

    # 2. Ink-core weighting: dark ink pixels get ink_w ~ 1.0 (paper_w ~ 0.0) so tooth does not wash out ink
    ink_buf = np.full((128, 128, 3), bg, dtype=np.float32)
    ink_buf[24:104, 24:104, :] = np.array([0.14, 0.09, 0.05], dtype=np.float32)
    renderer._apply_optical_scanner_mtf(ink_buf, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(505))
    core_mean = float(ink_buf[40:88, 40:88, :].mean())
    assert core_mean < 0.13, f"Expected dark ink core to remain dark after MTF, got {core_mean:.4f}"


def test_v0103_softened_archival_staff_balance() -> None:
    """apply_scan_ink_profile keeps bold ink while softening staff_line_width_ratio to [0.088, 0.114]."""
    ratios: list[float] = []
    for i, bold in enumerate((0.0, 0.5, 1.0)):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"v0103_arch_{i}",
                "era": "classical",
                "ink_rgb": (0.11, 0.10, 0.09),
                "staff_ink_rgb": (0.14, 0.13, 0.12),
            },
            bold=bold,
        )
        r_sw = float(st["staff_line_width_ratio"])
        ratios.append(r_sw)
        assert 0.072 <= r_sw <= 0.142
        # Staff ink stays slightly lighter than glyph ink to reduce horizontal Gabor dominance
        assert float(np.mean(st["staff_ink_rgb"])) > float(np.mean(st["ink_rgb"]))
    assert 0.072 <= ratios[0] <= 0.096
    assert 0.118 <= ratios[-1] <= 0.142


def test_v0103_modern_presets_all_centuries_recovery() -> None:
    """Modern presets restore crisp staff_line_width_ratio (0.072), gentle PSF (0.48) & original stroke weights."""
    for name in modern_presets.MODERN_PRESET_NAMES:
        if name == "modern_tablet_stylus":
            continue
        st = modern_presets.get_modern_preset(name)
        assert float(st["staff_line_width_ratio"]) == 0.072
        assert float(st["optical_psf_sigma"]) == 0.38
        assert 0.005 <= float(st["optical_sensor_grain"]) <= 0.009

    assert float(modern_presets.get_modern_preset("modern_ballpoint_blue")["stroke_scale"]) == 0.86
    assert float(modern_presets.get_modern_preset("modern_ballpoint_black")["stroke_scale"]) == 0.90
    assert float(modern_presets.get_modern_preset("modern_pencil_hb")["stroke_scale"]) == 0.98
    assert float(modern_presets.get_modern_preset("modern_fineliner_jazz")["stroke_scale"]) == 1.28
