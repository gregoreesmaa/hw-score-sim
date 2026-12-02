"""Unit tests for v0.10.8 softened archival ink luminance floor, unclipped b4 pooling, PSF [0.64, 0.78] & +25% laid-wire."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, profile_resolver, realism_bench, renderer


def test_v0108_softened_archival_ink_floor_prevents_zero_clipping() -> None:
    """Archival scan_ink_profile lifts warm_r/g/b floor so ink cores stay well above 0.0 for unclipped pooling."""
    lums: list[float] = []
    min_b: list[float] = []
    for i in range(40):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"v0108_style_{i:02d}",
                "era": "classical",
                "ink_rgb": (0.05, 0.05, 0.05),
                "staff_ink_rgb": (0.10, 0.10, 0.10),
            },
            bold=0.70,
        )
        r, g, b = st["ink_rgb"]
        assert r > g > b, f"Expected warm iron-gall R>G>B, got {(r, g, b)}"
        assert b >= 0.04, f"Expected softened blue floor >= 0.04 to prevent pooling clipping, got {b:.4f}"
        lums.append(0.299 * r + 0.587 * g + 0.114 * b)
        min_b.append(b)
    assert 0.115 <= float(np.mean(lums)) <= 0.165, f"Expected softened archival mean lum in [0.115, 0.165], got {np.mean(lums):.4f}"
    assert float(np.min(min_b)) >= 0.04


def test_v0108_unclipped_b4_capillary_pooling_raises_s2_var_without_zero_floor_bias() -> None:
    """Softened archival ink core + boosted b4 pooling preserves zero-mean and raises ink_pool_s2_var cleanly."""
    bg = np.array([0.90, 0.85, 0.76], dtype=np.float32)
    ink = np.array([0.19, 0.14, 0.075], dtype=np.float32)

    buf_flat = np.broadcast_to(bg, (512, 512, 3)).copy()
    buf_flat[128:384, 128:384, :] = ink
    buf_pool = buf_flat.copy()
    before_mean = float(buf_pool[160:352, 160:352].mean())

    renderer._apply_optical_scanner_mtf(buf_flat, sigma=0.71, grain_sigma=0.0, rng=np.random.default_rng(108))
    renderer._apply_optical_scanner_mtf(buf_pool, sigma=0.71, grain_sigma=0.015, rng=np.random.default_rng(108))

    core = buf_pool[160:352, 160:352]
    after_mean = float(core.mean())
    clipped_frac = float((core <= 1e-4).mean())
    assert clipped_frac < 0.08, f"Expected <8% zero-clipped pixels in softened archival ink core, got {clipped_frac:.4f}"
    assert abs(after_mean - before_mean) < 0.012, f"Expected zero-mean pooling, drift={after_mean - before_mean:+.4f}"

    def _s2_var(buf: np.ndarray) -> float:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (256, 256), Image.Resampling.LANCZOS
        )
        return float(realism_bench.extract_patch_stroke_physics(im)[0])

    s2_flat = _s2_var(buf_flat)
    s2_pool = _s2_var(buf_pool)
    assert s2_pool > s2_flat + 0.012, f"Expected strong unclipped 2px pooling lift: flat={s2_flat:.4f} -> pool={s2_pool:.4f}"


def test_v0108_laid_wire_boost_recenters_hv_aniso() -> None:
    """Archival laid-wire amplitude boost (0.0142 + 0.0038) increases bg_fft_hv_aniso above v0.10.7 level."""
    paper_style = {
        "paper_rgb": (0.90, 0.84, 0.73),
        "paper_grain": 0.068,
        "paper_mottle": 0.095,
        "paper_mottle_lum_scale": 0.90,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    base = layout_quirks.make_manuscript_paper(512, 512, paper_style, np.random.default_rng(108))
    b_old = base.copy()
    b_new = base.copy()

    renderer._apply_optical_scanner_mtf(b_old, sigma=0.71, grain_sigma=0.015, rng=np.random.default_rng(108), laid_wire_amp=0.0159)
    renderer._apply_optical_scanner_mtf(b_new, sigma=0.71, grain_sigma=0.015, rng=np.random.default_rng(108), laid_wire_amp=0.0180)

    def _hv(buf: np.ndarray) -> float:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (256, 256), Image.Resampling.LANCZOS
        )
        return float(realism_bench.extract_patch_bg_paper_spectrum(im)[2])

    hv_old = _hv(b_old)
    hv_new = _hv(b_new)
    assert hv_new > hv_old + 0.04, f"Expected laid_wire_amp boost to lift bg_fft_hv_aniso: old={hv_old:.3f} -> new={hv_new:.3f}"
