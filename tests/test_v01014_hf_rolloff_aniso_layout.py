"""Regression tests for v0.10.14 post-PSF HF rolloff, 2-tap scanline anisotropy, modern warmth & full-leaf blank ruling."""
from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import modern_presets, profile_resolver, realism_bench, renderer


def test_v01014_two_tap_post_psf_tooth_lifts_aniso_and_preserves_ink_coupling() -> None:
    """2-tap horizontal CCD scanline correlation lifts paper_grain_aniso (pdy > pdx) while keeping ink_std > 1.8*paper_std."""
    buf = np.full((384, 384, 3), 0.90, dtype=np.float32)
    buf[110:260, 60:324, :] = 0.14
    renderer._apply_optical_scanner_mtf(
        buf,
        sigma=0.68,
        grain_sigma=0.012,
        rng=np.random.default_rng(1414),
        laid_wire_amp=0.010,
    )
    ink_std = float(buf[130:240, 80:300, 0].std())
    paper_std = float(buf[8:90, 8:376, 0].std())
    assert ink_std > paper_std * 1.8, f"Expected ink_std > 1.8*paper_std, got {ink_std:.4f} vs {paper_std:.4f}"

    paper_patch = buf[8:100, 8:376, 0]
    p_dx = float(np.abs(paper_patch[:, 1:] - paper_patch[:, :-1]).mean())
    p_dy = float(np.abs(paper_patch[1:, :] - paper_patch[:-1, :]).mean())
    aniso = (p_dy - p_dx) / (p_dy + p_dx + 1e-6)
    assert aniso > 0.05, f"Expected positive H/V paper grain anisotropy (pdy > pdx), got {aniso:.4f}"


def test_v01014_modern_presets_stroke_mass_and_trimmed_midfreq_mottle() -> None:
    """Modern presets balance fuller stroke mass with trimmed pre-PSF mid-freq mottle and warm 20c/21c stationery."""
    strokes, masses, mottles, grains, ybs = [], [], [], [], []
    for seed in range(120):
        st = modern_presets.sample_modern_preset(seed=1400 + seed, jitter=True)
        strokes.append(float(st["stroke_scale"]))
        masses.append(float(st["ink_mass"]))
        mottles.append(float(st["paper_mottle"]))
        grains.append(float(st["paper_grain"]))
        r, g, b = st["paper_rgb"]
        ybs.append(0.5 * (r + g) - b)
    assert float(np.mean(strokes)) >= 1.12
    assert float(np.mean(masses)) >= 0.30
    assert max(mottles) <= 0.072
    assert max(grains) <= 0.075
    assert float(np.mean(ybs)) >= 0.075


def test_v01014_archival_scan_ink_staff_and_trimmed_grain() -> None:
    """Archival scan-ink profile strengthens staff lines while trimming pre-PSF mid-frequency paper bloat."""
    slws, mottles, grains = [], [], []
    for i in range(100):
        st = profile_resolver.apply_scan_ink_profile({"name": f"arch14_{i:03d}", "era": "classical"})
        slws.append(float(st["staff_line_width_ratio"]))
        mottles.append(float(st["paper_mottle"]))
        grains.append(float(st["paper_grain"]))
    assert min(slws) >= 0.095 and max(slws) <= 0.140
    assert max(mottles) <= 0.138
    assert max(grains) <= 0.096
    assert max(grains) - min(grains) >= 0.070
