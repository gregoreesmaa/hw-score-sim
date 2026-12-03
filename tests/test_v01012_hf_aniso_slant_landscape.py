"""Unit tests for v0.10.12 paper HF spectrum, scanline/fiber anisotropy, bidirectional slant & modern landscape mix."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import modern_presets, profile_resolver, realism_bench, renderer


def test_v01012_post_psf_paper_hf_rolloff_and_scanline_anisotropy() -> None:
    """Post-PSF 1px micro-tooth lifts paper HF rolloff while retaining subtle horizontal scanline/fiber anisotropy."""
    bg = np.array([0.89, 0.86, 0.79], dtype=np.float32)
    rolloffs, anisos = [], []
    for s in range(12):
        buf = np.full((256, 256, 3), bg, dtype=np.float32)
        renderer._apply_optical_scanner_mtf(
            buf,
            sigma=0.65,
            grain_sigma=0.016,
            rng=np.random.default_rng(1200 + s),
            laid_wire_amp=0.0085,
        )
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        feats = realism_bench.extract_patch_bg_paper_spectrum(im)
        rolloffs.append(float(feats[1]))
        anisos.append(float(feats[2]))
    assert float(np.mean(rolloffs)) > -1.25
    assert float(np.mean(anisos)) > 0.005


def test_v01012_bidirectional_archival_slant_and_fuller_stroke_balance() -> None:
    """Archival profiles span both slight back-slant and right-leaning ductus with fuller staff/stroke mass."""
    slants, slws, crisps = [], [], []
    for i in range(150):
        st = profile_resolver.apply_dense_archival_profile(
            {"name": f"v01012_da_{i:03d}", "era": "classical"},
            layout_profile="compact_12",
        )
        slants.append(float(st["slant_deg"]))
        sc = profile_resolver.apply_scan_ink_profile(st)
        slws.append(float(sc["staff_line_width_ratio"]))
        crisps.append(float(sc["edge_crispness"]))
    back_frac = sum(1 for v in slants if v < 0.0) / float(len(slants))
    assert 0.18 <= back_frac <= 0.42
    assert float(np.mean(slws)) >= 0.100
    assert max(crisps) <= 0.50


def test_v01012_modern_presets_landscape_parity_and_stroke_mass() -> None:
    """Modern presets include ~30% oblong landscape pages, fuller strokes, and calibrated scanner grain."""
    geos = [modern_presets.sample_modern_page_geometry(9000 + i) for i in range(300)]
    land_frac = sum(1 for w, h in geos if w > h) / float(len(geos))
    assert 0.22 <= land_frac <= 0.38

    strokes, slws, grains, crisps = [], [], [], []
    for i in range(150):
        st = modern_presets.sample_modern_preset(seed=9500 + i, jitter=True)
        strokes.append(float(st["stroke_scale"]))
        slws.append(float(st["staff_line_width_ratio"]))
        grains.append(float(st["optical_sensor_grain"]))
        crisps.append(float(st["edge_crispness"]))
    assert float(np.mean(strokes)) >= 1.05
    assert 0.075 <= float(np.mean(slws)) <= 0.098
    assert 0.005 <= float(np.mean(grains)) <= 0.009
    assert max(crisps) <= 0.44
