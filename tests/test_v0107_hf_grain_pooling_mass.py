"""Unit tests for v0.10.7 paper-only HF micro-grain, sharper laid-wire sampling, 2px ink pooling & archival stroke mass."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, profile_resolver, realism_bench, renderer


def test_v0107_paper_hf_micrograin_and_sharper_wire_lift_hf_rolloff() -> None:
    """Post-PSF 1px paper micro-grain + h_b//2 laid-wire sampling lift bg_fft_hf_rolloff while keeping hv_aniso positive."""
    paper_style = {
        "paper_rgb": (0.90, 0.84, 0.73),
        "paper_grain": 0.068,
        "paper_mottle": 0.095,
        "paper_mottle_lum_scale": 0.90,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    base = layout_quirks.make_manuscript_paper(512, 512, paper_style, np.random.default_rng(107))
    buf_psf = base.copy()
    buf_v0107 = base.copy()

    renderer._apply_optical_scanner_mtf(buf_psf, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(107))
    renderer._apply_optical_scanner_mtf(
        buf_v0107, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(107), laid_wire_amp=0.0112
    )

    def _c6(buf: np.ndarray) -> np.ndarray:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (256, 256), Image.Resampling.LANCZOS
        )
        return realism_bench.extract_patch_bg_paper_spectrum(im)

    v_psf = _c6(buf_psf)
    v_07 = _c6(buf_v0107)
    # bg_fft_hf_rolloff (idx 1) lifted substantially above PSF-only baseline
    assert float(v_07[1]) > float(v_psf[1]) + 0.75, f"Expected strong HF rolloff lift: psf={v_psf[1]:.3f} -> v0107={v_07[1]:.3f}"
    # bg_fft_hv_aniso (idx 2) remains cleanly positive on archival laid paper
    assert float(v_07[2]) > 0.25, f"Expected positive laid-wire hv_aniso: {v_07[2]:.3f}"


def test_v0107_interior_ink_pooling_s2_var_boost_in_dark_cores() -> None:
    """Boosted 2px interior capillary ink pooling raises ink_pool_s2_var inside dark ink strokes."""
    bg = np.array([0.90, 0.85, 0.76], dtype=np.float32)
    ink = np.array([0.12, 0.09, 0.06], dtype=np.float32)

    buf_no_grain = np.broadcast_to(bg, (512, 512, 3)).copy()
    # Thick dark ink block simulating notehead/beam core
    buf_no_grain[128:384, 128:384, :] = ink
    buf_pool = buf_no_grain.copy()

    renderer._apply_optical_scanner_mtf(buf_no_grain, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(107))
    renderer._apply_optical_scanner_mtf(buf_pool, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(107))

    def _s2_var(buf: np.ndarray) -> float:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (256, 256), Image.Resampling.LANCZOS
        )
        return float(realism_bench.extract_patch_stroke_physics(im)[0])

    s2_flat = _s2_var(buf_no_grain)
    s2_pool = _s2_var(buf_pool)
    assert s2_pool > s2_flat + 0.008, f"Expected boosted 2px capillary ink pooling: flat={s2_flat:.4f} -> pool={s2_pool:.4f}"


def test_v0107_archival_stroke_mass_nudge() -> None:
    """Archival scan_ink_profile nudges stroke_scale (1.37-1.72) and notehead_scale (1.09-1.30) by ~5%."""
    lo = profile_resolver.apply_scan_ink_profile({"name": "s_lo", "era": "classical"}, bold=0.0)
    hi = profile_resolver.apply_scan_ink_profile({"name": "s_hi", "era": "classical"}, bold=1.0)

    assert 1.369 <= float(lo["stroke_scale"]) <= 1.371
    assert 1.719 <= float(hi["stroke_scale"]) <= 1.721
    assert 1.089 <= float(lo["notehead_scale"]) <= 1.091
    assert 1.299 <= float(hi["notehead_scale"]) <= 1.301
