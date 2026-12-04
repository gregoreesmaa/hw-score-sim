"""Unit tests for v0.10.5 pre-PSF capillary ink-edge bleed, smooth staff/stroke shoulders & modern 20c/21c warm paper."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import modern_presets, realism_bench, renderer, stroke_engine


def test_v0105_pre_psf_capillary_bleed_softens_edge_kurtosis_without_washing_ink_or_paper() -> None:
    """Pre-PSF darkened-only capillary bleed lowers grad_kurtosis while preserving ink core darkness and pure paper."""
    bg = np.array([0.90, 0.85, 0.76], dtype=np.float32)
    ink = np.array([0.14, 0.10, 0.07], dtype=np.float32)

    # Synthetic sharp-edge stroke pattern on paper
    base = np.broadcast_to(bg, (256, 256, 3)).copy()
    for y in range(40, 220, 24):
        base[y : y + 3, 24:232, :] = ink
    for x in range(48, 220, 36):
        base[32:224, x : x + 4, :] = ink

    no_bleed = base.copy()
    with_bleed = base.copy()
    renderer._apply_optical_scanner_mtf(
        no_bleed, sigma=0.67, grain_sigma=0.014, rng=np.random.default_rng(105), capillary_bleed=0.0
    )
    renderer._apply_optical_scanner_mtf(
        with_bleed, sigma=0.67, grain_sigma=0.014, rng=np.random.default_rng(105), capillary_bleed=0.24
    )

    im_no = Image.fromarray((np.clip(no_bleed, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    im_wb = Image.fromarray((np.clip(with_bleed, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    v_no = realism_bench.extract_patch_micro_physics(im_no)
    v_wb = realism_bench.extract_patch_micro_physics(im_wb)

    # Index 5 is grad_kurtosis: capillary bleed must strictly reduce gradient kurtosis
    assert float(v_wb[5]) < float(v_no[5]), (
        f"Expected capillary bleed to reduce grad_kurtosis: no_bleed={v_no[5]:.3f} vs with_bleed={v_wb[5]:.3f}"
    )

    # Pure paper patch far from ink is unaffected by capillary bleed (darkened-only wicking)
    pure_a = np.broadcast_to(bg, (128, 128, 3)).copy()
    pure_b = pure_a.copy()
    renderer._apply_optical_scanner_mtf(
        pure_a, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(105), capillary_bleed=0.0
    )
    renderer._apply_optical_scanner_mtf(
        pure_b, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(105), capillary_bleed=0.24
    )
    assert np.allclose(pure_a, pure_b, atol=1e-6)

    # Dark ink core is never brightened by capillary bleed
    block = np.broadcast_to(bg, (128, 128, 3)).copy()
    block[24:104, 24:104, :] = ink
    b_no = block.copy()
    b_wb = block.copy()
    renderer._apply_optical_scanner_mtf(
        b_no, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(105), capillary_bleed=0.0
    )
    renderer._apply_optical_scanner_mtf(
        b_wb, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(105), capillary_bleed=0.24
    )
    assert float(b_wb[40:88, 40:88, :].mean()) <= float(b_no[40:88, 40:88, :].mean()) + 1e-6


def test_v0105_staff_line_smooth_capillary_shoulder() -> None:
    """draw_staff_line renders a smooth C1 shoulder transition without hard 1-px step artifacts."""
    canvas = stroke_engine.StrokeCanvas(128, 64, bg_rgb=(0.95, 0.93, 0.88), rng=np.random.default_rng(77))
    style = {
        "staff_pre_ruled": True,
        "wobble_px": 0.0,
        "tremor_px": 0.0,
        "ink_dropout": 0.0,
        "grain_strength": 0.0,
        "ink_var": 0.0,
        "stroke_opacity": 0.95,
    }
    stroke_engine.draw_staff_line(
        canvas,
        x0=10.0,
        x1=118.0,
        y_fn=lambda x: np.full_like(x, 32.0, dtype=np.float64),
        color_rgb=(0.12, 0.10, 0.08),
        base_width=1.6,
        style=style,
    )
    col = canvas.buf[:, 64, 0]
    # Center of staff line is dark; at least 2 intermediate shoulder pixels exist between ink core and paper
    assert float(col.min()) < 0.35
    mid_px = int(((col > float(col.min()) + 0.05) & (col < 0.92)).sum())
    assert mid_px >= 2, f"Expected smooth staff-line capillary shoulder (>=2 transition px), got {mid_px}"


def test_v0105_modern_presets_warm_aging_variance_and_scanner_grain() -> None:
    """Modern presets have elevated 1-px scanner grain (~0.0135) and warm 20c aged-paper stock variance when jittered."""
    for name in modern_presets.MODERN_PRESET_NAMES:
        if name == "modern_tablet_stylus":
            continue
        base = modern_presets.get_modern_preset(name, jitter=False)
        assert 0.005 <= float(base["optical_sensor_grain"]) <= 0.009
        assert 0.07 <= float(base["optical_capillary_bleed"]) <= 0.14

    # Across 80 jittered samples, both warm aged 20c cream paper and bright modern stock appear
    yb_vals: list[float] = []
    rg_vals: list[float] = []
    grains: list[float] = []
    for seed in range(80):
        st = modern_presets.sample_modern_preset(seed=seed, jitter=True)
        if st.get("is_tablet_stylus", False):
            continue
        r, g, b = st["paper_rgb"]
        yb_vals.append(0.5 * (r + g) - b)
        rg_vals.append(r - g)
        grains.append(float(st["optical_sensor_grain"]))
        # Keep paper_mottle bounded on modern stationery (aged 20c wood-pulp buff up to 0.115)
        assert float(st["paper_mottle"]) <= 0.120

    aged_frac = sum(1 for yb in yb_vals if yb >= 0.055) / len(yb_vals)
    bright_frac = sum(1 for yb in yb_vals if yb < 0.045) / len(yb_vals)
    assert 0.25 <= aged_frac <= 0.96, f"Expected warm 20c aged-paper fraction, got {aged_frac:.2f}"
    assert 0.02 <= bright_frac <= 0.70, f"Expected non-zero 21c bright-white fraction, got {bright_frac:.2f}"
    assert float(np.mean(rg_vals)) > 0.008
    assert 0.005 <= float(np.mean(grains)) <= 0.009
