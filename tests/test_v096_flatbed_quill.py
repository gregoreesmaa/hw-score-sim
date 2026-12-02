"""Unit tests for v0.9.6 flatbed illumination damping, pre-PSF 8-14px quill concentration, and Probe C_all."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hw_score_sim import layout_quirks, profile_resolver, realism_bench, renderer, stroke_engine


def test_flatbed_archival_illumination_damps_gradient_and_mottle_preserving_chroma() -> None:
    """Flatbed scan-ink damping lowers bg_illum_grad_mag & bg_mottle_s16_std vs raw heavy mottle while keeping R>G>B chroma."""
    st_scan = profile_resolver.apply_scan_ink_profile({"name": "arch_flat_01", "era": "classical"}, bold=0.65)
    r, g, b = st_scan["paper_rgb"]
    assert r > g > b, f"Expected archival parchment R>G>B, got {(r, g, b)}"
    assert 0.45 <= st_scan["paper_vignette_scale"] <= 0.90
    assert 0.50 <= st_scan["paper_mottle_lum_scale"] <= 0.95
    assert 0.035 <= st_scan["paper_mottle"] <= 0.175

    # Compare heavy vignette/mottle vs flatbed-damped on identical seed and warm paper tone
    base_cfg = {
        "paper_rgb": (0.90, 0.84, 0.70),
        "paper_mottle": 0.18,
        "paper_grain": 0.06,
        "bleed_through": 0.0,
    }
    p_full = layout_quirks.make_manuscript_paper(
        384, 384, {**base_cfg, "paper_vignette_scale": 1.2, "paper_mottle_lum_scale": 1.2},
        rng=np.random.default_rng(77),
    )
    p_flat = layout_quirks.make_manuscript_paper(
        384, 384,
        {
            **base_cfg,
            "paper_mottle": st_scan["paper_mottle"],
            "paper_grain": st_scan["paper_grain"],
            "paper_vignette_scale": st_scan["paper_vignette_scale"],
            "paper_mottle_lum_scale": st_scan["paper_mottle_lum_scale"],
        },
        rng=np.random.default_rng(77),
    )

    def _c4_vec(arr: np.ndarray) -> np.ndarray:
        im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        return realism_bench.extract_patch_color_illumination(im)

    v_full = _c4_vec(p_full)
    v_flat = _c4_vec(p_flat)
    # Warm parchment chromaticity preserved (paper_yb_mean idx 0, paper_rg_mean idx 2)
    assert abs(float(v_flat[0]) - float(v_full[0])) < 0.025
    assert float(v_flat[0]) > 0.12
    assert float(v_flat[2]) > 0.04
    # Low-frequency illumination gradient (idx 4) and 16-px luminance mottle (idx 5) both drop cleanly vs heavy raw mottle
    assert float(v_flat[4]) < float(v_full[4]) * 0.78, f"grad_mag did not drop: flat={v_flat[4]:.6f} vs full={v_full[4]:.6f}"
    assert float(v_flat[5]) < float(v_full[5]) * 0.70, f"mottle_s16 did not drop: flat={v_flat[5]:.6f} vs full={v_full[5]:.6f}"


def test_pre_psf_smooth_quill_concentration_in_noteheads_and_beams_with_clean_psf() -> None:
    """Pre-PSF 8-14 px quill-ink concentration modulates noteheads & beams without HF post-PSF pixel noise."""
    ink = (0.07, 0.06, 0.05)
    bg = (0.90, 0.85, 0.74)

    # 1. Filled notehead blob gets pre-PSF quill concentration variation when ink_pooling > 0
    c_nh_flat = stroke_engine.StrokeCanvas(128, 128, bg, rng=np.random.default_rng(11))
    stroke_engine.draw_filled_blob(
        c_nh_flat, 64.0, 64.0, 28.0, 20.0, -18.0, ink,
        style={"ink_pooling": 0.0, "ink_mass": 0.4, "grain_strength": 0.0, "wobble_px": 0.0},
    )
    c_nh_pool = stroke_engine.StrokeCanvas(128, 128, bg, rng=np.random.default_rng(11))
    stroke_engine.draw_filled_blob(
        c_nh_pool, 64.0, 64.0, 28.0, 20.0, -18.0, ink,
        style={"ink_pooling": 0.60, "ink_mass": 0.4, "grain_strength": 0.0, "wobble_px": 0.0},
    )
    core_flat = c_nh_flat.buf[56:72, 54:74, 1]
    core_pool = c_nh_pool.buf[56:72, 54:74, 1]
    assert float(core_pool.std()) > float(core_flat.std()) + 0.015, (
        f"Expected smooth quill variation inside filled notehead: pool_std={core_pool.std():.4f} vs flat={core_flat.std():.4f}"
    )

    # 2. Beam with smooth 8-14 px pooling survives 7-tap PSF (sigma=0.60) + 2x downscale
    pts = np.column_stack([np.linspace(16.0, 240.0, 64), np.full(64, 64.0)])
    c_bm = stroke_engine.StrokeCanvas(256, 128, bg, rng=np.random.default_rng(19))
    stroke_engine.draw_calligraphic_polyline(
        c_bm, pts, ink, 42.0,
        style={"ink_pooling": 0.60, "ink_granulation": 0.20, "grain_strength": 0.10, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="beam",
    )
    renderer._apply_optical_scanner_mtf(c_bm.buf, sigma=0.60, grain_sigma=0.010, rng=np.random.default_rng(19))

    im = Image.fromarray((np.clip(c_bm.buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    im_ds = im.resize((128, 64), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=0.6))
    g = np.asarray(im_ds.convert("L"), dtype=np.float64) / 255.0
    g_pil = Image.fromarray((g * 255.0).round().astype(np.uint8), mode="L")
    b2 = np.asarray(g_pil.filter(ImageFilter.BoxBlur(2)), dtype=np.float64) / 255.0
    b4 = np.asarray(g_pil.filter(ImageFilter.BoxBlur(4)), dtype=np.float64) / 255.0
    s4_var = float(np.abs(b2 - b4)[30:35, 20:108].mean())
    assert s4_var > 0.004, f"Expected pre-PSF 8-14px quill pooling to survive 7-tap PSF + 2x downscale, got {s4_var:.5f}"

    # 3. Clean 7-tap optical PSF + balanced post-PSF paper tooth keeps paper high-frequency residual bounded
    paper_only = np.full((128, 128, 3), np.array(bg, dtype=np.float32), dtype=np.float32)
    renderer._apply_optical_scanner_mtf(paper_only, sigma=0.58, grain_sigma=0.010, rng=np.random.default_rng(23))
    assert float(paper_only[:, :, 1].std()) < 0.025


def test_combined_multi_probe_c_all_ensemble_and_top10_ranking(tmp_path: Path) -> None:
    """Probe C_all combines C + C2 + C3 + C4 (83 features) and reports top-10 cross-probe tells."""
    assert len(realism_bench.COMBINED_MULTI_PROBE_FEATURE_SPEC) == 83
    assert (
        len(realism_bench.DEFAULT_EMBEDDING_FEATURE_SPEC)
        + len(realism_bench.PATCH_MICRO_PHYSICS_FEATURE_SPEC)
        + len(realism_bench.PATCH_STROKE_PHYSICS_FEATURE_SPEC)
        + len(realism_bench.PATCH_COLOR_ILLUMINATION_FEATURE_SPEC)
        == 83
    )

    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_page(path: Path, bg: tuple[int, int, int], ink: tuple[int, int, int], seed: int, grad_amp: float) -> None:
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:256, 0:256]
        grad = ((xx - 128.0) / 128.0) * grad_amp
        arr = np.clip(
            np.array(bg, dtype=np.float32)[None, None, :] + grad[:, :, None] + rng.integers(-3, 4, (256, 256, 3)),
            0, 255,
        ).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for s in range(3):
            y0 = 40 + s * 75
            for li in range(5):
                draw.line([(20, y0 + li * 8), (236, y0 + li * 8)], fill=ink, width=2)
            for ni in range(6):
                cx = 36 + ni * 34
                cy = y0 + (ni % 4) * 8
                draw.ellipse([(cx - 5, cy - 4), (cx + 5, cy + 4)], fill=ink)
        im.save(path)

    for i in range(6):
        _make_page(real_dir / f"msreal{i}_p01.png", (226, 210, 174), (36, 30, 26), seed=100 + i, grad_amp=2.0)
        _make_page(sim_dir / f"mssim{i}_p01.png", (236, 232, 224), (24, 22, 20), seed=200 + i, grad_amp=18.0)

    report = realism_bench.run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
        out_dir=out_dir,
        max_pages=6,
        patches_per_page=2,
        epochs=1,
        folds=2,
        device="cpu",
        patch_views=[],
        skip_fullpage=True,
        seed=42,
    )

    assert "combined_multi_probe" in report["probes"]
    c_all = report["probes"]["combined_multi_probe"]
    assert c_all["embedding_dim"] == 83
    assert 0.0 <= c_all["roc_auc"] <= 1.0
    assert "auc_combined_multi_probe" in report["summary"]
    assert "std_fd_combined_multi_probe" in report["summary"]
    assert "knn_coverage_combined_multi_probe" in report["summary"]
    top10 = report["summary"]["top10_cross_probe_features"]
    assert isinstance(top10, list) and len(top10) == 10
    assert all(f["group"].startswith(("C:", "C2:", "C3:", "C4:")) for f in top10)
