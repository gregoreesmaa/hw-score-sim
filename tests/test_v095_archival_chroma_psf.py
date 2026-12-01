"""Unit tests for v0.9.5 along-stroke ink-load modulation, warm parchment chroma, optical PSF, and Probe C4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hw_score_sim import layout_quirks, profile_resolver, realism_bench, renderer, stroke_engine


def test_along_stroke_ink_load_modulation_and_medium_scale_pooling() -> None:
    """Medium-scale 4-8 px along-stroke modulation and pooling survive 2x downscale + optical blur."""
    pts = np.column_stack([np.linspace(16.0, 240.0, 60), np.full(60, 64.0)])
    ink = (0.08, 0.06, 0.05)

    c_flat = stroke_engine.StrokeCanvas(256, 128, (0.90, 0.85, 0.74), rng=np.random.default_rng(7))
    stroke_engine.draw_calligraphic_polyline(
        c_flat,
        pts,
        base_width=44.0,
        color_rgb=ink,
        style={"ink_pooling": 0.0, "ink_granulation": 0.0, "grain_strength": 0.0, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="beam",
    )

    c_mod = stroke_engine.StrokeCanvas(256, 128, (0.90, 0.85, 0.74), rng=np.random.default_rng(7))
    stroke_engine.draw_calligraphic_polyline(
        c_mod,
        pts,
        base_width=44.0,
        color_rgb=ink,
        style={"ink_pooling": 0.55, "ink_granulation": 0.24, "grain_strength": 0.12, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="beam",
    )
    renderer._apply_optical_scanner_mtf(c_mod.buf, sigma=0.58, grain_sigma=0.012, rng=np.random.default_rng(7))

    def _s4_band_var(buf: np.ndarray) -> float:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        # Simulate 2x downscale + canonicalization blur
        im_ds = im.resize((128, 64), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=0.6))
        g = np.asarray(im_ds.convert("L"), dtype=np.float64) / 255.0
        g_pil = Image.fromarray((g * 255.0).round().astype(np.uint8), mode="L")
        b2 = np.asarray(g_pil.filter(ImageFilter.BoxBlur(2)), dtype=np.float64) / 255.0
        b4 = np.asarray(g_pil.filter(ImageFilter.BoxBlur(4)), dtype=np.float64) / 255.0
        return float(np.abs(b2 - b4)[30:35, 20:108].mean())

    v_flat = _s4_band_var(c_flat.buf)
    v_mod = _s4_band_var(c_mod.buf)
    assert v_mod > v_flat * 1.4, f"Expected medium-scale ink pooling to survive 2x downscale: mod={v_mod:.4f} vs flat={v_flat:.4f}"


def test_warm_archival_parchment_chroma_and_illumination_mottling() -> None:
    """apply_scan_ink_profile and make_manuscript_paper produce diverse archival parchment chroma & subtle shading."""
    yb_vals: list[float] = []
    for i in range(25):
        st = profile_resolver.apply_scan_ink_profile({"name": f"arch_{i}", "era": "classical"}, bold=0.65)
        r, g, b = st["paper_rgb"]
        assert r > g > b, f"Expected archival parchment R>G>B, got {(r, g, b)}"
        yb_vals.append(0.5 * (r + g) - b)
        assert st["paper_mottle"] <= 0.10

    mean_yb = float(np.mean(yb_vals))
    assert 0.07 <= mean_yb <= 0.16, f"Expected multi-archive archival parchment yb in [0.07, 0.16], got {mean_yb:.4f}"

    paper = layout_quirks.make_manuscript_paper(
        320, 320, {"paper_rgb": (0.89, 0.82, 0.68), "paper_mottle": 0.08, "paper_grain": 0.06, "bleed_through": 0.0},
        rng=np.random.default_rng(123),
    )
    yb_map = 0.5 * (paper[:, :, 0] + paper[:, :, 1]) - paper[:, :, 2]
    assert float(yb_map.mean()) > 0.12
    assert float(yb_map.std()) > 0.0025


def test_optical_psf_7tap_lowers_hf_and_ringing_preserving_staff_legibility() -> None:
    """Optical scanner PSF (sigma=0.60) lowers high-freq ringing while keeping thin staff lines dark."""
    buf_sharp = np.full((128, 256, 3), np.array([0.90, 0.85, 0.74], dtype=np.float32), dtype=np.float32)
    for k in range(5):
        y = 32 + k * 14
        buf_sharp[y : y + 2, 16:240, :] = np.array([0.08, 0.07, 0.06], dtype=np.float32)

    buf_psf = buf_sharp.copy()
    renderer._apply_optical_scanner_mtf(buf_psf, sigma=0.60, grain_sigma=0.0, rng=np.random.default_rng(5))

    def _lap_ratio(arr: np.ndarray) -> float:
        g = arr[:, :, 1]
        gx = g[1:-1, 2:] - g[1:-1, :-2]
        gy = g[2:, 1:-1] - g[:-2, 1:-1]
        gmag = np.hypot(gx, gy)
        lap = np.abs(-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        return float(np.percentile(lap, 95)) / (float(np.percentile(gmag, 95)) + 1e-6)

    assert _lap_ratio(buf_psf) < _lap_ratio(buf_sharp) * 0.85
    # All 5 stafflines remain clearly legible (dark contrast > 0.45)
    for k in range(5):
        y = 32 + k * 14
        line_min = float(buf_psf[y : y + 2, 32:224, 1].min())
        assert line_min < 0.35, f"Staff line {k} washed out: min lum={line_min:.3f}"


def test_patch_color_illumination_probe_c4_integration(tmp_path: Path) -> None:
    """Probe C4 extracts 6 finite features while keeping C, C2, and C3 contracts intact."""
    assert len(realism_bench.DEFAULT_EMBEDDING_FEATURE_SPEC) == 55
    assert len(realism_bench.PATCH_MICRO_PHYSICS_FEATURE_SPEC) == 16
    assert len(realism_bench.PATCH_STROKE_PHYSICS_FEATURE_SPEC) == 6
    assert len(realism_bench.PATCH_COLOR_ILLUMINATION_FEATURE_SPEC) == 6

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
            np.array(bg, dtype=np.float32)[None, None, :] + grad[:, :, None] + rng.integers(-4, 5, (256, 256, 3)),
            0,
            255,
        ).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for s in range(3):
            y0 = 36 + s * 72
            for line in range(5):
                draw.line([(16, y0 + line * 8), (240, y0 + line * 8)], fill=ink, width=2)
            for k in range(10):
                nx = 28 + k * 20
                ny = y0 + int(rng.integers(-4, 34))
                draw.ellipse([(nx - 4, ny - 3), (nx + 4, ny + 3)], fill=ink)
        im.save(path)

    for i in range(6):
        _make_page(real_dir / f"realms{i}_p0.png", (228, 214, 184), (42, 34, 26), 500 + i, grad_amp=14.0)
        _make_page(sim_dir / f"simms{i}_p0.png", (245, 244, 240), (24, 24, 24), 600 + i, grad_amp=1.0)

    vec = realism_bench.extract_patch_color_illumination(Image.open(real_dir / "realms0_p0.png"))
    assert vec.shape == (6,)
    assert np.all(np.isfinite(vec))
    assert vec[0] > 0.10  # warm parchment paper_yb_mean

    report = realism_bench.run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
        out_dir=out_dir,
        max_pages=6,
        patches_per_page=2,
        patch_size=64,
        fullpage_size=64,
        max_dim=256,
        epochs=1,
        folds=2,
        batch_size=4,
        device="cpu",
        top_k_gradcam=0,
        seed=42,
        patch_views=["highfreq_gray"],
        skip_fullpage=True,
    )
    assert "patch_color_illumination" in report["probes"]
    assert 0.0 <= report["summary"]["auc_patch_color_illumination"] <= 1.0
    assert report["summary"]["std_fd_patch_color_illumination"] >= 0.0
    assert 0.0 <= report["summary"]["knn_coverage_color_illumination"] <= 1.0
