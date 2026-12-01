"""Unit tests for v0.9.4 soft-shoulder capillary nibs, multi-scale ink pooling, and Probe C3."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hw_score_sim import realism_bench, renderer, sampler, stroke_engine


def test_capillary_pool_tile_is_multiscale_and_survives_blur() -> None:
    """2-4 px capillary pooling field is deterministic, zero-mean, and survives optical blur."""
    p1 = stroke_engine._generate_capillary_pool_tile(np.random.default_rng(17), tile_size=256)
    p2 = stroke_engine._generate_capillary_pool_tile(np.random.default_rng(17), tile_size=256)
    assert np.array_equal(p1, p2)
    assert p1.shape == (256, 256)
    assert float(p1.min()) >= -1.0 and float(p1.max()) <= 1.0
    assert abs(float(p1.mean())) < 0.05

    # Compare blur survival against 1-px white noise under GaussianBlur(0.6)
    def _blur_retention(arr: np.ndarray) -> float:
        norm = np.clip((arr * 0.4 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
        im = Image.fromarray(norm, mode="L")
        bl = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.float32) / 255.0
        orig = norm.astype(np.float32) / 255.0
        return float(bl.std() / (orig.std() + 1e-6))

    white = np.clip(np.random.default_rng(17).standard_normal((256, 256)).astype(np.float32) * 0.5, -1.0, 1.0)
    ret_pool = _blur_retention(p1)
    ret_white = _blur_retention(white)
    assert ret_pool > ret_white * 1.45, f"Expected 2-4px pooling to survive blur better: pool={ret_pool:.3f} vs white={ret_white:.3f}"


def test_soft_shoulder_reduces_laplacian_to_gradient_ringing() -> None:
    """Soft capillary nib shoulder lowers |lap|/|grad| ringing while keeping stroke core dark."""
    xs = np.linspace(16.0, 184.0, 170)
    ys = np.full(170, 40.0)
    radii = np.full(170, 1.8)
    alphas = np.ones(170)
    ink = np.array([0.08, 0.07, 0.06], dtype=np.float32)

    c_hard = stroke_engine.StrokeCanvas(200, 80, (0.94, 0.91, 0.85), rng=np.random.default_rng(42))
    stroke_engine._stamp_discs_to_canvas(
        c_hard, xs, ys, radii, alphas, ink, 0.96, 0.0,
        edge_crispness=0.7, ink_granulation=0.0, ink_shoulder=0.0, ink_pooling=0.0,
    )

    c_soft = stroke_engine.StrokeCanvas(200, 80, (0.94, 0.91, 0.85), rng=np.random.default_rng(42))
    stroke_engine._stamp_discs_to_canvas(
        c_soft, xs, ys, radii, alphas, ink, 0.96, 0.0,
        edge_crispness=0.7, ink_granulation=0.0, ink_shoulder=2.25, ink_pooling=0.0,
    )

    def _lap_to_grad(buf: np.ndarray) -> float:
        g = buf[28:52, 24:176].mean(axis=2)
        gx = g[1:-1, 2:] - g[1:-1, :-2]
        gy = g[2:, 1:-1] - g[:-2, 1:-1]
        gmag = np.hypot(gx, gy)
        lap = np.abs(-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        g95 = float(np.percentile(gmag, 95))
        return float(np.percentile(lap, 95)) / (g95 + 1e-6)

    assert _lap_to_grad(c_soft.buf) < _lap_to_grad(c_hard.buf) * 0.85
    # Stroke centerline stays dark and continuous
    assert float(c_soft.buf[40, 24:176].mean()) < 0.25


def test_multiscale_ink_pooling_survives_blur_and_raises_ink_roughness() -> None:
    """Multi-scale 2-4 px capillary pooling boosts post-blur dark-ink variance without disturbing paper."""
    xs = np.linspace(20.0, 236.0, 220)
    ys = np.full(220, 64.0)
    radii = np.full(220, 14.0)
    alphas = np.ones(220)
    ink = np.array([0.10, 0.08, 0.06], dtype=np.float32)

    c_flat = stroke_engine.StrokeCanvas(256, 128, (0.94, 0.91, 0.85), rng=np.random.default_rng(99))
    stroke_engine._stamp_discs_to_canvas(
        c_flat, xs, ys, radii, alphas, ink, 0.96, 0.0, ink_granulation=0.0, ink_pooling=0.0,
    )

    c_pool = stroke_engine.StrokeCanvas(256, 128, (0.94, 0.91, 0.85), rng=np.random.default_rng(99))
    stroke_engine._stamp_discs_to_canvas(
        c_pool, xs, ys, radii, alphas, ink, 0.96, 0.0, ink_granulation=0.24, ink_pooling=0.45,
    )
    renderer._apply_optical_scanner_mtf(c_pool.buf, sigma=0.42, grain_sigma=0.011, rng=np.random.default_rng(99))

    def _post_blur_ink_std(buf: np.ndarray) -> tuple[float, float]:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        bl = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=0.6)).convert("L"), dtype=np.float32) / 255.0
        return float(bl[56:72, 36:220].std()), float(bl[4:28, 36:220].std())

    ink_flat, _ = _post_blur_ink_std(c_flat.buf)
    ink_pool, pap_pool = _post_blur_ink_std(c_pool.buf)
    assert ink_pool > ink_flat + 0.008, f"Expected post-blur ink std increase: pool={ink_pool:.4f} vs flat={ink_flat:.4f}"
    assert ink_pool > pap_pool * 2.5, f"Expected ink_pool > 2.5*pap_pool: ink={ink_pool:.4f}, pap={pap_pool:.4f}"


def test_mixed_archival_ink_rebalance_preserves_faint_sepia_bleed_preset() -> None:
    """archival_v091 mixed ink keeps hairline tail ~10-20% while faint_sepia_bleed preset stays 100% intact."""
    s_mixed = sampler.ScribeSampler(archival_preset="archival_v091", master_seed=1234)
    n_hl = 0
    for i in range(100):
        st, _ = s_mixed.sample(f"score_{i}", 0)
        if st.get("hairline_ink_mode") is not None:
            n_hl += 1
    assert 12 <= n_hl <= 30, f"Expected 12..30 hairline pages out of 100 in mixed mode, got {n_hl}"

    s_fsb = sampler.ScribeSampler(archival_preset="faint_sepia_bleed", master_seed=1234)
    for i in range(10):
        st, _ = s_fsb.sample(f"score_{i}", 0)
        assert st.get("hairline_ink_mode") == "faint_sepia_bleed"


def test_patch_stroke_physics_probe_c3_integration(tmp_path: Path) -> None:
    """Probe C3 extracts 6 finite features while keeping Probe C2 at 16 dims."""
    assert len(realism_bench.PATCH_MICRO_PHYSICS_FEATURE_SPEC) == 16
    assert len(realism_bench.PATCH_STROKE_PHYSICS_FEATURE_SPEC) == 6

    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_page(path: Path, bg: tuple[int, int, int], ink: tuple[int, int, int], seed: int, lw: int) -> None:
        rng = np.random.default_rng(seed)
        arr = np.clip(np.array(bg, dtype=np.int16)[None, None, :] + rng.integers(-5, 6, (256, 256, 3)), 0, 255).astype(
            np.uint8
        )
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for s in range(3):
            y0 = 36 + s * 72
            for line in range(5):
                draw.line([(16, y0 + line * 8), (240, y0 + line * 8)], fill=ink, width=lw)
            for k in range(12):
                nx = 28 + k * 17
                ny = y0 + int(rng.integers(-4, 36))
                draw.ellipse([(nx - 4, ny - 3), (nx + 4, ny + 3)], fill=ink)
        im.save(path)

    for i in range(6):
        _make_page(real_dir / f"realms{i}_p0.png", (235, 228, 212), (45, 38, 32), 300 + i, lw=2)
        _make_page(sim_dir / f"simms{i}_p0.png", (245, 242, 236), (25, 25, 25), 400 + i, lw=1)

    vec = realism_bench.extract_patch_stroke_physics(Image.open(real_dir / "realms0_p0.png"))
    assert vec.shape == (6,)
    assert np.all(np.isfinite(vec))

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
    assert "patch_stroke_physics" in report["probes"]
    assert 0.0 <= report["summary"]["auc_patch_stroke_physics"] <= 1.0
    assert report["summary"]["std_fd_patch_stroke_physics"] >= 0.0
