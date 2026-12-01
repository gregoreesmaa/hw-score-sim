"""Unit tests for v0.9.3 micro-texture, stroke-physics, optical MTF, and patch_micro_physics probe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hw_score_sim import layout_quirks, realism_bench, renderer, stroke_engine


def test_laid_paper_grain_is_anisotropic_and_deterministic() -> None:
    """make_manuscript_paper produces horizontally-elongated laid fiber anisotropy (pdy > pdx)."""
    style = {
        "paper_rgb": (0.94, 0.90, 0.82),
        "paper_grain": 0.14,
        "paper_mottle": 0.0,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    p1 = layout_quirks.make_manuscript_paper(256, 256, style, np.random.default_rng(123))
    p2 = layout_quirks.make_manuscript_paper(256, 256, style, np.random.default_rng(123))
    assert np.array_equal(p1, p2)

    g = p1.mean(axis=2)
    dx = float(np.abs(g[:, 1:] - g[:, :-1]).mean())
    dy = float(np.abs(g[1:, :] - g[:-1, :]).mean())
    assert dy > dx * 1.10, f"Expected laid-paper vertical diff > horizontal diff, got dy={dy:.5f}, dx={dx:.5f}"


def test_paper_tooth_is_horizontally_anisotropic() -> None:
    """_generate_paper_tooth creates horizontally-elongated fiber texture in [0, 1]."""
    t = stroke_engine._generate_paper_tooth(np.random.default_rng(7), tile_size=256)
    assert t.shape == (256, 256)
    assert float(t.min()) >= 0.0 and float(t.max()) <= 1.0
    dx = float(np.abs(t[:, 1:] - t[:, :-1]).mean())
    dy = float(np.abs(t[1:, :] - t[:-1, :]).mean())
    assert dy > dx, f"Expected horizontal fiber elongation (dy > dx), got dy={dy:.5f}, dx={dx:.5f}"


def test_ink_granulation_increases_interior_ink_microvariance() -> None:
    """Porous ink granulation adds micro-texture inside strokes without breaking continuity."""
    xs = np.linspace(20.0, 180.0, 160)
    ys = np.full(160, 40.0)
    radii = np.full(160, 10.0)
    alphas = np.ones(160)
    ink = np.array([0.12, 0.10, 0.08], dtype=np.float32)

    c_smooth = stroke_engine.StrokeCanvas(200, 80, (0.95, 0.92, 0.86), rng=np.random.default_rng(42))
    stroke_engine._stamp_discs_to_canvas(
        c_smooth, xs, ys, radii, alphas, ink, 0.95, 0.0, ink_granulation=0.0
    )

    c_gran = stroke_engine.StrokeCanvas(200, 80, (0.95, 0.92, 0.86), rng=np.random.default_rng(42))
    stroke_engine._stamp_discs_to_canvas(
        c_gran, xs, ys, radii, alphas, ink, 0.95, 0.0, ink_granulation=0.45
    )

    g_smooth = c_smooth.buf[35:45, 30:170].mean(axis=2)
    g_gran = c_gran.buf[35:45, 30:170].mean(axis=2)
    # Continuity: stroke interior remains clearly dark throughout
    assert float(g_gran.mean()) < 0.35
    # Micro-variance inside dark ink is strictly higher with granulation enabled
    assert float(g_gran.std()) > float(g_smooth.std()) + 0.003


def test_optical_scanner_mtf_reduces_laplacian_ringing_and_couples_ink_grain() -> None:
    """_apply_optical_scanner_mtf damps 1-px digital step ringing and couples micro-grain to dark ink."""
    buf = np.full((128, 128, 3), 0.92, dtype=np.float32)
    buf[40:88, 20:108, :] = 0.12

    before = buf.copy()
    renderer._apply_optical_scanner_mtf(buf, sigma=0.75, grain_sigma=0.007, rng=np.random.default_rng(99))

    # Peak Laplacian spike at the hard step edge drops significantly after optical PSF
    def _lap_max(a: np.ndarray) -> float:
        g = a.mean(axis=2)
        lap = np.abs(-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        return float(lap.max())

    assert _lap_max(buf) < _lap_max(before) * 0.65

    # Reflectance-coupled micro-grain is stronger inside dark ink than on bright paper
    ink_std = float(buf[50:78, 30:98, 0].std())
    paper_std = float(buf[4:30, 4:124, 0].std())
    assert ink_std > paper_std * 2.0, f"Expected ink_std > 2*paper_std, got ink={ink_std:.5f}, paper={paper_std:.5f}"


def test_patch_micro_physics_probe_and_selective_patch_views(tmp_path: Path) -> None:
    """extract_patch_micro_physics returns 16 finite features and integrates cleanly into realism_bench."""
    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_page(path: Path, bg: tuple[int, int, int], ink: tuple[int, int, int], seed: int, lw: int) -> None:
        rng = np.random.default_rng(seed)
        arr = np.clip(np.array(bg, dtype=np.int16)[None, None, :] + rng.integers(-4, 5, (256, 256, 3)), 0, 255).astype(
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
        _make_page(real_dir / f"realms{i}_p0.png", (235, 228, 212), (45, 38, 32), 100 + i, lw=2)
        _make_page(sim_dir / f"simms{i}_p0.png", (245, 242, 236), (25, 25, 25), 200 + i, lw=1)

    sample_im = Image.open(real_dir / "realms0_p0.png")
    vec = realism_bench.extract_patch_micro_physics(sample_im)
    assert vec.shape == (len(realism_bench.PATCH_MICRO_PHYSICS_FEATURE_SPEC),) == (16,)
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
        patch_views=["highfreq_gray", "binary"],
        skip_fullpage=True,
    )
    assert "patch_micro_physics" in report["probes"]
    assert "patch_highfreq_gray" in report["probes"]
    assert "patch_binary" in report["probes"]
    assert "patch_rgb" not in report["probes"]
    assert 0.0 <= report["summary"]["auc_patch_micro_physics"] <= 1.0
    assert report["summary"]["std_fd_patch_micro_physics"] >= 0.0
    assert report["probes"]["fullpage"].get("skipped") is True
