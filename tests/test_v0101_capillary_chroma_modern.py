"""Unit tests for v0.10.1 stroke-interior capillary drying, warm iron-gall chroma, illumination & --modern-frac."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hw_score_sim import layout_quirks, profile_resolver, realism_bench, renderer, stroke_engine


def test_v0101_warm_iron_gall_chroma_and_bold_stroke_body() -> None:
    """apply_scan_ink_profile preserves warm iron-gall R>G>B chroma even from neutral black base inks."""
    ink_ybs: list[float] = []
    paper_rgs: list[float] = []
    lums: list[float] = []
    for i in range(50):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"v0101_style_{i:02d}",
                "era": "classical",
                "ink_rgb": (0.08, 0.08, 0.08),
                "staff_ink_rgb": (0.14, 0.14, 0.14),
                "ink_var": 0.22,
            },
            bold=0.65,
        )
        r, g, b = st["ink_rgb"]
        assert r > g > b, f"Expected warm iron-gall R>G>B even from neutral base, got {(r, g, b)}"
        ink_yb = 0.5 * (r + g) - b
        ink_ybs.append(ink_yb)
        ink_lum = 0.299 * r + 0.587 * g + 0.114 * b
        lums.append(ink_lum)

        sr, sg, sb = st["staff_ink_rgb"]
        staff_lum = 0.299 * sr + 0.587 * sg + 0.114 * sb
        assert abs(staff_lum - ink_lum) < 0.045, f"Staff/ink luminance parity drifted: {abs(staff_lum - ink_lum):.4f}"

        pr, pg, pb = st["paper_rgb"]
        assert pr > pg > pb
        paper_rgs.append(pr - pg)

        assert 1.30 <= float(st["stroke_scale"]) <= 1.64
        assert 1.04 <= float(st["notehead_scale"]) <= 1.24
        assert 0.104 <= float(st["staff_line_width_ratio"]) <= 0.136
        assert float(st["ink_pooling"]) >= 0.50
        assert float(st["ink_var"]) <= 0.09
        assert 0.055 <= float(st["paper_illum_grad"]) <= 0.100
        assert 0.076 <= float(st["paper_mottle"]) <= 0.112

        # Idempotent on re-application
        st2 = profile_resolver.apply_scan_ink_profile(st, bold=0.65)
        assert st2["ink_rgb"] == st["ink_rgb"]
        assert st2["staff_ink_rgb"] == st["staff_ink_rgb"]
        assert st2["paper_rgb"] == st["paper_rgb"]

    assert float(np.mean(ink_ybs)) >= 0.060, f"Expected warm iron-gall mean ink_yb >= 0.060, got {np.mean(ink_ybs):.4f}"
    assert float(np.mean(paper_rgs)) >= 0.032, f"Expected warm rose-ochre mean paper R-G >= 0.032, got {np.mean(paper_rgs):.4f}"
    assert 0.085 <= float(np.mean(lums)) <= 0.165


def test_v0101_capillary_drying_texture_in_dark_cores_zero_mean() -> None:
    """Pre-PSF capillary tile & post-PSF ink-coupled drying texture boost 2-4 px ink variance without macro drift."""
    tile = stroke_engine._generate_capillary_pool_tile(np.random.default_rng(101), tile_size=256)
    assert tile.shape == (256, 256)
    assert abs(float(tile.mean())) < 0.02
    assert 0.65 <= float(tile.std()) <= 0.90

    # Synthesize a dark ink patch over warm paper and verify post-PSF capillary drying texture
    buf = np.full((256, 256, 3), [0.89, 0.84, 0.74], dtype=np.float32)
    buf[48:208, 48:208, :] = np.array([0.16, 0.11, 0.06], dtype=np.float32)
    before_mean = float(buf[64:192, 64:192].mean())
    renderer._apply_optical_scanner_mtf(buf, sigma=0.70, grain_sigma=0.015, rng=np.random.default_rng(202))
    after_mean = float(buf[64:192, 64:192].mean())
    assert abs(after_mean - before_mean) < 0.015, f"Capillary drying shifted macro ink mean: {after_mean - before_mean:+.4f}"

    im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    g = np.asarray(im.convert("L"), dtype=np.float64) / 255.0
    gp = Image.fromarray((g * 255.0).round().astype(np.uint8), mode="L")
    b1 = np.asarray(gp.filter(ImageFilter.BoxBlur(1)), dtype=np.float64) / 255.0
    b2 = np.asarray(gp.filter(ImageFilter.BoxBlur(2)), dtype=np.float64) / 255.0
    b4 = np.asarray(gp.filter(ImageFilter.BoxBlur(4)), dtype=np.float64) / 255.0
    s2 = float(np.abs(b1 - b2)[64:192, 64:192].mean())
    s4 = float(np.abs(b2 - b4)[64:192, 64:192].mean())
    assert s2 > 0.0065, f"Expected strong 2 px capillary drying texture (>0.0065), got {s2:.5f}"
    assert s4 > 0.0055, f"Expected strong 4 px capillary drying texture (>0.0055), got {s4:.5f}"


def test_v0101_modern_frac_cli_and_mixing(tmp_path: Path) -> None:
    """realism_bench --modern-frac defaults to 0.0 and cleanly mixes archival + modern sim directories."""
    real_dir = tmp_path / "real"
    arch_dir = tmp_path / "arch"
    mod_dir = tmp_path / "mod"
    out_dir = tmp_path / "out"
    for d in (real_dir, arch_dir, mod_dir):
        d.mkdir()

    def _make_sheet(seed: int, rgb_base: tuple[int, int, int]) -> Image.Image:
        r_loc = np.random.default_rng(seed)
        base = np.array(rgb_base, dtype=np.float32)
        arr = np.clip(base[None, None, :] + r_loc.normal(0.0, 4.0, size=(384, 384, 3)), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        dr = ImageDraw.Draw(im)
        for s in range(4):
            y0 = 40 + s * 84
            for k in range(5):
                dr.line([(24, y0 + k * 9), (360, y0 + k * 9)], fill=(35, 30, 24), width=1)
            for x in range(48, 340, 32):
                dr.ellipse([(x - 4, y0 + 8), (x + 4, y0 + 16)], fill=(25, 20, 16))
                dr.line([(x + 4, y0 + 12), (x + 4, y0 - 10)], fill=(25, 20, 16), width=2)
        return im

    for i in range(6):
        _make_sheet(100 + i, (232, 222, 198) if i < 3 else (246, 246, 246)).save(real_dir / f"realms{i}_p0.png")
        _make_sheet(200 + i, (232, 222, 198)).save(arch_dir / f"archms{i}_p0.png")
        _make_sheet(300 + i, (246, 246, 246)).save(mod_dir / f"modern_pencil_hb_ms{i}_p0.png")

    # Parser default check
    parser = realism_bench._build_arg_parser()
    parsed = parser.parse_args(["--real-dir", str(real_dir), "--sim-dir", str(arch_dir), "--out-dir", str(out_dir)])
    assert parsed.modern_frac == 0.0
    assert parsed.modern_sim_dir is None

    rep = realism_bench.run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=arch_dir,
        modern_sim_dir=mod_dir,
        modern_frac=0.5,
        out_dir=out_dir,
        max_pages=6,
        patches_per_page=2,
        epochs=1,
        folds=3,
        device="cpu",
        scan_only=True,
        patch_views=[],
        skip_fullpage=True,
        seed=42,
    )
    assert rep["config"]["modern_frac"] == 0.5
    assert rep["summary"]["round_scorecard"]["modern_frac"] == 0.5
    assert rep["config"]["n_sim_pages"] == 6
    assert rep["config"]["n_sim_groups"] == 6
