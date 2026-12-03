"""Unit tests for v0.10.0 bold ink mass, 2-4 px quill pooling, paper R-G chroma & round_scorecard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hw_score_sim import layout_quirks, profile_resolver, realism_bench, stroke_engine


def test_bold_archival_ink_and_staff_width_restoration() -> None:
    """apply_scan_ink_profile restores bold iron-gall ink & fuller staff lines while preserving darkness parity."""
    lums: list[float] = []
    for i in range(40):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"v0100_style_{i:02d}",
                "era": "classical",
                "ink_rgb": (0.28, 0.22, 0.16),
                "staff_ink_rgb": (0.45, 0.38, 0.30),
                "ink_var": 0.24,
            },
            bold=0.65,
        )
        r, g, b = st["ink_rgb"]
        assert r > g > b, f"Expected warm iron-gall R>G>B ink, got {(r, g, b)}"
        assert 0.10 <= r <= 0.32, f"Expected bold warm_r in [0.10, 0.32], got {r:.4f}"
        ink_lum = 0.299 * r + 0.587 * g + 0.114 * b
        sr, sg, sb = st["staff_ink_rgb"]
        staff_lum = 0.299 * sr + 0.587 * sg + 0.114 * sb
        assert 0.08 < (staff_lum - ink_lum) < 0.30, f"Staff/ink contrast out of archival band: {staff_lum - ink_lum:.4f}"
        assert 0.072 <= float(st["staff_line_width_ratio"]) <= 0.140
        assert float(st["ink_var"]) <= 0.22
        assert float(st["ink_pooling"]) >= 0.38
        lums.append(ink_lum)

    mean_lum = float(np.mean(lums))
    assert 0.075 <= mean_lum <= 0.22, f"Expected bold archival ink mean lum in [0.075, 0.22], got {mean_lum:.4f}"


def test_capillary_pool_tile_has_fine_2_4px_energy_and_zero_mean() -> None:
    """Pre-PSF capillary pooling tile provides zero-mean 3-4 px & 8 px interior quill variation."""
    tile = stroke_engine._generate_capillary_pool_tile(np.random.default_rng(77), tile_size=256)
    assert tile.shape == (256, 256)
    assert abs(float(tile.mean())) < 0.02
    assert 0.60 <= float(tile.std()) <= 0.85

    # Measure 2-4 px band-pass energy (difference between 1-px and 2-px box blurs)
    pil_t = Image.fromarray(((tile * 0.5 + 0.5) * 255.0).clip(0, 255).round().astype(np.uint8), mode="L")
    from PIL import ImageFilter

    b1 = np.asarray(pil_t.filter(ImageFilter.BoxBlur(1)), dtype=np.float64) / 255.0
    b2 = np.asarray(pil_t.filter(ImageFilter.BoxBlur(2)), dtype=np.float64) / 255.0
    s2_energy = float(np.abs(b1 - b2).mean())
    assert s2_energy > 0.020, f"Expected strong 2-4 px capillary pooling energy (>0.020), got {s2_energy:.4f}"


def test_paper_rg_chroma_mottle_and_balanced_laid_spectrum() -> None:
    """make_manuscript_paper produces realistic R-G & Y-B rag chroma mottle and balanced laid-wire anisotropy."""
    rgs: list[float] = []
    ybs: list[float] = []
    hv_anisos: list[float] = []
    c2_anisos: list[float] = []
    for seed in range(10, 18):
        paper = layout_quirks.make_manuscript_paper(
            512,
            512,
            {
                "paper_rgb": (0.89, 0.84, 0.74),
                "paper_grain": 0.068,
                "paper_mottle": 0.082,
                "paper_vignette_scale": 0.74,
                "paper_mottle_lum_scale": 0.82,
                "paper_illum_grad": 0.055,
                "bleed_through": 0.0,
            },
            rng=np.random.default_rng(seed),
        )
        im = Image.fromarray((np.clip(paper, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        crop = im.crop((128, 128, 384, 384))
        c6 = realism_bench.extract_patch_bg_paper_spectrum(crop)
        c4 = realism_bench.extract_patch_color_illumination(crop)
        c2 = realism_bench.extract_patch_micro_physics(crop)
        hv_anisos.append(float(c6[2]))
        rgs.append(float(c6[5]))
        ybs.append(float(c4[1]))
        c2_anisos.append(float(c2[9]))

    assert float(np.median(rgs)) >= 0.0055, f"Expected bg_rg_std median >= 0.0055, got {np.median(rgs):.5f}"
    assert float(np.median(ybs)) >= 0.0065, f"Expected paper_yb_std median >= 0.0065, got {np.median(ybs):.5f}"
    assert float(np.median(hv_anisos)) >= 0.18, f"Expected balanced bg_fft_hv_aniso >= 0.18, got {np.median(hv_anisos):.4f}"
    assert float(np.max(np.abs(c2_anisos))) < 0.10, f"C2 paper_grain_aniso regressed: max={np.max(np.abs(c2_anisos)):.4f}"


def test_round_scorecard_summary_block(tmp_path: Path) -> None:
    """run_realism_benchmark emits summary.round_scorecard with C..C6, C_all_v2 & patch_cnn metrics."""
    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_sheet(seed: int, warm: bool) -> Image.Image:
        r_loc = np.random.default_rng(seed)
        base = np.array([232, 222, 198] if warm else [240, 236, 226], dtype=np.float32)
        arr = np.clip(base[None, None, :] + r_loc.normal(0.0, 5.0, size=(384, 384, 3)), 0, 255).astype(np.uint8)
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
        _make_sheet(300 + i, warm=True).save(real_dir / f"realms{i}_p0.png")
        _make_sheet(400 + i, warm=False).save(sim_dir / f"simms{i}_p0.png")

    rep = realism_bench.run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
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
    sc = rep["summary"]["round_scorecard"]
    assert sc["eval_mode"] == "scan_only"
    assert sc["real_source"] == "dir"
    assert sc["n_real_pages"] == 6 and sc["n_sim_pages"] == 6
    for pk in ("C", "C2", "C3", "C4", "C5", "C6", "C_all", "C_all_v2"):
        assert pk in sc["probes"]
        assert 0.0 <= sc["probes"][pk]["auc"] <= 1.0
        assert sc["probes"][pk]["std_fd"] >= 0.0
    assert "patch_cnn" in sc
    assert 0.0 <= sc["mean_c2_to_c6_auc"] <= 1.0
    assert sc["mean_c2_to_c6_std_fd"] >= 0.0
