"""Unit tests for v0.9.9 multi-archive paper chroma, copy-stand illumination, rag anisotropy & Probe C6."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hw_score_sim import layout_quirks, profile_resolver, realism_bench


def test_archival_paper_chroma_distribution_and_idempotence() -> None:
    """apply_scan_ink_profile spans neutral/cool-ivory (~28%) through warm aged rag while keeping R>G>B."""
    yb_vals: list[float] = []
    neutral_count = 0
    warm_count = 0
    for i in range(60):
        st = profile_resolver.apply_scan_ink_profile(
            {
                "name": f"archive_style_{i:02d}",
                "era": "classical",
                "paper_type": "bright_white",
                "ink_rgb": (0.28, 0.22, 0.16),
                "staff_ink_rgb": (0.45, 0.38, 0.30),
            },
            bold=0.65,
        )
        r, g, b = st["paper_rgb"]
        assert r > g > b, f"Expected R>G>B paper tone, got {(r, g, b)}"
        assert st["paper_type"] is None
        yb = 0.5 * (r + g) - b
        yb_vals.append(yb)
        if yb < 0.07:
            neutral_count += 1
        elif yb >= 0.12:
            warm_count += 1

        # Re-application after paper_type injection still clears paper_type and stays bounded
        st_dirty = {**st, "paper_type": "bright_white"}
        st_again = profile_resolver.apply_scan_ink_profile(st_dirty, bold=0.65)
        assert st_again["paper_type"] is None
        assert st_again["paper_rgb"] == st["paper_rgb"]

    mean_yb = float(np.mean(yb_vals))
    std_yb = float(np.std(yb_vals))
    assert 0.075 <= mean_yb <= 0.145, f"Expected multi-archive mean paper_yb in [0.075, 0.145], got {mean_yb:.4f}"
    assert std_yb >= 0.032, f"Expected broad archival paper_yb std >= 0.032, got {std_yb:.4f}"
    assert neutral_count >= 10, f"Expected >= 10/60 neutral/cool-ivory styles, got {neutral_count}"
    assert warm_count >= 10, f"Expected >= 10/60 warm aged rag styles, got {warm_count}"


def test_copy_stand_illumination_gradient_and_midscale_mottle() -> None:
    """paper_illum_grad and calibrated rag mottling lift bg_illum_grad_mag, bg_mottle_s16_std & paper_yb_std."""
    st = profile_resolver.apply_scan_ink_profile({"name": "copystand_01", "era": "romantic"}, bold=0.60)
    assert 0.035 <= float(st["paper_illum_grad"]) <= 0.090
    assert 0.065 <= float(st["paper_mottle"]) <= 0.100
    assert 0.050 <= float(st["paper_grain"]) <= 0.085

    base_cfg = {
        "paper_rgb": (0.89, 0.84, 0.74),
        "paper_grain": 0.065,
        "paper_mottle": 0.082,
        "paper_vignette_scale": 0.74,
        "paper_mottle_lum_scale": 0.82,
        "bleed_through": 0.0,
    }
    p_no_grad = layout_quirks.make_manuscript_paper(
        384, 384, {**base_cfg, "paper_illum_grad": 0.0}, rng=np.random.default_rng(19)
    )
    p_grad = layout_quirks.make_manuscript_paper(
        384, 384, {**base_cfg, "paper_illum_grad": 0.065}, rng=np.random.default_rng(19)
    )

    def _c4(arr: np.ndarray) -> np.ndarray:
        im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        return realism_bench.extract_patch_color_illumination(im)

    v0 = _c4(p_no_grad)
    v1 = _c4(p_grad)
    assert float(v1[4]) > float(v0[4]) * 1.15, f"Expected paper_illum_grad to lift bg_illum_grad_mag: {v1[4]:.6f} vs {v0[4]:.6f}"
    assert float(v1[5]) > 0.0020, f"Expected mid-scale rag mottling bg_mottle_s16_std > 0.0020, got {v1[5]:.6f}"
    assert float(v1[1]) > 0.0030, f"Expected rag chroma variation paper_yb_std > 0.0030, got {v1[1]:.6f}"


def test_balanced_paper_anisotropy_and_staff_darkness_parity() -> None:
    """Balanced laid/woven rag grain avoids extreme horizontal stripe anisotropy and aligns staff-to-glyph darkness."""
    paper = layout_quirks.make_manuscript_paper(
        384,
        384,
        {
            "paper_rgb": (0.90, 0.85, 0.75),
            "paper_grain": 0.068,
            "paper_mottle": 0.082,
            "paper_vignette_scale": 0.74,
            "paper_mottle_lum_scale": 0.82,
            "paper_illum_grad": 0.055,
            "bleed_through": 0.0,
        },
        rng=np.random.default_rng(42),
    )
    im = Image.fromarray((np.clip(paper, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    c2 = realism_bench.extract_patch_micro_physics(im)
    paper_grain_aniso = float(c2[9])
    assert abs(paper_grain_aniso) < 0.12, f"Expected gentle pure-paper anisotropy |aniso| < 0.12, got {paper_grain_aniso:.4f}"

    st = profile_resolver.apply_scan_ink_profile(
        {"name": "parity_01", "era": "classical", "ink_rgb": (0.28, 0.22, 0.16), "staff_ink_rgb": (0.45, 0.38, 0.30)},
        bold=0.70,
    )
    ink_lum = 0.299 * st["ink_rgb"][0] + 0.587 * st["ink_rgb"][1] + 0.114 * st["ink_rgb"][2]
    staff_lum = 0.299 * st["staff_ink_rgb"][0] + 0.587 * st["staff_ink_rgb"][1] + 0.114 * st["staff_ink_rgb"][2]
    assert abs(staff_lum - ink_lum) < 0.06, f"Expected tight staff-to-ink darkness parity (<0.06), got {abs(staff_lum - ink_lum):.4f}"
    assert 0.080 <= float(st["staff_line_width_ratio"]) <= 0.112
    assert float(st["ink_var"]) <= 0.11


def test_probe_c6_bg_paper_spectrum_and_combined_v2(tmp_path: Path) -> None:
    """Probe C6 (6 dims) and C_all_v2 (95 dims) run cleanly and preserve backwards-compatible C..C5 & C_all (83 dims)."""
    assert len(realism_bench.PATCH_BG_PAPER_SPECTRUM_FEATURE_SPEC) == 6
    assert len(realism_bench.COMBINED_MULTI_PROBE_FEATURE_SPEC) == 83
    assert len(realism_bench.COMBINED_MULTI_PROBE_V2_FEATURE_SPEC) == 95

    rng = np.random.default_rng(123)
    # Build an isotropic noisy paper patch vs a horizontally-banded laid-wire paper patch
    iso = np.clip(0.88 + rng.normal(0.0, 0.025, size=(256, 256, 3)), 0.0, 1.0)
    striped = iso.copy()
    row_bands = rng.normal(0.0, 0.045, size=(256, 1, 1))
    striped = np.clip(striped + row_bands, 0.0, 1.0)

    v_iso = realism_bench.extract_patch_bg_paper_spectrum(
        Image.fromarray((iso * 255.0).round().astype(np.uint8), mode="RGB")
    )
    v_str = realism_bench.extract_patch_bg_paper_spectrum(
        Image.fromarray((striped * 255.0).round().astype(np.uint8), mode="RGB")
    )
    assert v_iso.shape == (6,) and np.all(np.isfinite(v_iso))
    assert v_str.shape == (6,) and np.all(np.isfinite(v_str))
    # Horizontal stripes put vertical frequency energy into bg_fft_hv_aniso (idx 2)
    assert float(v_str[2]) > float(v_iso[2]) + 0.25

    # Mini end-to-end benchmark smoke verifying report.json keys
    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_sheet(seed: int, warm: bool) -> Image.Image:
        r_loc = np.random.default_rng(seed)
        base = np.array([232, 222, 198] if warm else [242, 240, 234], dtype=np.float32)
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
        _make_sheet(100 + i, warm=True).save(real_dir / f"realms{i}_p0.png")
        _make_sheet(200 + i, warm=False).save(sim_dir / f"simms{i}_p0.png")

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
    assert "patch_bg_paper_spectrum" in rep["probes"]
    assert "combined_multi_probe_v2" in rep["probes"]
    assert rep["probes"]["combined_multi_probe"]["embedding_dim"] == 83
    assert rep["probes"]["combined_multi_probe_v2"]["embedding_dim"] == 95
    assert "auc_patch_bg_paper_spectrum" in rep["summary"]
    assert "auc_combined_multi_probe_v2" in rep["summary"]
    assert "top10_cross_probe_features_v2" in rep["summary"]
