"""Unit tests for v0.10.6 directional capillary bleed, 1.6x archival laid-wire anisotropy & warm ochre rag tint."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, modern_presets, profile_resolver, realism_bench, renderer


def test_v0106_directional_capillary_bleed_wicks_further_horizontally() -> None:
    """Pre-PSF capillary bleed is directionally anisotropic along horizontal laid fibers (sigma_x=1.25 > sigma_y=0.90)."""
    bg = np.array([0.92, 0.87, 0.78], dtype=np.float32)
    ink = np.array([0.12, 0.09, 0.06], dtype=np.float32)

    buf = np.broadcast_to(bg, (64, 64, 3)).copy()
    # Isolated 3x3 dark ink dot at center
    buf[31:34, 31:34, :] = ink
    renderer._apply_optical_scanner_mtf(
        buf, sigma=0.0, grain_sigma=0.0, rng=np.random.default_rng(106), capillary_bleed=0.15
    )

    # 2 px horizontally from dot edge (x=29, y=32) should wick darker than 2 px vertically (x=32, y=29)
    h_wick = float(bg[0] - buf[32, 29, 0])
    v_wick = float(bg[0] - buf[29, 32, 0])
    assert h_wick > v_wick > 0.0, f"Expected horizontal wicking > vertical wicking: h={h_wick:.5f} vs v={v_wick:.5f}"

    # Pure paper remains bit-identical
    pure = np.broadcast_to(bg, (32, 32, 3)).copy()
    pure_ref = pure.copy()
    renderer._apply_optical_scanner_mtf(
        pure, sigma=0.0, grain_sigma=0.0, rng=np.random.default_rng(106), capillary_bleed=0.15
    )
    assert np.allclose(pure, pure_ref, atol=1e-6)


def test_v0106_archival_laid_wire_boost_and_modern_stationery_zero() -> None:
    """1.6x archival laid-wire boost strengthens bg_fft_hv_aniso on rag paper while staying near-zero on modern paper."""
    paper_style = {
        "paper_rgb": (0.90, 0.84, 0.73),
        "paper_grain": 0.055,
        "paper_mottle": 0.105,
        "paper_mottle_lum_scale": 0.90,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    base = layout_quirks.make_manuscript_paper(512, 512, paper_style, np.random.default_rng(106))
    buf_v0105 = base.copy()
    buf_v0106 = base.copy()

    renderer._apply_optical_scanner_mtf(
        buf_v0105, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(106), laid_wire_amp=0.0070
    )
    renderer._apply_optical_scanner_mtf(
        buf_v0106, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(106), laid_wire_amp=0.0112
    )

    def _hv_aniso(buf: np.ndarray) -> float:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (256, 256), Image.Resampling.LANCZOS
        )
        return float(realism_bench.extract_patch_bg_paper_spectrum(im)[2])

    aniso_05 = _hv_aniso(buf_v0105)
    aniso_06 = _hv_aniso(buf_v0106)
    assert aniso_06 > aniso_05 + 0.06, f"Expected 1.6x laid-wire boost to raise bg_fft_hv_aniso: {aniso_05:.3f} -> {aniso_06:.3f}"

    # Crisp modern stationery keeps paper_mottle <= 0.040 -> near-zero laid_wire_amp
    for name in modern_presets.MODERN_PRESET_NAMES:
        if name == "modern_tablet_stylus":
            continue
        st = modern_presets.get_modern_preset(name, jitter=False)
        assert float(st["optical_capillary_bleed"]) == 0.09
        mottle_v = float(st.get("paper_mottle", 0.0))
        arch_frac = float(np.clip((mottle_v - 0.035) / 0.065, 0.0, 1.0))
        assert arch_frac <= 0.10


def test_v0106_warm_oxidized_ochre_rag_tint_archival_and_modern() -> None:
    """Archival scan_ink_profile and 20c aged modern presets exhibit warm oxidized red-ochre/buff rag chroma."""
    arch_rg: list[float] = []
    arch_yb: list[float] = []
    for idx in range(60):
        st = profile_resolver.apply_scan_ink_profile({"name": f"scribe_{idx}", "era": "classical"})
        r, g, b = st["paper_rgb"]
        arch_rg.append(r - g)
        arch_yb.append(0.5 * (r + g) - b)

    assert 0.038 <= float(np.mean(arch_rg)) <= 0.095, f"Archival mean R-G out of warm ochre band: {np.mean(arch_rg):.4f}"
    assert 0.095 <= float(np.mean(arch_yb)) <= 0.145, f"Archival mean Y-B out of warm buff band: {np.mean(arch_yb):.4f}"

    mod_rg: list[float] = []
    mod_yb: list[float] = []
    for seed in range(100):
        st = modern_presets.sample_modern_preset(seed=seed, jitter=True)
        r, g, b = st["paper_rgb"]
        mod_rg.append(r - g)
        mod_yb.append(0.5 * (r + g) - b)

    assert float(np.mean(mod_rg)) >= 0.014, f"Modern mean R-G too cool: {np.mean(mod_rg):.4f}"
    assert float(np.mean(mod_yb)) >= 0.040, f"Modern mean Y-B too cool: {np.mean(mod_yb):.4f}"
