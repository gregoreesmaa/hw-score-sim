"""Unit tests for Topology-Locked Pre-Composite Ribbon Ductus & Beer-Lambert seam."""

from __future__ import annotations

import pathlib

import numpy as np
from PIL import Image

import hw_score_sim as hss
from hw_score_sim import ribbon_ductus as rd
from hw_score_sim.stroke_engine import StrokeCanvas

_MINIMAL_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>3</duration><type>quarter</type><dot/>
        <notations><articulations><staccato/></articulations></notations>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>1</duration><type>eighth</type>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <accidental>sharp</accidental>
      </note>
      <note>
        <pitch><step>C</step><octave>6</octave></pitch>
        <duration>2</duration><type>quarter</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _synthetic_notation_field(h: int = 128, w: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic D_0 with 5 staff lines, 2 stacked beams (2px gap), and micro dots."""
    d_0 = np.zeros((h, w), dtype=np.float32)
    micro = np.zeros((h, w), dtype=bool)
    # 5 thin horizontal staff lines (1 px thick, sp=10)
    for k in range(5):
        y = 30 + k * 10
        d_0[y, 10 : w - 10] = 0.85
    # Thick notehead + stem
    d_0[48:55, 42:52] = 1.60
    d_0[22:50, 50:52] = 1.50
    # Two stacked horizontal beams with a 2 px vertical background gap (y=24..25)
    d_0[20:24, 52:105] = 1.55
    d_0[26:30, 52:105] = 1.55
    # Micro dots: 1x1, 2x2, 3x3 staccato / augmentation dots
    d_0[92, 35] = 1.10
    micro[92, 35] = True
    d_0[94:96, 65:67] = 1.25
    micro[94:96, 65:67] = True
    d_0[96:99, 95:98] = 1.35
    micro[96:99, 95:98] = True
    # Thin 1px ledger tick
    d_0[108, 120:130] = 0.90
    micro[108, 120:130] = True
    return d_0, micro


def _make_ctx(d_0: np.ndarray, micro: np.ndarray, sp: float = 10.0, seed: int = 7, strength: float = 0.85) -> rd.PreCompositeInkContext:
    h, w = d_0.shape
    r = rd.compute_ribbon_radius_px(sp)
    omega = rd.binary_dilate_disk_np(d_0 > 1e-4, r)
    paper = np.full((h, w, 3), 0.93, dtype=np.float32)
    spec = np.ones((h, w, 3), dtype=np.float32)
    return rd.PreCompositeInkContext(
        sp=float(sp),
        seed=int(seed),
        style={},
        paper_rgb=paper,
        spectral_profile=spec,
        ribbon_radius_px=r,
        micro_mask=micro,
        ribbon_mask=omega,
        strength=float(strength),
    )


def test_compute_ribbon_radius_px_bounds() -> None:
    assert rd.compute_ribbon_radius_px(4.0) == 0
    assert rd.compute_ribbon_radius_px(6.5) == 1
    assert rd.compute_ribbon_radius_px(9.0) == 1
    assert rd.compute_ribbon_radius_px(10.0) == 2
    assert rd.compute_ribbon_radius_px(13.6) == 2
    assert rd.compute_ribbon_radius_px(14.0) == 3
    assert rd.compute_ribbon_radius_px(28.0) == 3
    for sp in (6.5, 8.0, 9.5, 11.0, 14.0, 20.0):
        r = rd.compute_ribbon_radius_px(sp)
        assert r <= min(3, 0.22 * sp + 1e-9)


def test_hard_support_lock_zero_bg_blobs_procedural_and_adversarial() -> None:
    d_0, micro = _synthetic_notation_field()
    ctx = _make_ctx(d_0, micro, sp=10.0, seed=101, strength=1.0)
    d_out, diag = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx, return_diagnostics=True)
    assert diag["bg_spurious_blobs"] == 0
    assert diag["erased_micro_components"] == 0
    assert float(np.max(d_out[~ctx.ribbon_mask])) == 0.0
    assert float(np.max(np.abs(d_out - d_0))) > 0.05

    # Adversarial external modulator spraying spurious blobs across blank background.
    d_adv = d_0.copy()
    d_adv[5:10, 5:10] = 2.0
    d_adv[115:122, 130:145] = 1.8
    d_locked = rd.enforce_ribbon_topology_lock(d_0, d_adv, micro, sp=10.0, ribbon_mask=ctx.ribbon_mask)
    _, n_bg = rd.label_connected_components_np((d_locked > 1e-4) & (~ctx.ribbon_mask))
    assert n_bg == 0
    assert float(np.max(d_locked[5:10, 5:10])) == 0.0
    assert float(np.max(d_locked[115:122, 130:145])) == 0.0


def test_micro_component_floor_zero_erased_even_against_all_zero_modulator() -> None:
    d_0, _micro = _synthetic_notation_field()
    eff_micro = rd.detect_micro_components_np(d_0, sp=10.0, explicit_micro_mask=None)
    # Untagged 1x1, 2x2, 3x3 dots MUST be auto-detected by local density fallback.
    assert bool(eff_micro[92, 35])
    assert bool(np.all(eff_micro[94:96, 65:67]))
    assert bool(np.all(eff_micro[96:99, 95:98]))

    # Adversarial all-zero eraser modulator.
    d_zero = np.zeros_like(d_0)
    cfg = rd.RibbonDuctusConfig(strength=1.0)
    d_locked = rd.enforce_ribbon_topology_lock(d_0, d_zero, eff_micro, sp=10.0, config=cfg)
    assert int(np.sum(eff_micro & (d_locked <= cfg.d_support_eps))) == 0
    assert int(np.sum((d_0 > cfg.d_support_eps) & (d_locked <= cfg.d_support_eps))) == 0
    assert float(d_locked[92, 35]) >= 0.88 * float(d_0[92, 35]) - 1e-6


def test_homeomorphic_warp_and_zero_pitch_drift() -> None:
    d_0, micro = _synthetic_notation_field()
    sp = 10.0
    ctx = _make_ctx(d_0, micro, sp=sp, seed=42, strength=1.0)
    d_out, diag = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx, return_diagnostics=True)
    assert diag["min_det_j"] > 0.0
    assert diag["max_uy_px"] <= 0.15 * sp + 1e-5
    assert diag["max_uy_micro_px"] <= 0.04 * sp + 1e-5

    # Check centroid Y drift on the 2x2 dot and 3x3 dot.
    ys, _ = np.indices(d_0.shape)
    for y0, y1, x0, x1 in ((93, 97, 64, 68), (95, 100, 94, 99)):
        w0 = d_0[y0:y1, x0:x1]
        w1 = d_out[y0:y1, x0:x1]
        cy0 = float(np.sum(ys[y0:y1, x0:x1] * w0) / np.sum(w0))
        cy1 = float(np.sum(ys[y0:y1, x0:x1] * w1) / np.sum(w1))
        assert abs(cy1 - cy0) < 0.05 * sp


def test_20_plus_staff_beam_gap_preserved() -> None:
    sp = 6.5
    d_0 = np.zeros((64, 120), dtype=np.float32)
    micro = np.zeros((64, 120), dtype=bool)
    # Tight 2-beam stack separated by a 2px gap (y=30..31) at 20-52 staff scale (sp=6.5)
    d_0[26:30, 15:105] = 1.50
    d_0[32:36, 15:105] = 1.50
    ctx = _make_ctx(d_0, micro, sp=sp, seed=77, strength=1.0)
    d_out, diag = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx, return_diagnostics=True)
    assert diag["ribbon_radius_px"] == 1
    assert diag["ribbon_radius_px"] <= min(3, 0.22 * sp + 1e-9)
    # Inter-beam gap rows MUST stay unbridged (0.0 optical density).
    assert float(np.max(d_out[30:32, 18:102])) == 0.0


def test_determinism_cross_seed_variance_and_disabled_identity() -> None:
    d_0, micro = _synthetic_notation_field()
    ctx_a = _make_ctx(d_0, micro, sp=10.0, seed=123, strength=0.7)
    ctx_b = _make_ctx(d_0, micro, sp=10.0, seed=123, strength=0.7)
    ctx_c = _make_ctx(d_0, micro, sp=10.0, seed=456, strength=0.7)
    out_a = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx_a)
    out_b = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx_b)
    out_c = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx_c)
    assert np.array_equal(out_a, out_b)
    assert float(np.max(np.abs(out_a - out_c))) > 1e-3

    ctx_off = _make_ctx(d_0, micro, sp=10.0, seed=123, strength=0.0)
    out_off = rd.apply_ribbon_ductus_modulator(d_0, micro, ctx_off)
    assert np.array_equal(out_off, d_0)


def test_stroke_canvas_pre_composite_seam_and_chromatic_preservation() -> None:
    paper = np.full((80, 100, 3), [0.92, 0.87, 0.76], dtype=np.float32)
    canvas = StrokeCanvas(
        100, 80, bg_rgb=(0.92, 0.87, 0.76), rng=np.random.default_rng(9), init_buf=paper.copy(),
        pre_composite_ink_field=True, track_micro_mask=True,
    )
    sepia = np.array([0.30, 0.21, 0.14], dtype=np.float32)
    patch = np.ones((8, 24), dtype=np.float32)
    canvas.composite_patch(20, 20, 44, 28, patch, sepia)
    with canvas.micro_component_scope():
        canvas.composite_patch(60, 50, 62, 52, np.ones((2, 2), dtype=np.float32), sepia)
    assert bool(np.all(canvas.micro_mask[50:52, 60:62]))

    called = {"count": 0}

    def _hook(d0: np.ndarray, m: np.ndarray, ctx: rd.PreCompositeInkContext) -> np.ndarray:
        called["count"] += 1
        assert bool(np.all(m[50:52, 60:62]))
        bad = d0.copy()
        bad[5:10, 5:10] = 2.5  # Attempt illegal bg blob
        bad[50:52, 60:62] = 0.0  # Attempt illegal micro-dot erase
        return bad

    diag = canvas.finalize_pre_composite(modulator=_hook, sp=10.0, seed=9, enforce_lock=True)
    assert called["count"] == 1
    assert diag["bg_spurious_blobs"] == 0
    assert diag["erased_micro_components"] == 0
    # Background pixel stays exact paper color; ink stays warm sepia (R > G > B).
    assert np.allclose(canvas.buf[7, 7], paper[7, 7], atol=1e-4)
    ink_px = canvas.buf[24, 30]
    assert ink_px[0] > ink_px[1] > ink_px[2]


def test_beer_lambert_separator_round_trip() -> None:
    rng = np.random.default_rng(17)
    h, w = 96, 128
    yy, xx = np.indices((h, w), dtype=np.float32)
    paper = np.stack([
        0.92 - 0.08 * (xx / w),
        0.87 - 0.07 * (xx / w),
        0.78 - 0.06 * (yy / h),
    ], axis=2).astype(np.float32)
    d_true = np.zeros((h, w), dtype=np.float32)
    d_true[30:32, 10:110] = 1.1
    d_true[55, 64] = 1.4  # 1x1 micro dot
    spec = np.array([0.85, 1.00, 1.15], dtype=np.float32)
    img = rd.recomposite_beer_lambert(paper, d_true, spec)

    sep = rd.separate_beer_lambert_manuscript(img, sp=10.0, noise_floor=0.01)
    recon = rd.recomposite_beer_lambert(sep["paper_rgb"], sep["D_ink"], sep["spectral_profile"])
    rmse = float(np.sqrt(np.mean((recon - img) ** 2)))
    assert rmse < 0.015
    assert float(sep["D_ink"][55, 64]) > 0.5
    assert float(rng.random()) >= 0.0


def test_hwm_autograph_pack_and_render_hook_end_to_end(tmp_path: pathlib.Path) -> None:
    assert len(hss.list_styles()) == 239
    xml_path = tmp_path / "mini.musicxml"
    xml_path.write_text(_MINIMAL_MUSICXML, encoding="utf-8")

    for name in (
        "autograph_classical_sepia_quartet",
        "autograph_french_impressionist_pencil",
        "autograph_romantic_dense_ledger",
        "autograph_20c_modern_fineliner_conductor",
        "autograph_20c_rehearsal_ballpoint",
    ):
        st = hss.get_style(name)
        assert float(st.get("ribbon_ductus_strength", 0.0)) > 0.0

    out_png = tmp_path / "autograph.png"
    gt = hss.render_score_handwritten(
        xml_path, "autograph_classical_sepia_quartet", out_png, seed=42, page_w=900, page_h=600
    )
    assert out_png.is_file()
    assert gt["ribbon_ductus"]["active"] is True
    assert gt["ribbon_ductus"]["bg_spurious_blobs"] == 0
    assert gt["ribbon_ductus"]["erased_micro_components"] == 0

    # Disabled default style produces zero ribbon_ductus key and identical PNG across calls.
    out_d1 = tmp_path / "d1.png"
    out_d2 = tmp_path / "d2.png"
    gt_d1 = hss.render_score_handwritten(xml_path, "mozart_flowing_cursive", out_d1, seed=42, page_w=900, page_h=600)
    hss.render_score_handwritten(xml_path, "mozart_flowing_cursive", out_d2, seed=42, page_w=900, page_h=600)
    assert "ribbon_ductus" not in gt_d1
    assert out_d1.read_bytes() == out_d2.read_bytes()

    # External RibbonFlow-S2R hook via render_sample.
    seen = {"called": False}

    def _ext_hook(d0: np.ndarray, micro: np.ndarray, ctx: rd.PreCompositeInkContext) -> np.ndarray:
        seen["called"] = True
        assert d0.ndim == 2 and micro.shape == d0.shape and ctx.ribbon_radius_px >= 1
        return d0

    sample = hss.render_sample(
        xml_path, "mozart_flowing_cursive", seed=42, page_w=900, page_h=600,
        pre_composite_modulator=_ext_hook,
    )
    assert seen["called"] is True
    assert isinstance(sample.image, Image.Image)


def test_no_em_dash_in_ribbon_ductus_and_tests() -> None:
    repo = pathlib.Path(__file__).resolve().parent.parent
    for rel in (
        "src/hw_score_sim/ribbon_ductus.py",
        "src/hw_score_sim/style_packs/hwm_autograph_pack.json",
        "tests/test_ribbon_ductus.py",
    ):
        assert "\u2014" not in (repo / rel).read_text(encoding="utf-8"), f"U+2014 found in {rel}"
