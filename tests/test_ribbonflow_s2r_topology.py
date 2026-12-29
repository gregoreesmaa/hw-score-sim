"""CPU unit tests for EXP-ITER49-06 RibbonFlow-S2R and 3 algebraic topology locks."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from hw_score_sim import ribbon_ductus as rd
from hw_score_sim.stroke_engine import StrokeCanvas

torch = pytest.importorskip("torch")
from hw_score_sim import ribbonflow_s2r as rf


def _make_ctx(
    d_0: np.ndarray,
    micro: np.ndarray,
    *,
    sp: float = 12.0,
    seed: int = 7,
    strength: float = 1.0,
    ledger_mask: np.ndarray | None = None,
    staff_thin_mask: np.ndarray | None = None,
) -> rd.PreCompositeInkContext:
    h, w = d_0.shape
    r = rd.compute_ribbon_radius_px(sp)
    omega = rd.binary_dilate_disk_np(d_0 > 1e-4, r)
    return rd.PreCompositeInkContext(
        sp=float(sp),
        seed=int(seed),
        style={"era": "19c"},
        paper_rgb=np.full((h, w, 3), 0.93, dtype=np.float32),
        spectral_profile=np.ones((h, w, 3), dtype=np.float32),
        ribbon_radius_px=r,
        micro_mask=micro,
        ribbon_mask=omega,
        strength=float(strength),
        ledger_mask=ledger_mask,
        staff_thin_mask=staff_thin_mask,
    )


def test_counter_aperture_lock_preserves_hollow_notehead_and_accidental_eye() -> None:
    sp = 10.0  # 1.2 * sp^2 = 120 px threshold
    d_0 = np.zeros((64, 80), dtype=np.float32)
    micro = np.zeros((64, 80), dtype=bool)
    # Hollow half-notehead ring enclosing a 6x6 (=36 px <= 120) eye.
    d_0[20:30, 20:30] = 1.4
    d_0[22:28, 22:28] = 0.0
    # Hollow diagonal eye (sharp/natural pocket, 3x3 = 9 px <= 120).
    d_0[40:45, 50:55] = 1.3
    d_0[41:44, 51:54] = 0.0
    # Huge enclosed frame (14x14 = 196 px > 120) should NOT be locked by counter-aperture lock.
    d_0[5:23, 45:63] = 1.2
    d_0[7:21, 47:61] = 0.0

    # Adversarial modulator tries to fill every single hole solid.
    d_cand = d_0.copy()
    d_cand[22:28, 22:28] = 1.2
    d_cand[41:44, 51:54] = 1.2
    d_cand[7:21, 47:61] = 0.8

    d_out = rd.enforce_ribbon_topology_lock(d_0, d_cand, micro, sp=sp)
    # Small enclosed eyes stay strictly 0.0.
    assert float(np.max(d_out[22:28, 22:28])) == 0.0
    assert float(np.max(d_out[41:44, 51:54])) == 0.0
    # Interior border pixel of the > 1.2*sp^2 frame is still permitted (capped at 0.70*local_max).
    assert float(d_out[7, 52]) > 0.0


def test_2d_non_bridging_lock_separates_dots_and_stems_in_all_directions() -> None:
    sp = 12.0  # r = 2
    d_0 = np.zeros((64, 80), dtype=np.float32)
    micro = np.zeros((64, 80), dtype=bool)
    # Two staccato dots with a 1-px horizontal gap (x=12)
    d_0[12:14, 10:12] = 1.3
    d_0[12:14, 13:15] = 1.3
    micro[12:14, 10:12] = True
    micro[12:14, 13:15] = True
    # Two stems with a 2-px horizontal gap (x=32..33)
    d_0[10:35, 30:32] = 1.4
    d_0[10:35, 34:36] = 1.4
    # Two dots with a 1-px diagonal gap
    d_0[42:44, 50:52] = 1.2
    d_0[45:47, 53:55] = 1.2
    # Two stacked dots with a 2-px vertical gap (y=44..45)
    d_0[42:44, 12:14] = 1.2
    d_0[46:48, 12:14] = 1.2
    # Control: 4-px gap (x=62..65), r=2 -> halo bridges forbidden on Voronoi seam
    d_0[15:18, 60:62] = 1.4
    d_0[15:18, 66:68] = 1.4

    _, n_before = rd.label_connected_components_np(d_0 > 1e-4)
    assert n_before == 10

    # Adversarial modulator fills entire omega ribbon solidly.
    r = rd.compute_ribbon_radius_px(sp)
    omega = rd.binary_dilate_disk_np(d_0 > 1e-4, r)
    d_cand = np.where(omega, np.float32(1.5), np.float32(0.0))

    d_out = rd.enforce_ribbon_topology_lock(d_0, d_cand, micro, sp=sp, ribbon_mask=omega)
    _, n_after = rd.label_connected_components_np(d_out > 1e-4)
    assert n_after == n_before
    # Explicit gap checks.
    assert float(np.max(d_out[11:15, 12])) == 0.0
    assert float(np.max(d_out[10:35, 32:34])) == 0.0
    assert float(np.max(d_out[44:46, 12:14])) == 0.0


def test_free_ledger_tip_lock_blocks_extensions_over_1px() -> None:
    sp = 15.0  # r = 3 px so unrestricted ribbon reaches 3 px past tips
    d_0 = np.zeros((48, 64), dtype=np.float32)
    micro = np.zeros((48, 64), dtype=bool)
    ledger = np.zeros((48, 64), dtype=bool)
    # Free horizontal ledger segment y=24, x=20..40 (left tip=20, right tip=40)
    d_0[24, 20:41] = 1.0
    ledger[24, 20:41] = True
    r = rd.compute_ribbon_radius_px(sp)
    assert r == 3
    omega = rd.binary_dilate_disk_np(d_0 > 1e-4, r)
    d_cand = np.where(omega, np.float32(0.9), np.float32(0.0))

    # Graceful no-op when ledger_mask is None: 2-px extension IS permitted.
    d_no_ledger = rd.enforce_ribbon_topology_lock(d_0, d_cand, micro, sp=sp, ribbon_mask=omega, ledger_mask=None)
    assert float(d_no_ledger[24, 18]) > 0.0
    assert float(d_no_ledger[24, 42]) > 0.0

    # With ledger_mask: 1-px past tips (x=19, x=41) permitted, >= 2 px (x<=18, x>=42) strictly 0.0.
    d_locked = rd.enforce_ribbon_topology_lock(d_0, d_cand, micro, sp=sp, ribbon_mask=omega, ledger_mask=ledger)
    assert float(d_locked[24, 19]) > 0.0
    assert float(d_locked[24, 41]) > 0.0
    assert float(np.max(d_locked[:, :19])) == 0.0
    assert float(np.max(d_locked[:, 42:])) == 0.0


def test_front_ink_separator_and_ribbonflow_shapes_bounds_and_params() -> None:
    torch.manual_seed(0)
    sep = rf.FrontInkSeparator(base_ch=32)
    x_rgb = torch.rand((2, 3, 66, 70), dtype=torch.float32)
    era = torch.tensor([0, 3], dtype=torch.long)
    out = sep(x_rgb, era)
    assert out["paper_rgb"].shape == x_rgb.shape
    assert out["d_front_ink"].shape == (2, 1, 66, 70)
    assert out["d_verso"].shape == (2, 1, 66, 70)
    assert out["recon_rgb"].shape == x_rgb.shape
    loss, metrics = rf.beer_lambert_separator_loss(
        out,
        target_rgb=x_rgb,
        target_paper=torch.full_like(x_rgb, 0.9),
        target_d_front=torch.zeros((2, 1, 66, 70)),
        target_d_verso=torch.zeros((2, 1, 66, 70)),
    )
    loss.backward()
    assert np.isfinite(metrics["loss_total"])
    assert sep.log_k_era.grad is not None

    net = rf.RibbonFlowS2RNet()
    n_params = rf.count_parameters(net)
    assert 1_000_000 <= n_params <= 4_500_000, f"Unexpected RibbonFlowS2RNet param count: {n_params}"

    # Verify odd spatial sizes and pitch-safe micro-warp bounds even under large raw weights.
    with torch.no_grad():
        net.warp_head[-1].weight.fill_(0.5)
        net.warp_head[-1].bias.fill_(5.0)
        net.warp_damp_x_logit.fill_(6.0)
        net.warp_damp_y_logit.fill_(6.0)

    sp = 12.0
    d_t = torch.rand((2, 1, 65, 71), dtype=torch.float32)
    t = torch.tensor([0.25, 0.75], dtype=torch.float32)
    clamp_m = torch.zeros((2, 1, 65, 71), dtype=torch.float32)
    clamp_m[:, :, 20:22, :] = 1.0

    v, ux, uy = net(d_t, t, era, sp=sp, clamp_mask=clamp_m, return_warp=True)
    assert v.shape == d_t.shape
    assert ux.shape == d_t.shape
    assert uy.shape == d_t.shape

    # Check exact pitch-safe bounds on staff/ledger/micro and pairwise relative dy.
    uy_staff_max = float(uy[clamp_m > 0.5].abs().max().item())
    uy_rel_max = float((uy.flatten(1).max(dim=1).values - uy.flatten(1).min(dim=1).values).max().item())
    assert uy_staff_max <= 0.04 * sp + 1e-5
    assert uy_rel_max <= 0.08 * sp + 1e-5

    dux_dy, dux_dx = torch.gradient(ux.float(), dim=(-2, -1))
    duy_dy, duy_dx = torch.gradient(uy.float(), dim=(-2, -1))
    det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    assert float(det_j.min().item()) >= 0.55 - 1e-3

    # Backward gradient flow check.
    (v.pow(2).mean() + ux.pow(2).mean() + uy.pow(2).mean()).backward()
    assert net.vel_scale.grad is not None


def test_synth_profile_from_skeleton_and_pre_composite_modulator_invariants() -> None:
    d_1 = np.zeros((64, 80), dtype=np.float32)
    d_1[20, 10:70] = 0.9
    d_1[35:41, 30:40] = 1.6
    d_1[50:52, 55:57] = 1.3
    d_0_hat = rf.synth_profile_from_skeleton(d_1, sp=10.0)
    assert d_0_hat.shape == d_1.shape
    assert d_0_hat.dtype == np.float32
    assert float(np.max(d_0_hat)) > 0.5
    # Micro dot remains represented on same centerline.
    assert float(np.max(d_0_hat[50:52, 55:57])) > 0.5
    # Far background stays zero.
    assert float(np.max(d_0_hat[:10, :10])) == 0.0

    # End-to-end PreCompositeModulator on StrokeCanvas.
    torch.manual_seed(11)
    net = rf.RibbonFlowS2RNet()
    with torch.no_grad():
        net.vel_out.bias.fill_(0.5)  # Force active nonzero velocity output
    mod = rf.RibbonFlowPreCompositeModulator(net, ot_steps=4, device="cpu")

    paper = np.full((64, 80, 3), [0.94, 0.90, 0.82], dtype=np.float32)
    canvas = StrokeCanvas(
        80, 64, bg_rgb=(0.94, 0.90, 0.82), rng=np.random.default_rng(5), init_buf=paper.copy(),
        pre_composite_ink_field=True, track_micro_mask=True,
    )
    ink = np.array([0.22, 0.18, 0.14], dtype=np.float32)
    canvas.composite_patch(10, 20, 70, 22, np.ones((2, 60), dtype=np.float32), ink)
    with canvas.micro_component_scope():
        canvas.composite_patch(30, 40, 32, 42, np.ones((2, 2), dtype=np.float32), ink)
        canvas.composite_patch(33, 40, 35, 42, np.ones((2, 2), dtype=np.float32), ink)

    diag = canvas.finalize_pre_composite(modulator=mod, sp=12.0, seed=5, style={"era": "19c", "ribbon_ductus_strength": 1.0})
    assert diag["active"] is True
    assert diag["bg_spurious_blobs"] == 0
    assert diag["erased_micro_components"] == 0
    assert mod.last_diagnostics["ot_steps"] == 4
    assert mod.last_diagnostics["bg_spurious_blobs"] == 0
    assert mod.last_diagnostics["erased_micro_components"] == 0
    # Background pixel stays exact paper RGB.
    assert np.allclose(canvas.buf[5, 5], paper[5, 5], atol=1e-4)


def test_trainers_dry_run_cli_smoke(tmp_path: pathlib.Path) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["TMP"] = "D:\\tmp"
    env["TEMP"] = "D:\\tmp"
    repo = pathlib.Path(__file__).resolve().parent.parent

    sep_dir = tmp_path / "phase1a"
    r1 = subprocess.run(
        [sys.executable, "-m", "hw_score_sim.train_front_ink_separator", "--out-dir", str(sep_dir), "--dry-run"],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    s1 = json.loads(r1.stdout.strip().splitlines()[-1])
    assert s1["status"] == "ok" and s1["dry_run"] is True
    assert np.isfinite(s1["loss_total"]) and np.isfinite(s1["grad_norm"])
    assert (sep_dir / "separator_ema.pt").is_file()

    rf_dir = tmp_path / "phase1b"
    r2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "hw_score_sim.train_ribbonflow_s2r",
            "--separator-ckpt",
            str(sep_dir / "separator_ema.pt"),
            "--out-dir",
            str(rf_dir),
            "--ot-steps",
            "4",
            "--warped-frame-od-floor",
            "--topology-lock",
            "--dry-run",
        ],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    s2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert s2["status"] == "ok" and s2["dry_run"] is True and s2["ot_steps"] == 4
    assert 1_000_000 <= s2["params"] <= 4_500_000
    assert np.isfinite(s2["loss_ot"]) and np.isfinite(s2["grad_norm"])
    assert (rf_dir / "ribbonflow_s2r_ema.pt").is_file()


def test_stroke_canvas_emits_ledger_and_staff_masks_and_locks_tips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hw_score_sim import stroke_engine as se

    # 1. No-ledger canvas gracefully emits ledger_mask=None while still populating staff_thin_mask.
    paper = np.full((64, 96, 3), [0.94, 0.91, 0.84], dtype=np.float32)
    ink = np.array([0.20, 0.16, 0.12], dtype=np.float32)
    style = {"wobble_px": 0.0, "tremor_px": 0.0, "staff_wobble_px": 0.0, "staff_tremor_px": 0.0, "ink_dropout": 0.0, "grain_strength": 0.0}

    c_no_led = StrokeCanvas(
        96, 64, bg_rgb=(0.94, 0.91, 0.84), rng=np.random.default_rng(1),
        init_buf=paper.copy(), pre_composite_ink_field=True, track_micro_mask=True,
    )
    se.draw_staff_line(c_no_led, 10.0, 86.0, lambda x: np.full_like(x, 20.0, dtype=np.float64), ink, 1.2, style)
    f_no_led = c_no_led.extract_pre_composite_ink_field(sp=15.0)
    assert f_no_led["ledger_mask"] is None
    assert f_no_led["staff_thin_mask"] is not None
    assert int(np.sum(f_no_led["staff_thin_mask"])) > 0

    # 2. Canvas with ledger stroke + staff line populates both masks and invokes compute_ledger_tip_lock_np.
    sp = 15.0  # r = 3 px so unrestricted halo reaches 3 px past ledger tips
    canvas = StrokeCanvas(
        96, 64, bg_rgb=(0.94, 0.91, 0.84), rng=np.random.default_rng(2),
        init_buf=paper.copy(), pre_composite_ink_field=True, track_micro_mask=True,
    )
    se.draw_staff_line(canvas, 8.0, 88.0, lambda x: np.full_like(x, 16.0, dtype=np.float64), ink, 1.2, style)
    led_pts = np.array([[30.0, 42.0], [60.0, 42.0]], dtype=np.float64)
    se.draw_calligraphic_polyline(canvas, led_pts, ink, 1.2, style, kind="ledger")

    seen_calls: list[dict[str, object]] = []
    orig_tip_lock = rd.compute_ledger_tip_lock_np

    def _spy_tip_lock(fg_support: np.ndarray, ledger_mask: np.ndarray | None, radius: int) -> np.ndarray:
        seen_calls.append({"has_ledger": ledger_mask is not None, "ledger_px": int(np.sum(ledger_mask)) if ledger_mask is not None else 0, "radius": int(radius)})
        return orig_tip_lock(fg_support, ledger_mask, radius)

    monkeypatch.setattr(rd, "compute_ledger_tip_lock_np", _spy_tip_lock)
    seen_ctx: dict[str, object] = {}

    def _adv_mod(d_0: np.ndarray, _micro: np.ndarray, ctx: rd.PreCompositeInkContext) -> np.ndarray:
        seen_ctx["ledger_mask"] = ctx.ledger_mask
        seen_ctx["staff_thin_mask"] = ctx.staff_thin_mask
        # Try to flood the entire dilated ribbon (would extend ledger tips by 3 px without lock).
        return np.where(ctx.ribbon_mask, np.maximum(d_0, np.float32(0.9)), np.float32(0.0))

    diag = canvas.finalize_pre_composite(modulator=_adv_mod, sp=sp, seed=2, enforce_lock=True)
    assert diag["active"] is True
    assert diag["bg_spurious_blobs"] == 0
    assert diag["erased_micro_components"] == 0
    assert diag["ledger_pixels"] > 0
    assert diag["staff_thin_pixels"] > 0
    assert seen_ctx["ledger_mask"] is not None
    assert seen_ctx["staff_thin_mask"] is not None
    assert len(seen_calls) == 1
    assert seen_calls[0]["has_ledger"] is True
    assert int(seen_calls[0]["ledger_px"]) > 0
    assert seen_calls[0]["radius"] == 3

    # Verify post-composite optical density stays clean paper >= 2 px left/right of the ledger tips.
    led_m = np.asarray(seen_ctx["ledger_mask"], dtype=bool)
    led_ys, led_xs = np.nonzero(led_m)
    min_x, max_x = int(led_xs.min()), int(led_xs.max())
    y_lo, y_hi = int(led_ys.min()), int(led_ys.max()) + 1
    assert np.allclose(canvas.buf[y_lo:y_hi, : max(0, min_x - 1)], paper[y_lo:y_hi, : max(0, min_x - 1)], atol=1e-3)
    assert np.allclose(canvas.buf[y_lo:y_hi, min(96, max_x + 2) :], paper[y_lo:y_hi, min(96, max_x + 2) :], atol=1e-3)


def test_fullpage_render_emits_ledger_and_staff_masks(tmp_path: pathlib.Path) -> None:
    import hw_score_sim as hss
    from hw_score_sim import ribbon_ductus as rd_mod

    xml_path = tmp_path / "ledger_page.musicxml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>6</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>
""",
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def _inspect_hook(d_0: np.ndarray, _micro: np.ndarray, ctx: rd_mod.PreCompositeInkContext) -> np.ndarray:
        captured["ledger_px"] = int(np.sum(ctx.ledger_mask)) if ctx.ledger_mask is not None else 0
        captured["staff_px"] = int(np.sum(ctx.staff_thin_mask)) if ctx.staff_thin_mask is not None else 0
        return d_0

    hss.render_sample(
        xml_path, "mozart_flowing_cursive", seed=42, page_w=900, page_h=600,
        pre_composite_modulator=_inspect_hook,
    )
    assert int(captured["ledger_px"]) > 0
    assert int(captured["staff_px"]) > 0


def test_eval_ink_refiner_poc_ribbonflow_s2r_dry_run_cli(tmp_path: pathlib.Path) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["TMP"] = "D:\\tmp"
    env["TEMP"] = "D:\\tmp"
    repo = pathlib.Path(__file__).resolve().parent.parent
    out_json = tmp_path / "rf_eval.json"

    res = subprocess.run(
        [
            sys.executable,
            "scripts/eval_ink_refiner_poc.py",
            "--mode",
            "ribbonflow_s2r",
            "--n-pages",
            "2",
            "--compare-procedural-ribbon-ductus",
            "--retrain-ink-bearing-patch16-auc",
            "--hf-upload-eval",
            "dummy/repo:evals/dry_run.json",
            "--out-json",
            str(out_json),
            "--dry-run",
        ],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert out_json.is_file()
    assert payload["mode"] == "ribbonflow_s2r"
    assert payload["dry_run"] is True
    assert payload["n_pages"] == 2
    assert payload["bg_spurious_blobs"] == 0
    assert payload["erased_micro_components"] == 0
    assert 0.0 <= payload["min_fg_pixel_recall"] <= 1.0
    assert payload["uniomr_delta_ser"] is None
    assert payload["uniomr_skipped"] is True
    assert payload["uniomr_token_agreement"]["delta_ser"] is None
    assert payload["uniomr_token_agreement"]["uniomr_skipped"] is True
    assert payload["retrain_ink_bearing_patch16_auc"]["enabled"] is True
    assert payload["hf_upload"]["skipped"] is True
    assert payload["hf_upload"]["uploaded"] is False
    cmp_proc = payload["procedural_ribbon_ductus_comparison"]
    assert cmp_proc["bg_spurious_blobs"] == 0
    assert cmp_proc["erased_micro_components"] == 0
    assert 0.0 <= cmp_proc["min_fg_pixel_recall"] <= 1.0
    assert "delta_vs_procedural" in cmp_proc


def test_no_em_dash_in_ribbonflow_files() -> None:
    repo = pathlib.Path(__file__).resolve().parent.parent
    for rel in (
        "src/hw_score_sim/ribbon_ductus.py",
        "src/hw_score_sim/ribbonflow_s2r.py",
        "src/hw_score_sim/train_front_ink_separator.py",
        "src/hw_score_sim/train_ribbonflow_s2r.py",
        "tests/test_ribbonflow_s2r_topology.py",
    ):
        assert "\u2014" not in (repo / rel).read_text(encoding="utf-8"), f"U+2014 found in {rel}"
