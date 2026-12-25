"""CPU unit tests for EpeInkRefiner, losses, trainer smoke test, and Zero-Drift QA gate."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from hw_score_sim.epe_ink_refiner import (
    EpeInkRefiner,
    EpeInkRefinerConfig,
    FLSeSimLoss,
    FrozenOMRConsistencyLoss,
    MultiScalePatchDiscriminator,
    SupervisedInkPaperLoss,
    build_music_gbuffer_np,
    build_music_gbuffer_tensor,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
)

# Make scripts importable for smoke & QA gate tests
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_ink_refiner_poc import (  # noqa: E402
    _build_uniomr_decoder,
    _collect_image_paths,
    _refine_epe_fullpage,
    audit_zero_drift_geometry,
    compute_patch16_antifingerprint_auc,
    evaluate_uniomr_token_agreement,
    extract_soft_stroke_mask_np,
    run_eval,
)
from train_neural_ink_refiner import run_training  # noqa: E402


def _make_synthetic_score_mask(h: int = 64, w: int = 64) -> np.ndarray:
    """Create a synthetic music stroke mask with staff lines, a notehead, stem, and a 2x2 staccato dot."""
    m = np.zeros((h, w), dtype=np.float32)
    # 5 staff lines
    for y in (16, 22, 28, 34, 40):
        m[y : y + 1, 6 : w - 6] = 1.0
    # Notehead
    m[25:31, 22:30] = 1.0
    # Stem
    m[10:28, 29:31] = 1.0
    # Micro-component: 2x2 staccato dot (4 px <= 25 px)
    m[46:48, 25:27] = 1.0
    # Micro-component: 1x5 ledger line (5 px <= 25 px)
    m[10:11, 40:45] = 1.0
    return m


def _make_style_crop(paper_rgb: tuple[float, float, float], ink_rgb: tuple[float, float, float], size: int = 64) -> np.ndarray:
    """Create a synthetic exemplar crop with distinct paper and ink chromaticity."""
    img = np.empty((size, size, 3), dtype=np.float32)
    for c in range(3):
        img[..., c] = paper_rgb[c]
    # Add representative dark strokes
    for y in (12, 24, 36, 48):
        for c in range(3):
            img[y : y + 2, 6 : size - 6, c] = ink_rgb[c]
    return img


def test_default_param_count_and_architecture_invariants() -> None:
    model = EpeInkRefiner()
    n_params = model.param_count()
    assert 6_000_000 <= n_params <= 12_000_000, f"Expected 6-12M params, got {n_params:,}"

    for mod in model.modules():
        assert not isinstance(mod, (nn.ConvTranspose2d, nn.PixelShuffle)), "No checkerboard upsamplers allowed"
        if isinstance(mod, nn.Conv2d):
            assert max(mod.stride) <= 2, f"Max stride must be <= 2, got {mod.stride}"


def test_forward_pass_2ch_and_4ch_and_odd_dims() -> None:
    torch.manual_seed(0)
    # 2-channel default [stroke_mask, sdf] with odd spatial size (65x63)
    m2 = EpeInkRefiner(EpeInkRefinerConfig(in_channels=2, base_ch=16, enc_blocks=1, mid_blocks=2, dec_blocks=1))
    m2.eval()
    mask = torch.from_numpy(_make_synthetic_score_mask(65, 63))[None, None]
    gb2 = build_music_gbuffer_tensor(mask)
    assert gb2.shape == (1, 2, 65, 63)
    ref = torch.rand(1, 3, 48, 48)
    with torch.no_grad():
        out2 = m2(gb2, ref_rgb=ref)
    assert out2.shape == (1, 3, 65, 63)
    assert float(out2.min()) >= 0.0 and float(out2.max()) <= 1.0

    # 4-channel [stroke_mask, sdf, staff_mask, micro_glyph_mask]
    m4 = EpeInkRefiner(EpeInkRefinerConfig(in_channels=4, base_ch=16, enc_blocks=1, mid_blocks=2, dec_blocks=1))
    m4.eval()
    staff = torch.zeros_like(mask)
    micro = torch.zeros_like(mask)
    gb4 = build_music_gbuffer_tensor(mask, staff_mask=staff, micro_glyph_mask=micro, include_semantic=True)
    assert gb4.shape == (1, 4, 65, 63)
    with torch.no_grad():
        out4 = m4(gb4, ref_rgb=ref)
    assert out4.shape == (1, 3, 65, 63)


def test_film_style_diversity_and_mask_recall() -> None:
    torch.manual_seed(7)
    model = EpeInkRefiner(EpeInkRefinerConfig(in_channels=2, base_ch=16, enc_blocks=1, mid_blocks=2, dec_blocks=1))
    model.eval()

    mask = _make_synthetic_score_mask(64, 64)
    # Two contrasting real scribe styles: 18c warm sepia parchment vs 21c bright cool paper + blue/graphite
    style_18c = _make_style_crop(paper_rgb=(0.86, 0.78, 0.62), ink_rgb=(0.24, 0.16, 0.10))
    style_21c = _make_style_crop(paper_rgb=(0.97, 0.98, 0.99), ink_rgb=(0.08, 0.14, 0.36))

    out_18c = model.refine_numpy(mask, style_18c, seed=123)
    out_21c = model.refine_numpy(mask, style_21c, seed=123)

    # Outputs must differ meaningfully under different style exemplars
    mean_diff = float(np.mean(np.abs(out_18c - out_21c)))
    assert mean_diff > 1e-3, f"Expected FiLM style diversity, got mean_diff={mean_diff}"

    # Both styles must preserve 100% of foreground micro-components and produce 0 phantom blobs
    audit_18c = audit_zero_drift_geometry(mask, out_18c, halo_radius=model.cfg.halo_radius)
    audit_21c = audit_zero_drift_geometry(mask, out_21c, halo_radius=model.cfg.halo_radius)
    assert audit_18c["passed"], f"18c audit failed: {audit_18c}"
    assert audit_21c["passed"], f"21c audit failed: {audit_21c}"
    assert audit_18c["fg_pixel_recall"] >= 0.99
    assert audit_21c["fg_pixel_recall"] >= 0.99


def test_hard_zero_hallucination_locks_under_adversarial_weights() -> None:
    """Even if output heads are adversarially pushed to erase ink and darken paper, hard locks hold."""
    model = EpeInkRefiner(EpeInkRefinerConfig(in_channels=2, base_ch=16, enc_blocks=1, mid_blocks=1, dec_blocks=1))
    model.eval()
    with torch.no_grad():
        # Try to force alpha -> 0 (erase strokes) and paper_tex -> -inf (paint phantom blobs)
        model.alpha_head.weight.zero_()
        model.alpha_head.bias.fill_(-20.0)
        model.paper_tex_head.weight.zero_()
        model.paper_tex_head.bias.fill_(-20.0)
        model.ink_var_head.weight.zero_()
        model.ink_var_head.bias.fill_(20.0)

    mask = _make_synthetic_score_mask(64, 64)
    style = _make_style_crop(paper_rgb=(0.92, 0.90, 0.84), ink_rgb=(0.15, 0.13, 0.11))
    with torch.no_grad():
        out, aux = model(
            torch.from_numpy(build_music_gbuffer_np(mask)[None]),
            ref_rgb=torch.from_numpy(style.transpose(2, 0, 1)[None]),
            return_aux=True,
        )

    # Check hard foreground alpha floor on stroke_mask > 0.5
    fg = torch.from_numpy(mask > 0.5)[None, None]
    assert float(aux["alpha"][fg].min()) >= model.cfg.fg_alpha_floor - 1e-5

    # Check hard zero alpha outside halo
    outside = aux["halo"] < 0.5
    assert float(aux["alpha"][outside].max()) == 0.0

    # Check model-free geometry audit still passes with 0 erased micro-components & 0 phantom blobs
    out_np = out[0].detach().numpy().transpose(1, 2, 0)
    audit = audit_zero_drift_geometry(mask, out_np, halo_radius=model.cfg.halo_radius)
    assert audit["passed"], f"Hard locks failed audit under adversarial weights: {audit}"
    assert audit["erased_micro_components"] == 0
    assert audit["bg_spurious_blobs"] == 0


def test_losses_and_gradients() -> None:
    torch.manual_seed(11)
    mask = torch.from_numpy(_make_synthetic_score_mask(64, 64))[None, None].repeat(2, 1, 1, 1)
    gb = build_music_gbuffer_tensor(mask)
    target = torch.rand(2, 3, 64, 64)

    gen = EpeInkRefiner(EpeInkRefinerConfig(in_channels=2, base_ch=16, enc_blocks=1, mid_blocks=1, dec_blocks=1))
    disc = MultiScalePatchDiscriminator(in_ch=3, base_ch=16)

    pred = gen(gb, ref_rgb=target)

    flsesim = FLSeSimLoss(patch_size=5, num_samples=32)
    recon = SupervisedInkPaperLoss(use_lpips=False)
    # Dummy frozen OMR feature extractor
    omr_enc = nn.Conv2d(3, 8, kernel_size=3, padding=1).eval()
    for p in omr_enc.parameters():
        p.requires_grad_(False)
    omr_loss_fn = FrozenOMRConsistencyLoss(omr_fn=omr_enc, margin=0.01)

    l_sim = flsesim(mask, pred)
    l_rec, parts = recon(pred, target)
    real_lg, real_ft = disc(target)
    fake_lg, fake_ft = disc(pred)
    l_g = hinge_g_loss(fake_lg)
    l_fm = feature_matching_loss(real_ft, fake_ft)
    l_omr = omr_loss_fn((1.0 - mask).repeat(1, 3, 1, 1), pred)

    total = l_sim + l_rec + 0.1 * l_g + l_fm + l_omr
    assert torch.isfinite(total)
    assert "recon_charb" in parts and "recon_percep" in parts
    total.backward()

    grad_norms = [p.grad.abs().sum().item() for p in gen.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0

    # Discriminator hinge loss finite
    l_d = hinge_d_loss(real_lg, [lg.detach() for lg in fake_lg])
    assert torch.isfinite(l_d)


def test_two_step_cpu_training_smoke_and_eval_qa_gate(tmp_path: Path) -> None:
    data_dir = tmp_path / "pairs"
    data_dir.mkdir(parents=True, exist_ok=True)
    sim_dir = tmp_path / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    real_dir = tmp_path / "real"
    real_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "manifest.jsonl"
    mask = _make_synthetic_score_mask(64, 64)
    styles = [
        ((0.88, 0.80, 0.65), (0.20, 0.14, 0.09)),
        ((0.95, 0.96, 0.97), (0.10, 0.12, 0.25)),
        ((0.91, 0.89, 0.82), (0.18, 0.18, 0.18)),
        ((0.84, 0.77, 0.68), (0.25, 0.15, 0.12)),
    ]

    with manifest_path.open("w", encoding="utf-8") as mf:
        for i, (p_rgb, i_rgb) in enumerate(styles):
            img = np.zeros((64, 64, 3), dtype=np.float32)
            for c in range(3):
                img[..., c] = p_rgb[c] * (1.0 - mask) + i_rgb[c] * mask
            real_p = real_dir / f"real_{i}.png"
            sim_p = sim_dir / f"sim_{i}.png"
            mask_p = data_dir / f"mask_{i}.png"
            Image.fromarray((img * 255).astype(np.uint8), mode="RGB").save(real_p)
            # Clean crisp black-on-white sim
            sim_u8 = ((1.0 - mask) * 255).astype(np.uint8)
            Image.fromarray(np.repeat(sim_u8[..., None], 3, axis=-1), mode="RGB").save(sim_p)
            Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(mask_p)
            mf.write(json.dumps({"real_path": str(real_p), "mask_path": str(mask_p)}) + "\n")

    out_dir = tmp_path / "run_out"
    summary = run_training(
        [
            "--pairs-manifest",
            str(manifest_path),
            "--out-dir",
            str(out_dir),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--crop-size",
            "64",
            "--precision",
            "fp32",
            "--device",
            "cpu",
            "--base-ch",
            "16",
            "--save-every",
            "2",
            "--vis-every",
            "2",
            "--seed",
            "42",
        ]
    )

    assert summary["steps_completed"] == 2
    assert Path(out_dir / "ckpt_latest.pt").exists()
    assert Path(out_dir / "vis_step_000002.png").exists()
    assert Path(out_dir / "train_log.jsonl").exists()
    assert np.isfinite(summary["last_metrics"]["loss_g"])

    # Run end-to-end Zero-Drift & Patch-16 eval script on the trained checkpoint
    eval_json = tmp_path / "poc_eval.json"
    report = run_eval(
        [
            "--ckpt",
            str(out_dir / "ckpt_latest.pt"),
            "--sim-dir",
            str(sim_dir),
            "--real-dir",
            str(real_dir),
            "--out-json",
            str(eval_json),
            "--n-samples",
            "4",
            "--crop-size",
            "64",
            "--device",
            "cpu",
        ]
    )
    assert eval_json.exists()
    assert report["zero_drift_gate"]["passed"] is True
    assert report["zero_drift_gate"]["total_erased_micro_components"] == 0
    assert report["zero_drift_gate"]["total_bg_spurious_blobs"] == 0
    assert 0.0 <= report["patch16_antifingerprint"]["auc_before"] <= 1.0
    assert 0.0 <= report["patch16_antifingerprint"]["auc_after_retrained"] <= 1.0


def test_zero_drift_gate_catches_erased_dot_and_phantom_blob_and_uniomr_hook() -> None:
    mask = _make_synthetic_score_mask(64, 64)
    clean_rgb = np.repeat((0.95 - 0.80 * mask)[..., None], 3, axis=-1).astype(np.float32)

    # 1. Clean image passes
    ok = audit_zero_drift_geometry(mask, clean_rgb, halo_radius=3)
    assert ok["passed"] is True

    # 2. Erase the 2x2 staccato dot -> must fail with erased_micro_components == 1
    erased_rgb = clean_rgb.copy()
    erased_rgb[46:48, 25:27, :] = 0.95
    bad_erase = audit_zero_drift_geometry(mask, erased_rgb, halo_radius=3)
    assert bad_erase["passed"] is False
    assert bad_erase["erased_micro_components"] == 1

    # 3. Paint a phantom black blob in open staff space (far from halo) -> must fail
    phantom_rgb = clean_rgb.copy()
    phantom_rgb[54:58, 50:54, :] = 0.10
    bad_phantom = audit_zero_drift_geometry(mask, phantom_rgb, halo_radius=3)
    assert bad_phantom["passed"] is False
    assert bad_phantom["bg_spurious_blobs"] >= 1

    # 4. UniOMR token-agreement hook pass (ΔSER = 0.0 <= 0.02) and fail (ΔSER = 0.5 > 0.02)
    pass_omr = evaluate_uniomr_token_agreement(
        [clean_rgb], [clean_rgb], decode_fn=lambda _: ["4c", "4d", "4e", "4f"], max_delta_ser=0.02
    )
    assert pass_omr["passed"] is True and pass_omr["delta_ser"] == 0.0

    calls = {"i": 0}

    def _drifting_decoder(_: np.ndarray) -> list[str]:
        calls["i"] += 1
        return ["4c", "4d", "4e", "4f"] if calls["i"] == 1 else ["4c", "4g", "4a", "4f"]

    fail_omr = evaluate_uniomr_token_agreement(
        [clean_rgb], [clean_rgb], decode_fn=_drifting_decoder, max_delta_ser=0.02
    )
    assert fail_omr["passed"] is False and fail_omr["delta_ser"] == 0.5


def test_local_bg_vignette_robustness_and_soft_hairline_preservation() -> None:
    h, w = 128, 128
    mask = np.zeros((h, w), dtype=np.float32)
    for y in (28, 36, 44, 52, 60):
        mask[y : y + 1, 16 : w - 16] = 1.0
    mask[40:48, 48:56] = 1.0  # notehead
    mask[76:78, 60:62] = 1.0  # 2x2 dot

    # Strong low-frequency vignette from 0.58 (left) to 0.96 (right)
    ramp = np.linspace(0.58, 0.96, w, dtype=np.float32)[None, :]
    bg_grid = np.broadcast_to(ramp, (h, w)).copy()
    # Keep ink contrast >= 0.22 relative to local background (so bright-side ink is ~0.74)
    vignetted_luma = np.where(mask > 0.5, bg_grid - 0.25, bg_grid)
    vignetted_rgb = np.repeat(vignetted_luma[..., None], 3, axis=-1).astype(np.float32)

    audit = audit_zero_drift_geometry(mask, vignetted_rgb, halo_radius=4, min_fg_recall=0.995)
    assert audit["passed"] is True, f"Vignette drift false-failed audit: {audit}"
    assert audit["bg_spurious_blobs"] == 0
    assert audit["fg_pixel_recall"] == 1.0

    # Genuine phantom blob inside bright region must still be caught against local_bg
    bad_vignette = vignetted_rgb.copy()
    bad_vignette[100:104, 100:104, :] = 0.50  # 0.96 - 0.50 = 0.46 > 0.20
    audit_bad = audit_zero_drift_geometry(mask, bad_vignette, halo_radius=4, min_fg_recall=0.995)
    assert audit_bad["passed"] is False
    assert audit_bad["bg_spurious_blobs"] >= 1

    # Soft/anti-aliased 1px hairline & dot (contrast ~0.12 -> would clip at 0.5) must be retained
    soft_img = np.full((64, 64, 3), 0.95, dtype=np.float32)
    soft_img[20:21, 12:48, :] = 0.82  # 1px hairline, contrast 0.13
    soft_img[44:46, 30:32, :] = 0.80  # 2x2 faint dot, contrast 0.15
    soft_mask = extract_soft_stroke_mask_np(soft_img)
    assert float(soft_mask[20, 20]) > 0.25, "Faint 1px hairline should not be clipped at 0.5"
    assert float(soft_mask[44, 30]) > 0.25, "Faint 2x2 dot should not be clipped at 0.5"

    # Erasing that faint dot must fail audit_zero_drift_geometry at default fg_threshold=0.25
    erased_soft = soft_img.copy()
    erased_soft[44:46, 30:32, :] = 0.95
    soft_fail = audit_zero_drift_geometry(soft_mask, erased_soft, halo_radius=3)
    assert soft_fail["passed"] is False
    assert soft_fail["erased_micro_components"] >= 1


def test_patch16_reports_ink_bearing_and_background_aucs() -> None:
    rng = np.random.default_rng(123)
    mask = np.zeros((128, 128), dtype=np.float32)
    for y in (24, 32, 40, 48, 56):
        mask[y : y + 1, 12:116] = 1.0
    mask[36:44, 44:54] = 1.0

    real_crops = []
    raw_crops = []
    ref_crops = []
    for _ in range(6):
        noise_r = rng.normal(0.0, 0.015, (128, 128, 1)).astype(np.float32)
        real_im = np.clip(0.88 + noise_r - 0.65 * mask[..., None], 0.0, 1.0)
        raw_im = np.clip(0.96 - 0.85 * mask[..., None], 0.0, 1.0)
        ref_im = np.clip(0.90 + 0.5 * noise_r - 0.70 * mask[..., None], 0.0, 1.0)
        real_crops.append(np.repeat(real_im, 3, axis=-1))
        raw_crops.append(np.repeat(raw_im, 3, axis=-1))
        ref_crops.append(np.repeat(ref_im, 3, axis=-1))

    res = compute_patch16_antifingerprint_auc(
        real_crops=real_crops,
        raw_sim_crops=raw_crops,
        refined_sim_crops=ref_crops,
        patches_per_crop=24,
        seed=42,
    )
    for key in ("ink_bearing", "background"):
        assert key in res
        sub = res[key]
        assert sub["insufficient_patches"] is False
        assert sub["n_patches_per_domain"] >= 8
        for mkey in (
            "auc_before",
            "auc_after_frozen",
            "auc_after_retrained",
            "overall_clf_after_frozen",
            "overall_clf_after_retrained",
        ):
            assert 0.0 <= sub[mkey] <= 1.0


def test_collect_image_paths_image_fallback_era_filter_and_stratified_sampling(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rows = []
    for i in range(10):
        p18 = tmp_path / f"img_18c_{i}.png"
        p19 = tmp_path / f"img_19c_{i}.png"
        p21 = tmp_path / f"img_21c_{i}.png"
        for p in (p18, p19, p21):
            Image.new("RGB", (32, 32), (240, 240, 240)).save(p)
        # Uses "image" key (without "image_path" or "real_path")
        rows.append({"image": str(p18), "era": "18c", "style": "classical"})
        rows.append({"image": str(p19), "era": "19c", "style": "classical"})
        rows.append({"image": str(p21), "era": "20c_21c", "style": "modern"})
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Era filter '<=18c,19c' includes '18c' + '19c' and excludes '20c_21c'
    picked = _collect_image_paths(str(manifest), limit=8, eras="<=18c,19c", seed=7)
    assert len(picked) == 8
    names = [p.name for p in picked]
    assert not any("21c" in n for n in names)
    n18 = sum("18c" in n for n in names)
    n19 = sum("19c" in n for n in names)
    assert n18 == 4 and n19 == 4, f"Expected balanced stratified sample (4/4), got {n18}/{n19}"

    # Deterministic given same seed
    assert _collect_image_paths(str(manifest), limit=8, eras="<=18c,19c", seed=7) == picked


def test_cut_ckpt_eval_mutual_exclusion_and_fullpage_uniomr_decoder_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mvd_dir = Path(__file__).resolve().parents[2] / "sheet-music-converter" / "tmp-train" / "mvd"
    if not mvd_dir.exists():
        pytest.skip("Sibling sheet-music-converter/tmp-train/mvd not present")
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))

    import train_cut_rism  # type: ignore[import-not-found]
    import eval_uni_northstar_infer as ns_infer  # type: ignore[import-not-found]
    import uni_decode_core as decode_core  # type: ignore[import-not-found]

    # 1. Mutual exclusion of --ckpt and --cut-ckpt
    with pytest.raises(ValueError, match="exactly one"):
        run_eval(["--sim-dir", str(tmp_path), "--real-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="exactly one"):
        run_eval(["--ckpt", "a.pt", "--cut-ckpt", "b.pt", "--sim-dir", str(tmp_path), "--real-dir", str(tmp_path)])

    # 2. Create full-page (100x120) sim & real images + native stroke_mask G-buffers
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_dir.mkdir()
    real_dir.mkdir()
    sim_manifest = sim_dir / "manifest.jsonl"
    real_manifest = real_dir / "manifest.jsonl"

    full_mask = np.zeros((120, 100), dtype=np.float32)
    for y in (32, 40, 48, 56, 64):
        full_mask[y : y + 1, 12:88] = 1.0
    full_mask[44:52, 40:48] = 1.0
    full_mask[72:74, 45:47] = 1.0

    sim_rows = []
    real_rows = []
    for i in range(4):
        sp = sim_dir / f"sim_{i}.png"
        mp = sim_dir / f"mask_{i}.png"
        rp = real_dir / f"real_{i}.png"
        sim_u8 = ((1.0 - 0.85 * full_mask) * 255).astype(np.uint8)
        real_u8 = ((0.90 - 0.72 * full_mask) * 255).astype(np.uint8)
        Image.fromarray(np.repeat(sim_u8[..., None], 3, axis=-1), mode="RGB").save(sp)
        Image.fromarray((full_mask * 255).astype(np.uint8), mode="L").save(mp)
        Image.fromarray(np.repeat(real_u8[..., None], 3, axis=-1), mode="RGB").save(rp)
        sim_rows.append({"image": str(sp), "mask_path": str(mp)})
        real_rows.append({"image": str(rp), "era": "19c", "style": "classical"})
    sim_manifest.write_text("\n".join(json.dumps(r) for r in sim_rows) + "\n", encoding="utf-8")
    real_manifest.write_text("\n".join(json.dumps(r) for r in real_rows) + "\n", encoding="utf-8")

    # 3. Save a tiny near-identity CUT-RISM generator checkpoint
    cut_cfg = train_cut_rism.CutRismConfig(ngf=8, ndf=8, n_blocks=1)
    gen = train_cut_rism.ResNetGenerator(ngf=8, n_blocks=1)
    with torch.no_grad():
        gen.conv_out[1].weight.zero_()
        gen.conv_out[1].bias.zero_()
    cut_ckpt_path = tmp_path / "cut_tiny.pt"
    torch.save({"step": 1, "best_score": 0.0, "config": cut_cfg.to_dict(), "gen": gen.state_dict()}, cut_ckpt_path)

    # 4. Mock UniOMR checkpoint loader + NorthStar preprocess/decode to verify full-page temp PNG contract
    dummy_omr_ckpt = tmp_path / "omr_dummy.pt"
    dummy_omr_ckpt.write_bytes(b"dummy")

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(vocab_size=100, max_mem_tokens=256)

    observed_sizes: list[tuple[int, int]] = []
    observed_temp_paths: list[Path] = []
    observed_dec_args: list[Any] = []

    monkeypatch.setattr(decode_core, "load_uni_checkpoint", lambda p, d: (_DummyModel(), SimpleNamespace(vocab_size=100, max_mem_tokens=256), {}))
    monkeypatch.setattr(decode_core, "_vocab_spec", lambda vsz: (0, 1, 2, 3, {}, {}))

    def _fake_preprocess(image_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        p = Path(image_path)
        assert p.exists(), "Temp PNG must exist when passed to _preprocess_page_image"
        observed_temp_paths.append(p)
        with Image.open(p) as im:
            observed_sizes.append(im.size)
            rgb = im.convert("RGB")
        return {
            "pil_im": rgb,
            "img_t_cpu": torch.zeros((1, 3, rgb.height, rgb.width), dtype=torch.float32),
            "page_dec_args": kwargs["dec_args"],
        }

    def _fake_decode_view(**kwargs: Any) -> dict[str, Any]:
        observed_dec_args.append(kwargs["dec_args"])
        return {"toks": ["<sys>", "4c", "4d", "="]}

    monkeypatch.setattr(ns_infer, "_preprocess_page_image", _fake_preprocess)
    monkeypatch.setattr(ns_infer, "_decode_view_candidate", _fake_decode_view)

    out_json = tmp_path / "cut_eval.json"
    report = run_eval(
        [
            "--cut-ckpt",
            str(cut_ckpt_path),
            "--sim-dir",
            str(sim_manifest),
            "--real-dir",
            str(real_manifest),
            "--real-era",
            "<=18c,19c",
            "--halo-radius",
            "4",
            "--min-fg-recall",
            "0.995",
            "--n-samples",
            "2",
            "--crop-size",
            "64",
            "--uniomr-ckpt",
            str(dummy_omr_ckpt),
            "--device",
            "cpu",
            "--out-json",
            str(out_json),
        ]
    )

    assert report["mode"] == "cut_rism"
    assert report["zero_drift_gate"]["halo_radius"] == 4
    assert report["zero_drift_gate"]["passed"] is True
    assert "mean_vertical_drift_px" in report["zero_drift_gate"]
    assert report["patch16_antifingerprint"]["ink_bearing"]["n_patches_per_domain"] >= 8
    assert report["patch16_antifingerprint"]["background"]["n_patches_per_domain"] >= 8
    assert report["uniomr_token_agreement"]["enabled"] is True
    assert report["uniomr_token_agreement"]["delta_ser"] == 0.0
    assert report["overall_passed"] is True

    # Verify full native resolution (100x120) was decoded (NOT 64x64 crop!) and temp PNGs were unlinked
    assert len(observed_sizes) == 4  # 2 raw + 2 translated
    assert all(sz == (100, 120) for sz in observed_sizes), f"Expected full-page (100, 120), got {observed_sizes}"
    assert all(not tp.exists() for tp in observed_temp_paths), "Temp PNGs must be unlinked in finally:"
    assert observed_dec_args[0].max_dim == 1536
    assert observed_dec_args[0].min_max_dim == 1280
    assert observed_dec_args[0].bar_kv_rewind is True

    # 5. Also verify temp PNG cleanup even if _preprocess_page_image raises
    bad_temp_paths: list[Path] = []

    def _boom_preprocess(image_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        bad_temp_paths.append(Path(image_path))
        raise RuntimeError("boom")

    monkeypatch.setattr(ns_infer, "_preprocess_page_image", _boom_preprocess)
    dec_fn = _build_uniomr_decoder(str(dummy_omr_ckpt), device="cpu")
    with pytest.raises(RuntimeError, match="boom"):
        dec_fn(np.zeros((120, 100, 3), dtype=np.float32))
    assert len(bad_temp_paths) == 1 and not bad_temp_paths[0].exists()


def test_refine_epe_fullpage_tiled_blend() -> None:
    torch.manual_seed(3)
    model = EpeInkRefiner(EpeInkRefinerConfig(in_channels=2, base_ch=16, enc_blocks=1, mid_blocks=1, dec_blocks=1))
    model.eval()
    mask = np.zeros((150, 130), dtype=np.float32)
    for y in (30, 38, 46, 54, 62, 100, 108, 116, 124, 132):
        mask[y : y + 1, 12:118] = 1.0
    mask[80:82, 64:66] = 1.0
    ref = _make_style_crop(paper_rgb=(0.90, 0.85, 0.74), ink_rgb=(0.18, 0.14, 0.10), size=64)

    out = _refine_epe_fullpage(
        model,
        mask,
        ref,
        tile_size=64,
        tile_overlap=16,
        max_side=64,
        seed=42,
    )
    assert out.shape == (150, 130, 3)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    audit = audit_zero_drift_geometry(mask, out, halo_radius=model.cfg.halo_radius, min_fg_recall=0.995)
    assert audit["passed"] is True, f"Tiled full-page EpeInkRefiner audit failed: {audit}"
