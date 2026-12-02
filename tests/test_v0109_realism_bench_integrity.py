"""CPU-only unit tests for v0.10.9 realism_bench.py integrity fixes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from hw_score_sim.realism_bench import (
    _build_arg_parser,
    _train_and_eval_cnn_kfold,
    calibrate_kfold_oof_logits,
    compute_within_page_std_ratio,
    diagnose_realism_gaps,
    group_kfold_indices,
    infer_manuscript_group,
    infer_manuscript_groups,
    run_realism_benchmark,
)


def _make_page(
    size: tuple[int, int],
    bg_rgb: tuple[int, int, int],
    ink_rgb: tuple[int, int, int],
    seed: int,
    staff_spacing: int = 8,
    line_thickness: int = 2,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    w, h = size
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    base = np.clip(np.array(bg_rgb, dtype=np.int16)[None, None, :] + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)
    for staff_idx in range(3):
        y_top = int(h * (0.15 + staff_idx * 0.28))
        for line in range(5):
            y = y_top + line * staff_spacing
            draw.line([(int(w * 0.08), y), (int(w * 0.92), y)], fill=ink_rgb, width=line_thickness)
        for _ in range(16):
            nx = int(rng.integers(int(w * 0.12), int(w * 0.88)))
            ny = y_top + int(rng.integers(-6, staff_spacing * 4 + 6))
            draw.ellipse([(nx - 4, ny - 3), (nx + 4, ny + 3)], fill=ink_rgb)
    return img


# ---------------------------------------------------------------------------
# 1. Cross-fold logit calibration & CALIBRATION_WARNING
# ---------------------------------------------------------------------------


def test_calibrate_kfold_oof_logits_kills_cross_fold_bias_mirage() -> None:
    """Per-fold z-scoring rescues pooled OOF AUC when fold intercepts drift wildly."""
    # 4 folds, 6 samples/fold (3 real=0, 3 sim=1), perfect separation within every fold,
    # but huge cross-fold intercept shifts (-10, +10, -8, +8) so raw pooled OOF collapses.
    labels = np.tile(np.array([0, 0, 0, 1, 1, 1], dtype=np.int64), 4)
    fold_indices = [np.arange(f * 6, (f + 1) * 6, dtype=np.int64) for f in range(4)]
    biases = [-10.0, +10.0, -8.0, +8.0]
    fold_logits = [
        np.array([b - 0.3, b - 0.2, b - 0.1, b + 0.1, b + 0.2, b + 0.3], dtype=np.float64)
        for b in biases
    ]

    cal = calibrate_kfold_oof_logits(labels, fold_indices, fold_logits, epochs=8)
    assert cal["auc_mean"] == pytest.approx(1.0)
    assert cal["pooled_oof_auc_norm"] == pytest.approx(1.0)
    assert cal["pooled_oof_auc_raw"] < 0.65, f"Expected raw pooled AUC collapse, got {cal['pooled_oof_auc_raw']}"
    assert cal["calibration_gap"] > 0.30
    assert cal["calibration_warning"] is True

    # Well-calibrated folds with epochs >= 4 must NOT warn; epochs < 4 MUST warn.
    aligned_logits = [
        np.array([-1.2, -0.8, -0.4, +0.4, +0.8, +1.2], dtype=np.float64)
        for _ in range(4)
    ]
    cal_ok = calibrate_kfold_oof_logits(labels, fold_indices, aligned_logits, epochs=6)
    assert cal_ok["auc_mean"] == pytest.approx(1.0)
    assert cal_ok["pooled_oof_auc_raw"] == pytest.approx(1.0)
    assert cal_ok["pooled_oof_auc_norm"] == pytest.approx(1.0)
    assert cal_ok["calibration_gap"] < 1e-9
    assert cal_ok["calibration_warning"] is False

    cal_short = calibrate_kfold_oof_logits(labels, fold_indices, aligned_logits, epochs=1)
    assert cal_short["calibration_warning"] is True


def test_train_and_eval_cnn_kfold_reports_calibrated_fields_and_warning() -> None:
    """_train_and_eval_cnn_kfold uses auc_mean as roc_auc and exposes raw vs norm pooled OOF AUCs."""
    import torch
    import torch.nn as nn

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.last_conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.fc = nn.Linear(4, 1)

        def forward(self, x):
            h = torch.relu(self.last_conv(x)).mean(dim=(2, 3))
            return self.fc(h).squeeze(-1)

    rng = np.random.default_rng(7)
    real_x = rng.normal(-0.5, 0.2, size=(6, 3, 16, 16)).astype(np.float32)
    sim_x = rng.normal(+0.5, 0.2, size=(6, 3, 16, 16)).astype(np.float32)
    tensors = np.concatenate([real_x, sim_x], axis=0)
    labels = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    groups = [f"r{i}" for i in range(6)] + [f"s{i}" for i in range(6)]

    res = _train_and_eval_cnn_kfold(
        tensors=tensors,
        labels=labels,
        groups=groups,
        model_factory=_TinyNet,
        folds=3,
        epochs=1,
        batch_size=4,
        device="cpu",
        seed=42,
    )
    assert res["roc_auc"] == pytest.approx(res["auc_mean"])
    assert res["pooled_oof_auc"] == pytest.approx(res["pooled_oof_auc_norm"])
    assert "pooled_oof_auc_raw" in res
    assert "pooled_oof_auc_norm" in res
    assert "calibration_gap" in res
    assert res["calibration_warning"] is True  # epochs=1 < 4

    diags = diagnose_realism_gaps(
        0.52,
        0.52,
        0.52,
        0.52,
        0.52,
        0.52,
        0.1,
        coverage=0.9,
        variance_ratio=0.9,
        calibration_warning_probes=["patch_binary"],
        epochs=1,
    )
    codes = {d["code"] for d in diags}
    assert "CALIBRATION_WARNING" in codes
    assert "INDISTINGUISHABLE" not in codes


# ---------------------------------------------------------------------------
# 2. _PAGE_SUFFIX_RE strips IIIF _c\d+ canvas IDs
# ---------------------------------------------------------------------------


def test_iiif_canvas_suffix_grouping_prevents_cv_leakage() -> None:
    """IIIF canvas suffixes (_c0894, _c017, _C018) collapse to the parent manuscript group."""
    root = Path("/data/rism_hw")
    assert infer_manuscript_group(root / "slub_445451378_c0894.jpg", root, "real") == "real::slub_445451378"
    assert infer_manuscript_group(root / "slub_445451378_c0895.jpg", root, "real") == "real::slub_445451378"
    assert infer_manuscript_group(root / "D-Mbs_455023189_c017.jpg", root, "real") == "real::D-Mbs_455023189"
    assert infer_manuscript_group(root / "D-Mbs_455023189_C018.jpg", root, "real") == "real::D-Mbs_455023189"

    paths = [
        root / "slub_445451378_c0894.jpg",
        root / "slub_445451378_c0895.jpg",
        root / "D-Mbs_455023189_c017.jpg",
        root / "D-Mbs_455023189_c018.jpg",
        root / "bnf_btv1b100_c001.jpg",
        root / "bnf_btv1b100_c002.jpg",
    ]
    groups = infer_manuscript_groups(paths, root=root, domain_prefix="real")
    assert groups == [
        "real::slub_445451378",
        "real::slub_445451378",
        "real::D-Mbs_455023189",
        "real::D-Mbs_455023189",
        "real::bnf_btv1b100",
        "real::bnf_btv1b100",
    ]

    # Verify zero sibling canvas leakage across group K-fold splits
    sim_groups = ["sim::w0", "sim::w1", "sim::w2"]
    all_groups = groups + sim_groups
    all_labels = [0] * len(groups) + [1] * len(sim_groups)
    splits = group_kfold_indices(all_groups, labels=all_labels, n_splits=3, seed=42)
    for tr, va in splits:
        tr_g = {all_groups[int(i)] for i in tr}
        va_g = {all_groups[int(i)] for i in va}
        assert tr_g.isdisjoint(va_g)


# ---------------------------------------------------------------------------
# 3. --symmetric-degrade CLI flag & symmetric degradation mode
# ---------------------------------------------------------------------------


def test_symmetric_degrade_cli_and_dual_domain_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--symmetric-degrade degrades BOTH real and sim pages while preserving manuscript groups."""
    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    # CLI flag parsing
    parser = _build_arg_parser()
    parsed_default = parser.parse_args(["--real-dir", str(real_dir), "--sim-dir", str(sim_dir), "--out-dir", str(out_dir)])
    assert parsed_default.symmetric_degrade is False
    parsed_sym = parser.parse_args(
        ["--real-dir", str(real_dir), "--sim-dir", str(sim_dir), "--out-dir", str(out_dir), "--symmetric-degrade"]
    )
    assert parsed_sym.symmetric_degrade is True

    # Requires photo_degrade_bin unless scan_only=True
    with pytest.raises(ValueError, match="photo_degrade_bin"):
        run_realism_benchmark(real_dir, sim_dir, out_dir, symmetric_degrade=True)

    # Create real canvases (with _c\d+ sibling pairs!) and sim pages
    real_names = [
        "slub_100_c001.jpg",
        "slub_100_c002.jpg",
        "mbs_200_c010.jpg",
        "mbs_200_c011.jpg",
    ]
    for idx, name in enumerate(real_names):
        _make_page((280, 360), (225, 210, 180), (50, 40, 30), seed=10 + idx).save(real_dir / name, format="JPEG", quality=90)

    for idx in range(4):
        _make_page((280, 360), (242, 240, 236), (25, 25, 30), seed=50 + idx).save(sim_dir / f"simwork{idx}.png", format="PNG")

    degrade_calls: list[dict[str, str]] = []

    def _fake_photo_degrade(cmd, **_kwargs):
        in_dir = Path(cmd[cmd.index("--input") + 1])
        o_dir = Path(cmd[cmd.index("--out-dir") + 1])
        suffix = cmd[cmd.index("--suffix") + 1]
        degrade_calls.append({"input": str(in_dir), "out_dir": str(o_dir), "seed": cmd[cmd.index("--seed") + 1]})
        for src in sorted(in_dir.iterdir()):
            if src.is_file():
                with Image.open(src) as im:
                    im.convert("RGB").save(o_dir / f"{src.stem}{suffix}.jpg", format="JPEG", quality=85)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_photo_degrade)

    report = run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
        out_dir=out_dir,
        max_pages=10,
        patches_per_page=2,
        patch_size=96,
        fullpage_size=96,
        max_dim=280,
        epochs=1,
        folds=2,
        batch_size=4,
        device="cpu",
        photo_degrade_bin="fake-photo-degrade",
        symmetric_degrade=True,
        top_k_gradcam=0,
        patch_views=["binary"],
        skip_fullpage=True,
        seed=42,
    )

    assert len(degrade_calls) == 2
    assert any("real_degraded_cache" in c["out_dir"] for c in degrade_calls)
    assert any("sim_degraded_cache" in c["out_dir"] for c in degrade_calls)
    assert report["config"]["eval_mode"] == "symmetric_degraded"
    assert report["config"]["symmetric_degrade"] is True
    assert report["summary"]["eval_mode"] == "symmetric_degraded"
    # Original manuscript groups preserved (4 pages -> 2 unique manuscripts via _c\d+ stripping)
    assert report["config"]["n_real_pages"] == 4
    assert report["config"]["n_real_groups"] == 2
    # top_uncovered_real points to original real_dir paths, not temp cache files
    for entry in report["probes"]["embedding"]["top_uncovered_real"]:
        assert "real_degraded_cache" not in str(entry["path"])
        assert str(real_dir) in str(entry["path"])


# ---------------------------------------------------------------------------
# 4. Within-page patch-variance diagnostic
# ---------------------------------------------------------------------------


def test_within_page_std_ratio_and_report_integration(tmp_path: Path) -> None:
    """compute_within_page_std_ratio catches flat synthetic pages (< 0.60) and skips constant features."""
    rng = np.random.default_rng(123)
    # Real pages: healthy within-page std ~ 1.0 across 5 active features + 1 constant feature (col 5)
    real_feats = []
    for _ in range(8):
        a = rng.normal(0.0, 1.0, size=(6, 6))
        a[:, 5] = 3.14  # constant page-level feature -> std == 0
        real_feats.append(a)

    # Flat sim pages: within-page std ~ 0.25 -> ratio ~ 0.25 < 0.60 -> warning=True
    flat_sim = []
    for _ in range(8):
        a = rng.normal(0.0, 0.25, size=(6, 6))
        a[:, 5] = 2.71
        flat_sim.append(a)

    res_flat = compute_within_page_std_ratio(real_feats, flat_sim)
    assert res_flat["n_active_features"] == 5
    assert res_flat["ratio"] is not None and 0.10 < res_flat["ratio"] < 0.45
    assert res_flat["warning"] is True

    # Matched sim pages: within-page std ~ 1.0 -> warning=False
    matched_sim = []
    for _ in range(8):
        a = rng.normal(0.0, 1.0, size=(6, 6))
        a[:, 5] = 2.71
        matched_sim.append(a)
    res_ok = compute_within_page_std_ratio(real_feats, matched_sim)
    assert res_ok["n_active_features"] == 5
    assert res_ok["ratio"] is not None and 0.70 < res_ok["ratio"] < 1.35
    assert res_ok["warning"] is False

    # Diagnostic warning emitted when within_page_std_ratio < 0.60
    diags = diagnose_realism_gaps(
        0.52,
        0.52,
        0.52,
        0.52,
        0.52,
        0.52,
        0.1,
        coverage=0.9,
        variance_ratio=0.9,
        within_page_std_ratio=0.35,
    )
    codes = {d["code"] for d in diags}
    assert "LOW_WITHIN_PAGE_VARIANCE" in codes
    assert "INDISTINGUISHABLE" not in codes

    # End-to-end report.json includes within_page_std_ratio & per-probe breakdown
    real_dir = tmp_path / "r"
    sim_dir = tmp_path / "s"
    out_dir = tmp_path / "o"
    real_dir.mkdir()
    sim_dir.mkdir()
    for i in range(4):
        _make_page((280, 360), (225, 210, 180), (50, 40, 30), seed=200 + i).save(real_dir / f"rw{i}.jpg", format="JPEG")
        _make_page((280, 360), (242, 240, 236), (25, 25, 30), seed=300 + i).save(sim_dir / f"sw{i}.png", format="PNG")

    report = run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
        out_dir=out_dir,
        max_pages=4,
        patches_per_page=3,
        patch_size=96,
        fullpage_size=96,
        max_dim=280,
        epochs=1,
        folds=2,
        batch_size=4,
        device="cpu",
        top_k_gradcam=0,
        patch_views=["binary"],
        skip_fullpage=True,
        seed=42,
    )
    loaded = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    summary = loaded["summary"]
    assert summary["within_page_std_ratio"] is not None
    assert np.isfinite(summary["within_page_std_ratio"])
    assert isinstance(summary["within_page_std_warning"], bool)
    assert set(summary["within_page_std_by_probe"].keys()) == {"C", "C2", "C3", "C4", "C5", "C6", "all"}
    assert loaded["probes"]["patch_binary"]["roc_auc"] == pytest.approx(loaded["probes"]["patch_binary"]["auc_mean"])
    assert any(d["code"] == "CALIBRATION_WARNING" for d in loaded["diagnostics"])
