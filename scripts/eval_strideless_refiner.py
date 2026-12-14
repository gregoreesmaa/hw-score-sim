r"""CPU Benchmark: Strideless Multi-Dilation Residual Neural Stroke Refiner.

Trains StridelessStrokeRefiner strictly on CPU against commercial-clean PDM 1.0
RISM HW (`D:\tmp\unlabeled-10k-real\rism_hw`) vs `hw-score-sim` (`D:\tmp\exp_d15_unpacked\pages`)
and measures BEFORE vs AFTER (raw strideless AND strideless + light MTF/JPEG pass) on:
- Frozen & freshly retrained `patch_gray` forensic CNN detectors
- Frozen & freshly retrained `patch_binary` forensic CNN detectors
- Stroke preservation (`ink_recall_1px`, `ink_precision_1px`, `binary_ink_iou`, `psnr_db`)
- Micro-physics stats (`lap_to_grad_95`, `edge_acutance_95_50`, `bin_ink_frac`)
- Full-page CPU inference latency (2200x1600)

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`).

Usage:
    python -u scripts/eval_strideless_refiner.py
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Hard CPU-only guard BEFORE importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from hw_score_sim.neural_stroke_refiner import (
    StridelessStrokeRefiner,
    apply_light_mtf_jpeg_pass,
    edge_moment_loss,
    extract_physics_channels,
    spectral_power_loss,
    structural_ink_loss,
)

# ---------------------------------------------------------------------------
# Determinism & Configuration (apples-to-apples with U-Net baseline trial)
# ---------------------------------------------------------------------------

SEED = 42
PATCH_SIZE = 64
N_TRAIN_PAGES = 48
N_VAL_PAGES = 20
PATCHES_PER_PAGE = 16
TRAIN_STEPS = 220
BATCH_SIZE = 32
LR_G = 1.5e-3
LR_D = 1.5e-3

REAL_MANIFEST = Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl")
REAL_ROOT = Path(r"D:\tmp\unlabeled-10k-real\rism_hw")
SIM_DIR = Path(r"D:\tmp\exp_d15_unpacked\pages")
OUT_JSON = Path(r"D:\tmp\hwsim_strideless_refiner_cpu_eval.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_gray_robust(g: np.ndarray) -> np.ndarray:
    p1 = float(np.percentile(g, 1.0))
    p90 = float(np.percentile(g, 90.0))
    denom = max(p90 - p1, 1e-3)
    return np.clip((g - p1) / denom, 0.0, 1.0).astype(np.float32)


def sauvola_binarize(gn: np.ndarray, window: int = 25, k: float = 0.2, r: float = 0.5) -> np.ndarray:
    pad = window // 2
    padded = np.pad(gn.astype(np.float64), pad, mode="reflect")
    ii = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    ii2 = np.pad(padded * padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    area = float(window * window)
    s1 = ii[window:, window:] - ii[:-window, window:] - ii[window:, :-window] + ii[:-window, :-window]
    s2 = ii2[window:, window:] - ii2[:-window, window:] - ii2[window:, :-window] + ii2[:-window, :-window]
    mean = s1 / area
    var = np.maximum(s2 / area - mean * mean, 0.0)
    std = np.sqrt(var)
    thresh = mean * (1.0 + k * (std / r - 1.0))
    return (gn >= thresh).astype(np.float32)


def sample_ink_patches_from_page(
    img_path: Path,
    n_patches: int,
    patch_size: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    try:
        with Image.open(img_path) as im:
            g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    except Exception:
        return []

    h, w = g.shape
    if h < patch_size * 3 or w < patch_size * 3:
        return []

    if w > 2200:
        scale = 1600.0 / float(w)
        nh, nw = max(patch_size * 3, int(round(h * scale))), 1600
        g = np.asarray(
            Image.fromarray((g * 255.0).astype(np.uint8), mode="L").resize((nw, nh), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        h, w = g.shape

    y_lo, y_hi = int(h * 0.10), int(h * 0.90) - patch_size
    x_lo, x_hi = int(w * 0.10), int(w * 0.90) - patch_size
    if y_hi <= y_lo or x_hi <= x_lo:
        return []

    patches: List[np.ndarray] = []
    attempts = 0
    max_attempts = n_patches * 18
    while len(patches) < n_patches and attempts < max_attempts:
        attempts += 1
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        crop = g[y0 : y0 + patch_size, x0 : x0 + patch_size]
        p5, p95 = float(np.percentile(crop, 5.0)), float(np.percentile(crop, 95.0))
        if (p95 - p5) < 0.16:
            continue
        gn = normalize_gray_robust(crop)
        ink_frac = float((gn < 0.65).mean())
        if 0.06 <= ink_frac <= 0.42:
            patches.append(gn)
    return patches


def load_domain_pages(rng: np.random.Generator) -> Tuple[List[Path], List[Path], List[Path], List[Path]]:
    real_paths: List[Path] = []
    with REAL_MANIFEST.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if str(row.get("license", "")).strip() == "PDM 1.0":
                p = REAL_ROOT / row["image_path"]
                if p.exists():
                    real_paths.append(p)

    sim_paths = sorted(
        p for p in SIM_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".png") and "_photo" not in p.stem.lower()
    )

    real_idx = rng.permutation(len(real_paths))
    sim_idx = rng.permutation(len(sim_paths))
    need = N_TRAIN_PAGES + N_VAL_PAGES
    real_sel = [real_paths[i] for i in real_idx[:need]]
    sim_sel = [sim_paths[i] for i in sim_idx[:need]]

    return (
        real_sel[:N_TRAIN_PAGES],
        real_sel[N_TRAIN_PAGES:need],
        sim_sel[:N_TRAIN_PAGES],
        sim_sel[N_TRAIN_PAGES:need],
    )


def build_patch_bank(
    pages: Sequence[Path],
    patches_per_page: int,
    rng: np.random.Generator,
) -> np.ndarray:
    all_p: List[np.ndarray] = []
    for p in pages:
        all_p.extend(sample_ink_patches_from_page(p, patches_per_page, PATCH_SIZE, rng))
    return np.stack(all_p, axis=0).astype(np.float32)


class PatchDiscriminator(nn.Module):
    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.b1 = nn.Sequential(sn(nn.Conv2d(3, base_ch, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.b2 = nn.Sequential(sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.b3 = nn.Sequential(sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.head = sn(nn.Conv2d(base_ch * 4, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        v = extract_physics_channels(x)
        f1 = self.b1(v)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        return self.head(f3), [f1, f2, f3]


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = ys[order]
    i = 0
    n = len(ys)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[yt == 1].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


class EvalForensicCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def to_binary_bank(patches: np.ndarray) -> np.ndarray:
    return np.stack([sauvola_binarize(p, window=25, k=0.2, r=0.5) for p in patches], axis=0).astype(np.float32)


def train_eval_cnn_and_score(
    real_train: np.ndarray,
    sim_train: np.ndarray,
    real_val: np.ndarray,
    sim_val: np.ndarray,
    extra_sims_val: Sequence[np.ndarray] = (),
    epochs: int = 10,
    seed: int = 123,
) -> Tuple[float, List[float]]:
    torch.manual_seed(seed)
    X_tr = np.concatenate([real_train, sim_train], axis=0)[:, None, :, :] * 2.0 - 1.0
    y_tr = np.concatenate([np.ones(len(real_train)), np.zeros(len(sim_train))]).astype(np.float32)

    model = EvalForensicCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, 64):
            idx = perm[i : i + 64]
            xb = torch.from_numpy(X_tr[idx])
            yb = torch.from_numpy(y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        def _score_pair(r_v: np.ndarray, s_v: np.ndarray) -> float:
            xv = torch.from_numpy(np.concatenate([r_v, s_v], axis=0)[:, None, :, :] * 2.0 - 1.0)
            yv = np.concatenate([np.ones(len(r_v)), np.zeros(len(s_v))]).astype(np.int64)
            logits = model(xv).numpy()
            return compute_roc_auc(yv, logits)

        auc_base = _score_pair(real_val, sim_val)
        extra_aucs = [_score_pair(real_val, ev) for ev in extra_sims_val]
    return auc_base, extra_aucs


def compute_micro_physics_stats(patches: np.ndarray) -> Dict[str, float]:
    x = torch.from_numpy(patches[:, None, :, :])
    v = extract_physics_channels(x)
    gmag = ((v[:, 1] + 0.5) / 3.0).numpy()
    lap = ((v[:, 2] + 0.5) / 3.0).numpy()

    g50 = np.percentile(gmag, 50.0, axis=(1, 2))
    g95 = np.percentile(gmag, 95.0, axis=(1, 2))
    l95 = np.percentile(lap, 95.0, axis=(1, 2))
    lap_to_grad_95 = float(np.mean(l95 / (g95 + 1e-4)))
    edge_acutance_95_50 = float(np.mean(g95 / (g50 + 1e-4)))
    bin_b = to_binary_bank(patches)
    bin_ink_frac = float(np.mean(1.0 - bin_b))
    return {
        "lap_to_grad_95": round(lap_to_grad_95, 4),
        "edge_acutance_95_50": round(edge_acutance_95_50, 4),
        "bin_ink_frac": round(bin_ink_frac, 4),
    }


def compute_stroke_preservation(src: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    b_src = 1.0 - to_binary_bank(src)
    b_ref = 1.0 - to_binary_bank(ref)

    inter = float((b_src * b_ref).sum())
    union = float(((b_src + b_ref) > 0.5).sum()) + 1e-6
    iou = inter / union
    recall = inter / (float(b_src.sum()) + 1e-6)
    precision = inter / (float(b_ref.sum()) + 1e-6)

    t_src = torch.from_numpy(b_src[:, None, :, :])
    t_ref = torch.from_numpy(b_ref[:, None, :, :])
    dil_src = F.max_pool2d(t_src, kernel_size=3, stride=1, padding=1).squeeze(1).numpy()
    dil_ref = F.max_pool2d(t_ref, kernel_size=3, stride=1, padding=1).squeeze(1).numpy()
    prec_1px = float((b_ref * dil_src).sum()) / (float(b_ref.sum()) + 1e-6)
    rec_1px = float((b_src * dil_ref).sum()) / (float(b_src.sum()) + 1e-6)

    mse = float(np.mean((src - ref) ** 2))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
    return {
        "binary_ink_iou": round(iou, 4),
        "ink_recall_exact": round(recall, 4),
        "ink_precision_exact": round(precision, 4),
        "ink_recall_1px": round(rec_1px, 4),
        "ink_precision_1px": round(prec_1px, 4),
        "psnr_db": round(psnr, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cpu")
    print(f"[strideless-eval] Running strictly on {device} (threads={torch.get_num_threads()})")

    real_tr_p, real_va_p, sim_tr_p, sim_va_p = load_domain_pages(rng)
    t_load = time.perf_counter()
    real_tr = build_patch_bank(real_tr_p, PATCHES_PER_PAGE, rng)
    real_va = build_patch_bank(real_va_p, PATCHES_PER_PAGE, rng)
    sim_tr = build_patch_bank(sim_tr_p, PATCHES_PER_PAGE, rng)
    sim_va = build_patch_bank(sim_va_p, PATCHES_PER_PAGE, rng)
    print(
        f"[data] Patches ({PATCH_SIZE}x{PATCH_SIZE}): "
        f"real_tr={len(real_tr)}, real_va={len(real_va)}, sim_tr={len(sim_tr)}, sim_va={len(sim_va)} "
        f"({time.perf_counter() - t_load:.1f}s)"
    )

    gen = StridelessStrokeRefiner(
        base_ch=20,
        dilations=(1, 2, 4, 2, 1),
        max_delta=0.28,
        noise_std=0.04,
        ink_gate=True,
        bg_gate_floor=0.12,
    ).to(device)
    disc = PatchDiscriminator(base_ch=24).to(device)
    n_params_g = sum(p.numel() for p in gen.parameters())
    n_params_d = sum(p.numel() for p in disc.parameters())
    print(f"[model] StridelessStrokeRefiner params={n_params_g:,} | PatchDiscriminator params={n_params_d:,}")

    opt_g = torch.optim.Adam(gen.parameters(), lr=LR_G, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_D, betas=(0.5, 0.999))

    t_train = time.perf_counter()
    for step in range(1, TRAIN_STEPS + 1):
        r_idx = rng.integers(0, len(real_tr), size=BATCH_SIZE)
        s_idx = rng.integers(0, len(sim_tr), size=BATCH_SIZE)
        xr = torch.from_numpy(real_tr[r_idx, None, :, :])
        xs = torch.from_numpy(sim_tr[s_idx, None, :, :])

        # Update D
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            xf_det = gen(xs)
        d_real, _ = disc(xr)
        d_fake, _ = disc(xf_det)
        loss_d = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
        loss_d.backward()
        opt_d.step()

        # Update G (adv + feature matching + structural ink + edge moments + FFT spectral power)
        opt_g.zero_grad(set_to_none=True)
        xf = gen(xs)
        d_fake_g, f_fake = disc(xf)
        with torch.no_grad():
            _, f_real = disc(xr)
        loss_adv = -d_fake_g.mean()
        loss_fm = sum(F.l1_loss(ff.mean(dim=(0, 2, 3)), fr.mean(dim=(0, 2, 3))) for ff, fr in zip(f_fake, f_real))
        loss_struct = structural_ink_loss(xf, xs)
        loss_edge = edge_moment_loss(xf, xr)
        loss_spec = spectral_power_loss(xf, xr)
        loss_g = 0.25 * loss_adv + 0.60 * loss_fm + 1.90 * loss_struct + 1.10 * loss_edge + 0.45 * loss_spec
        loss_g.backward()
        opt_g.step()

        if step == 1 or step % 55 == 0 or step == TRAIN_STEPS:
            print(
                f"  step {step:3d}/{TRAIN_STEPS} | loss_d={loss_d.item():.3f} "
                f"adv={loss_adv.item():.3f} struct={loss_struct.item():.3f} "
                f"edge={loss_edge.item():.3f} spec={loss_spec.item():.3f} "
                f"({time.perf_counter() - t_train:.1f}s)"
            )
    train_sec = time.perf_counter() - t_train

    gen.eval()
    with torch.no_grad():
        def _refine_bank(arr: np.ndarray) -> np.ndarray:
            outs: List[np.ndarray] = []
            for i in range(0, len(arr), 64):
                xb = torch.from_numpy(arr[i : i + 64, None, :, :])
                outs.append(gen(xb).squeeze(1).numpy())
            return np.concatenate(outs, axis=0)

        sim_tr_ref = _refine_bank(sim_tr)
        sim_va_ref = _refine_bank(sim_va)

    # Also test light MTF + grain + JPEG pass on top of strideless refined patches
    mtf_rng_tr = np.random.default_rng(SEED + 700)
    mtf_rng_va = np.random.default_rng(SEED + 701)
    sim_tr_ref_mtf = apply_light_mtf_jpeg_pass(sim_tr_ref, rng=mtf_rng_tr, psf_sigma=0.42, grain_std=0.008, jpeg_quality=88)
    sim_va_ref_mtf = apply_light_mtf_jpeg_pass(sim_va_ref, rng=mtf_rng_va, psf_sigma=0.42, grain_std=0.008, jpeg_quality=88)

    # Normalize after MTF/JPEG pass to match detector input normalization
    sim_tr_ref_mtf = np.stack([normalize_gray_robust(p) for p in sim_tr_ref_mtf], axis=0)
    sim_va_ref_mtf = np.stack([normalize_gray_robust(p) for p in sim_va_ref_mtf], axis=0)

    print("[eval] Running independent held-out patch_gray & patch_binary classifiers...")
    gray_before_auc, (gray_frozen_raw_auc, gray_frozen_mtf_auc) = train_eval_cnn_and_score(
        real_tr, sim_tr, real_va, sim_va, extra_sims_val=[sim_va_ref, sim_va_ref_mtf], epochs=10, seed=101
    )
    gray_retrained_raw_auc, _ = train_eval_cnn_and_score(
        real_tr, sim_tr_ref, real_va, sim_va_ref, epochs=10, seed=102
    )
    gray_retrained_mtf_auc, _ = train_eval_cnn_and_score(
        real_tr, sim_tr_ref_mtf, real_va, sim_va_ref_mtf, epochs=10, seed=103
    )

    real_tr_bin = to_binary_bank(real_tr)
    real_va_bin = to_binary_bank(real_va)
    sim_tr_bin = to_binary_bank(sim_tr)
    sim_va_bin = to_binary_bank(sim_va)
    sim_tr_ref_bin = to_binary_bank(sim_tr_ref)
    sim_va_ref_bin = to_binary_bank(sim_va_ref)
    sim_tr_ref_mtf_bin = to_binary_bank(sim_tr_ref_mtf)
    sim_va_ref_mtf_bin = to_binary_bank(sim_va_ref_mtf)

    bin_before_auc, (bin_frozen_raw_auc, bin_frozen_mtf_auc) = train_eval_cnn_and_score(
        real_tr_bin, sim_tr_bin, real_va_bin, sim_va_bin,
        extra_sims_val=[sim_va_ref_bin, sim_va_ref_mtf_bin], epochs=10, seed=201
    )
    bin_retrained_raw_auc, _ = train_eval_cnn_and_score(
        real_tr_bin, sim_tr_ref_bin, real_va_bin, sim_va_ref_bin, epochs=10, seed=202
    )
    bin_retrained_mtf_auc, _ = train_eval_cnn_and_score(
        real_tr_bin, sim_tr_ref_mtf_bin, real_va_bin, sim_va_ref_mtf_bin, epochs=10, seed=203
    )

    stroke_pres_raw = compute_stroke_preservation(sim_va, sim_va_ref)
    stroke_pres_mtf = compute_stroke_preservation(sim_va, sim_va_ref_mtf)

    stats_real = compute_micro_physics_stats(real_va)
    stats_before = compute_micro_physics_stats(sim_va)
    stats_after_raw = compute_micro_physics_stats(sim_va_ref)
    stats_after_mtf = compute_micro_physics_stats(sim_va_ref_mtf)

    # Full-page CPU latency (2200x1600)
    dummy_page = torch.rand(1, 1, 2200, 1600)
    with torch.no_grad():
        _ = gen(dummy_page[:, :, :256, :256])
        t_inf = time.perf_counter()
        _ = gen(dummy_page)
        fullpage_cpu_ms = (time.perf_counter() - t_inf) * 1000.0

    results = {
        "config": {
            "architecture": "StridelessStrokeRefiner(base_ch=20, dilations=(1,2,4,2,1), ink_gate=True)",
            "device": "cpu",
            "cpu_threads": torch.get_num_threads(),
            "patch_size": PATCH_SIZE,
            "n_train_pages_per_domain": N_TRAIN_PAGES,
            "n_val_pages_per_domain": N_VAL_PAGES,
            "train_steps": TRAIN_STEPS,
            "refiner_params": n_params_g,
            "train_wall_sec": round(train_sec, 1),
            "total_wall_sec": round(time.perf_counter() - t0, 1),
        },
        "patch_gray_auc": {
            "before": round(gray_before_auc, 4),
            "after_raw_frozen": round(float(gray_frozen_raw_auc), 4),
            "after_raw_retrained": round(gray_retrained_raw_auc, 4),
            "after_mtf_jpeg_frozen": round(float(gray_frozen_mtf_auc), 4),
            "after_mtf_jpeg_retrained": round(gray_retrained_mtf_auc, 4),
        },
        "patch_binary_auc": {
            "before": round(bin_before_auc, 4),
            "after_raw_frozen": round(float(bin_frozen_raw_auc), 4),
            "after_raw_retrained": round(bin_retrained_raw_auc, 4),
            "after_mtf_jpeg_frozen": round(float(bin_frozen_mtf_auc), 4),
            "after_mtf_jpeg_retrained": round(bin_retrained_mtf_auc, 4),
        },
        "stroke_preservation_raw": stroke_pres_raw,
        "stroke_preservation_mtf_jpeg": stroke_pres_mtf,
        "micro_physics_val": {
            "real": stats_real,
            "sim_before": stats_before,
            "sim_after_raw": stats_after_raw,
            "sim_after_mtf_jpeg": stats_after_mtf,
        },
        "inference_latency": {
            "page_hw": [2200, 1600],
            "cpu_ms_per_page": round(fullpage_cpu_ms, 1),
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== STRIDELESS REFINER RESULTS ===")
    print(json.dumps(results, indent=2))
    print(f"[saved] {OUT_JSON}")


if __name__ == "__main__":
    main()
