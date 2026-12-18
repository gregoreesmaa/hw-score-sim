r"""Train Pixel-Space G-Buffer + Exemplar-Style Ink/Paper Refiner (EpeInkRefiner).

Designed for RTX 4080 SUPER (16 GB, 512x512 crops, BF16/FP32, ~8 GB VRAM) and
CPU smoke tests (`CUDA_VISIBLE_DEVICES="" --device cpu --crop-size 64 --steps 2`).

Reads a JSONL `--pairs-manifest` of pseudo-paired inverse-binarized real HW crops.
Each JSONL row supports flexible keys:
  - Required: `real_path` (or `target_path` / `image_path`) -> RGB real HW crop
  - Optional: `mask_path` (or `stroke_mask_path`) -> 1-ch binary/soft stroke mask
              (auto-computed via local Sauvola inverse binarization if omitted)
  - Optional: `sdf_path` -> float32 `.npy` or uint8 PNG SDF (auto-computed if omitted)
  - Optional: `staff_mask_path`, `micro_glyph_mask_path` (for 4-ch G-Buffer)
  - Optional: `style_path` / `ref_path` (defaults to `real_path`)

Relative paths in the manifest are resolved against the manifest's parent directory.

Usage (RTX 4080 SUPER):
    python scripts/train_neural_ink_refiner.py \
        --pairs-manifest D:\tmp\real_hw_pairs\manifest.jsonl \
        --out-dir D:\tmp\epe_ink_refiner_run1 \
        --steps 5000 --batch-size 4 --crop-size 512 --precision bf16 --save-every 500
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow running directly from repo root or scripts/ without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hw_score_sim.epe_ink_refiner import (  # noqa: E402
    EpeInkRefiner,
    EpeInkRefinerConfig,
    FLSeSimLoss,
    FrozenOMRConsistencyLoss,
    MultiScalePatchDiscriminator,
    SupervisedInkPaperLoss,
    build_music_gbuffer_np,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
    inverse_binarize_real_hw_np,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_path(raw: Optional[str], base_dir: Path) -> Optional[Path]:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p)


def _load_rgb01(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def _load_mask01(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return np.clip(arr, 0.0, 1.0)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _load_sdf(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return np.clip(arr, -1.0, 1.0)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.clip(arr * 2.0 - 1.0, -1.0, 1.0)


def _random_crop_or_pad(
    arr: np.ndarray,
    y0: int,
    x0: int,
    crop_size: int,
    pad_val: float = 0.0,
) -> np.ndarray:
    h, w = arr.shape[:2]
    if h < crop_size or w < crop_size:
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)
        if arr.ndim == 2:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=pad_val)
        else:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=pad_val)
    return arr[y0 : y0 + crop_size, x0 : x0 + crop_size]


class PseudoPairedRealHWDataset(Dataset):
    """Dataset of pseudo-paired inverse-binarized real HW crops from a JSONL manifest."""

    def __init__(
        self,
        manifest_path: Path,
        crop_size: int = 512,
        in_channels: int = 2,
        sdf_radius: float = 16.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent
        self.crop_size = int(crop_size)
        self.in_channels = int(in_channels)
        self.sdf_radius = float(sdf_radius)
        self.seed = int(seed)

        self.rows: List[Dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                real_key = (
                    row.get("real_rgb_path")
                    or row.get("real_path")
                    or row.get("target_path")
                    or row.get("image_path")
                )
                rp = _resolve_path(real_key, self.base_dir)
                if rp is not None and rp.exists():
                    row["_resolved_real"] = rp
                    self.rows.append(row)

        if not self.rows:
            raise ValueError(f"No valid existing image rows found in manifest: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx % len(self.rows)]
        real_rgb = _load_rgb01(row["_resolved_real"])
        h, w = real_rgb.shape[:2]

        cs = self.crop_size
        y0 = random.randint(0, max(0, h - cs)) if h > cs else 0
        x0 = random.randint(0, max(0, w - cs)) if w > cs else 0

        real_crop = _random_crop_or_pad(real_rgb, y0, x0, cs, pad_val=0.95)

        mask_p = _resolve_path(row.get("mask_path") or row.get("stroke_mask_path"), self.base_dir)
        if mask_p is not None and mask_p.exists():
            mask_full = _load_mask01(mask_p)
            stroke_mask = _random_crop_or_pad(mask_full, y0, x0, cs, pad_val=0.0)
        else:
            stroke_mask = inverse_binarize_real_hw_np(real_crop)

        sdf_p = _resolve_path(row.get("sdf_path"), self.base_dir)
        if sdf_p is not None and sdf_p.exists():
            sdf_full = _load_sdf(sdf_p)
            sdf_crop: Optional[np.ndarray] = _random_crop_or_pad(sdf_full, y0, x0, cs, pad_val=-1.0)
        else:
            sdf_crop = None

        staff_crop: Optional[np.ndarray] = None
        micro_crop: Optional[np.ndarray] = None
        include_sem = self.in_channels > 2
        if include_sem:
            st_p = _resolve_path(row.get("staff_mask_path"), self.base_dir)
            mg_p = _resolve_path(row.get("micro_glyph_mask_path"), self.base_dir)
            if st_p is not None and st_p.exists():
                staff_crop = _random_crop_or_pad(_load_mask01(st_p), y0, x0, cs, pad_val=0.0)
            if mg_p is not None and mg_p.exists():
                micro_crop = _random_crop_or_pad(_load_mask01(mg_p), y0, x0, cs, pad_val=0.0)

        gb = build_music_gbuffer_np(
            stroke_mask=stroke_mask,
            foreground_sdf=sdf_crop,
            staff_mask=staff_crop,
            micro_glyph_mask=micro_crop,
            sdf_radius=self.sdf_radius,
            include_semantic=include_sem,
        )

        style_p = _resolve_path(row.get("style_path") or row.get("ref_path"), self.base_dir)
        if style_p is not None and style_p.exists():
            style_full = _load_rgb01(style_p)
            sh, sw = style_full.shape[:2]
            sy0 = random.randint(0, max(0, sh - cs)) if sh > cs else 0
            sx0 = random.randint(0, max(0, sw - cs)) if sw > cs else 0
            style_crop = _random_crop_or_pad(style_full, sy0, sx0, cs, pad_val=0.95)
        else:
            style_crop = real_crop

        # Random horizontal flip keeps music geometry valid for ink-physics learning
        if random.random() < 0.5:
            real_crop = np.ascontiguousarray(real_crop[:, ::-1, :])
            gb = np.ascontiguousarray(gb[:, :, ::-1])
            style_crop = np.ascontiguousarray(style_crop[:, ::-1, :])

        return {
            "gbuffer": torch.from_numpy(gb.astype(np.float32)),
            "target_rgb": torch.from_numpy(real_crop.transpose(2, 0, 1).astype(np.float32)),
            "ref_rgb": torch.from_numpy(style_crop.transpose(2, 0, 1).astype(np.float32)),
        }


def save_side_by_side_grid(
    gbuffer: torch.Tensor,
    ref_rgb: torch.Tensor,
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    out_path: Path,
    max_rows: int = 4,
) -> Path:
    """Save a side-by-side PNG grid: [Stroke Mask | Style Exemplar | Refined Output | Target Real HW]."""
    b = min(int(gbuffer.shape[0]), int(max_rows))
    rows_img: List[np.ndarray] = []
    for i in range(b):
        m = (1.0 - gbuffer[i, 0].detach().float().clamp(0.0, 1.0).cpu().numpy())
        m_rgb = np.repeat(m[..., None], 3, axis=-1)
        ref = ref_rgb[i].detach().float().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
        pred = pred_rgb[i].detach().float().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
        tgt = target_rgb[i].detach().float().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
        row = np.concatenate([m_rgb, ref, pred, tgt], axis=1)
        rows_img.append(row)
    grid = np.concatenate(rows_img, axis=0)
    u8 = np.clip(np.round(grid * 255.0), 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGB").save(out_path)
    return out_path


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train EpeInkRefiner (Pixel-Space G-Buffer + Style Refiner)")
    p.add_argument("--pairs-manifest", type=str, required=True, help="Path to JSONL pairs manifest")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & visuals")
    p.add_argument("--steps", type=int, default=5000, help="Total training optimizer steps")
    p.add_argument("--batch-size", type=int, default=4, help="Batch size (4 for 512x512 on 16GB 4080S)")
    p.add_argument("--crop-size", type=int, default=512, help="Square crop size in pixels")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 on Windows safe default)")
    p.add_argument("--precision", type=str, choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--device", type=str, choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--base-ch", type=int, default=152, help="Base channels (152 -> ~8.12M params)")
    p.add_argument("--in-channels", type=int, default=2, help="2=[mask,sdf] or 4=[mask,sdf,staff,micro]")
    p.add_argument("--style-dim", type=int, default=64, help="Exemplar style embedding dimension")
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=2e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--style-swap-prob", type=float, default=0.35, help="Prob of cross-batch style swap")
    p.add_argument("--w-recon", type=float, default=4.0, help="Weight for supervised pixel/perceptual loss")
    p.add_argument("--w-lsesim", type=float, default=1.5, help="Weight for F-LSeSim structural loss")
    p.add_argument("--w-gan", type=float, default=0.15, help="Weight for Multi-Scale PatchGAN hinge loss")
    p.add_argument("--w-fm", type=float, default=1.0, help="Weight for discriminator feature matching")
    p.add_argument("--w-omr", type=float, default=0.0, help="Weight for optional frozen-OMR hinge consistency")
    p.add_argument("--use-lpips", action="store_true", help="Enable VGG LPIPS if lpips package is installed")
    p.add_argument("--save-every", type=int, default=500, help="Save checkpoint every N steps")
    p.add_argument("--vis-every", type=int, default=250, help="Save side-by-side PNG grid every N steps")
    p.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume from")
    p.add_argument("--seed", type=int, default=42)
    return p


def run_training(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_argparser().parse_args(argv)
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_bf16 = (args.precision == "bf16") and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = PseudoPairedRealHWDataset(
        manifest_path=Path(args.pairs_manifest),
        crop_size=args.crop_size,
        in_channels=args.in_channels,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=min(args.batch_size, len(ds)),
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    cfg = EpeInkRefinerConfig(
        in_channels=args.in_channels,
        base_ch=args.base_ch,
        style_dim=args.style_dim,
    )
    gen = EpeInkRefiner(cfg).to(device)
    disc = MultiScalePatchDiscriminator(in_ch=3, base_ch=max(24, min(48, args.base_ch // 2))).to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.5, 0.999), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999), weight_decay=1e-4)

    lsesim_loss_fn = FLSeSimLoss(patch_size=5, num_samples=64).to(device)
    recon_loss_fn = SupervisedInkPaperLoss(use_lpips=args.use_lpips).to(device)
    omr_loss_fn = FrozenOMRConsistencyLoss(omr_fn=None, margin=0.05).to(device)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ckpt["model_state_dict"])
        if "disc_state_dict" in ckpt:
            disc.load_state_dict(ckpt["disc_state_dict"])
        start_step = int(ckpt.get("step", 0))

    log_path = out_dir / "train_log.jsonl"
    data_iter = iter(loader)
    t0 = time.perf_counter()
    last_metrics: Dict[str, Any] = {}
    saved_ckpts: List[str] = []
    saved_grids: List[str] = []

    gen.train()
    disc.train()

    for step in range(start_step + 1, start_step + args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        gb = batch["gbuffer"].to(device, non_blocking=True)
        target_rgb = batch["target_rgb"].to(device, non_blocking=True)
        ref_rgb = batch["ref_rgb"].to(device, non_blocking=True)

        # Optional cross-batch style swap so FiLM learns style disentanglement
        swapped = False
        if gb.shape[0] > 1 and random.random() < args.style_swap_prob:
            perm = torch.roll(torch.arange(gb.shape[0], device=device), shifts=1)
            ref_in = ref_rgb[perm]
            swapped = True
        else:
            ref_in = ref_rgb

        # --- 1. Discriminator Step ---
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            with torch.no_grad():
                fake_rgb_det = gen(gb, ref_rgb=ref_in)
            real_logits, _ = disc(target_rgb)
            fake_logits, _ = disc(fake_rgb_det)
            loss_d = hinge_d_loss(real_logits, fake_logits)

        loss_d.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
        opt_d.step()

        # --- 2. Generator Step ---
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            pred_rgb = gen(gb, ref_rgb=ref_in)
            loss_lsesim = lsesim_loss_fn(gb[:, 0:1], pred_rgb)

            fake_logits_g, fake_feats_g = disc(pred_rgb)
            loss_gan = hinge_g_loss(fake_logits_g)

            if not swapped:
                loss_recon, recon_parts = recon_loss_fn(pred_rgb, target_rgb)
                with torch.no_grad():
                    _, real_feats = disc(target_rgb)
                loss_fm = feature_matching_loss(real_feats, fake_feats_g)
            else:
                # When style is swapped, match target style exemplar mean/std color rather than pixel L1
                loss_recon = F.l1_loss(pred_rgb.mean(dim=(2, 3)), ref_in.mean(dim=(2, 3))) + 0.5 * F.l1_loss(
                    pred_rgb.std(dim=(2, 3)), ref_in.std(dim=(2, 3))
                )
                recon_parts = {"recon_charb": float(loss_recon.detach().item()), "recon_percep": 0.0}
                loss_fm = pred_rgb.new_zeros(())

            loss_omr = (
                omr_loss_fn((1.0 - gb[:, 0:1]).repeat(1, 3, 1, 1), pred_rgb)
                if args.w_omr > 0.0
                else pred_rgb.new_zeros(())
            )

            loss_g = (
                args.w_recon * loss_recon
                + args.w_lsesim * loss_lsesim
                + args.w_gan * loss_gan
                + args.w_fm * loss_fm
                + args.w_omr * loss_omr
            )

        loss_g.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(gen.parameters(), args.grad_clip)
        opt_g.step()

        elapsed = time.perf_counter() - t0
        last_metrics = {
            "step": step,
            "loss_g": float(loss_g.detach().item()),
            "loss_d": float(loss_d.detach().item()),
            "loss_recon": float(loss_recon.detach().item()),
            "loss_lsesim": float(loss_lsesim.detach().item()),
            "loss_gan": float(loss_gan.detach().item()),
            "loss_fm": float(loss_fm.detach().item()),
            "swapped_style": swapped,
            "sec_elapsed": round(elapsed, 3),
            **recon_parts,
        }

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(last_metrics) + "\n")

        is_last = step == (start_step + args.steps)
        if (args.vis_every > 0 and step % args.vis_every == 0) or is_last:
            grid_path = save_side_by_side_grid(
                gb, ref_in, pred_rgb, target_rgb, out_dir / f"vis_step_{step:06d}.png"
            )
            saved_grids.append(str(grid_path))

        if (args.save_every > 0 and step % args.save_every == 0) or is_last:
            ckpt_payload = {
                "step": step,
                "config": dataclasses.asdict(cfg),
                "model_state_dict": gen.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "metrics": last_metrics,
            }
            step_ckpt = out_dir / f"ckpt_step_{step:06d}.pt"
            latest_ckpt = out_dir / "ckpt_latest.pt"
            torch.save(ckpt_payload, step_ckpt)
            torch.save(ckpt_payload, latest_ckpt)
            saved_ckpts.append(str(step_ckpt))

    return {
        "device": str(device),
        "precision": "bf16" if use_bf16 else "fp32",
        "param_count": gen.param_count(),
        "steps_completed": args.steps,
        "last_metrics": last_metrics,
        "saved_ckpts": saved_ckpts,
        "saved_grids": saved_grids,
        "log_path": str(log_path),
    }


def main() -> None:
    summary = run_training()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
