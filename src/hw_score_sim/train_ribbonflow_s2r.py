"""CLI Trainer for RibbonFlow-S2R Skeleton-Aligned 4-Step OT-Flow (Phase 1b).

Trains ``RibbonFlowS2RNet`` on linear interpolations ``D_t = (1 - t) * D_0_hat + t * D_1``
where ``D_0_hat = synth_profile_from_skeleton(D_1)`` shares exact centerlines with the
extracted front-ink crop ``D_1`` (zero layout mismatch). Supports atomic ``.tmp -> rename``
5-minute checkpointing, EMA weights, warped-frame OD floor consistency loss, and CPU
``--dry-run`` smoke verification (real forward/backward step, zero fake metrics).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import ribbonflow_s2r as rf


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def _update_ema(ema_model: Any, model: Any, decay: float = 0.995) -> None:
    import torch

    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)


def _load_manifest_rows(manifest_path: str | None) -> list[dict[str, Any]]:
    if not manifest_path or not Path(manifest_path).is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def _synth_realish_front_ink(crop_size: int, sp: float, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a clean front-ink crop with edge variation for dry-run / fallback."""
    d1 = np.zeros((crop_size, crop_size), dtype=np.float32)
    y_base = int(rng.integers(max(3, crop_size // 5), max(4, crop_size // 2)))
    for k in range(5):
        yk = round(y_base + k * sp)
        if 0 <= yk < crop_size:
            mod = rng.uniform(0.7, 1.3, size=crop_size).astype(np.float32)
            d1[yk, :] = np.clip(0.95 * mod, 0.0, 2.5)
    # Notehead + stem + dot
    cy = min(crop_size - 6, max(5, y_base + round(1.5 * sp)))
    cx = crop_size // 2
    d1[max(0, cy - 3) : min(crop_size, cy + 3), max(0, cx - 4) : min(crop_size, cx + 4)] = float(rng.uniform(1.1, 1.9))
    d1[max(0, cy - 14) : cy, min(crop_size - 2, cx + 3) : min(crop_size, cx + 5)] = float(rng.uniform(1.0, 1.7))
    dot_y = min(crop_size - 3, cy + 5)
    dot_x = min(crop_size - 3, cx + 7)
    d1[dot_y : dot_y + 2, dot_x : dot_x + 2] = float(rng.uniform(1.0, 1.6))
    return d1


def _sample_aligned_pair_batch(
    batch_size: int,
    crop_size: int,
    rng: np.random.Generator,
    rows: list[dict[str, Any]],
    separator: Any | None,
    device: Any,
) -> dict[str, np.ndarray]:
    """Build skeleton-aligned ``(D_0_hat, D_1, era, sp)`` batch."""
    import torch

    d0_arr = np.empty((batch_size, 1, crop_size, crop_size), dtype=np.float32)
    d1_arr = np.empty((batch_size, 1, crop_size, crop_size), dtype=np.float32)
    eras = np.empty((batch_size,), dtype=np.int64)
    sp_val = float(rng.uniform(8.0, 14.0))

    for i in range(batch_size):
        d1: np.ndarray | None = None
        era_i = int(rng.integers(0, len(rf.ERAS)))
        if rows:
            row = rows[int(rng.integers(0, len(rows)))]
            era_i = rf.resolve_era_idx(row.get("era"), default=era_i)
            img_path = row.get("image_path") or row.get("path")
            if img_path and Path(img_path).is_file():
                try:
                    im = Image.open(img_path).convert("RGB")
                    w, h = im.size
                    if w < crop_size or h < crop_size:
                        im = im.resize((max(w, crop_size), max(h, crop_size)), Image.Resampling.BILINEAR)
                        w, h = im.size
                    x0 = int(rng.integers(0, w - crop_size + 1))
                    y0 = int(rng.integers(0, h - crop_size + 1))
                    patch = np.asarray(im.crop((x0, y0, x0 + crop_size, y0 + crop_size)), dtype=np.float32) / np.float32(255.0)
                    if separator is not None:
                        with torch.inference_mode():
                            pt = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).to(device)
                            et = torch.tensor([era_i], device=device, dtype=torch.long)
                            d1 = separator(pt, et)["d_front_ink"][0, 0].cpu().numpy().astype(np.float32)
                    else:
                        from . import ribbon_ductus as rd

                        d1 = rd.separate_beer_lambert_manuscript(patch, sp=sp_val)["D_ink"]
                except OSError:
                    d1 = None

        if d1 is None:
            d1 = _synth_realish_front_ink(crop_size, sp_val, rng)
        d0_hat = rf.synth_profile_from_skeleton(d1, sp=sp_val)
        d0_arr[i, 0] = d0_hat
        d1_arr[i, 0] = d1
        eras[i] = era_i

    return {"d0_hat": d0_arr, "d1": d1_arr, "era": eras, "sp": np.array(sp_val, dtype=np.float32)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train RibbonFlow-S2R 4-step OT-Flow (Phase 1b).")
    p.add_argument("--separator-ckpt", type=str, default=None)
    p.add_argument("--real-hw-manifest", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--crop-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ot-steps", type=int, default=4)
    p.add_argument("--max-uy-staff-sp", type=float, default=0.04)
    p.add_argument("--max-rel-uy-sp", type=float, default=0.08)
    p.add_argument("--min-jac-det", type=float, default=0.55)
    p.add_argument("--warped-frame-od-floor", action="store_true")
    p.add_argument("--topology-lock", action="store_true")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save-every-minutes", type=float, default=5.0)
    p.add_argument("--hf-sync-every-minutes", type=float, default=10.0)
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-subdir", type=str, default=None)
    p.add_argument("--seed", type=int, default=4906)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    import torch
    import torch.nn.functional as F

    args = build_arg_parser().parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.manual_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    steps = 1 if args.dry_run else max(1, int(args.steps))
    batch_size = min(int(args.batch_size), 2) if args.dry_run else max(1, int(args.batch_size))
    crop_size = min(int(args.crop_size), 64) if args.dry_run else max(32, int(args.crop_size))

    separator = None
    if args.separator_ckpt and Path(args.separator_ckpt).is_file():
        ckpt_s = torch.load(args.separator_ckpt, map_location=device, weights_only=False)
        separator = rf.FrontInkSeparator(**ckpt_s.get("model_config", {})).to(device).eval()
        separator.load_state_dict(ckpt_s.get("ema_state_dict") or ckpt_s["model_state_dict"], strict=True)

    rows = _load_manifest_rows(args.real_hw_manifest)
    model_cfg = {
        "max_uy_staff_sp": float(args.max_uy_staff_sp),
        "max_rel_uy_sp": float(args.max_rel_uy_sp),
        "min_jac_det": float(args.min_jac_det),
        "use_micro_warp": True,
    }
    model = rf.RibbonFlowS2RNet(**model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)

    out_dir = Path(args.out_dir) if args.out_dir else None
    start_step = 0
    if out_dir is not None and (out_dir / "ribbonflow_s2r_last.pt").is_file() and not args.dry_run:
        ckpt = torch.load(str(out_dir / "ribbonflow_s2r_last.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt["ema_state_dict"])
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))

    use_amp = device.type == "cuda" and args.precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    save_interval = max(1.0, float(args.save_every_minutes) * 60.0)
    last_save_t = time.monotonic()

    last_loss = 0.0
    last_floor_loss = 0.0
    last_grad_norm = 0.0
    model.train()
    for step in range(start_step + 1, start_step + steps + 1):
        batch = _sample_aligned_pair_batch(batch_size, crop_size, rng, rows, separator, device)
        d0_t = torch.from_numpy(batch["d0_hat"]).to(device)
        d1_t = torch.from_numpy(batch["d1"]).to(device)
        era_t = torch.from_numpy(batch["era"]).to(device)
        sp_val = float(batch["sp"])

        t_t = torch.rand((batch_size,), device=device, dtype=torch.float32)
        t_view = t_t.view(batch_size, 1, 1, 1)
        d_interp = (1.0 - t_view) * d0_t + t_view * d1_t
        target_v = d1_t - d0_t

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v_pred, ux, uy = model(d_interp, t_t, era_t, sp=sp_val, return_warp=True)
            loss_ot = F.mse_loss(v_pred, target_v)
            loss_floor = torch.tensor(0.0, device=device, dtype=loss_ot.dtype)
            if args.warped_frame_od_floor:
                d_warped = rf.warp_optical_density(d0_t, ux, uy)
                d_est = torch.clamp(d_interp + (1.0 - t_view) * v_pred, min=0.0, max=5.0)
                w_fg = (d_warped > 1e-4).to(dtype=d_est.dtype)
                deficit = F.relu(0.62 * d_warped - d_est) * w_fg
                loss_floor = (deficit * deficit).mean()
            loss = loss_ot + 0.25 * loss_floor
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        last_loss = float(loss_ot.detach().item())
        last_floor_loss = float(loss_floor.detach().item())
        last_grad_norm = float(grad_norm.item())
        if not np.isfinite(last_loss) or not np.isfinite(last_grad_norm):
            raise RuntimeError(f"Non-finite RibbonFlow state at step {step}: loss={last_loss}, grad={last_grad_norm}")
        opt.step()
        _update_ema(ema_model, model, decay=0.995)

        now = time.monotonic()
        should_save = out_dir is not None and ((now - last_save_t) >= save_interval or step == start_step + steps)
        if should_save and out_dir is not None:
            payload = {
                "step": step,
                "model_config": model_cfg,
                "ot_steps": int(args.ot_steps),
                "warped_frame_od_floor": bool(args.warped_frame_od_floor),
                "topology_lock": bool(args.topology_lock),
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "loss_ot": last_loss,
                "loss_floor": last_floor_loss,
                "grad_norm": last_grad_norm,
            }
            _atomic_torch_save(out_dir / "ribbonflow_s2r_last.pt", payload)
            _atomic_torch_save(
                out_dir / "ribbonflow_s2r_ema.pt",
                {"step": step, "model_config": model_cfg, "ot_steps": int(args.ot_steps), "ema_state_dict": ema_model.state_dict()},
            )
            _atomic_write_json(
                out_dir / "train_state.json",
                {
                    "stage": "phase1b_otflow",
                    "step": step,
                    "dry_run": bool(args.dry_run),
                    "batch_size": batch_size,
                    "crop_size": crop_size,
                    "ot_steps": int(args.ot_steps),
                    "device": str(device),
                    "precision": args.precision,
                    "params": rf.count_parameters(model),
                    "loss_ot": last_loss,
                    "loss_floor": last_floor_loss,
                    "grad_norm": last_grad_norm,
                },
            )
            last_save_t = now

    summary = {
        "status": "ok",
        "stage": "phase1b_otflow",
        "dry_run": bool(args.dry_run),
        "steps_run": steps,
        "batch_size": batch_size,
        "crop_size": crop_size,
        "ot_steps": int(args.ot_steps),
        "params": rf.count_parameters(model),
        "loss_ot": last_loss,
        "loss_floor": last_floor_loss,
        "grad_norm": last_grad_norm,
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
