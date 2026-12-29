"""CLI Trainer for RibbonFlow-S2R Front-Ink Beer-Lambert Separator (Phase 1a).

Supports atomic ``.tmp -> os.replace`` checkpointing every ``--save-every-minutes``,
EMA weights, optional real-paper-bank tar/dir sampling, and CPU ``--dry-run`` smoke
verification (real forward/backward step, zero fake metrics).
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import tarfile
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


def _load_paper_crop(bank_path: str | None, crop_size: int, rng: np.random.Generator) -> np.ndarray:
    """Load a random paper patch from a folder or tar archive, else synthesize parchment."""
    if bank_path and Path(bank_path).exists():
        p = Path(bank_path)
        try:
            if p.is_dir():
                imgs = [f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
                if imgs:
                    choice = imgs[int(rng.integers(0, len(imgs)))]
                    im = Image.open(choice).convert("RGB")
                else:
                    im = None
            elif tarfile.is_tarfile(p):
                with tarfile.open(p, "r:*") as tf:
                    members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".png", ".jpg", ".jpeg"))]
                    im = None
                    if members:
                        mem = members[int(rng.integers(0, len(members)))]
                        fobj = tf.extractfile(mem)
                        if fobj is not None:
                            im = Image.open(io.BytesIO(fobj.read())).convert("RGB")
            else:
                im = None
            if im is not None:
                w, h = im.size
                if w < crop_size or h < crop_size:
                    im = im.resize((max(w, crop_size), max(h, crop_size)), Image.Resampling.BILINEAR)
                    w, h = im.size
                x0 = int(rng.integers(0, w - crop_size + 1))
                y0 = int(rng.integers(0, h - crop_size + 1))
                return np.asarray(im.crop((x0, y0, x0 + crop_size, y0 + crop_size)), dtype=np.float32) / np.float32(255.0)
        except OSError:
            pass

    yy, xx = np.indices((crop_size, crop_size), dtype=np.float32)
    base = rng.uniform(0.76, 0.96)
    warm_g = rng.uniform(0.02, 0.08)
    warm_b = rng.uniform(0.06, 0.18)
    grad_x = rng.uniform(-0.08, 0.08) * (xx / max(crop_size - 1, 1))
    grad_y = rng.uniform(-0.08, 0.08) * (yy / max(crop_size - 1, 1))
    grain = rng.normal(0.0, 0.012, size=(crop_size, crop_size, 1)).astype(np.float32)
    paper = np.stack([base + grad_x + grad_y, base - warm_g + grad_x + grad_y, base - warm_b + grad_x + grad_y], axis=2)
    return np.clip(paper + grain, np.float32(0.25), np.float32(0.99)).astype(np.float32)


def _synth_stroke_od(crop_size: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize simple staff lines + noteheads + dots optical density crop."""
    d = np.zeros((crop_size, crop_size), dtype=np.float32)
    sp = float(rng.uniform(7.0, 15.0))
    y_base = int(rng.integers(max(4, crop_size // 6), max(5, crop_size // 2)))
    for k in range(5):
        yk = round(y_base + k * sp)
        if 0 <= yk < crop_size:
            d[yk, :] = float(rng.uniform(0.55, 1.15))
    n_notes = int(rng.integers(2, 7))
    for _ in range(n_notes):
        cy = int(rng.integers(4, max(5, crop_size - 4)))
        cx = int(rng.integers(4, max(5, crop_size - 4)))
        ry = max(2, round(0.32 * sp))
        rx = max(2, round(0.45 * sp))
        y0, y1 = max(0, cy - ry), min(crop_size, cy + ry)
        x0, x1 = max(0, cx - rx), min(crop_size, cx + rx)
        d[y0:y1, x0:x1] = np.maximum(d[y0:y1, x0:x1], float(rng.uniform(1.0, 2.0)))
    # Staccato dots
    for _ in range(3):
        dy = int(rng.integers(1, max(2, crop_size - 2)))
        dx = int(rng.integers(1, max(2, crop_size - 2)))
        d[dy : dy + 2, dx : dx + 2] = float(rng.uniform(0.9, 1.6))
    return d


def make_synthetic_separator_batch(
    batch_size: int,
    crop_size: int,
    rng: np.random.Generator,
    bank_path: str | None = None,
) -> dict[str, np.ndarray]:
    """Generate paired ``(I_rgb, paper_rgb, D_front, D_verso, era_idx)`` Beer-Lambert batch."""
    rgbs = np.empty((batch_size, 3, crop_size, crop_size), dtype=np.float32)
    papers = np.empty((batch_size, 3, crop_size, crop_size), dtype=np.float32)
    d_fronts = np.empty((batch_size, 1, crop_size, crop_size), dtype=np.float32)
    d_versos = np.empty((batch_size, 1, crop_size, crop_size), dtype=np.float32)
    eras = np.empty((batch_size,), dtype=np.int64)

    for i in range(batch_size):
        paper = _load_paper_crop(bank_path, crop_size, rng)
        d_front = _synth_stroke_od(crop_size, rng)
        # Soft mirrored faint verso bleed + occasional foxing speck.
        d_verso = _synth_stroke_od(crop_size, rng)[::-1, ::-1] * float(rng.uniform(0.0, 0.35))
        era_i = int(rng.integers(0, len(rf.ERAS)))
        k_front = np.array(
            [0.85, 1.00, 1.25] if era_i <= 1 else [0.95, 1.00, 1.05],
            dtype=np.float32,
        ) * float(rng.uniform(0.85, 1.15))
        k_verso = np.array([0.45, 0.65, 0.90], dtype=np.float32)
        opt = d_front[..., None] * k_front + d_verso[..., None] * k_verso
        img = np.clip(paper * np.exp(-np.clip(opt, 0.0, 8.0)), 0.0, 1.0).astype(np.float32)

        rgbs[i] = img.transpose(2, 0, 1)
        papers[i] = paper.transpose(2, 0, 1)
        d_fronts[i, 0] = d_front
        d_versos[i, 0] = d_verso
        eras[i] = era_i

    return {
        "rgb": rgbs,
        "paper": papers,
        "d_front": d_fronts,
        "d_verso": d_versos,
        "era": eras,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train RibbonFlow-S2R FrontInkSeparator (Phase 1a).")
    p.add_argument("--real-paper-bank", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--crop-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--seed", type=int, default=4906)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save-every-minutes", type=float, default=5.0)
    p.add_argument("--hf-sync-every-minutes", type=float, default=10.0)
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-subdir", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    import torch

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

    model_cfg = {"base_ch": int(args.base_ch)}
    model = rf.FrontInkSeparator(**model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)

    out_dir = Path(args.out_dir) if args.out_dir else None
    start_step = 0
    if out_dir is not None and (out_dir / "separator_last.pt").is_file() and not args.dry_run:
        ckpt = torch.load(str(out_dir / "separator_last.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt["ema_state_dict"])
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))

    use_amp = device.type == "cuda" and args.precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    save_interval = max(1.0, float(args.save_every_minutes) * 60.0)
    last_save_t = time.monotonic()

    last_metrics: dict[str, float] = {}
    last_grad_norm = 0.0
    model.train()
    for step in range(start_step + 1, start_step + steps + 1):
        batch = make_synthetic_separator_batch(batch_size, crop_size, rng, bank_path=args.real_paper_bank)
        rgb_t = torch.from_numpy(batch["rgb"]).to(device)
        paper_t = torch.from_numpy(batch["paper"]).to(device)
        df_t = torch.from_numpy(batch["d_front"]).to(device)
        dv_t = torch.from_numpy(batch["d_verso"]).to(device)
        era_t = torch.from_numpy(batch["era"]).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(rgb_t, era_t)
            loss, last_metrics = rf.beer_lambert_separator_loss(
                pred, target_rgb=rgb_t, target_paper=paper_t, target_d_front=df_t, target_d_verso=dv_t
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        last_grad_norm = float(grad_norm.item())
        if not np.isfinite(last_metrics["loss_total"]) or not np.isfinite(last_grad_norm):
            raise RuntimeError(f"Non-finite separator training state at step {step}: {last_metrics}, grad={last_grad_norm}")
        opt.step()
        _update_ema(ema_model, model, decay=0.995)

        now = time.monotonic()
        should_save = out_dir is not None and ((now - last_save_t) >= save_interval or step == start_step + steps)
        if should_save and out_dir is not None:
            payload = {
                "step": step,
                "model_config": model_cfg,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "metrics": last_metrics,
                "grad_norm": last_grad_norm,
            }
            _atomic_torch_save(out_dir / "separator_last.pt", payload)
            _atomic_torch_save(
                out_dir / "separator_ema.pt",
                {"step": step, "model_config": model_cfg, "ema_state_dict": ema_model.state_dict()},
            )
            _atomic_write_json(
                out_dir / "train_state.json",
                {
                    "stage": "phase1a_separator",
                    "step": step,
                    "dry_run": bool(args.dry_run),
                    "batch_size": batch_size,
                    "crop_size": crop_size,
                    "device": str(device),
                    "precision": args.precision,
                    "params": rf.count_parameters(model),
                    "metrics": last_metrics,
                    "grad_norm": last_grad_norm,
                },
            )
            last_save_t = now

    summary = {
        "status": "ok",
        "stage": "phase1a_separator",
        "dry_run": bool(args.dry_run),
        "steps_run": steps,
        "batch_size": batch_size,
        "crop_size": crop_size,
        "params": rf.count_parameters(model),
        "loss_total": last_metrics.get("loss_total"),
        "grad_norm": last_grad_norm,
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
