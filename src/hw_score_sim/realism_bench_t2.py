"""Tier 2 / Tier 3 adversarial realism probes (frozen-backbone embeddings + system-strip CNN).

Complements :mod:`hw_score_sim.realism_bench` (Tier 1) without changing its numbers:

* **Tier 2** - frozen visual-backbone embedding probe (``dinov2`` / ``convnext`` / ``clip``):
  page-level embeddings of the canonicalized real vs. sim pages, scored with the Probe C
  machinery (group-CV logistic AUC, standardized FD, PRDC coverage) plus an unbiased
  polynomial-kernel MMD (KID) that is stable when N < D.
* **Tier 3** - 512x128 *system-strip* CNN probe. Pages are first rescaled so the staff spacing
  equals ``TARGET_SP_PX`` (identical resampling kernel for both domains), then fixed 512x128
  windows (64 sp x 16 sp) are cropped with no further resampling. Scored with
  (a) real-library-aware group K-fold and (b) **held-out-library** K-fold.

Controls that are always run so a number can be read: real-vs-real cross-library strip null,
a blur+JPEG positive control, and an aspect/border-only shortcut baseline.

Notes on honesty of the groups
------------------------------
* Real pages are grouped by ``library`` + id-prefix bucket from the dataset ``manifest.jsonl``
  (the Tier 1 bench groups every flat-directory real page on its own).
* In the held-out-library CV only the **real** side is archive-held-out. Simulated pages are
  i.i.d. by construction (one scribe per page), so they are hash-bucketed into pseudo-archives;
  this is not a train-on-sim-A / test-on-sim-B shift.

CLI::

    python -m hw_score_sim.realism_bench_t2 --real-dir R --sim-dir S --out-dir O \
        --max-pages 200 --folds 5 --seed 42 --photo-degrade-bin PD.exe --backbone dinov2
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageFilter

from . import realism_bench as rb

GPU_LOCK_PATH = Path(r"D:\tmp\GPU_LOCK_TRAINING")
GPU_MAX_USED_MIB = 4096
STRIP_W = 512
STRIP_H = 128
TARGET_SP_PX = 8.0


# ---------------------------------------------------------------------------
# JSON / GPU etiquette
# ---------------------------------------------------------------------------


def _js(o: Any) -> Any:
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _write_report(report: dict[str, Any], out_path: Path) -> None:
    tmp = out_path / "report_t2.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, default=_js), encoding="utf-8")
    os.replace(tmp, out_path / "report_t2.json")


def gpu_used_mib() -> int | None:
    """Return current GPU memory.used in MiB, or ``None`` if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if out.returncode != 0:
            return None
        return max(int(float(x)) for x in out.stdout.split() if x.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_allowed(lock_path: Path = GPU_LOCK_PATH, max_used_mib: int = GPU_MAX_USED_MIB) -> bool:
    """True only when no training lock file exists and GPU memory in use is below the cap."""
    if Path(lock_path).exists():
        return False
    used = gpu_used_mib()
    return used is not None and used < int(max_used_mib)


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``auto|cpu|cuda`` honouring the shared-GPU etiquette (falls back to CPU)."""
    if requested == "cpu":
        return "cpu"
    if requested in ("auto", "cuda") and gpu_allowed():
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"


class GpuLockAppeared(RuntimeError):
    """Raised to abort CUDA work immediately when the training lock file appears mid-run."""


def _guard_factory(factory: Callable[[], Any], device: str, lock_path: Path | None = None) -> Callable[[], Any]:
    """Wrap a per-fold model factory so CUDA work aborts as soon as the lock file appears."""
    lp = Path(lock_path) if lock_path is not None else GPU_LOCK_PATH

    def _wrapped() -> Any:
        if device == "cuda" and lp.exists():
            raise GpuLockAppeared(f"{lp} appeared; aborting GPU work")
        return factory()

    return _wrapped


# ---------------------------------------------------------------------------
# Tier 2: frozen backbone embeddings
# ---------------------------------------------------------------------------


def make_frozen_embed_fn(
    backbone: str = "dinov2",
    device: str = "cpu",
    image_size: int = 448,
    strict: bool = False,
) -> tuple[Callable[[Image.Image], np.ndarray], dict[str, Any]]:
    """Build a frozen ``PIL -> 1-D embedding`` function and return it with backbone metadata.

    ``dinov2`` tries ``facebook/dinov2-small`` (CLS + mean patch tokens). If it cannot be loaded
    (offline / missing weights) it falls back to the cached ``timm/convnext_tiny.in12k_ft_in1k``
    unless ``strict`` is set; the metadata always records ``requested``, ``resolved`` and
    ``fallback_used``. Weights are never trained; inference is one page at a time under no_grad.
    """
    import torch

    dev = torch.device(device)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    meta: dict[str, Any] = {"requested": backbone, "fallback_used": False, "image_size": int(image_size)}

    def _prep(img: Image.Image, size_hw: tuple[int, int]) -> "torch.Tensor":
        rgb = rb._to_rgb_safe(img).resize((size_hw[1], size_hw[0]), Image.Resampling.BICUBIC)
        arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - mean) / std
        return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(dev)

    def _fit_hw(img: Image.Image, multiple: int) -> tuple[int, int]:
        w, h = img.size
        scale = float(image_size) / float(max(w, h))
        hh = max(multiple, int(round(h * scale / multiple)) * multiple)
        ww = max(multiple, int(round(w * scale / multiple)) * multiple)
        return hh, ww

    name = backbone.lower()
    if name.startswith("dinov2"):
        try:
            from transformers import AutoModel

            model = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
            for p in model.parameters():
                p.requires_grad_(False)

            def embed(img: Image.Image) -> np.ndarray:
                with torch.no_grad():
                    out = model(pixel_values=_prep(img, _fit_hw(img, 14))).last_hidden_state
                    feat = torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=1)
                return feat.squeeze(0).float().cpu().numpy()

            meta["resolved"] = "dinov2-small"
            return embed, meta
        except (OSError, ImportError, ValueError) as exc:
            if strict:
                raise
            print(f"[t2] !!! REQUESTED dinov2 != RESOLVED convnext_tiny ({str(exc)[:100]})")
            meta["fallback_used"] = True
            name = "convnext"

    if name.startswith("clip"):
        from transformers import CLIPModel

        cmodel = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
        cmean = np.asarray([0.4815, 0.4578, 0.4082], dtype=np.float32)
        cstd = np.asarray([0.2686, 0.2613, 0.2758], dtype=np.float32)

        def embed_clip(img: Image.Image) -> np.ndarray:
            rgb = rb._to_rgb_safe(img).resize((224, 224), Image.Resampling.BICUBIC)
            arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - cmean) / cstd
            x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            with torch.no_grad():
                feat = cmodel.get_image_features(pixel_values=x)
            if not torch.is_tensor(feat):
                feat = feat.pooler_output
            return feat.squeeze(0).float().cpu().numpy()

        meta["resolved"] = "clip-vit-b32"
        return embed_clip, meta

    import timm

    cnx = timm.create_model("convnext_tiny.in12k_ft_in1k", pretrained=True, num_classes=0).to(dev).eval()
    for p in cnx.parameters():
        p.requires_grad_(False)

    def embed_cnx(img: Image.Image) -> np.ndarray:
        with torch.no_grad():
            feat = cnx(_prep(img, _fit_hw(img, 32)))
        return feat.squeeze(0).float().cpu().numpy()

    meta["resolved"] = "convnext_tiny.in12k"
    return embed_cnx, meta


def unbiased_mmd2_poly(x: np.ndarray, y: np.ndarray, degree: int = 3) -> float:
    """Unbiased MMD^2 (a.k.a. KID) with k(a,b) = (a.b/d + 1)^degree on L2-normalized rows.

    Unlike Frechet distance it stays well behaved when N < D. ~0 for identical distributions
    (can be slightly negative), grows with real-vs-sim shift.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    d = a.shape[1]
    kaa = (a @ a.T / d + 1.0) ** degree
    kbb = (b @ b.T / d + 1.0) ** degree
    kab = (a @ b.T / d + 1.0) ** degree
    n, m = a.shape[0], b.shape[0]
    if n < 2 or m < 2:
        return float("nan")
    return float(
        (kaa.sum() - np.trace(kaa)) / (n * (n - 1)) + (kbb.sum() - np.trace(kbb)) / (m * (m - 1)) - 2.0 * kab.mean()
    )


# ---------------------------------------------------------------------------
# Graded metrics from OOF logits (AUC saturates near 1.0)
# ---------------------------------------------------------------------------


def graded_metrics(labels: Sequence[int], logits: Sequence[float]) -> dict[str, float]:
    """TPR@FPR (sim detected at fixed real false-positive rate), logit d-prime and gap."""
    y = np.asarray(labels, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    real, sim = z[y == 0], z[y == 1]
    if real.size < 2 or sim.size < 2:
        return {}
    out: dict[str, float] = {}
    for fpr in (0.01, 0.05):
        thr = float(np.quantile(real, 1.0 - fpr))
        out[f"tpr_at_fpr_{int(fpr * 100):02d}"] = float((sim > thr).mean())
    pooled = float(np.sqrt(0.5 * (real.var() + sim.var())))
    out["dprime"] = float((sim.mean() - real.mean()) / max(pooled, 1e-9))
    out["median_logit_gap"] = float(np.median(sim) - np.median(real))
    return out


# ---------------------------------------------------------------------------
# Real-page grouping
# ---------------------------------------------------------------------------

_MANIFEST_CACHE: dict[tuple[Path, int], dict[str, str]] = {}


def _manifest_table(man: Path) -> dict[str, str]:
    try:
        key = (man, man.stat().st_mtime_ns)
    except OSError:
        return {}
    if key not in _MANIFEST_CACHE:
        table: dict[str, str] = {}
        for line in man.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            table[str(rec.get("id"))] = str(rec.get("library") or rec.get("source") or "unk")
        _MANIFEST_CACHE[key] = table
    return _MANIFEST_CACHE[key]


def _manifest_for(path: Path) -> Path | None:
    for parent in list(Path(path).parents)[:3]:
        cand = parent / "manifest.jsonl"
        if cand.exists():
            return cand
    return None


def library_of(path: Path) -> tuple[str, bool]:
    """Return ``(library_id, resolved_from_manifest)`` for a real page."""
    stem = Path(path).stem
    man = _manifest_for(Path(path))
    if man is not None:
        lib = _manifest_table(man).get(stem)
        if lib:
            return lib, True
    return stem.split("_")[0], False


def real_page_groups(real_paths: Sequence[Path]) -> tuple[list[str], dict[str, Any]]:
    """Manuscript-ish groups: ``library`` + numeric-id prefix bucket (neighbouring ids share a group)."""
    groups: list[str] = []
    resolved = 0
    for p in real_paths:
        lib, ok = library_of(Path(p))
        resolved += int(ok)
        digits = re.findall(r"\d+", Path(p).stem)
        bucket = digits[-1][:-3] if digits and len(digits[-1]) > 4 else (digits[-1] if digits else "0")
        groups.append(f"real:{lib}:{bucket}")
    info = {
        "n_real_groups": len(set(groups)),
        "library_resolved_frac": resolved / max(1, len(real_paths)),
    }
    return groups, info


def cross_archive_groups(
    real_paths: Sequence[Path],
    sim_ids: Sequence[str],
    n_buckets: int,
    min_pages: int = 3,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Archive-level group labels. Real: library id (small libraries merged into ``rare``).

    Sim: hash-bucketed pseudo-archives (i.i.d.; see module docstring). Returns diagnostics too.
    """
    libs = []
    resolved = 0
    for p in real_paths:
        lib, ok = library_of(Path(p))
        libs.append(lib)
        resolved += int(ok)
    counts: dict[str, int] = {}
    for lib in libs:
        counts[lib] = counts.get(lib, 0) + 1
    real_g = [f"real:{lib if counts[lib] >= min_pages else 'rare'}" for lib in libs]
    n_b = max(2, int(n_buckets))
    sim_g = [f"sim:{int(hashlib.sha256(str(s).encode()).hexdigest(), 16) % n_b}" for s in sim_ids]
    rare_frac = sum(1 for g in real_g if g == "real:rare") / max(1, len(real_g))
    diag = {
        "library_resolved_frac": resolved / max(1, len(libs)),
        "n_real_archives": len(set(real_g)),
        "n_sim_pseudo_archives": len(set(sim_g)),
        "rare_frac": rare_frac,
        "real_archive_sizes": {g: real_g.count(g) for g in sorted(set(real_g))},
    }
    return real_g, sim_g, diag


# ---------------------------------------------------------------------------
# Tier 3: scale-normalized 512x128 strips
# ---------------------------------------------------------------------------


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False)
    buf.seek(0)
    with Image.open(buf) as re_img:
        out = rb._to_rgb_safe(re_img)
        out.load()
        return out.copy() if out is re_img else out


def sample_system_strips(
    page: Image.Image,
    num_strips: int = 4,
    seed: int = 0,
    strip_w: int = STRIP_W,
    strip_h: int = STRIP_H,
    post_blur_radius: float = 0.6,
    post_jpeg_quality: int = 75,
    target_sp: float = TARGET_SP_PX,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Crop ``num_strips`` fixed ``strip_w x strip_h`` windows from a staff-spacing-normalized page.

    The page is resized (LANCZOS, same kernel for both domains) so the estimated staff spacing is
    ``target_sp`` px; windows are then cropped with *no* resampling (64 sp x 16 sp at the defaults),
    centred on rows of local-background-relative ink. Pages smaller than the window are padded
    with their median colour. Post blur + JPEG round trip are identical for all strips.
    Returns ``(strips, stats)`` with ``sp_px`` (None when undetected), ``scale_factor``,
    ``sp_missing`` and ``fallback_count``.
    """
    rgb0 = rb._to_rgb_safe(page)
    g0 = np.asarray(rgb0.convert("L"), dtype=np.float32) / 255.0
    sp, _prom = rb.estimate_staff_spacing_px(g0)
    sp_missing = sp is None or not np.isfinite(sp) or sp <= 0
    sp_eff = 7.0 if sp_missing else float(np.clip(sp, 3.0, 24.0))
    factor = float(np.clip(target_sp / sp_eff, 0.35, 3.0))
    new_w = max(8, int(round(rgb0.size[0] * factor)))
    new_h = max(8, int(round(rgb0.size[1] * factor)))
    rgb = rgb0 if (new_w, new_h) == rgb0.size else rgb0.resize((new_w, new_h), Image.Resampling.LANCZOS)

    w, h = rgb.size
    if w < strip_w or h < strip_h:
        med = tuple(int(v) for v in np.median(np.asarray(rgb).reshape(-1, 3), axis=0))
        canvas = Image.new("RGB", (max(w, strip_w), max(h, strip_h)), med)
        canvas.paste(rgb, (0, 0))
        rgb = canvas
        w, h = rgb.size
    gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0

    mx = int(round(w * 0.04))
    my = int(round(h * 0.04))
    lo_x = min(mx, w - strip_w)
    hi_x = max(lo_x, w - mx - strip_w)
    hi_x = min(hi_x, w - strip_w)
    lo_y = min(my, h - strip_h)
    hi_y = max(lo_y, h - my - strip_h)
    hi_y = min(hi_y, h - strip_h)

    # Ink relative to a local background (excludes desk wedges / shading gradients).
    k_bg = int(max(15, round(target_sp * 8))) | 1
    bg = np.asarray(
        Image.fromarray((gray * 255).astype(np.uint8), mode="L").filter(ImageFilter.BoxBlur(k_bg // 2)),
        dtype=np.float32,
    ) / 255.0
    dark = np.clip(bg - gray, 0.0, None) * (gray > 0.15)
    row_ink = dark[:, mx : max(mx + 1, w - mx)].sum(axis=1)
    kk = max(3, strip_h // 2)
    row_s = np.convolve(row_ink, np.ones(kk) / kk, mode="same")
    cand_y = np.arange(lo_y, hi_y + 1)
    centre_score = row_s[np.clip(cand_y + strip_h // 2, 0, h - 1)]

    rng = np.random.default_rng(int(seed))
    strips: list[Image.Image] = []
    fallback = 0
    probs = np.clip(centre_score - float(np.percentile(centre_score, 40)), 0.0, None) if centre_score.size else None
    for _ in range(int(num_strips)):
        if probs is not None and float(probs.sum()) > 1e-9:
            y0 = int(rng.choice(cand_y, p=probs / probs.sum()))
        else:
            y0 = int(rng.integers(lo_y, hi_y + 1))
            fallback += 1
        x0 = int(rng.integers(lo_x, hi_x + 1))
        y0 = int(np.clip(y0, 0, h - strip_h))
        x0 = int(np.clip(x0, 0, w - strip_w))
        crop = rgb.crop((x0, y0, x0 + strip_w, y0 + strip_h))
        if post_blur_radius > 0:
            crop = crop.filter(ImageFilter.GaussianBlur(radius=float(post_blur_radius)))
        if post_jpeg_quality > 0:
            crop = _jpeg_roundtrip(crop, post_jpeg_quality)
        strips.append(crop)
    return strips, {
        "fallback_count": fallback,
        "sp_px": None if sp_missing else float(sp),
        "sp_missing": bool(sp_missing),
        "scale_factor": factor,
    }


def run_strip_probe(
    real_pages: Sequence[Image.Image],
    sim_pages: Sequence[Image.Image],
    real_groups: Sequence[str],
    sim_groups: Sequence[str],
    *,
    strips_per_page: int = 4,
    folds: int = 5,
    epochs: int = 12,
    batch_size: int = 16,
    device: str = "cpu",
    seed: int = 42,
    view: str = "gray_norm",
    no_cudnn: bool = True,
) -> dict[str, Any]:
    """Train/evaluate the dilated CNN on 512x128 strips with the supplied group labels."""
    images: list[Image.Image] = []
    labels: list[int] = []
    groups: list[str] = []
    stats: dict[str, dict[str, list[float]]] = {"real": {"factor": [], "missing": []}, "sim": {"factor": [], "missing": []}}
    for dom, pages, grp, lab, off in (
        ("real", real_pages, real_groups, 0, 0),
        ("sim", sim_pages, sim_groups, 1, 500_000),
    ):
        for i, (im, g) in enumerate(zip(pages, grp)):
            strips, st = sample_system_strips(im, num_strips=strips_per_page, seed=seed + off + i)
            stats[dom]["factor"].append(st["scale_factor"])
            stats[dom]["missing"].append(float(st["sp_missing"]))
            images.extend(strips)
            labels.extend([lab] * len(strips))
            groups.extend([g] * len(strips))
    tensors = np.stack([rb.transform_patch_view(im, mode=view) for im in images], axis=0)
    res = rb._train_and_eval_cnn_kfold(
        tensors=tensors,
        labels=np.asarray(labels, dtype=np.int64),
        groups=groups,
        model_factory=_guard_factory(lambda: rb.build_patch_forensic_cnn(in_channels=3), device),
        folds=folds,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
        seed=seed,
        no_cudnn=no_cudnn,
        allow_hflip=False,  # strips carry directional layout (clefs, time order); do not mirror
        top_k_gradcam=0,
        return_oof=True,
    )
    oof = res.pop("oof_logits", None)
    if oof is not None:
        res["graded"] = graded_metrics(labels, oof)
    res["scale_stats"] = {
        d: {
            "median_scale_factor": float(np.median(v["factor"])) if v["factor"] else None,
            "sp_missing_rate": float(np.mean(v["missing"])) if v["missing"] else None,
        }
        for d, v in stats.items()
    }
    res["n_strips"] = len(images)
    res["device"] = device
    res["n_groups"] = len(set(groups))
    res["probe_trained"] = bool(res.get("auc_std") is not None and not res.get("underfit_warning", False))
    return res


def split_archives_balanced(real_g: Sequence[str]) -> list[int]:
    """Greedy page-balanced 2-way split of whole archives (real-vs-real null control labels)."""
    counts: dict[str, int] = {}
    for g in real_g:
        counts[g] = counts.get(g, 0) + 1
    side: dict[str, int] = {}
    tot = [0, 0]
    for g, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        k = 0 if tot[0] <= tot[1] else 1
        side[g] = k
        tot[k] += c
    return [side[g] for g in real_g]


def run_strip_null(
    real_pages: Sequence[Image.Image],
    real_groups: Sequence[str],
    *,
    strips_per_page: int = 4,
    folds: int = 5,
    epochs: int = 12,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Real-vs-real cross-library control: the strip CNN's AUC floor between *different real archives*."""
    side = split_archives_balanced(real_groups)
    a = [im for im, s in zip(real_pages, side) if s == 0]
    b = [im for im, s in zip(real_pages, side) if s == 1]
    ga = [f"nullA:{g}" for g, s in zip(real_groups, side) if s == 0]
    gb = [f"nullB:{g}" for g, s in zip(real_groups, side) if s == 1]
    if len(set(ga)) < 2 or len(set(gb)) < 2 or min(len(a), len(b)) < 4:
        return {"skipped": "insufficient real archives for a 2-way archive split"}
    return run_strip_probe(
        a, b, ga, gb, strips_per_page=strips_per_page, folds=max(2, min(folds, len(set(ga)), len(set(gb)))),
        epochs=epochs, device=device, seed=seed,
    )


def run_strip_positive_control(
    real_pages: Sequence[Image.Image],
    real_groups: Sequence[str],
    *,
    strips_per_page: int = 4,
    folds: int = 5,
    epochs: int = 12,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Disjoint-group real vs blur (r=1.6) + JPEG q30 real: the probe MUST separate these without page leakage."""
    n = min(len(real_pages), 160)
    sub_pages = list(real_pages[:n])
    sub_groups = list(real_groups[:n])
    side = split_archives_balanced(sub_groups)
    base = [im for im, s in zip(sub_pages, side) if s == 0]
    g_base = [f"posA:{g}" for g, s in zip(sub_groups, side) if s == 0]
    bad = [
        _jpeg_roundtrip(im.filter(ImageFilter.GaussianBlur(radius=1.6)), 30)
        for im, s in zip(sub_pages, side)
        if s == 1
    ]
    g_bad = [f"posB:{g}" for g, s in zip(sub_groups, side) if s == 1]
    if len(set(g_base)) < 2 or len(set(g_bad)) < 2 or min(len(base), len(bad)) < 4:
        return {"skipped": "insufficient real groups for a leak-free positive control"}
    res = run_strip_probe(
        base,
        bad,
        g_base,
        g_bad,
        strips_per_page=strips_per_page,
        folds=max(2, min(folds, len(set(g_base)), len(set(g_bad)))),
        epochs=epochs,
        device=device,
        seed=seed,
    )
    res["passed"] = bool(res.get("roc_auc", 0.0) >= 0.9)
    return res


# ---------------------------------------------------------------------------
# Shortcut baseline
# ---------------------------------------------------------------------------


def shortcut_features(page: Image.Image) -> np.ndarray:
    """Trivial capture/geometry features (aspect, border colour/darkness) for a shortcut baseline."""
    rgb = np.asarray(rb._to_rgb_safe(page), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    b = max(2, int(round(min(h, w) * 0.04)))
    border = np.concatenate(
        [rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3), rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)]
    )
    lum = border.mean(axis=1)
    return np.asarray(
        [w / float(h), *border.mean(axis=0), *border.std(axis=0), float((lum < 0.2).mean()), float(rgb.mean())],
        dtype=np.float64,
    )


def run_shortcut_baseline(
    real_pages: Sequence[Image.Image],
    sim_pages: Sequence[Image.Image],
    real_groups: Sequence[str],
    sim_groups: Sequence[str],
    *,
    folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Group-CV logistic AUC on aspect/border features only. High AUC => the bench is shortcut-prone."""
    fr = np.stack([shortcut_features(p) for p in real_pages])
    fs = np.stack([shortcut_features(p) for p in sim_pages])
    res = rb.run_embedding_probe(
        real_embeddings=fr, sim_embeddings=fs, real_groups=real_groups, sim_groups=sim_groups,
        folds=folds, seed=seed,
    )
    return {"roc_auc": res["roc_auc"], "n_features": int(fr.shape[1])}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_tier23(
    real_dir: str | Path,
    sim_dir: str | Path,
    out_dir: str | Path,
    *,
    max_pages: int = 200,
    folds: int = 5,
    epochs: int = 12,
    seed: int = 42,
    photo_degrade_bin: str | Path | None = None,
    backbone: str = "dinov2",
    strict_backbone: bool = False,
    device: str = "auto",
    max_dim: int = 1024,
    jpeg_quality: int = 75,
    pre_blur_radius: float = 0.6,
    strips_per_page: int = 4,
) -> dict[str, Any]:
    """Run Tier 2 (frozen embedding) + Tier 3 (strip CNN) and the controls; writes report_t2.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    real_root, sim_root = Path(real_dir), Path(sim_dir)
    dev = resolve_device(device)

    real_paths = rb._collect_image_paths(real_root, max_pages=max_pages, seed=seed)
    sim_paths = rb._collect_image_paths(sim_root, max_pages=max_pages, seed=seed + 1)
    sim_orig = list(sim_paths)
    if photo_degrade_bin is not None:
        sim_paths = rb.predegrade_sim_images(
            sim_paths, photo_degrade_bin, out_path / "sim_degraded_cache", max_width=1536, seed=seed
        )
    real_pages, _tier1_groups, valid_real, skipped_real = rb._load_valid_pages(
        real_paths, real_root, "real", max_dim, jpeg_quality, pre_blur_radius
    )
    sim_pages: list[Image.Image] = []
    valid_sim: list[Path] = []
    skipped_sim = 0
    for p, o in zip(sim_paths, sim_orig):
        try:
            sim_pages.append(rb.canonicalize_for_probe(p, max_dim=max_dim, jpeg_quality=jpeg_quality,
                                                      pre_blur_radius=pre_blur_radius))
            valid_sim.append(o)
        except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError):
            skipped_sim += 1
    if len(real_pages) < 8 or len(sim_pages) < 8:
        raise SystemExit(f"[t2] too few valid pages (real={len(real_pages)}, sim={len(sim_pages)})")
    real_groups, group_info = real_page_groups(valid_real)
    sim_groups = [f"sim:{Path(p).stem}" for p in valid_sim]  # one scribe/seed per sim page

    sample_hash = hashlib.sha256(
        ("|".join(sorted(Path(p).name for p in valid_real)) + "##" + "|".join(sorted(Path(p).name for p in valid_sim))).encode()
    ).hexdigest()[:16]
    report: dict[str, Any] = {
        "config": {
            "real_dir": str(real_dir), "sim_dir": str(sim_dir), "n_real": len(real_pages),
            "n_sim": len(sim_pages), "skipped_real": int(skipped_real), "skipped_sim": int(skipped_sim),
            "folds": folds, "epochs": epochs, "seed": seed, "backbone_requested": backbone,
            "device_initial": dev, "strips_per_page": strips_per_page, "target_sp_px": TARGET_SP_PX,
            "sample_hash": sample_hash, **group_info,
        }
    }
    _write_report(report, out_path)

    # ---- Tier 2 ----
    embed_fn, bb_meta = make_frozen_embed_fn(backbone, device=dev, strict=strict_backbone)
    real_e, sim_e = [], []
    for i, im in enumerate(list(real_pages) + list(sim_pages)):
        if dev == "cuda" and i % 10 == 0 and GPU_LOCK_PATH.exists():
            raise GpuLockAppeared(f"{GPU_LOCK_PATH} appeared during Tier 2 embedding; aborting")
        v = np.asarray(embed_fn(im), dtype=np.float64).ravel()
        (real_e if i < len(real_pages) else sim_e).append(v)
    real_e, sim_e = np.stack(real_e), np.stack(sim_e)
    bb_meta["embedding_dim"] = int(real_e.shape[1])
    t2 = rb.run_embedding_probe(
        real_embeddings=real_e, sim_embeddings=sim_e, real_groups=real_groups,
        sim_groups=sim_groups, real_paths=valid_real, folds=folds, seed=seed + 9000,
    )
    n_match = min(len(real_e), len(sim_e))
    t2_null = rb.run_null_control(real_e, real_groups, folds=folds, seed=seed)
    perm_real = real_e[np.random.default_rng(int(seed)).permutation(len(real_e))]
    half_r = len(perm_real) // 2
    report["tier2"] = {
        "backbone": bb_meta,
        "result": {k: v for k, v in t2.items() if k != "feature_attribution"},
        "kid_poly3_mmd2": unbiased_mmd2_poly(real_e[:n_match], sim_e[:n_match]),
        "kid_poly3_null_mmd2": unbiased_mmd2_poly(perm_real[:half_r], perm_real[half_r : 2 * half_r]),
        "null_control": t2_null,
    }
    _write_report(report, out_path)
    if dev == "cuda":
        import gc

        import torch

        del embed_fn
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Tier 3 ----
    dev3 = resolve_device(device)
    report["config"]["device_tier3"] = dev3
    try:
        report["tier3_strip_groupcv"] = run_strip_probe(
            real_pages, sim_pages, real_groups, sim_groups, strips_per_page=strips_per_page,
            folds=folds, epochs=epochs, device=dev3, seed=seed + 31,
        )
    except ValueError as exc:
        report["tier3_strip_groupcv"] = {"skipped": True, "reason": str(exc)}
    _write_report(report, out_path)

    real_ag, sim_ag, ag_diag = cross_archive_groups(valid_real, [p.stem for p in valid_sim], n_buckets=max(folds, 5))
    try:
        res = run_strip_probe(
            real_pages, sim_pages, real_ag, sim_ag, strips_per_page=strips_per_page,
            folds=folds, epochs=epochs, device=dev3, seed=seed + 31,  # same strips as group-CV: only groups differ
        )
        res["archive_diagnostics"] = ag_diag
        report["tier3_strip_heldout_library"] = res
    except ValueError as exc:
        report["tier3_strip_heldout_library"] = {"skipped": True, "reason": str(exc), "archive_diagnostics": ag_diag}
    _write_report(report, out_path)

    # ---- Controls ----
    report["shortcut_baseline_aspect_border"] = run_shortcut_baseline(
        real_pages, sim_pages, real_groups, sim_groups, folds=folds, seed=seed + 5
    )
    _write_report(report, out_path)
    report["null_real_vs_real_cross_library_strips"] = run_strip_null(
        real_pages, real_ag, strips_per_page=strips_per_page, folds=folds, epochs=epochs,
        device=dev3, seed=seed + 91,
    )
    _write_report(report, out_path)
    report["positive_control_strips_blur_jpeg"] = run_strip_positive_control(
        real_pages, real_groups, strips_per_page=strips_per_page, folds=folds, epochs=epochs,
        device=dev3, seed=seed + 123,
    )
    _write_report(report, out_path)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m hw_score_sim.realism_bench_t2")
    ap.add_argument("--real-dir", required=True)
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--photo-degrade-bin", default=None)
    ap.add_argument("--backbone", default="dinov2", choices=["dinov2", "convnext", "clip"])
    ap.add_argument("--strict-backbone", action="store_true", help="raise instead of falling back to convnext")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--strips-per-page", type=int, default=4)
    return ap


def _fmt_probe(name: str, r: dict[str, Any]) -> str:
    if r.get("skipped"):
        return f"{name}=skipped({r.get('reason', r['skipped'])})"
    g = r.get("graded", {})
    return (
        f"{name}: auc={r['roc_auc']:.4f} auc_mean={r.get('auc_mean', float('nan')):.4f} "
        f"train_auc={np.mean([m['train_auc'] for m in r.get('fold_metrics', [{'train_auc': float('nan')}])]):.3f} "
        f"tpr@5%={g.get('tpr_at_fpr_05', float('nan')):.3f} dprime={g.get('dprime', float('nan')):.2f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    a = _build_arg_parser().parse_args(argv)
    rep = run_tier23(
        a.real_dir, a.sim_dir, a.out_dir, max_pages=a.max_pages, folds=a.folds, epochs=a.epochs,
        seed=a.seed, photo_degrade_bin=a.photo_degrade_bin, backbone=a.backbone,
        strict_backbone=a.strict_backbone, device=a.device, strips_per_page=a.strips_per_page,
    )
    t2 = rep["tier2"]
    r = t2["result"]
    print(
        f"T2[{t2['backbone'].get('resolved')} fb={t2['backbone']['fallback_used']}] auc={r['roc_auc']:.4f} "
        f"stdFD={r['standardized_fd']:.2f} cov={r['coverage']:.3f} recall={r['recall']:.3f} "
        f"KID={t2['kid_poly3_mmd2']:.4f} (null {t2['kid_poly3_null_mmd2']:.4f}) "
        f"nullAUC={t2['null_control'].get('null_auc', float('nan'))}"
    )
    for key in ("tier3_strip_groupcv", "tier3_strip_heldout_library", "null_real_vs_real_cross_library_strips",
                "positive_control_strips_blur_jpeg"):
        print("  " + _fmt_probe(key, rep[key]))
    print(f"  shortcut(aspect/border) auc={rep['shortcut_baseline_aspect_border']['roc_auc']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
