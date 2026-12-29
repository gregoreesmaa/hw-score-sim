"""RibbonFlow-S2R: Pre-Composite Front-Ink Beer-Lambert Separator & 4-Step OT-Flow.

Implements the EXP-ITER49-06 companion model, skeleton-aligned pairing helper, and
PreCompositeModulator inference adapter operating strictly on the separated foreground
ink optical-density field ``D_0`` before Beer-Lambert paper compositing.

Core components:
  1. ``FrontInkSeparator``: compact strideless CNN ``I_rgb -> (I_paper_hat, D_front_ink_hat)``
     with differentiable per-era Beer-Lambert absorption parameters ``k_era`` and verso
     bleed rejection head ``D_verso_hat``.
  2. ``RibbonFlowS2RNet``: compact ``~3.6M``-param conditional 3-level U-Net for 4-step
     Rectified Flow / OT-CFM velocity prediction ``v_theta(D_t, t, era)``, with an
     optional pitch-safe micro-warp head hard-clamped via ``tanh`` and closed-form
     quadratic Jacobian scaling so:
       - ``|u_y| <= 0.04 * sp`` on ``staff_thin | ledger | micro`` (and globally so
         ``|Delta u_y| <= 0.08 * sp`` holds identically for every pixel pair),
       - ``det(J_Phi(x)) >= 0.55`` at every pixel.
  3. ``synth_profile_from_skeleton``: pure NumPy (+ optional SciPy EDT) Zhang-Suen
     topological skeletonization and same-centerline synthetic ribbon profile proxy
     ``D_0_hat`` (zero layout mismatch).
  4. ``RibbonFlowPreCompositeModulator``: ``PreCompositeModulator`` running 4-step Euler
     integration, warped-frame OD floor, and ``enforce_ribbon_topology_lock``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import ribbon_ductus as rd

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt
except ImportError:  # pragma: no cover - optional dependency
    _scipy_edt = None

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

ERAS: tuple[str, ...] = ("18c", "19c", "20c", "21c")
ERA_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ERAS)}


def _require_torch() -> None:
    if torch is None or nn is None or F is None:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for RibbonFlow-S2R neural modules. "
            "Install torch (CPU wheel is sufficient for inference/dry-run)."
        )


def resolve_era_idx(era_or_style: str | int | Mapping[str, Any] | None, default: int = 1) -> int:
    """Resolve an era label, integer index, or style mapping to ``0..3`` (18c..21c)."""
    if era_or_style is None:
        return int(default)
    if isinstance(era_or_style, (int, np.integer)):
        return int(np.clip(int(era_or_style), 0, len(ERAS) - 1))
    if isinstance(era_or_style, Mapping):
        for key in ("era", "hw_era", "period", "name"):
            val = era_or_style.get(key)
            if val is not None:
                idx = _resolve_era_str(str(val), fallback=None)
                if idx is not None:
                    return idx
        return int(default)
    idx = _resolve_era_str(str(era_or_style), fallback=default)
    return int(default if idx is None else idx)


def _resolve_era_str(text: str, *, fallback: int | None) -> int | None:
    s = text.strip().lower()
    if s in ERA_TO_IDX:
        return ERA_TO_IDX[s]
    if any(tok in s for tok in ("18c", "17c", "baroque", "classical", "mozart", "bach", "haydn", "beethoven_early")):
        return 0
    if any(tok in s for tok in ("19c", "romantic", "chopin", "brahms", "schubert", "sepia", "iron_gall")):
        return 1
    if any(tok in s for tok in ("20c", "modern", "impressionist", "ravel", "debussy", "fineliner", "prokofiev")):
        return 2
    if any(tok in s for tok in ("21c", "ballpoint", "rehearsal", "tablet", "contemporary", "lead_sheet")):
        return 3
    return fallback


def _zhang_suen_thinning_np(binary: np.ndarray, max_iters: int = 32) -> np.ndarray:
    """Vectorized pure-NumPy Zhang-Suen topological skeletonization preserving connectivity."""
    img = np.asarray(binary, dtype=bool).copy()
    if not np.any(img):
        return img
    h, w = img.shape
    if h < 3 or w < 3:
        return img

    for _ in range(int(max_iters)):
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1, mode="constant", constant_values=False)
            c = p[1 : h + 1, 1 : w + 1]
            p2 = p[0:h, 1 : w + 1]  # N
            p3 = p[0:h, 2 : w + 2]  # NE
            p4 = p[1 : h + 1, 2 : w + 2]  # E
            p5 = p[2 : h + 2, 2 : w + 2]  # SE
            p6 = p[2 : h + 2, 1 : w + 1]  # S
            p7 = p[2 : h + 2, 0:w]  # SW
            p8 = p[1 : h + 1, 0:w]  # W
            p9 = p[0:h, 0:w]  # NW

            b = (
                p2.astype(np.uint8)
                + p3.astype(np.uint8)
                + p4.astype(np.uint8)
                + p5.astype(np.uint8)
                + p6.astype(np.uint8)
                + p7.astype(np.uint8)
                + p8.astype(np.uint8)
                + p9.astype(np.uint8)
            )
            a = (
                ((~p2) & p3).astype(np.uint8)
                + ((~p3) & p4).astype(np.uint8)
                + ((~p4) & p5).astype(np.uint8)
                + ((~p5) & p6).astype(np.uint8)
                + ((~p6) & p7).astype(np.uint8)
                + ((~p7) & p8).astype(np.uint8)
                + ((~p8) & p9).astype(np.uint8)
                + ((~p9) & p2).astype(np.uint8)
            )
            if step == 0:
                cond = (~(p2 & p4 & p6)) & (~(p4 & p6 & p8))
            else:
                cond = (~(p2 & p4 & p8)) & (~(p2 & p6 & p8))
            drop = c & (b >= 2) & (b <= 6) & (a == 1) & cond
            if np.any(drop):
                img[drop] = False
                changed = True
        if not changed:
            break
    return img


def _fallback_edt_np(bg_mask: np.ndarray, max_dist: int = 8) -> np.ndarray:
    """Pure-NumPy bounded distance fallback when ``scipy`` is unavailable."""
    bg = np.asarray(bg_mask, dtype=bool)
    h, w = bg.shape
    dist = np.where(bg, np.float32(max_dist + 1), np.float32(0.0))
    for step in range(1, max_dist + 1):
        frontier = dist == np.float32(step - 1)
        if not np.any(frontier):
            break
        pad = np.pad(frontier, 1, mode="constant", constant_values=False)
        nbr = (
            pad[0:h, 1 : w + 1]
            | pad[2 : h + 2, 1 : w + 1]
            | pad[1 : h + 1, 0:w]
            | pad[1 : h + 1, 2 : w + 2]
        )
        upd = (dist > np.float32(step)) & nbr
        dist[upd] = np.float32(step)
    return dist


def synth_profile_from_skeleton(
    d1_front_ink: np.ndarray,
    *,
    sp: float = 12.0,
    threshold: float = 0.12,
    target_od: float | None = None,
    d_support_eps: float = 1e-4,
) -> np.ndarray:
    """Build same-centerline synthetic-profile proxy ``D_0_hat`` from real front ink ``D_1``.

    Extracts the 1-px topological skeleton ``skel(D_1)``, measures local stroke half-width
    along the skeleton via Euclidean distance transform, and synthesizes a clean uniform
    ``hw-score-sim``-style ribbon cross-section strictly aligned to the exact same
    centerlines (zero layout mismatch).
    """
    d1 = np.clip(np.asarray(d1_front_ink, dtype=np.float32), np.float32(0.0), np.float32(5.0))
    if d1.ndim != 2:
        raise ValueError(f"Expected 2D front-ink optical density array, got shape {d1.shape}")

    fg = d1 > np.float32(threshold)
    if not np.any(fg):
        # Fallback if a crop only has faint ink above d_support_eps.
        fg = d1 > np.float32(d_support_eps)
    if not np.any(fg):
        return np.zeros_like(d1, dtype=np.float32)

    skel = _zhang_suen_thinning_np(fg)
    # Guarantee every 8-connected component retains at least 1 skeleton pixel.
    labels, n_comp = rd.label_connected_components_np(fg)
    if n_comp > 0 and np.any(fg):
        has_skel = np.bincount(labels[skel], minlength=n_comp + 1)
        if np.any(has_skel[1:] == 0):
            ys, xs = np.nonzero(fg)
            comp_ids = labels[ys, xs]
            seen = has_skel.copy()
            for y, x, cid in zip(ys.tolist(), xs.tolist(), comp_ids.tolist()):
                if seen[cid] == 0:
                    skel[y, x] = True
                    seen[cid] = 1

    if _scipy_edt is not None:
        edt_fg = _scipy_edt(fg).astype(np.float32)
        dist_to_skel, indices = _scipy_edt(~skel, return_indices=True)
        dist_to_skel = dist_to_skel.astype(np.float32)
        r_local = np.clip(edt_fg[indices[0], indices[1]], np.float32(0.65), np.float32(max(4.0, 0.45 * float(sp))))
    else:
        edt_fg = _fallback_edt_np(fg, max_dist=max(4, round(0.5 * float(sp))))
        dist_to_skel = _fallback_edt_np(~skel, max_dist=max(4, round(0.5 * float(sp))))
        r_local = np.maximum(edt_fg, np.float32(0.75))

    if target_od is None:
        vals = d1[fg]
        core_od = float(np.clip(np.percentile(vals, 75), 0.65, 2.20))
    else:
        core_od = float(np.clip(target_od, 0.25, 4.0))

    # Crisp anti-aliased flat-top synthetic nib profile centered on skel(D_1).
    profile = np.clip((r_local + np.float32(0.35) - dist_to_skel) / np.float32(0.90), np.float32(0.0), np.float32(1.0))
    # Support stays tightly bound to 1-px dilation of fg so zero stray background density appears.
    support = rd.binary_dilate_disk_np(fg, 1)
    d0_hat = np.where(support, np.float32(core_od) * profile, np.float32(0.0))
    return np.clip(d0_hat, np.float32(0.0), np.float32(5.0)).astype(np.float32)


def _make_gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


if nn is not None:

    class _SinusoidalTimeEmbed(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = int(dim)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            device = t.device
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
            )
            args = t.float().view(-1, 1) * freqs.view(1, -1)
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
            if emb.shape[-1] < self.dim:
                emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
            return emb

    class _CondResBlock(nn.Module):
        """GroupNorm + SiLU residual block modulated by FiLM conditioning vector."""

        def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dilation: int = 1) -> None:
            super().__init__()
            d = int(dilation)
            self.gn1 = _make_gn(in_ch)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=d, dilation=d, padding_mode="reflect")
            self.film = nn.Linear(cond_dim, out_ch * 2)
            self.gn2 = _make_gn(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="reflect")
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.gn1(x)))
            scale, shift = self.film(F.silu(cond)).chunk(2, dim=-1)
            h = self.gn2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            h = self.conv2(F.silu(h))
            return self.skip(x) + h

    class _DilatedResBlock(nn.Module):
        def __init__(self, ch: int, dilation: int = 1) -> None:
            super().__init__()
            d = int(dilation)
            self.gn1 = _make_gn(ch)
            self.conv1 = nn.Conv2d(ch, ch, 3, padding=d, dilation=d, padding_mode="reflect")
            self.gn2 = _make_gn(ch)
            self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, padding_mode="reflect")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.gn1(x)))
            h = self.conv2(F.silu(self.gn2(h)))
            return x + h

    class FrontInkSeparator(nn.Module):
        """Compact CNN separating ``I_rgb`` into ``(I_paper_hat, D_front_ink_hat, D_verso_hat)``.

        Includes differentiable per-era Beer-Lambert absorption scales ``k_era`` so forward
        reconstruction obeys ``I_rgb ~= I_paper * exp(-k_era * D_front - k_verso * D_verso)``.
        """

        def __init__(
            self,
            base_ch: int = 32,
            num_eras: int = len(ERAS),
            min_paper_val: float = 0.06,
            max_od: float = 5.0,
        ) -> None:
            super().__init__()
            self.base_ch = int(base_ch)
            self.num_eras = int(num_eras)
            self.min_paper_val = float(min_paper_val)
            self.max_od = float(max_od)

            c = self.base_ch
            self.stem = nn.Conv2d(3, c, 3, padding=1, padding_mode="reflect")
            self.body = nn.Sequential(
                _DilatedResBlock(c, dilation=1),
                _DilatedResBlock(c, dilation=2),
                _DilatedResBlock(c, dilation=4),
                _DilatedResBlock(c, dilation=2),
                _DilatedResBlock(c, dilation=1),
            )
            # Smooth low-frequency illumination head for paper estimate.
            self.paper_pool = nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(),
                nn.Conv2d(c, 3, 1),
            )
            self.front_head = nn.Conv2d(c, 1, 3, padding=1, padding_mode="reflect")
            self.verso_head = nn.Conv2d(c, 1, 3, padding=1, padding_mode="reflect")

            # Differentiable per-era Beer-Lambert spectral absorption coefficients.
            self.log_k_era = nn.Parameter(torch.zeros(self.num_eras, 3))
            self.log_k_verso = nn.Parameter(torch.full((3,), math.log(0.65)))

        def get_k_era(self, era_idx: torch.Tensor | None, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            k_table = torch.exp(torch.clamp(self.log_k_era, -1.5, 1.5)).to(device=device, dtype=dtype)
            if era_idx is None:
                idx = torch.ones((batch,), dtype=torch.long, device=device)
            else:
                idx = era_idx.to(device=device, dtype=torch.long).view(-1)
                if idx.shape[0] == 1 and batch > 1:
                    idx = idx.expand(batch)
                idx = torch.clamp(idx, 0, self.num_eras - 1)
            return k_table[idx]

        def forward(
            self,
            i_rgb: torch.Tensor,
            era_idx: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            b, _c, h, w = i_rgb.shape
            feat = self.body(F.silu(self.stem(i_rgb)))

            # Downsampled smooth branch keeps ink strokes from leaking into I_paper_hat.
            ph = max(4, h // 8)
            pw = max(4, w // 8)
            feat_lf = F.adaptive_avg_pool2d(feat, (ph, pw))
            paper_logits = F.interpolate(self.paper_pool(feat_lf), size=(h, w), mode="bilinear", align_corners=False)
            paper_rgb = self.min_paper_val + (1.0 - self.min_paper_val) * torch.sigmoid(paper_logits)

            d_front = torch.clamp(F.softplus(self.front_head(feat)), min=0.0, max=self.max_od)
            d_verso = torch.clamp(F.softplus(self.verso_head(feat)), min=0.0, max=3.0)

            k_era = self.get_k_era(era_idx, b, i_rgb.device, d_front.dtype)
            k_verso = torch.exp(torch.clamp(self.log_k_verso, -1.5, 1.5)).to(device=i_rgb.device, dtype=d_front.dtype)

            optical_sum = (
                k_era[:, :, None, None] * d_front
                + k_verso[None, :, None, None] * d_verso
            )
            recon_rgb = paper_rgb * torch.exp(-torch.clamp(optical_sum, min=0.0, max=8.0))
            return {
                "paper_rgb": paper_rgb,
                "d_front_ink": d_front,
                "d_verso": d_verso,
                "k_era": k_era,
                "k_verso": k_verso,
                "recon_rgb": recon_rgb,
            }

    def beer_lambert_separator_loss(
        pred: Mapping[str, torch.Tensor],
        *,
        target_rgb: torch.Tensor,
        target_paper: torch.Tensor,
        target_d_front: torch.Tensor,
        target_d_verso: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Combined Beer-Lambert reconstruction + front-ink + paper + verso loss."""
        loss_recon = F.l1_loss(pred["recon_rgb"], target_rgb)
        loss_paper = F.l1_loss(pred["paper_rgb"], target_paper)
        loss_front = F.smooth_l1_loss(pred["d_front_ink"], target_d_front, beta=0.1)
        total = loss_recon + 0.5 * loss_paper + 1.0 * loss_front
        loss_verso_val = 0.0
        if target_d_verso is not None:
            loss_verso = F.smooth_l1_loss(pred["d_verso"], target_d_verso, beta=0.1)
            total = total + 0.35 * loss_verso
            loss_verso_val = float(loss_verso.detach().item())
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_recon": float(loss_recon.detach().item()),
            "loss_paper": float(loss_paper.detach().item()),
            "loss_front": float(loss_front.detach().item()),
            "loss_verso": loss_verso_val,
        }
        return total, metrics

    def _clamp_jacobian_det_torch(
        ux: torch.Tensor,
        uy: torch.Tensor,
        min_jac_det: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale ``(ux, uy)`` per sample via exact quadratic root so ``det(J_Phi) >= min_jac_det``."""
        if ux.shape[-2] < 2 or ux.shape[-1] < 2:
            return ux, uy
        dux_dy, dux_dx = torch.gradient(ux.float(), dim=(-2, -1))
        duy_dy, duy_dx = torch.gradient(uy.float(), dim=(-2, -1))
        det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
        floor = float(min_jac_det)
        viol = det_j < floor
        if not bool(viol.any().item()):
            return ux, uy

        # Solve a*s^2 + b*s + c = 0 where c = 1 - floor > 0 and f(1) = det_j - floor < 0.
        a = dux_dx * duy_dy - dux_dy * duy_dx
        b = dux_dx + duy_dy
        c = 1.0 - floor
        disc = torch.clamp(b * b - 4.0 * a * c, min=0.0)
        sqrt_disc = torch.sqrt(disc)

        is_lin = torch.abs(a) < 1e-8
        safe_a = torch.where(is_lin, torch.ones_like(a), a)
        safe_b = torch.where(torch.abs(b) < 1e-8, -torch.ones_like(b), b)

        s_lin = torch.clamp(-c / safe_b, min=0.0, max=1.0)
        r1 = (-b - sqrt_disc) / (2.0 * safe_a)
        r2 = (-b + sqrt_disc) / (2.0 * safe_a)
        r1_pos = torch.where(r1 > 0.0, r1, torch.full_like(r1, 2.0))
        r2_pos = torch.where(r2 > 0.0, r2, torch.full_like(r2, 2.0))
        s_quad = torch.clamp(torch.minimum(r1_pos, r2_pos), min=0.0, max=1.0)

        s_pix = torch.where(viol, torch.where(is_lin, s_lin, s_quad), torch.ones_like(det_j))
        # Per-sample minimum with slight safety margin for float rounding.
        s_batch = s_pix.flatten(1).min(dim=1).values * 0.995
        s_batch = torch.clamp(s_batch, min=0.0, max=1.0).to(dtype=ux.dtype).view(-1, 1, 1, 1)
        return ux * s_batch, uy * s_batch

    def warp_optical_density(
        d_0: torch.Tensor,
        ux: torch.Tensor,
        uy: torch.Tensor,
    ) -> torch.Tensor:
        """Sample ``D_0(Phi^-1(x))`` via bilinear ``grid_sample`` with zero padding."""
        _b, _c, h, w = d_0.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=d_0.device, dtype=torch.float32),
            torch.arange(w, device=d_0.device, dtype=torch.float32),
            indexing="ij",
        )
        sx = xx.unsqueeze(0) - ux[:, 0].float()
        sy = yy.unsqueeze(0) - uy[:, 0].float()
        gx = 2.0 * sx / max(w - 1, 1) - 1.0
        gy = 2.0 * sy / max(h - 1, 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1).to(dtype=d_0.dtype)
        return F.grid_sample(d_0, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    class RibbonFlowS2RNet(nn.Module):
        """Compact ``~3.5M``-param 4-step OT-CFM velocity network ``v_theta(D_t, t, era)``.

        Default channels ``(48, 96, 160)`` give ~3.6M parameters (strictly <= 4.5M).
        Includes learned velocity-head time-step embedding gate and an optional pitch-safe
        micro-warp head with hard ``tanh`` displacement bounds and closed-form Jacobian
        determinant floor ``det(J_Phi) >= min_jac_det``.
        """

        def __init__(
            self,
            channels: tuple[int, int, int] = (48, 96, 160),
            num_eras: int = len(ERAS),
            cond_dim: int = 128,
            use_micro_warp: bool = True,
            max_ux_sp: float = 0.11,
            max_uy_staff_sp: float = 0.04,
            max_rel_uy_sp: float = 0.08,
            min_jac_det: float = 0.55,
        ) -> None:
            super().__init__()
            c0, c1, c2 = (int(channels[0]), int(channels[1]), int(channels[2]))
            self.channels = (c0, c1, c2)
            self.num_eras = int(num_eras)
            self.cond_dim = int(cond_dim)
            self.use_micro_warp = bool(use_micro_warp)
            self.max_ux_sp = float(max_ux_sp)
            self.max_uy_staff_sp = float(max_uy_staff_sp)
            self.max_rel_uy_sp = float(max_rel_uy_sp)
            self.min_jac_det = float(min_jac_det)

            self.t_sin = _SinusoidalTimeEmbed(cond_dim)
            self.t_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
            self.era_emb = nn.Embedding(self.num_eras, cond_dim)

            self.in_conv = nn.Conv2d(1, c0, 3, padding=1, padding_mode="reflect")

            # Encoder
            self.enc0_a = _CondResBlock(c0, c0, cond_dim)
            self.enc0_b = _CondResBlock(c0, c0, cond_dim)
            self.down0 = nn.Conv2d(c0, c1, 3, stride=2, padding=1, padding_mode="reflect")

            self.enc1_a = _CondResBlock(c1, c1, cond_dim)
            self.enc1_b = _CondResBlock(c1, c1, cond_dim)
            self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, padding_mode="reflect")

            # Bottleneck
            self.mid_a = _CondResBlock(c2, c2, cond_dim, dilation=1)
            self.mid_b = _CondResBlock(c2, c2, cond_dim, dilation=2)

            # Decoder
            self.dec1_a = _CondResBlock(c2 + c1, c1, cond_dim)
            self.dec1_b = _CondResBlock(c1, c1, cond_dim)

            self.dec0_a = _CondResBlock(c1 + c0, c0, cond_dim)
            self.dec0_b = _CondResBlock(c0, c0, cond_dim)

            # Velocity head with learned time-step embedding gate.
            self.vel_norm = _make_gn(c0)
            self.vel_out = nn.Conv2d(c0, 1, 3, padding=1, padding_mode="reflect")
            nn.init.zeros_(self.vel_out.weight)
            nn.init.zeros_(self.vel_out.bias)
            self.vel_time_gate = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 1))
            self.vel_scale = nn.Parameter(torch.tensor(1.0))

            # Pitch-safe coarse-grid micro-warp head.
            if self.use_micro_warp:
                self.warp_head = nn.Sequential(
                    _make_gn(c2),
                    nn.SiLU(),
                    nn.Conv2d(c2, 32, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(),
                    nn.Conv2d(32, 2, 3, padding=1, padding_mode="reflect"),
                )
                nn.init.zeros_(self.warp_head[-1].weight)
                nn.init.zeros_(self.warp_head[-1].bias)
                self.warp_damp_x_logit = nn.Parameter(torch.tensor(0.0))
                self.warp_damp_y_logit = nn.Parameter(torch.tensor(0.0))

        def _embed_cond(self, t: torch.Tensor, era_idx: torch.Tensor | None, batch: int) -> torch.Tensor:
            t_vec = t.view(-1)
            if t_vec.shape[0] == 1 and batch > 1:
                t_vec = t_vec.expand(batch)
            te = self.t_mlp(self.t_sin(t_vec).to(dtype=self.in_conv.weight.dtype))
            if era_idx is None:
                e_idx = torch.ones((batch,), dtype=torch.long, device=t.device)
            else:
                e_idx = era_idx.to(device=t.device, dtype=torch.long).view(-1)
                if e_idx.shape[0] == 1 and batch > 1:
                    e_idx = e_idx.expand(batch)
                e_idx = torch.clamp(e_idx, 0, self.num_eras - 1)
            return te + self.era_emb(e_idx)

        def _pad_to_mult4(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
            h, w = x.shape[-2], x.shape[-1]
            ph = (4 - (h % 4)) % 4
            pw = (4 - (w % 4)) % 4
            if ph == 0 and pw == 0:
                return x, 0, 0
            # Reflect pad only works when pad < dim; fall back to replicate for tiny crops.
            mode = "reflect" if (h > ph and w > pw) else "replicate"
            return F.pad(x, (0, pw, 0, ph), mode=mode), ph, pw

        def _encode_mid(self, d_in: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h0 = self.enc0_b(self.enc0_a(self.in_conv(d_in), cond), cond)
            h1 = self.enc1_b(self.enc1_a(self.down0(h0), cond), cond)
            mid = self.mid_b(self.mid_a(self.down1(h1), cond), cond)
            return h0, h1, mid

        def _bound_warp(
            self,
            raw_xy: torch.Tensor,
            *,
            sp: float,
            clamp_mask: torch.Tensor | None,
            out_hw: tuple[int, int],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h, w = out_hw
            # Coarse-grid upsampling keeps displacement inherently smooth.
            gh = max(3, min(raw_xy.shape[-2], max(3, math.ceil(h / max(10.0, 1.2 * float(sp))) + 1)))
            gw = max(3, min(raw_xy.shape[-1], max(3, math.ceil(w / max(10.0, 1.2 * float(sp))) + 1)))
            coarse = F.adaptive_avg_pool2d(raw_xy, (gh, gw))
            smooth = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=True)

            damp_x = torch.sigmoid(self.warp_damp_x_logit).to(dtype=smooth.dtype)
            damp_y = torch.sigmoid(self.warp_damp_y_logit).to(dtype=smooth.dtype)

            # Enforce global |u_y| <= min(max_uy_staff_sp, 0.5 * max_rel_uy_sp) * sp so
            # both staff clamp AND pairwise |Delta u_y| <= max_rel_uy_sp * sp hold identically.
            uy_cap = min(self.max_uy_staff_sp, 0.5 * self.max_rel_uy_sp) * float(sp)
            ux_cap = self.max_ux_sp * float(sp)

            ux = ux_cap * damp_x * torch.tanh(smooth[:, 0:1])
            uy = uy_cap * damp_y * torch.tanh(smooth[:, 1:2])

            if clamp_mask is not None:
                cm = clamp_mask.to(device=ux.device, dtype=ux.dtype)
                if cm.ndim == 3:
                    cm = cm.unsqueeze(1)
                staff_cap = self.max_uy_staff_sp * float(sp)
                uy_clamped = torch.clamp(uy, min=-staff_cap, max=staff_cap)
                uy = torch.where(cm > 0.5, uy_clamped, uy)

            ux, uy = _clamp_jacobian_det_torch(ux, uy, self.min_jac_det)
            # Final hard envelope check (scaling can only shrink displacement).
            ux = torch.clamp(ux, min=-ux_cap, max=ux_cap)
            uy = torch.clamp(uy, min=-uy_cap, max=uy_cap)
            return ux, uy

        def predict_micro_warp(
            self,
            d_0: torch.Tensor,
            era_idx: torch.Tensor | None = None,
            *,
            sp: float = 12.0,
            clamp_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Predict pitch-safe diffeomorphic micro-warp ``(ux, uy)`` from ``D_0``."""
            b, _c, h, w = d_0.shape
            if not self.use_micro_warp:
                z = torch.zeros((b, 1, h, w), device=d_0.device, dtype=d_0.dtype)
                return z, z
            d_pad, _ph, _pw = self._pad_to_mult4(d_0)
            t0 = torch.zeros((b,), device=d_0.device, dtype=d_0.dtype)
            cond = self._embed_cond(t0, era_idx, b)
            _h0, _h1, mid = self._encode_mid(d_pad, cond)
            raw_xy = self.warp_head(mid)
            return self._bound_warp(raw_xy, sp=float(sp), clamp_mask=clamp_mask, out_hw=(h, w))

        def forward(
            self,
            d_t: torch.Tensor,
            t: torch.Tensor,
            era_idx: torch.Tensor | None = None,
            *,
            sp: float = 12.0,
            clamp_mask: torch.Tensor | None = None,
            return_warp: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b, _c, h, w = d_t.shape
            d_pad, ph, pw = self._pad_to_mult4(d_t)
            cond = self._embed_cond(t, era_idx, b)
            h0, h1, mid = self._encode_mid(d_pad, cond)

            u1 = F.interpolate(mid, size=h1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dec1_b(self.dec1_a(torch.cat([u1, h1], dim=1), cond), cond)
            u0 = F.interpolate(d1, size=h0.shape[-2:], mode="bilinear", align_corners=False)
            d0 = self.dec0_b(self.dec0_a(torch.cat([u0, h0], dim=1), cond), cond)

            t_gate = torch.sigmoid(self.vel_time_gate(cond)).view(b, 1, 1, 1) * 2.0
            v = self.vel_out(F.silu(self.vel_norm(d0))) * t_gate * self.vel_scale
            if ph > 0 or pw > 0:
                v = v[:, :, :h, :w]

            if not return_warp:
                return v
            if self.use_micro_warp:
                raw_xy = self.warp_head(mid)
                ux, uy = self._bound_warp(raw_xy, sp=float(sp), clamp_mask=clamp_mask, out_hw=(h, w))
            else:
                z = torch.zeros((b, 1, h, w), device=d_t.device, dtype=d_t.dtype)
                ux, uy = z, z
            return v, ux, uy

    def count_parameters(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())


class RibbonFlowPreCompositeModulator:
    """``PreCompositeModulator`` adapter executing 4-step Euler OT-Flow + algebraic lock."""

    def __init__(
        self,
        model: RibbonFlowS2RNet,
        *,
        ot_steps: int = 4,
        device: str = "cpu",
        use_micro_warp: bool = True,
        warped_frame_od_floor: bool = True,
        topology_lock: bool = True,
        default_era: str = "19c",
    ) -> None:
        _require_torch()
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.ot_steps = max(1, int(ot_steps))
        self.use_micro_warp = bool(use_micro_warp)
        self.warped_frame_od_floor = bool(warped_frame_od_floor)
        self.topology_lock = bool(topology_lock)
        self.default_era = str(default_era)
        self.last_diagnostics: dict[str, Any] = {}

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: str = "cpu",
        ot_steps: int = 4,
        **kwargs: Any,
    ) -> RibbonFlowPreCompositeModulator:
        _require_torch()
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model_cfg = payload.get("model_config", {})
        state = payload.get("ema_state_dict") or payload.get("model_state_dict") or payload
        model = RibbonFlowS2RNet(**model_cfg)
        model.load_state_dict(state, strict=True)
        return cls(model, ot_steps=ot_steps, device=device, **kwargs)

    def __call__(
        self,
        d_0: np.ndarray,
        micro_mask: np.ndarray | None,
        ctx: rd.PreCompositeInkContext,
    ) -> np.ndarray:
        _require_torch()
        cfg = rd.RibbonDuctusConfig(strength=float(ctx.strength))
        eff_strength = float(np.clip(ctx.strength, 0.0, 1.0))
        d0 = np.clip(np.asarray(d_0, dtype=np.float32), np.float32(0.0), np.float32(cfg.max_od))
        eps = np.float32(cfg.d_support_eps)
        fg = d0 > eps
        eff_micro = rd.detect_micro_components_np(d0, ctx.sp, micro_mask, d_support_eps=cfg.d_support_eps)
        r = rd.compute_ribbon_radius_px(ctx.sp)
        omega = ctx.ribbon_mask if ctx.ribbon_mask.shape == d0.shape else rd.binary_dilate_disk_np(fg, r)

        if eff_strength <= 1e-6 or not np.any(fg):
            self.last_diagnostics = {
                "active": False,
                "ot_steps": self.ot_steps,
                "ribbon_radius_px": int(r),
                "max_uy_staff_px": 0.0,
                "min_det_j": 1.0,
                "bg_spurious_blobs": 0,
                "erased_micro_components": 0,
            }
            return d0.copy()

        era_i = resolve_era_idx(ctx.style, default=resolve_era_idx(self.default_era))
        staff_thin = (
            np.asarray(ctx.staff_thin_mask, dtype=bool)
            if ctx.staff_thin_mask is not None and ctx.staff_thin_mask.shape == d0.shape
            else rd._detect_thin_horizontal_staff_pixels(fg)
        )
        clamp_np = eff_micro | staff_thin
        if ctx.ledger_mask is not None and ctx.ledger_mask.shape == d0.shape:
            clamp_np = clamp_np | np.asarray(ctx.ledger_mask, dtype=bool)

        with torch.inference_mode():
            d0_t = torch.from_numpy(d0).to(device=self.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            era_t = torch.tensor([era_i], device=self.device, dtype=torch.long)
            clamp_t = torch.from_numpy(clamp_np.astype(np.float32)).to(device=self.device).unsqueeze(0).unsqueeze(0)

            max_uy_staff_px = 0.0
            min_det_j = 1.0
            if self.use_micro_warp and self.model.use_micro_warp:
                ux, uy = self.model.predict_micro_warp(d0_t, era_t, sp=float(ctx.sp), clamp_mask=clamp_t)
                d_base_t = warp_optical_density(d0_t, ux, uy)
                if np.any(clamp_np):
                    uy_np = uy[0, 0].cpu().numpy()
                    max_uy_staff_px = float(np.max(np.abs(uy_np[clamp_np])))
                if d0.shape[0] >= 2 and d0.shape[1] >= 2:
                    ux_np = ux[0, 0].cpu().numpy()
                    uy_np = uy[0, 0].cpu().numpy()
                    dux_dy, dux_dx = np.gradient(ux_np)
                    duy_dy, duy_dx = np.gradient(uy_np)
                    min_det_j = float(np.min((1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx))
            else:
                d_base_t = d0_t

            d_t = d_base_t.clone()
            dt = 1.0 / float(self.ot_steps)
            for i in range(self.ot_steps):
                t_val = float(i) * dt
                t_t = torch.tensor([t_val], device=self.device, dtype=torch.float32)
                v = self.model(d_t, t_t, era_t)
                d_t = torch.clamp(d_t + dt * v, min=0.0, max=cfg.max_od)

            d_base_np = d_base_t[0, 0].cpu().numpy().astype(np.float32)
            d_flow_np = d_t[0, 0].cpu().numpy().astype(np.float32)

        d_cand = d_base_np + np.float32(eff_strength) * (d_flow_np - d_base_np)

        # Warped-frame OD floor in D_0(Phi^-1(x)) before final unwarped algebraic lock.
        if self.warped_frame_od_floor:
            w_fg = d_base_np > eps
            w_micro = eff_micro & w_fg
            w_core = w_fg & (~w_micro)
            if np.any(w_core):
                d_cand = np.where(w_core, np.maximum(d_cand, np.float32(cfg.fg_core_floor_ratio) * d_base_np), d_cand)
            if np.any(w_micro):
                m_floor = np.maximum(np.float32(cfg.micro_floor_ratio) * d_base_np, np.minimum(d_base_np, np.float32(0.25)))
                d_cand = np.where(w_micro, np.maximum(d_cand, m_floor), d_cand)

        if self.topology_lock:
            d_out = rd.enforce_ribbon_topology_lock(
                d0,
                d_cand,
                eff_micro,
                ctx.sp,
                cfg,
                ribbon_mask=omega,
                ledger_mask=ctx.ledger_mask,
            )
        else:
            d_out = np.clip(d_cand, np.float32(0.0), np.float32(cfg.max_od)).astype(np.float32)

        _, n_bg = rd.label_connected_components_np((d_out > eps) & (~omega))
        erased_micro = int(np.sum(eff_micro & (d_out <= eps)))
        self.last_diagnostics = {
            "active": True,
            "ot_steps": self.ot_steps,
            "era_idx": era_i,
            "ribbon_radius_px": int(r),
            "warped_frame_od_floor": bool(self.warped_frame_od_floor),
            "topology_lock": bool(self.topology_lock),
            "max_uy_staff_px": max_uy_staff_px,
            "min_det_j": min_det_j,
            "bg_spurious_blobs": int(n_bg),
            "erased_micro_components": int(erased_micro),
        }
        return d_out.astype(np.float32)
