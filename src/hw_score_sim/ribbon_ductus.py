"""Topology-Locked Pre-Composite Ribbon Ductus Modulator & Beer-Lambert Seam.

Operates strictly on the separated foreground ink optical-density field ``D_0``
BEFORE Beer-Lambert paper compositing, eliminating the Pareto wall observed in
pixel-space RGB sim-to-real translation (spurious background blobs vs erased
1-2 px staccato/augmentation dots).

Core guarantees (pure ``numpy`` + ``pillow``, zero ``torch``/``scipy`` required):
  1. Hard Support Lock (``bg_spurious_blobs == 0`` by algebra):
     Zero optical density allowed outside ``Omega_ribbon = dilate_r(D_0 > 0)``
     with ``r <= min(3 px, floor(0.22 * sp))``, plus an inter-beam gap guard
     blocking halo additions between opposing horizontal edges on 20-52 staff pages.
  2. Homeomorphic Micro-Ductus Warp (``det(J) > 0``, zero pitch drift):
     Smooth coarse-grid displacement bounded by ``|u| <= min(0.15 * sp, warp_amp)``
     and clamped to ``<= 0.04 * sp`` on micro-components and thin horizontal staves.
  3. Foreground Core & Micro-Component OD Floor (``erased_micro_components == 0``):
     Every micro-component pixel (staccato/augmentation dots, thin accidentals,
     ledger ticks, repeat dots) retains ``D_out >= max(micro_floor * D_0, min(D_0, 0.25))``.
  4. Procedural Nib Physics:
     Twin-rail nib-split pooling, curvature-coupled dry-brush ink starvation,
     and anisotropic capillary edge feathering preserving local chromatic hue.
  5. Plugin Seam & Beer-Lambert Separator for ``iter49`` ``RibbonFlow-S2R``:
     Exposes ``PreCompositeInkContext`` / ``PreCompositeModulator`` plus fast
     ``separate_beer_lambert_manuscript`` and ``recomposite_beer_lambert``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

try:
    from scipy.ndimage import label as _scipy_label
except ImportError:  # pragma: no cover - optional runtime dependency
    _scipy_label = None


@dataclass
class PreCompositeInkContext:
    """Context passed to a pre-composite ``(D_0, micro_mask, ctx) -> D_out`` modulator."""

    sp: float
    seed: int
    style: Mapping[str, Any]
    paper_rgb: np.ndarray
    spectral_profile: np.ndarray
    ribbon_radius_px: int
    micro_mask: np.ndarray
    ribbon_mask: np.ndarray
    strength: float
    ledger_mask: np.ndarray | None = None
    staff_thin_mask: np.ndarray | None = None


PreCompositeModulator = Callable[[np.ndarray, np.ndarray, PreCompositeInkContext], np.ndarray]


@dataclass
class RibbonDuctusConfig:
    """Parameters governing procedural ribbon ductus modulation and algebraic locks."""

    strength: float = 0.0
    warp_amp_sp: float = 0.11
    twin_rail_strength: float = 0.35
    starvation_strength: float = 0.28
    capillary_feather_strength: float = 0.30
    fg_core_floor_ratio: float = 0.62
    micro_floor_ratio: float = 0.88
    max_od: float = 5.0
    d_support_eps: float = 1e-4


def compute_ribbon_radius_px(sp: float) -> int:
    """Compute tight support-lock ribbon radius ``r <= min(3 px, 0.22 * sp)``."""
    sp_f = float(sp)
    if sp_f < 4.55 or not math.isfinite(sp_f):
        return 0
    return max(1, min(3, math.floor(0.22 * sp_f)))


def binary_dilate_disk_np(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact Euclidean disk binary dilation using pure-NumPy padded slice ORs."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {m.shape}")
    r = int(radius)
    if r <= 0 or not np.any(m):
        return m.copy()
    h, w = m.shape
    padded = np.pad(m, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    r2 = r * r
    for dy in range(-r, r + 1):
        y0 = r + dy
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r2:
                x0 = r + dx
                out |= padded[y0 : y0 + h, x0 : x0 + w]
    return out


def _max_filter_disk_np(arr: np.ndarray, radius: int) -> np.ndarray:
    """Exact Euclidean disk maximum filter via padded NumPy slices."""
    a = np.asarray(arr, dtype=np.float32)
    r = int(radius)
    if r <= 0:
        return a.copy()
    h, w = a.shape
    padded = np.pad(a, r, mode="constant", constant_values=0.0)
    out = np.zeros((h, w), dtype=np.float32)
    r2 = r * r
    for dy in range(-r, r + 1):
        y0 = r + dy
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r2:
                x0 = r + dx
                np.maximum(out, padded[y0 : y0 + h, x0 : x0 + w], out=out)
    return out


def _box_sum_np(arr: np.ndarray, radius: int) -> np.ndarray:
    """Compute exact zero-padded ``(2*radius+1)x(2*radius+1)`` box sum via integral image."""
    a = np.asarray(arr, dtype=np.float32)
    r = int(radius)
    if r <= 0:
        return a.copy()
    h, w = a.shape
    pad = np.pad(a.astype(np.float64), r, mode="constant", constant_values=0.0)
    ii = np.pad(pad, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    out = ii[k:, k:] - ii[:h, k:] - ii[k:, :w] + ii[:h, :w]
    return out.astype(np.float32)


def label_connected_components_np(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected component labeling with pure-NumPy fallback when ``scipy`` is absent."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {m.shape}")
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.int32), 0
    if _scipy_label is not None:
        struct = np.ones((3, 3), dtype=np.int32)
        labels, n = _scipy_label(m, structure=struct)
        return labels.astype(np.int32), int(n)

    # Pure-NumPy 8-connected union-find over active pixels (deterministic row-major order).
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    ys, xs = np.nonzero(m)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nbrs: list[int] = []
        if y > 0:
            if x > 0 and labels[y - 1, x - 1]:
                nbrs.append(int(labels[y - 1, x - 1]))
            if labels[y - 1, x]:
                nbrs.append(int(labels[y - 1, x]))
            if x + 1 < w and labels[y - 1, x + 1]:
                nbrs.append(int(labels[y - 1, x + 1]))
        if x > 0 and labels[y, x - 1]:
            nbrs.append(int(labels[y, x - 1]))
        if not nbrs:
            lbl = len(parent)
            parent.append(lbl)
            labels[y, x] = lbl
        else:
            best = min(nbrs)
            labels[y, x] = best
            for n_lbl in nbrs:
                if n_lbl != best:
                    _union(best, n_lbl)

    remap: dict[int, int] = {0: 0}
    next_id = 1
    out = np.zeros((h, w), dtype=np.int32)
    for y, x in zip(ys.tolist(), xs.tolist()):
        r_id = _find(int(labels[y, x]))
        mapped = remap.get(r_id)
        if mapped is None:
            mapped = next_id
            remap[r_id] = mapped
            next_id += 1
        out[y, x] = mapped
    return out, next_id - 1


def _label_4conn_np(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected component labeling with pure-NumPy fallback when ``scipy`` is absent."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {m.shape}")
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.int32), 0
    if _scipy_label is not None:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labels, n = _scipy_label(m, structure=struct)
        return labels.astype(np.int32), int(n)

    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    ys, xs = np.nonzero(m)
    for y, x in zip(ys.tolist(), xs.tolist()):
        top = int(labels[y - 1, x]) if y > 0 else 0
        left = int(labels[y, x - 1]) if x > 0 else 0
        if top and left:
            best = min(left, top)
            labels[y, x] = best
            if top != left:
                _union(top, left)
        elif top:
            labels[y, x] = top
        elif left:
            labels[y, x] = left
        else:
            lbl = len(parent)
            parent.append(lbl)
            labels[y, x] = lbl

    remap: dict[int, int] = {0: 0}
    next_id = 1
    out = np.zeros((h, w), dtype=np.int32)
    for y, x in zip(ys.tolist(), xs.tolist()):
        r_id = _find(int(labels[y, x]))
        mapped = remap.get(r_id)
        if mapped is None:
            mapped = next_id
            remap[r_id] = mapped
            next_id += 1
        out[y, x] = mapped
    return out, next_id - 1


def compute_counter_aperture_lock_np(fg_support: np.ndarray, sp: float) -> np.ndarray:
    """Enclosed 4-connected background holes in ``fg_support`` with ``area <= 1.2 * sp^2``."""
    fg = np.asarray(fg_support, dtype=bool)
    h, w = fg.shape
    sp_f = float(sp)
    if h < 3 or w < 3 or not math.isfinite(sp_f) or sp_f <= 0.0:
        return np.zeros((h, w), dtype=bool)
    max_area = 1.2 * sp_f * sp_f
    bg = ~fg
    if not np.any(bg):
        return np.zeros((h, w), dtype=bool)
    lbl, n_bg = _label_4conn_np(bg)
    if n_bg <= 0:
        return np.zeros((h, w), dtype=bool)

    border_ids = np.unique(
        np.concatenate([lbl[0, :], lbl[h - 1, :], lbl[:, 0], lbl[:, w - 1]])
    )
    is_border = np.zeros(n_bg + 1, dtype=bool)
    is_border[border_ids] = True
    areas = np.bincount(lbl.ravel(), minlength=n_bg + 1)
    lock_lut = (np.arange(n_bg + 1) > 0) & (~is_border) & (areas <= max_area)
    if not np.any(lock_lut):
        return np.zeros((h, w), dtype=bool)
    return lock_lut[lbl]


def compute_non_bridging_lock_np(
    fg_support: np.ndarray,
    ribbon_mask: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Lock halo pixels in ``~fg`` that would bridge distinct 8-connected ``D_0 > 0`` components.

    Uses exact multi-source 8-neighbor Voronoi propagation strictly inside ``ribbon_mask``
    (pure NumPy, zero SciPy required):
      - Any unassigned halo pixel reached simultaneously by >= 2 distinct labels is marked
        conflict (``-1``) and locked to ``0.0``.
      - After ``r + 1`` propagation steps, any halo pixel adjacent to a different positive
        component label (or still unassigned/conflict) is locked to ``0.0``.
    This guarantees by induction that no 8-connected component of ``d_out > 0`` can ever
    contain pixels originating from two distinct ``D_0 > 0`` connected components.
    """
    fg = np.asarray(fg_support, dtype=bool)
    omega = np.asarray(ribbon_mask, dtype=bool)
    r = int(radius)
    if r <= 0 or not np.any(omega & (~fg)):
        return np.zeros(fg.shape, dtype=bool)

    labels, n_comp = label_connected_components_np(fg)
    if n_comp <= 1:
        return np.zeros(fg.shape, dtype=bool)

    h, w = fg.shape
    cur = labels.copy()
    halo = omega & (~fg)
    inf_lbl = np.int32(0x7FFFFFFF)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    # Propagate component IDs across halo for r + 1 synchronous wavefront steps.
    for _ in range(r + 1):
        pending = halo & (cur == 0)
        if not np.any(pending):
            break
        padded = np.pad(cur, 1, mode="constant", constant_values=0)
        mn = np.full((h, w), inf_lbl, dtype=np.int32)
        mx = np.zeros((h, w), dtype=np.int32)
        for dy, dx in offsets:
            nb = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            pos = nb > 0
            mn = np.where(pos & (nb < mn), nb, mn)
            mx = np.where(pos & (nb > mx), nb, mx)
        reached = pending & (mx > 0)
        if not np.any(reached):
            break
        cur = np.where(reached, np.where(mn == mx, mn, np.int32(-1)), cur)

    # Lock every halo pixel that is conflicted, unreached, or 8-adjacent to another label.
    lock = halo & (cur <= 0)
    padded_f = np.pad(cur, 1, mode="constant", constant_values=0)
    halo_pos = halo & (cur > 0)
    if np.any(halo_pos):
        for dy, dx in offsets:
            nb = padded_f[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            lock |= halo_pos & (nb > 0) & (nb != cur)
    return lock


def compute_ledger_tip_lock_np(
    fg_support: np.ndarray,
    ledger_mask: np.ndarray | None,
    radius: int,
) -> np.ndarray:
    """Lock halo pixels extending ``> 1 px`` horizontally past free horizontal ledger-line tips."""
    fg = np.asarray(fg_support, dtype=bool)
    h, w = fg.shape
    r = int(radius)
    if ledger_mask is None or r < 2:
        return np.zeros((h, w), dtype=bool)
    led = np.asarray(ledger_mask, dtype=bool)
    if led.shape != fg.shape:
        raise ValueError(f"ledger_mask shape mismatch: expected {fg.shape}, got {led.shape}")
    led_fg = led & fg
    if not np.any(led_fg):
        return np.zeros((h, w), dtype=bool)

    pad = np.pad(fg, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    left_fg = pad[0:h, 0:w] | pad[1 : h + 1, 0:w] | pad[2 : h + 2, 0:w]
    right_fg = pad[0:h, 2 : w + 2] | pad[1 : h + 1, 2 : w + 2] | pad[2 : h + 2, 2 : w + 2]
    free_left = led_fg & (~left_fg)
    free_right = led_fg & (~right_fg)
    if not (np.any(free_left) or np.any(free_right)):
        return np.zeros((h, w), dtype=bool)

    r2 = r * r
    lock = np.zeros((h, w), dtype=bool)
    if np.any(free_left):
        pl = np.pad(free_left, ((r, r), (0, r)), mode="constant", constant_values=False)
        for dx in range(2, r + 1):
            for dy in range(-r, r + 1):
                if dy * dy + dx * dx <= r2:
                    y0 = r - dy
                    lock |= pl[y0 : y0 + h, dx : dx + w]
    if np.any(free_right):
        pr = np.pad(free_right, ((r, r), (r, 0)), mode="constant", constant_values=False)
        for dx in range(2, r + 1):
            for dy in range(-r, r + 1):
                if dy * dy + dx * dx <= r2:
                    y0 = r - dy
                    x0 = r - dx
                    lock |= pr[y0 : y0 + h, x0 : x0 + w]
    return lock & (~fg)


def detect_micro_components_np(
    d_0: np.ndarray,
    sp: float,
    explicit_micro_mask: np.ndarray | None = None,
    d_support_eps: float = 1e-4,
) -> np.ndarray:
    """Detect micro-components (dots, ticks, thin accidentals) via tag union + local density."""
    d = np.asarray(d_0, dtype=np.float32)
    fg = d > np.float32(d_support_eps)
    out = np.zeros(d.shape, dtype=bool)
    if explicit_micro_mask is not None:
        exp_m = np.asarray(explicit_micro_mask, dtype=bool)
        if exp_m.shape == d.shape:
            out |= exp_m & fg
    if not np.any(fg):
        return out
    sp_f = max(4.0, float(sp))
    win_r = max(4, round(0.55 * sp_f))
    max_fg_area = max(28, round(0.42 * sp_f * sp_f))
    local_count = _box_sum_np(fg.astype(np.float32), win_r)
    isolated_small = fg & (local_count <= float(max_fg_area))
    out |= isolated_small
    return out


def compute_inter_beam_gap_guard_np(fg_support: np.ndarray) -> np.ndarray:
    """Background pixels trapped vertically within 1-2 px between foreground strokes."""
    fg = np.asarray(fg_support, dtype=bool)
    h, w = fg.shape
    if h < 3:
        return np.zeros((h, w), dtype=bool)
    padded = np.pad(fg, ((2, 2), (0, 0)), mode="constant", constant_values=False)
    up1 = padded[1 : 1 + h, :]
    up2 = padded[0:h, :]
    dn1 = padded[3 : 3 + h, :]
    dn2 = padded[4 : 4 + h, :]
    return (~fg) & (up1 | up2) & (dn1 | dn2)


def propagate_spectral_profile_in_ribbon(
    d_rgb: np.ndarray,
    d_0: np.ndarray,
    ribbon_mask: np.ndarray,
    radius: int,
    d_support_eps: float = 1e-4,
) -> np.ndarray:
    """Propagate foreground chromatic absorption ``A_spec = D_rgb / D_0`` into ribbon halo."""
    dr = np.asarray(d_rgb, dtype=np.float32)
    d0 = np.asarray(d_0, dtype=np.float32)
    fg = d0 > np.float32(d_support_eps)
    a_spec = np.ones_like(dr, dtype=np.float32)
    if not np.any(fg):
        return a_spec

    safe_d0 = np.maximum(d0, np.float32(1e-6))
    raw_spec = np.clip(dr / safe_d0[..., None], np.float32(0.05), np.float32(3.0))
    # Normalize per pixel so mean spectral weight stays 1.0 (optical density lives in D_0).
    spec_mean = np.maximum(raw_spec.mean(axis=2, keepdims=True), np.float32(1e-4))
    raw_spec = raw_spec / spec_mean
    a_spec[fg] = raw_spec[fg]

    r = int(radius)
    if r <= 0:
        return a_spec

    fg_f = fg.astype(np.float32)
    num = np.zeros_like(dr, dtype=np.float32)
    w_sum = _box_sum_np(fg_f, r)
    for c in range(3):
        num[:, :, c] = _box_sum_np(raw_spec[:, :, c] * fg_f, r)
    halo = np.asarray(ribbon_mask, dtype=bool) & (~fg) & (w_sum > np.float32(1e-5))
    if np.any(halo):
        prop = num / np.maximum(w_sum[..., None], np.float32(1e-5))
        a_spec[halo] = np.clip(prop[halo], np.float32(0.05), np.float32(3.0))
    return a_spec


def _separable_blur_1d(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Fast pure-NumPy reflect-padded 1D convolution along axis 0 or 1."""
    k = np.asarray(kernel, dtype=np.float32)
    pad = len(k) // 2
    if axis == 0:
        p = np.pad(arr, ((pad, pad), (0, 0)), mode="reflect")
        out = np.zeros_like(arr, dtype=np.float32)
        h = arr.shape[0]
        for i, wt in enumerate(k):
            out += wt * p[i : i + h, :]
        return out
    p = np.pad(arr, ((0, 0), (pad, pad)), mode="reflect")
    out = np.zeros_like(arr, dtype=np.float32)
    w = arr.shape[1]
    for i, wt in enumerate(k):
        out += wt * p[:, i : i + w]
    return out


def _bilinear_upsample_2d(grid: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Vectorized bilinear upsampling of a 2D float32 grid to ``(out_h, out_w)``."""
    gh, gw = grid.shape
    if gh == out_h and gw == out_w:
        return grid.astype(np.float32, copy=True)
    ys = np.linspace(0.0, float(max(gh - 1, 0)), out_h, dtype=np.float32)
    xs = np.linspace(0.0, float(max(gw - 1, 0)), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    wy = (ys - y0.astype(np.float32))[:, None]
    wx = (xs - x0.astype(np.float32))[None, :]
    g00 = grid[y0[:, None], x0[None, :]]
    g01 = grid[y0[:, None], x1[None, :]]
    g10 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    top = g00 + (g01 - g00) * wx
    bot = g10 + (g11 - g10) * wx
    return (top + (bot - top) * wy).astype(np.float32)


def _sample_bilinear_2d(img: np.ndarray, src_y: np.ndarray, src_x: np.ndarray) -> np.ndarray:
    """Vectorized bilinear resampling of a 2D float32 array at float coordinates."""
    h, w = img.shape
    sy = np.clip(src_y, np.float32(0.0), np.float32(max(h - 1, 0)))
    sx = np.clip(src_x, np.float32(0.0), np.float32(max(w - 1, 0)))
    y0 = np.floor(sy).astype(np.int32)
    x0 = np.floor(sx).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = sy - y0.astype(np.float32)
    wx = sx - x0.astype(np.float32)
    v00 = img[y0, x0]
    v01 = img[y0, x1]
    v10 = img[y1, x0]
    v11 = img[y1, x1]
    top = v00 + (v01 - v00) * wx
    bot = v10 + (v11 - v10) * wx
    return (top + (bot - top) * wy).astype(np.float32)


def _detect_thin_horizontal_staff_pixels(fg_support: np.ndarray) -> np.ndarray:
    """Detect pixels belonging to thin (<= 2 px thick) horizontal lines to prevent pitch drift."""
    fg = np.asarray(fg_support, dtype=bool)
    h, w = fg.shape
    if h < 5 or w < 12:
        return np.zeros((h, w), dtype=bool)
    # A staff pixel has a long horizontal run inside a <= 2 px vertical band.
    horiz_density = _box_sum_np(fg.astype(np.float32), 0)
    # 1D horizontal box sum of radius 6 (width 13)
    p = np.pad(fg.astype(np.float32), ((0, 0), (6, 6)), mode="constant", constant_values=0.0)
    cs = np.pad(p, ((0, 0), (1, 0)), mode="constant").cumsum(axis=1)
    h_run = cs[:, 13:] - cs[:, :w]
    # Vertical thickness sum over dy=-2..+2
    pv = np.pad(fg.astype(np.float32), ((2, 2), (0, 0)), mode="constant", constant_values=0.0)
    v_sum = pv[0:h, :] + pv[1 : h + 1, :] + pv[2 : h + 2, :] + pv[3 : h + 3, :] + pv[4 : h + 4, :]
    del horiz_density
    return fg & (h_run >= 9.0) & (v_sum <= 2.5)


def compute_homeomorphic_displacement(
    h: int,
    w: int,
    sp: float,
    rng: np.random.Generator,
    amp_px: float,
    micro_mask: np.ndarray,
    staff_thin_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth Jacobian-positive displacement ``(u_x, u_y)`` bounded for zero pitch drift."""
    if amp_px <= 1e-5 or h < 4 or w < 4:
        z = np.zeros((h, w), dtype=np.float32)
        return z, z

    max_amp = min(float(amp_px), 0.15 * float(sp))
    micro_cap = 0.04 * float(sp)
    cell = max(10.0, 1.2 * float(sp))
    gh = max(3, math.ceil(h / cell) + 1)
    gw = max(3, math.ceil(w / cell) + 1)

    gx = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    gy = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    k_s = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    gx = _separable_blur_1d(_separable_blur_1d(gx, k_s, 0), k_s, 1)
    gy = _separable_blur_1d(_separable_blur_1d(gy, k_s, 0), k_s, 1)
    gmax = float(max(np.max(np.abs(gx)), np.max(np.abs(gy)), 1e-6))
    ux = _bilinear_upsample_2d(gx / gmax * max_amp, h, w)
    uy = _bilinear_upsample_2d(gy / gmax * max_amp, h, w)

    # Bound displacement magnitude smoothly on micro-components and thin staff pixels.
    clamp_zone = np.asarray(micro_mask, dtype=bool) | np.asarray(staff_thin_mask, dtype=bool)
    if np.any(clamp_zone):
        w_clamp = _separable_blur_1d(
            _separable_blur_1d(clamp_zone.astype(np.float32), np.array([0.25, 0.5, 0.25], dtype=np.float32), 0),
            np.array([0.25, 0.5, 0.25], dtype=np.float32),
            1,
        )
        # Ensure exact cap <= micro_cap inside clamp_zone.
        scale = np.where(clamp_zone, np.float32(micro_cap / max(max_amp, 1e-6)), 1.0 - (1.0 - np.float32(micro_cap / max(max_amp, 1e-6))) * np.clip(w_clamp, 0.0, 1.0))
        ux = ux * scale.astype(np.float32)
        uy = uy * scale.astype(np.float32)

    # Enforce Jacobian positivity (max gradient row-sum <= 0.45 => det(J) > 0 everywhere).
    dux_dy, dux_dx = np.gradient(ux)
    duy_dy, duy_dx = np.gradient(uy)
    lip = float(
        max(
            np.max(np.abs(dux_dx) + np.abs(dux_dy)),
            np.max(np.abs(duy_dx) + np.abs(duy_dy)),
            0.0,
        )
    )
    if lip > 0.45:
        shrink = np.float32(0.45 / lip)
        ux = ux * shrink
        uy = uy * shrink

    # Final hard clamp per pixel.
    np.clip(ux, -max_amp, max_amp, out=ux)
    np.clip(uy, -max_amp, max_amp, out=uy)
    if np.any(clamp_zone):
        ux[clamp_zone] = np.clip(ux[clamp_zone], -micro_cap, micro_cap)
        uy[clamp_zone] = np.clip(uy[clamp_zone], -micro_cap, micro_cap)
    return ux.astype(np.float32), uy.astype(np.float32)


def enforce_ribbon_topology_lock(
    d_0: np.ndarray,
    d_cand: np.ndarray,
    micro_mask: np.ndarray,
    sp: float,
    config: RibbonDuctusConfig | None = None,
    *,
    ribbon_mask: np.ndarray | None = None,
    gap_guard: np.ndarray | None = None,
    ledger_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Enforce exact algebraic support, gap, aperture, non-bridging, ledger-tip, and OD invariants.

    Guarantees:
      - ``bg_spurious_blobs == 0`` outside ``Omega_ribbon = dilate_r(D_0 > 0)``.
      - Zero halo fill across ``gap_guard`` (narrow inter-beam / stacked-ledger gaps).
      - Counter-aperture lock: zero halo fill inside enclosed 4-connected holes with
        ``area <= 1.2 * sp^2`` (preserving hollow half/whole noteheads & accidental eyes).
      - 2D non-bridging lock: zero halo fill that merges distinct 8-connected ``D_0 > 0``
        components within ``<= 2*r + 1 px``.
      - Free ledger-tip lock: zero halo extension ``> 1 px`` horizontally past free
        horizontal ledger-line tips (derived from ``ledger_mask`` when provided).
      - Halo density capped at ``0.70 * local_max(D_0)``.
      - ``erased_micro_components == 0`` via micro-component & foreground-core OD floors.
    """
    cfg = config if config is not None else RibbonDuctusConfig()
    d0 = np.clip(np.asarray(d_0, dtype=np.float32), np.float32(0.0), np.float32(cfg.max_od))
    dc = np.clip(np.asarray(d_cand, dtype=np.float32), np.float32(0.0), np.float32(cfg.max_od))
    if d0.shape != dc.shape:
        raise ValueError(f"Shape mismatch: D_0={d0.shape}, D_cand={dc.shape}")

    eps = np.float32(cfg.d_support_eps)
    fg = d0 > eps
    if not np.any(fg):
        return np.zeros_like(d0, dtype=np.float32)

    r = compute_ribbon_radius_px(sp)
    omega = (
        np.asarray(ribbon_mask, dtype=bool)
        if ribbon_mask is not None
        else binary_dilate_disk_np(fg, r)
    )
    eff_micro = np.asarray(micro_mask, dtype=bool) & fg
    fg_core = fg & (~eff_micro)
    eff_gap = (
        np.asarray(gap_guard, dtype=bool)
        if gap_guard is not None
        else compute_inter_beam_gap_guard_np(fg)
    )
    aperture_lock = compute_counter_aperture_lock_np(fg, sp)
    non_bridge_lock = compute_non_bridging_lock_np(fg, omega, r)
    ledger_tip_lock = compute_ledger_tip_lock_np(fg, ledger_mask, r)
    blocked_halo = eff_gap | aperture_lock | non_bridge_lock | ledger_tip_lock

    # 1. Hard Support Lock: strictly zero outside Omega_ribbon.
    d_out = np.where(omega, dc, np.float32(0.0))

    # 2. Algebraic halo locks: gap guard, counter-aperture, 2D non-bridging, ledger tips.
    d_out = np.where((~fg) & blocked_halo, np.float32(0.0), d_out)

    # 3. Halo density cap: prevent spurious high-contrast specks inside the r-px halo.
    halo = omega & (~fg) & (~blocked_halo)
    if np.any(halo):
        local_max = _max_filter_disk_np(d0, max(1, r))
        d_out = np.where(halo, np.minimum(d_out, np.float32(0.70) * local_max), d_out)

    # 4. Foreground core and micro-component optical-density floors.
    if np.any(fg_core):
        core_floor = np.float32(cfg.fg_core_floor_ratio) * d0
        d_out = np.where(fg_core, np.maximum(d_out, core_floor), d_out)
    if np.any(eff_micro):
        micro_floor = np.maximum(
            np.float32(cfg.micro_floor_ratio) * d0,
            np.minimum(d0, np.float32(0.25)),
        )
        d_out = np.where(eff_micro, np.maximum(d_out, micro_floor), d_out)

    return np.clip(d_out, np.float32(0.0), np.float32(cfg.max_od)).astype(np.float32)


def apply_ribbon_ductus_modulator(
    d_0: np.ndarray,
    micro_mask: np.ndarray | None,
    ctx: PreCompositeInkContext,
    config: RibbonDuctusConfig | None = None,
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Procedural topology-locked pre-composite ribbon ductus & capillary modulator."""
    cfg = config if config is not None else RibbonDuctusConfig(strength=float(ctx.strength))
    eff_strength = float(np.clip(ctx.strength if config is None else cfg.strength, 0.0, 1.0))
    d0 = np.clip(np.asarray(d_0, dtype=np.float32), np.float32(0.0), np.float32(cfg.max_od))
    h, w = d0.shape
    eps = np.float32(cfg.d_support_eps)
    fg = d0 > eps
    eff_micro = detect_micro_components_np(d0, ctx.sp, micro_mask, d_support_eps=cfg.d_support_eps)

    if eff_strength <= 1e-6 or not np.any(fg):
        if return_diagnostics:
            return d0.copy(), {
                "active": False,
                "ribbon_radius_px": int(ctx.ribbon_radius_px),
                "max_ux_px": 0.0,
                "max_uy_px": 0.0,
                "max_uy_micro_px": 0.0,
                "min_det_j": 1.0,
                "bg_spurious_blobs": 0,
                "erased_micro_components": 0,
            }
        return d0.copy()

    rng = np.random.default_rng((int(ctx.seed) ^ 0x52494242) & 0x7FFFFFFF)
    r = compute_ribbon_radius_px(ctx.sp)
    omega = ctx.ribbon_mask if ctx.ribbon_mask.shape == d0.shape else binary_dilate_disk_np(fg, r)
    gap_guard = compute_inter_beam_gap_guard_np(fg)
    staff_thin = _detect_thin_horizontal_staff_pixels(fg)

    # 1. Homeomorphic micro-ductus warp.
    amp_px = eff_strength * min(0.15, float(np.clip(cfg.warp_amp_sp, 0.0, 0.15))) * float(ctx.sp)
    ux, uy = compute_homeomorphic_displacement(h, w, ctx.sp, rng, amp_px, eff_micro, staff_thin)
    gy, gx = np.indices((h, w), dtype=np.float32)
    d_work = _sample_bilinear_2d(d0, gy - uy, gx - ux)
    d_work = np.where(omega, d_work, np.float32(0.0))

    # Smooth micro weighting so twin-rail/starvation spare micro-components.
    w_micro = np.clip(
        _separable_blur_1d(
            _separable_blur_1d(eff_micro.astype(np.float32), np.array([0.25, 0.5, 0.25], dtype=np.float32), 0),
            np.array([0.25, 0.5, 0.25], dtype=np.float32),
            1,
        )
        * np.float32(1.5),
        np.float32(0.0),
        np.float32(1.0),
    )

    # 2. Twin-rail nib-split pooling (edge rails boosted, thick interior gently thinned).
    twin_s = eff_strength * float(np.clip(cfg.twin_rail_strength, 0.0, 1.0))
    if twin_s > 1e-5:
        d_pad = np.pad(d_work, 1, mode="reflect")
        gx_s = (
            (d_pad[0:h, 2 : w + 2] + 2.0 * d_pad[1 : h + 1, 2 : w + 2] + d_pad[2 : h + 2, 2 : w + 2])
            - (d_pad[0:h, 0:w] + 2.0 * d_pad[1 : h + 1, 0:w] + d_pad[2 : h + 2, 0:w])
        ) * np.float32(0.25)
        gy_s = (
            (d_pad[2 : h + 2, 0:w] + 2.0 * d_pad[2 : h + 2, 1 : w + 1] + d_pad[2 : h + 2, 2 : w + 2])
            - (d_pad[0:h, 0:w] + 2.0 * d_pad[0:h, 1 : w + 1] + d_pad[0:h, 2 : w + 2])
        ) * np.float32(0.25)
        grad_mag = np.sqrt(gx_s * gx_s + gy_s * gy_s + np.float32(1e-8))
        rail = np.clip(grad_mag / np.maximum(np.float32(0.35), np.float32(0.65) * d_work), 0.0, 1.0)
        # Smooth low-freq pressure wave along page.
        p_grid = rng.uniform(0.65, 1.25, size=(max(2, h // 24 + 1), max(2, w // 24 + 1))).astype(np.float32)
        pressure_wave = _bilinear_upsample_2d(p_grid, h, w)
        # Interior mask: high density surrounded by high density (non-micro).
        d_avg3 = _box_sum_np(d_work, 1) / np.float32(9.0)
        interior = np.clip((d_avg3 - np.float32(0.35)) / np.float32(0.65), 0.0, 1.0) * (1.0 - rail)
        twin_mult = (
            np.float32(1.0)
            + np.float32(0.32 * twin_s) * rail * pressure_wave * (np.float32(1.0) - np.float32(0.5) * w_micro)
            - np.float32(0.14 * twin_s) * interior * (np.float32(1.0) - w_micro)
        )
        d_work = d_work * np.clip(twin_mult, np.float32(0.5), np.float32(1.6))

    # 3. Curvature-coupled dry-brush ink starvation (spares micro-components).
    starv_s = eff_strength * float(np.clip(cfg.starvation_strength, 0.0, 1.0))
    if starv_s > 1e-5:
        k_b = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        d_sm = _separable_blur_1d(_separable_blur_1d(d_work, k_b, 0), k_b, 1)
        dp = np.pad(d_sm, 1, mode="reflect")
        lap = np.abs(dp[0:h, 1 : w + 1] + dp[2 : h + 2, 1 : w + 1] + dp[1 : h + 1, 0:w] + dp[1 : h + 1, 2 : w + 2] - np.float32(4.0) * d_sm)
        curv_proxy = np.clip(lap / np.float32(0.65), 0.0, 1.0)
        # Anisotropic fibrous tooth field.
        fib_raw = rng.uniform(0.0, 1.0, size=(max(2, h // 2 + 1), max(2, w // 4 + 1))).astype(np.float32)
        fib_raw = _separable_blur_1d(fib_raw, np.array([0.20, 0.60, 0.20], dtype=np.float32), 1)
        fiber = _bilinear_upsample_2d(fib_raw, h, w)
        starv_field = curv_proxy * (np.float32(0.35) + np.float32(0.65) * fiber)
        att = np.float32(1.0) - np.float32(0.38 * starv_s) * starv_field * (np.float32(1.0) - w_micro)
        d_work = d_work * np.clip(att, np.float32(cfg.fg_core_floor_ratio), np.float32(1.0))

    # 4. Anisotropic capillary edge feathering (scaled down on dense 20+ staff sp <= 9.0).
    cap_s = eff_strength * float(np.clip(cfg.capillary_feather_strength, 0.0, 1.0))
    if float(ctx.sp) <= 9.0:
        cap_s *= 0.55
    if cap_s > 1e-5 and r >= 1:
        kx = np.array([0.22, 0.56, 0.22], dtype=np.float32)
        ky = np.array([0.10, 0.80, 0.10], dtype=np.float32)
        wick = _separable_blur_1d(_separable_blur_1d(d_work, kx, 1), ky, 0)
        wf_raw = rng.uniform(0.35, 1.0, size=(max(2, h // 2 + 1), max(2, w // 3 + 1))).astype(np.float32)
        wick_fib = _bilinear_upsample_2d(wf_raw, h, w)
        # Apply feathering outward gently without darkening gap_guard pixels.
        halo_add = np.maximum(wick - d_work, np.float32(0.0)) * np.float32(0.55 * cap_s) * wick_fib
        halo_add = np.where(gap_guard, np.float32(0.0), halo_add)
        d_work = d_work + halo_add

    # 5. Final exact algebraic topology lock.
    d_out = enforce_ribbon_topology_lock(
        d0,
        d_work,
        eff_micro,
        ctx.sp,
        cfg,
        ribbon_mask=omega,
        gap_guard=gap_guard,
        ledger_mask=ctx.ledger_mask,
    )

    if not return_diagnostics:
        return d_out

    dux_dy, dux_dx = np.gradient(ux)
    duy_dy, duy_dx = np.gradient(uy)
    det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    bg_out = (d_out > eps) & (~omega)
    _, n_bg_blobs = label_connected_components_np(bg_out)
    erased_micro = int(np.sum(eff_micro & (d_out <= eps)))
    return d_out, {
        "active": True,
        "ribbon_radius_px": int(r),
        "max_ux_px": float(np.max(np.abs(ux))),
        "max_uy_px": float(np.max(np.abs(uy))),
        "max_uy_micro_px": float(np.max(np.abs(uy[eff_micro]))) if np.any(eff_micro) else 0.0,
        "min_det_j": float(np.min(det_j)),
        "bg_spurious_blobs": int(n_bg_blobs),
        "erased_micro_components": int(erased_micro),
    }


def recomposite_beer_lambert(
    paper_rgb: np.ndarray,
    d_ink: np.ndarray,
    spectral_profile: np.ndarray,
) -> np.ndarray:
    """Re-composite ink optical density onto paper via ``I = paper * exp(-D * A_spec)``."""
    p = np.clip(np.asarray(paper_rgb, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    d = np.maximum(np.asarray(d_ink, dtype=np.float32), np.float32(0.0))
    a = np.maximum(np.asarray(spectral_profile, dtype=np.float32), np.float32(0.0))
    if a.ndim == 1:
        a = a.reshape(1, 1, 3)
    return np.clip(p * np.exp(-d[..., None] * a), np.float32(0.0), np.float32(1.0)).astype(np.float32)


def separate_beer_lambert_manuscript(
    rgb_or_pil: np.ndarray | Image.Image,
    *,
    sp: float = 12.0,
    paper_window_px: int | None = None,
    min_paper_val: float = 0.08,
    noise_floor: float = 0.015,
) -> dict[str, np.ndarray]:
    """Fast Beer-Lambert separator ``(I_rgb) -> (I_paper_est, D_ink_est, A_spec_est)``.

    Designed for ``iter49`` ``RibbonFlow-S2R`` preprocessing on real archival manuscripts.
    Uses a downsampled bright-envelope MaxFilter + smooth Gaussian blur + bilinear
    upsample so large paper illumination gradients are recovered without erasing ink.
    Pure ``numpy`` + ``pillow``.
    """
    if isinstance(rgb_or_pil, Image.Image):
        img = np.asarray(rgb_or_pil.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    else:
        img = np.asarray(rgb_or_pil, dtype=np.float32)
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        elif img.shape[2] > 3:
            img = img[:, :, :3]
        if float(np.max(img)) > 1.5:
            img = img / np.float32(255.0)
    img = np.clip(img, np.float32(0.0), np.float32(1.0))
    h, w, _ = img.shape

    win = int(paper_window_px) if paper_window_px is not None else max(21, round(3.5 * max(4.0, float(sp))))
    # Downsample by ds so MaxFilter stays fast on 24MP scans.
    ds = max(1, min(8, win // 11))
    sh = max(4, (h + ds - 1) // ds)
    sw = max(4, (w + ds - 1) // ds)
    k_small = max(3, round(win / float(ds)) | 1)
    if k_small % 2 == 0:
        k_small += 1

    u8_rgb = np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    pil_small = Image.fromarray(u8_rgb, mode="RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    ch_est = []
    for c in range(3):
        ch_pil = pil_small.getchannel(c).filter(ImageFilter.MaxFilter(size=k_small))
        # Clamp extreme bright dust spikes by gently smoothing before upsampling.
        ch_pil = ch_pil.filter(ImageFilter.GaussianBlur(radius=max(1.5, k_small * 0.35)))
        ch_up = ch_pil.resize((w, h), Image.Resampling.BILINEAR)
        ch_est.append(np.asarray(ch_up, dtype=np.float32) / np.float32(255.0))
    paper_est = np.stack(ch_est, axis=2)
    # Never let bright estimate exceed image by less than noise unless clamped cleanly.
    paper_est = np.clip(np.maximum(paper_est, np.float32(min_paper_val)), np.float32(min_paper_val), np.float32(1.0))

    trans = np.clip(img / paper_est, np.float32(1e-4), np.float32(1.0))
    d_rgb = -np.log(trans)
    d_ink = d_rgb.mean(axis=2)
    # Suppress tiny paper-grain residuals below noise_floor (keep true dark specks).
    if noise_floor > 0.0:
        d_ink = np.where(d_ink > np.float32(noise_floor), d_ink, np.float32(0.0))

    safe_d = np.maximum(d_ink, np.float32(1e-6))
    a_spec = np.where(
        d_ink[..., None] > np.float32(0.0),
        np.clip(d_rgb / safe_d[..., None], np.float32(0.05), np.float32(3.0)),
        np.float32(1.0),
    )
    return {
        "paper_rgb": paper_est.astype(np.float32),
        "D_ink": d_ink.astype(np.float32),
        "spectral_profile": a_spec.astype(np.float32),
        "transmittance": trans.astype(np.float32),
    }
