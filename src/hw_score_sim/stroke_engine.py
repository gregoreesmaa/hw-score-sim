"""Core vector-stroke calligraphy, nib physics, and organic ink rasterizer.

Pure-Python + NumPy + Pillow implementation for realistic handwritten music
strokes (broad-nib quill, fountain pen, ballpoint, graphite pencil, felt-tip).
Every stroke has unique smooth bow, micro-tremor, nib-angle width modulation,
pressure taper/pooling, dry-brush dropout, paper-tooth grain, and ink variation.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import math
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from . import _substrate_cal


RGBLike = Union[np.ndarray, Sequence[float]]
MAX_POLYLINE_PTS: int = 8192


def _normalize_rgb(rgb: RGBLike) -> np.ndarray:
    """Convert an RGB sequence/array (0..1 or 0..255) to float32 in [0, 1]."""
    arr = np.asarray(rgb, dtype=np.float32).reshape(3)
    if float(np.max(arr)) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _get_nib_angle_rad(style: dict) -> float:
    """Resolve nib angle in radians from style dict."""
    if "nib_angle_deg" in style:
        return math.radians(float(style["nib_angle_deg"]))
    if "nib_angle" in style:
        val = float(style["nib_angle"])
        # Heuristic: values outside [-2*pi, 2*pi] are degrees.
        if abs(val) > 2.0 * math.pi + 1e-6:
            return math.radians(val)
        return val
    return math.radians(35.0)


def _get_min_ratio(style: dict) -> float:
    for key in ("nib_min_ratio", "min_width_ratio", "min_ratio"):
        if key in style:
            return float(np.clip(style[key], 0.05, 1.0))
    return 0.35


def _infer_implement(style: dict) -> str:
    """Infer writing implement ('quill', 'pencil', 'ballpoint', 'marker', 'stylus') from style metadata/physics."""
    explicit = str(style.get("implement", style.get("pen_type", ""))).strip().lower()
    name = str(style.get("name", "")).strip().lower()
    desc = str(style.get("description", "")).strip().lower()
    blob = f"{explicit} {name} {desc}"
    if style.get("is_tablet_stylus") or "stylus" in blob or "tablet" in blob:
        return "stylus"
    if "ballpoint" in blob or "biro" in blob or "bic" in blob:
        return "ballpoint"
    if "pencil" in blob or "graphite" in blob or "charcoal" in blob or "hb" in explicit or "2b" in explicit:
        return "pencil"
    if "marker" in blob or "felt" in blob or "sharpie" in blob or "fineliner" in blob or "realbook" in blob:
        return "marker"
    if "quill" in blob or "fountain" in blob or "dip" in blob or "iron_gall" in blob or "iron-gall" in blob:
        return "quill"
    grain = float(style.get("grain_strength", 0.10))
    pool = float(style.get("ink_pooling", style.get("ink_pool", 0.25)))
    if grain >= 0.35 and pool <= 0.05:
        return "pencil"
    if _get_min_ratio(style) >= 0.85:
        return "marker"
    return "quill"


def _resolve_upstroke_thin(style: dict, implement: str, min_ratio: float) -> float:
    """Resolve directional upstroke thinning factor from explicit style or writing implement."""
    if "upstroke_thin" in style:
        return float(np.clip(style["upstroke_thin"], 0.0, 0.55))
    contrast = float(np.clip(1.0 - min_ratio, 0.0, 1.0))
    if implement == "quill":
        return 0.15 + 0.17 * contrast  # 0.15..0.32
    if implement == "pencil":
        return 0.08 + 0.07 * contrast  # 0.08..0.15
    if implement == "stylus":
        # Clean digital stylus: subtle pressure-tapered response without quill broad-nib drag
        return 0.04 + 0.06 * contrast  # 0.04..0.10
    # marker / felt-tip / ballpoint
    return 0.0


def _generate_paper_tooth(rng: np.random.Generator, tile_size: int = 256) -> np.ndarray:
    """Generate a seamless tileable anisotropic laid-paper tooth texture in [0, 1]."""
    # Combine coarse rag (64x64), horizontally-elongated laid fibers (128x32), and fine tooth.
    coarse_n = tile_size // 4
    coarse = rng.random((coarse_n, coarse_n), dtype=np.float32)
    xs = np.linspace(0, coarse_n, tile_size, endpoint=False, dtype=np.float32)
    x0 = np.floor(xs).astype(np.int32) % coarse_n
    x1 = (x0 + 1) % coarse_n
    fx = xs - np.floor(xs)
    c_horiz = coarse[:, x0] * (1.0 - fx[None, :]) + coarse[:, x1] * fx[None, :]
    c_full = c_horiz[x0, :] * (1.0 - fx[:, None]) + c_horiz[x1, :] * fx[:, None]

    # Horizontally-elongated laid rag fibers (smooth along x, higher-freq across y)
    aniso_h = max(8, tile_size // 2)
    aniso_w = max(8, tile_size // 8)
    aniso_grid = rng.random((aniso_h, aniso_w), dtype=np.float32)
    ay = np.linspace(0, aniso_h, tile_size, endpoint=False, dtype=np.float32)
    ax = np.linspace(0, aniso_w, tile_size, endpoint=False, dtype=np.float32)
    ay0 = np.floor(ay).astype(np.int32) % aniso_h
    ay1 = (ay0 + 1) % aniso_h
    fay = ay - np.floor(ay)
    ax0 = np.floor(ax).astype(np.int32) % aniso_w
    ax1 = (ax0 + 1) % aniso_w
    fax = ax - np.floor(ax)
    a_horiz = aniso_grid[:, ax0] * (1.0 - fax[None, :]) + aniso_grid[:, ax1] * fax[None, :]
    a_full = a_horiz[ay0, :] * (1.0 - fay[:, None]) + a_horiz[ay1, :] * fay[:, None]

    fine = rng.random((tile_size, tile_size), dtype=np.float32)
    tooth = 0.42 * c_full + 0.46 * a_full + 0.12 * fine
    return np.clip(tooth, 0.0, 1.0).astype(np.float32)


def _generate_capillary_pool_tile(rng: np.random.Generator, tile_size: int = 256) -> np.ndarray:
    """Generate a seamless tileable smooth 8-14 px quill-ink concentration field in [-1, 1].

    Captures wet iron-gall / quill ink concentration variation inside noteheads, beams, and
    stems at smooth 8-14 px spatial wavelengths (with subtle 4 px capillary texture) that
    pass cleanly through the optical scanner PSF without injecting high-frequency pixel noise.
    """
    def _upsample_tile(grid_n: int) -> np.ndarray:
        grid = rng.standard_normal((grid_n, grid_n)).astype(np.float32)
        coords = np.linspace(0.0, float(grid_n), tile_size, endpoint=False, dtype=np.float32)
        c0 = np.floor(coords).astype(np.int32) % grid_n
        c1 = (c0 + 1) % grid_n
        fc = coords - np.floor(coords)
        h_interp = grid[:, c0] * (np.float32(1.0) - fc[None, :]) + grid[:, c1] * fc[None, :]
        return h_interp[c0, :] * (np.float32(1.0) - fc[:, None]) + h_interp[c1, :] * fc[:, None]

    s4 = _upsample_tile(max(24, tile_size // 4))   # ~4.0 px fine capillary drying (~2 px at 1024px)
    s6 = _upsample_tile(max(20, tile_size // 6))   # ~6.0 px mid-fine capillary pooling (~3 px at 1024px)
    s8 = _upsample_tile(max(16, tile_size // 8))   # ~8.0 px smooth quill-ink pooling (~4 px at 1024px)
    s12 = _upsample_tile(max(10, tile_size // 12)) # ~12.0 px medium quill-load wave
    field = (
        np.float32(0.28) * s4
        + np.float32(0.32) * s6
        + np.float32(0.26) * s8
        + np.float32(0.14) * s12
    )
    field -= np.float32(field.mean())
    std = float(field.std())
    if std > 1e-6:
        field *= np.float32(0.84 / std)
    return np.clip(field, np.float32(-1.0), np.float32(1.0)).astype(np.float32)


def _build_non_periodic_tiled_field(
    pool: np.ndarray,
    height: int,
    width: int,
    tile_size: int,
    rng: np.random.Generator,
    overlap: int = 16,
) -> np.ndarray:
    """Tile a 2D texture pool over (height, width) with random offsets, orientation-preserving flips,
    and raised-cosine overlap feathering — eliminating 256-px periodic autocorrelation peaks and seams.
    """
    pool_h, pool_w = pool.shape
    eff_tile = min(tile_size, pool_h, pool_w)
    ov = min(overlap, max(0, eff_tile // 4))
    stride = max(1, eff_tile - ov)

    acc = np.zeros((height, width), dtype=np.float32)
    wsum = np.zeros((height, width), dtype=np.float32)

    if ov > 0:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, ov + 2, dtype=np.float32)[1:-1]))).astype(np.float32)
    else:
        ramp = np.empty(0, dtype=np.float32)

    for y0 in range(0, height, stride):
        y1 = min(height, y0 + eff_tile)
        ph = y1 - y0
        wy = np.ones(ph, dtype=np.float32)
        if ov > 0:
            if y0 > 0:
                n_top = min(ov, ph)
                wy[:n_top] = ramp[:n_top]
            if y1 < height:
                n_bot = min(ov, ph)
                wy[ph - n_bot :] *= ramp[:n_bot][::-1]

        max_oy = max(0, pool_h - ph)
        for x0 in range(0, width, stride):
            x1 = min(width, x0 + eff_tile)
            pw = x1 - x0
            wx = np.ones(pw, dtype=np.float32)
            if ov > 0:
                if x0 > 0:
                    n_left = min(ov, pw)
                    wx[:n_left] = ramp[:n_left]
                if x1 < width:
                    n_right = min(ov, pw)
                    wx[pw - n_right :] *= ramp[:n_right][::-1]

            oy = int(rng.integers(0, max_oy + 1)) if max_oy > 0 else 0
            max_ox = max(0, pool_w - pw)
            ox = int(rng.integers(0, max_ox + 1)) if max_ox > 0 else 0
            patch = pool[oy : oy + ph, ox : ox + pw]
            flip_code = int(rng.integers(0, 4))
            if flip_code == 1:
                patch = patch[:, ::-1]
            elif flip_code == 2:
                patch = patch[::-1, :]
            elif flip_code == 3:
                patch = patch[::-1, ::-1]

            w2d = wy[:, None] * wx[None, :]
            acc[y0:y1, x0:x1] += patch * w2d
            wsum[y0:y1, x0:x1] += w2d

    return np.ascontiguousarray(acc / np.maximum(wsum, np.float32(1e-6)))


class StrokeCanvas:
    """Float32 RGB canvas (0..1) with coherent paper-tooth texture and ink blending."""

    def __init__(
        self,
        width: int,
        height: int,
        bg_rgb: RGBLike,
        rng: Optional[np.random.Generator] = None,
        init_buf: Optional[np.ndarray] = None,
        non_periodic_tile: bool = False,
        pre_composite_ink_field: bool = False,
        track_micro_mask: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.bg_rgb = _normalize_rgb(bg_rgb)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.non_periodic_tile = bool(non_periodic_tile)
        self._deferred_paper_buf: Optional[np.ndarray] = None
        if pre_composite_ink_field:
            if (
                init_buf is not None
                and isinstance(init_buf, np.ndarray)
                and init_buf.shape == (self.height, self.width, 3)
                and init_buf.dtype == np.float32
            ):
                self._deferred_paper_buf = init_buf
            else:
                paper = np.empty((self.height, self.width, 3), dtype=np.float32)
                paper[:, :, 0] = self.bg_rgb[0]
                paper[:, :, 1] = self.bg_rgb[1]
                paper[:, :, 2] = self.bg_rgb[2]
                self._deferred_paper_buf = paper
            # Unit transmittance canvas (T_0 = 1.0 -> D_0 = 0.0) before Beer-Lambert multiply.
            self.buf = np.ones((self.height, self.width, 3), dtype=np.float32)
        elif (
            init_buf is not None
            and isinstance(init_buf, np.ndarray)
            and init_buf.shape == (self.height, self.width, 3)
            and init_buf.dtype == np.float32
        ):
            self.buf = init_buf
        else:
            self.buf = np.empty((self.height, self.width, 3), dtype=np.float32)
            self.buf[:, :, 0] = self.bg_rgb[0]
            self.buf[:, :, 1] = self.bg_rgb[1]
            self.buf[:, :, 2] = self.bg_rgb[2]
        self.micro_mask: Optional[np.ndarray] = (
            np.zeros((self.height, self.width), dtype=bool)
            if (pre_composite_ink_field or track_micro_mask)
            else None
        )
        self._micro_tag_depth: int = 0
        self.ledger_mask: Optional[np.ndarray] = (
            np.zeros((self.height, self.width), dtype=bool)
            if (pre_composite_ink_field or track_micro_mask)
            else None
        )
        self._ledger_tag_depth: int = 0
        self.staff_thin_mask: Optional[np.ndarray] = (
            np.zeros((self.height, self.width), dtype=bool)
            if (pre_composite_ink_field or track_micro_mask)
            else None
        )
        self._staff_thin_tag_depth: int = 0
        # Group 1D: exact pre-substrate binary ink occupancy (opt-in via enable_ink_occupancy()).
        self.ink_occupancy_mask: Optional[np.ndarray] = None
        self._occupancy_suspend_depth: int = 0
        self._tooth_tile: Optional[np.ndarray] = None
        self._tooth_full: Optional[np.ndarray] = None
        self._pool_tile: Optional[np.ndarray] = None
        self._pool_full: Optional[np.ndarray] = None
        self._stroke_count: int = 0
        # Pure-read salt from initial RNG state (zero draws consumed) so pooling
        # patterns vary across pages of identical dimensions while staying deterministic.
        try:
            _state_digest = hashlib.blake2b(
                repr(self.rng.bit_generator.state).encode("utf-8"), digest_size=4
            ).digest()
            self._pool_instance_salt: int = int.from_bytes(_state_digest, "little") & 0x7FFFFFFF
        except Exception:
            self._pool_instance_salt = 0
        self._impl_cache_key: Optional[Tuple[int, object, object, object, bool]] = None
        self._impl_cache_val: str = "quill"

    def enable_ink_occupancy(self) -> None:
        """Start recording the exact binary ink support (``y_ink in {0, 1}``).

        A pixel is set when any ink/staff/text patch deposited with strictly positive
        alpha touched it (support of the deposited alpha, no threshold). Paper-baked
        layers (pre-ruled frame, spatter, wear) never call ``composite_*`` and so stay 0;
        wear/stain layers are excluded via :meth:`occupancy_suspended`.
        """
        if self.ink_occupancy_mask is None:
            self.ink_occupancy_mask = np.zeros((self.height, self.width), dtype=bool)

    @contextmanager
    def occupancy_suspended(self) -> Iterator[None]:
        """Do not record deposits made inside this scope (stains, highlighter, wear)."""
        self._occupancy_suspend_depth += 1
        try:
            yield
        finally:
            self._occupancy_suspend_depth -= 1

    def _record_occupancy(self, x0: int, y0: int, x1: int, y1: int, a_clip: np.ndarray) -> None:
        if self.ink_occupancy_mask is not None and self._occupancy_suspend_depth == 0:
            self.ink_occupancy_mask[y0:y1, x0:x1] |= a_clip > np.float32(0.0)

    def resolve_implement(self, style: dict) -> str:
        """Return cached writing implement for ``style`` to avoid per-stroke string scanning."""
        key = (
            id(style),
            style.get("implement"),
            style.get("pen_type"),
            style.get("name"),
            bool(style.get("is_tablet_stylus", False)),
        )
        if self._impl_cache_key != key:
            self._impl_cache_val = _infer_implement(style)
            self._impl_cache_key = key
        return self._impl_cache_val

    def advance_ink_dip(self, style: dict) -> tuple[float, float]:
        """Advance stateful quill/dip-nib ink depletion sawtooth cycle.

        Returns ``(opacity_mult, extra_dropout)``. When ``ink_dip_period`` is
        ``0`` (default), returns ``(1.0, 0.0)`` with zero effect.
        """
        period = int(round(float(style.get("ink_dip_period", 0))))
        if period <= 0:
            return 1.0, 0.0
        pos = self._stroke_count % period
        self._stroke_count += 1
        frac = pos / float(max(period - 1, 1))
        # Smooth C1 fresh-dip surge -> gradual depletion -> re-dip reload
        if frac < 0.15:
            u = frac / 0.15
            opacity_mult = 1.08 - 0.08 * (u * u * (3.0 - 2.0 * u))
        else:
            u = (frac - 0.15) / 0.85
            opacity_mult = 1.0 - 0.34 * (u * u * (3.0 - 2.0 * u))
        if frac <= 0.35:
            extra_dropout = 0.0
        else:
            v = (frac - 0.35) / 0.65
            extra_dropout = 0.22 * (v * v * (3.0 - 2.0 * v))
        return float(opacity_mult), float(extra_dropout)

    def get_tooth_patch(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Return paper-tooth texture values in [0, 1] for [y0:y1, x0:x1]."""
        if self._tooth_full is None:
            if self.non_periodic_tile:
                if self._tooth_tile is None:
                    self._tooth_tile = _generate_paper_tooth(self.rng, tile_size=384)
                self._tooth_full = _build_non_periodic_tiled_field(
                    self._tooth_tile, self.height, self.width, tile_size=256, rng=self.rng
                )
            else:
                # Default False preserves v0.10.19 determinism golden hashes; set non_periodic_tile=True for v0.11+.
                if self._tooth_tile is None:
                    self._tooth_tile = _generate_paper_tooth(self.rng, tile_size=256)
                tile = self._tooth_tile
                th, tw = tile.shape
                reps_y = (self.height + th - 1) // th
                reps_x = (self.width + tw - 1) // tw
                self._tooth_full = np.ascontiguousarray(
                    np.tile(tile, (reps_y, reps_x))[: self.height, : self.width]
                )
        return self._tooth_full[y0:y1, x0:x1]

    def get_pooling_patch(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Return multi-scale 2-4 px capillary ink-pooling values in [-1, 1] for [y0:y1, x0:x1]."""
        if self._pool_full is None:
            bg_tag = int(round(float(self.bg_rgb.sum()) * 10000.0))
            seed_val = (
                self.width * 73856093
                ^ self.height * 19349663
                ^ bg_tag
                ^ self._pool_instance_salt
                ^ 0x5F3759DF
            ) & 0x7FFFFFFF
            if self.non_periodic_tile:
                child_rng = np.random.default_rng(seed_val)
                if self._pool_tile is None:
                    self._pool_tile = _generate_capillary_pool_tile(child_rng, tile_size=384)
                self._pool_full = _build_non_periodic_tiled_field(
                    self._pool_tile, self.height, self.width, tile_size=256, rng=child_rng
                )
            else:
                if self._pool_tile is None:
                    self._pool_tile = _generate_capillary_pool_tile(np.random.default_rng(seed_val), tile_size=256)
                tile = self._pool_tile
                th, tw = tile.shape
                reps_y = (self.height + th - 1) // th
                reps_x = (self.width + tw - 1) // tw
                self._pool_full = np.ascontiguousarray(
                    np.tile(tile, (reps_y, reps_x))[: self.height, : self.width]
                )
        return self._pool_full[y0:y1, x0:x1]

    def _use_over_blend(self, ink_rgb: np.ndarray) -> bool:
        """Use Porter-Duff over-blend for light-on-dark (tablet dark mode) or opaque whiteout."""
        ink_mean = float(ink_rgb.mean())
        bg_mean = float(self.bg_rgb.mean())
        if ink_mean > bg_mean + 0.12:
            return True
        if ink_mean >= 0.82 and bg_mean >= 0.50:
            return True
        return False

    @contextmanager
    def micro_component_scope(self) -> Iterator[None]:
        """Mark ink deposited within this scope into ``self.micro_mask``."""
        self._micro_tag_depth += 1
        try:
            yield
        finally:
            self._micro_tag_depth -= 1

    @contextmanager
    def ledger_scope(self) -> Iterator[None]:
        """Mark ink deposited within this scope into ``self.ledger_mask``."""
        self._ledger_tag_depth += 1
        try:
            yield
        finally:
            self._ledger_tag_depth -= 1

    @contextmanager
    def staff_thin_scope(self) -> Iterator[None]:
        """Mark ink deposited within this scope into ``self.staff_thin_mask``."""
        self._staff_thin_tag_depth += 1
        try:
            yield
        finally:
            self._staff_thin_tag_depth -= 1

    def extract_pre_composite_ink_field(
        self,
        *,
        sp: float = 12.0,
        d_support_eps: float = 1e-4,
    ) -> Dict[str, Any]:
        """Extract separated ``(D_0, D_rgb, spectral_profile, micro_mask, ribbon_mask, ledger_mask, staff_thin_mask)``."""
        from . import ribbon_ductus as rd

        t_rgb = np.clip(self.buf, np.float32(1e-4), np.float32(1.0))
        d_rgb = -np.log(t_rgb)
        d_0 = d_rgb.mean(axis=2)
        fg = d_0 > np.float32(d_support_eps)
        r = rd.compute_ribbon_radius_px(sp)
        omega = rd.binary_dilate_disk_np(fg, r)
        spec_prof = rd.propagate_spectral_profile_in_ribbon(
            d_rgb, d_0, omega, r, d_support_eps=d_support_eps
        )
        eff_micro = rd.detect_micro_components_np(
            d_0, sp, self.micro_mask, d_support_eps=d_support_eps
        )
        eff_ledger: Optional[np.ndarray] = None
        if self.ledger_mask is not None:
            led_fg = self.ledger_mask & fg
            if np.any(led_fg):
                eff_ledger = led_fg
        eff_staff_thin: Optional[np.ndarray] = None
        if self.staff_thin_mask is not None:
            st_fg = self.staff_thin_mask & fg
            if np.any(st_fg):
                eff_staff_thin = st_fg
        return {
            "D_0": d_0.astype(np.float32),
            "D_rgb": d_rgb.astype(np.float32),
            "spectral_profile": spec_prof.astype(np.float32),
            "micro_mask": eff_micro,
            "ribbon_mask": omega,
            "ribbon_radius_px": np.array(r, dtype=np.int32),
            "ledger_mask": eff_ledger,
            "staff_thin_mask": eff_staff_thin,
        }

    def finalize_pre_composite(
        self,
        modulator: Optional[Callable[..., np.ndarray]] = None,
        *,
        sp: float = 12.0,
        seed: int = 42,
        style: Optional[Dict[str, Any]] = None,
        ribbon_config: Optional[Any] = None,
        enforce_lock: bool = True,
    ) -> Dict[str, Any]:
        """Run optional pre-composite modulator on ``D_0`` and Beer-Lambert multiply onto paper."""
        if self._deferred_paper_buf is None:
            return {"active": False, "reason": "not_pre_composite"}

        from . import ribbon_ductus as rd

        st = style if style is not None else {}
        cfg = (
            ribbon_config
            if ribbon_config is not None
            else rd.RibbonDuctusConfig(
                strength=float(np.clip(st.get("ribbon_ductus_strength", 0.0) or 0.0, 0.0, 1.0)),
                warp_amp_sp=float(np.clip(st.get("ribbon_warp_amp_sp", 0.11) or 0.11, 0.0, 0.15)),
                twin_rail_strength=float(np.clip(st.get("ribbon_twin_rail", 0.35) or 0.35, 0.0, 1.0)),
                starvation_strength=float(np.clip(st.get("ribbon_starvation", 0.28) or 0.28, 0.0, 1.0)),
                capillary_feather_strength=float(
                    np.clip(st.get("ribbon_capillary_feather", 0.30) or 0.30, 0.0, 1.0)
                ),
            )
        )
        field = self.extract_pre_composite_ink_field(sp=sp, d_support_eps=cfg.d_support_eps)
        d_0 = field["D_0"]
        eff_micro = field["micro_mask"]
        omega = field["ribbon_mask"]
        spec_prof = field["spectral_profile"]
        r = int(field["ribbon_radius_px"])
        ledger_mask = field["ledger_mask"]
        staff_thin_mask = field["staff_thin_mask"]
        ledger_px = int(np.sum(ledger_mask)) if ledger_mask is not None else 0
        staff_thin_px = int(np.sum(staff_thin_mask)) if staff_thin_mask is not None else 0
        paper = self._deferred_paper_buf

        ctx = rd.PreCompositeInkContext(
            sp=float(sp),
            seed=int(seed),
            style=st,
            paper_rgb=paper,
            spectral_profile=spec_prof,
            ribbon_radius_px=r,
            micro_mask=eff_micro,
            ribbon_mask=omega,
            strength=float(cfg.strength),
            ledger_mask=ledger_mask,
            staff_thin_mask=staff_thin_mask,
        )
        diag: Dict[str, Any]
        if modulator is not None:
            d_cand = np.asarray(modulator(d_0, eff_micro, ctx), dtype=np.float32)
            if enforce_lock:
                d_out = rd.enforce_ribbon_topology_lock(
                    d_0,
                    d_cand,
                    eff_micro,
                    float(sp),
                    cfg,
                    ribbon_mask=omega,
                    ledger_mask=ctx.ledger_mask,
                )
            else:
                d_out = np.clip(d_cand, np.float32(0.0), np.float32(cfg.max_od))
            eps = np.float32(cfg.d_support_eps)
            _, n_bg = rd.label_connected_components_np((d_out > eps) & (~omega))
            erased_micro = int(np.sum(eff_micro & (d_out <= eps)))
            diag = {
                "active": True,
                "mode": "external_modulator",
                "ribbon_radius_px": r,
                "lock_enforced": bool(enforce_lock),
                "bg_spurious_blobs": int(n_bg),
                "erased_micro_components": int(erased_micro),
                "ledger_pixels": ledger_px,
                "staff_thin_pixels": staff_thin_px,
            }
        elif cfg.strength > 1e-6:
            d_out, diag = rd.apply_ribbon_ductus_modulator(
                d_0, eff_micro, ctx, cfg, return_diagnostics=True
            )
            diag["mode"] = "procedural_ribbon_ductus"
            diag["ledger_pixels"] = ledger_px
            diag["staff_thin_pixels"] = staff_thin_px
        else:
            d_out = d_0
            diag = {
                "active": False,
                "mode": "identity",
                "ribbon_radius_px": r,
                "bg_spurious_blobs": 0,
                "erased_micro_components": 0,
                "ledger_pixels": ledger_px,
                "staff_thin_pixels": staff_thin_px,
            }

        self.buf = rd.recomposite_beer_lambert(paper, d_out, spec_prof)
        self._deferred_paper_buf = None
        return diag

    def composite_patch(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        alpha: np.ndarray,
        ink_rgb: np.ndarray,
    ) -> None:
        """Composite an ink patch onto the canvas using optical-density multiply darkening."""
        if x1 <= x0 or y1 <= y0:
            return
        a = alpha if alpha.dtype == np.float32 else alpha.astype(np.float32)
        a_clip = np.clip(a, np.float32(0.0), np.float32(1.0))
        a3 = a_clip[..., None]
        dst = self.buf[y0:y1, x0:x1]
        if self._deferred_paper_buf is not None and self._use_over_blend(ink_rgb):
            # Opaque whiteout in transmittance space restores clean paper (T = 1.0).
            dst += a3 * (np.float32(1.0) - dst)
        elif self._use_over_blend(ink_rgb):
            diff = ink_rgb[None, None, :] - dst
            diff *= a3
            dst += diff
        else:
            # Optical-density multiply darkening: dst *= 1 - a * (1 - ink)
            # Matches over-blend on white paper while realistically darkening crossings.
            att = np.float32(1.0) - ink_rgb[None, None, :]
            att = np.float32(1.0) - a3 * att
            dst *= att
        self._record_occupancy(x0, y0, x1, y1, a_clip)
        if (
            self._micro_tag_depth > 0
            or self._ledger_tag_depth > 0
            or self._staff_thin_tag_depth > 0
        ):
            ink_hit = a_clip > np.float32(0.05)
            if self._micro_tag_depth > 0 and self.micro_mask is not None:
                self.micro_mask[y0:y1, x0:x1] |= ink_hit
            if self._ledger_tag_depth > 0 and self.ledger_mask is not None:
                self.ledger_mask[y0:y1, x0:x1] |= ink_hit
            if self._staff_thin_tag_depth > 0 and self.staff_thin_mask is not None:
                self.staff_thin_mask[y0:y1, x0:x1] |= ink_hit

    def composite_local_patch(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        alpha: np.ndarray,
        local_ink: np.ndarray,
        ref_ink_rgb: np.ndarray,
    ) -> None:
        """Composite a spatially varying ink patch without lightening darker underlying ink."""
        if x1 <= x0 or y1 <= y0:
            return
        a = alpha if alpha.dtype == np.float32 else alpha.astype(np.float32)
        a_clip = np.clip(a, np.float32(0.0), np.float32(1.0))
        a3 = a_clip[..., None]
        dst = self.buf[y0:y1, x0:x1]
        if self._deferred_paper_buf is not None and self._use_over_blend(ref_ink_rgb):
            dst += a3 * (np.float32(1.0) - dst)
        elif self._use_over_blend(ref_ink_rgb):
            diff = local_ink - dst
            diff *= a3
            dst += diff
        else:
            # Optical-density multiply: dst *= 1 - a * (1 - local_ink)
            # Strictly <= dst for all local_ink in [0, 1], so pool_mod > 0 never lightens crossings.
            att = np.float32(1.0) - local_ink
            att *= a3
            np.subtract(np.float32(1.0), att, out=att)
            dst *= att
        self._record_occupancy(x0, y0, x1, y1, a_clip)
        if (
            self._micro_tag_depth > 0
            or self._ledger_tag_depth > 0
            or self._staff_thin_tag_depth > 0
        ):
            ink_hit = a_clip > np.float32(0.05)
            if self._micro_tag_depth > 0 and self.micro_mask is not None:
                self.micro_mask[y0:y1, x0:x1] |= ink_hit
            if self._ledger_tag_depth > 0 and self.ledger_mask is not None:
                self.ledger_mask[y0:y1, x0:x1] |= ink_hit
            if self._staff_thin_tag_depth > 0 and self.staff_thin_mask is not None:
                self.staff_thin_mask[y0:y1, x0:x1] |= ink_hit

    def to_uint8(self) -> np.ndarray:
        """Convert buffer to uint8 RGB ndarray (H, W, 3)."""
        return np.clip(self.buf * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    def to_pil(self) -> Image.Image:
        """Convert buffer to a Pillow RGB Image."""
        return Image.fromarray(self.to_uint8(), mode="RGB")


def _smooth_1d_noise(rng: np.random.Generator, n_samples: int, n_knots: int) -> np.ndarray:
    """Generate smooth zero-mean unit-scale 1D noise of length n_samples."""
    if n_samples <= 1:
        return np.zeros(n_samples, dtype=np.float64)
    n_knots = max(2, min(n_knots, n_samples))
    knots = rng.standard_normal(n_knots)
    # Direct uniform-grid indexing (avoids np.searchsorted).
    pos = np.linspace(0.0, float(n_knots - 1), n_samples)
    idx = np.minimum(pos.astype(np.intp), n_knots - 2)
    local_t = pos - idx
    mu = 0.5 * (1.0 - np.cos(math.pi * local_t))
    return knots[idx] * (1.0 - mu) + knots[idx + 1] * mu


def _smooth_1d_noise_pair(
    rng: np.random.Generator, n_samples: int, n_knots: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two independent smooth 1D noise arrays sharing uniform-grid idx/mu."""
    if n_samples <= 1:
        z = np.zeros(n_samples, dtype=np.float64)
        return z, z.copy()
    n_knots = max(2, min(n_knots, n_samples))
    knots_a = rng.standard_normal(n_knots)
    knots_b = rng.standard_normal(n_knots)
    pos = np.linspace(0.0, float(n_knots - 1), n_samples)
    idx = np.minimum(pos.astype(np.intp), n_knots - 2)
    local_t = pos - idx
    mu = 0.5 * (1.0 - np.cos(math.pi * local_t))
    omt = 1.0 - mu
    return knots_a[idx] * omt + knots_a[idx + 1] * mu, knots_b[idx] * omt + knots_b[idx + 1] * mu


def _polyline_grad(pts: np.ndarray) -> np.ndarray:
    """Fast central-difference gradient along axis 0 for (M, 2) polylines."""
    n = len(pts)
    g = np.empty_like(pts)
    if n <= 2:
        d = pts[-1] - pts[0]
        g[:] = d
    else:
        g[0] = pts[1] - pts[0]
        g[-1] = pts[-1] - pts[-2]
        g[1:-1] = 0.5 * (pts[2:] - pts[:-2])
    return g


def _resample_polyline(
    pts: np.ndarray, step_px: float, max_pts: int = MAX_POLYLINE_PTS
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample a polyline at approximately uniform arc-length intervals.

    Filters non-finite points and caps output length at ``max_pts`` so runaway
    coordinates can never trigger OOM allocations.

    Returns (resampled_pts (M, 2), t_norm (M,) in [0, 1], total_len).
    """
    finite = np.all(np.isfinite(pts), axis=1)
    if not np.all(finite):
        pts = pts[finite]
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0
    if len(pts) == 1:
        return pts[:1].copy(), np.zeros(1, dtype=np.float64), 0.0

    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if not math.isfinite(total_len) or total_len < 1e-6:
        return pts[:1].copy(), np.zeros(1, dtype=np.float64), 0.0

    # Remove zero-length consecutive duplicates for clean interpolation.
    keep = np.concatenate(([True], seg_lens > 1e-7))
    pts_clean = pts[keep]
    cum_clean = cum[keep]
    if len(pts_clean) < 2:
        return pts[:1].copy(), np.zeros(1, dtype=np.float64), 0.0

    cap = max(2, int(max_pts))
    raw_steps = int(math.ceil(total_len / max(0.35, step_px))) + 1
    n_steps = min(cap, max(2, raw_steps))
    s_eval = np.linspace(0.0, total_len, n_steps)
    rx = np.interp(s_eval, cum_clean, pts_clean[:, 0])
    ry = np.interp(s_eval, cum_clean, pts_clean[:, 1])
    return np.column_stack((rx, ry)), s_eval / total_len, total_len


def _perturb_ink_color(
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    *,
    opacity_override: Optional[float] = None,
    min_opacity: float = 0.12,
) -> tuple[np.ndarray, float]:
    """Return slightly varied (ink_rgb, stroke_opacity) for a single stroke."""
    base_rgb = _normalize_rgb(color_rgb)
    ink_var = float(style.get("ink_var", 0.06))
    if opacity_override is not None:
        base_opacity = float(opacity_override)
        min_op = min(float(min_opacity), 0.05)
    elif style.get("opacity_override") is not None:
        base_opacity = float(style["opacity_override"])
        min_op = min(float(min_opacity), 0.05)
    elif style.get("note_ink_alpha") is not None:
        base_opacity = float(style["note_ink_alpha"])
        min_op = 0.05
    else:
        base_opacity = float(style.get("stroke_opacity", style.get("opacity", 0.92)))
        min_op = float(min_opacity)

    if ink_var > 0.0:
        # Correlated luminance shift + ultra-subtle chromatic variation (no rainbow tint).
        lum_shift = float(rng.normal(0.0, ink_var * 0.45))
        chroma_shift = rng.normal(0.0, ink_var * 0.015, size=3).astype(np.float32)
        ink_rgb = np.clip(base_rgb + lum_shift + chroma_shift, 0.0, 1.0).astype(np.float32)
        opacity = float(np.clip(base_opacity * (1.0 + rng.normal(0.0, ink_var)), min_op, 1.0))
    else:
        ink_rgb = base_rgb
        opacity = float(np.clip(base_opacity, min_op, 1.0))
    return ink_rgb, opacity


def _soft_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D separable box blur (2 passes for smooth feather halo)."""
    r = int(radius)
    if r <= 0 or arr.size == 0:
        return arr.copy()
    out = arr.astype(np.float32, copy=True)
    if r == 1:
        inv3 = np.float32(1.0 / 3.0)
        for _ in range(2):
            p = np.pad(out, ((0, 0), (1, 1)), mode="edge")
            acc = p[:, :-2].copy()
            acc += p[:, 1:-1]
            acc += p[:, 2:]
            acc *= inv3
            p = np.pad(acc, ((1, 1), (0, 0)), mode="edge")
            out = p[:-2, :].copy()
            out += p[1:-1, :]
            out += p[2:, :]
            out *= inv3
        return out
    if r == 2:
        inv5 = np.float32(1.0 / 5.0)
        for _ in range(2):
            p = np.pad(out, ((0, 0), (2, 2)), mode="edge")
            acc = p[:, :-4].copy()
            acc += p[:, 1:-3]
            acc += p[:, 2:-2]
            acc += p[:, 3:-1]
            acc += p[:, 4:]
            acc *= inv5
            p = np.pad(acc, ((2, 2), (0, 0)), mode="edge")
            out = p[:-4, :].copy()
            out += p[1:-3, :]
            out += p[2:-2, :]
            out += p[3:-1, :]
            out += p[4:, :]
            out *= inv5
        return out
    if r == 3:
        inv7 = np.float32(1.0 / 7.0)
        for _ in range(2):
            p = np.pad(out, ((0, 0), (3, 3)), mode="edge")
            acc = p[:, :-6].copy()
            acc += p[:, 1:-5]
            acc += p[:, 2:-4]
            acc += p[:, 3:-3]
            acc += p[:, 4:-2]
            acc += p[:, 5:-1]
            acc += p[:, 6:]
            acc *= inv7
            p = np.pad(acc, ((3, 3), (0, 0)), mode="edge")
            out = p[:-6, :].copy()
            out += p[1:-5, :]
            out += p[2:-4, :]
            out += p[3:-3, :]
            out += p[4:-2, :]
            out += p[5:-1, :]
            out += p[6:, :]
            out *= inv7
        return out
    k = 2 * r + 1
    inv_k = np.float32(1.0 / k)
    for _ in range(2):
        # Horizontal pass
        padded = np.pad(out, ((0, 0), (r, r)), mode="edge")
        cs = np.cumsum(padded, axis=1, dtype=np.float32)
        cs = np.pad(cs, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
        out = (cs[:, k:] - cs[:, :-k]) * inv_k
        # Vertical pass
        padded = np.pad(out, ((r, r), (0, 0)), mode="edge")
        cs = np.cumsum(padded, axis=0, dtype=np.float32)
        cs = np.pad(cs, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
        out = (cs[k:, :] - cs[:-k, :]) * inv_k
    return out


def _apply_ink_feather(
    patch: np.ndarray,
    canvas: StrokeCanvas,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    ink_feather: float,
    tooth: Optional[np.ndarray] = None,
    edge_crispness: float = 0.0,
) -> np.ndarray:
    """Add organic directional capillary wet-ink feathering/wicking along laid paper fibers."""
    f = float(np.clip(ink_feather, 0.0, 1.0))
    if f <= 1e-4 or patch.size == 0:
        return patch
    crisp = float(np.clip(edge_crispness, 0.0, 1.0))
    radius = max(1, int(round(1.0 + 2.5 * f * (1.0 - 0.35 * crisp))))
    halo = _soft_blur_2d(patch, radius)
    # Directional capillary wicking along horizontal laid rag fibers
    if patch.shape[1] >= 5:
        p_h = np.pad(halo, ((0, 0), (1, 1)), mode="edge")
        h_wick = np.float32(0.25) * p_h[:, :-2] + np.float32(0.50) * p_h[:, 1:-1] + np.float32(0.25) * p_h[:, 2:]
        halo = np.float32(0.55) * halo + np.float32(0.45) * h_wick
    if tooth is None:
        tooth = canvas.get_tooth_patch(x0, y0, x1, y1)
    # Porous fibers wick ink unevenly outward; crisp iron-gall attenuates soft outer halo.
    fiber_mod = np.float32(0.45) + np.float32(0.95) * tooth
    halo_gain = np.float32(0.30 * f * (1.0 - 0.50 * crisp))
    feathered = np.clip(halo * fiber_mod * halo_gain, np.float32(0.0), np.float32(0.85))
    return np.maximum(patch, feathered)


def _stamp_discs_to_canvas(
    canvas: StrokeCanvas,
    xs: np.ndarray,
    ys: np.ndarray,
    radii: np.ndarray,
    alphas: np.ndarray,
    ink_rgb: np.ndarray,
    stroke_opacity: float,
    grain_strength: float,
    ink_feather: float = 0.0,
    pool_strengths: Optional[np.ndarray] = None,
    edge_crispness: float = 0.0,
    nib_anisotropy: float = 0.0,
    nib_angle_rad: float = 0.0,
    ink_mass: float = 0.0,
    ink_granulation: float = 0.24,
    ink_shoulder: float = 3.00,
    ink_pooling: Optional[float] = None,
    pencil_striation: float = 0.0,
    stroke_angle_rad: float = 0.0,
) -> None:
    """Rasterize variable-radius anti-aliased discs (or chisel-nib footprints) into a local bbox and blend."""
    if len(xs) == 0:
        return
    valid = (
        np.isfinite(xs)
        & np.isfinite(ys)
        & np.isfinite(radii)
        & np.isfinite(alphas)
        & (alphas > 1e-4)
        & (radii > 1e-3)
    )
    if not np.any(valid):
        return
    if not np.all(valid):
        xs = xs[valid]
        ys = ys[valid]
        radii = radii[valid]
        alphas = alphas[valid]
        if pool_strengths is not None:
            pool_strengths = pool_strengths[valid]

    # Drop discs completely outside the canvas (+ generous margin) and cap runaway disc counts.
    max_r_est = float(np.clip(np.max(radii), 0.0, 256.0))
    margin_c = max_r_est + 12.0
    in_bounds = (
        (xs >= -margin_c)
        & (xs <= float(canvas.width) + margin_c)
        & (ys >= -margin_c)
        & (ys <= float(canvas.height) + margin_c)
    )
    if not np.any(in_bounds):
        return
    if not np.all(in_bounds):
        xs = xs[in_bounds]
        ys = ys[in_bounds]
        radii = radii[in_bounds]
        alphas = alphas[in_bounds]
        if pool_strengths is not None:
            pool_strengths = pool_strengths[in_bounds]

    if len(xs) > MAX_POLYLINE_PTS:
        idx_sub = np.linspace(0, len(xs) - 1, MAX_POLYLINE_PTS, dtype=np.intp)
        xs = xs[idx_sub]
        ys = ys[idx_sub]
        radii = radii[idx_sub]
        alphas = alphas[idx_sub]
        if pool_strengths is not None:
            pool_strengths = pool_strengths[idx_sub]

    n_discs = len(xs)
    max_r = float(np.max(radii))
    feather_f = 0.0 if ink_feather <= 0.0 else (1.0 if ink_feather >= 1.0 else float(ink_feather))
    crisp_f = 0.0 if edge_crispness <= 0.0 else (1.0 if edge_crispness >= 1.0 else float(edge_crispness))
    aniso_f = 0.0 if nib_anisotropy <= 0.0 else (1.0 if nib_anisotropy >= 1.0 else float(nib_anisotropy))
    mass_f = 0.0 if ink_mass <= 0.0 else (1.0 if ink_mass >= 1.0 else float(ink_mass))
    gran_f = 0.0 if ink_granulation <= 0.0 else (1.0 if ink_granulation >= 1.0 else float(ink_granulation))
    shoulder_f = 0.0 if ink_shoulder <= 0.0 else (3.6 if ink_shoulder >= 3.6 else float(ink_shoulder))
    raw_pool = (min(1.0, gran_f * 1.45) if ink_pooling is None else float(ink_pooling))
    pool_f = 0.0 if raw_pool <= 0.0 else (1.0 if raw_pool >= 1.0 else raw_pool)
    eff_sh = float(np.clip(shoulder_f * (1.0 - 0.14 * crisp_f), 1.65, 3.6)) if shoulder_f > 1e-4 else 0.0
    sh_half = 0.5 * eff_sh if eff_sh > 1e-4 else 0.5
    feather_pad = int(math.ceil(feather_f * 4.0)) + 1 if feather_f > 1e-4 else 0
    pad = int(math.ceil(max_r + sh_half + 1.0)) + feather_pad
    x0 = max(0, int(math.floor(float(np.min(xs)))) - pad)
    y0 = max(0, int(math.floor(float(np.min(ys)))) - pad)
    x1 = min(canvas.width, int(math.ceil(float(np.max(xs)))) + pad + 1)
    y1 = min(canvas.height, int(math.ceil(float(np.max(ys)))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    pw = x1 - x0
    ph = y1 - y0
    rad_i = int(math.ceil(max_r + sh_half + 0.5))
    win_w = 2 * rad_i + 1

    # Chunk sparse long bboxes (e.g. slurs, beams, braces) so we don't allocate/blur giant empty patches.
    if n_discs > 32 and pw * ph > 24000 and pw * ph > n_discs * win_w * win_w * 3:
        chunk_sz = 32
        for start in range(0, n_discs, chunk_sz):
            end = start + chunk_sz
            ps_chunk = pool_strengths[start:end] if pool_strengths is not None else None
            _stamp_discs_to_canvas(
                canvas,
                xs[start:end],
                ys[start:end],
                radii[start:end],
                alphas[start:end],
                ink_rgb,
                stroke_opacity,
                grain_strength,
                ink_feather=feather_f,
                pool_strengths=ps_chunk,
                edge_crispness=crisp_f,
                nib_anisotropy=aniso_f,
                nib_angle_rad=nib_angle_rad,
                ink_mass=mass_f,
                ink_granulation=gran_f,
                ink_shoulder=shoulder_f,
                ink_pooling=pool_f,
                pencil_striation=pencil_striation,
                stroke_angle_rad=stroke_angle_rad,
            )
        return

    lx = (xs - np.float64(x0)).astype(np.float32)
    ly = (ys - np.float64(y0)).astype(np.float32)
    r_f32 = radii.astype(np.float32, copy=False)
    a_f32 = alphas.astype(np.float32, copy=False)

    cx_i = np.floor(lx).astype(np.int32)
    cy_i = np.floor(ly).astype(np.int32)
    fx = lx - cx_i
    fy = ly - cy_i

    # Vectorized (B, W, W) disc / angled chisel-nib coverage computation.
    offsets = np.arange(-rad_i, rad_i + 1, dtype=np.float32)
    gx = offsets[None, None, :] - fx[:, None, None]  # (B, 1, W)
    gy = offsets[None, :, None] - fy[:, None, None]  # (B, W, 1)
    if aniso_f > 1e-4:
        cos_a = np.float32(math.cos(nib_angle_rad))
        sin_a = np.float32(math.sin(nib_angle_rad))
        u_nib = gx * cos_a + gy * sin_a
        v_nib = -gx * sin_a + gy * cos_a
        inv_minor = np.float32(1.0 / max(0.30, 1.0 - 0.64 * aniso_f))
        dist = np.sqrt(u_nib * u_nib + (v_nib * inv_minor) ** 2)
    else:
        dist = np.sqrt(gx * gx + gy * gy)  # (B, W, W)

    if eff_sh > 1e-4:
        # C1-smooth capillary ink shoulder (1.2-1.8 px optical ink-bleed edge transition)
        # capped per-disc at 2*r so thin strokes keep 100% solid centerline opacity.
        sh_per = np.minimum(
            np.float32(eff_sh),
            np.maximum(np.float32(1.0), r_f32 * np.float32(2.0)),
        )[:, None, None]
        t_edge = np.clip(
            (r_f32[:, None, None] + np.float32(0.5) * sh_per - dist) / sh_per,
            np.float32(0.0),
            np.float32(1.0),
        )
        cov = t_edge * t_edge * (np.float32(3.0) - np.float32(2.0) * t_edge)
    elif crisp_f > 1e-4:
        edge_gain = np.float32(1.0 + 1.5 * crisp_f)
        cov = np.clip((r_f32[:, None, None] - dist) * edge_gain + np.float32(0.5), np.float32(0.0), np.float32(1.0))
    else:
        cov = np.clip((r_f32[:, None, None] + np.float32(0.5)) - dist, np.float32(0.0), np.float32(1.0))
    cov *= a_f32[:, None, None]

    use_pool = pool_strengths is not None and float(np.max(pool_strengths)) > 1e-4

    # Check if all (W x W) windows fit strictly inside [0, ph) x [0, pw).
    bx0 = cx_i - rad_i
    by0 = cy_i - rad_i
    touches_edge = (
        int(bx0.min()) < 0
        or int(by0.min()) < 0
        or int(bx0.max()) + win_w > pw
        or int(by0.max()) + win_w > ph
    )

    if touches_edge:
        bpad = rad_i + 1
        patch_buf = np.zeros((ph + 2 * bpad, pw + 2 * bpad), dtype=np.float32)
        pool_buf = np.zeros((ph + 2 * bpad, pw + 2 * bpad), dtype=np.float32) if use_pool else None
        bx0_s = (bx0 + bpad).tolist()
        by0_s = (by0 + bpad).tolist()
        max_y_lim = ph + 2 * bpad - win_w
        max_x_lim = pw + 2 * bpad - win_w
        if pool_buf is not None and pool_strengths is not None:
            ps_f32 = pool_strengths.astype(np.float32, copy=False)
            p_cov = cov * ps_f32[:, None, None]
            for i in range(n_discs):
                xi, yi = bx0_s[i], by0_s[i]
                if 0 <= xi <= max_x_lim and 0 <= yi <= max_y_lim:
                    sub = patch_buf[yi : yi + win_w, xi : xi + win_w]
                    np.maximum(sub, cov[i], out=sub)
                    if ps_f32[i] > 1e-4:
                        psub = pool_buf[yi : yi + win_w, xi : xi + win_w]
                        np.maximum(psub, p_cov[i], out=psub)
        else:
            for i in range(n_discs):
                xi, yi = bx0_s[i], by0_s[i]
                if 0 <= xi <= max_x_lim and 0 <= yi <= max_y_lim:
                    sub = patch_buf[yi : yi + win_w, xi : xi + win_w]
                    np.maximum(sub, cov[i], out=sub)
        patch = patch_buf[bpad : bpad + ph, bpad : bpad + pw]
        pool_patch = pool_buf[bpad : bpad + ph, bpad : bpad + pw] if pool_buf is not None else None
    else:
        patch = np.zeros((ph, pw), dtype=np.float32)
        pool_patch = np.zeros((ph, pw), dtype=np.float32) if use_pool else None
        bx0_l = bx0.tolist()
        by0_l = by0.tolist()
        if pool_patch is not None and pool_strengths is not None:
            ps_f32 = pool_strengths.astype(np.float32, copy=False)
            p_cov = cov * ps_f32[:, None, None]
            for i in range(n_discs):
                xi, yi = bx0_l[i], by0_l[i]
                sub = patch[yi : yi + win_w, xi : xi + win_w]
                np.maximum(sub, cov[i], out=sub)
                if ps_f32[i] > 1e-4:
                    psub = pool_patch[yi : yi + win_w, xi : xi + win_w]
                    np.maximum(psub, p_cov[i], out=psub)
        else:
            for i in range(n_discs):
                xi, yi = bx0_l[i], by0_l[i]
                sub = patch[yi : yi + win_w, xi : xi + win_w]
                np.maximum(sub, cov[i], out=sub)

    tooth: Optional[np.ndarray] = None
    if feather_f > 1e-4 or grain_strength > 0.0 or gran_f > 1e-4:
        tooth = canvas.get_tooth_patch(x0, y0, x1, y1)

    cap_pool: Optional[np.ndarray] = None
    if pool_f > 1e-4:
        cap_pool = canvas.get_pooling_patch(x0, y0, x1, y1)

    if feather_f > 1e-4:
        patch = _apply_ink_feather(
            patch, canvas, x0, y0, x1, y1, feather_f, tooth=tooth, edge_crispness=crisp_f
        )

    if grain_strength > 0.0 and tooth is not None:
        # Paper tooth attenuates ink more strongly in lighter/drier areas.
        grain_mod = np.clip(
            np.float32(1.0) - np.float32(grain_strength * 1.25) * (np.float32(1.0) - tooth),
            np.float32(0.08),
            np.float32(1.0),
        )
        patch *= grain_mod

    p_stri = 0.0 if pencil_striation <= 0.0 else (1.0 if pencil_striation >= 1.0 else float(pencil_striation))
    if p_stri > 1e-4 and pw >= 2 and ph >= 2:
        # Subtle tangent-aligned graphite micro-striations along pencil lead grain.
        gx_p = np.arange(x0, x1, dtype=np.float32)[None, :]
        gy_p = np.arange(y0, y1, dtype=np.float32)[:, None]
        cos_s = np.float32(math.cos(stroke_angle_rad))
        sin_s = np.float32(math.sin(stroke_angle_rad))
        perp = -gx_p * sin_s + gy_p * cos_s
        par = gx_p * cos_s + gy_p * sin_s
        ph1 = np.float32(canvas.rng.uniform(0.0, 2.0 * math.pi))
        ph2 = np.float32(canvas.rng.uniform(0.0, 2.0 * math.pi))
        f1 = np.float32(canvas.rng.uniform(2.35, 3.45))
        f2 = np.float32(canvas.rng.uniform(3.90, 5.20))
        stri = (
            np.float32(0.50)
            + np.float32(0.32) * np.sin(perp * f1 + par * np.float32(0.09) + ph1)
            + np.float32(0.18) * np.sin(perp * f2 - par * np.float32(0.06) + ph2)
        )
        stri_amp = np.float32(0.24 * p_stri)
        patch *= (np.float32(1.0) - stri_amp) + stri_amp * stri

    if (
        pool_patch is not None
        or mass_f > 1e-4
        or (gran_f > 1e-4 and tooth is not None)
        or (pool_f > 1e-4 and cap_pool is not None)
    ):
        # Iron-gall capillary rim darkening, endpoint pooling, porous granulation,
        # and multi-scale 2-4 px capillary ink-density blotching.
        eff_pool = pool_patch if pool_patch is not None else np.zeros_like(patch)
        if mass_f > 1e-4:
            # Edge perimeter rim where wet iron-gall concentrates as it dries.
            rim = np.clip(patch * (np.float32(1.0) - patch) * np.float32(4.0), np.float32(0.0), np.float32(1.0))
            eff_pool = np.clip(eff_pool + rim * np.float32(0.46 * mass_f), np.float32(0.0), np.float32(1.0))
        eff_alpha = np.clip(
            patch * np.float32(stroke_opacity) + eff_pool * np.float32(0.20),
            np.float32(0.0),
            np.float32(1.0),
        )
        darken = np.clip(
            np.float32(1.0) - np.float32(0.35) * eff_pool,
            np.float32(0.50),
            np.float32(1.0),
        )
        local_ink = ink_rgb[None, None, :] * darken[..., None]
        if gran_f > 1e-4 and tooth is not None:
            # Zero-mean porous pigment granulation weighted toward the stroke core so ink
            # texture stays rich inside strokes without serrating binary outer perimeters.
            tooth_c = tooth - np.float32(0.5)
            core_g = np.clip((patch - np.float32(0.18)) * np.float32(1.45), np.float32(0.0), np.float32(1.0))
            edge_safe_w = np.float32(0.32) + np.float32(0.68) * core_g
            local_ink = local_ink + tooth_c[..., None] * np.float32(0.28 * gran_f)
            eff_alpha = eff_alpha * (np.float32(1.0) - np.float32(0.20 * gran_f) * edge_safe_w * tooth_c)
        if pool_f > 1e-4 and cap_pool is not None:
            # Smooth pre-PSF 8-14 px quill-ink concentration variation inside dark strokes
            # (survives 7-tap optical PSF and 2x downscale without injecting HF pixel noise),
            # preserved across the stroke core and gently damped only at heavily pooled corners.
            core_w = np.clip((patch - np.float32(0.16)) * np.float32(1.40), np.float32(0.0), np.float32(1.0))
            corner_damp = np.clip(
                np.float32(1.0) - np.maximum(eff_pool - np.float32(0.45), np.float32(0.0)) * np.float32(1.3),
                np.float32(0.25),
                np.float32(1.0),
            )
            pool_mod = cap_pool * core_w * corner_damp
            local_ink = local_ink + pool_mod[..., None] * np.float32(0.54 * pool_f)
            eff_alpha = eff_alpha * (np.float32(1.0) - np.float32(0.42 * pool_f) * pool_mod)
        local_ink = np.clip(local_ink, np.float32(0.0), np.float32(1.0))
        eff_alpha = np.clip(eff_alpha, np.float32(0.0), np.float32(1.0))
        canvas.composite_local_patch(x0, y0, x1, y1, eff_alpha, local_ink, ink_rgb)
    else:
        patch *= np.float32(stroke_opacity)
        canvas.composite_patch(x0, y0, x1, y1, patch, ink_rgb)


def draw_calligraphic_polyline(
    canvas: StrokeCanvas,
    pts: np.ndarray,
    color_rgb: RGBLike,
    base_width: float,
    style: dict,
    kind: str = "generic",
    junction_ts: Optional[Sequence[float]] = None,
    width_profile: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    motor_synthesized: bool = False,
) -> None:
    """Render a variable-width, unique-per-stroke calligraphic/handwritten path.

    Applies per-stroke smooth bow, micro-tremor, broad-nib angle width physics,
    pressure taper + optional endpoint ink pooling, dry-brush/ink-skip dropout,
    paper-tooth grain, and per-stroke ink/opacity variation.
    """
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or len(pts_arr) == 0:
        return

    rng = canvas.rng
    width_scale = float(style.get("stroke_scale", style.get("nib_width_scale", 1.0)))
    bw = max(0.35, float(base_width) * width_scale)
    grain_strength = float(np.clip(style.get("grain_strength", 0.10), 0.0, 1.0))
    ink_rgb, stroke_opacity = _perturb_ink_color(color_rgb, style, rng)
    dip_op_mult, dip_extra_drop = canvas.advance_ink_dip(style)
    _min_op = 0.05 if (style.get("opacity_override") is not None or style.get("note_ink_alpha") is not None) else 0.12
    stroke_opacity = float(np.clip(stroke_opacity * dip_op_mult, _min_op, 1.0))

    _micro_ctx_single = (
        canvas.micro_component_scope()
        if (canvas.micro_mask is not None and kind in ("dot", "ledger", "accidental"))
        else nullcontext()
    )
    _ledger_ctx_single = (
        canvas.ledger_scope()
        if (canvas.ledger_mask is not None and kind == "ledger")
        else nullcontext()
    )
    if len(pts_arr) == 1:
        r = np.array([max(0.5, bw * 0.5)], dtype=np.float64)
        a = np.array([1.0], dtype=np.float64)
        with _micro_ctx_single, _ledger_ctx_single:
            _stamp_discs_to_canvas(
                canvas, pts_arr[:, 0], pts_arr[:, 1], r, a, ink_rgb, stroke_opacity, grain_strength
            )
        return

    step_px = max(0.45, min(1.15, bw * 0.35))
    used_motor_fast_path = False
    if motor_synthesized and 2 <= len(pts_arr) <= MAX_POLYLINE_PTS and bool(np.all(np.isfinite(pts_arr))):
        diffs_m = np.diff(pts_arr, axis=0)
        seg_lens_m = np.hypot(diffs_m[:, 0], diffs_m[:, 1])
        total_len = float(np.sum(seg_lens_m))
        max_seg_m = float(np.max(seg_lens_m)) if len(seg_lens_m) > 0 else 0.0
        if total_len >= 1e-4 and math.isfinite(total_len) and max_seg_m <= step_px:
            res_pts = pts_arr
            t = np.concatenate(([0.0], np.cumsum(seg_lens_m))) / total_len
            t[-1] = 1.0
            used_motor_fast_path = True
    if not used_motor_fast_path:
        res_pts, t, total_len = _resample_polyline(pts_arr, step_px)
    if total_len < 1e-4 or len(res_pts) < 2:
        r = np.array([max(0.5, bw * 0.5)], dtype=np.float64)
        a = np.array([1.0], dtype=np.float64)
        with _micro_ctx_single, _ledger_ctx_single:
            _stamp_discs_to_canvas(
                canvas, pts_arr[:1, 0], pts_arr[:1, 1], r, a, ink_rgb, stroke_opacity, grain_strength
            )
        return

    # Tangents and normals along resampled path.
    grad = _polyline_grad(res_pts)
    gnorm = np.hypot(grad[:, 0], grad[:, 1])
    gnorm = np.where(gnorm > 1e-7, gnorm, 1.0)
    tx = grad[:, 0] / gnorm
    ty = grad[:, 1] / gnorm
    nx = -ty
    ny = tx

    # 1. Per-stroke smooth quadratic/cubic bow + micro-tremor.
    # Always draw from rng with the base style parameters so motor_synthesized=True
    # does not desync canvas.rng for subsequent glyphs on the page.
    wobble_px = float(style.get("wobble_px", 0.7))
    tremor_px = float(style.get("tremor_px", 0.25))
    if kind == "beam":
        wobble_px *= 0.60
        tremor_px *= 0.45
        grain_strength *= 0.65
    elif kind == "stem":
        wobble_px *= 0.85

    len_scale = min(1.0, total_len / 14.0)
    if wobble_px > 0.0:
        b1 = float(rng.normal(0.0, wobble_px * 0.55 * len_scale))
        b2 = float(rng.normal(0.0, wobble_px * 0.45 * len_scale))
        if not motor_synthesized:
            bow = b1 * (4.0 * t * (1.0 - t)) + b2 * (4.0 * t * (1.0 - t) * (2.0 * t - 1.0))
            res_pts[:, 0] += nx * bow
            res_pts[:, 1] += ny * bow

    if tremor_px > 0.0:
        n_knots = max(3, int(total_len / 6.0) + 2)
        tn_raw, tt_raw = _smooth_1d_noise_pair(rng, len(res_pts), n_knots)
        if not motor_synthesized:
            trem_n = tn_raw * (tremor_px * len_scale)
            trem_t = tt_raw * (tremor_px * 0.35 * len_scale)
            res_pts[:, 0] += nx * trem_n + tx * trem_t
            res_pts[:, 1] += ny * trem_n + ty * trem_t

    # Recompute tangents after perturbation for accurate nib angle.
    grad2 = _polyline_grad(res_pts)
    theta = np.arctan2(grad2[:, 1], grad2[:, 0])

    # 2. Broad-nib / italic angle width physics (32-48 deg oblique calligraphic contrast)
    #    + directional upstroke/downstroke nib physics (downstrokes swell, upstrokes thin).
    nib_angle = _get_nib_angle_rad(style)
    min_ratio = _get_min_ratio(style)
    implement = canvas.resolve_implement(style)
    upstroke_thin = _resolve_upstroke_thin(style, implement, min_ratio)
    nib_aniso_w = float(np.clip(style.get("nib_anisotropy", 0.0), 0.0, 1.0))
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    if kind == "beam":
        # Beams are dragged broadly but retain authentic oblique broad-nib modulation.
        min_ratio = max(min_ratio * (1.0 - 0.24 * nib_aniso_w), 0.50)
    elif kind in ("flag", "slur", "tie", "notehead", "notehead_quill_dab", "notehead_dense", "notehead_scribble"):
        min_ratio = max(0.18, min_ratio * (1.0 - 0.34 * nib_aniso_w))
        if kind == "flag" and ac_clef > 1e-4:
            # Round 17A (Historical-ONLY): broad-nib oblique contrast on quill flags
            min_ratio = max(0.15, min_ratio * (1.0 - 0.25 * ac_clef))
    elif kind in ("clef", "accidental", "rest", "timesig", "articulation", "fermata", "dynamic", "tuplet", "volta") and ac_clef > 1e-4:
        # Round 10A/17A/18A/20A/22A (Historical-ONLY): broad-nib quill angle contrast on clefs,
        # accidentals, rests, time-signatures, articulations, fermatas, dynamics & brackets
        min_ratio = max(0.20, min_ratio * (1.0 - 0.42 * max(nib_aniso_w, 0.45) * ac_clef))
    elif kind == "brace" and ac_clef > 1e-4:
        # Round 16 (Historical-ONLY): broad-nib calligraphic swell on system brackets/braces
        min_ratio = max(0.24, min_ratio * (1.0 - 0.36 * max(nib_aniso_w, 0.45) * ac_clef))
    elif kind == "hairpin" and ac_clef > 1e-4 and total_len > 8.0:
        # Round 16 (Historical-ONLY): subtle organic quill curvature on crescendo/diminuendo arms
        hp_bow = float(rng.uniform(-0.045, 0.045)) * min(total_len, 90.0) * ac_clef
        res_pts[:, 0] += nx * (hp_bow * 4.0 * t * (1.0 - t))
        res_pts[:, 1] += ny * (hp_bow * 4.0 * t * (1.0 - t))
    nib_factor = min_ratio + (1.0 - min_ratio) * np.abs(np.sin(theta - nib_angle))
    # Image y grows downward: sin(theta) > 0 on downstrokes, < 0 on upstrokes.
    down_bias = np.sin(theta)
    if kind in ("clef", "accidental", "flag", "rest", "timesig", "articulation", "fermata", "dynamic") and ac_clef > 1e-4:
        swell_k = 0.32 if kind == "clef" else (0.30 if kind in ("flag", "dynamic") else (0.28 if kind in ("rest", "timesig", "articulation", "fermata") else 0.24))
        nib_factor = nib_factor * np.clip(
            1.0 + ac_clef * (swell_k * np.maximum(down_bias, 0.0) - 0.28 * np.maximum(-down_bias, 0.0)),
            0.52,
            1.38,
        )
    if upstroke_thin > 1e-4:
        dir_factor = np.clip(
            1.0 + upstroke_thin * (0.45 * np.maximum(down_bias, 0.0) - np.maximum(-down_bias, 0.0)),
            0.45,
            1.35,
        )
        nib_factor = nib_factor * dir_factor

    # 3. Pressure envelope (tapered start/end + mid-stroke undulation + optional width_profile).
    taper_start = float(style.get("taper_start", 0.14))
    taper_end = float(style.get("taper_end", 0.18))
    pressure_var = float(style.get("pressure_var", 0.14))

    env = np.ones_like(t)
    if taper_start > 1e-4:
        mask_s = t < taper_start
        env[mask_s] *= 0.45 + 0.55 * np.sin(0.5 * math.pi * (t[mask_s] / taper_start))
    if taper_end > 1e-4:
        mask_e = t > (1.0 - taper_end)
        env[mask_e] *= 0.35 + 0.65 * np.sin(0.5 * math.pi * ((1.0 - t[mask_e]) / taper_end))

    if pressure_var > 0.0:
        p_wave = _smooth_1d_noise(rng, len(res_pts), max(3, int(total_len / 20.0) + 2))
        env *= np.clip(1.0 + pressure_var * 0.45 * p_wave, 0.55, 1.45)

    widths = bw * nib_factor * env
    if width_profile is not None:
        wp = np.asarray(width_profile(t), dtype=np.float64)
        wp = np.where(np.isfinite(wp), np.clip(wp, 0.10, 3.50), 1.0)
        widths = widths * wp
    else:
        ct = float(np.clip(style.get("calligraphic_taper_strength", 0.0) or 0.0, 0.0, 1.0))
        if ct > 1e-4 and total_len > 6.0:
            if kind == "beam":
                # Broad-nib beam: start-of-stroke landing pool + subtle mid-stroke thinning + lift taper
                beam_taper = (
                    1.0
                    + (0.16 * ct) * np.exp(-0.5 * (t / 0.14) ** 2)
                    - (0.14 * ct) * np.sin(math.pi * t)
                    - (0.10 * ct) * (t * t)
                )
                widths = widths * np.clip(beam_taper, 0.65, 1.30)
            elif kind == "barline":
                # Hand-drawn barline: firmer top attack tapering smoothly toward bottom lift-off
                bar_taper = 1.0 + (0.15 * ct) * (1.0 - 2.0 * t) + (0.06 * ct) * np.sin(2.0 * math.pi * t)
                widths = widths * np.clip(bar_taper, 0.68, 1.28)
            elif kind in ("hairpin", "brace") and ac_clef > 1e-4:
                # Historical-ONLY calligraphic swell on hairpins & system braces
                hb_taper = 0.78 + (0.42 * ac_clef) * np.sin(math.pi * t)
                widths = widths * np.clip(hb_taper, 0.65, 1.32)
            elif kind == "fermata" and ac_clef > 1e-4:
                # Round 18A (Historical-ONLY): asymmetric broad-nib fermata arch swell
                peak_shift = float(rng.uniform(-0.10, 0.10)) * ac_clef
                t_sh = np.clip(t + peak_shift * 4.0 * t * (1.0 - t), 0.0, 1.0)
                f_taper = 0.72 + (0.50 * ac_clef) * np.sin(math.pi * t_sh)
                widths = widths * np.clip(f_taper, 0.62, 1.36)
            elif kind == "articulation" and ac_clef > 1e-4:
                # Round 18A (Historical-ONLY): subtle quill landing-to-lift taper on articulations
                a_taper = 1.0 + (0.16 * ac_clef) * (1.0 - 2.0 * t)
                widths = widths * np.clip(a_taper, 0.72, 1.28)
    alphas = np.ones_like(t)

    # Optional ink-pool swell at endpoints (fountain pen / quill landing & lift).
    raw_ink_pool = float(style.get("ink_pooling", style.get("ink_pool", 0.25)))
    # Cap redundant endpoint surges when inverse-speed width modulation is active,
    # while keeping rng branch thresholds aligned with raw_ink_pool to preserve canvas.rng sync.
    ink_pool = min(raw_ink_pool, 0.12) if motor_synthesized else raw_ink_pool
    if raw_ink_pool > 0.0 and total_len > 3.0:
        if rng.random() < min(0.85, 0.35 + raw_ink_pool):
            pool_s = float(rng.uniform(0.10, 0.35)) * ink_pool
            sigma_s = max(0.03, min(0.10, 2.5 / max(total_len, 1.0)))
            g_start = np.exp(-0.5 * (t / sigma_s) ** 2)
            widths += bw * pool_s * g_start
            alphas = np.minimum(1.0, alphas + 0.2 * g_start)
        if rng.random() < min(0.75, 0.25 + raw_ink_pool * 0.8):
            pool_e = float(rng.uniform(0.08, 0.30)) * ink_pool
            sigma_e = max(0.03, min(0.10, 2.5 / max(total_len, 1.0)))
            g_end = np.exp(-0.5 * ((1.0 - t) / sigma_e) ** 2)
            widths += bw * pool_e * g_end
            alphas = np.minimum(1.0, alphas + 0.15 * g_end)

    # 4. Speed-dependent ink pooling at sharp curvature / turns + ink_mass endpoint/junction pooling.
    ink_mass = float(np.clip(style.get("ink_mass", 0.0), 0.0, 1.0))
    edge_crispness = float(np.clip(style.get("edge_crispness", 0.0), 0.0, 1.0))
    nib_anisotropy = float(np.clip(style.get("nib_anisotropy", 0.0), 0.0, 1.0))
    pool_strengths: Optional[np.ndarray] = None
    curv_raw: Optional[np.ndarray] = None
    if len(res_pts) >= 4 and (ink_pool > 0.0 or implement == "ballpoint"):
        unwrapped = np.unwrap(theta)
        dtheta = np.abs(np.diff(unwrapped))
        curv_raw = np.zeros(len(res_pts), dtype=np.float64)
        curv_raw[:-1] += 0.5 * dtheta
        curv_raw[1:] += 0.5 * dtheta
    if ink_pool > 0.0 and curv_raw is not None:
        # Ignore tiny numeric jitter; respond strongly to real corners/turns.
        curv = np.clip((curv_raw - 0.04) / 0.30, 0.0, 1.0)
        if float(np.max(curv)) > 1e-4:
            widths += bw * (0.20 * ink_pool) * curv
            alphas = np.minimum(1.0, alphas + 0.25 * ink_pool * curv)
            pool_strengths = np.clip(curv * min(1.0, ink_pool * 1.4), 0.0, 1.0).astype(np.float32)

    # 4b. Implement-specific ballpoint physics: dry-start catch-up + compact paste glob at start/sharp turns.
    if implement == "ballpoint" and total_len > 6.0:
        bp_dry_prob = float(np.clip(style.get("ballpoint_dry_start_prob", 0.32), 0.0, 1.0))
        if rng.random() < bp_dry_prob:
            t_catch = float(rng.uniform(0.04, 0.12))
            ramp = np.clip(t / max(t_catch, 1e-4), 0.0, 1.0)
            alphas *= np.where(t < t_catch, 0.20 + 0.80 * (ramp * ramp), 1.0)
        bp_glob_prob = float(np.clip(style.get("ballpoint_glob_prob", 0.35), 0.0, 1.0))
        if rng.random() < bp_glob_prob:
            sigma_g = max(0.015, min(0.045, 1.4 / max(total_len, 1.0)))
            g_glob = np.exp(-0.5 * (t / sigma_g) ** 2)
            widths += bw * float(rng.uniform(0.18, 0.34)) * g_glob
            alphas = np.minimum(1.0, alphas + 0.22 * g_glob)
            g_ps = np.clip(0.55 * g_glob, 0.0, 1.0).astype(np.float32)
            pool_strengths = g_ps if pool_strengths is None else np.clip(pool_strengths + g_ps, 0.0, 1.0)

    # 4c. Round 10B (Modern-ONLY): graphite pencil paper-tooth granular micro-skip along the stroke.
    pts_skip = float(np.clip(style.get("pencil_tooth_skip", 0.0) or 0.0, 0.0, 1.0))
    if implement == "pencil" and pts_skip > 1e-4 and len(res_pts) >= 4:
        sk_knots = max(4, int(total_len / 3.5) + 2)
        sk_wave = _smooth_1d_noise(rng, len(res_pts), sk_knots)
        # Positive peaks skim across paper valleys (subtle granular lead skip, 100% legible)
        sk_mod = np.clip(1.0 - (0.34 * pts_skip) * np.maximum(sk_wave, 0.0), 0.56, 1.0)
        alphas *= sk_mod
        if curv_raw is not None:
            turn_glob = np.clip((curv_raw - 0.22) / 0.35, 0.0, 1.0)
            if float(np.max(turn_glob)) > 1e-4:
                widths += bw * 0.26 * turn_glob
                alphas = np.minimum(1.0, alphas + 0.24 * turn_glob)
                t_ps = np.clip(0.50 * turn_glob, 0.0, 1.0).astype(np.float32)
                pool_strengths = t_ps if pool_strengths is None else np.clip(pool_strengths + t_ps, 0.0, 1.0)

    # 4c. Cross-stroke T-junction capillary ink-pooling pulses + subtle width swell.
    if junction_ts is not None and len(junction_ts) > 0 and len(res_pts) >= 2:
        j_pool = float(np.clip(ink_pool, 0.0, 1.0))
        if j_pool > 1e-4:
            sigma_j = max(0.015, min(0.055, 1.8 / max(total_len, 1.0)))
            j_pulse = np.zeros_like(t)
            for jt in junction_ts:
                jt_c = float(np.clip(jt, 0.0, 1.0))
                j_pulse = np.maximum(j_pulse, np.exp(-0.5 * ((t - jt_c) / sigma_j) ** 2))
            widths += bw * (0.08 * j_pool) * j_pulse
            alphas = np.minimum(1.0, alphas + 0.18 * j_pool * j_pulse)
            j_ps = np.clip(j_pulse * min(1.0, 0.65 * j_pool), 0.0, 1.0).astype(np.float32)
            pool_strengths = j_ps if pool_strengths is None else np.clip(pool_strengths + j_ps, 0.0, 1.0)

    if ink_mass > 1e-4 and total_len > 2.5:
        sigma_m = max(0.03, min(0.09, 2.2 / max(total_len, 1.0)))
        end_mass = (
            np.exp(-0.5 * (t / sigma_m) ** 2) + np.exp(-0.5 * ((1.0 - t) / sigma_m) ** 2)
        ) * (0.75 * ink_mass)
        if pool_strengths is None:
            pool_strengths = np.clip(end_mass, 0.0, 1.0).astype(np.float32)
        else:
            pool_strengths = np.clip(pool_strengths + end_mass.astype(np.float32), 0.0, 1.0)
        # Round 11 (Historical-ONLY when ink_mass >= 0.45): 4-8 px liquid iron-gall mid-stroke flow undulation
        # (pools darkly at endpoints/junctions while drying slightly lighter in mid-stroke -> lifts ink_pool_s4_var).
        if ink_mass >= 0.45 and len(res_pts) >= 5 and total_len > 8.0:
            fl_knots = max(4, int(total_len / 6.0) + 2)
            fl_wave = _smooth_1d_noise(rng, len(res_pts), fl_knots)
            mid_mask = np.sin(math.pi * t)
            alphas *= np.clip(1.0 + (0.14 * ink_mass) * fl_wave - (0.09 * ink_mass) * mid_mask, 0.74, 1.15)

    # 5. Dry-brush / ink-skip dropout along stroke (coupled to hairline & upstroke zones).
    ink_dropout = float(np.clip(float(style.get("ink_dropout", 0.05)) + dip_extra_drop, 0.0, 0.95))
    if ink_dropout > 1e-4:
        n_drop_knots = max(4, int(total_len / 5.5) + 2)
        d_noise = _smooth_1d_noise(rng, len(res_pts), n_drop_knots)
        # Convert normal noise to uniform-like [0, 1] via smooth sigmoid.
        u_noise = 1.0 / (1.0 + np.exp(-1.5 * d_noise))
        up_zone = np.maximum(-down_bias, 0.0) if upstroke_thin > 1e-4 else 0.0
        thin_zone = np.clip((0.65 - nib_factor) / 0.45, 0.0, 1.0)
        eff_drop = np.clip(ink_dropout * (1.0 + 0.55 * up_zone + 0.35 * thin_zone), 0.0, 0.95)
        # Attenuate where u_noise < eff_drop.
        drop_scale = np.clip((u_noise - eff_drop * 0.65) / np.maximum(0.12, eff_drop * 0.55 + 0.15), 0.0, 1.0)
        alphas *= (1.0 - eff_drop * 0.85) + (eff_drop * 0.85) * drop_scale

    ink_feather = float(np.clip(style.get("ink_feather", 0.0), 0.0, 1.0))
    ink_granulation = float(np.clip(style.get("ink_granulation", 0.24), 0.0, 1.0))
    ink_shoulder = float(np.clip(style.get("ink_shoulder", 3.00), 0.0, 3.6))
    if "ink_pooling" in style:
        ink_pooling = float(np.clip(style["ink_pooling"], 0.0, 1.0))
    else:
        ink_pooling = 0.0 if grain_strength < 0.05 else 0.42

    # Graphite pencil tangent-aligned directional micro-striation.
    pencil_striation = 0.0
    stroke_angle_rad = 0.0
    if grain_strength >= 0.35 and ink_pooling <= 0.05:
        pencil_striation = float(np.clip((grain_strength - 0.25) * 1.15, 0.12, 1.0))
        stroke_angle_rad = math.atan2(float(np.mean(np.sin(theta))), float(np.mean(np.cos(theta))))

    # 5b. Smooth 8-14 px along-stroke quill-ink concentration modulation wave.
    # Couples dip-quill pigment flow to stroke progression (noteheads, beams, stems)
    # using a local deterministic RNG so canvas.rng remains unperturbed, while preserving
    # extra ink deposition at sharp curvature corners.
    if ink_pooling > 1e-4 and total_len > 5.0 and len(res_pts) >= 4:
        n_load_knots = max(3, int(round(total_len / 11.0)) + 2)
        p0x = int(round(float(res_pts[0, 0]) * 16.0))
        p0y = int(round(float(res_pts[0, 1]) * 16.0))
        load_seed = (p0x * 73856093 ^ p0y * 19349663 ^ len(res_pts) * 83492791 ^ 0x2A5B7C1D) & 0x7FFFFFFF
        load_wave = _smooth_1d_noise(np.random.default_rng(load_seed), len(res_pts), n_load_knots)
        load_amp = 0.22 * ink_pooling * (1.25 if kind in ("beam", "notehead") else 1.0)
        # Preserve full/elevated ink deposition at sharp corners where the quill slows down.
        corner_keep = pool_strengths if pool_strengths is not None else np.zeros(len(res_pts), dtype=np.float32)
        straight_w = np.clip(1.0 - 1.5 * corner_keep.astype(np.float64), 0.0, 1.0)
        alpha_mod = 1.0 + straight_w * (load_amp * load_wave)
        alphas = np.clip(alphas * alpha_mod, 0.35, 1.0)
        load_pool = np.clip(0.5 + 0.5 * load_wave, 0.0, 1.0).astype(np.float32) * np.float32(0.55 * ink_pooling)
        if pool_strengths is None:
            pool_strengths = load_pool
        else:
            pool_strengths = np.clip(pool_strengths + load_pool, 0.0, 1.0)

    radii = np.maximum(0.28, 0.5 * widths)

    _micro_ctx = _micro_ctx_single
    _ledger_ctx = _ledger_ctx_single
    # 6. Optional pressure-gated split-nib double-edge (parted quill/fountain-pen tines).
    split_nib_prob = float(np.clip(style.get("split_nib_prob", 0.0), 0.0, 1.0))
    if split_nib_prob > 0.0 and bw >= 1.2 and total_len > 4.0 and float(rng.random()) < split_nib_prob:
        g2norm = np.hypot(grad2[:, 0], grad2[:, 1])
        g2norm = np.where(g2norm > 1e-7, g2norm, 1.0)
        nx2 = -grad2[:, 1] / g2norm
        ny2 = grad2[:, 0] / g2norm
        # Gate railroading by downstroke pressure (nib_factor * env > 0.55) so
        # tapered entry/exit remain unified while flexed bellies railroad naturally.
        pressure_gate = np.clip((nib_factor * env - 0.55) / 0.30, 0.0, 1.0)
        sep = np.maximum(0.45, radii * (0.45 + 0.25 * env)) * pressure_gate
        r_hi = np.maximum(0.25, radii * (1.0 - 0.44 * pressure_gate))
        r_lo = np.maximum(0.25, radii * (1.0 - 0.52 * pressure_gate))
        ps_both = np.concatenate((pool_strengths, pool_strengths)) if pool_strengths is not None else None
        with _micro_ctx, _ledger_ctx:
            _stamp_discs_to_canvas(
                canvas,
                np.concatenate((res_pts[:, 0] + nx2 * sep, res_pts[:, 0] - nx2 * sep)),
                np.concatenate((res_pts[:, 1] + ny2 * sep, res_pts[:, 1] - ny2 * sep)),
                np.concatenate((r_hi, r_lo)),
                np.concatenate((alphas * (1.0 - 0.08 * pressure_gate), alphas * (1.0 - 0.22 * pressure_gate))),
                ink_rgb,
                stroke_opacity,
                grain_strength,
                ink_feather=ink_feather,
                pool_strengths=ps_both,
                edge_crispness=edge_crispness,
                nib_anisotropy=nib_anisotropy,
                nib_angle_rad=nib_angle,
                ink_mass=ink_mass,
                ink_granulation=ink_granulation,
                ink_shoulder=ink_shoulder,
                ink_pooling=ink_pooling,
                pencil_striation=pencil_striation,
                stroke_angle_rad=stroke_angle_rad,
            )
        return

    with _micro_ctx, _ledger_ctx:
        _stamp_discs_to_canvas(
            canvas,
            res_pts[:, 0],
            res_pts[:, 1],
            radii,
            alphas,
            ink_rgb,
            stroke_opacity,
            grain_strength,
            ink_feather=ink_feather,
            pool_strengths=pool_strengths,
            edge_crispness=edge_crispness,
            nib_anisotropy=nib_anisotropy,
            nib_angle_rad=nib_angle,
            ink_mass=ink_mass,
            ink_granulation=ink_granulation,
            ink_shoulder=ink_shoulder,
            ink_pooling=ink_pooling,
            pencil_striation=pencil_striation,
            stroke_angle_rad=stroke_angle_rad,
        )

    # Round 25A (Historical-ONLY): tiny oblique (~40-45 deg) quill-nib entry/exit ticks on stem & barline terminals
    qth = float(np.clip(style.get("quill_terminal_hook", 0.0) or 0.0, 0.0, 1.0))
    if qth > 1e-4 and kind in ("stem", "barline") and total_len > 10.0 and len(res_pts) >= 3:
        hook_prob = 0.45 + 0.35 * qth
        s_t = np.linspace(0.0, 1.0, 5, dtype=np.float64)
        for end_idx, sgn in ((0, -1.0), (-1, 1.0)):
            if float(rng.random()) < hook_prob:
                h_len = float(rng.uniform(1.5, 3.0)) * (0.65 + 0.35 * qth)
                h_ang = nib_angle + float(rng.uniform(-0.18, 0.18))
                hx = float(res_pts[end_idx, 0]) + sgn * s_t * h_len * math.cos(h_ang)
                hy = float(res_pts[end_idx, 1]) + sgn * s_t * h_len * math.sin(h_ang)
                hr = np.maximum(0.26, bw * (0.42 - 0.24 * s_t))
                ha = 0.85 - 0.45 * s_t
                _stamp_discs_to_canvas(
                    canvas,
                    hx,
                    hy,
                    hr,
                    ha,
                    ink_rgb,
                    stroke_opacity,
                    grain_strength,
                    ink_feather=ink_feather,
                    edge_crispness=edge_crispness,
                    ink_mass=ink_mass,
                    ink_granulation=ink_granulation,
                    ink_shoulder=ink_shoulder,
                    ink_pooling=ink_pooling,
                )


def draw_staff_line(
    canvas: StrokeCanvas,
    x0: float,
    x1: float,
    y_fn: Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]],
    color_rgb: RGBLike,
    base_width: float,
    style: dict,
    shared_wave: Optional[np.ndarray] = None,
) -> None:
    """Draw a hand-drawn or pre-ruled staff line with subtle waviness & nib variation."""
    if x1 < x0:
        x0, x1 = x1, x0
    ix0 = max(0, int(math.floor(x0)))
    ix1 = min(canvas.width, int(math.ceil(x1)) + 1)
    if ix1 <= ix0:
        return

    rng = canvas.rng
    xs = np.arange(ix0, ix1, dtype=np.float64)
    n = len(xs)
    if n == 0:
        return

    try:
        ys = np.asarray(y_fn(xs), dtype=np.float64)
        if ys.shape != xs.shape:
            ys = np.array([float(y_fn(float(x))) for x in xs], dtype=np.float64)
    except Exception:
        ys = np.array([float(y_fn(float(x))) for x in xs], dtype=np.float64)

    pre_ruled = bool(style.get("staff_pre_ruled", False))
    wobble_px = float(style.get("staff_wobble_px", style.get("wobble_px", 0.6) * (0.25 if pre_ruled else 0.75)))
    tremor_px = float(style.get("staff_tremor_px", style.get("tremor_px", 0.25) * (0.2 if pre_ruled else 0.7)))

    t = np.linspace(0.0, 1.0, n)
    if shared_wave is not None:
        sw = np.asarray(shared_wave, dtype=np.float64)
        if len(sw) == n:
            ys = ys + sw
        elif len(sw) >= 2:
            ys = ys + np.interp(t, np.linspace(0.0, 1.0, len(sw)), sw)
    else:
        rastrum_wobble = float(style.get("rastrum_wobble", 0.0))
        if rastrum_wobble > 0.0:
            n_rknots = max(4, int(n / 90.0) + 3)
            ys = ys + _smooth_1d_noise(rng, n, n_rknots) * rastrum_wobble
        sp_est = float(style.get("sp", style.get("staff_space", max(8.0, float(base_width) / 0.085))))
        ys = ys + _substrate_cal.rastrum_micro_wave(xs, sp_est)

    if wobble_px > 0.0:
        b1 = float(rng.normal(0.0, wobble_px * 0.5))
        b2 = float(rng.normal(0.0, wobble_px * 0.35))
        ys = ys + b1 * (4.0 * t * (1.0 - t)) + b2 * (4.0 * t * (1.0 - t) * (2.0 * t - 1.0))
    if tremor_px > 0.0:
        n_knots = max(4, int(n / 18.0) + 2)
        ys = ys + _smooth_1d_noise(rng, n, n_knots) * tremor_px

    # Width variation along the line.
    bw = max(0.4, float(base_width) * float(style.get("staff_width_scale", 1.0)))
    w_var = 0.08 if pre_ruled else float(style.get("pressure_var", 0.16))
    w_noise = _smooth_1d_noise(rng, n, max(4, int(n / 35.0) + 2))
    radii = np.maximum(0.3, 0.5 * bw * np.clip(1.0 + w_var * 0.5 * w_noise, 0.6, 1.45))

    # Taper gently at ends.
    end_px = min(10, n // 8)
    if end_px >= 2:
        ramp = np.linspace(0.55, 1.0, end_px)
        radii[:end_px] *= ramp
        radii[-end_px:] *= ramp[::-1]

    # Ink dropout along staff line + optional L->R fade + dry-nib skips.
    ink_dropout = float(np.clip(style.get("ink_dropout", 0.05) * (0.35 if pre_ruled else 0.85), 0.0, 0.9))
    col_alpha = np.ones(n, dtype=np.float32)
    if ink_dropout > 1e-4:
        d_noise = _smooth_1d_noise(rng, n, max(5, int(n / 12.0) + 2))
        u_noise = 1.0 / (1.0 + np.exp(-1.5 * d_noise))
        drop_scale = np.clip((u_noise - ink_dropout * 0.65) / max(0.15, ink_dropout * 0.55 + 0.15), 0.0, 1.0)
        col_alpha = ((1.0 - ink_dropout * 0.62) + (ink_dropout * 0.62) * drop_scale).astype(np.float32)

    lr_fade = float(np.clip(style.get("staff_lr_fade", 0.0), -0.35, 0.55))
    if abs(lr_fade) > 1e-4:
        col_alpha *= np.clip(1.0 - lr_fade * t, 0.22, 1.15).astype(np.float32)

    # Organic rastrum ink-density undulation + optional dry-rastrum micro-gap modulation
    # (deterministic local RNG so canvas.rng stays intact).
    if not pre_ruled and n > 24:
        s_seed = (int(ix0) * 73856093 ^ int(round(float(ys[0]) * 8.0)) * 19349663 ^ n * 83492791 ^ 0x51A7F00D) & 0x7FFFFFFF
        s_rng = np.random.default_rng(s_seed)
        s_knots = max(4, int(round(n / 22.0)) + 2)
        s_wave = _smooth_1d_noise(s_rng, n, s_knots)
        mg = float(np.clip(style.get("staff_micro_gap_strength", 0.0) or 0.0, 0.0, 1.0))
        if mg > 1e-4:
            col_alpha *= np.clip(1.0 + (0.095 + 0.12 * mg) * s_wave, 0.68, 1.12).astype(np.float32)
            # Subtle dry-nib / paper-tooth micro-thins every ~18-28 px (gentle <=18% local dip
            # preserves full ink mass & cc_area_log_iqr while breaking flat digital horizontal runs).
            idx_arr_mg = np.arange(n, dtype=np.float32)
            pos = float(s_rng.uniform(10.0, 24.0))
            notch_acc = np.zeros(n, dtype=np.float32)
            while pos < n - 8.0:
                sigma_g = float(s_rng.uniform(1.3, 2.6))
                depth_g = float(s_rng.uniform(0.32, 0.54)) * mg
                lo_g = max(0, int(pos - 3.5 * sigma_g))
                hi_g = min(n, int(pos + 3.5 * sigma_g) + 1)
                if hi_g > lo_g:
                    d_g = idx_arr_mg[lo_g:hi_g] - np.float32(pos)
                    g_val = np.exp(np.float32(-0.5) * (d_g / np.float32(sigma_g)) ** 2) * np.float32(depth_g)
                    notch_acc[lo_g:hi_g] = np.maximum(notch_acc[lo_g:hi_g], g_val)
                pos += float(s_rng.uniform(16.0, 30.0))
            col_alpha *= np.clip(np.float32(1.0) - notch_acc, np.float32(0.62), np.float32(1.0))
            radii *= np.clip(1.0 - 0.18 * notch_acc.astype(np.float64), 0.80, 1.0)
        else:
            col_alpha *= np.clip(1.0 + 0.095 * s_wave, 0.72, 1.08).astype(np.float32)

    dry_skip_prob = float(np.clip(style.get("staff_dry_skip_prob", 0.0), 0.0, 0.65))
    if dry_skip_prob > 0.0 and n > 60 and float(rng.random()) < dry_skip_prob:
        n_skips = int(rng.integers(1, 3))
        for _ in range(n_skips):
            c_idx = float(rng.uniform(0.12 * n, 0.88 * n))
            s_w = float(rng.uniform(8.0, min(55.0, n * 0.08)))
            idx_arr = np.arange(n, dtype=np.float32)
            notch = np.exp(-0.5 * ((idx_arr - c_idx) / max(3.0, s_w)) ** 2)
            col_alpha *= (1.0 - 0.88 * notch).astype(np.float32)

    ink_feather = float(np.clip(style.get("ink_feather", 0.0) * (0.4 if pre_ruled else 0.8), 0.0, 1.0))
    feather_pad = int(math.ceil(ink_feather * 3.0)) + 1 if ink_feather > 1e-4 else 0
    pad = int(math.ceil(float(np.max(radii)) + 1.5)) + feather_pad
    iy0 = max(0, int(math.floor(float(np.min(ys)))) - pad)
    iy1 = min(canvas.height, int(math.ceil(float(np.max(ys)))) + pad + 1)
    if iy1 <= iy0:
        return

    yy = np.arange(iy0, iy1, dtype=np.float32)[:, None]
    dist = np.abs(yy - ys.astype(np.float32)[None, :])
    r_f32 = radii.astype(np.float32)[None, :]
    sh_staff = np.minimum(np.float32(1.75), np.maximum(np.float32(1.20), r_f32 * np.float32(2.2)))
    t_staff = np.clip((r_f32 + np.float32(0.5) * sh_staff - dist) / sh_staff, np.float32(0.0), np.float32(1.0))
    patch = t_staff * t_staff * (np.float32(3.0) - np.float32(2.0) * t_staff)
    patch *= col_alpha[None, :]

    grain_strength = float(np.clip(style.get("grain_strength", 0.10) * (0.5 if pre_ruled else 1.0), 0.0, 1.0))
    tooth: Optional[np.ndarray] = None
    if ink_feather > 1e-4 or grain_strength > 0.0:
        tooth = canvas.get_tooth_patch(ix0, iy0, ix1, iy1)

    if ink_feather > 1e-4:
        patch = _apply_ink_feather(patch, canvas, ix0, iy0, ix1, iy1, ink_feather, tooth=tooth)

    if grain_strength > 0.0 and tooth is not None:
        patch *= np.clip(1.0 - grain_strength * (1.0 - tooth) * 1.15, 0.1, 1.0)

    staff_alpha_ov = style.get("staff_ink_alpha")
    if staff_alpha_ov is not None:
        ink_rgb, stroke_opacity = _perturb_ink_color(
            color_rgb, style, rng, opacity_override=float(staff_alpha_ov), min_opacity=0.05
        )
        staff_opacity = stroke_opacity
        min_staff_op = 0.05
    elif style.get("note_ink_alpha") is not None:
        _orig_staff_op = style.get("_orig_staff_opacity")
        staff_base_op = float(
            _orig_staff_op
            if _orig_staff_op is not None
            else style.get("stroke_opacity", style.get("opacity", 0.92))
        )
        ink_rgb, stroke_opacity = _perturb_ink_color(
            color_rgb, style, rng, opacity_override=staff_base_op
        )
        staff_opacity = float(style.get("staff_opacity", stroke_opacity * (0.82 if pre_ruled else 0.94)))
        min_staff_op = 0.15
    else:
        ink_rgb, stroke_opacity = _perturb_ink_color(color_rgb, style, rng)
        staff_opacity = float(style.get("staff_opacity", stroke_opacity * (0.82 if pre_ruled else 0.94)))
        min_staff_op = 0.15
    patch *= np.float32(np.clip(staff_opacity, min_staff_op, 1.0))
    with canvas.staff_thin_scope() if canvas.staff_thin_mask is not None else nullcontext():
        canvas.composite_patch(ix0, iy0, ix1, iy1, patch, ink_rgb)


def draw_rastrum_staff(
    canvas: StrokeCanvas,
    x0: float,
    x1: float,
    y_fn: Callable[[Union[float, np.ndarray], int], Union[float, np.ndarray]],
    color_rgb: RGBLike,
    base_width: float,
    style: dict,
    line_indices: Sequence[int] = (-2, -1, 0, 1, 2),
) -> np.ndarray:
    """Draw a 5-line staff with coherent rastrum parallel hand-drawn wobble.

    All staff lines share a single smooth hand-drawn wave of amplitude
    ``style.get("rastrum_wobble", 0.0)`` (plus each line's own subtle nib/tremor
    micro-variation), mimicking a traditional 5-nibbed rastrum pen.

    Returns the shared 1D wave array (in pixels) applied across the staff lines.
    """
    if x1 < x0:
        x0, x1 = x1, x0
    ix0 = max(0, int(math.floor(x0)))
    ix1 = min(canvas.width, int(math.ceil(x1)) + 1)
    n = max(0, ix1 - ix0)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    rastrum_amp = float(style.get("rastrum_wobble", 0.0))
    if rastrum_amp > 0.0:
        n_knots = max(4, int(n / 85.0) + 3)
        shared_wave = _smooth_1d_noise(canvas.rng, n, n_knots) * rastrum_amp
    else:
        shared_wave = np.zeros(n, dtype=np.float64)

    # Coherent 5-line rastrum harmonic micro-profile (scale-invariant in staff-space units)
    xs_r = np.arange(ix0, ix1, dtype=np.float64)
    sp_r = float(style.get("sp", style.get("staff_space", 16.0)))
    if len(line_indices) >= 2:
        try:
            xm = 0.5 * (x0 + x1)
            dy_sp = abs(float(y_fn(xm, line_indices[1])) - float(y_fn(xm, line_indices[0])))
            if 4.0 <= dy_sp <= 48.0:
                sp_r = dy_sp
        except Exception:
            pass
    shared_wave = shared_wave + _substrate_cal.rastrum_micro_wave(xs_r, sp_r)

    # Line-weight profile multipliers across the 5 rastrum nibs (-2..+2)
    profile = str(style.get("staff_line_weight_profile", "uniform")).strip().lower()
    profile_map = {
        "uniform": (1.0, 1.0, 1.0, 1.0, 1.0),
        "outer_heavy": (1.32, 0.92, 0.90, 0.92, 1.32),
        "bottom_heavy": (0.85, 0.92, 1.00, 1.12, 1.28),
        "taper_top_to_bot": (1.26, 1.12, 1.00, 0.90, 0.82),
        "alternating_worn_rastrum": (1.14, 0.82, 1.22, 0.88, 1.18),
    }
    w_mults = profile_map.get(profile, (1.0, 1.0, 1.0, 1.0, 1.0))

    stagger_sp = float(np.clip(style.get("staff_end_stagger_sp", 0.0), 0.0, 1.4))
    stagger_px = stagger_sp * max(8.0, float(base_width) / 0.085)
    mid_lift_prob = float(np.clip(style.get("staff_mid_lift_prob", 0.0), 0.0, 0.50))
    do_splice = mid_lift_prob > 0.0 and (x1 - x0) > 220.0 and float(canvas.rng.random()) < mid_lift_prob
    x_split = x0 + (x1 - x0) * float(canvas.rng.uniform(0.42, 0.62)) if do_splice else 0.0
    splice_dy = float(canvas.rng.uniform(-2.0, 2.0)) if do_splice else 0.0

    # Slight independent line micro-wobble on top of the shared rastrum motion.
    local_style = dict(style)
    local_style["rastrum_wobble"] = 0.0
    for k_i, idx in enumerate(line_indices):
        wm = w_mults[k_i % len(w_mults)]
        dx0 = float(canvas.rng.uniform(-stagger_px, stagger_px)) if stagger_px > 0.0 else 0.0
        dx1 = float(canvas.rng.uniform(-stagger_px, stagger_px)) if stagger_px > 0.0 else 0.0
        lx0 = max(0.0, x0 + dx0)
        lx1 = min(float(canvas.width - 1), x1 + dx1)
        if lx1 <= lx0 + 2.0:
            lx0, lx1 = x0, x1
        if do_splice:
            overlap = 10.0
            draw_staff_line(
                canvas, lx0, min(lx1, x_split + overlap),
                lambda x, li=idx: y_fn(x, li), color_rgb, base_width * wm, local_style, shared_wave=shared_wave,
            )
            draw_staff_line(
                canvas, max(lx0, x_split - overlap * 0.5), lx1,
                lambda x, li=idx, dy=splice_dy: np.asarray(y_fn(x, li)) + dy,
                color_rgb, base_width * wm, local_style, shared_wave=shared_wave,
            )
        else:
            draw_staff_line(
                canvas,
                lx0,
                lx1,
                lambda x, li=idx: y_fn(x, li),
                color_rgb,
                base_width * wm,
                local_style,
                shared_wave=shared_wave,
            )
    return shared_wave


def draw_filled_blob(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    color_rgb: RGBLike,
    style: dict,
    hollow: bool = False,
    open_gap: float = 0.0,
    sp: Optional[float] = None,
    arch: Optional[str] = None,
) -> None:
    """Render an organic handwritten notehead (filled blob or hollow calligraphic loop).

    Args:
        canvas: Target StrokeCanvas.
        cx, cy: Center coordinates in pixels.
        rx, ry: Semi-axes in pixels.
        angle_deg: Rotation angle in degrees (negative = tilted upward to right).
        color_rgb: Base ink color.
        style: Style parameter dict.
        hollow: If True, draws an organic hollow (half/whole) notehead loop.
        open_gap: For hollow noteheads, fraction of circumference [0, 0.45] left unclosed
                  (values > 1.0 are interpreted as degrees).
    """
    rng = canvas.rng
    rx = max(0.8, float(rx))
    ry = max(0.8, float(ry))
    theta0 = math.radians(float(angle_deg))

    if hollow:
        # Round 39 (Wave 1 glyph_self_sim): procedural independent upper/lower arc thickness & curvature,
        # subtle open-loop closure gap (18-28% of non-tablet hollow notes), and start/end overlap overshoot!
        _is_tab_b = bool(style.get("is_tablet_stylus", False))
        _h_org = (
            not _is_tab_b
            and not bool(style.get("dense_archival", False))
            and not bool(style.get("hairline_ink_mode"))
        )
        _h_rng: Optional[np.random.Generator] = None
        if _h_org:
            _h_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x390110) & 0x7FFFFFFF
            _h_rng = np.random.default_rng(_h_seed)
            _spd_h = float(np.clip(style.get("_nh_speed_u", 0.0) or 0.0, -1.0, 1.0))
            if open_gap <= 1e-4 and float(_h_rng.random()) < (0.18 + 0.10 * max(0.0, _spd_h)):
                open_gap = float(_h_rng.uniform(0.08, 0.22))

        # Convert open_gap to radians.
        gap_rad = math.radians(open_gap) if open_gap > 1.0 else float(np.clip(open_gap, 0.0, 0.45)) * 2.0 * math.pi
        # Start near top-right or bottom-left (typical handwritten pen landing).
        start_phi = float(rng.uniform(-0.35, 0.45))
        if _h_rng is not None:
            # Round 53/54: per-notehead hollow-loop start-angle variation (±14 deg around perimeter)
            start_phi += math.radians(float(_h_rng.uniform(-14.0, 14.0)))
            if float(_h_rng.random()) < 0.45:
                start_phi += math.pi  # alternate top-right vs bottom-left landing
        if gap_rad > 1e-4:
            span = 2.0 * math.pi - gap_rad
        else:
            # Slight authentic overlap when closed!
            span = 2.0 * math.pi + float(rng.uniform(0.10, 0.42))

        n_pts = 28
        phis = np.linspace(start_phi, start_phi + span, n_pts)
        # Organic radial asymmetry so no two hollow ovals are identical.
        c2 = float(rng.normal(0.0, 0.06 if _is_tab_b else 0.105))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        c3 = float(rng.normal(0.0, 0.045 if _is_tab_b else 0.085))
        p3 = float(rng.uniform(0.0, 2.0 * math.pi))
        rmod = 1.0 + c2 * np.cos(2.0 * phis + p2) + c3 * np.cos(3.0 * phis + p3)

        if _h_rng is not None:
            # Independent upper vs lower arc curvature & thickness modulation
            top_sc = float(_h_rng.uniform(0.88, 1.13))
            bot_sc = float(_h_rng.uniform(0.88, 1.13))
            ly_raw = ry * rmod * np.sin(phis)
            ly = np.where(ly_raw < 0.0, ly_raw * top_sc, ly_raw * bot_sc)
            lx = rx * rmod * np.cos(phis)
            w_top = float(_h_rng.uniform(0.84, 1.18))
            w_bot = float(_h_rng.uniform(0.84, 1.18))
            h_wp: Optional[Callable[[np.ndarray], np.ndarray]] = (
                lambda t_arr, wt=w_top, wb=w_bot: wt + (wb - wt) * (0.5 - 0.5 * np.cos(2.0 * math.pi * t_arr))
            )
        else:
            lx = rx * rmod * np.cos(phis)
            ly = ry * rmod * np.sin(phis)
            h_wp = None
        cos_t, sin_t = math.cos(theta0), math.sin(theta0)
        pts = np.column_stack((cx + lx * cos_t - ly * sin_t, cy + lx * sin_t + ly * cos_t))

        # Hollow notehead stroke width scales with minor axis.
        stroke_w = max(1.0, min(rx, ry) * float(style.get("hollow_stroke_ratio", 0.44)))
        # Keep wobble proportional to notehead size so tiny notes stay legible.
        local_style = dict(style)
        local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), min(rx, ry) * 0.28)
        local_style["tremor_px"] = min(float(style.get("tremor_px", 0.25)), min(rx, ry) * 0.14)
        local_style["taper_start"] = 0.08 if _is_tab_b else (0.10 if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4 else 0.04)
        local_style["taper_end"] = 0.10 if _is_tab_b else (0.14 if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4 else 0.05)
        draw_calligraphic_polyline(canvas, pts, color_rgb, stroke_w, local_style, kind="hollow_notehead", width_profile=h_wp)
        return

    # Filled organic blob: evaluate perturbed signed-distance field on local bbox.
    wobble_px = float(style.get("wobble_px", 0.7))
    irreg = float(np.clip(wobble_px / max(rx, ry, 4.0), 0.02, 0.18))
    _nh_blob_org = (
        rx >= 2.8
        and wobble_px > 1e-4
        and not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    )
    if _nh_blob_org:
        _is_hist_b = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0)) > 1e-4
        irreg_eff = max(irreg, 0.14 if _is_hist_b else 0.105)
        c1 = float(np.clip(rng.normal(0.0, irreg_eff * 0.72), -0.18, 0.18))
        p1 = float(rng.uniform(0.0, 2.0 * math.pi))
        c2 = float(np.clip(rng.normal(0.0, irreg_eff * 0.88), -0.22, 0.22))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        c3 = float(np.clip(rng.normal(0.0, irreg_eff * 0.68), -0.17, 0.17))
        p3 = float(rng.uniform(0.0, 2.0 * math.pi))
    else:
        c1 = float(rng.normal(0.0, irreg * 0.45))
        p1 = float(rng.uniform(0.0, 2.0 * math.pi))
        c2 = float(rng.normal(0.0, irreg * 0.65))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        c3 = float(rng.normal(0.0, irreg * 0.50))
        p3 = float(rng.uniform(0.0, 2.0 * math.pi))

    ink_feather = float(np.clip(style.get("ink_feather", 0.0), 0.0, 1.0))
    edge_crispness = float(np.clip(style.get("edge_crispness", 0.0), 0.0, 1.0))
    gran_f = float(np.clip(style.get("ink_granulation", 0.24), 0.0, 1.0))
    shoulder_f = float(np.clip(style.get("ink_shoulder", 3.00), 0.0, 3.6))
    eff_sh = float(np.clip(shoulder_f * (1.0 - 0.14 * edge_crispness), 1.65, 3.6)) if shoulder_f > 1e-4 else 0.0
    sh_half = 0.5 * eff_sh if eff_sh > 1e-4 else 0.5
    feather_pad = int(math.ceil(ink_feather * 4.0)) + 1 if ink_feather > 1e-4 else 0
    max_r = max(rx, ry) * (1.0 + abs(c1) + abs(c2) + abs(c3)) + sh_half + 2.0 + feather_pad
    x0 = max(0, int(math.floor(cx - max_r)))
    y0 = max(0, int(math.floor(cy - max_r)))
    x1 = min(canvas.width, int(math.ceil(cx + max_r)) + 1)
    y1 = min(canvas.height, int(math.ceil(cy + max_r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return

    gx = np.arange(x0, x1, dtype=np.float32) - np.float32(cx)
    gy = np.arange(y0, y1, dtype=np.float32) - np.float32(cy)
    cos_t = np.float32(math.cos(-theta0))
    sin_t = np.float32(math.sin(-theta0))

    ux = gx[None, :] * cos_t - gy[:, None] * sin_t
    uy = gx[None, :] * sin_t + gy[:, None] * cos_t
    nx = ux / np.float32(rx)
    ny = uy / np.float32(ry)
    norm_r = np.sqrt(nx * nx + ny * ny)
    # Chebyshev trig identities avoid arctan2 + 3x array np.cos().
    inv_r = np.float32(1.0) / np.maximum(norm_r, np.float32(1e-6))
    c = nx * inv_r
    s = ny * inv_r
    cc = c * c
    c2_phi = np.float32(2.0) * cc - np.float32(1.0)
    s2_phi = np.float32(2.0) * s * c
    c3_phi = (np.float32(4.0) * cc - np.float32(3.0)) * c
    s3_phi = (np.float32(3.0) - np.float32(4.0) * s * s) * s

    nib_anisotropy = float(np.clip(style.get("nib_anisotropy", 0.0), 0.0, 1.0))
    ink_mass = float(np.clip(style.get("ink_mass", 0.0), 0.0, 1.0))

    boundary = (
        np.float32(1.0)
        + np.float32(c1 * math.cos(p1)) * c
        - np.float32(c1 * math.sin(p1)) * s
        + np.float32(c2 * math.cos(p2)) * c2_phi
        - np.float32(c2 * math.sin(p2)) * s2_phi
        + np.float32(c3 * math.cos(p3)) * c3_phi
        - np.float32(c3 * math.sin(p3)) * s3_phi
    )
    if nib_anisotropy > 1e-4:
        # Broad-nib quill-dab 4-fold chisel squaring aligned to oblique nib angle.
        c4_phi = np.float32(2.0) * c2_phi * c2_phi - np.float32(1.0)
        s4_phi = np.float32(2.0) * s2_phi * c2_phi
        nib_rel = _get_nib_angle_rad(style) - theta0
        dab_amp = np.float32(0.105 * nib_anisotropy)
        boundary = boundary + dab_amp * (
            np.float32(math.cos(4.0 * nib_rel)) * c4_phi
            + np.float32(math.sin(4.0 * nib_rel)) * s4_phi
        )

    # C1-smooth capillary ink shoulder matching _stamp_discs_to_canvas (eliminates sharp vector oval edges).
    scale_px = np.float32(max(1.0, 2.0 * rx * ry / (rx + ry)))
    signed_px = (boundary - norm_r) * scale_px
    if eff_sh > 1e-4:
        sh_blob = np.float32(min(eff_sh, max(1.0, float(scale_px) * 2.0)))
        t_edge = np.clip(
            (signed_px + np.float32(0.5) * sh_blob) / sh_blob,
            np.float32(0.0),
            np.float32(1.0),
        )
        patch = t_edge * t_edge * (np.float32(3.0) - np.float32(2.0) * t_edge)
    else:
        edge_gain = np.float32(1.0 + 1.35 * edge_crispness)
        patch = np.clip(signed_px * edge_gain + np.float32(0.5), np.float32(0.0), np.float32(1.0))

    # Subtle internal dry-brush / pencil shading streak when grain or dropout is high.
    dip_op_mult, dip_extra_drop = canvas.advance_ink_dip(style)
    grain_strength = float(np.clip(style.get("grain_strength", 0.10), 0.0, 1.0))
    ink_dropout = float(np.clip(float(style.get("ink_dropout", 0.05)) + dip_extra_drop, 0.0, 0.95))

    tooth: Optional[np.ndarray] = None
    if ink_feather > 1e-4 or grain_strength > 0.0 or gran_f > 1e-4:
        tooth = canvas.get_tooth_patch(x0, y0, x1, y1)

    if ink_feather > 1e-4:
        patch = _apply_ink_feather(
            patch, canvas, x0, y0, x1, y1, ink_feather, tooth=tooth, edge_crispness=edge_crispness
        )

    if grain_strength > 0.0 and tooth is not None:
        patch *= np.clip(1.0 - grain_strength * (1.0 - tooth) * 1.15, 0.12, 1.0)
    # Round 36/39 (Wave 1 glyph_self_sim): speed-coupled calligraphic nib-fill, eccentric pinhole/slit,
    # & subtle rim entry/exit nib-drag flicks on non-tablet solid noteheads (position-seeded local RNG!).
    _do_flick = False
    _flick_sgn = 1.0
    _flick_len = 0.0
    _motor_active_blob = bool(style.get("_motor_physics_active", False)) and not hollow
    if _motor_active_blob:
        _eff_sp_blob = float(sp) if sp is not None else float(style.get("_motor_sp", 0.0) or 0.0)
        _eff_arch_blob = str(arch if arch is not None else (style.get("_motor_arch") or "oval")).strip().lower()
        _eff_fd_blob = float(style.get("_motor_fill_density", style.get("notehead_fill_density", 1.0)) or 1.0)
        _motor_pinhole_p = float(np.clip(style.get("motor_pinhole_prob", 0.0) or 0.0, 0.0, 1.0))
        _eligible_motor_pinhole = (
            _eff_sp_blob >= 11.0
            and _eff_arch_blob == "oval"
            and _eff_fd_blob >= 0.72
        )
        if _nh_blob_org and rx >= 3.0:
            _b_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x36B10B) & 0x7FFFFFFF
            _b_rng = np.random.default_rng(_b_seed)
            _spd_b = float(np.clip(style.get("_nh_speed_u", 0.0) or 0.0, -1.0, 1.0))
            g_tilt = np.float32(_b_rng.uniform(-0.18, 0.18))
            g_tilt_y = np.float32(_b_rng.uniform(-0.12, 0.12))
            patch *= np.clip(np.float32(1.0) + g_tilt * nx + g_tilt_y * ny, np.float32(0.72), np.float32(1.0))
            if not _eligible_motor_pinhole:
                slit_prob = float(np.clip(0.22 + 0.16 * max(0.0, _spd_b) - 0.10 * max(0.0, -_spd_b), 0.10, 0.40))
                if rx >= 3.2 and float(_b_rng.random()) < slit_prob:
                    sx_c = np.float32(_b_rng.uniform(-0.24, 0.24))
                    sy_c = np.float32(_b_rng.uniform(-0.22, 0.22))
                    sr_c = np.float32(_b_rng.uniform(0.24, 0.40))
                    dip_c = np.float32(_b_rng.uniform(0.32, 0.56))
                    d2_slit = ((nx - sx_c) / sr_c) ** 2 + ((ny - sy_c) / (sr_c * np.float32(0.82))) ** 2
                    patch *= np.float32(1.0) - dip_c * np.exp(-np.float32(1.5) * d2_slit)
            if float(_b_rng.random()) < (0.24 + 0.14 * max(0.0, _spd_b)):
                _do_flick = True
                _flick_sgn = 1.0 if float(_b_rng.random()) < 0.5 else -1.0
                _flick_len = float(_b_rng.uniform(0.14, 0.28)) * rx
        if _eligible_motor_pinhole and _motor_pinhole_p > 0.0:
            _ph_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0xA16060) & 0x7FFFFFFF
            _ph_rng = np.random.default_rng(_ph_seed)
            if float(_ph_rng.random()) < _motor_pinhole_p:
                sx_c = np.float32(_ph_rng.uniform(-0.18, 0.18))
                sy_c = np.float32(_ph_rng.uniform(-0.16, 0.16))
                sr_c = np.float32(_ph_rng.uniform(0.18, 0.30))
                # Hard-cap micro-pinhole alpha attenuation <= 0.10.
                dip_c = np.float32(_ph_rng.uniform(0.03, 0.10))
                d2_ph = ((nx - sx_c) / sr_c) ** 2 + ((ny - sy_c) / (sr_c * np.float32(0.85))) ** 2
                patch *= np.float32(1.0) - dip_c * np.exp(-np.float32(1.6) * d2_ph)
    elif _nh_blob_org and rx >= 3.0:
        _b_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x36B10B) & 0x7FFFFFFF
        _b_rng = np.random.default_rng(_b_seed)
        _spd_b = float(np.clip(style.get("_nh_speed_u", 0.0) or 0.0, -1.0, 1.0))
        g_tilt = np.float32(_b_rng.uniform(-0.18, 0.18))
        g_tilt_y = np.float32(_b_rng.uniform(-0.12, 0.12))
        patch *= np.clip(np.float32(1.0) + g_tilt * nx + g_tilt_y * ny, np.float32(0.72), np.float32(1.0))
        slit_prob = float(np.clip(0.22 + 0.16 * max(0.0, _spd_b) - 0.10 * max(0.0, -_spd_b), 0.10, 0.40))
        if rx >= 3.2 and float(_b_rng.random()) < slit_prob:
            sx_c = np.float32(_b_rng.uniform(-0.24, 0.24))
            sy_c = np.float32(_b_rng.uniform(-0.22, 0.22))
            sr_c = np.float32(_b_rng.uniform(0.24, 0.40))
            dip_c = np.float32(_b_rng.uniform(0.32, 0.56))
            d2_slit = ((nx - sx_c) / sr_c) ** 2 + ((ny - sy_c) / (sr_c * np.float32(0.82))) ** 2
            patch *= np.float32(1.0) - dip_c * np.exp(-np.float32(1.5) * d2_slit)
        if float(_b_rng.random()) < (0.24 + 0.14 * max(0.0, _spd_b)):
            _do_flick = True
            _flick_sgn = 1.0 if float(_b_rng.random()) < 0.5 else -1.0
            _flick_len = float(_b_rng.uniform(0.14, 0.28)) * rx
    if ink_dropout > 0.08:
        # Occasional subtle dry streak across the center of a filled notehead.
        streak_dir = np.float32(rng.uniform(-0.4, 0.4))
        streak = 0.5 + 0.5 * np.sin((ux * streak_dir + uy) * np.float32(0.8) + np.float32(rng.uniform(0, 6.28)))
        patch *= np.float32(1.0 - 0.35 * ink_dropout) + np.float32(0.35 * ink_dropout) * streak

    ink_rgb, stroke_opacity = _perturb_ink_color(color_rgb, style, rng)
    _min_blob_op = 0.05 if (style.get("opacity_override") is not None or style.get("note_ink_alpha") is not None) else 0.12
    stroke_opacity = float(np.clip(stroke_opacity * dip_op_mult, _min_blob_op, 1.0))
    if "ink_pooling" in style:
        ink_pooling = float(np.clip(style["ink_pooling"], 0.0, 1.0))
    else:
        ink_pooling = 0.0 if grain_strength < 0.05 else 0.42
    if ink_mass > 1e-4 or ink_pooling > 1e-4 or (gran_f > 1e-4 and tooth is not None):
        # Iron-gall capillary rim pooling + porous granulation + pre-PSF quill-ink concentration variation.
        if ink_mass > 1e-4:
            rim_zone = np.exp(-0.5 * ((signed_px - np.float32(0.9)) / np.float32(0.85)) ** 2) * patch
            rim_strength = np.clip(rim_zone * np.float32(ink_mass), np.float32(0.0), np.float32(1.0))
        else:
            rim_strength = np.zeros_like(patch)
        eff_alpha = np.clip(patch * np.float32(stroke_opacity) + rim_strength * np.float32(0.14), np.float32(0.0), np.float32(1.0))
        darken = np.clip(np.float32(1.0) - np.float32(0.30) * rim_strength, np.float32(0.55), np.float32(1.0))[..., None]
        local_ink = ink_rgb[None, None, :] * darken
        if gran_f > 1e-4 and tooth is not None:
            # Zero-mean core-weighted porous pigment granulation matching _stamp_discs_to_canvas.
            tooth_c = tooth - np.float32(0.5)
            core_g = np.clip((patch - np.float32(0.18)) * np.float32(1.45), np.float32(0.0), np.float32(1.0))
            edge_safe_w = np.float32(0.32) + np.float32(0.68) * core_g
            local_ink = local_ink + tooth_c[..., None] * np.float32(0.28 * gran_f)
            eff_alpha = eff_alpha * (np.float32(1.0) - np.float32(0.20 * gran_f) * edge_safe_w * tooth_c)
        if ink_pooling > 1e-4:
            cap_pool = canvas.get_pooling_patch(x0, y0, x1, y1)
            core_w = np.clip((patch - np.float32(0.16)) * np.float32(1.40), np.float32(0.0), np.float32(1.0))
            pool_mod = cap_pool * core_w
            local_ink = local_ink + pool_mod[..., None] * np.float32(0.54 * ink_pooling)
            eff_alpha = eff_alpha * (np.float32(1.0) - np.float32(0.42 * ink_pooling) * pool_mod)
        local_ink = np.clip(local_ink, np.float32(0.0), np.float32(1.0))
        eff_alpha = np.clip(eff_alpha, np.float32(0.0), np.float32(1.0))
        canvas.composite_local_patch(x0, y0, x1, y1, eff_alpha, local_ink, ink_rgb)
    else:
        patch *= np.float32(stroke_opacity)
        canvas.composite_patch(x0, y0, x1, y1, patch, ink_rgb)

    if _do_flick and _flick_len >= 0.7:
        # Subtle rim entry/exit nib-drag flick (<= 0.14*sp; tapered on quill, flat on modern pen!)
        _is_hist_f = float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4
        f_t = np.linspace(0.0, 1.0, 4, dtype=np.float64)
        c_f, s_f = math.cos(theta0), math.sin(theta0)
        rim_x = cx + _flick_sgn * rx * 0.85 * c_f
        rim_y = cy + _flick_sgn * rx * 0.85 * s_f
        fx_arr = rim_x + _flick_sgn * f_t * _flick_len * c_f
        fy_arr = rim_y + _flick_sgn * f_t * _flick_len * s_f
        fr0 = max(0.32, ry * (0.34 if _is_hist_f else 0.28))
        fr_arr = np.maximum(0.24, fr0 * (1.0 - (0.55 if _is_hist_f else 0.20) * f_t))
        fa_arr = np.clip(0.88 - (0.48 if _is_hist_f else 0.22) * f_t, 0.25, 1.0)
        _stamp_discs_to_canvas(
            canvas, fx_arr, fy_arr, fr_arr, fa_arr, ink_rgb, stroke_opacity, grain_strength,
            ink_feather=ink_feather, edge_crispness=edge_crispness, ink_mass=ink_mass,
            ink_granulation=gran_f, ink_shoulder=shoulder_f, ink_pooling=ink_pooling,
        )
