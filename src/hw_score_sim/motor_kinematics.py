"""Pure-NumPy Plamondon Sigma-Lognormal & analytical ZOH spring-damper kinematics.

Provides deterministic, scipy-free ballistic motor-control synthesis for handwritten
musical strokes (stems, beams, flags, slurs/ties, accidentals, and continuous
single-stroke ``"9"`` / ``"d"`` notehead-to-stem loops).

All randomness uses independent child RNG streams keyed on
``(seed, "motor_kinematics", sys_idx, event_idx, sub_key)`` so enabling or tuning
motor kinematics never mutates caller/canvas RNG streams on neighboring glyphs.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np


SQRT_2: float = math.sqrt(2.0)
SQRT_2PI: float = math.sqrt(2.0 * math.pi)

MOTOR_PHYSICS_MODES: Tuple[str, ...] = ("stem_beam", "cursive_loop", "full_kinematics")
MOTOR_BINS: Tuple[str, ...] = ("low", "mid", "high")

DT0_BIN_RANGES: Dict[str, Tuple[float, float]] = {
    "low": (0.06, 0.16),
    "mid": (0.16, 0.28),
    "high": (0.28, 0.42),
}
SIGMA_BIN_RANGES: Dict[str, Tuple[float, float]] = {
    "low": (0.12, 0.22),
    "mid": (0.22, 0.34),
    "high": (0.34, 0.48),
}
ZETA_BIN_RANGES: Dict[str, Tuple[float, float]] = {
    "low": (0.45, 0.58),
    "mid": (0.58, 0.72),
    "high": (0.72, 0.85),
}

# Quantization counts for the <=128-bin unit curve LUT cache (4 * 8 * 4 = 128).
_N_DT0_LUT_BINS: int = 4
_N_SIGMA_LUT_BINS: int = 8
_N_ZETA_LUT_BINS: int = 4
_LUT_SAMPLES: int = 48

_MIN_SIGMA: float = 0.08
_MIN_CAUSAL_DT: float = 1e-9
_MAX_HEAD_CENTROID_ERR_SP: float = 0.024


def make_motor_rng(
    seed: int,
    sys_idx: int = 0,
    event_idx: int = 0,
    sub_key: str = "default",
) -> np.random.Generator:
    """Create an independent deterministic child RNG for motor kinematics."""
    token = f"{int(seed)}|motor_kinematics|{int(sys_idx)}|{int(event_idx)}|{sub_key}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=16).digest()
    entropy = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def erf_as(x: Any) -> np.ndarray:
    """Vectorized pure-NumPy Abramowitz-Stegun 7.1.26 rational erf (|err| <= 1.5e-7).

    Enforces exact oddness ``erf(-x) == -erf(x)`` via ``np.copysign``.
    """
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        (
            (((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
            - 0.284496736
        )
        * t
        + 0.254829592
    ) * t
    pos_erf = 1.0 - poly * np.exp(-ax * ax)
    pos_erf = np.where(ax == 0.0, 0.0, np.clip(pos_erf, 0.0, 1.0))
    return np.copysign(pos_erf, arr)


def _trapezoid_weights(t: np.ndarray) -> np.ndarray:
    """Compute non-negative trapezoidal quadrature weights matching ``t``."""
    n = len(t)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    dt = np.maximum(np.diff(t), 0.0)
    w = np.empty(n, dtype=np.float64)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    if n > 2:
        w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    return w


def sigma_lognormal_pulses(
    t: np.ndarray,
    t0: Any,
    mu: Any,
    sigma: Any,
    theta_s: Any = 0.0,
    theta_e: Any = 0.0,
    *,
    normalize_discrete: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate batched Plamondon lognormal pulses over ``(N_pulses, T)``.

    Args:
        t: Monotonic 1D time array of shape ``(T,)``.
        t0, mu, sigma: Per-pulse arrays or scalars broadcastable to ``(N_pulses,)``.
        theta_s, theta_e: Start/end stroke angles per pulse (radians).
        normalize_discrete: When True, normalize each pulse so discrete
            ``sum_k Lambda_i[k] * dt_k == 1.0`` (trapezoidal ``dt_k`` weights).

    Returns:
        ``(lam, theta)`` arrays of shape ``(N_pulses, T)`` with strict causality:
        for ``t <= t0_i``, ``lam[i, k] == 0.0`` and ``theta[i, k] == theta_s[i]``.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    t0_arr = np.atleast_1d(np.asarray(t0, dtype=np.float64))
    mu_arr = np.atleast_1d(np.asarray(mu, dtype=np.float64))
    sig_arr = np.maximum(np.atleast_1d(np.asarray(sigma, dtype=np.float64)), _MIN_SIGMA)
    ths_arr = np.atleast_1d(np.asarray(theta_s, dtype=np.float64))
    the_arr = np.atleast_1d(np.asarray(theta_e, dtype=np.float64))
    n_pulses = int(max(len(t0_arr), len(mu_arr), len(sig_arr), len(ths_arr), len(the_arr)))

    t0_b = np.broadcast_to(t0_arr, (n_pulses,))[:, None]
    mu_b = np.broadcast_to(mu_arr, (n_pulses,))[:, None]
    sig_b = np.broadcast_to(sig_arr, (n_pulses,))[:, None]
    ths_b = np.broadcast_to(ths_arr, (n_pulses,))[:, None]
    the_b = np.broadcast_to(the_arr, (n_pulses,))[:, None]

    raw_dt = t_arr[None, :] - t0_b
    active = raw_dt > _MIN_CAUSAL_DT
    dt_safe = np.maximum(raw_dt, _MIN_CAUSAL_DT)
    z = (np.log(dt_safe) - mu_b) / sig_b

    lam = np.where(
        active,
        np.exp(-0.5 * z * z) / (dt_safe * sig_b * SQRT_2PI),
        0.0,
    )
    lam = np.where(np.isfinite(lam), np.maximum(lam, 0.0), 0.0)

    cdf = np.where(active, 0.5 * (1.0 + erf_as(z / SQRT_2)), 0.0)
    cdf = np.where(np.isfinite(cdf), np.clip(cdf, 0.0, 1.0), 0.0)
    theta = ths_b + (the_b - ths_b) * cdf

    if normalize_discrete and len(t_arr) >= 2:
        dt_w = _trapezoid_weights(t_arr)[None, :]
        mass = np.sum(lam * dt_w, axis=1, keepdims=True)
        valid_mass = mass > 1e-12
        lam = np.where(valid_mass, lam / np.where(valid_mass, mass, 1.0), 0.0)

    return lam, theta


def sigma_lognormal_trajectory(
    t: np.ndarray,
    t0: Sequence[float] | np.ndarray,
    mu: Sequence[float] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    amplitude: Sequence[float] | np.ndarray,
    theta_s: Sequence[float] | np.ndarray,
    theta_e: Sequence[float] | np.ndarray,
    *,
    start_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a vectorized 2D Sigma-Lognormal trajectory and speed profile.

    Returns ``(pts (T, 2), speed (T,), lam (N_pulses, T))``.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    amp = np.atleast_1d(np.asarray(amplitude, dtype=np.float64))
    lam, theta = sigma_lognormal_pulses(t_arr, t0, mu, sigma, theta_s, theta_e, normalize_discrete=True)
    amp_b = np.broadcast_to(amp, (lam.shape[0],))[:, None]

    vx = np.sum(amp_b * lam * np.cos(theta), axis=0)
    vy = np.sum(amp_b * lam * np.sin(theta), axis=0)
    speed = np.hypot(vx, vy)

    pts = np.empty((len(t_arr), 2), dtype=np.float64)
    pts[0, 0] = float(start_xy[0])
    pts[0, 1] = float(start_xy[1])
    if len(t_arr) >= 2:
        dt_seg = np.maximum(np.diff(t_arr), 0.0)
        pts[1:, 0] = pts[0, 0] + np.cumsum(0.5 * (vx[:-1] + vx[1:]) * dt_seg)
        pts[1:, 1] = pts[0, 1] + np.cumsum(0.5 * (vy[:-1] + vy[1:]) * dt_seg)
    return pts, speed, lam


def pin_endpoints_affine(
    pts: np.ndarray,
    target_start: np.ndarray | Sequence[float],
    target_end: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Apply endpoint-affine pinning so open-stroke chord endpoints match targets exactly."""
    arr = np.asarray(pts, dtype=np.float64).copy()
    p0 = np.asarray(target_start, dtype=np.float64).reshape(2)
    p1 = np.asarray(target_end, dtype=np.float64).reshape(2)
    if len(arr) == 0:
        return np.vstack((p0, p1))
    if len(arr) == 1:
        return p0.reshape(1, 2).copy()

    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(np.sum(seg_lens))
    if not math.isfinite(total) or total <= 1e-12:
        u = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
        return (1.0 - u)[:, None] * p0[None, :] + u[:, None] * p1[None, :]
    u = np.concatenate(([0.0], np.cumsum(seg_lens))) / total
    err0 = p0 - arr[0]
    err1 = p1 - arr[-1]
    arr += (1.0 - u)[:, None] * err0[None, :] + u[:, None] * err1[None, :]
    arr[0] = p0
    arr[-1] = p1
    return arr


def project_zero_mean_centroid(
    pts: np.ndarray,
    target_center: np.ndarray | Sequence[float],
    *,
    max_shift_from_origin: Optional[float] = None,
) -> np.ndarray:
    """Translate closed/loop points so their centroid matches ``target_center``."""
    arr = np.asarray(pts, dtype=np.float64).copy()
    if len(arr) == 0:
        return arr
    tgt = np.asarray(target_center, dtype=np.float64).reshape(2)
    cur = np.mean(arr, axis=0)
    delta = tgt - cur
    if max_shift_from_origin is not None:
        lim = max(0.0, float(max_shift_from_origin))
        delta = np.clip(delta, -lim, lim)
    return arr + delta[None, :]


def make_speed_width_profile(
    pts: np.ndarray,
    speed_t: np.ndarray,
    beta: float = 0.25,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build arc-length-aligned inverse-speed width multiplier callable.

    Formula: ``w_mult_t = clip(max(speed_norm, 0.28) ** (-beta), 0.72, 1.38)``
    with ``beta in [0.15, 0.35]``, mapped from time samples onto cumulative
    normalized arc-length ``s_norm``.
    """
    beta_c = float(np.clip(beta, 0.15, 0.35))
    spd = np.asarray(speed_t, dtype=np.float64).reshape(-1)
    spd = np.where(np.isfinite(spd), np.maximum(spd, 0.0), 0.0)
    pos = spd[spd > 1e-9]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    speed_norm = spd / max(med, 1e-9)
    w_mult_t = np.clip(np.maximum(speed_norm, 0.28) ** (-beta_c), 0.72, 1.38)

    pts_arr = np.asarray(pts, dtype=np.float64)
    if len(pts_arr) < 2 or len(w_mult_t) != len(pts_arr):
        val = float(np.mean(w_mult_t)) if len(w_mult_t) > 0 else 1.0
        return lambda u_arr, v=val: np.full_like(np.asarray(u_arr, dtype=np.float64), v, dtype=np.float64)

    diffs = np.diff(pts_arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if not math.isfinite(total) or total <= 1e-9:
        val = float(np.mean(w_mult_t))
        return lambda u_arr, v=val: np.full_like(np.asarray(u_arr, dtype=np.float64), v, dtype=np.float64)

    s_norm = np.clip(cum / total, 0.0, 1.0)
    s_norm[-1] = 1.0

    def _profile(u_arclen: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u_arclen, dtype=np.float64), 0.0, 1.0)
        return np.interp(u, s_norm, w_mult_t)

    return _profile


def _zoh_transition_coeffs(omega_n: float, zeta: float, dt: float) -> Tuple[float, float, float, float]:
    """Exact analytical Zero-Order Hold (ZOH) 2x2 transition matrix for ``(e, v)``.

    Governs ``x'' + 2*zeta*omega_n*x' + omega_n^2*(x - u) = 0`` over constant input ``u``.
    Unconditionally stable for all finite ``omega_n > 0, dt > 0, zeta > 0``.
    """
    wn = float(omega_n)
    z = float(zeta)
    h = float(dt)
    if wn <= 0.0 or h <= 0.0:
        return 1.0, 0.0, 0.0, 1.0

    if z <= 0.0:
        # Undamped boundary guard: clamp lightly damped so spectral radius < 1
        z = 1e-3

    alpha = z * wn
    exp_arg = -alpha * h
    if z < 1.0 - 1e-6:
        # Underdamped exact closed form
        if exp_arg < -700.0:
            return 0.0, 0.0, 0.0, 0.0
        wd = wn * math.sqrt(max(1e-12, 1.0 - z * z))
        e_fac = math.exp(exp_arg)
        c = math.cos(wd * h)
        s = math.sin(wd * h)
        a00 = e_fac * (c + (alpha / wd) * s)
        a01 = e_fac * (s / wd)
        a10 = e_fac * (-(wn * wn / wd) * s)
        a11 = e_fac * (c - (alpha / wd) * s)
        return a00, a01, a10, a11

    if z <= 1.0 + 1e-6:
        # Critically damped exact closed form
        if exp_arg < -700.0:
            return 0.0, 0.0, 0.0, 0.0
        e_fac = math.exp(exp_arg)
        wh = wn * h
        a00 = e_fac * (1.0 + wh)
        a01 = e_fac * h
        a10 = e_fac * (-(wn * wn) * h)
        a11 = e_fac * (1.0 - wh)
        return a00, a01, a10, a11

    # Overdamped exact closed form (both roots strictly negative -> zero overflow)
    rad = wn * math.sqrt(z * z - 1.0)
    r1 = -alpha + rad  # < 0
    r2 = -alpha - rad  # < 0
    e1 = math.exp(max(-700.0, r1 * h)) if r1 * h > -700.0 else 0.0
    e2 = math.exp(max(-700.0, r2 * h)) if r2 * h > -700.0 else 0.0
    inv_diff = 1.0 / (r1 - r2)
    a00 = (r1 * e2 - r2 * e1) * inv_diff
    a01 = (e1 - e2) * inv_diff
    a10 = r1 * r2 * (e2 - e1) * inv_diff
    a11 = (r1 * e1 - r2 * e2) * inv_diff
    return a00, a01, a10, a11


def zoh_spring_damper_filter(
    waypoints: np.ndarray,
    omega_n: float = 18.0,
    zeta: float = 0.65,
    dt: float = 0.02,
    *,
    pin_endpoints: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter a 1D/2D waypoint trajectory via exact analytical ZOH spring-damper.

    Returns ``(filtered_pts, velocities)`` matching ``waypoints.shape``.
    Unconditionally stable for any finite ``(omega_n, dt, zeta)``.
    """
    arr = np.asarray(waypoints, dtype=np.float64)
    if arr.size == 0 or len(arr) <= 1:
        return arr.copy(), np.zeros_like(arr)

    wn = float(omega_n) if math.isfinite(omega_n) else 18.0
    z = float(zeta) if math.isfinite(zeta) else 0.65
    h = float(dt) if math.isfinite(dt) else 0.02
    if wn <= 0.0 or h <= 0.0:
        return arr.copy(), np.zeros_like(arr)

    was_1d = arr.ndim == 1
    pts = arr[:, None] if was_1d else arr
    n_pts = len(pts)

    a00, a01, a10, a11 = _zoh_transition_coeffs(wn, z, h)

    out = np.empty_like(pts)
    vel = np.empty_like(pts)
    x = pts[0].copy()
    v = np.zeros(pts.shape[1], dtype=np.float64)
    out[0] = x
    vel[0] = v

    for k in range(n_pts - 1):
        u = pts[k + 1]
        e = x - u
        x_next = u + a00 * e + a01 * v
        v_next = a10 * e + a11 * v
        x = x_next
        v = v_next
        out[k + 1] = x
        vel[k + 1] = v

    if pin_endpoints and not was_1d and pts.shape[1] == 2:
        out = pin_endpoints_affine(out, pts[0], pts[-1])
    elif pin_endpoints:
        u_par = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[:, None]
        out = out + (1.0 - u_par) * (pts[0] - out[0])[None, :] + u_par * (pts[-1] - out[-1])[None, :]
        out[0] = pts[0]
        out[-1] = pts[-1]

    if was_1d:
        return out[:, 0], vel[:, 0]
    return out, vel


def _quantize_bin(val: float, lo: float, hi: float, n_bins: int) -> int:
    if n_bins <= 1:
        return 0
    frac = float(np.clip((float(val) - lo) / max(1e-9, hi - lo), 0.0, 1.0))
    return min(n_bins - 1, int(frac * n_bins))


def _bin_center(idx: int, lo: float, hi: float, n_bins: int) -> float:
    return lo + (idx + 0.5) / max(1, n_bins) * (hi - lo)


@lru_cache(maxsize=_N_DT0_LUT_BINS * _N_SIGMA_LUT_BINS * _N_ZETA_LUT_BINS)
def _unit_open_stroke_lut(dt0_idx: int, sigma_idx: int, zeta_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached unit-chord Sigma-Lognormal + ZOH template (max 128 entries).

    Returns read-only ``(progress_u (T,), lateral_bow (T,), speed_norm (T,))``.
    """
    dt0 = _bin_center(dt0_idx, 0.06, 0.42, _N_DT0_LUT_BINS)
    sigma = _bin_center(sigma_idx, 0.12, 0.48, _N_SIGMA_LUT_BINS)
    zeta = _bin_center(zeta_idx, 0.45, 0.85, _N_ZETA_LUT_BINS)

    t = np.linspace(0.0, 1.0, _LUT_SAMPLES, dtype=np.float64)
    # Two slightly overlapping ballistic pulses forming a smooth natural stroke
    t0_arr = np.array([0.0, 0.25 + 0.55 * dt0], dtype=np.float64)
    mu_arr = np.array([-1.05, -1.25], dtype=np.float64)
    sig_arr = np.array([sigma, max(_MIN_SIGMA, sigma * 0.90)], dtype=np.float64)
    amp_arr = np.array([0.62, 0.38], dtype=np.float64)
    ths_arr = np.array([0.04, -0.05], dtype=np.float64)
    the_arr = np.array([-0.03, 0.03], dtype=np.float64)

    raw_pts, raw_spd, _ = sigma_lognormal_trajectory(
        t, t0_arr, mu_arr, sig_arr, amp_arr, ths_arr, the_arr, start_xy=(0.0, 0.0)
    )
    pinned = pin_endpoints_affine(raw_pts, (0.0, 0.0), (1.0, 0.0))
    # Light analytical ZOH smoothing for natural wrist damping
    omega_n = 18.0 + 10.0 * (1.0 - zeta)
    filt, _ = zoh_spring_damper_filter(pinned, omega_n=omega_n, zeta=zeta, dt=1.0 / (_LUT_SAMPLES - 1), pin_endpoints=True)
    prog_u = np.clip(filt[:, 0], 0.0, 1.0)
    # Enforce monotonic progression for stable polyline interpolation
    prog_u = np.maximum.accumulate(prog_u)
    prog_u[0] = 0.0
    prog_u[-1] = 1.0
    lat_bow = filt[:, 1].copy()
    lat_bow[0] = 0.0
    lat_bow[-1] = 0.0

    pos = raw_spd[raw_spd > 1e-9]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    spd_norm = raw_spd / max(med, 1e-9)

    for arr in (prog_u, lat_bow, spd_norm):
        arr.setflags(write=False)
    return prog_u, lat_bow, spd_norm


def _resolve_cfg_params(cfg: Optional[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    c = cfg if isinstance(cfg, dict) else {}
    dt0 = float(np.clip(c.get("motor_overlap_dt0", 0.22), 0.06, 0.42))
    sigma = float(np.clip(c.get("motor_sigma", 0.26), _MIN_SIGMA, 0.55))
    zeta = float(np.clip(c.get("motor_damping_zeta", 0.65), 0.45, 0.85))
    beta = float(np.clip(c.get("width_beta", 0.25), 0.15, 0.35))
    return dt0, sigma, zeta, beta


def _resample_to_max_step(pts: np.ndarray, speed: np.ndarray, max_step_px: float) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure consecutive segments satisfy ``seg_len <= max_step_px`` for fast-path drawing."""
    if len(pts) < 2 or max_step_px <= 0.0:
        return pts, speed
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    max_seg = float(np.max(seg_lens))
    if max_seg <= max_step_px:
        return pts, speed
    total = float(np.sum(seg_lens))
    if total <= 1e-9:
        return pts, speed
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    n_out = min(2048, max(len(pts), int(math.ceil(total / max(0.35, max_step_px))) + 1))
    s_eval = np.linspace(0.0, total, n_out, dtype=np.float64)
    ox = np.interp(s_eval, cum, pts[:, 0])
    oy = np.interp(s_eval, cum, pts[:, 1])
    ospd = np.interp(s_eval, cum, speed)
    out = np.column_stack((ox, oy))
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out, ospd


def synthesize_open_stroke(
    pts: np.ndarray,
    cfg: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
    *,
    pin_endpoints: bool = True,
    beta: Optional[float] = None,
    max_bow_px: Optional[float] = None,
    max_step_px: Optional[float] = None,
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Synthesize an open handwritten stroke (stem, beam, flag, accidental) with Sigma-Lognormal + ZOH."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or len(pts_arr) < 2:
        return pts_arr.copy(), (lambda u: np.ones_like(np.asarray(u, dtype=np.float64)))
    finite = np.all(np.isfinite(pts_arr), axis=1)
    if not np.all(finite):
        pts_arr = pts_arr[finite]
    if len(pts_arr) < 2:
        return pts_arr.copy(), (lambda u: np.ones_like(np.asarray(u, dtype=np.float64)))

    dt0, sigma, zeta, cfg_beta = _resolve_cfg_params(cfg)
    eff_beta = cfg_beta if beta is None else float(np.clip(beta, 0.15, 0.35))

    dt0_idx = _quantize_bin(dt0, 0.06, 0.42, _N_DT0_LUT_BINS)
    sig_idx = _quantize_bin(sigma, 0.12, 0.48, _N_SIGMA_LUT_BINS)
    zet_idx = _quantize_bin(zeta, 0.45, 0.85, _N_ZETA_LUT_BINS)
    prog_u, lat_bow, spd_norm = _unit_open_stroke_lut(dt0_idx, sig_idx, zet_idx)

    bow_sign = 1.0
    bow_scale = 1.0
    if rng is not None:
        bow_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        bow_scale = float(rng.uniform(0.65, 1.35))

    if len(pts_arr) == 2:
        p0, p1 = pts_arr[0], pts_arr[1]
        d = p1 - p0
        length = float(math.hypot(d[0], d[1]))
        if length <= 1e-9:
            return pts_arr.copy(), (lambda u: np.ones_like(np.asarray(u, dtype=np.float64)))
        nx, ny = -d[1] / length, d[0] / length
        amp_px = min(length * 0.045, 1.8) * bow_scale
        if max_bow_px is not None:
            amp_px = min(amp_px, max(0.0, float(max_bow_px)))
        raw_bow = lat_bow
        b_peak = float(np.max(np.abs(raw_bow)))
        bow_norm = (raw_bow / b_peak) if b_peak > 1e-9 else raw_bow
        offset = bow_sign * amp_px * bow_norm
        out_pts = p0[None, :] + prog_u[:, None] * d[None, :] + offset[:, None] * np.array([[nx, ny]])
        out_spd = spd_norm.copy()
        if pin_endpoints:
            out_pts = pin_endpoints_affine(out_pts, p0, p1)
    else:
        diffs = np.diff(pts_arr, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        total = float(np.sum(seg_lens))
        if total <= 1e-9:
            return pts_arr.copy(), (lambda u: np.ones_like(np.asarray(u, dtype=np.float64)))
        cum = np.concatenate(([0.0], np.cumsum(seg_lens))) / total
        target_s = prog_u
        sampled_x = np.interp(target_s, cum, pts_arr[:, 0])
        sampled_y = np.interp(target_s, cum, pts_arr[:, 1])
        sampled = np.column_stack((sampled_x, sampled_y))
        omega_n = 22.0 + 14.0 * (1.0 - zeta)
        out_pts, _ = zoh_spring_damper_filter(
            sampled,
            omega_n=omega_n,
            zeta=zeta,
            dt=1.0 / max(1, len(sampled) - 1),
            pin_endpoints=pin_endpoints,
        )
        out_spd = spd_norm.copy()

    if max_step_px is not None:
        out_pts, out_spd = _resample_to_max_step(out_pts, out_spd, max_step_px)
    wp = make_speed_width_profile(out_pts, out_spd, beta=eff_beta)
    return out_pts, wp


def synthesize_slur_stroke(
    pts: np.ndarray,
    cfg: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
    *,
    beta: Optional[float] = None,
    max_step_px: Optional[float] = None,
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Synthesize a slur/tie curve modulated by Sigma-Lognormal velocity and analytical ZOH."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or len(pts_arr) < 2:
        return pts_arr.copy(), (lambda u: np.ones_like(np.asarray(u, dtype=np.float64)))

    dt0, sigma, zeta, cfg_beta = _resolve_cfg_params(cfg)
    eff_beta = cfg_beta if beta is None else float(np.clip(beta, 0.15, 0.35))

    dt0_idx = _quantize_bin(dt0, 0.06, 0.42, _N_DT0_LUT_BINS)
    sig_idx = _quantize_bin(sigma, 0.12, 0.48, _N_SIGMA_LUT_BINS)
    zet_idx = _quantize_bin(zeta, 0.45, 0.85, _N_ZETA_LUT_BINS)
    prog_u, _, spd_norm = _unit_open_stroke_lut(dt0_idx, sig_idx, zet_idx)

    diffs = np.diff(pts_arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(np.sum(seg_lens))
    if total <= 1e-9:
        return pts_arr.copy(), (lambda u: np.ones_like(np.asarray(u, dtype=np.float64)))
    cum = np.concatenate(([0.0], np.cumsum(seg_lens))) / total

    # Evaluate input slur curve along Sigma-Lognormal arc-length timing
    sx = np.interp(prog_u, cum, pts_arr[:, 0])
    sy = np.interp(prog_u, cum, pts_arr[:, 1])
    sampled = np.column_stack((sx, sy))

    omega_n = 20.0 + 12.0 * (1.0 - zeta)
    out_pts, _ = zoh_spring_damper_filter(
        sampled,
        omega_n=omega_n,
        zeta=zeta,
        dt=1.0 / max(1, len(sampled) - 1),
        pin_endpoints=True,
    )
    out_spd = spd_norm.copy()
    if rng is not None:
        # Subtle micro-asymmetry in ballistic peak timing/speed
        skew = float(rng.uniform(-0.12, 0.12))
        u_lin = np.linspace(0.0, 1.0, len(out_spd), dtype=np.float64)
        out_spd = np.maximum(0.05, out_spd * (1.0 + skew * (0.5 - u_lin)))

    if max_step_px is not None:
        out_pts, out_spd = _resample_to_max_step(out_pts, out_spd, max_step_px)
    wp = make_speed_width_profile(out_pts, out_spd, beta=eff_beta)
    return out_pts, wp


def synthesize_cursive_notehead_stem_loop(
    hx: float,
    ny: float,
    sp: float,
    stem_dir: int,
    stem_len: float,
    cfg: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
    *,
    attach_frac: float = 0.52,
    stem_slant_dx: float = 0.0,
    size_scale: float = 1.0,
    aspect: float = 1.0,
    angle_deg: float = -24.0,
    max_step_px: Optional[float] = None,
) -> Dict[str, Any]:
    """Synthesize a single continuous ``"9"`` (stem down) or ``"d"`` (stem up) ballistic stroke.

    Only the notehead subarc centroid is re-centered and hard-clamped within
    ``+-0.024 * sp`` of ``(hx, ny)`` so pitch accuracy is strictly preserved.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    dt0, sigma, zeta, cfg_beta = _resolve_cfg_params(cfg)
    sdir = 1 if int(stem_dir) >= 0 else -1
    edge_sign = 1.0 if sdir == 1 else -1.0

    rx = float(sp) * 0.34 * float(size_scale) * float(np.clip(aspect ** 0.35, 0.78, 1.25))
    ry = float(sp) * 0.23 * float(size_scale) / float(np.clip(aspect ** 0.25, 0.80, 1.25))
    rot = math.radians(float(angle_deg) + float(rng.uniform(-6.0, 6.0)))
    ct, st = math.cos(rot), math.sin(rot)

    # Tight inward-spiraling loop so heavy single-stroke pass fills solid notehead cleanly
    n_head = 32
    # Start opposite stem side and sweep smoothly into the stem-attachment edge
    start_phi = 0.0 if sdir == 1 else math.pi
    turns = float(rng.uniform(1.18, 1.42))
    phis = np.linspace(start_phi, start_phi - sdir * turns * 2.0 * math.pi, n_head, dtype=np.float64)
    # Spirals inward gently then back out to rim at stem edge
    u_h = np.linspace(0.0, 1.0, n_head, dtype=np.float64)
    rad_env = 0.96 - 0.54 * np.sin(math.pi * np.clip(u_h * 1.15, 0.0, 1.0)) + 0.14 * (u_h ** 2)
    lx = rx * rad_env * np.cos(phis)
    ly = ry * rad_env * np.sin(phis)
    hx_arc = hx + lx * ct - ly * st
    hy_arc = ny + lx * st + ly * ct
    head_pts = np.column_stack((hx_arc, hy_arc))

    # Strictly re-center ONLY the notehead subarc centroid onto (hx, ny)
    head_pts = project_zero_mean_centroid(head_pts, (hx, ny))

    # Stem departure point anchored cleanly to notehead edge
    stem_x = float(hx) + edge_sign * float(sp) * float(attach_frac)
    stem_start_y = float(ny) + (-sdir) * (ry * 0.15)
    tip_x = stem_x + float(stem_slant_dx)
    tip_y = float(ny) - float(sdir) * max(float(sp) * 1.8, float(stem_len))

    # Smooth transition + ballistic stem driven by Sigma-Lognormal overlap timing
    n_stem = 24
    u_s = np.linspace(0.0, 1.0, n_stem, dtype=np.float64)
    dt0_idx = _quantize_bin(dt0, 0.06, 0.42, _N_DT0_LUT_BINS)
    sig_idx = _quantize_bin(sigma, 0.12, 0.48, _N_SIGMA_LUT_BINS)
    zet_idx = _quantize_bin(zeta, 0.45, 0.85, _N_ZETA_LUT_BINS)
    prog_u, lat_bow, spd_norm = _unit_open_stroke_lut(dt0_idx, sig_idx, zet_idx)
    s_prog = np.interp(u_s, np.linspace(0.0, 1.0, len(prog_u)), prog_u)
    s_bow = np.interp(u_s, np.linspace(0.0, 1.0, len(lat_bow)), lat_bow)
    s_spd = np.interp(u_s, np.linspace(0.0, 1.0, len(spd_norm)), spd_norm)

    # Blend last head point seamlessly into stem anchor using 3-point transition
    p_trans_0 = head_pts[-1]
    p_trans_1 = np.array([stem_x, stem_start_y], dtype=np.float64)
    p_trans_2 = np.array([stem_x + 0.06 * stem_slant_dx, stem_start_y - sdir * 0.18 * sp], dtype=np.float64)
    t_tr = np.linspace(0.25, 1.0, 4, dtype=np.float64)
    trans_pts = (
        ((1.0 - t_tr) ** 2)[:, None] * p_trans_0[None, :]
        + (2.0 * (1.0 - t_tr) * t_tr)[:, None] * p_trans_1[None, :]
        + (t_tr ** 2)[:, None] * p_trans_2[None, :]
    )

    bow_amp = min(0.10 * sp, 1.5) * (1.0 if float(rng.random()) < 0.5 else -1.0)
    b_peak = float(np.max(np.abs(s_bow)))
    bow_vec = (s_bow / b_peak) * bow_amp if b_peak > 1e-9 else np.zeros_like(s_bow)
    stem_pts = np.column_stack((
        p_trans_2[0] + (tip_x - p_trans_2[0]) * s_prog + bow_vec,
        p_trans_2[1] + (tip_y - p_trans_2[1]) * s_prog,
    ))
    stem_pts[-1, 0] = tip_x
    stem_pts[-1, 1] = tip_y

    full_pts = np.vstack((head_pts, trans_pts, stem_pts[1:]))
    stem_start_idx = len(head_pts) + len(trans_pts) - 1

    # Gentle ZOH smoothing on transition + stem while keeping notehead subarc centroid clamped
    head_slice = slice(0, n_head)
    raw_head_centroid = np.mean(full_pts[head_slice], axis=0)
    corr = np.array([hx, ny], dtype=np.float64) - raw_head_centroid
    err_lim = _MAX_HEAD_CENTROID_ERR_SP * float(sp)
    if abs(corr[0]) > err_lim or abs(corr[1]) > err_lim:
        # Re-center the head subarc strictly onto (hx, ny) without pulling the stem tip off target
        full_pts[head_slice] += corr[None, :]
    head_centroid = np.mean(full_pts[head_slice], axis=0)
    dx_err = float(np.clip(head_centroid[0] - hx, -err_lim, err_lim))
    dy_err = float(np.clip(head_centroid[1] - ny, -err_lim, err_lim))
    if abs(float(head_centroid[0] - hx) - dx_err) > 1e-12 or abs(float(head_centroid[1] - ny) - dy_err) > 1e-12:
        full_pts[head_slice, 0] -= float(head_centroid[0] - hx) - dx_err
        full_pts[head_slice, 1] -= float(head_centroid[1] - ny) - dy_err
        head_centroid = np.mean(full_pts[head_slice], axis=0)

    # Width profile: heavy solid fill along notehead loop (3.5x stem_w), tapering smoothly to 1.0x along stem
    n_total = len(full_pts)
    diffs = np.diff(full_pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = max(1e-9, float(cum[-1]))
    s_norm = np.clip(cum / total_len, 0.0, 1.0)
    s_norm[-1] = 1.0

    head_end_s = float(s_norm[min(n_head - 1, n_total - 1)])
    trans_end_s = float(s_norm[min(stem_start_idx, n_total - 1)])
    head_gain = 3.50
    stem_spd_mult = np.clip(np.maximum(s_spd, 0.28) ** (-cfg_beta), 0.78, 1.24)
    # Build per-point width multipliers aligned to s_norm
    wp_arr = np.ones(n_total, dtype=np.float64)
    wp_arr[:n_head] = head_gain
    n_tr_pts = max(1, stem_start_idx - n_head + 1)
    if stem_start_idx >= n_head:
        u_blend = np.linspace(0.0, 1.0, n_tr_pts, dtype=np.float64)
        smooth_b = u_blend * u_blend * (3.0 - 2.0 * u_blend)
        wp_arr[n_head : stem_start_idx + 1] = head_gain + (float(stem_spd_mult[0]) - head_gain) * smooth_b
    tail_len = n_total - stem_start_idx
    if tail_len > 1:
        wp_arr[stem_start_idx:] = np.interp(
            np.linspace(0.0, 1.0, tail_len, dtype=np.float64),
            np.linspace(0.0, 1.0, len(stem_spd_mult), dtype=np.float64),
            stem_spd_mult,
        )
    # Slight smooth roll-off over first stem segment so loop->stem looks continuous
    wp_arr = np.clip(wp_arr, 0.72, 3.50)

    if max_step_px is not None and max_step_px > 0.0:
        max_seg = float(np.max(seg_lens)) if len(seg_lens) > 0 else 0.0
        if max_seg > max_step_px:
            n_out = min(2048, max(n_total, int(math.ceil(total_len / max(0.35, max_step_px))) + 1))
            s_eval = np.linspace(0.0, total_len, n_out, dtype=np.float64)
            fx = np.interp(s_eval, cum, full_pts[:, 0])
            fy = np.interp(s_eval, cum, full_pts[:, 1])
            fwp = np.interp(s_eval / total_len, s_norm, wp_arr)
            full_pts = np.column_stack((fx, fy))
            # Remap stem_start_idx & head_slice to resampled indices
            head_end_idx = int(np.searchsorted(s_eval / total_len, head_end_s, side="right"))
            head_end_idx = max(2, min(len(full_pts) - 2, head_end_idx))
            head_slice = slice(0, head_end_idx)
            stem_start_idx = int(np.searchsorted(s_eval / total_len, trans_end_s, side="left"))
            stem_start_idx = max(head_end_idx, min(len(full_pts) - 2, stem_start_idx))
            # Re-verify head centroid after resampling
            hc = np.mean(full_pts[head_slice], axis=0)
            full_pts[head_slice] += (np.array([hx, ny], dtype=np.float64) - hc)[None, :]
            head_centroid = np.mean(full_pts[head_slice], axis=0)
            diffs = np.diff(full_pts, axis=0)
            seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
            cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
            total_len = max(1e-9, float(cum[-1]))
            s_norm = np.clip(cum / total_len, 0.0, 1.0)
            s_norm[-1] = 1.0
            wp_arr = np.clip(fwp, 0.72, 3.50)

    def _width_profile(u_arclen: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u_arclen, dtype=np.float64), 0.0, 1.0)
        return np.interp(u, s_norm, wp_arr)

    return {
        "pts": full_pts,
        "head_slice": head_slice,
        "stem_start": int(stem_start_idx),
        "stem_x": float(stem_x),
        "tip_x": float(full_pts[-1, 0]),
        "tip_y": float(full_pts[-1, 1]),
        "head_cx": float(head_centroid[0]),
        "head_cy": float(head_centroid[1]),
        "width_profile": _width_profile,
        "rx": float(rx),
        "ry": float(ry),
    }


def is_style_excluded_from_motor_kinematics(style: Dict[str, Any]) -> bool:
    """Return True when ``style`` belongs to a profile excluded from motor kinematics."""
    if bool(style.get("is_tablet_stylus", False)):
        return True
    if bool(style.get("exact_archetype", False)):
        return True
    if bool(style.get("dense_archival", False)):
        return True
    if bool(style.get("hairline_ink_mode")):
        return True
    ink_contrast = str(style.get("ink_contrast_mode") or "").strip().lower()
    if ink_contrast == "dark_staff_faint_pencil" or bool(style.get("dark_staff_faint_pencil", False)):
        return True
    name_l = str(style.get("name") or "").strip().lower()
    if "dark_staff_faint_pencil" in name_l:
        return True
    if bool(style.get("is_jazz_leadsheet", False)):
        return True
    for key in ("base_style_name", "modern_preset", "name"):
        val = str(style.get(key) or "").strip().lower()
        if val.startswith("jazz_leadsheet"):
            return True
    return False


def resolve_page_motor_kinematics(
    style: Dict[str, Any],
    seed: int,
    motor_physics_prob: float = 0.0,
) -> Dict[str, Any]:
    """Resolve page-level motor-kinematics configuration and ``micro_v6`` provenance.

    Short-circuits immediately when ``motor_physics_prob <= 0.0`` without touching any RNG.
    """
    prob = float(np.clip(float(motor_physics_prob or 0.0), 0.0, 1.0))
    if prob <= 0.0:
        return {
            "enabled": False,
            "active": False,
            "excluded": False,
            "mode": "off",
            "micro_v6_fields": {},
        }

    if is_style_excluded_from_motor_kinematics(style):
        return {
            "enabled": True,
            "active": False,
            "excluded": True,
            "mode": "off",
            "micro_v6_fields": {"motor_physics_mode": "off"},
        }

    rng = make_motor_rng(seed, sys_idx=-1, event_idx=-1, sub_key="page_resolve")
    if float(rng.random()) >= prob:
        return {
            "enabled": True,
            "active": False,
            "excluded": False,
            "mode": "off",
            "micro_v6_fields": {"motor_physics_mode": "off"},
        }

    mode = MOTOR_PHYSICS_MODES[int(rng.integers(0, len(MOTOR_PHYSICS_MODES)))]
    dt0_bin = MOTOR_BINS[int(rng.integers(0, len(MOTOR_BINS)))]
    sigma_bin = MOTOR_BINS[int(rng.integers(0, len(MOTOR_BINS)))]
    zeta_bin = MOTOR_BINS[int(rng.integers(0, len(MOTOR_BINS)))]

    dt0 = float(rng.uniform(*DT0_BIN_RANGES[dt0_bin]))
    sigma = float(rng.uniform(*SIGMA_BIN_RANGES[sigma_bin]))
    zeta = float(rng.uniform(*ZETA_BIN_RANGES[zeta_bin]))
    beta = float(rng.uniform(0.15, 0.35))

    return {
        "enabled": True,
        "active": True,
        "excluded": False,
        "mode": mode,
        "motor_overlap_dt0": dt0,
        "motor_sigma": sigma,
        "motor_damping_zeta": zeta,
        "motor_dt0_bin": dt0_bin,
        "motor_sigma_bin": sigma_bin,
        "motor_zeta_bin": zeta_bin,
        "width_beta": beta,
        "micro_v6_fields": {
            "motor_physics_mode": mode,
            "motor_dt0_bin": dt0_bin,
            "motor_sigma_bin": sigma_bin,
            "motor_zeta_bin": zeta_bin,
        },
    }


__all__ = [
    "DT0_BIN_RANGES",
    "MOTOR_BINS",
    "MOTOR_PHYSICS_MODES",
    "SIGMA_BIN_RANGES",
    "ZETA_BIN_RANGES",
    "erf_as",
    "is_style_excluded_from_motor_kinematics",
    "make_motor_rng",
    "pin_endpoints_affine",
    "project_zero_mean_centroid",
    "resolve_page_motor_kinematics",
    "sigma_lognormal_pulses",
    "sigma_lognormal_trajectory",
    "synthesize_cursive_notehead_stem_loop",
    "synthesize_open_stroke",
    "synthesize_slur_stroke",
    "zoh_spring_damper_filter",
    "make_speed_width_profile",
]
