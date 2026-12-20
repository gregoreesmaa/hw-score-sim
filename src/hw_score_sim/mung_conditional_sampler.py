"""Biomechanical pen-motor layout offset sampler & multi-knot B-spline staff curves.

Provides:
- ``BiomechanicalMotorSampler`` (backward-compatible alias
  ``EmpiricalMungConditionalSampler``): samples correlated handwritten layout
  offsets (``stem_len_sp``, ``accidental_x_offset_sp``, ``beam_junction_gap_sp``,
  ``chord_tilt_sp``, ``note_col_gap_sp``, ``pitch_y_slop_sp``) conditioned on
  local score context ``(stem_dir, beam_count, staff_step, chord_size,
  local_density, scribe_era)`` grounded in clean-room biomechanical pen-motor
  physics (Fitts's speed-accuracy coupling, ballistic pen-lift undershoot,
  wrist pronation/supination roll, and visual ledger-line anchoring) together
  with public engraving manual priors (standard octave stem spans, accidental
  clearances, and multi-beam extensions) while strictly enforcing
  ``hw-score-sim``'s hard ``±0.17 * sp`` pitch-slop clamp and monotonic
  non-overlapping collision clamps.
- ``build_bspline_staff_y`` & ``build_bspline_staff_evaluator``: smooth
  multi-knot clamped cubic B-spline staff centerline generator for realistic
  multi-inflection freehand wander, strictly bounded via the B-spline convex
  hull property so adjacent staves never collide.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

# Hard safety & collision invariants matching hw-score-sim renderer / styles bounds.
HARD_PITCH_SLOP_MAX_SP: float = 0.17
MIN_NOTE_COL_GAP_SP: float = 0.85
MAX_NOTE_COL_GAP_SP: float = 3.20
MIN_ACCIDENTAL_X_OFFSET_SP: float = 0.92
MAX_ACCIDENTAL_X_OFFSET_SP: float = 1.85
MIN_STEM_LEN_SP: float = 2.15
MAX_STEM_LEN_SP: float = 5.50
MAX_BEAM_JUNCTION_GAP_SP: float = 0.32
MAX_CHORD_TILT_SP: float = 0.32
MAX_BSPLINE_AMPLITUDE_SP: float = 0.85

# Offset ordering inside the correlated 6D Gaussian latent vector:
# [stem_len_sp, accidental_x_offset_sp, beam_junction_gap_sp,
#  chord_tilt_sp, note_col_gap_sp, pitch_y_slop_sp]
OFFSET_KEYS: tuple[str, ...] = (
    "stem_len_sp",
    "accidental_x_offset_sp",
    "beam_junction_gap_sp",
    "chord_tilt_sp",
    "note_col_gap_sp",
    "pitch_y_slop_sp",
)

# Strictly SPD 6x6 biomechanical motor-coupling correlation matrix:
# Fitts's speed-accuracy coupling in hurried/dense pen execution links tighter
# horizontal note/accidental spacing with shorter vertical stem excursion,
# ballistic pen-lift beam-junction gaps, and higher pitch/chord-roll scatter.
_LATENT_CORR_MATRIX: np.ndarray = np.array(
    [
        [1.00, 0.20, -0.25, 0.00, 0.30, -0.05],
        [0.20, 1.00, -0.22, -0.10, 0.42, -0.08],
        [-0.25, -0.22, 1.00, 0.18, -0.30, 0.15],
        [0.00, -0.10, 0.18, 1.00, -0.10, 0.22],
        [0.30, 0.42, -0.30, -0.10, 1.00, -0.12],
        [-0.05, -0.08, 0.15, 0.22, -0.12, 1.00],
    ],
    dtype=np.float64,
)
_LATENT_CHOLESKY_L: np.ndarray = np.linalg.cholesky(_LATENT_CORR_MATRIX)

CANONICAL_ERAS: tuple[str, ...] = (
    "baroque",
    "classical",
    "romantic",
    "early_20c",
    "jazz",
    "modern",
    "archival",
)

_ERA_PARAMS: dict[str, dict[str, float]] = {
    "baroque": {
        "stem_mult": 0.95,
        "acc_shift": 0.06,
        "gap_mult": 0.65,
        "tilt_mult": 0.75,
        "col_shift": 0.10,
        "slop_mult": 0.85,
        "jitter_mult": 0.88,
    },
    "archival": {
        "stem_mult": 0.96,
        "acc_shift": 0.05,
        "gap_mult": 0.85,
        "tilt_mult": 0.85,
        "col_shift": 0.05,
        "slop_mult": 1.05,
        "jitter_mult": 0.98,
    },
    "classical": {
        "stem_mult": 0.99,
        "acc_shift": 0.00,
        "gap_mult": 0.90,
        "tilt_mult": 0.95,
        "col_shift": 0.05,
        "slop_mult": 0.90,
        "jitter_mult": 0.92,
    },
    "romantic": {
        "stem_mult": 1.04,
        "acc_shift": -0.03,
        "gap_mult": 1.15,
        "tilt_mult": 1.15,
        "col_shift": -0.05,
        "slop_mult": 1.15,
        "jitter_mult": 1.12,
    },
    "early_20c": {
        "stem_mult": 1.00,
        "acc_shift": -0.02,
        "gap_mult": 1.10,
        "tilt_mult": 1.05,
        "col_shift": 0.00,
        "slop_mult": 1.00,
        "jitter_mult": 1.02,
    },
    "jazz": {
        "stem_mult": 0.97,
        "acc_shift": -0.06,
        "gap_mult": 1.35,
        "tilt_mult": 1.25,
        "col_shift": -0.08,
        "slop_mult": 1.20,
        "jitter_mult": 1.16,
    },
    "modern": {
        "stem_mult": 1.01,
        "acc_shift": 0.02,
        "gap_mult": 0.75,
        "tilt_mult": 0.80,
        "col_shift": 0.04,
        "slop_mult": 0.70,
        "jitter_mult": 0.80,
    },
}


def normalize_scribe_era(scribe_era: Optional[str]) -> str:
    """Map any ``SCRIBE_STYLES`` era label to a canonical conditional era bucket."""
    if not scribe_era:
        return "classical"
    raw = str(scribe_era).strip().lower()
    if any(k in raw for k in ("jazz", "swing", "bebop", "bop", "blues", "tango", "brazilian", "afrobeat", "funk")):
        return "jazz"
    if any(k in raw for k in ("baroque", "renaissance", "medieval")):
        return "baroque"
    if "archival" in raw:
        return "archival"
    if any(k in raw for k in ("romantic", "impressionist", "19c")):
        return "romantic"
    if any(k in raw for k in ("1920s", "early_20c", "20c_nordic", "mid_century", "golden_age", "folk_traditional")):
        return "early_20c"
    if any(k in raw for k in ("modern", "contemporary", "avant_garde", "1990s", "late_20c")):
        return "modern"
    if "classical" in raw:
        return "classical"
    return "classical"


def _normalize_stem_dir(stem_dir: int | str) -> int:
    """Normalize ``stem_dir`` to ``+1`` (up) or ``-1`` (down)."""
    if isinstance(stem_dir, bool):
        return 1 if stem_dir else -1
    if isinstance(stem_dir, (int, np.integer)):
        iv = int(stem_dir)
        if iv in (1, -1):
            return iv
        raise ValueError(f"stem_dir must be +1 or -1, got {stem_dir!r}")
    if isinstance(stem_dir, str):
        s = stem_dir.strip().lower()
        if s in ("up", "u", "+1", "1"):
            return 1
        if s in ("down", "d", "-1"):
            return -1
    raise ValueError(f"stem_dir must be +1/'up' or -1/'down', got {stem_dir!r}")


def _resolve_rng(
    rng: Optional[np.random.Generator | int],
    fallback: Optional[np.random.Generator],
) -> np.random.Generator:
    """Resolve an explicit Generator, integer seed, or instance fallback."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if rng is not None:
        raise TypeError(f"rng must be numpy.random.Generator or int, got {type(rng).__name__}")
    if fallback is not None:
        return fallback
    return np.random.default_rng(0)


def clamp_monotonic_note_xs(
    xs: Sequence[float],
    bar_x0: float,
    bar_x1: float,
    sp: float,
    min_gap_sp: float = MIN_NOTE_COL_GAP_SP,
) -> list[float]:
    """Clamp horizontal note positions to ``[bar_x0, bar_x1]`` with monotonic non-collision.

    Guarantees ``bar_x0 <= x[0] < x[1] < ... < x[n-1] <= bar_x1`` and
    ``x[i+1] - x[i] >= min(min_gap_sp * sp, feasible_gap)`` when ``n >= 2``.
    """
    n = len(xs)
    if n == 0:
        return []
    if bar_x1 <= bar_x0:
        raise ValueError(f"bar_x1 ({bar_x1}) must be greater than bar_x0 ({bar_x0})")
    if sp <= 0.0:
        raise ValueError(f"sp must be positive, got {sp}")

    arr = np.asarray(xs, dtype=np.float64).copy()
    x_min = float(bar_x0)
    x_max = float(bar_x1)
    if n == 1:
        return [float(np.clip(arr[0], x_min, x_max))]

    usable_w = max(x_max - x_min, 1e-6)
    max_feasible_gap = (usable_w * 0.96) / float(n - 1)
    min_gap = float(min(max(float(min_gap_sp) * float(sp), 1e-4), max_feasible_gap))

    arr[0] = max(arr[0], x_min)
    for i in range(1, n):
        if arr[i] < arr[i - 1] + min_gap:
            arr[i] = arr[i - 1] + min_gap

    arr[-1] = min(arr[-1], x_max)
    for i in range(n - 2, -1, -1):
        if arr[i] > arr[i + 1] - min_gap:
            arr[i] = arr[i + 1] - min_gap

    if arr[0] < x_min:
        arr = np.linspace(x_min, x_max, n, dtype=np.float64)

    return [float(v) for v in arr]


class BiomechanicalMotorSampler:
    """Clean-room biomechanical pen-motor sampler for correlated handwritten layout offsets.

    Grounded in pen-arm kinematic coupling (Fitts's speed-accuracy trade-off,
    ballistic pen-lift undershoot, wrist pronation/supination roll) and public
    engraving manual priors (octave stem baseline, ledger compaction, multi-beam
    clearance, accidental stagger). Conditioned on local musical context:
      - ``stem_dir``: ``+1`` (stem up) or ``-1`` (stem down)
      - ``beam_count``: ``0`` (unbeamed) or ``1..N`` (number of beams)
      - ``staff_step``: diatonic step index on a 5-line staff (``0..8`` inside
        staff, ``4`` = middle line; ``< 0`` or ``> 8`` on ledger lines)
      - ``chord_size``: number of noteheads in the chord (``>= 1``)
      - ``local_density``: normalized horizontal crowding in ``[0.0, 1.0]``
      - ``scribe_era``: scribe historical/genre era string

    Every sample uses a shared 6x6 Cholesky motor-coupling matrix so offsets
    co-vary realistically while enforcing ``±0.17 * sp`` vertical pitch-slop
    and monotonic non-collision bounds.
    """

    def __init__(
        self,
        rng: Optional[np.random.Generator | int] = None,
        *,
        seed: Optional[int] = None,
    ) -> None:
        if rng is not None and seed is not None:
            raise ValueError("Provide either rng or seed, not both")
        if seed is not None:
            self.rng: Optional[np.random.Generator] = np.random.default_rng(int(seed))
        elif rng is not None:
            self.rng = _resolve_rng(rng, None)
        else:
            self.rng = None

    @staticmethod
    def normalize_era(scribe_era: Optional[str]) -> str:
        """Normalize any scribe era label into a canonical era bucket."""
        return normalize_scribe_era(scribe_era)

    def conditional_moments(
        self,
        stem_dir: int | str = 1,
        beam_count: int = 0,
        staff_step: int | float = 4,
        chord_size: int = 1,
        local_density: float = 0.35,
        scribe_era: Optional[str] = "classical",
    ) -> dict[str, tuple[float, float]]:
        """Return biomechanical conditional ``(mean, std)`` for each offset in ``sp`` units."""
        s_dir = _normalize_stem_dir(stem_dir)
        b_cnt = int(beam_count)
        if b_cnt < 0:
            raise ValueError(f"beam_count must be >= 0, got {beam_count}")
        c_sz = int(chord_size)
        if c_sz < 1:
            raise ValueError(f"chord_size must be >= 1, got {chord_size}")

        d = float(np.clip(float(local_density), 0.0, 1.0))
        step_f = float(staff_step)
        ledger_dist = max(0.0, -step_f, step_f - 8.0)

        era_key = normalize_scribe_era(scribe_era)
        ep = _ERA_PARAMS[era_key]
        jit = ep["jitter_mult"]

        # 1. stem_len_sp: direction-conditional base (up ~3.88 sp, down ~3.52 sp -> [3.3, 4.2] sp),
        # shortened on ledger lines, extended for multi-beams, compressed slightly under crowding.
        stem_base = 3.88 if s_dir == 1 else 3.52
        beam_adj = -0.04 if b_cnt == 1 else (0.24 * min(b_cnt - 1, 4) if b_cnt >= 2 else 0.0)
        ledger_adj = -0.11 * min(ledger_dist, 6.0)
        chord_adj = -0.06 * min(c_sz - 1, 4)
        dens_adj = -0.14 * d
        stem_mean = (stem_base + beam_adj + ledger_adj + chord_adj + dens_adj) * ep["stem_mult"]
        stem_std = ((0.27 if s_dir == 1 else 0.25) + 0.04 * d) * jit

        # 2. accidental_x_offset_sp: compressed in dense bars, pushed out slightly for chords.
        acc_mean = 1.42 - 0.34 * d + 0.05 * min(c_sz - 1, 4) + ep["acc_shift"]
        acc_std = (0.11 + 0.07 * d) * jit

        # 3. beam_junction_gap_sp: zero if unbeamed; otherwise grows with density & multi-beams.
        if b_cnt == 0:
            gap_mean = 0.0
            gap_std = 0.0
        else:
            gap_mean = (0.020 + 0.075 * d + 0.015 * min(b_cnt - 1, 3)) * ep["gap_mult"]
            gap_std = (0.028 + 0.035 * d) * jit

        # 4. chord_tilt_sp: zero for single notes; signed roll/stagger for multi-note chords.
        if c_sz <= 1:
            tilt_mean = 0.0
            tilt_std = 0.0
        else:
            tilt_mean = float(s_dir) * (0.025 + 0.015 * min(c_sz - 2, 4)) * (1.0 - 0.35 * d) * ep["tilt_mult"]
            tilt_std = (0.055 + 0.025 * min(c_sz - 2, 4)) * (1.0 - 0.20 * d) * ep["tilt_mult"]

        # 5. note_col_gap_sp: strongly compressed in dense bars, strictly >= 0.85 sp on sample.
        col_mean = 2.45 - 1.35 * d - 0.08 * min(b_cnt, 3) + 0.06 * min(c_sz - 1, 3) + ep["col_shift"]
        col_std = max(0.08, (0.22 - 0.10 * d) * jit)

        # 6. pitch_y_slop_sp: zero-mean vertical slop, variance grows with crowding & ledger distance.
        slop_mean = 0.0
        slop_std = (0.028 + 0.042 * d + 0.008 * min(ledger_dist, 4)) * ep["slop_mult"]

        return {
            "stem_len_sp": (float(stem_mean), float(stem_std)),
            "accidental_x_offset_sp": (float(acc_mean), float(acc_std)),
            "beam_junction_gap_sp": (float(gap_mean), float(gap_std)),
            "chord_tilt_sp": (float(tilt_mean), float(tilt_std)),
            "note_col_gap_sp": (float(col_mean), float(col_std)),
            "pitch_y_slop_sp": (float(slop_mean), float(slop_std)),
        }

    def sample(
        self,
        stem_dir: int | str = 1,
        beam_count: int = 0,
        staff_step: int | float = 4,
        chord_size: int = 1,
        local_density: float = 0.35,
        scribe_era: Optional[str] = "classical",
        *,
        rng: Optional[np.random.Generator | int] = None,
    ) -> dict[str, float]:
        """Sample correlated handwritten layout offsets in ``sp`` units.

        Strictly enforces ``abs(pitch_y_slop_sp) <= 0.17``,
        ``note_col_gap_sp >= 0.85``, and ``accidental_x_offset_sp >= 0.92``.
        """
        eff_rng = _resolve_rng(rng, self.rng)
        moments = self.conditional_moments(
            stem_dir=stem_dir,
            beam_count=beam_count,
            staff_step=staff_step,
            chord_size=chord_size,
            local_density=local_density,
            scribe_era=scribe_era,
        )

        # Draw 6D correlated standard normal latent z = L @ eps
        eps = eff_rng.standard_normal(6)
        z = _LATENT_CHOLESKY_L @ eps

        means = np.array([moments[k][0] for k in OFFSET_KEYS], dtype=np.float64)
        stds = np.array([moments[k][1] for k in OFFSET_KEYS], dtype=np.float64)
        raw = means + stds * z

        b_cnt = int(beam_count)
        c_sz = int(chord_size)

        stem_len_sp = float(np.clip(raw[0], MIN_STEM_LEN_SP, MAX_STEM_LEN_SP))
        accidental_x_offset_sp = float(np.clip(raw[1], MIN_ACCIDENTAL_X_OFFSET_SP, MAX_ACCIDENTAL_X_OFFSET_SP))
        if b_cnt == 0:
            beam_junction_gap_sp = 0.0
        else:
            gap_val = float(raw[2])
            beam_junction_gap_sp = 0.0 if gap_val < 0.01 else float(np.clip(gap_val, 0.0, MAX_BEAM_JUNCTION_GAP_SP))
        if c_sz <= 1:
            chord_tilt_sp = 0.0
        else:
            chord_tilt_sp = float(np.clip(raw[3], -MAX_CHORD_TILT_SP, MAX_CHORD_TILT_SP))
        note_col_gap_sp = float(np.clip(raw[4], MIN_NOTE_COL_GAP_SP, MAX_NOTE_COL_GAP_SP))
        pitch_y_slop_sp = float(np.clip(raw[5], -HARD_PITCH_SLOP_MAX_SP, HARD_PITCH_SLOP_MAX_SP))

        return {
            "stem_len_sp": stem_len_sp,
            "accidental_x_offset_sp": accidental_x_offset_sp,
            "beam_junction_gap_sp": beam_junction_gap_sp,
            "chord_tilt_sp": chord_tilt_sp,
            "note_col_gap_sp": note_col_gap_sp,
            "pitch_y_slop_sp": pitch_y_slop_sp,
        }

    def sample_sequence(
        self,
        contexts: Sequence[dict[str, Any]],
        *,
        rng: Optional[np.random.Generator | int] = None,
    ) -> list[dict[str, float]]:
        """Sample a sequence of conditional layout offset dicts for consecutive events."""
        eff_rng = _resolve_rng(rng, self.rng)
        return [
            self.sample(
                stem_dir=ctx.get("stem_dir", 1),
                beam_count=ctx.get("beam_count", 0),
                staff_step=ctx.get("staff_step", 4),
                chord_size=ctx.get("chord_size", 1),
                local_density=ctx.get("local_density", 0.35),
                scribe_era=ctx.get("scribe_era", "classical"),
                rng=eff_rng,
            )
            for ctx in contexts
        ]


# Backward-compatible alias for earlier imports.
EmpiricalMungConditionalSampler = BiomechanicalMotorSampler


def _eval_clamped_cubic_bspline(
    u: np.ndarray,
    ctrl_y: np.ndarray,
    knots: np.ndarray,
) -> np.ndarray:
    """Evaluate a 1D clamped cubic (degree p=3) B-spline at parameter ``u in [0, 1]``."""
    p = 3
    n_ctrl = int(ctrl_y.shape[0])
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    u_flat = u_arr.reshape(-1)
    n_pts = u_flat.shape[0]
    m_knots = int(knots.shape[0])  # n_ctrl + p + 1

    # Degree 0 basis functions: B[i, :] = 1 on [knots[i], knots[i+1])
    b = np.zeros((m_knots - 1, n_pts), dtype=np.float64)
    right_mask = u_flat >= 1.0
    for i in range(m_knots - 1):
        t0, t1 = knots[i], knots[i + 1]
        if t1 > t0:
            in_span = (u_flat >= t0) & (u_flat < t1)
            b[i, in_span] = 1.0
    b[n_ctrl - 1, right_mask] = 1.0

    # Cox-de Boor upward recursion for degrees k = 1..p
    for k in range(1, p + 1):
        b_next = np.zeros((m_knots - 1 - k, n_pts), dtype=np.float64)
        for i in range(m_knots - 1 - k):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            if d1 > 0.0:
                b_next[i] += ((u_flat - knots[i]) / d1) * b[i]
            if d2 > 0.0:
                b_next[i] += ((knots[i + k + 1] - u_flat) / d2) * b[i + 1]
        b = b_next

    out = ctrl_y @ b[:n_ctrl]
    return out.reshape(u_arr.shape)


def build_bspline_staff_evaluator(
    x0: float,
    x1: float,
    y_base: float,
    sp: float,
    rng: np.random.Generator | int,
    n_knots: int = 5,
    amplitude_sp: float = 0.45,
) -> Callable[[float | np.ndarray], float | np.ndarray]:
    """Build a smooth multi-knot clamped cubic B-spline staff centerline evaluator.

    Returns ``y_fn(x)`` supporting scalar or array ``x``. Control offsets are
    sampled inside ``[-max_dev, +max_dev]`` where ``max_dev = min(amplitude_sp,
    MAX_BSPLINE_AMPLITUDE_SP) * sp``. By the convex hull property of clamped
    B-splines, ``abs(y_fn(x) - y_base) <= max_dev`` holds everywhere while
    preserving ``C^2`` smoothness.
    """
    if float(x1) <= float(x0):
        raise ValueError(f"x1 ({x1}) must be greater than x0 ({x0})")
    if float(sp) <= 0.0:
        raise ValueError(f"sp must be positive, got {sp}")
    if int(n_knots) < 2:
        raise ValueError(f"n_knots must be >= 2, got {n_knots}")
    if float(amplitude_sp) < 0.0:
        raise ValueError(f"amplitude_sp must be >= 0, got {amplitude_sp}")

    eff_rng = _resolve_rng(rng, None)
    n_bp = int(n_knots)
    p = 3
    breakpoints = np.linspace(0.0, 1.0, n_bp, dtype=np.float64)
    knots = np.concatenate((np.zeros(p, dtype=np.float64), breakpoints, np.ones(p, dtype=np.float64)))
    n_ctrl = n_bp + 2  # len(knots) - p - 1

    eff_amp_sp = min(float(amplitude_sp), MAX_BSPLINE_AMPLITUDE_SP)
    max_dev = eff_amp_sp * float(sp)

    if max_dev <= 0.0:
        ctrl_y = np.full(n_ctrl, float(y_base), dtype=np.float64)
    else:
        # Combine multi-frequency freehand hand-wander with per-knot jitter so
        # multi-knot curves reliably express multi-inflection curvature.
        idx_u = np.linspace(0.0, 1.0, n_ctrl, dtype=np.float64)
        freq1 = float(eff_rng.uniform(0.9, 1.6))
        phase1 = float(eff_rng.uniform(0.0, 2.0 * np.pi))
        freq2 = float(eff_rng.uniform(1.8, 3.2))
        phase2 = float(eff_rng.uniform(0.0, 2.0 * np.pi))
        wave = (
            0.55 * np.sin(2.0 * np.pi * freq1 * idx_u + phase1)
            + 0.30 * np.sin(2.0 * np.pi * freq2 * idx_u + phase2)
            + eff_rng.normal(0.0, 0.32, size=n_ctrl)
        )
        # Scale peak control displacement cleanly within [-max_dev, +max_dev]
        peak = float(np.max(np.abs(wave)))
        target_scale = float(eff_rng.uniform(0.65, 1.0)) * max_dev
        if peak > 1e-9:
            dc = wave * (target_scale / peak)
        else:
            dc = np.zeros(n_ctrl, dtype=np.float64)
        dc = np.clip(dc, -max_dev, max_dev)
        ctrl_y = float(y_base) + dc

    x0_f = float(x0)
    inv_span = 1.0 / max(float(x1) - x0_f, 1e-9)

    def y_fn(x: float | np.ndarray) -> float | np.ndarray:
        is_scalar = np.ndim(x) == 0
        x_arr = np.asarray(x, dtype=np.float64)
        u = (x_arr - x0_f) * inv_span
        vals = _eval_clamped_cubic_bspline(u, ctrl_y, knots)
        if is_scalar:
            return float(vals)
        return vals

    return y_fn


def build_bspline_staff_y(
    x_coords: Sequence[float] | np.ndarray | float,
    y_base: float,
    sp: float,
    rng: np.random.Generator | int,
    n_knots: int = 5,
    amplitude_sp: float = 0.45,
) -> np.ndarray | float:
    """Generate smooth multi-knot clamped cubic B-spline staff centerline y-values.

    Args:
        x_coords: Horizontal x-coordinates along the staff (array-like or scalar).
        y_base: Nominal vertical centerline coordinate in pixels.
        sp: Staff space in pixels (``> 0``).
        rng: Caller-provided ``numpy.random.Generator`` (or integer seed).
        n_knots: Number of uniform parameter breakpoints across the staff (``>= 2``).
        amplitude_sp: Maximum vertical excursion in ``sp`` units (capped at
            ``MAX_BSPLINE_AMPLITUDE_SP = 0.85`` so adjacent staves never collide).

    Returns:
        ``np.ndarray`` (float64) matching ``x_coords`` shape, or ``float`` if
        ``x_coords`` is scalar.
    """
    is_scalar = np.ndim(x_coords) == 0
    x_arr = np.asarray(x_coords, dtype=np.float64)
    if x_arr.size == 0:
        return np.empty(x_arr.shape, dtype=np.float64)

    x0 = float(np.min(x_arr))
    x1 = float(np.max(x_arr))
    if x1 <= x0:
        # Degenerate single-point / constant x input: sample single bounded offset
        if float(sp) <= 0.0:
            raise ValueError(f"sp must be positive, got {sp}")
        if int(n_knots) < 2:
            raise ValueError(f"n_knots must be >= 2, got {n_knots}")
        if float(amplitude_sp) < 0.0:
            raise ValueError(f"amplitude_sp must be >= 0, got {amplitude_sp}")
        eff_rng = _resolve_rng(rng, None)
        max_dev = min(float(amplitude_sp), MAX_BSPLINE_AMPLITUDE_SP) * float(sp)
        dy = float(np.clip(eff_rng.uniform(-max_dev, max_dev), -max_dev, max_dev)) if max_dev > 0.0 else 0.0
        val = float(y_base) + dy
        return val if is_scalar else np.full(x_arr.shape, val, dtype=np.float64)

    y_fn = build_bspline_staff_evaluator(
        x0=x0,
        x1=x1,
        y_base=y_base,
        sp=sp,
        rng=rng,
        n_knots=n_knots,
        amplitude_sp=amplitude_sp,
    )
    return y_fn(float(x_arr) if is_scalar else x_arr)


__all__ = [
    "BiomechanicalMotorSampler",
    "CANONICAL_ERAS",
    "EmpiricalMungConditionalSampler",
    "HARD_PITCH_SLOP_MAX_SP",
    "MAX_ACCIDENTAL_X_OFFSET_SP",
    "MAX_BEAM_JUNCTION_GAP_SP",
    "MAX_BSPLINE_AMPLITUDE_SP",
    "MAX_CHORD_TILT_SP",
    "MAX_NOTE_COL_GAP_SP",
    "MAX_STEM_LEN_SP",
    "MIN_ACCIDENTAL_X_OFFSET_SP",
    "MIN_NOTE_COL_GAP_SP",
    "MIN_STEM_LEN_SP",
    "OFFSET_KEYS",
    "build_bspline_staff_evaluator",
    "build_bspline_staff_y",
    "clamp_monotonic_note_xs",
    "normalize_scribe_era",
]
