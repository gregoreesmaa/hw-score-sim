"""Stateless curriculum scribe sampler and composable ink/paper presets.

Provides:
- ``derive_seed``: pure stateless 64-bit BLAKE2b seed derivation so
  multiprocessing ``DataLoader`` workers produce bit-identical pixels
  regardless of worker count or shuffle order.
- ``DIFFICULTY_PRESETS``: 4 curriculum difficulty envelopes
  (``clean_copyist``, ``everyday``, ``wild_archive``, ``extreme_stress``)
  with exact numeric clamping bounds over ``styles.py`` keys.
- ``INK_PRESETS`` (8 named inks) and ``PAPER_PRESETS`` (6 named stocks)
  plus ``apply_ink_and_paper()`` for non-mutating composable overrides.
- ``ScribeSampler``: deterministic, curriculum-aware sampler with
  ``.sample(score_id, variant_idx=0)``, ``.set_preset()``, and
  ``.set_difficulty(0.0..1.0)``.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional, Sequence

import numpy as np

from .catalog import filter_styles, list_historical_styles
from .styles import (
    PAPER_TYPES,
    _NUMERIC_CLAMP_BOUNDS,
    _copy_style_dict,
    list_styles,
    sample_random_scribe,
    validate_style,
)

# ---------------------------------------------------------------------------
# Pure stateless 64-bit BLAKE2b seed derivation
# ---------------------------------------------------------------------------

_BLAKE2B_PERSON = b"hw_score_sim_v1"  # <= 16 bytes
DEFAULT_MODERN_ERA_RATIO: float = 0.55  # VARIANCE.md §3.1 target [0.50, 0.65]
MANIFOLD_MODES: tuple[str, ...] = ("archetype", "interp", "uncoupled")
MANIFOLD_PROBS: tuple[float, float, float] = (0.70, 0.20, 0.10)


def derive_seed(
    master_seed: int,
    score_id: str,
    variant_idx: int = 0,
    stage: str = "render",
) -> int:
    """Derive a deterministic, stateless 64-bit unsigned integer seed via BLAKE2b.

    Independent of process count, worker index, or dataset shuffle order.
    """
    if not isinstance(score_id, str):
        raise TypeError(f"score_id must be str, got {type(score_id).__name__}")
    if not isinstance(stage, str):
        raise TypeError(f"stage must be str, got {type(stage).__name__}")

    # Length-prefixed canonical encoding prevents boundary collisions across fields.
    stage_b = stage.encode("utf-8")
    score_b = score_id.encode("utf-8")
    payload = (
        f"{int(master_seed)}|".encode("ascii")
        + f"{len(stage_b)}:".encode("ascii")
        + stage_b
        + f"|{len(score_b)}:".encode("ascii")
        + score_b
        + f"|{int(variant_idx)}".encode("ascii")
    )
    digest = hashlib.blake2b(payload, digest_size=8, person=_BLAKE2B_PERSON).digest()
    return int.from_bytes(digest, "big")


# ---------------------------------------------------------------------------
# Composable Ink & Paper Presets
# ---------------------------------------------------------------------------

INK_PRESETS: dict[str, dict[str, Any]] = {
    "iron_gall_fresh": {
        "ink_rgb": (0.14, 0.12, 0.11),
        "staff_ink_rgb": (0.26, 0.22, 0.18),
        "ink_dropout": 0.06,
        "grain_strength": 0.10,
        "ink_var": 0.15,
        "ink_pooling": 0.28,
        "ink_feather": 0.14,
        "bleed_through": 0.14,
    },
    "iron_gall_oxidized_sepia": {
        "ink_rgb": (0.36, 0.25, 0.16),
        "staff_ink_rgb": (0.46, 0.36, 0.26),
        "ink_dropout": 0.18,
        "grain_strength": 0.18,
        "ink_var": 0.26,
        "ink_pooling": 0.30,
        "ink_feather": 0.22,
        "bleed_through": 0.20,
    },
    "india_black": {
        "ink_rgb": (0.05, 0.05, 0.06),
        "staff_ink_rgb": (0.20, 0.20, 0.22),
        "ink_dropout": 0.03,
        "grain_strength": 0.05,
        "ink_var": 0.07,
        "ink_pooling": 0.16,
        "ink_feather": 0.04,
        "bleed_through": 0.05,
    },
    "paris_violet": {
        "ink_rgb": (0.31, 0.18, 0.44),
        "staff_ink_rgb": (0.44, 0.33, 0.54),
        "ink_dropout": 0.11,
        "grain_strength": 0.12,
        "ink_var": 0.18,
        "ink_pooling": 0.18,
        "ink_feather": 0.16,
        "bleed_through": 0.11,
    },
    "soviet_ballpoint_blue": {
        "ink_rgb": (0.13, 0.20, 0.55),
        "staff_ink_rgb": (0.32, 0.36, 0.36),
        "nib_min_ratio": 0.90,
        "ink_dropout": 0.16,
        "grain_strength": 0.12,
        "ink_var": 0.18,
        "ink_pooling": 0.14,
        "ink_feather": 0.05,
        "bleed_through": 0.07,
    },
    "mahler_grease_blue": {
        "ink_rgb": (0.11, 0.27, 0.62),
        "staff_ink_rgb": (0.26, 0.25, 0.24),
        "nib_min_ratio": 0.66,
        "ink_dropout": 0.14,
        "grain_strength": 0.44,
        "ink_var": 0.24,
        "ink_pooling": 0.06,
        "ink_feather": 0.08,
        "bleed_through": 0.03,
    },
    "conductor_red": {
        "ink_rgb": (0.72, 0.14, 0.13),
        "staff_ink_rgb": (0.26, 0.26, 0.28),
        "ink_dropout": 0.12,
        "grain_strength": 0.34,
        "ink_var": 0.20,
        "ink_pooling": 0.06,
        "ink_feather": 0.06,
        "bleed_through": 0.04,
    },
    "hb_graphite": {
        "ink_rgb": (0.34, 0.35, 0.37),
        "staff_ink_rgb": (0.40, 0.40, 0.41),
        "nib_min_ratio": 0.80,
        "ink_dropout": 0.20,
        "grain_strength": 0.38,
        "ink_var": 0.25,
        "ink_pooling": 0.03,
        "ink_feather": 0.02,
        "bleed_through": 0.02,
    },
}

PAPER_PRESETS: dict[str, dict[str, Any]] = {
    "aged_rag": {
        "paper_type": "aged_rag",
        "paper_rgb": (0.89, 0.84, 0.72),
        "paper_grain": 0.11,
        "paper_mottle": 0.20,
    },
    "bright_white": {
        "paper_type": "bright_white",
        "paper_rgb": (0.97, 0.97, 0.96),
        "paper_grain": 0.03,
        "paper_mottle": 0.02,
    },
    "cream_manuscript": {
        "paper_type": "cream_manuscript",
        "paper_rgb": (0.94, 0.91, 0.84),
        "paper_grain": 0.065,
        "paper_mottle": 0.09,
    },
    "spiral_notebook": {
        "paper_type": "spiral_notebook",
        "paper_rgb": (0.95, 0.95, 0.92),
        "paper_grain": 0.05,
        "paper_mottle": 0.04,
    },
    "ozalid_blue": {
        "paper_type": "ozalid_blue",
        "paper_rgb": (0.87, 0.91, 0.94),
        "paper_grain": 0.07,
        "paper_mottle": 0.10,
    },
    "soviet_green_tint": {
        "paper_type": "soviet_green_tint",
        "paper_rgb": (0.88, 0.91, 0.85),
        "paper_grain": 0.085,
        "paper_mottle": 0.12,
    },
}

# Sanity check: all PAPER_PRESETS map cleanly onto styles.PAPER_TYPES
assert set(PAPER_PRESETS.keys()) == set(PAPER_TYPES)


def apply_ink_and_paper(
    style: dict[str, Any],
    *,
    ink: Optional[str] = None,
    paper: Optional[str] = None,
) -> dict[str, Any]:
    """Return a new validated style dict with optional ink and/or paper preset overrides.

    Does not mutate the input ``style`` dictionary.
    """
    if not isinstance(style, dict):
        raise TypeError(f"style must be a dict, got {type(style).__name__}")

    out = _copy_style_dict(style)
    suffix_parts: list[str] = []

    if ink is not None:
        if ink not in INK_PRESETS:
            valid = ", ".join(INK_PRESETS.keys())
            raise KeyError(f"Unknown ink preset {ink!r}. Valid presets: {valid}")
        out.update(INK_PRESETS[ink])
        suffix_parts.append(f"ink={ink}")

    if paper is not None:
        if paper not in PAPER_PRESETS:
            valid = ", ".join(PAPER_PRESETS.keys())
            raise KeyError(f"Unknown paper preset {paper!r}. Valid presets: {valid}")
        out.update(PAPER_PRESETS[paper])
        suffix_parts.append(f"paper={paper}")

    base_name = str(out.get("name", "custom_style"))
    new_name = f"{base_name}__{'_'.join(suffix_parts)}" if suffix_parts else base_name
    return validate_style(out, name=new_name)


# ---------------------------------------------------------------------------
# Curriculum Difficulty Presets (Exact Numeric Clamping Envelopes)
# ---------------------------------------------------------------------------

DIFFICULTY_ORDER: tuple[str, ...] = (
    "clean_copyist",
    "everyday",
    "wild_archive",
    "extreme_stress",
)

DIFFICULTY_PRESETS: dict[str, dict[str, Any]] = {
    "clean_copyist": {
        "description": "Fair-copy & publisher copyist regime: tight wobble, crisp ink, neat spacing.",
        "jitter": 0.08,
        "interpolate_prob": 0.35,
        "legibility_tiers": (1, 2),
        "bounds": {
            "stroke_scale": (0.75, 1.25),
            "wobble_px": (0.0, 0.90),
            "tremor_px": (0.0, 0.20),
            "ink_dropout": (0.0, 0.10),
            "grain_strength": (0.0, 0.16),
            "ink_var": (0.0, 0.16),
            "ink_pooling": (0.0, 0.28),
            "slant_deg": (-6.0, 12.0),
            "notehead_scale": (0.85, 1.15),
            "hollow_open_prob": (0.0, 0.22),
            "barline_overshoot_sp": (0.0, 0.28),
            "spacing_jitter": (0.08, 0.18),
            "bar_width_var": (0.10, 0.18),
            "end_bar_cram": (0.0, 0.14),
            "staff_curve_px": (0.0, 3.5),
            "staff_slope_deg": (-0.6, 0.6),
            "sp_jitter_frac": (0.0, 0.028),
            "paper_grain": (0.0, 0.09),
            "paper_mottle": (0.0, 0.12),
            "bleed_through": (0.0, 0.10),
            "eraser_smudge_prob": (0.0, 0.12),
            "margin_annotations_prob": (0.0, 0.35),
            "ink_feather": (0.0, 0.18),
            "split_nib_prob": (0.0, 0.10),
            "rastrum_wobble": (0.0, 1.0),
            "stain_prob": (0.0, 0.08),
            "notehead_aspect": (0.75, 1.30),
            "notehead_fill_density": (0.75, 1.20),
            "stem_length_scale": (0.88, 1.15),
            "beam_thickness_scale": (0.75, 1.30),
        },
    },
    "everyday": {
        "description": "Working musician, student, and rehearsal regime: moderate jitter and everyday wear.",
        "jitter": 0.16,
        "interpolate_prob": 0.65,
        "legibility_tiers": (1, 2, 3),
        "bounds": {
            "stroke_scale": (0.62, 1.50),
            "wobble_px": (0.0, 1.80),
            "tremor_px": (0.0, 0.55),
            "ink_dropout": (0.0, 0.24),
            "grain_strength": (0.0, 0.42),
            "ink_var": (0.0, 0.30),
            "ink_pooling": (0.0, 0.42),
            "slant_deg": (-10.0, 15.0),
            "notehead_scale": (0.72, 1.28),
            "hollow_open_prob": (0.0, 0.50),
            "barline_overshoot_sp": (0.0, 0.55),
            "spacing_jitter": (0.08, 0.32),
            "bar_width_var": (0.10, 0.28),
            "end_bar_cram": (0.0, 0.28),
            "staff_curve_px": (0.0, 7.5),
            "staff_slope_deg": (-1.3, 1.3),
            "sp_jitter_frac": (0.0, 0.055),
            "paper_grain": (0.0, 0.15),
            "paper_mottle": (0.0, 0.22),
            "bleed_through": (0.0, 0.18),
            "eraser_smudge_prob": (0.0, 0.55),
            "margin_annotations_prob": (0.0, 0.70),
            "ink_feather": (0.0, 0.40),
            "split_nib_prob": (0.0, 0.30),
            "rastrum_wobble": (0.0, 2.5),
            "stain_prob": (0.0, 0.30),
            "notehead_aspect": (0.50, 1.65),
            "notehead_fill_density": (0.55, 1.35),
            "stem_length_scale": (0.78, 1.30),
            "beam_thickness_scale": (0.60, 1.60),
        },
    },
    "wild_archive": {
        "description": "Full historical autograph, vernacular, and archival diversity across all 234 styles.",
        "jitter": 0.24,
        "interpolate_prob": 0.85,
        "legibility_tiers": (1, 2, 3, 4, 5),
        "bounds": {
            "stroke_scale": (0.50, 1.95),
            "wobble_px": (0.0, 3.10),
            "tremor_px": (0.0, 2.20),
            "ink_dropout": (0.0, 0.42),
            "grain_strength": (0.0, 0.62),
            "ink_var": (0.0, 0.45),
            "ink_pooling": (0.0, 0.62),
            "slant_deg": (-14.0, 18.0),
            "notehead_scale": (0.55, 1.40),
            "hollow_open_prob": (0.0, 0.85),
            "barline_overshoot_sp": (0.0, 0.85),
            "spacing_jitter": (0.08, 0.42),
            "bar_width_var": (0.10, 0.34),
            "end_bar_cram": (0.0, 0.38),
            "staff_curve_px": (0.0, 13.0),
            "staff_slope_deg": (-2.1, 2.1),
            "sp_jitter_frac": (0.0, 0.085),
            "paper_grain": (0.0, 0.22),
            "paper_mottle": (0.0, 0.32),
            "bleed_through": (0.0, 0.24),
            "eraser_smudge_prob": (0.0, 0.85),
            "margin_annotations_prob": (0.0, 0.90),
            "ink_feather": (0.0, 0.78),
            "split_nib_prob": (0.0, 0.75),
            "rastrum_wobble": (0.0, 4.8),
            "stain_prob": (0.0, 0.75),
            "notehead_aspect": (0.30, 2.00),
            "notehead_fill_density": (0.30, 1.45),
            "stem_length_scale": (0.68, 1.48),
            "beam_thickness_scale": (0.50, 1.95),
        },
    },
    "extreme_stress": {
        "description": "Adversarial OMR stress-test regime: full physics bounds, heavy jitter, degraded manuscripts.",
        "jitter": 0.35,
        "interpolate_prob": 0.95,
        "legibility_tiers": (3, 4, 5),
        "bounds": {
            "stroke_scale": (0.45, 2.20),
            "wobble_px": (0.60, 4.00),
            "tremor_px": (0.15, 3.50),
            "ink_dropout": (0.08, 0.55),
            "grain_strength": (0.10, 0.75),
            "ink_var": (0.12, 0.55),
            "ink_pooling": (0.05, 0.75),
            "slant_deg": (-14.0, 18.0),
            "notehead_scale": (0.50, 1.45),
            "hollow_open_prob": (0.15, 1.00),
            "barline_overshoot_sp": (0.20, 1.00),
            "spacing_jitter": (0.18, 0.45),
            "bar_width_var": (0.16, 0.35),
            "end_bar_cram": (0.12, 0.40),
            "staff_curve_px": (2.5, 16.0),
            "staff_slope_deg": (-2.5, 2.5),
            "sp_jitter_frac": (0.02, 0.10),
            "paper_grain": (0.05, 0.28),
            "paper_mottle": (0.08, 0.38),
            "bleed_through": (0.04, 0.25),
            "eraser_smudge_prob": (0.10, 1.00),
            "margin_annotations_prob": (0.0, 1.00),
            "ink_feather": (0.10, 1.00),
            "split_nib_prob": (0.05, 1.00),
            "rastrum_wobble": (0.8, 6.0),
            "stain_prob": (0.08, 1.00),
            "notehead_aspect": (0.25, 2.20),
            "notehead_fill_density": (0.25, 1.50),
            "stem_length_scale": (0.65, 1.55),
            "beam_thickness_scale": (0.45, 2.10),
        },
    },
}


def _interpolate_envelope(difficulty: float) -> tuple[float, float, dict[str, tuple[float, float]], tuple[int, ...]]:
    """Interpolate jitter, interpolate_prob, bounds, and legibility tiers for ``difficulty`` in [0, 1]."""
    d = float(difficulty)
    if not (0.0 <= d <= 1.0):
        raise ValueError(f"difficulty must be in [0.0, 1.0], got {difficulty}")

    scaled = d * (len(DIFFICULTY_ORDER) - 1)
    idx_lo = int(np.floor(scaled))
    idx_hi = min(len(DIFFICULTY_ORDER) - 1, idx_lo + 1)
    frac = scaled - idx_lo

    p_lo = DIFFICULTY_PRESETS[DIFFICULTY_ORDER[idx_lo]]
    p_hi = DIFFICULTY_PRESETS[DIFFICULTY_ORDER[idx_hi]]

    jitter = (1.0 - frac) * float(p_lo["jitter"]) + frac * float(p_hi["jitter"])
    interp_prob = (1.0 - frac) * float(p_lo["interpolate_prob"]) + frac * float(p_hi["interpolate_prob"])

    bounds: dict[str, tuple[float, float]] = {}
    for key, (lo_a, hi_a) in p_lo["bounds"].items():
        lo_b, hi_b = p_hi["bounds"][key]
        g_lo, g_hi = _NUMERIC_CLAMP_BOUNDS[key]
        lo = float(np.clip((1.0 - frac) * lo_a + frac * lo_b, g_lo, g_hi))
        hi = float(np.clip((1.0 - frac) * hi_a + frac * hi_b, lo, g_hi))
        bounds[key] = (lo, hi)

    tiers = p_hi["legibility_tiers"] if frac >= 0.5 else p_lo["legibility_tiers"]
    return jitter, interp_prob, bounds, tiers


def _clamp_style_to_bounds(style: dict[str, Any], bounds: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """Clamp all present numeric style keys into ``bounds`` and validate."""
    out = _copy_style_dict(style)
    for key, (lo, hi) in bounds.items():
        if key in out and out[key] is not None:
            v = float(out[key])
            out[key] = lo if v < lo else (hi if v > hi else v)
    return validate_style(out, name=str(out.get("name", "sampled_style")))


class ScribeSampler:
    """Stateless, curriculum-aware procedural scribe sampler for OMR training.

    Uses ``derive_seed`` (BLAKE2b 64-bit) so ``.sample(score_id, variant_idx)``
    is strictly independent of call history, worker count, or shuffle order.
    """

    def __init__(
        self,
        preset: str = "wild_archive",
        master_seed: int = 42,
        difficulty: Optional[float] = None,
        *,
        style_pool: Optional[Sequence[str]] = None,
        ink: Optional[str] = None,
        paper: Optional[str] = None,
        historical_clean: bool = False,
        era: Optional[str] = None,
        historical_era: bool = False,
        sepia_mode: Optional[str] = None,
        verso_bleed: Optional[float] = None,
        dense_landscape: bool = False,
        dense_archival: bool = False,
        archival_layout: Optional[str] = None,
        archival_diversity: bool = False,
        scan_ink: bool = False,
        scanner_margin_frac: Optional[float] = None,
        ink_contrast_mode: Optional[str] = None,
        scanner_border_prob: Optional[float] = None,
        bottom_blank_staves_prob: Optional[float] = None,
        archival_preset: Optional[str] = None,
        modern_era_ratio: Optional[float] = None,
        manifold_mode: Optional[str] = None,
    ) -> None:
        if preset not in DIFFICULTY_PRESETS:
            valid = ", ".join(DIFFICULTY_ORDER)
            raise KeyError(f"Unknown difficulty preset {preset!r}. Valid presets: {valid}")
        if difficulty is not None and not (0.0 <= float(difficulty) <= 1.0):
            raise ValueError(f"difficulty must be in [0.0, 1.0], got {difficulty}")
        if ink is not None and ink not in INK_PRESETS:
            valid = ", ".join(INK_PRESETS.keys())
            raise KeyError(f"Unknown ink preset {ink!r}. Valid presets: {valid}")
        if paper is not None and paper not in PAPER_PRESETS:
            valid = ", ".join(PAPER_PRESETS.keys())
            raise KeyError(f"Unknown paper preset {paper!r}. Valid presets: {valid}")
        if era is not None and era.strip().lower() not in ("all", "historical", "modern", "20c_21c"):
            raise ValueError(f"era must be 'all', 'historical', 'modern', or '20c_21c', got {era!r}")
        if modern_era_ratio is not None and not (0.0 <= float(modern_era_ratio) <= 1.0):
            raise ValueError(f"modern_era_ratio must be in [0.0, 1.0], got {modern_era_ratio}")
        if sepia_mode is not None and sepia_mode.strip().lower() not in ("none", "aged", "faint_thin"):
            raise ValueError(f"sepia_mode must be 'none', 'aged', or 'faint_thin', got {sepia_mode!r}")
        if ink_contrast_mode is not None and ink_contrast_mode.strip().lower() not in (
            "mixed", "bold", "faint_sepia", "pencil_hairline", "faint_sepia_bleed", "dark_staff_faint_pencil",
        ):
            raise ValueError(
                f"ink_contrast_mode must be 'mixed', 'bold', 'faint_sepia', 'pencil_hairline', 'faint_sepia_bleed', or 'dark_staff_faint_pencil', got {ink_contrast_mode!r}"
            )
        if archival_preset is not None and archival_preset.strip().lower() not in (
            "archival_v091", "v091_archival", "dense_quartet", "dense_archival", "faint_sepia_bleed",
        ):
            raise ValueError(
                f"archival_preset must be 'archival_v091', 'v091_archival', 'dense_quartet', 'dense_archival', or 'faint_sepia_bleed', got {archival_preset!r}"
            )
        if manifold_mode is not None and manifold_mode.strip().lower() not in MANIFOLD_MODES:
            raise ValueError(
                f"manifold_mode must be one of {MANIFOLD_MODES}, got {manifold_mode!r}"
            )
        self.manifold_mode: Optional[str] = manifold_mode.strip().lower() if manifold_mode is not None else None

        self.preset: str = preset
        self.master_seed: int = int(master_seed)
        self.difficulty: Optional[float] = float(difficulty) if difficulty is not None else None
        self._explicit_pool: Optional[tuple[str, ...]] = tuple(style_pool) if style_pool is not None else None
        if self._explicit_pool is not None and len(self._explicit_pool) == 0:
            raise ValueError("style_pool must be non-empty when provided")
        self.ink: Optional[str] = ink
        self.paper: Optional[str] = paper
        self.historical_clean: bool = bool(historical_clean)
        self.era: str = era.strip().lower() if era is not None else ("historical" if historical_era else "all")
        self.historical_era: bool = bool(historical_era or self.era == "historical")
        self.sepia_mode: Optional[str] = (
            sepia_mode.strip().lower() if sepia_mode is not None and sepia_mode.strip().lower() != "none" else None
        )
        self.verso_bleed: Optional[float] = float(np.clip(verso_bleed, 0.0, 0.30)) if verso_bleed is not None else None
        self.dense_landscape: bool = bool(dense_landscape)
        self.dense_archival: bool = bool(dense_archival)
        self.archival_layout: Optional[str] = (
            archival_layout.strip().lower() if archival_layout is not None else None
        )
        self.archival_diversity: bool = bool(archival_diversity)
        self.scan_ink: bool = bool(scan_ink)
        self.scanner_margin_frac: Optional[float] = (
            float(np.clip(scanner_margin_frac, 0.0, 0.08)) if scanner_margin_frac is not None else None
        )
        self.ink_contrast_mode: Optional[str] = (
            ink_contrast_mode.strip().lower() if ink_contrast_mode is not None else None
        )
        self.scanner_border_prob: Optional[float] = (
            float(np.clip(scanner_border_prob, 0.0, 1.0)) if scanner_border_prob is not None else None
        )
        self.bottom_blank_staves_prob: Optional[float] = (
            float(np.clip(bottom_blank_staves_prob, 0.0, 1.0)) if bottom_blank_staves_prob is not None else None
        )
        self.archival_preset: Optional[str] = (
            archival_preset.strip().lower() if archival_preset is not None else None
        )
        if self.archival_preset == "v091_archival":
            self.archival_preset = "archival_v091"
        if self.archival_preset is not None:
            if self.archival_preset == "faint_sepia_bleed":
                self.dense_archival = True
                if self.archival_layout is None:
                    self.archival_layout = "faint_sepia_bleed"
                if self.ink_contrast_mode is None:
                    self.ink_contrast_mode = "faint_sepia_bleed"
            else:
                self.archival_diversity = True
                self.scan_ink = True
                if self.ink_contrast_mode is None:
                    self.ink_contrast_mode = "mixed"
                if self.scanner_border_prob is None:
                    self.scanner_border_prob = 0.28
                if self.bottom_blank_staves_prob is None:
                    self.bottom_blank_staves_prob = 0.28
                if self.archival_preset == "dense_quartet" and self.archival_layout is None:
                    self.archival_layout = "dense_quartet"
                    self.dense_archival = True
                elif self.archival_preset == "dense_archival":
                    self.dense_archival = True

        # Resolve 20c-21c modern preset sampling ratio (§3.1 default 0.55 when era='all' & no archival lock)
        is_archival_locked = bool(
            self.historical_era
            or self.historical_clean
            or self.archival_preset is not None
            or self.archival_diversity
            or self.dense_archival
            or self.dense_landscape
            or self.archival_layout is not None
            or self.sepia_mode is not None
            or self._explicit_pool is not None
        )
        if modern_era_ratio is not None:
            self.modern_era_ratio: float = float(modern_era_ratio)
        elif self._explicit_pool is not None:
            self.modern_era_ratio = 0.0
        elif self.era in ("modern", "20c_21c"):
            self.modern_era_ratio = 1.0
        elif is_archival_locked:
            self.modern_era_ratio = 0.0
        else:
            self.modern_era_ratio = DEFAULT_MODERN_ERA_RATIO

    def set_preset(self, preset: str) -> ScribeSampler:
        """Switch to a named difficulty preset and clear any continuous difficulty override."""
        if preset not in DIFFICULTY_PRESETS:
            valid = ", ".join(DIFFICULTY_ORDER)
            raise KeyError(f"Unknown difficulty preset {preset!r}. Valid presets: {valid}")
        self.preset = preset
        self.difficulty = None
        return self

    def set_difficulty(self, difficulty: float) -> ScribeSampler:
        """Set a continuous curriculum difficulty in ``[0.0, 1.0]``."""
        d = float(difficulty)
        if not (0.0 <= d <= 1.0):
            raise ValueError(f"difficulty must be in [0.0, 1.0], got {difficulty}")
        self.difficulty = d
        return self

    def _active_envelope(self) -> tuple[float, float, dict[str, tuple[float, float]], tuple[int, ...]]:
        if self.difficulty is not None:
            return _interpolate_envelope(self.difficulty)
        spec = DIFFICULTY_PRESETS[self.preset]
        return (
            float(spec["jitter"]),
            float(spec["interpolate_prob"]),
            spec["bounds"],
            tuple(spec["legibility_tiers"]),
        )

    def _resolve_pool(self, legibility_tiers: tuple[int, ...]) -> list[str]:
        if self._explicit_pool is not None:
            return list(self._explicit_pool)
        if self.historical_era or (
            self.era not in ("modern", "20c_21c")
            and (
                self.historical_clean
                or self.archival_preset is not None
                or self.archival_diversity
                or self.dense_archival
                or self.dense_landscape
                or self.archival_layout is not None
                or self.sepia_mode is not None
            )
        ):
            pool = list_historical_styles(legibility=legibility_tiers)
            return pool if pool else list_historical_styles()
        pool = filter_styles(legibility=legibility_tiers)
        return pool if pool else list_styles()

    def sample(
        self,
        score_id: str,
        variant_idx: int = 0,
    ) -> tuple[dict[str, Any], int]:
        """Deterministically sample ``(resolved_style, sample_seed)`` for ``(score_id, variant_idx)``."""
        scribe_seed = derive_seed(self.master_seed, score_id, variant_idx, stage="scribe")
        render_seed = derive_seed(self.master_seed, score_id, variant_idx, stage="render")
        rng = np.random.default_rng(scribe_seed)

        jitter, interp_prob, bounds, tiers = self._active_envelope()

        # G1 70/20/10 Correlated Manifold Mode selection (deterministic stateless BLAKE2b seed)
        manifold_seed = derive_seed(self.master_seed, score_id, variant_idx, stage="manifold")
        m_rng = np.random.default_rng(manifold_seed)
        if self.manifold_mode is not None:
            active_manifold = self.manifold_mode
        else:
            u_m = float(m_rng.random())
            if u_m < MANIFOLD_PROBS[0]:
                active_manifold = "archetype"
            elif u_m < MANIFOLD_PROBS[0] + MANIFOLD_PROBS[1]:
                active_manifold = "interp"
            else:
                active_manifold = "uncoupled"

        def _apply_uncoupled_mix(
            base_dict: dict[str, Any],
            donor_pool: Sequence[str],
            u_rng: np.random.Generator,
        ) -> dict[str, Any]:
            from .profile_resolver import STAFF_CONTRAST_MODES
            from .styles import get_style

            mixed = _copy_style_dict(base_dict)
            if donor_pool:
                d_glyph = get_style(str(donor_pool[int(u_rng.integers(0, len(donor_pool)))]))
                d_ink = get_style(str(donor_pool[int(u_rng.integers(0, len(donor_pool)))]))
                for gk in (
                    "notehead_archetype",
                    "stem_archetype",
                    "flag_archetype",
                    "beam_archetype",
                    "clef_archetype",
                    "barline_archetype",
                ):
                    if gk in d_glyph:
                        mixed[gk] = d_glyph[gk]
                if self.ink is None and "ink_rgb" in d_ink:
                    mixed["ink_rgb"] = d_ink["ink_rgb"]
                if self.paper is None and "paper_rgb" in d_ink:
                    mixed["paper_rgb"] = d_ink["paper_rgb"]
            mixed["staff_contrast_mode"] = str(STAFF_CONTRAST_MODES[int(u_rng.integers(0, len(STAFF_CONTRAST_MODES)))])
            mixed["ledger_weight_scale"] = round(float(u_rng.uniform(0.45, 2.60)), 4)
            mixed["slant_deg"] = round(float(u_rng.uniform(-16.0, 20.0)), 2)
            return mixed

        # §3.1 20c-21c modern preset sampling branch (default 55% for unpinned era='all')
        is_modern_draw = False
        if self.modern_era_ratio > 0.0 and self._explicit_pool is None:
            era_seed = derive_seed(self.master_seed, score_id, variant_idx, stage="era_mix")
            era_rng = np.random.default_rng(era_seed)
            if self.modern_era_ratio >= 1.0 or float(era_rng.random()) < self.modern_era_ratio:
                from .modern_presets import sample_modern_preset
                from .styles import interpolate_styles

                is_modern_draw = True
                mod_a = sample_modern_preset(seed=int(scribe_seed & 0x7FFFFFFF), jitter=True)
                arch_a = str(mod_a.get("modern_preset") or mod_a.get("name") or "modern_preset")
                if active_manifold == "interp":
                    mod_b = sample_modern_preset(seed=int((scribe_seed ^ 0x5A3C9E1) & 0x7FFFFFFF), jitter=True)
                    arch_b = str(mod_b.get("modern_preset") or mod_b.get("name") or "modern_preset_b")
                    alpha_beta = float(m_rng.beta(2.0, 2.0))
                    mod_scribe = interpolate_styles(mod_a, mod_b, alpha_beta, rng=m_rng)
                    archetype_id = f"{arch_a}__{arch_b}"
                elif active_manifold == "uncoupled":
                    mod_scribe = _apply_uncoupled_mix(mod_a, list_styles(), m_rng)
                    archetype_id = f"uncoupled_{arch_a}"
                else:
                    # 70% archetype + correlated ±15-25% jitter
                    arch_jitter = float(m_rng.uniform(0.15, 0.25))
                    mod_scribe = sample_random_scribe(m_rng, base_style=mod_a, jitter=min(jitter, arch_jitter) if jitter < 0.15 else arch_jitter)
                    archetype_id = arch_a

                if self.ink is not None or self.paper is not None:
                    mod_scribe = apply_ink_and_paper(mod_scribe, ink=self.ink, paper=self.paper)
                resolved = _clamp_style_to_bounds(mod_scribe, bounds)
                resolved["name"] = f"scribe_{scribe_seed & 0xFFFFFFFF:08x}"
                resolved["era"] = "20c_21c"
                resolved["manifold_mode"] = active_manifold
                resolved["archetype_id"] = archetype_id

        if not is_modern_draw:
            if self.modern_era_ratio > 0.0 and self._explicit_pool is None:
                # Non-modern branch of mixed era sampling draws from 18c-19c historical pool
                # so overall 20c-21c ratio matches `self.modern_era_ratio` exactly (§3.1).
                pool = list_historical_styles(legibility=tiers)
                if not pool:
                    pool = list_historical_styles()
            else:
                pool = self._resolve_pool(tiers)

            if active_manifold == "interp" and len(pool) >= 2:
                # 20% Beta(2,2) cross-scribe interpolation
                from .styles import interpolate_styles

                idx_a = int(m_rng.integers(0, len(pool)))
                idx_b = int(m_rng.integers(0, len(pool)))
                if idx_b == idx_a and len(pool) > 1:
                    idx_b = (idx_a + 1) % len(pool)
                alpha = float(m_rng.beta(2.0, 2.0))
                base = interpolate_styles(pool[idx_a], pool[idx_b], alpha, rng=m_rng)
                scribe = sample_random_scribe(m_rng, base_style=base, jitter=jitter)
                archetype_id = f"{pool[idx_a]}__{pool[idx_b]}"
            elif active_manifold == "uncoupled":
                # 10% adversarial uncoupled manifold draw
                idx = int(m_rng.integers(0, len(pool)))
                base_s = sample_random_scribe(m_rng, base_style=pool[idx], jitter=jitter)
                scribe = _apply_uncoupled_mix(base_s, pool, m_rng)
                archetype_id = f"uncoupled_{pool[idx]}"
            else:
                # 70% single house/scribe archetype + ±15-25% correlated jitter
                idx = int(m_rng.integers(0, len(pool)))
                arch_jitter = float(m_rng.uniform(0.15, 0.25))
                eff_jitter = min(jitter, arch_jitter) if jitter < 0.15 else arch_jitter
                scribe = sample_random_scribe(m_rng, base_style=pool[idx], jitter=eff_jitter)
                archetype_id = str(pool[idx])

            if self.ink is not None or self.paper is not None:
                scribe = apply_ink_and_paper(scribe, ink=self.ink, paper=self.paper)

            resolved = _clamp_style_to_bounds(scribe, bounds)
            # Attach a deterministic readable name tied to the stateless seed.
            resolved["name"] = f"scribe_{scribe_seed & 0xFFFFFFFF:08x}"
            resolved["manifold_mode"] = active_manifold
            resolved["archetype_id"] = archetype_id

        from .ml_export import normalize_canonical_era

        is_archival_era = (
            normalize_canonical_era(resolved.get("era"), resolved) in ("<=18c", "19c")
            or (
                not is_modern_draw
                and str(resolved.get("era") or "").strip().lower() == "archival"
                and not bool(resolved.get("modern_preset"))
                and not bool(resolved.get("is_tablet_stylus"))
            )
        )
        if is_archival_era:
            if self.historical_clean:
                from .profile_resolver import sanitize_historical_clean_style

                resolved = sanitize_historical_clean_style(resolved)
            if self.historical_era:
                from .profile_resolver import apply_historical_era_profile

                resolved = apply_historical_era_profile(resolved)
            if self.sepia_mode is not None:
                from .profile_resolver import apply_sepia_archival_profile

                resolved = apply_sepia_archival_profile(resolved, mode=self.sepia_mode)
            if self.dense_landscape:
                from .profile_resolver import apply_dense_landscape_profile

                resolved = apply_dense_landscape_profile(resolved, scanner_margin_frac=self.scanner_margin_frac)
            if self.dense_archival or self.archival_layout is not None:
                from .profile_resolver import apply_dense_archival_profile

                resolved = apply_dense_archival_profile(
                    resolved,
                    layout_profile=self.archival_layout,
                    scanner_margin_frac=self.scanner_margin_frac,
                )
            if self.archival_diversity:
                from .profile_resolver import (
                    ARCHIVAL_LAYOUT_PROFILES,
                    apply_dense_archival_profile,
                    apply_hairline_ink_profile,
                    apply_sepia_archival_profile,
                )

                # Broad multi-regime archival diversity across ink, paper, nib, verso bleed & dense layout
                u_reg = float(rng.random())
                if u_reg < 0.30:
                    # High-contrast dark iron-gall fair copy
                    resolved["ink_rgb"] = (
                        round(float(rng.uniform(0.05, 0.14)), 4),
                        round(float(rng.uniform(0.04, 0.11)), 4),
                        round(float(rng.uniform(0.03, 0.09)), 4),
                    )
                    resolved["staff_ink_rgb"] = (
                        round(float(rng.uniform(0.24, 0.44)), 4),
                        round(float(rng.uniform(0.20, 0.38)), 4),
                        round(float(rng.uniform(0.16, 0.32)), 4),
                    )
                    resolved["edge_crispness"] = round(float(rng.uniform(0.55, 0.90)), 4)
                    resolved["ink_mass"] = round(float(rng.uniform(0.32, 0.72)), 4)
                elif u_reg < 0.56:
                    # Aged oxidized sepia archival
                    resolved = apply_sepia_archival_profile(resolved, mode="aged")
                    resolved["edge_crispness"] = round(float(rng.uniform(0.35, 0.75)), 4)
                    resolved["ink_mass"] = round(float(rng.uniform(0.25, 0.60)), 4)
                elif u_reg < 0.82:
                    # Light / faded graphite pencil sketch
                    g_val = float(rng.uniform(0.24, 0.38))
                    resolved["ink_rgb"] = (round(g_val, 4), round(g_val + 0.01, 4), round(g_val + 0.02, 4))
                    resolved["staff_ink_rgb"] = (round(g_val + 0.09, 4), round(g_val + 0.08, 4), round(g_val + 0.07, 4))
                    resolved["grain_strength"] = round(float(rng.uniform(0.30, 0.52)), 4)
                    resolved["ink_dropout"] = round(float(rng.uniform(0.14, 0.28)), 4)
                    resolved["eraser_smudge_prob"] = round(float(rng.uniform(0.25, 0.65)), 4)
                    resolved["edge_crispness"] = round(float(rng.uniform(0.15, 0.45)), 4)
                    resolved["ink_mass"] = round(float(rng.uniform(0.08, 0.26)), 4)
                else:
                    # v0.9.2 faint iron-gall sepia + verso bleed-through (~18% share)
                    resolved = apply_hairline_ink_profile(resolved, mode="faint_sepia_bleed")

                resolved["nib_angle_deg"] = round(float(rng.uniform(25.0, 55.0)), 2)
                resolved["nib_anisotropy"] = round(float(rng.uniform(0.30, 0.85)), 4)
                resolved["rastrum_curve_var"] = round(float(rng.uniform(0.05, 0.24)), 4)

                if not self.dense_landscape and not self.dense_archival and self.archival_layout is None:
                    from .profile_resolver import COMPACT_ARCHIVAL_LAYOUT_PROFILES, DENSE_ARCHIVAL_LAYOUT_PROFILES

                    if float(rng.random()) < 0.38:
                        lay_choice = str(
                            DENSE_ARCHIVAL_LAYOUT_PROFILES[int(rng.integers(0, len(DENSE_ARCHIVAL_LAYOUT_PROFILES)))]
                        )
                    else:
                        std_pool = ARCHIVAL_LAYOUT_PROFILES + COMPACT_ARCHIVAL_LAYOUT_PROFILES
                        lay_choice = str(std_pool[int(rng.integers(0, len(std_pool)))])
                    resolved = apply_dense_archival_profile(
                        resolved,
                        layout_profile=lay_choice,
                        scanner_margin_frac=self.scanner_margin_frac,
                    )
                elif self.archival_preset == "dense_archival" and self.archival_layout is None:
                    from .profile_resolver import DENSE_ARCHIVAL_LAYOUT_PROFILES

                    lay_choice = str(
                        DENSE_ARCHIVAL_LAYOUT_PROFILES[int(rng.integers(0, len(DENSE_ARCHIVAL_LAYOUT_PROFILES)))]
                    )
                    resolved = apply_dense_archival_profile(
                        resolved,
                        layout_profile=lay_choice,
                        scanner_margin_frac=self.scanner_margin_frac,
                    )

                if self.verso_bleed is None and resolved.get("verso_bleed_alpha") is None and float(rng.random()) < 0.55:
                    vb_amt = round(float(rng.uniform(0.08, 0.26)), 4)
                    resolved["verso_bleed_alpha"] = vb_amt
                    resolved["verso_bleed_invert"] = True

                # Enable in-bar crossouts (<= 0.06) on non-fair-copy draft/sketch archival regimes
                if u_reg >= 0.30 and float(rng.random()) < 0.40:
                    resolved["in_bar_crossout_prob"] = round(
                        float(
                            min(
                                0.06,
                                max(
                                    float(resolved.get("in_bar_crossout_prob", 0.0) or 0.0),
                                    float(rng.uniform(0.03, 0.06)),
                                ),
                            )
                        ),
                        4,
                    )

        eff_ink_mode = self.ink_contrast_mode
        if is_archival_era and eff_ink_mode is None and self.scan_ink:
            eff_ink_mode = "mixed" if self.archival_diversity else "bold"

        if eff_ink_mode == "bold":
            from .profile_resolver import apply_scan_ink_profile

            resolved = apply_scan_ink_profile(resolved)
        elif eff_ink_mode in ("faint_sepia", "pencil_hairline", "faint_sepia_bleed", "dark_staff_faint_pencil"):
            from .profile_resolver import apply_hairline_ink_profile

            resolved = apply_hairline_ink_profile(resolved, mode=eff_ink_mode)
        elif is_archival_era and eff_ink_mode == "mixed":
            from .profile_resolver import apply_hairline_ink_profile, apply_scan_ink_profile

            u_ic = float(rng.random())
            if u_ic < 0.18:
                resolved = apply_hairline_ink_profile(resolved, mode="faint_sepia_bleed")
            elif u_ic < 0.21:
                hl_mode = "faint_sepia" if float(rng.random()) < 0.55 else "pencil_hairline"
                resolved = apply_hairline_ink_profile(resolved, mode=hl_mode)
            elif u_ic < 0.48:
                # Medium warm iron-gall contrast with fuller broad-quill body
                resolved = apply_scan_ink_profile(resolved, bold=float(rng.uniform(0.36, 0.68)))
                m_r = float(rng.uniform(0.05, 0.12))
                m_g = float(m_r * rng.uniform(0.74, 0.86))
                m_b = float(m_r * rng.uniform(0.54, 0.70))
                resolved["ink_rgb"] = (round(m_r, 4), round(m_g, 4), round(m_b, 4))
                resolved["staff_ink_rgb"] = (
                    round(float(np.clip(m_r + 0.06, 0.12, 0.25)), 4),
                    round(float(np.clip(m_g + 0.06, 0.10, 0.21)), 4),
                    round(float(np.clip(m_b + 0.05, 0.08, 0.18)), 4),
                )
                resolved["stroke_scale"] = round(float(rng.uniform(0.84, 1.48)), 4)
                resolved["stroke_opacity"] = round(float(rng.uniform(0.92, 0.995)), 4)
                resolved["opacity"] = resolved["stroke_opacity"]
                resolved["staff_line_width_ratio"] = round(float(rng.uniform(0.085, 0.155)), 4)
                resolved["staff_line_weight_profile"] = "uniform"
                resolved.pop("scan_ink_profile", None)
            else:
                resolved = apply_scan_ink_profile(resolved, bold=float(rng.uniform(0.05, 0.95)))

        if is_archival_era:
            eff_border_p = self.scanner_border_prob if self.scanner_border_prob is not None else (0.28 if self.archival_diversity else 0.0)
            eff_blank_p = self.bottom_blank_staves_prob if self.bottom_blank_staves_prob is not None else (0.28 if self.archival_diversity else 0.0)
            if eff_border_p > 0.0 or eff_blank_p > 0.0:
                from .profile_resolver import apply_archival_border_and_staves_profile

                b_mode: Optional[str] = None
                n_blank: Optional[int] = None
                if eff_border_p > 0.0 and float(rng.random()) < eff_border_p:
                    b_choices = ("subtle_edge", "asymmetric_dark", "parchment_mount")
                    b_mode = b_choices[int(rng.integers(0, len(b_choices)))]
                if eff_blank_p > 0.0 and float(rng.random()) < eff_blank_p:
                    n_blank = int(rng.integers(1, 3))
                if b_mode is not None or n_blank is not None:
                    resolved = apply_archival_border_and_staves_profile(
                        resolved,
                        scanner_border_mode=b_mode,
                        scanner_margin_frac=self.scanner_margin_frac,
                        bottom_blank_staves=n_blank,
                    )

        if self.verso_bleed is not None:
            resolved["verso_bleed_alpha"] = self.verso_bleed
            if self.verso_bleed > 0.0:
                resolved["verso_bleed_invert"] = True
        if self.scanner_margin_frac is not None:
            resolved["scanner_margin_frac"] = round(self.scanner_margin_frac, 4)
        resolved["margin_annotations_prob"] = 0.0
        from .styles import sample_v65_style_options, sample_v70_variance_options

        for k_v65, v_v65 in sample_v65_style_options(resolved, rng).items():
            if k_v65 not in resolved:
                resolved[k_v65] = v_v65
        for k_v70, v_v70 in sample_v70_variance_options(resolved, rng).items():
            if k_v70 not in resolved or resolved[k_v70] is None:
                resolved[k_v70] = v_v70
        return resolved, render_seed


__all__ = [
    "DEFAULT_MODERN_ERA_RATIO",
    "MANIFOLD_MODES",
    "MANIFOLD_PROBS",
    "derive_seed",
    "DIFFICULTY_ORDER",
    "DIFFICULTY_PRESETS",
    "INK_PRESETS",
    "PAPER_PRESETS",
    "apply_ink_and_paper",
    "ScribeSampler",
]
