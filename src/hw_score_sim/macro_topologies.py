"""Group 1D autograph macro-topologies (iter49 hw-score-sim wave).

Three page-level topologies that real manuscripts show and the earlier generator did not:

1. ``debussy_rastrum`` – unused pre-ruled rastrum staves interleaved *inside* a system
   (between the active staves) and widened between-system blank runs. Blank staves are
   never GT: they add zero tokens and zero parts.
2. ``quartet_zero_gap`` – portrait/oblong ``2..6``-staff systems on continuous pre-ruled
   paper with zero inter-system gap and faint dry-quill/pencil braces printed on the paper
   (also over the unused staves).
3. ``mozart_deleted_bar`` – mid-system, full-height crossed-out measures. The crossed-out
   measure is a scribe's false start (a copy of the bar that follows it) rendered on the page
   but **omitted from the ground truth**: the GT score is the original, un-decoyed score.

Every generator parameter is **sampled from a declared distribution** (see
:data:`DECLARED_DISTRIBUTIONS`) with an RNG derived only from ``(seed, "group1d")``, and the
realised values are returned in a per-row provenance record. These are *simulator* knobs
(page appearance), not model/export decision rules; no value here is a learned-model
threshold or an inference-time heuristic.

All data structures are copied; the input :class:`ParsedScore` is never mutated.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .musescore_compat import MeasureData, ParsedScore

GROUP1D_VERSION = "group1d@1"

TOPOLOGIES: Tuple[str, ...] = ("debussy_rastrum", "quartet_zero_gap", "mozart_deleted_bar")

# Declared distributions (documented contract; also echoed into every provenance record).
# ("uniform_int", lo, hi) = inclusive integer; ("uniform", lo, hi) = continuous; ("bernoulli", p).
DECLARED_DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
    "topology": {"kind": "uniform_choice", "options": list(TOPOLOGIES)},
    "debussy_rastrum": {
        # Number of unused rastrum staves interleaved inside each system (capped by page capacity).
        "intra_system_blank_count": ("uniform_int", 1, 4),
        # Chance of an unused run between consecutive systems, and its max run length.
        "inter_system_blank_prob": ("uniform", 0.25, 0.75),
        "inter_system_blank_count_max": ("uniform_int", 2, 4),
        # Keep tacet (hidden-empty) parts as blank pre-ruled staves at their original slot.
        "prerule_keep_tacet_staves": ("bernoulli", 0.5),
    },
    "quartet_zero_gap": {
        # Pre-ruled sheet height in staves (>= the score's own staff count is enforced by layout).
        "target_staves_per_page": ("uniform_int", 8, 16),
        # Printed-brace contrast on paper as a fraction of the writing-ink contrast.
        # Already a continuous uniform distribution (never a Bernoulli toggle), drawn per page
        # from group1d_rng(seed). Current [0.12, 0.18] bounds come from the Group 1D Architect
        # spec; calibrate empirically if archival pre-ruled quartet contrast measurements are added.
        "faint_prerule_brace_blend": ("uniform", 0.12, 0.18),
    },
    "mozart_deleted_bar": {
        "deleted_bar_count": ("uniform_int", 1, 3),
        "cross_out_archetype": {
            "kind": "uniform_choice",
            "options": ["single_diagonal", "x_cross", "zigzag_scribble", "wavy_hatch"],
        },
    },
}

CROSS_OUT_ARCHETYPES: Tuple[str, ...] = tuple(DECLARED_DISTRIBUTIONS["mozart_deleted_bar"]["cross_out_archetype"]["options"])


def _draw(rng: np.random.Generator, spec: Sequence[Any]) -> Any:
    kind = spec[0]
    if kind == "uniform_int":
        return int(rng.integers(int(spec[1]), int(spec[2]) + 1))
    if kind == "uniform":
        return float(rng.uniform(float(spec[1]), float(spec[2])))
    if kind == "bernoulli":
        return bool(rng.random() < float(spec[1]))
    raise ValueError(f"unknown distribution kind {kind!r}")


def group1d_rng(seed: int) -> np.random.Generator:
    """RNG derived only from ``(seed, 'group1d')`` (never from run order / history)."""
    digest = hashlib.blake2b(f"group1d:{int(seed)}".encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF)


def sample_group1d_topology(seed: int, topology: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Sample one Group 1D page recipe.

    Returns ``(style_overrides, provenance)``. ``style_overrides`` are realised style keys
    consumed by :func:`hw_score_sim.renderer.render_score_handwritten`; ``provenance`` is a
    JSON-safe per-row record (topology, realised values, declared distributions, version).
    """
    rng = group1d_rng(seed)
    if topology is None:
        topology = str(TOPOLOGIES[int(rng.integers(0, len(TOPOLOGIES)))])
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {TOPOLOGIES}, got {topology!r}")
    d = DECLARED_DISTRIBUTIONS[topology]
    style: Dict[str, Any] = {}
    if topology == "debussy_rastrum":
        style["intra_system_blank_count"] = _draw(rng, d["intra_system_blank_count"])
        style["inter_system_blank_prob"] = _draw(rng, d["inter_system_blank_prob"])
        style["inter_system_blank_count_max"] = _draw(rng, d["inter_system_blank_count_max"])
        style["prerule_keep_tacet_staves"] = _draw(rng, d["prerule_keep_tacet_staves"])
        if style["prerule_keep_tacet_staves"]:
            style["hide_empty_staves"] = True
    elif topology == "quartet_zero_gap":
        style["zero_inter_system_gap"] = True
        style["dense_fill_blank_staves"] = True
        style["target_staves_per_page"] = _draw(rng, d["target_staves_per_page"])
        style["faint_prerule_brace_blend"] = round(_draw(rng, d["faint_prerule_brace_blend"]), 4)
    else:
        style["deleted_bar_count"] = _draw(rng, d["deleted_bar_count"])
        opts = d["cross_out_archetype"]["options"]
        style["cross_out_archetype"] = str(opts[int(rng.integers(0, len(opts)))])
    provenance = {
        "generator": GROUP1D_VERSION,
        "topology": topology,
        "seed": int(seed),
        "realised": dict(style),
        "declared_distributions": {topology: _jsonable(d)},
    }
    return style, provenance


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Deleted-bar decoys (scribe false starts)
# ---------------------------------------------------------------------------

_SPAN_LISTS = ("hairpins", "ottavas", "pedals", "slurs", "ties", "tremolo_spans", "trill_lines", "glissandos")


def _measure_is_copyable(m: MeasureData) -> bool:
    """Grammar-level eligibility of a measure to be duplicated as a deleted false start."""
    return not (
        m.clef_change
        or m.key_change
        or m.time_change
        or m.mid_changes
        or m.multi_bar_rest
        or m.measure_repeat
        or m.volta is not None
        or m.left_barline != "none"
        or m.staff_hidden
        or m.implicit
    )


def deleted_bar_candidates(score: ParsedScore) -> List[int]:
    """Original-measure indices ``d >= 1`` before which a decoy copy of bar ``d`` may be inserted.

    Eligible iff every part has bar ``d`` copyable and no tie/slur/hairpin/... span straddles the
    boundary ``(d-1, d)`` in any part (so inserting a bar never breaks a span).
    """
    n = score.num_measures
    out: List[int] = []
    for d in range(1, n):
        ok = True
        for p in score.parts:
            if len(p.measures) != n or not _measure_is_copyable(p.measures[d]):
                ok = False
                break
            for name in _SPAN_LISTS:
                for sp in getattr(p, name, []) or []:
                    if int(sp.start_measure) < d <= int(sp.end_measure):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            out.append(d)
    return out


def insert_deleted_bar_decoys(score: ParsedScore, original_indices: Sequence[int]) -> ParsedScore:
    """Return a copy of ``score`` with a decoy copy of bar ``d`` inserted before bar ``d``.

    ``original_indices`` are indices into the *original* score. Decoy ``j`` (ascending) lands at
    rendered index ``d_j + j``. Decoys carry no tempo/rehearsal/navigation text (those stay on
    the real bar) and a plain single barline.
    """
    idxs = sorted(int(i) for i in original_indices)
    if len(set(idxs)) != len(idxs):
        raise ValueError("duplicate deleted-bar indices")
    out = copy.deepcopy(score)
    for j, d0 in enumerate(idxs):
        d = d0 + j
        for p in out.parts:
            dec = copy.deepcopy(p.measures[d])
            dec.tempos = []
            dec.rehearsals = []
            dec.navigations = []
            dec.barline = "single"
            p.measures.insert(d, dec)
            for name in _SPAN_LISTS:
                for sp in getattr(p, name, []) or []:
                    if int(sp.start_measure) >= d:
                        sp.start_measure = int(sp.start_measure) + 1
                    if int(sp.end_measure) >= d:
                        sp.end_measure = int(sp.end_measure) + 1
    return out


def rendered_decoy_indices(original_indices: Sequence[int]) -> List[int]:
    """Rendered measure index of each decoy (ascending)."""
    return [int(d) + j for j, d in enumerate(sorted(int(i) for i in original_indices))]


def gt_measure_index(rendered_idx: int, decoy_rendered: Sequence[int]) -> int:
    """Map a rendered measure index to its GT (decoy-free) index. Decoys themselves map to the bar after them."""
    return int(rendered_idx) - sum(1 for r in decoy_rendered if int(r) < int(rendered_idx))


def is_mid_system(rel: int, n_bars: int) -> bool:
    """A bar is mid-system iff it has at least one bar on each side within its system."""
    return 1 <= int(rel) <= int(n_bars) - 2


def cross_out_polylines(
    archetype: str,
    x0: float,
    x1: float,
    y_top: float,
    y_bot: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Polylines (``(N, 2)`` float arrays) that strike through the rectangle ``[x0,x1]x[y_top,y_bot]``."""
    if archetype not in CROSS_OUT_ARCHETYPES:
        raise ValueError(f"archetype must be one of {CROSS_OUT_ARCHETYPES}, got {archetype!r}")
    w = max(1.0, x1 - x0)
    h = max(1.0, y_bot - y_top)
    jx = 0.04 * w
    jy = 0.02 * h

    def _j(ax: float, ay: float) -> List[float]:
        return [ax + float(rng.uniform(-jx, jx)), ay + float(rng.uniform(-jy, jy))]

    if archetype == "single_diagonal":
        return [np.array([_j(x0, y_bot), _j(x1, y_top)], dtype=np.float64)]
    if archetype == "x_cross":
        return [
            np.array([_j(x0, y_top), _j(x1, y_bot)], dtype=np.float64),
            np.array([_j(x0, y_bot), _j(x1, y_top)], dtype=np.float64),
        ]
    if archetype == "zigzag_scribble":
        n_leg = int(rng.integers(4, 8))
        pts = []
        for k in range(n_leg + 1):
            t = k / float(n_leg)
            ax = x0 + t * w
            ay = y_top if k % 2 == 0 else y_bot
            pts.append(_j(ax, ay))
        return [np.array(pts, dtype=np.float64)]
    # wavy_hatch: several wavy near-vertical strokes across the bar
    n_str = int(rng.integers(3, 6))
    lines = []
    for k in range(n_str):
        t = (k + 0.5) / n_str
        ax = x0 + t * w
        n_pt = 7
        ys = np.linspace(y_top, y_bot, n_pt)
        xs = ax + 0.05 * w * np.sin(np.linspace(0.0, 2.0 * np.pi * float(rng.uniform(1.0, 2.0)), n_pt))
        xs = xs + rng.uniform(-jx, jx)
        lines.append(np.stack([xs, ys], axis=1).astype(np.float64))
    return lines


@dataclass(frozen=True)
class DeletedBarSlot:
    """Provenance for one deleted bar slot on a rendered page."""

    rendered_measure: int
    gt_next_measure: int
    system_index: int
    rel_in_system: int
    n_bars_in_system: int
    mid_system: bool
    archetype: str
    bbox: Tuple[float, float, float, float]

    def to_json(self) -> Dict[str, Any]:
        return {
            "rendered_measure": self.rendered_measure,
            "gt_next_measure": self.gt_next_measure,
            "system_index": self.system_index,
            "rel_in_system": self.rel_in_system,
            "n_bars_in_system": self.n_bars_in_system,
            "mid_system": self.mid_system,
            "archetype": self.archetype,
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox],
            "gt_omitted": True,
        }
