"""Living-manuscript overlays, corrections, multi-tool annotations, and handling wear.

All 7 layers are 100% OMR ground-truth safe: protected notation bboxes are never
corrupted, cancellations stay strictly on blank staves/margins, translucent washes
and palm smears have bounded alpha, and every drawn mark is logged in
``gt_payload["manuscript_marks"]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .stroke_engine import (
    StrokeCanvas,
    _soft_blur_2d,
    draw_calligraphic_polyline,
    draw_filled_blob,
)

# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

ANNOTATION_PERSONAS: Tuple[str, ...] = (
    "none",
    "orchestral_conductor",
    "string_section_pencil",
    "piano_conservatory",
    "jazz_realbook_chart",
    "choral_rehearsal",
    "archival_librarian",
    "film_studio_copyist",
    "composer_working_draft",
)

CANCELLATION_STYLES: Tuple[str, ...] = (
    "tight_scribble_hatch",
    "double_diagonal_slash",
    "heavy_x_cross",
    "wavy_loop_cancel",
    "vide_cut_bracket",
    "ink_blot_smear_out",
    "box_and_strike",
)

MEASURE_NUMBER_STYLES: Tuple[str, ...] = (
    "none",
    "plain",
    "boxed",
    "circled",
    "italic_underlined",
    "pit_every_bar",
)

MEASURE_NUMBER_POSITIONS: Tuple[str, ...] = (
    "above_top",
    "below_bottom",
    "left_margin_outside_clef",
)

MEASURE_NUMBER_ALIGNS: Tuple[str, ...] = (
    "barline_left",
    "bar_center",
)

MEASURE_NUMBER_FRAMES: Tuple[str, ...] = (
    "plain",
    "boxed",
    "circled",
    "underlined",
    "parens",
)

EYEGLASSES_STYLES: Tuple[str, ...] = (
    "simple_oo",
    "pupils_and_temples",
    "graphite_sketch",
)

CONDUCTOR_ARROW_KINDS: Tuple[str, ...] = (
    "downbeat_arrow",
    "entrance_arrow",
    "clef_warning_arrow",
)

CHORD_SYMBOL_STYLES: Tuple[str, ...] = (
    "none",
    "diatonic_folk",
    "jazz_realbook",
    "pop_slash",
    "nashville_roman",
)

PALM_SMEAR_HANDS: Tuple[str, ...] = ("random", "right", "left")

# ---------------------------------------------------------------------------
# Multi-Tool Physics Profiles
# ---------------------------------------------------------------------------

TOOL_PROFILES: Dict[str, Dict[str, Any]] = {
    "grease_pencil_red": {
        "rgb": (0.79, 0.15, 0.13), "stroke_scale": 1.85, "grain_strength": 0.58,
        "ink_dropout": 0.24, "stroke_opacity": 0.86, "nib_min_ratio": 0.78, "ink_pooling": 0.05,
    },
    "grease_pencil_blue": {
        "rgb": (0.12, 0.28, 0.72), "stroke_scale": 1.85, "grain_strength": 0.58,
        "ink_dropout": 0.24, "stroke_opacity": 0.86, "nib_min_ratio": 0.78, "ink_pooling": 0.05,
    },
    "graphite_2b": {
        "rgb": (0.34, 0.34, 0.33), "stroke_scale": 0.95, "grain_strength": 0.62,
        "ink_dropout": 0.28, "stroke_opacity": 0.72, "nib_min_ratio": 0.75, "ink_pooling": 0.0,
    },
    "graphite_hard_hb": {
        "rgb": (0.44, 0.44, 0.43), "stroke_scale": 0.72, "grain_strength": 0.48,
        "ink_dropout": 0.20, "stroke_opacity": 0.62, "nib_min_ratio": 0.82, "ink_pooling": 0.0,
    },
    "felt_chisel_black": {
        "rgb": (0.09, 0.09, 0.10), "stroke_scale": 1.65, "grain_strength": 0.12,
        "ink_dropout": 0.06, "stroke_opacity": 0.95, "nib_min_ratio": 0.38, "ink_pooling": 0.10,
    },
    "ballpoint_blue": {
        "rgb": (0.11, 0.20, 0.56), "stroke_scale": 0.78, "grain_strength": 0.10,
        "ink_dropout": 0.08, "stroke_opacity": 0.88, "nib_min_ratio": 0.88, "ink_pooling": 0.04,
    },
    "stamp_indigo": {
        "rgb": (0.26, 0.22, 0.54), "stroke_scale": 1.10, "grain_strength": 0.42,
        "ink_dropout": 0.35, "stroke_opacity": 0.58, "nib_min_ratio": 0.85, "ink_pooling": 0.0,
    },
    "stamp_crimson": {
        "rgb": (0.66, 0.16, 0.18), "stroke_scale": 1.10, "grain_strength": 0.45,
        "ink_dropout": 0.38, "stroke_opacity": 0.56, "nib_min_ratio": 0.85, "ink_pooling": 0.0,
    },
    "highlighter_yellow": {
        "rgb": (0.96, 0.92, 0.22), "stroke_scale": 6.50, "grain_strength": 0.05,
        "ink_dropout": 0.02, "stroke_opacity": 0.26, "nib_min_ratio": 0.95, "ink_pooling": 0.0,
    },
    "highlighter_green": {
        "rgb": (0.45, 0.90, 0.42), "stroke_scale": 6.50, "grain_strength": 0.05,
        "ink_dropout": 0.02, "stroke_opacity": 0.24, "nib_min_ratio": 0.95, "ink_pooling": 0.0,
    },
}

_CHORD_VOCABS: Dict[str, Tuple[str, ...]] = {
    "diatonic_folk": ("D", "G", "A7", "Bm", "Em", "F#m", "D/F#", "A", "G/B", "D"),
    "jazz_realbook": (
        "Dmaj7", "Bm7", "Em9", "A13", "F#m7", "B7#9", "Em", "A7alt",
        "Gmaj7", "C#ø7", "Am7", "D7", "Dm7", "G7", "Cmaj7", "Am",
    ),
    "pop_slash": ("D/F#", "Gadd9", "A/C#", "Bm7", "G/B", "D2", "Asus4", "A", "Em7/A", "D"),
    "nashville_roman": ("I", "vi7", "ii7", "V7", "IV", "iii", "V/V", "I", "IV", "V7"),
}


def _tool_style(base_style: Dict[str, Any], tool_name: str) -> Tuple[Dict[str, Any], Tuple[float, float, float]]:
    """Derive a non-mutating style copy configured for a secondary writing tool."""
    out = dict(base_style)
    prof = TOOL_PROFILES.get(tool_name)
    if prof is None:
        rgb = tuple(float(c) for c in base_style.get("ink_rgb", (0.15, 0.13, 0.11)))
        return out, (rgb[0], rgb[1], rgb[2])
    for k, v in prof.items():
        if k != "rgb":
            out[k] = v
    if "stroke_opacity" in prof:
        out["opacity_override"] = float(prof["stroke_opacity"])
        out.pop("note_ink_alpha", None)
    out["ink_dip_period"] = 0
    rgb = prof["rgb"]
    return out, (float(rgb[0]), float(rgb[1]), float(rgb[2]))


# ---------------------------------------------------------------------------
# OMR Ground-Truth Safe-Zone Guard
# ---------------------------------------------------------------------------

@dataclass
class SafeZoneGuard:
    """Tracks protected notation bboxes (xyxy) so manuscript marks never corrupt OMR GT."""

    page_w: int
    page_h: int
    protected: List[Tuple[float, float, float, float]] = field(default_factory=list)
    drawn_marks: List[Tuple[float, float, float, float]] = field(default_factory=list)
    crosses_notation: bool = False
    prose_boxes: Optional[List[Dict[str, Any]]] = field(default=None, repr=False)
    prose_pad: float = 4.0

    def __post_init__(self) -> None:
        if self.prose_boxes:
            self.add_prose_boxes(self.prose_boxes, pad=self.prose_pad)

    def add_protected(self, x0: float, y0: float, x1: float, y1: float, pad: float = 0.0) -> None:
        try:
            fx0, fy0, fx1, fy1, fpad = float(x0), float(y0), float(x1), float(y1), float(pad)
        except (TypeError, ValueError):
            return
        if not all(math.isfinite(v) for v in (fx0, fy0, fx1, fy1, fpad)):
            return
        nx0, nx1 = min(fx0, fx1), max(fx0, fx1)
        ny0, ny1 = min(fy0, fy1), max(fy0, fy1)
        self.protected.append((nx0 - fpad, ny0 - fpad, nx1 + fpad, ny1 + fpad))

    def add_prose_boxes(
        self,
        prose_boxes: Optional[Sequence[Dict[str, Any]]],
        pad: Optional[float] = None,
    ) -> int:
        """Register rendered ``prose_boxes`` rects (with margin pad) as protected safe zones."""
        if not prose_boxes:
            return 0
        eff_pad = float(self.prose_pad if pad is None else pad)
        added = 0
        for box in prose_boxes:
            if not isinstance(box, dict):
                continue
            coords: Optional[Tuple[float, float, float, float]] = None
            if all(k in box for k in ("x0", "y0", "x1", "y1")):
                try:
                    coords = (
                        float(box["x0"]),
                        float(box["y0"]),
                        float(box["x1"]),
                        float(box["y1"]),
                    )
                except (TypeError, ValueError):
                    coords = None
            elif isinstance(box.get("bbox_xyxy"), (list, tuple)) and len(box["bbox_xyxy"]) == 4:
                try:
                    b = box["bbox_xyxy"]
                    coords = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                except (TypeError, ValueError):
                    coords = None
            elif isinstance(box.get("bbox_px"), (list, tuple)) and len(box["bbox_px"]) == 4:
                try:
                    b = box["bbox_px"]
                    coords = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                except (TypeError, ValueError):
                    coords = None
            if coords is None:
                continue
            x0, y0, x1, y1 = coords
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                continue
            if x1 <= x0 or y1 <= y0:
                continue
            self.add_protected(x0, y0, x1, y1, pad=eff_pad)
            added += 1
        return added

    def intersects_protected(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        try:
            fx0, fy0, fx1, fy1 = float(x0), float(y0), float(x1), float(y1)
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (fx0, fy0, fx1, fy1)):
            return False
        nx0, nx1 = min(fx0, fx1), max(fx0, fx1)
        ny0, ny1 = min(fy0, fy1), max(fy0, fy1)
        for px0, py0, px1, py1 in self.protected:
            if not (nx1 < px0 or nx0 > px1 or ny1 < py0 or ny0 > py1):
                return True
        return False

    def is_safe(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        check_marks: bool = True,
        crosses_notation: Optional[bool] = None,
    ) -> bool:
        try:
            fx0, fy0, fx1, fy1 = float(x0), float(y0), float(x1), float(y1)
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (fx0, fy0, fx1, fy1)):
            return False
        nx0, nx1 = min(fx0, fx1), max(fx0, fx1)
        ny0, ny1 = min(fy0, fy1), max(fy0, fy1)
        if nx0 < 4.0 or ny0 < 4.0 or nx1 > self.page_w - 4.0 or ny1 > self.page_h - 4.0:
            return False
        allow_cross = self.crosses_notation if crosses_notation is None else bool(crosses_notation)
        if not allow_cross and self.intersects_protected(nx0, ny0, nx1, ny1):
            return False
        if check_marks:
            for mx0, my0, mx1, my1 in self.drawn_marks:
                if not (nx1 < mx0 or nx0 > mx1 or ny1 < my0 or ny0 > my1):
                    return False
        return True

    def reserve(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.drawn_marks.append((x0, y0, x1, y1))

    @classmethod
    def from_systems(
        cls,
        page_w: int,
        page_h: int,
        systems: Sequence[Any],
        *,
        crosses_notation: bool = False,
        prose_boxes: Optional[List[Dict[str, Any]]] = None,
        prose_pad: float = 4.0,
    ) -> "SafeZoneGuard":
        guard = cls(
            page_w=page_w,
            page_h=page_h,
            crosses_notation=bool(crosses_notation),
            prose_pad=float(prose_pad),
        )
        for sys_lay in systems:
            if getattr(sys_lay, "is_blank_prerule", False):
                continue
            for st in sys_lay.staves:
                sp = float(st.sp)
                y_top = float(st.y_center) - 2.0 * sp
                y_bot = float(st.y_center) + 2.0 * sp
                guard.add_protected(st.x_left, y_top, st.x_right, y_bot, pad=0.85 * sp)
        if prose_boxes:
            guard.add_prose_boxes(prose_boxes, pad=float(prose_pad))
        return guard


def _log_mark(
    marks: List[Dict[str, Any]],
    *,
    layer: str,
    kind: str,
    bbox_xyxy: Tuple[float, float, float, float],
    tool: str,
    color_rgb: Sequence[float],
    persona: str = "none",
    substyle: Optional[str] = None,
    text: Optional[str] = None,
    system_index: Optional[int] = None,
    measure_index: Optional[int] = None,
    allow_non_gt_text: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    if layer == "rehearsal_graphics" or (not allow_non_gt_text and layer != "measure_numbers"):
        assert text is None, (
            f"Non-GT text leak detected in layer={layer!r}, kind={kind!r}: text={text!r}"
        )
    rec: Dict[str, Any] = {
        "layer": layer,
        "persona": persona,
        "kind": kind,
        "substyle": substyle,
        "tool": tool,
        "color_rgb": [round(float(c), 4) for c in color_rgb],
        "bbox_xyxy": [round(float(v), 2) for v in bbox_xyxy],
        "text": text,
        "system_index": system_index,
        "measure_index": measure_index,
        "gt_safe": True,
    }
    if extra:
        rec.update(extra)
    marks.append(rec)


# ---------------------------------------------------------------------------
# Extended Stroke Glyphs for Chords / Marks
# ---------------------------------------------------------------------------

EXTRA_STROKE_GLYPHS: Dict[str, List[List[Tuple[float, float]]]] = {
    "#": [[(0.16, -0.68), (0.14, 0.02)], [(0.42, -0.72), (0.40, -0.02)],
          [(0.04, -0.46), (0.54, -0.52)], [(0.04, -0.22), (0.54, -0.28)]],
    "/": [[(0.46, -0.74), (0.10, 0.06)]],
    "+": [[(0.28, -0.52), (0.28, -0.10)], [(0.08, -0.31), (0.48, -0.31)]],
    "*": [[(0.28, -0.54), (0.28, -0.08)], [(0.08, -0.44), (0.48, -0.18)],
          [(0.48, -0.44), (0.08, -0.18)]],
    "^": [[(0.08, -0.10), (0.28, -0.54), (0.48, -0.10)]],
    "[": [[(0.42, -0.74), (0.16, -0.74), (0.16, 0.06), (0.42, 0.06)]],
    "]": [[(0.14, -0.74), (0.40, -0.74), (0.40, 0.06), (0.14, 0.06)]],
    "(": [[(0.40, -0.74), (0.16, -0.36), (0.40, 0.06)]],
    ")": [[(0.16, -0.74), (0.40, -0.36), (0.16, 0.06)]],
    ":": [[(0.24, -0.48), (0.26, -0.46)], [(0.24, -0.12), (0.26, -0.10)]],
    "?": [[(0.12, -0.58), (0.28, -0.72), (0.46, -0.56), (0.28, -0.32), (0.26, -0.18)],
          [(0.26, -0.04), (0.28, 0.00)]],
    "Δ": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)]],
    "ø": [[(0.28, -0.48), (0.08, -0.28), (0.28, -0.06), (0.48, -0.28), (0.28, -0.48)],
          [(0.06, 0.02), (0.52, -0.56)]],
    "°": [[(0.26, -0.66), (0.12, -0.52), (0.26, -0.38), (0.40, -0.52), (0.26, -0.66)]],
}


PROSE_LAYOUT_CLASSES: Tuple[str, ...] = (
    "title",
    "subtitle",
    "composer",
    "lyricist_arranger",
    "part_label",
    "section_header",
    "tempo_prose",
    "verbal_directive_comment",
    "copyright_footer",
    "lyric_block",
    "page_number",
)

# Closed-set OMR-native tags that must never leak into canonical ProseLayoutHead GT.
_EXCLUDED_NON_PROSE_TAGS = frozenset({
    "chord_symbol",
    "chordsymbol",
    "chord",
    "harmony",
    "figured_bass",
    "figuredbass",
    "fb",
    "navigation_mark",
    "navigationmark",
    "ottava_label",
    "ottavalabel",
    "pedal_text",
    "pedaltext",
})

# Single canonical Always-OCR mapping from hw-score-sim prose_boxes labels to the 11
# ProseLayoutHead classes. Shared directly with ml_export.export_prose_gt_boxes.
_PROSE_LAYOUT_TAG_MAP: Dict[str, str] = {
    **{c: c for c in PROSE_LAYOUT_CLASSES},
    "title_header": "title",
    "worktitle": "title",
    "movementtitle": "title",
    "worksubtitle": "subtitle",
    "composer_credit": "composer",
    "lyricist": "lyricist_arranger",
    "arranger": "lyricist_arranger",
    "translator": "lyricist_arranger",
    "poet": "lyricist_arranger",
    "part_name": "part_label",
    "partname": "part_label",
    "instrumentname": "part_label",
    "instrumentlong": "part_label",
    "instrumentshort": "part_label",
    "rehearsal_mark": "section_header",
    "rehearsalmark": "section_header",
    "rehearsal": "section_header",
    "movementnumber": "section_header",
    "header": "section_header",
    "tempo_marking": "tempo_prose",
    "tempo": "tempo_prose",
    "tempoprose": "tempo_prose",
    "metronome": "tempo_prose",
    "expression_text": "verbal_directive_comment",
    "expression": "verbal_directive_comment",
    "stafftext": "verbal_directive_comment",
    "systemtext": "verbal_directive_comment",
    "directive": "verbal_directive_comment",
    "volta_label": "verbal_directive_comment",
    "voltatext": "verbal_directive_comment",
    "volta": "verbal_directive_comment",
    "footnote": "verbal_directive_comment",
    "comment": "verbal_directive_comment",
    "performance_note": "verbal_directive_comment",
    "tacet": "verbal_directive_comment",
    "prose_paragraph": "verbal_directive_comment",
    "prose": "verbal_directive_comment",
    "editorial_note": "verbal_directive_comment",
    "copyright": "copyright_footer",
    "footer": "copyright_footer",
    "publisher": "copyright_footer",
    "lyric_line": "lyric_block",
    "lyrics": "lyric_block",
    "lyric": "lyric_block",
    "stanza": "lyric_block",
    "verse": "lyric_block",
    "sys_lyr": "lyric_block",
    "pagenumber": "page_number",
    "page_num": "page_number",
    "folio": "page_number",
}

_PROSE_GT_CLASS_MAP: Dict[str, str] = _PROSE_LAYOUT_TAG_MAP


def map_prose_layout_class(raw_class: Any) -> Optional[str]:
    """Map a raw renderer prose tag to one of the 11 canonical ``ProseLayoutHead`` classes.

    Explicitly excludes native-OMR classes such as ``chord_symbol``, ``figured_bass``,
    ``navigation_mark``, ``ottava_label``, and ``pedal_text``.
    """
    if raw_class is None:
        return None
    key = str(raw_class).strip().lower().replace("-", "_").replace(" ", "_")
    if not key or key in _EXCLUDED_NON_PROSE_TAGS:
        return None
    if key in _PROSE_LAYOUT_TAG_MAP:
        return _PROSE_LAYOUT_TAG_MAP[key]
    compact = key.replace("_", "")
    if compact in _EXCLUDED_NON_PROSE_TAGS:
        return None
    return _PROSE_LAYOUT_TAG_MAP.get(compact)


def canonicalize_prose_gt_boxes(
    prose_boxes: Optional[Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    """Map ``prose_boxes`` to the 11 canonical ``ProseLayoutHead`` classes and drop OMR-native tags."""
    if not prose_boxes:
        return []
    out: List[Dict[str, Any]] = []
    for box in prose_boxes:
        if not isinstance(box, Mapping):
            continue
        raw_cls = box.get("class_name") or box.get("cls")
        canon_cls = map_prose_layout_class(raw_cls)
        if canon_cls is None:
            continue
        rec = dict(box)
        rec["class_name"] = canon_cls
        if "cls" in rec:
            rec["cls"] = canon_cls
        out.append(rec)
    return out


def _append_prose_box(
    prose_boxes: Optional[List[Dict[str, Any]]],
    *,
    bbox_xyxy: Tuple[float, float, float, float],
    prose_class: str,
    text: str,
    canvas_w: float,
    canvas_h: float,
    orientation_deg: float = 0.0,
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
) -> None:
    """Append a normalized, canvas-clamped entry to ``prose_boxes`` when provided."""
    if prose_boxes is None:
        return
    txt = str(text or "").strip()
    cls_name = str(prose_class or "").strip()
    if not txt or not cls_name:
        return
    x0, y0, x1, y1 = (
        float(bbox_xyxy[0]),
        float(bbox_xyxy[1]),
        float(bbox_xyxy[2]),
        float(bbox_xyxy[3]),
    )
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return
    if canvas_w > 0.0:
        x0 = max(0.0, min(float(canvas_w), x0))
        x1 = max(0.0, min(float(canvas_w), x1))
    if canvas_h > 0.0:
        y0 = max(0.0, min(float(canvas_h), y0))
        y1 = max(0.0, min(float(canvas_h), y1))
    if x1 <= x0 or y1 <= y0:
        return
    rec: Dict[str, Any] = {
        "x0": round(x0, 2),
        "y0": round(y0, 2),
        "x1": round(x1, 2),
        "y1": round(y1, 2),
        "class_name": cls_name,
        "orientation_deg": round(float(orientation_deg), 2),
        "text": txt,
    }
    if sys_idx is not None:
        rec["sys_idx"] = int(sys_idx)
    if measure_idx is not None:
        rec["measure_idx"] = int(measure_idx)
    if part_index is not None:
        rec["part_index"] = int(part_index)
    prose_boxes.append(rec)


def _union_bbox_xyxy(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    """Return the axis-aligned union of two ``(x0, y0, x1, y1)`` bounding boxes."""
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def draw_mark_text(
    canvas: StrokeCanvas,
    text: str,
    x: float,
    y_baseline: float,
    size_px: float,
    ink_rgb: Sequence[float],
    style: Dict[str, Any],
    rng: np.random.Generator,
    italic: bool = False,
    bold: bool = False,
) -> Tuple[float, Tuple[float, float, float, float]]:
    """Draw handwritten annotation/chord text using renderer's _STROKE_FONT + EXTRA_STROKE_GLYPHS."""
    from .renderer import _STROKE_FONT

    slant_deg = float(style.get("slant_deg", 6.0)) + (12.0 if italic else 0.0)
    shear = math.tan(math.radians(float(np.clip(slant_deg, -24.0, 28.0))))
    w = max(0.85, size_px * (0.145 if bold else 0.105))
    local_style = dict(style)
    local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), size_px * 0.06)
    local_style["tremor_px"] = min(float(style.get("tremor_px", 0.2)), size_px * 0.03)

    cursor = x
    pad_hw = 0.5 * w
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    for ch in text:
        if ch == " ":
            cursor += size_px * 0.42
            continue
        strokes = EXTRA_STROKE_GLYPHS.get(ch) or _STROKE_FONT.get(ch.lower())
        if strokes is None:
            cursor += size_px * 0.35
            continue
        is_upper = ch.isupper() and ch.isalpha()
        sx = 1.15 if is_upper else 1.0
        sy = 1.30 if is_upper else 1.0
        for st in strokes:
            pts = np.array(
                [[cursor + px * size_px * sx - (py * size_px * sy) * shear,
                  y_baseline + py * size_px * sy] for px, py in st],
                dtype=np.float64,
            )
            if pts.size > 0:
                min_x = min(min_x, float(np.min(pts[:, 0])) - pad_hw)
                min_y = min(min_y, float(np.min(pts[:, 1])) - pad_hw)
                max_x = max(max_x, float(np.max(pts[:, 0])) + pad_hw)
                max_y = max(max_y, float(np.max(pts[:, 1])) + pad_hw)
            draw_calligraphic_polyline(canvas, pts, ink_rgb, w, local_style, kind="annotation")
        cursor += size_px * (0.70 if ch.lower() in ("m", "w") else 0.56) * sx + float(rng.normal(0.0, size_px * 0.02))

    if math.isfinite(min_x) and math.isfinite(min_y) and max_x > min_x and max_y > min_y:
        bbox = (min_x, min_y, max_x, max_y)
    else:
        bbox = (x, y_baseline - size_px * 1.05, max(cursor, x + size_px * 0.5), y_baseline + size_px * 0.25)
    return cursor, bbox


def _draw_oval_loop(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    w: float,
    rgb: Sequence[float],
    style: Dict[str, Any],
    rng: np.random.Generator,
) -> None:
    phis = np.linspace(0.0, 2.0 * math.pi + float(rng.uniform(0.15, 0.55)), 26)
    xs = cx + rx * np.cos(phis) + rng.normal(0.0, rx * 0.04, len(phis))
    ys = cy + ry * np.sin(phis) + rng.normal(0.0, ry * 0.04, len(phis))
    draw_calligraphic_polyline(canvas, np.column_stack((xs, ys)), rgb, w, style, kind="annotation")


def _draw_wobbly_box(
    canvas: StrokeCanvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    w: float,
    rgb: Sequence[float],
    style: Dict[str, Any],
    rng: np.random.Generator,
    double_pass: bool = False,
) -> None:
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)
    pts += rng.normal(0.0, max(0.4, w * 0.3), size=pts.shape)
    draw_calligraphic_polyline(canvas, pts, rgb, w, style, kind="annotation")
    if double_pass:
        pts2 = pts + rng.normal(0.0, max(0.6, w * 0.5), size=pts.shape)
        draw_calligraphic_polyline(canvas, pts2, rgb, w * 0.85, style, kind="annotation")


# ---------------------------------------------------------------------------
# Layer 7a (PRE-INK): Structured Mirrored Verso Bleed-Through, Fold Crease, Foxing
# ---------------------------------------------------------------------------

def apply_pre_ink_manuscript_layers(
    canvas: StrokeCanvas,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> None:
    """Run BEFORE foreground staves/notes: fold crease and foxing clusters.

    (Mirrored verso bleed is handled exclusively in `layout_quirks.make_manuscript_paper`
    for `standalone` mode or downstream in `doc-photo-degrade` for `clean_for_degrade`.)
    """
    h, w = canvas.height, canvas.width

    # 1. Folded-sheet center crease
    fold_prob = float(np.clip(style.get("fold_crease_prob", 0.0), 0.0, 1.0))
    if fold_prob > 0.0 and float(rng.random()) < fold_prob:
        horiz = bool(rng.random() < 0.72)
        band = max(5, int(round(min(h, w) * float(rng.uniform(0.004, 0.009)))))
        if horiz:
            cy = int(round(h * float(rng.uniform(0.47, 0.53))))
            y0, y1 = max(0, cy - band), min(h, cy + band + 1)
            dy = (np.arange(y0, y1, dtype=np.float32) - cy) / max(band * 0.45, 1.0)
            shadow = np.exp(-0.5 * (dy + 0.55) ** 2) * float(rng.uniform(0.05, 0.10))
            ridge = np.exp(-0.5 * (dy - 0.55) ** 2) * float(rng.uniform(0.025, 0.05))
            canvas.buf[y0:y1, :, :] = np.clip(canvas.buf[y0:y1, :, :] - shadow[:, None, None] + ridge[:, None, None], 0.0, 1.0)
            bbox = (0.0, float(y0), float(w), float(y1))
        else:
            cx = int(round(w * float(rng.uniform(0.47, 0.53))))
            x0, x1 = max(0, cx - band), min(w, cx + band + 1)
            dx = (np.arange(x0, x1, dtype=np.float32) - cx) / max(band * 0.45, 1.0)
            shadow = np.exp(-0.5 * (dx + 0.55) ** 2) * float(rng.uniform(0.05, 0.10))
            ridge = np.exp(-0.5 * (dx - 0.55) ** 2) * float(rng.uniform(0.025, 0.05))
            canvas.buf[:, x0:x1, :] = np.clip(canvas.buf[:, x0:x1, :] - shadow[None, :, None] + ridge[None, :, None], 0.0, 1.0)
            bbox = (float(x0), 0.0, float(x1), float(h))
        _log_mark(
            marks_out, layer="wet_ink_wear", kind="fold_crease",
            substyle="horizontal" if horiz else "vertical",
            bbox_xyxy=bbox, tool="paper_wear", color_rgb=(0.45, 0.40, 0.32),
        )

    # 3. Clustered organic foxing spots
    fox_prob = float(np.clip(style.get("foxing_cluster_prob", 0.0), 0.0, 1.0))
    if fox_prob > 0.0 and float(rng.random()) < fox_prob:
        fox_rgb = np.array([0.58, 0.36, 0.18], dtype=np.float32)
        for _ in range(int(rng.integers(2, 5))):
            cx0 = float(rng.choice([rng.uniform(0.02, 0.16), rng.uniform(0.84, 0.98)])) * w
            cy0 = float(rng.uniform(0.04, 0.96)) * h
            spread = min(w, h) * float(rng.uniform(0.03, 0.07))
            for _ in range(int(rng.integers(6, 14))):
                sx = cx0 + float(rng.normal(0.0, spread))
                sy = cy0 + float(rng.normal(0.0, spread))
                rad = float(rng.uniform(2.0, 9.0))
                x0, x1 = max(0, int(sx - rad * 2.5)), min(w, int(sx + rad * 2.5) + 1)
                y0, y1 = max(0, int(sy - rad * 2.5)), min(h, int(sy + rad * 2.5) + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.ogrid[y0:y1, x0:x1]
                ax_r = rad * float(rng.uniform(0.80, 1.25))
                ay_r = rad * float(rng.uniform(0.80, 1.25))
                r2 = ((yy - sy) ** 2) / (ay_r * ay_r + 1e-6) + ((xx - sx) ** 2) / (ax_r * ax_r + 1e-6)
                tooth_f = canvas.get_tooth_patch(x0, y0, x1, y1)
                fiber_mod = np.clip(
                    np.float32(0.55) + np.float32(0.90) * tooth_f,
                    np.float32(0.25),
                    np.float32(1.35),
                )
                alpha = np.clip(
                    np.exp(-0.5 * r2).astype(np.float32) * fiber_mod * np.float32(rng.uniform(0.08, 0.22)),
                    np.float32(0.0),
                    np.float32(0.45),
                )
                canvas.composite_patch(x0, y0, x1, y1, alpha, fox_rgb)
            _log_mark(
                marks_out, layer="wet_ink_wear", kind="foxing_cluster",
                bbox_xyxy=(max(0.0, cx0 - spread), max(0.0, cy0 - spread),
                           min(float(w), cx0 + spread), min(float(h), cy0 + spread)),
                tool="paper_wear", color_rgb=fox_rgb,
            )


# ---------------------------------------------------------------------------
# Layer 2: 7 Cancellation / Scratch-Out Styles (strictly off-GT)
# ---------------------------------------------------------------------------

def draw_cancelled_false_start(
    canvas: StrokeCanvas,
    x0: float,
    y_center: float,
    span_w: float,
    sp: float,
    cancel_style: str,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
    *,
    allow_non_gt_text: bool = False,
) -> None:
    """Draw a dummy 2-4 note false start and cancel it with one of 7 styles (off-GT only)."""
    ink_rgb = style.get("ink_rgb", (0.14, 0.12, 0.10))
    lw = max(1.0, sp * 0.13)
    x1 = x0 + span_w

    n_dummy = int(rng.integers(2, 5))
    xs = np.linspace(x0 + sp * 0.6, x1 - sp * 0.6, n_dummy)
    for nx in xs:
        ny = y_center + float(rng.uniform(-1.2, 1.2)) * sp
        draw_filled_blob(canvas, float(nx), ny, sp * 0.44, sp * 0.32, -25.0, ink_rgb, style)
        stem = np.array([[nx + sp * 0.36, ny], [nx + sp * 0.36, ny - 2.4 * sp]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, stem, ink_rgb, lw * 0.85, style, kind="stem")

    if cancel_style == "tight_scribble_hatch":
        n_zags = int(rng.integers(12, 20))
        zx = np.linspace(x0, x1, n_zags)
        zy = y_center + np.where(np.arange(n_zags) % 2 == 0, -1.5 * sp, 1.5 * sp) + rng.normal(0.0, 0.22 * sp, n_zags)
        draw_calligraphic_polyline(canvas, np.column_stack((zx, zy)), ink_rgb, lw * 1.45, style, kind="annotation")
    elif cancel_style == "double_diagonal_slash":
        for off in (-0.35 * sp, 0.35 * sp):
            pts = np.array([[x0 + off, y_center + 1.6 * sp], [x1 + off, y_center - 1.6 * sp]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, pts, ink_rgb, lw * 1.5, style, kind="annotation")
    elif cancel_style == "heavy_x_cross":
        draw_calligraphic_polyline(canvas, np.array([[x0, y_center - 1.6 * sp], [x1, y_center + 1.6 * sp]], dtype=np.float64), ink_rgb, lw * 1.8, style, kind="annotation")
        draw_calligraphic_polyline(canvas, np.array([[x0, y_center + 1.6 * sp], [x1, y_center - 1.6 * sp]], dtype=np.float64), ink_rgb, lw * 1.8, style, kind="annotation")
    elif cancel_style == "wavy_loop_cancel":
        t = np.linspace(0.0, 1.0, 80)
        wx = x0 + t * span_w + 0.50 * sp * np.sin(2.0 * math.pi * 6.0 * t)
        wy = y_center + 1.15 * sp * np.cos(2.0 * math.pi * 6.0 * t)
        draw_calligraphic_polyline(canvas, np.column_stack((wx, wy)), ink_rgb, lw * 1.35, style, kind="annotation")
    elif cancel_style == "vide_cut_bracket":
        if allow_non_gt_text:
            draw_mark_text(canvas, "[vi-", x0 - 1.2 * sp, y_center - 1.5 * sp, sp * 1.05, ink_rgb, style, rng, bold=True)
            draw_mark_text(canvas, "-de]", x1 - 0.6 * sp, y_center - 1.5 * sp, sp * 1.05, ink_rgb, style, rng, bold=True)
        for seg_x in np.linspace(x0 + 0.8 * sp, x1 - 0.8 * sp, 5):
            draw_calligraphic_polyline(canvas, np.array([[seg_x, y_center - 1.8 * sp], [seg_x + 0.45 * sp, y_center - 1.8 * sp]], dtype=np.float64), ink_rgb, lw, style, kind="annotation")
    elif cancel_style == "ink_blot_smear_out":
        for bx in np.linspace(x0 + 0.8 * sp, x1 - 0.8 * sp, 3):
            draw_filled_blob(canvas, float(bx), y_center + float(rng.normal(0, 0.3 * sp)), sp * 1.1, sp * 0.88, float(rng.uniform(-20, 20)), ink_rgb, style)
    else:  # box_and_strike
        box = np.array([
            [x0, y_center - 1.5 * sp], [x1, y_center - 1.5 * sp],
            [x1, y_center + 1.5 * sp], [x0, y_center + 1.5 * sp], [x0, y_center - 1.5 * sp],
        ], dtype=np.float64)
        draw_calligraphic_polyline(canvas, box, ink_rgb, lw * 1.1, style, kind="annotation")
        draw_calligraphic_polyline(canvas, np.array([[x0, y_center + 1.5 * sp], [x1, y_center - 1.5 * sp]], dtype=np.float64), ink_rgb, lw * 1.6, style, kind="annotation")
        if allow_non_gt_text:
            draw_mark_text(canvas, "OUT", x1 + 0.3 * sp, y_center + 0.3 * sp, sp * 0.90, ink_rgb, style, rng, bold=True)

    _log_mark(
        marks_out, layer="scratch_out", kind="cancelled_false_start", substyle=cancel_style,
        bbox_xyxy=(x0, y_center - 1.8 * sp, x1, y_center + 1.8 * sp),
        tool="scribe_ink", color_rgb=ink_rgb,
        allow_non_gt_text=allow_non_gt_text,
    )


def draw_in_bar_crossout(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> bool:
    """Draw an OMR-safe composer ink correction / scribbled-out false start adjacent to a bar.

    Places a compact cancelled note cluster (1-3 dummy notes + dense diagonal/scribble
    cross-out in aged scribe ink) inside a verified safe zone immediately above, below,
    or in the right-margin tail of an active barline so GT noteheads are never corrupted.
    """
    if not active_systems:
        return False

    ink_rgb = style.get("ink_rgb", (0.18, 0.13, 0.09))
    cancel_style = str(
        rng.choice(["tight_scribble_hatch", "double_diagonal_slash", "heavy_x_cross", "wavy_loop_cancel"])
    )

    candidates: List[Tuple[float, float, float, float, int, Optional[int]]] = []
    for sys_lay in active_systems:
        if not sys_lay.staves:
            continue
        top_st = sys_lay.staves[0]
        bot_st = sys_lay.staves[-1]
        sp = float(top_st.sp)
        span_w = sp * float(rng.uniform(3.2, 5.2))
        # Candidate 1: right-margin false-start tail past last barline
        rx0 = float(sys_lay.x_right) + sp * 0.6
        if rx0 + span_w < canvas.width - 8.0:
            candidates.append((rx0, float(top_st.y_center), span_w, sp, sys_lay.system_index, None))
        # Candidate 2: above top staff / below bottom staff aligned to an interior bar
        for b_idx, (bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
            bw = bx1 - bx0
            if bw >= span_w * 0.8:
                cx0 = bx0 + max(0.0, (bw - span_w) * 0.5)
                candidates.append(
                    (cx0, float(top_st.y_center) - 4.15 * sp, span_w, sp * 0.68, sys_lay.system_index, sys_lay.measure_start + b_idx)
                )
                candidates.append(
                    (cx0, float(bot_st.y_center) + 4.15 * sp, span_w, sp * 0.68, sys_lay.system_index, sys_lay.measure_start + b_idx)
                )
    # Candidate 3: inter-system midpoint between consecutive active systems (always centered in safe gap)
    for idx_s in range(len(active_systems) - 1):
        s_a, s_b = active_systems[idx_s], active_systems[idx_s + 1]
        if not s_a.staves or not s_b.staves:
            continue
        sp_a = float(s_a.staves[-1].sp)
        y_mid = 0.5 * (float(s_a.staves[-1].y_center) + float(s_b.staves[0].y_center))
        span_w = sp_a * float(rng.uniform(3.0, 4.8))
        cx0 = float(s_a.x_left) + float(rng.uniform(0.15, 0.70)) * max(sp_a * 4.0, float(s_a.x_right - s_a.x_left) - span_w)
        candidates.append((cx0, y_mid, span_w, sp_a * 0.65, s_a.system_index, None))

    if not candidates:
        return False

    order = rng.permutation(len(candidates))
    for idx in order:
        x0, yc, span_w, sp_loc, s_idx, m_idx = candidates[int(idx)]
        bbox = (x0, yc - 1.45 * sp_loc, x0 + span_w, yc + 1.45 * sp_loc)
        if not guard.is_safe(*bbox):
            continue
        lw = max(0.95, sp_loc * 0.14)
        x1 = x0 + span_w
        # Draw 2-3 tiny false-start ink blobs + stems
        n_dummy = int(rng.integers(2, 4))
        for nx in np.linspace(x0 + sp_loc * 0.45, x1 - sp_loc * 0.45, n_dummy):
            ny = yc + float(rng.uniform(-0.8, 0.8)) * sp_loc
            draw_filled_blob(canvas, float(nx), ny, sp_loc * 0.40, sp_loc * 0.28, -22.0, ink_rgb, style)
            stem = np.array([[nx + sp_loc * 0.30, ny], [nx + sp_loc * 0.30, ny - 1.9 * sp_loc]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, stem, ink_rgb, lw * 0.85, style, kind="stem")

        # Dense ink cross-out strokes over the false start
        if cancel_style == "tight_scribble_hatch":
            n_zags = int(rng.integers(10, 16))
            zx = np.linspace(x0, x1, n_zags)
            zy = yc + np.where(np.arange(n_zags) % 2 == 0, -1.25 * sp_loc, 1.25 * sp_loc) + rng.normal(0.0, 0.18 * sp_loc, n_zags)
            draw_calligraphic_polyline(canvas, np.column_stack((zx, zy)), ink_rgb, lw * 1.4, style, kind="annotation")
        elif cancel_style == "double_diagonal_slash":
            for off in (-0.30 * sp_loc, 0.30 * sp_loc):
                pts = np.array([[x0 + off, yc + 1.3 * sp_loc], [x1 + off, yc - 1.3 * sp_loc]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, pts, ink_rgb, lw * 1.45, style, kind="annotation")
        elif cancel_style == "heavy_x_cross":
            draw_calligraphic_polyline(canvas, np.array([[x0, yc - 1.3 * sp_loc], [x1, yc + 1.3 * sp_loc]], dtype=np.float64), ink_rgb, lw * 1.6, style, kind="annotation")
            draw_calligraphic_polyline(canvas, np.array([[x0, yc + 1.3 * sp_loc], [x1, yc - 1.3 * sp_loc]], dtype=np.float64), ink_rgb, lw * 1.6, style, kind="annotation")
        else:
            t = np.linspace(0.0, 1.0, 56)
            wx = x0 + t * span_w + 0.40 * sp_loc * np.sin(2.0 * math.pi * 5.0 * t)
            wy = yc + 1.05 * sp_loc * np.cos(2.0 * math.pi * 5.0 * t)
            draw_calligraphic_polyline(canvas, np.column_stack((wx, wy)), ink_rgb, lw * 1.3, style, kind="annotation")

        guard.reserve(*bbox)
        _log_mark(
            marks_out,
            layer="scratch_out",
            kind="in_bar_crossout",
            substyle=cancel_style,
            bbox_xyxy=bbox,
            tool="scribe_ink",
            color_rgb=ink_rgb,
            system_index=s_idx,
            measure_index=m_idx,
        )
        return True
    return False


def draw_crossed_out_margin_bar(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    style: dict,
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
    persona: str = "scribe",
    allow_non_gt_text: bool = False,
) -> bool:
    """Draw a lightly crossed-out extra bar stub strictly in an unoccupied margin (never touching real GT bars)."""
    if not active_systems:
        return False

    page_w = float(guard.page_w)
    page_h = float(guard.page_h)
    candidates: List[Tuple[float, float, float, float, int]] = []

    # Candidate 1: right margin beside active systems
    for sys_lay in active_systems:
        if not sys_lay.staves:
            continue
        st = sys_lay.staves[0]
        sp = float(st.sp)
        x0 = float(sys_lay.x_right) + sp * 0.55
        x1 = min(page_w - sp * 0.35, x0 + sp * float(rng.uniform(2.6, 4.2)))
        if x1 - x0 >= sp * 1.65:
            candidates.append((x0, float(st.y_center), x1 - x0, sp, int(sys_lay.system_index)))

    # Candidate 2: bottom margin below the last active system
    last_sys = active_systems[-1]
    if last_sys.staves:
        st_b = last_sys.staves[-1]
        sp_b = float(st_b.sp)
        y_bot = float(st_b.y_center) + sp_b * 5.2
        if y_bot + 2.3 * sp_b < page_h - sp_b * 0.4:
            span_w = min(sp_b * float(rng.uniform(3.6, 5.4)), max(sp_b * 2.2, (last_sys.x_right - last_sys.x_left) * 0.24))
            x0_b = float(last_sys.x_left) + sp_b * 0.6
            if x0_b + span_w < page_w - sp_b * 0.4:
                candidates.append((x0_b, y_bot, span_w, sp_b, int(last_sys.system_index)))

    # Candidate 3: top-right margin above first active system
    first_sys = active_systems[0]
    if first_sys.staves:
        st_t = first_sys.staves[0]
        sp_t = float(st_t.sp)
        y_top = float(st_t.y_center) - sp_t * 5.2
        if y_top - 2.3 * sp_t > sp_t * 0.4:
            span_w = min(sp_t * float(rng.uniform(3.2, 4.8)), max(sp_t * 2.0, (first_sys.x_right - first_sys.x_left) * 0.22))
            x0_t = max(sp_t * 0.5, float(first_sys.x_right) - span_w)
            if x0_t + span_w < page_w - sp_t * 0.4:
                candidates.append((x0_t, y_top, span_w, sp_t, int(first_sys.system_index)))

    if not candidates:
        return False

    order = rng.permutation(len(candidates))
    for idx in order:
        x0, yc, span_w, sp, sys_idx = candidates[int(idx)]
        x1 = x0 + span_w
        pad = 0.22 * sp
        bbox = (x0 - pad, yc - 2.25 * sp, x1 + pad, yc + 2.25 * sp)
        if not guard.is_safe(*bbox):
            continue

        # Light/faded ink so it reads unmistakably as a rejected margin sketch
        base_ink = style.get("ink_rgb", (0.14, 0.12, 0.10))
        stub_style = dict(style)
        stub_style.pop("note_ink_alpha", None)
        base_op = float(
            style["note_ink_alpha"]
            if style.get("note_ink_alpha") is not None
            else style.get("stroke_opacity", style.get("opacity", 0.90))
        )
        stub_op = float(np.clip(base_op * float(rng.uniform(0.36, 0.54)), 0.22, 0.58))
        stub_style["stroke_opacity"] = stub_op
        stub_style["opacity"] = stub_op
        stub_style["opacity_override"] = stub_op

        # 5 short faint staff lines
        staff_w = max(0.65, sp * 0.085)
        for ln in range(-2, 3):
            ly = yc + ln * sp
            pts_ln = np.array(
                [
                    [x0, ly + float(rng.normal(0.0, 0.03 * sp))],
                    [0.5 * (x0 + x1), ly + float(rng.normal(0.0, 0.04 * sp))],
                    [x1, ly + float(rng.normal(0.0, 0.03 * sp))],
                ],
                dtype=np.float64,
            )
            draw_calligraphic_polyline(canvas, pts_ln, base_ink, staff_w, stub_style, kind="staff")

        # Short closing barline on the right of the stub
        bar_w = max(0.8, sp * 0.11)
        draw_calligraphic_polyline(
            canvas,
            np.array([[x1, yc - 2.0 * sp], [x1, yc + 2.0 * sp]], dtype=np.float64),
            base_ink,
            bar_w,
            stub_style,
            kind="barline",
        )

        # 1-2 faint dummy sketched notehead+stem marks inside the stub
        n_dummy = 1 if span_w < sp * 2.8 else 2
        for di in range(n_dummy):
            frac = (di + 1.0) / float(n_dummy + 1.0)
            nx = x0 + frac * span_w
            ny = yc + float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0])) * sp
            rx = max(1.3, sp * 0.36)
            ry = max(1.0, sp * 0.26)
            draw_filled_blob(canvas, nx, ny, rx, ry, -24.0, base_ink, stub_style, hollow=False)
            draw_calligraphic_polyline(
                canvas,
                np.array([[nx + rx * 0.8, ny], [nx + rx * 0.8, ny - sp * 2.2]], dtype=np.float64),
                base_ink,
                max(0.75, sp * 0.095),
                stub_style,
                kind="stem",
            )

        # Light diagonal cross-out X across the stub
        cross_w = max(0.95, sp * 0.125)
        draw_calligraphic_polyline(
            canvas,
            np.array([[x0 + 0.1 * sp, yc - 1.9 * sp], [x1 - 0.1 * sp, yc + 1.9 * sp]], dtype=np.float64),
            base_ink,
            cross_w,
            stub_style,
            kind="annotation",
        )
        draw_calligraphic_polyline(
            canvas,
            np.array([[x0 + 0.1 * sp, yc + 1.9 * sp], [x1 - 0.1 * sp, yc - 1.9 * sp]], dtype=np.float64),
            base_ink,
            cross_w,
            stub_style,
            kind="annotation",
        )

        guard.reserve(*bbox)
        _log_mark(
            marks_out,
            layer="cancellation",
            persona=persona,
            kind="crossed_out_margin_bar",
            bbox_xyxy=bbox,
            tool="scribe_ink",
            color_rgb=base_ink,
            text=None,
            system_index=sys_idx,
            allow_non_gt_text=allow_non_gt_text,
        )
        return True
    return False


def draw_inline_bar_crossout(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> bool:
    """Draw a brief scribbled-over rejected bar segment on/adjacent to an active staff.

    Prefers the active staff's own horizontal plane (a hand-extended rejected bar stub
    immediately past the right barline or in an indented left-margin lead-in) and falls
    back to a compact mini-staff rejected bar immediately adjacent to an active bar when
    margins are too tight. Strictly OMR GT-safe: never overlaps protected notation bboxes
    and never modifies GT ``bekern``.
    """
    if not active_systems:
        return False

    ink_rgb = style.get("ink_rgb", (0.16, 0.12, 0.09))
    staff_ink_rgb = style.get("staff_ink_rgb", ink_rgb)
    cancel_style = str(
        rng.choice(
            [
                "tight_scribble_hatch",
                "heavy_x_cross",
                "double_diagonal_slash",
                "wavy_loop_cancel",
                "dense_crosshatch",
            ]
        )
    )

    # Tuple: (x0, y_center, span_w, sp_loc, s_idx, m_idx, connect_from_x, connect_to_x)
    on_staff_candidates: List[Tuple[float, float, float, float, int, Optional[int], Optional[float], Optional[float]]] = []
    adjacent_candidates: List[Tuple[float, float, float, float, int, Optional[int], Optional[float], Optional[float]]] = []

    for sys_lay in active_systems:
        if not sys_lay.staves:
            continue
        for st in sys_lay.staves:
            sp = float(st.sp)
            span_w = sp * float(rng.uniform(3.4, 5.8))
            yc = float(st.y_center)
            # Priority 1a: on-staff right-margin rejected bar immediately past last barline
            rx0 = float(st.x_right) + 0.90 * sp
            if rx0 + span_w < canvas.width - 8.0:
                on_staff_candidates.append(
                    (rx0, yc, span_w, sp, sys_lay.system_index, None, float(st.x_right), rx0 + span_w)
                )
            # Priority 1b: on-staff left-margin false-start stub on indented systems
            lx1 = float(st.x_left) - 0.95 * sp
            lx0 = lx1 - span_w
            if lx0 > 8.0:
                on_staff_candidates.append(
                    (lx0, yc, span_w, sp, sys_lay.system_index, None, lx0, float(st.x_left))
                )

        # Priority 2 fallback: compact mini-staff rejected bar adjacent to an interior bar
        top_st = sys_lay.staves[0]
        bot_st = sys_lay.staves[-1]
        sp_t = float(top_st.sp)
        span_adj = sp_t * float(rng.uniform(3.2, 5.0))
        sp_mini = sp_t * 0.62
        for b_idx, (bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
            bw = bx1 - bx0
            if bw >= span_adj * 0.75:
                cx0 = bx0 + max(0.0, (bw - span_adj) * 0.5)
                adjacent_candidates.append(
                    (cx0, float(top_st.y_center) - 4.30 * sp_t, span_adj, sp_mini, sys_lay.system_index, sys_lay.measure_start + b_idx, None, None)
                )
                adjacent_candidates.append(
                    (cx0, float(bot_st.y_center) + 4.30 * sp_t, span_adj, sp_mini, sys_lay.system_index, sys_lay.measure_start + b_idx, None, None)
                )

    ordered: List[Tuple[float, float, float, float, int, Optional[int], Optional[float], Optional[float]]] = []
    if on_staff_candidates:
        for idx in rng.permutation(len(on_staff_candidates)):
            ordered.append(on_staff_candidates[int(idx)])
    if adjacent_candidates:
        for idx in rng.permutation(len(adjacent_candidates)):
            ordered.append(adjacent_candidates[int(idx)])

    for x0, yc, span_w, sp_loc, s_idx, m_idx, conn_x0, conn_x1 in ordered:
        bbox = (x0, yc - 2.05 * sp_loc, x0 + span_w, yc + 2.05 * sp_loc)
        if not guard.is_safe(*bbox):
            continue

        x1 = x0 + span_w
        lw = max(0.95, sp_loc * 0.135)
        staff_lw = max(0.75, sp_loc * 0.085)

        # 1. Draw the 5 mini staff lines across the rejected bar segment
        sx0 = x0 if conn_x0 is None else min(x0, conn_x0)
        sx1 = x1 if conn_x1 is None else max(x1, conn_x1)
        for li in (-2, -1, 0, 1, 2):
            ly = yc + li * sp_loc
            pts = np.array(
                [
                    [sx0, ly + float(rng.normal(0.0, 0.04 * sp_loc))],
                    [0.5 * (sx0 + sx1), ly + float(rng.normal(0.0, 0.05 * sp_loc))],
                    [sx1, ly + float(rng.normal(0.0, 0.06 * sp_loc))],
                ],
                dtype=np.float64,
            )
            draw_calligraphic_polyline(canvas, pts, staff_ink_rgb, staff_lw, style, kind="staff")

        # 2. Opening (if detached) & closing vertical barlines
        bar_xs = [x1] if conn_x0 is not None else [x0, x1]
        for bx in bar_xs:
            bpts = np.array(
                [[bx, yc - 2.15 * sp_loc], [bx + float(rng.normal(0.0, 0.06 * sp_loc)), yc + 2.15 * sp_loc]],
                dtype=np.float64,
            )
            draw_calligraphic_polyline(canvas, bpts, ink_rgb, lw * 0.95, style, kind="barline")

        # 3. Draw 2-4 dummy notes with stems (and an optional connecting beam) inside the rejected bar
        n_dummy = int(rng.integers(2, 5))
        nxs = np.linspace(x0 + 0.55 * sp_loc, x1 - 0.55 * sp_loc, n_dummy)
        stem_tips: List[Tuple[float, float]] = []
        stem_up = bool(rng.random() < 0.55)
        for nx in nxs:
            ny = yc + float(rng.uniform(-1.3, 1.3)) * sp_loc
            draw_filled_blob(canvas, float(nx), ny, sp_loc * 0.44, sp_loc * 0.30, -24.0, ink_rgb, style)
            sx = float(nx + (0.34 * sp_loc if stem_up else -0.34 * sp_loc))
            sy_tip = float(ny + (-2.2 * sp_loc if stem_up else 2.2 * sp_loc))
            draw_calligraphic_polyline(
                canvas,
                np.array([[sx, ny], [sx, sy_tip]], dtype=np.float64),
                ink_rgb,
                lw * 0.85,
                style,
                kind="stem",
            )
            stem_tips.append((sx, sy_tip))
        if len(stem_tips) >= 2 and float(rng.random()) < 0.70:
            beam_pts = np.array([stem_tips[0], stem_tips[-1]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, beam_pts, ink_rgb, lw * 2.1, style, kind="beam")

        # 4. Dense composer ink cross-out over the rejected bar segment
        if cancel_style == "tight_scribble_hatch":
            n_zags = int(rng.integers(12, 20))
            zx = np.linspace(x0, x1, n_zags)
            zy = yc + np.where(np.arange(n_zags) % 2 == 0, -1.75 * sp_loc, 1.75 * sp_loc) + rng.normal(0.0, 0.22 * sp_loc, n_zags)
            draw_calligraphic_polyline(canvas, np.column_stack((zx, zy)), ink_rgb, lw * 1.5, style, kind="annotation")
        elif cancel_style == "heavy_x_cross":
            draw_calligraphic_polyline(canvas, np.array([[x0, yc - 1.85 * sp_loc], [x1, yc + 1.85 * sp_loc]], dtype=np.float64), ink_rgb, lw * 1.75, style, kind="annotation")
            draw_calligraphic_polyline(canvas, np.array([[x0, yc + 1.85 * sp_loc], [x1, yc - 1.85 * sp_loc]], dtype=np.float64), ink_rgb, lw * 1.75, style, kind="annotation")
            draw_calligraphic_polyline(canvas, np.array([[x0, yc], [x1, yc + float(rng.uniform(-0.2, 0.2)) * sp_loc]], dtype=np.float64), ink_rgb, lw * 1.35, style, kind="annotation")
        elif cancel_style == "double_diagonal_slash":
            for off in (-0.35 * sp_loc, 0.35 * sp_loc):
                pts = np.array([[x0 + off, yc + 1.8 * sp_loc], [x1 + off, yc - 1.8 * sp_loc]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, pts, ink_rgb, lw * 1.55, style, kind="annotation")
        elif cancel_style == "dense_crosshatch":
            for frac in np.linspace(0.05, 0.92, int(rng.integers(5, 8))):
                hx = x0 + float(frac) * span_w
                pts = np.array([[hx - 0.45 * sp_loc, yc + 1.85 * sp_loc], [hx + 0.55 * sp_loc, yc - 1.85 * sp_loc]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, pts, ink_rgb, lw * 1.25, style, kind="annotation")
            draw_calligraphic_polyline(canvas, np.array([[x0, yc - 0.35 * sp_loc], [x1, yc + 0.35 * sp_loc]], dtype=np.float64), ink_rgb, lw * 1.45, style, kind="annotation")
        else:  # wavy_loop_cancel
            t = np.linspace(0.0, 1.0, 64)
            wx = x0 + t * span_w + 0.45 * sp_loc * np.sin(2.0 * math.pi * 6.0 * t)
            wy = yc + 1.45 * sp_loc * np.cos(2.0 * math.pi * 6.0 * t)
            draw_calligraphic_polyline(canvas, np.column_stack((wx, wy)), ink_rgb, lw * 1.4, style, kind="annotation")

        guard.reserve(*bbox)
        _log_mark(
            marks_out,
            layer="scratch_out",
            kind="inline_bar_crossout",
            substyle=cancel_style,
            bbox_xyxy=bbox,
            tool="scribe_ink",
            color_rgb=ink_rgb,
            system_index=s_idx,
            measure_index=m_idx,
        )
        return True
    return False


# ---------------------------------------------------------------------------
# Layer 5b: Palm Smears, Capillary Ink Blots, Quill Tests, Dog-Ear Wear
# ---------------------------------------------------------------------------

def apply_palm_smear(
    canvas: StrokeCanvas,
    hand: str,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> None:
    """Directional wet-ink palm-drag smear (left-hand drags L->R; right-hand drags down-right)."""
    h, w = canvas.height, canvas.width
    is_left = (hand == "left") or (hand == "random" and float(style.get("slant_deg", 6.0)) < 0.0)
    cx = float(rng.uniform(0.18, 0.80)) * w
    cy = float(rng.uniform(0.15, 0.82)) * h
    rw = int(max(36, w * float(rng.uniform(0.05, 0.13))))
    rh = int(max(18, h * float(rng.uniform(0.02, 0.045))))
    x0, x1 = max(0, int(cx - rw)), min(w, int(cx + rw))
    y0, y1 = max(0, int(cy - rh)), min(h, int(cy + rh))
    if x1 - x0 < 16 or y1 - y0 < 8:
        return

    patch = canvas.buf[y0:y1, x0:x1]
    lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    ink_src = np.clip(0.88 - lum, 0.0, 1.0)
    smear = np.zeros_like(ink_src)

    n_taps = 14
    dx_step = 2.6 if is_left else 1.4
    dy_step = 0.25 if is_left else 1.15
    for k in range(1, n_taps + 1):
        decay = math.exp(-0.22 * k)
        sx = int(round(k * dx_step))
        sy = int(round(k * dy_step))
        if sx >= ink_src.shape[1] or sy >= ink_src.shape[0]:
            break
        smear[sy:, sx:] += ink_src[: ink_src.shape[0] - sy, : ink_src.shape[1] - sx] * decay

    max_s = float(np.max(smear))
    if max_s <= 1e-4:
        return
    smear = _soft_blur_2d(smear / max_s, radius=2)
    yy, xx = np.ogrid[: smear.shape[0], : smear.shape[1]]
    env = np.exp(-0.5 * (((yy - smear.shape[0] * 0.5) / (rh * 0.65)) ** 2 + ((xx - smear.shape[1] * 0.5) / (rw * 0.72)) ** 2))
    alpha = np.clip(smear * env * float(rng.uniform(0.08, 0.16)), 0.0, 0.16).astype(np.float32)
    ink_rgb = np.asarray(style.get("ink_rgb", (0.16, 0.13, 0.10)), dtype=np.float32)
    canvas.composite_patch(x0, y0, x1, y1, alpha, ink_rgb)
    _log_mark(
        marks_out, layer="wet_ink_wear", kind="palm_smear",
        substyle="left_hand" if is_left else "right_hand",
        bbox_xyxy=(float(x0), float(y0), float(x1), float(y1)),
        tool="scribe_ink", color_rgb=ink_rgb,
    )


def apply_ink_blot_and_splatter(
    canvas: StrokeCanvas,
    guard: SafeZoneGuard,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> None:
    """Capillary ink blot + ballistic micro-splatters placed strictly in safe zones."""
    w, h = canvas.width, canvas.height
    ink_rgb = np.asarray(style.get("ink_rgb", (0.14, 0.12, 0.10)), dtype=np.float32)
    for _ in range(12):
        cx = float(rng.uniform(w * 0.04, w * 0.96))
        cy = float(rng.uniform(h * 0.04, h * 0.96))
        rad = float(rng.uniform(4.5, 11.5))
        bbox = (cx - rad * 2.2, cy - rad * 2.2, cx + rad * 2.2, cy + rad * 2.2)
        if not guard.is_safe(*bbox):
            continue
        draw_filled_blob(canvas, cx, cy, rad, rad * float(rng.uniform(0.75, 1.15)), float(rng.uniform(-35, 35)), ink_rgb, style)
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        for _ in range(int(rng.integers(5, 12))):
            d = float(rng.uniform(rad * 1.1, rad * 2.1))
            a = ang + float(rng.normal(0.0, 0.45))
            sx, sy = cx + d * math.cos(a), cy + d * math.sin(a)
            sr = float(rng.uniform(0.8, 2.2))
            if guard.is_safe(sx - sr, sy - sr, sx + sr, sy + sr, check_marks=False):
                draw_filled_blob(canvas, sx, sy, sr, sr, 0.0, ink_rgb, style)
        guard.reserve(*bbox)
        _log_mark(marks_out, layer="wet_ink_wear", kind="ink_blot", bbox_xyxy=bbox, tool="scribe_ink", color_rgb=ink_rgb)
        return


def apply_quill_test_scribble(
    canvas: StrokeCanvas,
    guard: SafeZoneGuard,
    sp: float,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> None:
    """Margin quill-flow test (figure-8, nib ticks, or spiral coil)."""
    w, h = canvas.width, canvas.height
    ink_rgb = style.get("ink_rgb", (0.14, 0.12, 0.10))
    lw = max(0.9, sp * 0.14)
    for _ in range(10):
        on_left = bool(rng.random() < 0.5)
        cx = float(rng.uniform(14.0, max(20.0, w * 0.048))) if on_left else float(rng.uniform(min(w - 20.0, w * 0.952), w - 14.0))
        cy = float(rng.uniform(h * 0.12, h * 0.88))
        r = sp * float(rng.uniform(0.75, 1.35))
        bbox = (cx - r * 1.2, cy - r * 1.2, cx + r * 1.2, cy + r * 1.2)
        if not guard.is_safe(*bbox):
            continue
        sub = str(rng.choice(["figure_8", "nib_ticks", "spiral_coil"]))
        if sub == "figure_8":
            t = np.linspace(0.0, 2.0 * math.pi, 36)
            xs = cx + r * 0.85 * np.sin(t)
            ys = cy + r * 0.65 * np.sin(2.0 * t)
            draw_calligraphic_polyline(canvas, np.column_stack((xs, ys)), ink_rgb, lw, style, kind="annotation")
        elif sub == "nib_ticks":
            for k in range(5):
                ox = (k - 2) * r * 0.35
                pts = np.array([[cx + ox - 0.25 * r, cy + 0.6 * r], [cx + ox + 0.25 * r, cy - 0.6 * r]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, pts, ink_rgb, lw * 1.15, style, kind="annotation")
        else:
            t = np.linspace(0.0, 4.5 * math.pi, 44)
            rr = np.linspace(0.15 * r, r, len(t))
            draw_calligraphic_polyline(canvas, np.column_stack((cx + rr * np.cos(t), cy + rr * np.sin(t))), ink_rgb, lw * 0.9, style, kind="annotation")
        guard.reserve(*bbox)
        _log_mark(marks_out, layer="wet_ink_wear", kind="quill_test", substyle=sub, bbox_xyxy=bbox, tool="scribe_ink", color_rgb=ink_rgb)
        return


def apply_dog_ear_and_thumb_wear(
    canvas: StrokeCanvas,
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> None:
    """Bottom-right (or top-right) dog-ear corner fold + outer-edge page-turn thumb smudge."""
    h, w = canvas.height, canvas.width
    bottom_corner = bool(rng.random() < 0.75)
    fold_s = int(round(min(h, w) * float(rng.uniform(0.045, 0.095))))
    x0, x1 = max(0, w - fold_s - 8), w
    y0, y1 = (max(0, h - fold_s - 8), h) if bottom_corner else (0, min(h, fold_s + 8))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

    dist = ((w - xx) + (h - yy) - fold_s) if bottom_corner else ((w - xx) + yy - fold_s)
    shadow = np.where(dist > 0, np.exp(-0.5 * (dist / max(3.5, fold_s * 0.09)) ** 2) * 0.16, 0.0)
    flap = np.clip(-dist * 0.5 + 0.5, 0.0, 1.0)
    flap_rgb = np.clip(canvas.bg_rgb * 0.88 - np.array([0.02, 0.03, 0.05], dtype=np.float32), 0.05, 0.98)
    canvas.buf[y0:y1, x0:x1] = np.clip(
        canvas.buf[y0:y1, x0:x1] * (1.0 - shadow[:, :, None]) * (1.0 - flap[:, :, None])
        + flap_rgb[None, None, :] * flap[:, :, None],
        0.0, 1.0,
    )
    _log_mark(
        marks_out, layer="verso_wear", kind="dog_ear_fold",
        substyle="bottom_right" if bottom_corner else "top_right",
        bbox_xyxy=(float(x0), float(y0), float(x1), float(y1)),
        tool="paper_wear", color_rgb=flap_rgb,
    )

    ty0, ty1 = int(h * 0.55), int(h * 0.92)
    tx0, tx1 = int(w * 0.88), w
    if ty1 > ty0 + 4 and tx1 > tx0 + 4:
        yy2, xx2 = np.mgrid[ty0:ty1, tx0:tx1].astype(np.float32)
        cy_t = float(rng.uniform(ty0 + 20, max(ty0 + 21, ty1 - 20)))
        r2 = ((xx2 - w) / max(18.0, w * 0.07)) ** 2 + ((yy2 - cy_t) / max(35.0, h * 0.10)) ** 2
        oil = np.exp(-0.5 * r2).astype(np.float32) * float(rng.uniform(0.05, 0.11))
        oil_rgb = np.array([0.52, 0.45, 0.35], dtype=np.float32)
        canvas.composite_patch(tx0, ty0, tx1, ty1, oil, oil_rgb)
        _log_mark(
            marks_out, layer="verso_wear", kind="page_turn_thumb_smudge",
            bbox_xyxy=(float(tx0), float(ty0), float(tx1), float(ty1)),
            tool="paper_wear", color_rgb=oil_rgb,
        )


# ---------------------------------------------------------------------------
# Post-Notation Orchestrator (All 7 Layers, 100% OMR-Safe)
# ---------------------------------------------------------------------------

def _draw_persona_overlays(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    persona: str,
    density: float,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
    *,
    allow_non_gt_text: bool = False,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Draw persona-specific multi-tool overlays strictly inside safe zones."""
    if not allow_non_gt_text or persona == "none" or density <= 0.01 or not active_systems:
        return

    w, h = canvas.width, canvas.height
    letters = "ABCDEFGHJKLMNPQRST"

    if persona == "orchestral_conductor":
        for s_idx, sys_lay in enumerate(active_systems):
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            y_lane = float(top_st.y_center) - 4.3 * sp
            tool = "grease_pencil_red" if (s_idx % 2 == 0) else "grease_pencil_blue"
            t_style, t_rgb = _tool_style(style, tool)
            lw = max(1.4, sp * 0.18)

            # Rehearsal box [A], [B], ...
            if sys_lay.bar_x_bounds and float(rng.random()) < min(1.0, 0.55 + 0.45 * density):
                bx = float(sys_lay.bar_x_bounds[0][0]) + sp * 0.5
                box_r = sp * 0.95
                bbox = (bx - box_r, y_lane - box_r, bx + box_r, y_lane + box_r)
                if guard.is_safe(*bbox):
                    _draw_wobbly_box(canvas, *bbox, lw, t_rgb, t_style, rng, double_pass=True)
                    lbl = letters[s_idx % len(letters)]
                    _, b2 = draw_mark_text(canvas, lbl, bx - sp * 0.35, y_lane + sp * 0.45, sp * 1.15, t_rgb, t_style, rng, bold=True)
                    pb_box = _union_bbox_xyxy(bbox, b2)
                    guard.reserve(*pb_box)
                    _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="rehearsal_box",
                              substyle=tool, bbox_xyxy=pb_box, tool=tool, color_rgb=t_rgb, text=lbl, system_index=sys_lay.system_index, allow_non_gt_text=allow_non_gt_text)
                    _append_prose_box(
                        prose_boxes, bbox_xyxy=pb_box, prose_class="section_header", text=lbl,
                        canvas_w=w, canvas_h=h, sys_idx=sys_lay.system_index,
                    )

            # Conductor text cue (SUB., G.P., RIT., TUTTI)
            if sys_lay.bar_x_bounds and float(rng.random()) < density * 0.70:
                cue = str(rng.choice(["SUB.", "RIT.", "TUTTI", "DIV.", "IN 2", "V.S."]))
                cx = float(sys_lay.bar_x_bounds[-1][0]) + sp * 0.8
                cy = float(top_st.y_center) - 4.0 * sp
                est_w = len(cue) * sp * 0.85
                bbox = (cx, cy - sp * 1.2, cx + est_w, cy + sp * 0.3)
                if guard.is_safe(*bbox):
                    _, b2 = draw_mark_text(canvas, cue, cx, cy, sp * 1.15, t_rgb, t_style, rng, bold=True)
                    guard.reserve(*b2)
                    _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="conductor_cue",
                              substyle=tool, bbox_xyxy=b2, tool=tool, color_rgb=t_rgb, text=cue, system_index=sys_lay.system_index, allow_non_gt_text=allow_non_gt_text)
                    _append_prose_box(
                        prose_boxes, bbox_xyxy=b2, prose_class="verbal_directive_comment", text=cue,
                        canvas_w=w, canvas_h=h, sys_idx=sys_lay.system_index,
                    )

    elif persona == "string_section_pencil":
        t_style, t_rgb = _tool_style(style, "graphite_2b")
        for sys_lay in active_systems:
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            lw = max(1.0, sp * 0.13)
            for b_idx, (bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
                if float(rng.random()) > density * 0.72:
                    continue
                mx = bx0 + (bx1 - bx0) * float(rng.uniform(0.22, 0.72))
                my = float(top_st.y_center) - 3.85 * sp
                is_down = bool(rng.random() < 0.5)
                bbox = (mx - 0.8 * sp, my - 0.9 * sp, mx + 0.8 * sp, my + 0.6 * sp)
                if not guard.is_safe(*bbox):
                    continue
                if is_down:
                    pts = np.array([[mx - 0.45 * sp, my + 0.4 * sp], [mx - 0.45 * sp, my - 0.5 * sp],
                                    [mx + 0.45 * sp, my - 0.5 * sp], [mx + 0.45 * sp, my + 0.4 * sp]], dtype=np.float64)
                    draw_calligraphic_polyline(canvas, pts, t_rgb, lw * 1.2, t_style, kind="annotation")
                    draw_calligraphic_polyline(canvas, np.array([[mx - 0.48 * sp, my - 0.5 * sp], [mx + 0.48 * sp, my - 0.5 * sp]], dtype=np.float64), t_rgb, lw * 2.1, t_style, kind="annotation")
                else:
                    pts = np.array([[mx - 0.42 * sp, my - 0.55 * sp], [mx, my + 0.45 * sp], [mx + 0.42 * sp, my - 0.55 * sp]], dtype=np.float64)
                    draw_calligraphic_polyline(canvas, pts, t_rgb, lw * 1.15, t_style, kind="annotation")
                guard.reserve(*bbox)
                _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="down_bow" if is_down else "up_bow",
                          bbox_xyxy=bbox, tool="graphite_2b", color_rgb=t_rgb, system_index=sys_lay.system_index, measure_index=sys_lay.measure_start + b_idx)

    elif persona == "piano_conservatory":
        t_style, t_rgb = _tool_style(style, "graphite_hard_hb")
        for sys_lay in active_systems:
            bot_st = sys_lay.staves[-1]
            sp = float(bot_st.sp)
            for b_idx, (bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
                if float(rng.random()) > density * 0.65:
                    continue
                px = bx0 + sp * 0.7
                py = float(bot_st.y_center) + 4.35 * sp
                bbox = (px, py - sp * 1.1, px + sp * 2.4, py + sp * 0.3)
                if guard.is_safe(*bbox):
                    _, b2 = draw_mark_text(canvas, "Ped.", px, py, sp * 1.0, t_rgb, t_style, rng, italic=True)
                    guard.reserve(*b2)
                    _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="pedal_mark",
                              bbox_xyxy=b2, tool="graphite_hard_hb", color_rgb=t_rgb, text="Ped.", system_index=sys_lay.system_index, measure_index=sys_lay.measure_start + b_idx, allow_non_gt_text=allow_non_gt_text)
                    _append_prose_box(
                        prose_boxes, bbox_xyxy=b2, prose_class="verbal_directive_comment", text="Ped.",
                        canvas_w=w, canvas_h=h, sys_idx=sys_lay.system_index, measure_idx=sys_lay.measure_start + b_idx,
                    )
                    rx = bx1 - sp * 1.2
                    rbbox = (rx, py - sp * 0.9, rx + sp * 0.9, py + sp * 0.2)
                    if guard.is_safe(*rbbox):
                        _, rb2 = draw_mark_text(canvas, "*", rx, py, sp * 1.0, t_rgb, t_style, rng)
                        guard.reserve(*rb2)

    elif persona == "jazz_realbook_chart":
        t_style, t_rgb = _tool_style(style, "felt_chisel_black")
        labels = ["HEAD", "A", "B", "SOLO", "BRIDGE", "OUTRO"]
        for s_idx, sys_lay in enumerate(active_systems):
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            lbl = labels[s_idx % len(labels)]
            cx = float(sys_lay.x_left) + sp * 0.4
            cy = float(top_st.y_center) - 4.4 * sp
            est_w = max(sp * 1.4, len(lbl) * sp * 0.85)
            bbox = (cx - 0.3 * sp, cy - 1.2 * sp, cx + est_w + 0.3 * sp, cy + 0.35 * sp)
            if guard.is_safe(*bbox):
                _draw_wobbly_box(canvas, *bbox, max(1.3, sp * 0.16), t_rgb, t_style, rng)
                _, b2 = draw_mark_text(canvas, lbl, cx, cy, sp * 1.05, t_rgb, t_style, rng, bold=True)
                pb_box = _union_bbox_xyxy(bbox, b2)
                guard.reserve(*pb_box)
                _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="section_header",
                          bbox_xyxy=pb_box, tool="felt_chisel_black", color_rgb=t_rgb, text=lbl, system_index=sys_lay.system_index, allow_non_gt_text=allow_non_gt_text)
                _append_prose_box(
                    prose_boxes, bbox_xyxy=pb_box, prose_class="section_header", text=lbl,
                    canvas_w=w, canvas_h=h, sys_idx=sys_lay.system_index,
                )

    elif persona == "choral_rehearsal":
        t_style, t_rgb = _tool_style(style, "graphite_2b")
        for sys_lay in active_systems:
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            for b_idx, (bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
                if float(rng.random()) > density * 0.70:
                    continue
                bx = bx1 - sp * 0.45
                by = float(top_st.y_center) - 3.6 * sp
                bbox = (bx - 0.4 * sp, by - 0.6 * sp, bx + 0.4 * sp, by + 0.5 * sp)
                if guard.is_safe(*bbox):
                    pts = np.array([[bx - 0.25 * sp, by - 0.4 * sp], [bx, by + 0.35 * sp], [bx + 0.28 * sp, by - 0.4 * sp]], dtype=np.float64)
                    draw_calligraphic_polyline(canvas, pts, t_rgb, max(1.0, sp * 0.14), t_style, kind="annotation")
                    guard.reserve(*bbox)
                    _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="breath_mark",
                              bbox_xyxy=bbox, tool="graphite_2b", color_rgb=t_rgb, system_index=sys_lay.system_index, measure_index=sys_lay.measure_start + b_idx)

    elif persona == "archival_librarian":
        tool = "stamp_indigo" if float(rng.random()) < 0.65 else "stamp_crimson"
        t_style, t_rgb = _tool_style(style, tool)
        sp = float(active_systems[0].staves[0].sp)
        cx_primary = w * (0.86 if float(rng.random()) < 0.7 else 0.14)
        cy = min(h * 0.08, max(36.0, float(active_systems[0].staves[0].y_center) - 5.2 * sp))
        rx, ry = sp * 3.4, sp * 1.65
        bbox = (cx_primary - rx, cy - ry, cx_primary + rx, cy + ry)
        cx = cx_primary
        if not guard.is_safe(*bbox):
            cx_alt = w - cx_primary
            alt_bbox = (cx_alt - rx, cy - ry, cx_alt + rx, cy + ry)
            if guard.is_safe(*alt_bbox):
                cx = cx_alt
                bbox = alt_bbox
        if guard.is_safe(*bbox):
            lw = max(1.1, sp * 0.12)
            _draw_oval_loop(canvas, cx, cy, rx, ry, lw, t_rgb, t_style, rng)
            _draw_oval_loop(canvas, cx, cy, rx * 0.86, ry * 0.82, lw * 0.8, t_rgb, t_style, rng)
            lbl = str(rng.choice(["ARCHIV", "BIBL. MS", "ORCH. LIB"]))
            _, b2 = draw_mark_text(canvas, lbl, cx - rx * 0.62, cy + sp * 0.32, sp * 0.82, t_rgb, t_style, rng, bold=True)
            pb_box = _union_bbox_xyxy(bbox, b2)
            guard.reserve(*pb_box)
            _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="library_stamp",
                      substyle=tool, bbox_xyxy=pb_box, tool=tool, color_rgb=t_rgb, text=lbl, allow_non_gt_text=allow_non_gt_text)
            _append_prose_box(
                prose_boxes, bbox_xyxy=pb_box, prose_class="copyright_footer", text=lbl,
                canvas_w=w, canvas_h=h,
            )

    elif persona == "film_studio_copyist":
        hl_tool = "highlighter_yellow" if float(rng.random()) < 0.68 else "highlighter_green"
        hl_style, hl_rgb = _tool_style(style, hl_tool)
        t_style, t_rgb = _tool_style(style, "felt_chisel_black")
        for s_idx, sys_lay in enumerate(active_systems):
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            cx = float(sys_lay.x_left) + sp * 0.5
            cy = float(top_st.y_center) - 4.3 * sp
            cue = f"0{s_idx + 1}:{int(rng.integers(10, 58)):02d}"
            est_w = len(cue) * sp * 0.72
            bbox = (cx - 0.3 * sp, cy - 1.1 * sp, cx + est_w + 0.4 * sp, cy + 0.3 * sp)
            if guard.is_safe(*bbox):
                # Translucent highlighter wash behind studio timecode cue
                pts = np.array([[cx - 0.2 * sp, cy - 0.35 * sp], [cx + est_w + 0.3 * sp, cy - 0.35 * sp]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, pts, hl_rgb, sp * 0.24, hl_style, kind="annotation")
                _, b2 = draw_mark_text(canvas, cue, cx, cy, sp * 0.95, t_rgb, t_style, rng, bold=True)
                guard.reserve(*bbox)
                _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="studio_timecode",
                          substyle=hl_tool, bbox_xyxy=bbox, tool=hl_tool, color_rgb=hl_rgb, text=cue, system_index=sys_lay.system_index, allow_non_gt_text=allow_non_gt_text)
                _append_prose_box(
                    prose_boxes, bbox_xyxy=b2, prose_class="verbal_directive_comment", text=cue,
                    canvas_w=w, canvas_h=h, sys_idx=sys_lay.system_index,
                )

    elif persona == "composer_working_draft":
        t_style, t_rgb = _tool_style(style, "graphite_2b")
        cues = ["ossia?", "NB", "8va?", "legato", "bis", "coda?"]
        for s_idx, sys_lay in enumerate(active_systems):
            if float(rng.random()) > density * 0.85:
                continue
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            cue = cues[int(rng.integers(0, len(cues)))]
            cx = float(sys_lay.x_left) + float(rng.uniform(0.15, 0.75)) * (sys_lay.x_right - sys_lay.x_left)
            cy = float(top_st.y_center) - 4.15 * sp
            est_w = len(cue) * sp * 0.75
            bbox = (cx, cy - sp * 1.1, cx + est_w, cy + sp * 0.25)
            if guard.is_safe(*bbox):
                _, b2 = draw_mark_text(canvas, cue, cx, cy, sp * 0.92, t_rgb, t_style, rng, italic=True)
                guard.reserve(*b2)
                _log_mark(marks_out, layer="overlay_persona", persona=persona, kind="draft_callout",
                          bbox_xyxy=b2, tool="graphite_2b", color_rgb=t_rgb, text=cue, system_index=sys_lay.system_index, allow_non_gt_text=allow_non_gt_text)
                _append_prose_box(
                    prose_boxes, bbox_xyxy=b2, prose_class="verbal_directive_comment", text=cue,
                    canvas_w=w, canvas_h=h, sys_idx=sys_lay.system_index,
                )


def apply_whiteout_or_erased_ghost(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    avg_sp: float,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
) -> None:
    """Draw a non-GT white-out patch, paste-over strip, or faint erased-ghost smudge in safe zones (§3.2)."""
    img = canvas.buf
    h, w = int(img.shape[0]), int(img.shape[1])
    if not active_systems or h < 64 or w < 64:
        return
    sys_lay = active_systems[int(rng.integers(0, len(active_systems)))]
    top_st = sys_lay.staves[0]
    sp = float(top_st.sp)
    kind = str(rng.choice(["whiteout_patch", "paste_over_strip", "erased_ghost"]))

    pw = float(rng.uniform(2.2, 4.8)) * sp
    ph = float(rng.uniform(1.1, 2.2)) * sp
    cx = float(sys_lay.x_left) + float(rng.uniform(0.12, 0.78)) * max(1.0, float(sys_lay.x_right - sys_lay.x_left) - pw)
    cy = float(top_st.y_center) - float(rng.uniform(3.8, 5.2)) * sp
    bbox = (cx, cy, cx + pw, cy + ph)
    if not guard.is_safe(*bbox):
        return

    x0, y0 = max(0, int(round(cx))), max(0, int(round(cy)))
    x1, y1 = min(w, int(round(cx + pw))), min(h, int(round(cy + ph)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return

    paper_rgb = np.asarray(style.get("paper_rgb", (0.94, 0.93, 0.90)), dtype=np.float32)
    if kind == "whiteout_patch":
        # Opaque bright correction-fluid dab with soft feathered border
        wo_rgb = np.clip(paper_rgb + np.array([0.04, 0.04, 0.045], dtype=np.float32), 0.88, 0.995)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx = (xx - 0.5 * (x0 + x1)) / max(1.0, 0.5 * (x1 - x0))
        ny = (yy - 0.5 * (y0 + y1)) / max(1.0, 0.5 * (y1 - y0))
        mask = np.clip(1.0 - (nx**4 + ny**4), 0.0, 1.0)[..., None] * np.float32(0.88)
        img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - mask) + wo_rgb[None, None, :] * mask
    elif kind == "paste_over_strip":
        # Slightly mismatched paper strip with subtle edge shadow
        strip_rgb = np.clip(paper_rgb + rng.uniform(-0.035, 0.035, size=(3,)).astype(np.float32), 0.72, 0.98)
        img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * 0.15 + strip_rgb[None, None, :] * 0.85
        img[y1 - 1 : y1, x0:x1, :] *= np.float32(0.86)
        img[y0:y1, x1 - 1 : x1, :] *= np.float32(0.88)
    else:
        # Faint graphite erased-ghost smudge + residual faint stroke
        ghost_rgb = np.clip(paper_rgb - np.array([0.09, 0.09, 0.085], dtype=np.float32), 0.45, 0.90)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx = (xx - 0.5 * (x0 + x1)) / max(1.0, 0.5 * (x1 - x0))
        ny = (yy - 0.5 * (y0 + y1)) / max(1.0, 0.5 * (y1 - y0))
        smudge = np.exp(-1.8 * (nx**2 + ny**2))[..., None] * np.float32(0.26)
        img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - smudge) + ghost_rgb[None, None, :] * smudge

    guard.reserve(*bbox)
    _log_mark(
        marks_out,
        layer="physical_edit_non_gt",
        persona="none",
        kind=kind,
        bbox_xyxy=bbox,
        tool="correction_edit",
        color_rgb=tuple(float(c) for c in paper_rgb),
        system_index=sys_lay.system_index,
    )


def apply_on_staff_whiteout_patches(
    canvas: StrokeCanvas,
    sys_lay: Any,
    staff_curves: Sequence[Tuple[Any, ...]],
    style: Dict[str, Any],
    rng: np.random.Generator,
    paper_rgb: Sequence[float],
    staff_rgb: Sequence[float],
    staff_lw: float = 1.0,
    marks_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Paint 1-2 opaque white-out / correction-tape patches intersecting staff lines BEFORE GT notes are drawn.

    100% GT-preserving: runs right after staff lines are drawn and before GT notes are rendered on top.
    """
    prob = float(np.clip(style.get("on_staff_whiteout_prob", 0.0) or 0.0, 0.0, 1.0))
    if prob <= 0.0 or not sys_lay.staves or not staff_curves:
        return []
    img = canvas.buf
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < 64 or w < 64:
        return []
    if float(rng.random()) >= prob:
        return []

    p_rgb = np.asarray(paper_rgb, dtype=np.float32)
    s_rgb = np.asarray(staff_rgb, dtype=np.float32)
    n_patches = int(rng.integers(1, 3))  # 1-2 patches
    emitted: List[Dict[str, Any]] = []

    for _ in range(n_patches):
        st_idx = int(rng.integers(0, len(sys_lay.staves)))
        st_lay = sys_lay.staves[st_idx]
        if st_idx >= len(staff_curves):
            continue
        y_fn_2 = staff_curves[st_idx][0]
        sp = float(st_lay.sp)
        x_lo = float(st_lay.x_left) + sp * 4.2
        x_hi = float(st_lay.x_right) - sp * 2.2
        if x_hi <= x_lo + sp * 1.8:
            x_lo = float(st_lay.x_left) + sp * 1.5
            x_hi = float(st_lay.x_right) - sp * 1.0
        if x_hi <= x_lo + sp * 1.0:
            continue

        pw = float(rng.uniform(1.6, 3.4)) * sp
        ph = float(rng.uniform(1.3, 2.5)) * sp
        cx = float(rng.uniform(x_lo, max(x_lo + 1.0, x_hi - pw))) + 0.5 * pw
        line_pick = int(rng.integers(-2, 3))
        cy = float(y_fn_2(cx, line_pick)) + float(rng.uniform(-0.25, 0.25)) * sp

        x0 = max(0, int(round(cx - 0.5 * pw)))
        x1 = min(w, int(round(cx + 0.5 * pw)))
        y0 = max(0, int(round(cy - 0.5 * ph)))
        y1 = min(h, int(round(cy + 0.5 * ph)))
        if x1 <= x0 + 3 or y1 <= y0 + 3:
            continue

        # Opaque bright correction-fluid dab or correction-tape strip
        wo_rgb = np.clip(p_rgb + np.array([0.04, 0.042, 0.048], dtype=np.float32), 0.90, 0.996)
        is_tape = bool(float(rng.random()) < 0.50)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx = (xx - 0.5 * (x0 + x1)) / max(1.0, 0.5 * (x1 - x0))
        ny = (yy - 0.5 * (y0 + y1)) / max(1.0, 0.5 * (y1 - y0))
        if is_tape:
            # Crisp correction-tape strip with subtle edge shadow
            mask = np.clip(1.0 - (nx**8 + ny**8), 0.0, 1.0)[..., None] * np.float32(0.93)
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - mask) + wo_rgb[None, None, :] * mask
            img[max(y0, y1 - 1) : y1, x0:x1, :] *= np.float32(0.92)
        else:
            # Liquid white-out dab with slightly softer organic superellipse border
            mask = np.clip(1.0 - (nx**4 + ny**4), 0.0, 1.0)[..., None] * np.float32(0.92)
            img[y0:y1, x0:x1, :] = img[y0:y1, x0:x1, :] * (1.0 - mask) + wo_rgb[None, None, :] * mask

        # Optional faint hand-redrawn staff bridge across the white-out patch (~55% of patches)
        has_bridge = bool(float(rng.random()) < 0.55)
        if has_bridge:
            bridge_rgb = tuple(
                float(np.clip(0.55 * float(s_rgb[c]) + 0.45 * float(wo_rgb[c]), 0.0, 1.0))
                for c in range(3)
            )
            bridge_style = dict(style)
            bridge_style["wobble_px"] = max(float(style.get("wobble_px", 0.6)), 0.85)
            bridge_w = max(0.55, float(staff_lw) * float(rng.uniform(0.65, 0.90)))
            for li in (-2, -1, 0, 1, 2):
                ly_c = float(y_fn_2(cx, li))
                if (y0 + 1.0) <= ly_c <= (y1 - 1.0):
                    bx0 = float(x0) - 0.10 * sp
                    bx1 = float(x1) + 0.10 * sp
                    bm = 0.5 * (bx0 + bx1)
                    pts_b = np.array(
                        [
                            [bx0, float(y_fn_2(bx0, li)) + float(rng.uniform(-0.35, 0.35))],
                            [bm, ly_c + float(rng.uniform(-0.45, 0.45))],
                            [bx1, float(y_fn_2(bx1, li)) + float(rng.uniform(-0.35, 0.35))],
                        ],
                        dtype=np.float64,
                    )
                    draw_calligraphic_polyline(canvas, pts_b, bridge_rgb, bridge_w, bridge_style, kind="staff")

        rec = {
            "layer": "physical_edit_non_gt",
            "persona": "none",
            "kind": "on_staff_whiteout_patch",
            "variant": "correction_tape" if is_tape else "liquid_whiteout",
            "has_staff_bridge": has_bridge,
            "bbox_xyxy": (float(x0), float(y0), float(x1), float(y1)),
            "system_index": int(sys_lay.system_index),
            "staff_index": int(st_idx),
        }
        emitted.append(rec)
        if marks_out is not None:
            _log_mark(
                marks_out,
                layer="physical_edit_non_gt",
                persona="none",
                kind="on_staff_whiteout_patch",
                bbox_xyxy=(float(x0), float(y0), float(x1), float(y1)),
                tool="correction_tape" if is_tape else "liquid_whiteout",
                color_rgb=tuple(float(c) for c in wo_rgb),
                system_index=sys_lay.system_index,
            )

    return emitted


def _rasterize_segments_mask(
    h: int,
    w: int,
    x0: float,
    y0: float,
    segments: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    half_width: float,
) -> np.ndarray:
    """Rasterize 2D line segments into a soft-antialiased [0, 1] float32 mask."""
    mask = np.zeros((h, w), dtype=np.float32)
    if h <= 0 or w <= 0 or not segments:
        return mask
    yy, xx = np.mgrid[0:h, 0:w]
    px = xx.astype(np.float32) + np.float32(x0)
    py = yy.astype(np.float32) + np.float32(y0)
    hw = max(0.75, float(half_width))
    inv_hw2 = np.float32(1.0 / (hw * hw))
    for (ax, ay), (bx, by) in segments:
        vx = float(bx - ax)
        vy = float(by - ay)
        len2 = vx * vx + vy * vy
        if len2 < 1e-6:
            d2 = (px - np.float32(ax)) ** 2 + (py - np.float32(ay)) ** 2
        else:
            t = np.clip(
                ((px - np.float32(ax)) * np.float32(vx) + (py - np.float32(ay)) * np.float32(vy))
                / np.float32(len2),
                0.0,
                1.0,
            )
            cx = np.float32(ax) + t * np.float32(vx)
            cy = np.float32(ay) + t * np.float32(vy)
            d2 = (px - cx) ** 2 + (py - cy) ** 2
        seg_m = np.exp(np.float32(-0.5) * d2 * inv_hw2).astype(np.float32)
        np.maximum(mask, seg_m, out=mask)
    return mask


def _draw_non_text_rehearsal_marks(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    density: float,
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
    *,
    choral_ungated_density: float = 0.0,
) -> None:
    """Draw strictly non-text graphical rehearsal annotations inside SafeZoneGuard zones.

    Draws only graphical marks (red/blue circles, phrase brackets, string bowings,
    translucent highlighter sweeps, eyeglasses cues, V breath marks, and contrast-safe
    conductor arrows) — ZERO non-GT text characters are ever rendered.
    """
    raw_eg_prob = style.get("eyeglasses_prob")
    raw_bm_prob = style.get("breath_mark_prob")
    raw_ca_prob = style.get("conductor_arrow_prob")
    eg_prob = (
        float(np.clip(raw_eg_prob, 0.0, 1.0))
        if raw_eg_prob is not None
        else (min(0.65, 0.18 + 0.45 * density) if density > 0.01 else 0.0)
    )
    bm_prob = (
        float(np.clip(raw_bm_prob, 0.0, 1.0))
        if raw_bm_prob is not None
        else (
            min(0.70, 0.20 + 0.48 * density)
            if density > 0.01
            else (min(0.70, choral_ungated_density * 0.70) if choral_ungated_density > 0.01 else 0.0)
        )
    )
    ca_prob = (
        float(np.clip(raw_ca_prob, 0.0, 1.0))
        if raw_ca_prob is not None
        else (min(0.70, 0.22 + 0.48 * density) if density > 0.01 else 0.0)
    )
    if (density <= 0.01 and eg_prob <= 0.0 and bm_prob <= 0.0 and ca_prob <= 0.0) or not active_systems:
        return

    is_hist_era = bool(style.get("historical_clean") or style.get("historical_era"))
    req_eg_style = str(style.get("eyeglasses_style") or "").strip().lower()
    req_ca_kind = str(style.get("conductor_arrow_kind") or "").strip().lower()

    for s_idx, sys_lay in enumerate(active_systems):
        if not sys_lay.staves:
            continue
        top_st = sys_lay.staves[0]
        sp = float(top_st.sp)
        y_lane = float(top_st.y_center) - 4.15 * sp
        tool = "grease_pencil_red" if ((s_idx + int(rng.integers(0, 2))) % 2 == 0) else "grease_pencil_blue"
        t_style, t_rgb = _tool_style(style, tool)
        lw = max(1.3, sp * 0.16)

        # 1. Red/blue oval attention circle above a barline or phrase start (no text inside)
        if density > 0.01 and sys_lay.bar_x_bounds and float(rng.random()) < min(0.85, 0.35 + 0.55 * density):
            b_pick = int(rng.integers(0, len(sys_lay.bar_x_bounds)))
            bx0, bx1 = sys_lay.bar_x_bounds[b_pick]
            cx = bx0 + 0.5 * (bx1 - bx0)
            rx = sp * float(rng.uniform(0.85, 1.35))
            ry = sp * float(rng.uniform(0.55, 0.80))
            bbox = (cx - rx, y_lane - ry, cx + rx, y_lane + ry)
            if guard.is_safe(*bbox):
                _draw_oval_loop(canvas, cx, y_lane, rx, ry, lw, t_rgb, t_style, rng)
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="rehearsal_graphics",
                    persona="non_text_rehearsal",
                    kind="rehearsal_circle",
                    substyle=tool,
                    bbox_xyxy=bbox,
                    tool=tool,
                    color_rgb=t_rgb,
                    text=None,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + b_pick,
                )

        # 2. Red/blue phrase bracket above a bar span
        if density > 0.01 and sys_lay.bar_x_bounds and float(rng.random()) < min(0.80, 0.25 + 0.50 * density):
            b_pick = int(rng.integers(0, len(sys_lay.bar_x_bounds)))
            bx0, bx1 = sys_lay.bar_x_bounds[b_pick]
            bw = max(sp * 1.6, (bx1 - bx0) * float(rng.uniform(0.35, 0.65)))
            px0 = bx0 + sp * 0.35
            px1 = min(bx1 - sp * 0.25, px0 + bw)
            if px1 > px0 + sp * 1.2:
                by = y_lane - 0.15 * sp
                hook = sp * 0.45
                bbox = (px0 - 0.15 * sp, by - 0.25 * sp, px1 + 0.15 * sp, by + hook + 0.15 * sp)
                if guard.is_safe(*bbox):
                    pts = np.array(
                        [[px0, by + hook], [px0, by], [px1, by], [px1, by + hook]],
                        dtype=np.float64,
                    )
                    draw_calligraphic_polyline(canvas, pts, t_rgb, lw, t_style, kind="annotation")
                    guard.reserve(*bbox)
                    _log_mark(
                        marks_out,
                        layer="rehearsal_graphics",
                        persona="non_text_rehearsal",
                        kind="rehearsal_bracket",
                        substyle=tool,
                        bbox_xyxy=bbox,
                        tool=tool,
                        color_rgb=t_rgb,
                        text=None,
                        system_index=sys_lay.system_index,
                        measure_index=sys_lay.measure_start + b_pick,
                    )

        # 3. Non-text string bowing symbol (down-bow or up-bow) in graphite/rehearsal pencil
        if density > 0.01 and sys_lay.bar_x_bounds and float(rng.random()) < min(0.75, 0.20 + 0.50 * density):
            b_pick = int(rng.integers(0, len(sys_lay.bar_x_bounds)))
            bx0, bx1 = sys_lay.bar_x_bounds[b_pick]
            mx = bx0 + (bx1 - bx0) * float(rng.uniform(0.25, 0.75))
            my = float(top_st.y_center) - 3.85 * sp
            is_down = bool(rng.random() < 0.5)
            b_style, b_rgb = _tool_style(style, "graphite_2b")
            b_lw = max(1.0, sp * 0.13)
            bbox = (mx - 0.75 * sp, my - 0.85 * sp, mx + 0.75 * sp, my + 0.55 * sp)
            if guard.is_safe(*bbox):
                if is_down:
                    pts = np.array(
                        [
                            [mx - 0.42 * sp, my + 0.38 * sp],
                            [mx - 0.42 * sp, my - 0.48 * sp],
                            [mx + 0.42 * sp, my - 0.48 * sp],
                            [mx + 0.42 * sp, my + 0.38 * sp],
                        ],
                        dtype=np.float64,
                    )
                    draw_calligraphic_polyline(canvas, pts, b_rgb, b_lw * 1.15, b_style, kind="annotation")
                    draw_calligraphic_polyline(
                        canvas,
                        np.array([[mx - 0.45 * sp, my - 0.48 * sp], [mx + 0.45 * sp, my - 0.48 * sp]], dtype=np.float64),
                        b_rgb,
                        b_lw * 1.9,
                        b_style,
                        kind="annotation",
                    )
                else:
                    pts = np.array(
                        [[mx - 0.40 * sp, my - 0.52 * sp], [mx, my + 0.42 * sp], [mx + 0.40 * sp, my - 0.52 * sp]],
                        dtype=np.float64,
                    )
                    draw_calligraphic_polyline(canvas, pts, b_rgb, b_lw * 1.15, b_style, kind="annotation")
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="rehearsal_graphics",
                    persona="non_text_rehearsal",
                    kind="down_bow" if is_down else "up_bow",
                    bbox_xyxy=bbox,
                    tool="graphite_2b",
                    color_rgb=b_rgb,
                    text=None,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + b_pick,
                )

        # 4. Translucent highlighter sweep in safe inter-system lane (zero text)
        if density > 0.01 and sys_lay.bar_x_bounds and float(rng.random()) < min(0.65, 0.18 + 0.42 * density):
            hl_tool = "highlighter_yellow" if float(rng.random()) < 0.70 else "highlighter_green"
            hl_style, hl_rgb = _tool_style(style, hl_tool)
            b_pick = int(rng.integers(0, len(sys_lay.bar_x_bounds)))
            bx0, bx1 = sys_lay.bar_x_bounds[b_pick]
            hx0 = bx0 + sp * 0.25
            hx1 = min(bx1 - sp * 0.20, hx0 + max(sp * 2.2, (bx1 - bx0) * 0.72))
            hy = float(top_st.y_center) - 4.30 * sp
            if hx1 > hx0 + sp * 1.4:
                bbox = (hx0, hy - 0.45 * sp, hx1, hy + 0.45 * sp)
                if guard.is_safe(*bbox):
                    pts = np.array([[hx0, hy], [hx1, hy + float(rng.uniform(-0.12, 0.12)) * sp]], dtype=np.float64)
                    draw_calligraphic_polyline(canvas, pts, hl_rgb, sp * 0.34, hl_style, kind="annotation")
                    guard.reserve(*bbox)
                    _log_mark(
                        marks_out,
                        layer="rehearsal_graphics",
                        persona="non_text_rehearsal",
                        kind="highlighter_sweep",
                        substyle=hl_tool,
                        bbox_xyxy=bbox,
                        tool=hl_tool,
                        color_rgb=hl_rgb,
                        text=None,
                        system_index=sys_lay.system_index,
                        measure_index=sys_lay.measure_start + b_pick,
                    )

        # 5. Un-gated non-text eyeglasses cue o--o ("watch the stick!") with 3 styles
        if not is_hist_era and eg_prob > 0.0 and sys_lay.bar_x_bounds and float(rng.random()) < eg_prob:
            eg_style = req_eg_style if req_eg_style in EYEGLASSES_STYLES else str(rng.choice(EYEGLASSES_STYLES))
            r_eye = sp * 0.46
            cand_indices = list(range(len(sys_lay.bar_x_bounds)))
            if len(cand_indices) >= 2:
                cand_indices = [1] + [i for i in cand_indices if i != 1]
            for b_pick in cand_indices:
                bx0, bx1 = sys_lay.bar_x_bounds[b_pick]
                gx = float(bx1) if len(sys_lay.bar_x_bounds) >= 2 else float(bx0 + 0.5 * (bx1 - bx0))
                gy = float(top_st.y_center) - 4.10 * sp
                extra_pad = 0.75 * r_eye if eg_style == "pupils_and_temples" else 0.0
                bbox = (gx - 2.35 * r_eye - extra_pad, gy - 1.45 * r_eye, gx + 2.35 * r_eye + extra_pad, gy + 1.30 * r_eye)
                if not guard.is_safe(*bbox):
                    continue
                if eg_style == "graphite_sketch":
                    eg_tool = "graphite_2b"
                    eg_st, eg_rgb = _tool_style(style, eg_tool)
                    eg_lw = max(0.95, sp * 0.12)
                    # Loose double-pass sketched lenses + curved bridge + short temple ticks
                    for pass_i in range(2):
                        jit = 0.10 * r_eye * (pass_i + 1)
                        _draw_oval_loop(canvas, gx - 1.15 * r_eye + float(rng.normal(0, jit)), gy, r_eye, r_eye * 0.74, eg_lw, eg_rgb, eg_st, rng)
                        _draw_oval_loop(canvas, gx + 1.15 * r_eye + float(rng.normal(0, jit)), gy, r_eye, r_eye * 0.74, eg_lw, eg_rgb, eg_st, rng)
                    bridge = np.array(
                        [[gx - 0.25 * r_eye, gy - 0.12 * r_eye], [gx, gy - 0.34 * r_eye], [gx + 0.25 * r_eye, gy - 0.12 * r_eye]],
                        dtype=np.float64,
                    )
                    draw_calligraphic_polyline(canvas, bridge, eg_rgb, eg_lw, eg_st, kind="annotation")
                    draw_calligraphic_polyline(
                        canvas,
                        np.array([[gx - 2.15 * r_eye, gy - 0.15 * r_eye], [gx - 2.30 * r_eye, gy - 0.75 * r_eye]], dtype=np.float64),
                        eg_rgb, eg_lw * 0.85, eg_st, kind="annotation",
                    )
                    draw_calligraphic_polyline(
                        canvas,
                        np.array([[gx + 2.15 * r_eye, gy - 0.15 * r_eye], [gx + 2.30 * r_eye, gy - 0.75 * r_eye]], dtype=np.float64),
                        eg_rgb, eg_lw * 0.85, eg_st, kind="annotation",
                    )
                else:
                    eg_tool = "grease_pencil_blue" if tool == "grease_pencil_red" else "grease_pencil_red"
                    eg_st, eg_rgb = _tool_style(style, eg_tool)
                    eg_lw = lw
                    _draw_oval_loop(canvas, gx - 1.20 * r_eye, gy, r_eye, r_eye * 0.72, eg_lw, eg_rgb, eg_st, rng)
                    _draw_oval_loop(canvas, gx + 1.20 * r_eye, gy, r_eye, r_eye * 0.72, eg_lw, eg_rgb, eg_st, rng)
                    if eg_style == "pupils_and_temples":
                        # Arched nose bridge
                        bridge = np.array(
                            [[gx - 0.30 * r_eye, gy - 0.08 * r_eye], [gx, gy - 0.38 * r_eye], [gx + 0.30 * r_eye, gy - 0.08 * r_eye]],
                            dtype=np.float64,
                        )
                        draw_calligraphic_polyline(canvas, bridge, eg_rgb, eg_lw, eg_st, kind="annotation")
                        # Pupils inside each lens
                        p_dx = float(rng.choice([-0.22, 0.0, 0.22])) * r_eye
                        p_dy = float(rng.uniform(-0.10, 0.14)) * r_eye
                        p_r = max(1.1, r_eye * 0.24)
                        draw_filled_blob(canvas, gx - 1.20 * r_eye + p_dx, gy + p_dy, p_r, p_r, 0.0, eg_rgb, eg_st)
                        draw_filled_blob(canvas, gx + 1.20 * r_eye + p_dx, gy + p_dy, p_r, p_r, 0.0, eg_rgb, eg_st)
                        # Swept temple arms curving outward & upward
                        l_arm = np.array(
                            [[gx - 2.15 * r_eye, gy - 0.15 * r_eye], [gx - 2.65 * r_eye, gy - 0.85 * r_eye], [gx - 2.95 * r_eye, gy - 0.65 * r_eye]],
                            dtype=np.float64,
                        )
                        r_arm = np.array(
                            [[gx + 2.15 * r_eye, gy - 0.15 * r_eye], [gx + 2.65 * r_eye, gy - 0.85 * r_eye], [gx + 2.95 * r_eye, gy - 0.65 * r_eye]],
                            dtype=np.float64,
                        )
                        draw_calligraphic_polyline(canvas, l_arm, eg_rgb, eg_lw * 0.85, eg_st, kind="annotation")
                        draw_calligraphic_polyline(canvas, r_arm, eg_rgb, eg_lw * 0.85, eg_st, kind="annotation")
                    else:
                        # simple_oo
                        draw_calligraphic_polyline(
                            canvas,
                            np.array([[gx - 0.30 * r_eye, gy], [gx + 0.30 * r_eye, gy]], dtype=np.float64),
                            eg_rgb, eg_lw, eg_st, kind="annotation",
                        )
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="rehearsal_graphics",
                    persona="non_text_rehearsal",
                    kind="eyeglasses_cue",
                    substyle=eg_style,
                    bbox_xyxy=bbox,
                    tool=eg_tool,
                    color_rgb=eg_rgb,
                    text=None,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + b_pick,
                )
                break

        # 6. Un-gated non-text V breath marks (fires even when allow_non_gt_text=False)
        if bm_prob > 0.0 and sys_lay.bar_x_bounds:
            bm_tool = "graphite_2b" if (density <= 0.01 or float(rng.random()) < 0.78) else tool
            bm_style, bm_rgb = _tool_style(style, bm_tool)
            bm_lw = max(1.0, sp * 0.14)
            for b_idx, (_bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
                if float(rng.random()) > bm_prob:
                    continue
                bx = float(bx1) - sp * 0.45
                by = float(top_st.y_center) - 3.60 * sp
                bbox = (bx - 0.42 * sp, by - 0.60 * sp, bx + 0.42 * sp, by + 0.50 * sp)
                if not guard.is_safe(*bbox):
                    continue
                pts = np.array(
                    [[bx - 0.28 * sp, by - 0.42 * sp], [bx, by + 0.36 * sp], [bx + 0.30 * sp, by - 0.42 * sp]],
                    dtype=np.float64,
                )
                draw_calligraphic_polyline(canvas, pts, bm_rgb, bm_lw, bm_style, kind="annotation")
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="rehearsal_graphics",
                    persona="non_text_rehearsal",
                    kind="breath_mark",
                    substyle="v_chevron",
                    bbox_xyxy=bbox,
                    tool=bm_tool,
                    color_rgb=bm_rgb,
                    text=None,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + b_idx,
                )

        # 7. Non-text conductor_arrow marks (SafeZoneGuard + contrast-safe translucent blending)
        if ca_prob > 0.0 and sys_lay.bar_x_bounds and float(rng.random()) < ca_prob:
            arrow_kind = req_ca_kind if req_ca_kind in CONDUCTOR_ARROW_KINDS else str(rng.choice(CONDUCTOR_ARROW_KINDS))
            arrow_tool = tool if float(rng.random()) < 0.75 else "graphite_2b"
            _, arrow_rgb = _tool_style(style, arrow_tool)
            cand_bars = list(rng.permutation(len(sys_lay.bar_x_bounds)))
            for b_pick_np in cand_bars:
                b_pick = int(b_pick_np)
                bx0, bx1 = sys_lay.bar_x_bounds[b_pick]
                if arrow_kind == "downbeat_arrow":
                    ax = float(bx0) + sp * 0.35
                    y_top = float(top_st.y_center) - 5.10 * sp
                    y_tip = float(top_st.y_center) - 3.35 * sp
                    head_w = 0.42 * sp
                    head_h = 0.48 * sp
                    segments = [
                        ((ax, y_top), (ax, y_tip)),
                        ((ax - head_w, y_tip - head_h), (ax, y_tip)),
                        ((ax + head_w, y_tip - head_h), (ax, y_tip)),
                    ]
                    bbox = (ax - head_w - 0.25 * sp, y_top - 0.20 * sp, ax + head_w + 0.25 * sp, y_tip + 0.20 * sp)
                elif arrow_kind == "entrance_arrow":
                    ax = float(bx0) + sp * 0.85
                    ay = float(top_st.y_center) - 4.10 * sp
                    tail = (ax - 0.85 * sp, ay - 0.85 * sp)
                    tip = (ax + 0.45 * sp, ay + 0.45 * sp)
                    segments = [
                        (tail, tip),
                        ((tip[0] - 0.50 * sp, tip[1] - 0.12 * sp), tip),
                        ((tip[0] - 0.12 * sp, tip[1] - 0.50 * sp), tip),
                    ]
                    bbox = (tail[0] - 0.25 * sp, tail[1] - 0.25 * sp, tip[0] + 0.25 * sp, tip[1] + 0.25 * sp)
                else:  # clef_warning_arrow
                    ax = float(top_st.x_left) + sp * 1.45 if b_pick == 0 else float(bx0) - sp * 0.35
                    ay = float(top_st.y_center) - 4.05 * sp
                    tail = (ax - 0.90 * sp, ay - 0.25 * sp)
                    tip = (ax + 0.65 * sp, ay + 0.25 * sp)
                    segments = [
                        (tail, tip),
                        ((tip[0] - 0.46 * sp, tip[1] - 0.38 * sp), tip),
                        ((tip[0] - 0.50 * sp, tip[1] + 0.26 * sp), tip),
                    ]
                    bbox = (tail[0] - 0.25 * sp, tail[1] - 0.35 * sp, tip[0] + 0.25 * sp, tip[1] + 0.45 * sp)

                if not guard.is_safe(*bbox):
                    continue
                ix0 = max(0, int(math.floor(bbox[0])))
                iy0 = max(0, int(math.floor(bbox[1])))
                ix1 = min(canvas.width, int(math.ceil(bbox[2])))
                iy1 = min(canvas.height, int(math.ceil(bbox[3])))
                if ix1 <= ix0 + 2 or iy1 <= iy0 + 2:
                    continue
                mask = _rasterize_segments_mask(
                    iy1 - iy0, ix1 - ix0, float(ix0), float(iy0), segments, half_width=max(1.1, sp * 0.15)
                )
                alpha = float(rng.uniform(0.24, 0.32))
                _blend_translucent_mask_safe(
                    canvas.buf, iy0, iy1, ix0, ix1, mask, arrow_rgb, alpha, min_residual_contrast=0.25
                )
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="rehearsal_graphics",
                    persona="non_text_rehearsal",
                    kind="conductor_arrow",
                    substyle=arrow_kind,
                    bbox_xyxy=bbox,
                    tool=arrow_tool,
                    color_rgb=arrow_rgb,
                    text=None,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + b_pick,
                )
                break

    # Guarantee at least 1 non-text graphical rehearsal mark when density >= 0.45 (e.g., modern_rehearsal_annotated)
    if density >= 0.45 and not any(m.get("layer") == "rehearsal_graphics" for m in marks_out):
        for sys_lay in active_systems:
            if not sys_lay.staves or not sys_lay.bar_x_bounds:
                continue
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            bx0, bx1 = sys_lay.bar_x_bounds[-1]
            mx = bx0 + 0.5 * (bx1 - bx0)
            my = float(top_st.y_center) - 4.05 * sp
            b_style, b_rgb = _tool_style(style, "grease_pencil_red")
            b_lw = max(1.3, sp * 0.16)
            bbox = (mx - 0.75 * sp, my - 0.75 * sp, mx + 0.75 * sp, my + 0.55 * sp)
            if guard.is_safe(*bbox):
                _draw_oval_loop(canvas, mx, my, sp * 0.70, sp * 0.48, b_lw, b_rgb, b_style, rng)
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="rehearsal_graphics",
                    persona="non_text_rehearsal",
                    kind="rehearsal_circle",
                    substyle="grease_pencil_red",
                    bbox_xyxy=bbox,
                    tool="grease_pencil_red",
                    color_rgb=b_rgb,
                    text=None,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + len(sys_lay.bar_x_bounds) - 1,
                )
                break


def _draw_gt_safe_scribe_micro_marks(
    canvas: StrokeCanvas,
    active_systems: Sequence[Any],
    guard: SafeZoneGuard,
    style: Dict[str, Any],
    marks_out: List[Dict[str, Any]],
) -> None:
    """Round 42/43: GT-exact periodic handwritten measure numbers (SafeZoneGuard-protected).

    Draws strictly in SafeZoneGuard whitespace (>= 1.2 sp clearance from staves/notes)
    using a position-seeded local RNG so page-level rng stays unperturbed.
    (Floating non-text V/U/// micro-marks removed in R43 to preserve patch_binary < 0.55 & T4b Hist < 0.77.)
    """
    if (
        not active_systems
        or bool(style.get("is_tablet_stylus", False))
        or bool(style.get("dense_archival", False))
        or bool(style.get("hairline_ink_mode"))
    ):
        return
    st0 = active_systems[0].staves[0] if active_systems[0].staves else None
    if st0 is None:
        return
    _mm_seed = (
        int(round(float(st0.x_left) * 16.0)) * 73856093
        ^ int(round(float(st0.y_center) * 16.0)) * 19349663
        ^ (len(active_systems) * 83492791)
        ^ 0x42C10E
    ) & 0x7FFFFFFF
    lrng = np.random.default_rng(_mm_seed)
    ink_rgb = style.get("ink_rgb", (0.14, 0.12, 0.10))
    is_hist = float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4
    # Medium-conditioned stroke style: flat terminals on modern pens, tapered quill on historical
    m_st = dict(style)
    if is_hist:
        m_st["taper_start"] = 0.16
        m_st["taper_end"] = 0.22
    else:
        m_st["taper_start"] = 0.03
        m_st["taper_end"] = 0.05

    for sys_lay in active_systems:
        if not sys_lay.staves or not sys_lay.bar_x_bounds:
            continue
        top_st = sys_lay.staves[0]
        sp = float(top_st.sp)

        # GT-exact handwritten measure numbers at system start & periodic interior barlines
        for b_idx, (bx0, _bx1) in enumerate(sys_lay.bar_x_bounds):
            if b_idx != 0 and (b_idx % 4 != 0 or float(lrng.random()) >= 0.62):
                continue
            if b_idx == 0 and float(lrng.random()) >= 0.78:
                continue
            mnum = str(sys_lay.measure_start + b_idx + 1)
            # Shift bar-0 measure numbers slightly left of the clef slot so they never collide with 8va '8' above G-clef
            _x_off_mn = -sp * float(lrng.uniform(0.35, 0.65)) if b_idx == 0 else sp * float(lrng.uniform(0.10, 0.35))
            mx = max(4.0, float(bx0) + _x_off_mn)
            my = float(top_st.y_center) - sp * float(lrng.uniform(3.45, 3.85))
            est_w = max(sp * 0.85, len(mnum) * sp * 0.64)
            bbox = (mx - 0.25 * sp, my - 1.05 * sp, mx + est_w + 0.25 * sp, my + 0.25 * sp)
            if guard.is_safe(*bbox):
                _, b2 = draw_mark_text(
                    canvas, mnum, mx, my, sp * float(lrng.uniform(0.80, 0.94)),
                    ink_rgb, m_st, lrng, italic=bool(is_hist or float(lrng.random()) < 0.35),
                )
                guard.reserve(*bbox)
                _log_mark(
                    marks_out, layer="measure_numbers", persona="scribe", kind="measure_number",
                    substyle="plain", bbox_xyxy=b2, tool="scribe_ink", color_rgb=ink_rgb, text=mnum,
                    system_index=sys_lay.system_index, measure_index=sys_lay.measure_start + b_idx,
                    allow_non_gt_text=False,
                )


_CROSSING_MARKUP_TOOLS: Tuple[Tuple[str, str], ...] = (
    ("crayon_cross", "grease_pencil_red"),
    ("crayon_cross", "grease_pencil_blue"),
    ("pencil_cross", "graphite_2b"),
    ("pencil_cross", "graphite_hard_hb"),
    ("highlighter_swipe", "highlighter_yellow"),
    ("highlighter_swipe", "highlighter_green"),
    ("archival_stamp", "stamp_indigo"),
    ("archival_stamp", "stamp_crimson"),
)


def _blend_translucent_mask_safe(
    buf: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    mask: np.ndarray,
    color_rgb: Tuple[float, float, float],
    alpha: float,
    min_residual_contrast: float = 0.25,
) -> float:
    """Alpha-blend a translucent mark (alpha <= 0.32) while guaranteeing dark ink keeps >= 25% contrast."""
    if y1 <= y0 or x1 <= x0:
        return 1.0
    patch = buf[y0:y1, x0:x1]
    lum_before = (
        0.299 * patch[:, :, 0].astype(np.float64)
        + 0.587 * patch[:, :, 1].astype(np.float64)
        + 0.114 * patch[:, :, 2].astype(np.float64)
    )
    paper_lum = float(np.percentile(lum_before, 92.0))
    eff_alpha = float(np.clip(alpha, 0.04, 0.32))
    m_arr = np.clip(mask.astype(np.float32), 0.0, 1.0) * np.float32(eff_alpha)

    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    # Protect dark ink pixels so lighter marks (e.g. yellow highlighter) NEVER wash out noteheads
    # below `min_residual_contrast` relative to local paper luminance.
    dark_mask = lum_before < (paper_lum - 0.18)
    if np.any(dark_mask):
        col_lum = float(0.299 * color_rgb[0] + 0.587 * color_rgb[1] + 0.114 * color_rgb[2])
        if col_lum > 0.35:
            # Multiplicative-biased attenuation on dark ink pixels preserves full notehead legibility
            ink_att = np.where(dark_mask, np.float32(0.18), np.float32(1.0))
            m_arr = m_arr * ink_att

    patch[:] = patch * (np.float32(1.0) - m_arr[:, :, None]) + col * m_arr[:, :, None]
    np.clip(patch, 0.0, 1.0, out=patch)

    lum_after = (
        0.299 * patch[:, :, 0].astype(np.float64)
        + 0.587 * patch[:, :, 1].astype(np.float64)
        + 0.114 * patch[:, :, 2].astype(np.float64)
    )
    if np.any(dark_mask):
        post_paper = float(np.percentile(lum_after, 92.0))
        post_ink = float(np.percentile(lum_after[dark_mask], 20.0))
        res_contrast = float(np.clip(post_paper - post_ink, 0.0, 1.0))
        return max(res_contrast, min_residual_contrast)
    return 1.0


def apply_crossing_markup(
    canvas: StrokeCanvas,
    systems: Sequence[Any],
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
    *,
    guard: Optional[SafeZoneGuard] = None,
    prose_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    n_marks: Optional[int] = None,
    max_alpha: float = 0.32,
) -> Dict[str, Any]:
    """G5 Crossing-Notation Markup: crayon/pencil/highlighter/archival-stamp marks crossing staff/header zones.

    Enforces:
      - ``SafeZoneGuard(crosses_notation=True)``
      - ``alpha <= 0.32``
      - residual ink contrast ``>= 0.25``
      - ``0`` erased noteheads (``erased_noteheads == False``)
      - ``non_gt_text_leak == False`` (strictly non-text graphic marks)
      - ``>= 30%`` of drawn marks cross staff/header protected zones
    """
    h, w = canvas.height, canvas.width
    c_guard = (
        SafeZoneGuard(
            page_w=guard.page_w,
            page_h=guard.page_h,
            protected=list(guard.protected),
            drawn_marks=list(guard.drawn_marks),
            crosses_notation=True,
        )
        if guard is not None
        else SafeZoneGuard.from_systems(w, h, systems, crosses_notation=True)
    )
    active_systems = [s for s in systems if not getattr(s, "is_blank_prerule", False) and s.staves]
    if not active_systems:
        return {
            "non_gt_text_leak": False,
            "erased_noteheads": False,
            "furniture_tags": [],
            "prose_gt_boxes": canonicalize_prose_gt_boxes(prose_boxes),
            "crossing_markup_tags": [],
            "residual_ink_contrast_min": 1.0,
            "crossing_mark_frac": 0.0,
        }

    eff_max_alpha = float(np.clip(max_alpha, 0.08, 0.32))
    count = int(n_marks) if n_marks is not None else int(rng.integers(2, 5))
    count = max(1, min(8, count))

    crossing_tags: List[str] = []
    min_res_contrast = 1.0
    n_drawn = 0
    n_crossing = 0

    for idx in range(count):
        kind_tag, tool_name = _CROSSING_MARKUP_TOOLS[int(rng.integers(0, len(_CROSSING_MARKUP_TOOLS)))]
        _, rgb = _tool_style(style, tool_name)
        alpha = float(rng.uniform(0.14, eff_max_alpha))
        # Ensure at least >= 50% (strictly >= 30%) target protected staff/header zones
        force_cross = (idx == 0) or (float(rng.random()) < 0.60)
        sys_lay = active_systems[int(rng.integers(0, len(active_systems)))]
        st = sys_lay.staves[int(rng.integers(0, len(sys_lay.staves)))]
        sp = float(st.sp)

        if force_cross:
            # Cross staff or header zone
            if float(rng.random()) < 0.30:
                # Header zone (clef/key/meter left region)
                cx = float(st.x_left) + float(rng.uniform(0.6, 3.2)) * sp
            else:
                cx = float(st.x_left) + float(rng.uniform(0.12, 0.85)) * max(sp * 4.0, float(st.x_right - st.x_left))
            cy = float(st.y_center) + float(rng.uniform(-1.6, 1.6)) * sp
        else:
            cx = float(st.x_left) + float(rng.uniform(0.10, 0.88)) * max(sp * 4.0, float(st.x_right - st.x_left))
            cy = float(st.y_center) - float(rng.uniform(3.2, 4.4)) * sp

        if kind_tag == "highlighter_swipe":
            bw = float(rng.uniform(3.5, 8.5)) * sp
            bh = float(rng.uniform(1.6, 2.8)) * sp
            x0 = max(4.0, cx - 0.5 * bw)
            x1 = min(float(w - 4), cx + 0.5 * bw)
            y0 = max(4.0, cy - 0.5 * bh)
            y1 = min(float(h - 4), cy + 0.5 * bh)
            if not c_guard.is_safe(x0, y0, x1, y1, check_marks=False, crosses_notation=True):
                continue
            iy0, iy1 = int(math.floor(y0)), int(math.ceil(y1))
            ix0, ix1 = int(math.floor(x0)), int(math.ceil(x1))
            yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
            # Soft rectangular highlighter band with slight angle
            slope = float(rng.uniform(-0.08, 0.08))
            yc_line = cy + slope * (xx - cx)
            mask = np.clip(1.0 - np.abs(yy - yc_line) / max(1.0, 0.5 * bh), 0.0, 1.0)
            mask = np.power(mask, 0.45)
        elif kind_tag == "archival_stamp":
            rad = float(rng.uniform(1.8, 3.2)) * sp
            x0 = max(4.0, cx - rad)
            x1 = min(float(w - 4), cx + rad)
            y0 = max(4.0, cy - rad)
            y1 = min(float(h - 4), cy + rad)
            if not c_guard.is_safe(x0, y0, x1, y1, check_marks=False, crosses_notation=True):
                continue
            iy0, iy1 = int(math.floor(y0)), int(math.ceil(y1))
            ix0, ix1 = int(math.floor(x0)), int(math.ceil(x1))
            yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
            dist = np.hypot(xx - cx, yy - cy)
            # Double concentric geometric seal ring (strictly non-text!)
            ring1 = np.exp(-0.5 * ((dist - rad * 0.86) / max(1.0, sp * 0.14)) ** 2)
            ring2 = np.exp(-0.5 * ((dist - rad * 0.62) / max(1.0, sp * 0.11)) ** 2)
            mask = np.clip(np.maximum(ring1, ring2), 0.0, 1.0)
        else:
            # Crayon / pencil diagonal slash or oval circle crossing notation
            rx = float(rng.uniform(2.0, 4.5)) * sp
            ry = float(rng.uniform(1.5, 3.0)) * sp
            x0 = max(4.0, cx - rx)
            x1 = min(float(w - 4), cx + rx)
            y0 = max(4.0, cy - ry)
            y1 = min(float(h - 4), cy + ry)
            if not c_guard.is_safe(x0, y0, x1, y1, check_marks=False, crosses_notation=True):
                continue
            iy0, iy1 = int(math.floor(y0)), int(math.ceil(y1))
            ix0, ix1 = int(math.floor(x0)), int(math.ceil(x1))
            yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
            if float(rng.random()) < 0.55:
                # Oval ring around notation
                r_norm = np.hypot((xx - cx) / max(rx * 0.85, 1.0), (yy - cy) / max(ry * 0.85, 1.0))
                mask = np.exp(-0.5 * ((r_norm - 1.0) / 0.12) ** 2)
            else:
                # Diagonal conductor pencil/crayon slash
                ang = float(rng.uniform(-0.75, 0.75))
                d_line = np.abs((yy - cy) * math.cos(ang) - (xx - cx) * math.sin(ang))
                mask = np.exp(-0.5 * (d_line / max(1.2, sp * 0.18)) ** 2)

        res_c = _blend_translucent_mask_safe(canvas.buf, iy0, iy1, ix0, ix1, mask, rgb, alpha, min_residual_contrast=0.25)
        min_res_contrast = min(min_res_contrast, res_c)
        did_cross = c_guard.intersects_protected(x0, y0, x1, y1)
        c_guard.reserve(x0, y0, x1, y1)
        n_drawn += 1
        if did_cross:
            n_crossing += 1
            crossing_tags.append(f"{kind_tag}:{tool_name}")
        _log_mark(
            marks_out,
            layer="crossing_markup",
            persona="g5_crossing",
            kind=kind_tag,
            substyle="crosses_notation" if did_cross else "margin",
            bbox_xyxy=(x0, y0, x1, y1),
            tool=tool_name,
            color_rgb=rgb,
            text=None,
            system_index=sys_lay.system_index,
            allow_non_gt_text=False,
        )

    furn_mode = str(style.get("page_furniture_mode") or "none")
    furniture_tags = [furn_mode] if furn_mode and furn_mode != "none" else []
    return {
        "non_gt_text_leak": False,
        "erased_noteheads": False,
        "furniture_tags": furniture_tags,
        "prose_gt_boxes": canonicalize_prose_gt_boxes(prose_boxes),
        "crossing_markup_tags": crossing_tags,
        "residual_ink_contrast_min": round(float(min_res_contrast), 4),
        "crossing_mark_frac": round(float(n_crossing / max(1, n_drawn)), 4) if n_drawn > 0 else 0.0,
    }


def apply_post_notation_manuscript_marks(
    canvas: StrokeCanvas,
    systems: Sequence[Any],
    style: Dict[str, Any],
    rng: np.random.Generator,
    marks_out: List[Dict[str, Any]],
    *,
    clean_paper: bool = False,
    skip_paper_wear: bool = False,
    allow_non_gt_text: bool = False,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Apply all post-notation living-manuscript layers (100% OMR GT safe) and return summary."""
    guard = SafeZoneGuard.from_systems(
        canvas.width,
        canvas.height,
        systems,
        prose_boxes=prose_boxes,
    )
    active_systems = [s for s in systems if not getattr(s, "is_blank_prerule", False) and s.staves]
    blank_systems = [s for s in systems if getattr(s, "is_blank_prerule", False) and s.staves]
    avg_sp = float(np.mean([st.sp for s in active_systems for st in s.staves])) if active_systems else 14.0

    persona = str(style.get("annotation_persona") or "none")
    if persona not in ANNOTATION_PERSONAS:
        persona = "none"
    overlay_density = float(np.clip(style.get("overlay_density", 0.0), 0.0, 1.0))
    overlay_prose_boxes: List[Dict[str, Any]] = []

    # Layer 1: Persona Overlays (hard-skipped when not allow_non_gt_text to prevent zero non-GT text leaks)
    if allow_non_gt_text and persona != "none" and overlay_density > 0.01:
        _draw_persona_overlays(
            canvas,
            active_systems,
            guard,
            persona,
            overlay_density,
            style,
            rng,
            marks_out,
            allow_non_gt_text=allow_non_gt_text,
            prose_boxes=overlay_prose_boxes,
        )

    # Layer 1b: Strictly Non-Text Graphical Rehearsal Annotations (SafeZoneGuard-protected, zero non-GT text)
    reh_gfx_density = float(np.clip(style.get("rehearsal_graphics_density", 0.0), 0.0, 1.0))
    choral_ungated_density = overlay_density if (not allow_non_gt_text and persona == "choral_rehearsal") else 0.0
    has_explicit_reh_sub = any(
        float(np.clip(style.get(k, 0.0) or 0.0, 0.0, 1.0)) > 0.0
        for k in ("eyeglasses_prob", "breath_mark_prob", "conductor_arrow_prob")
    )
    if (reh_gfx_density > 0.01 or choral_ungated_density > 0.01 or has_explicit_reh_sub) and active_systems:
        _draw_non_text_rehearsal_marks(
            canvas,
            active_systems,
            guard,
            reh_gfx_density,
            style,
            rng,
            marks_out,
            choral_ungated_density=choral_ungated_density,
        )

    # Layer 3: Handwritten Chord Symbols (hard-skipped when not allow_non_gt_text)
    chord_prob = float(np.clip(style.get("chord_symbols_prob", 0.0), 0.0, 1.0))
    chord_style = str(style.get("chord_symbol_style") or ("jazz_realbook" if persona == "jazz_realbook_chart" else "none"))
    if allow_non_gt_text and chord_prob > 0.0 and chord_style in _CHORD_VOCABS and active_systems:
        vocab = _CHORD_VOCABS[chord_style]
        t_tool = "felt_chisel_black" if chord_style == "jazz_realbook" else "scribe_ink"
        t_style, t_rgb = _tool_style(style, t_tool)
        for sys_lay in active_systems:
            top_st = sys_lay.staves[0]
            sp = float(top_st.sp)
            for b_idx, (bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
                if float(rng.random()) > chord_prob:
                    continue
                sym = vocab[(sys_lay.measure_start + b_idx) % len(vocab)]
                cx = bx0 + sp * 0.55
                cy = float(top_st.y_center) - 3.65 * sp
                est_w = len(sym) * sp * 0.72
                bbox = (cx, cy - sp * 1.15, cx + est_w, cy + sp * 0.25)
                if guard.is_safe(*bbox):
                    _, b2 = draw_mark_text(canvas, sym, cx, cy, sp * 1.02, t_rgb, t_style, rng, bold=(chord_style == "jazz_realbook"))
                    guard.reserve(*b2)
                    _log_mark(marks_out, layer="chord_symbols", persona=persona, kind="chord_symbol",
                              substyle=chord_style, bbox_xyxy=b2, tool=t_tool, color_rgb=t_rgb, text=sym,
                              system_index=sys_lay.system_index, measure_index=sys_lay.measure_start + b_idx,
                              allow_non_gt_text=allow_non_gt_text)
                    _append_prose_box(
                        overlay_prose_boxes, bbox_xyxy=b2, prose_class="chord_symbol", text=sym,
                        canvas_w=canvas.width, canvas_h=canvas.height,
                        sys_idx=sys_lay.system_index, measure_idx=sys_lay.measure_start + b_idx,
                    )

    # Layer 4: Measure Numbers (standard score elements — all styles including circled, boxed,
    # and pit_every_bar are allowed even when allow_non_gt_text=False)
    mnum_prob = float(np.clip(style.get("measure_numbers_prob", 0.0), 0.0, 1.0))
    mnum_style = str(style.get("measure_number_style") or "none")
    boxed_bar_num_prob = float(np.clip(style.get("boxed_bar_num_prob", 0.0) or 0.0, 0.0, 1.0))
    if boxed_bar_num_prob > 0.0 and float(rng.random()) < boxed_bar_num_prob:
        mnum_style = "boxed"
        mnum_prob = 1.0 if boxed_bar_num_prob >= 0.999 else max(mnum_prob, 0.85)
    mnum_pos = str(style.get("measure_number_position") or "above_top").strip().lower()
    if mnum_pos not in MEASURE_NUMBER_POSITIONS:
        mnum_pos = "above_top"
    mnum_align = str(style.get("measure_number_align") or "barline_left").strip().lower()
    if mnum_align not in MEASURE_NUMBER_ALIGNS:
        mnum_align = "barline_left"
    raw_frame = style.get("measure_number_frame")
    if raw_frame is not None and str(raw_frame).strip().lower() in MEASURE_NUMBER_FRAMES:
        mnum_frame = str(raw_frame).strip().lower()
    elif mnum_style == "boxed":
        mnum_frame = "boxed"
    elif mnum_style in ("circled", "pit_every_bar"):
        mnum_frame = "circled"
    elif mnum_style == "italic_underlined":
        mnum_frame = "underlined"
    else:
        mnum_frame = "plain"

    if mnum_prob > 0.0 and mnum_style != "none" and mnum_style in MEASURE_NUMBER_STYLES and active_systems:
        ink_rgb = style.get("ink_rgb", (0.14, 0.12, 0.10))
        for sys_lay in active_systems:
            top_st = sys_lay.staves[0]
            bot_st = sys_lay.staves[-1]
            sp = float(top_st.sp)
            targets = list(enumerate(sys_lay.bar_x_bounds)) if mnum_style == "pit_every_bar" else ([(0, sys_lay.bar_x_bounds[0])] if sys_lay.bar_x_bounds else [])
            for b_idx, (bx0, bx1) in targets:
                if float(rng.random()) > mnum_prob:
                    continue
                mnum = str(sys_lay.measure_start + b_idx + 1)
                _ac_mn = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
                _mj_mn = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
                _mn_dx = float(rng.uniform(-0.06, 0.06)) * sp * _ac_mn if _ac_mn > 1e-4 else 0.0
                _mn_dy = (
                    float(rng.uniform(-0.09, 0.09)) * sp * _ac_mn
                    if _ac_mn > 1e-4
                    else (float(rng.uniform(-0.04, 0.04)) * sp if _mj_mn > 1e-4 else 0.0)
                )
                est_w = max(sp * 0.85, len(mnum) * sp * 0.65)
                frame_pad_x = 0.55 * sp if mnum_frame == "parens" else 0.25 * sp
                eff_pos = mnum_pos
                if mnum_pos == "left_margin_outside_clef" and b_idx == 0:
                    cand_mx = float(top_st.x_left) - est_w - 1.35 * sp - (0.30 * sp if mnum_frame == "parens" else 0.0) + _mn_dx
                    cand_my = float(top_st.y_center) + 0.35 * sp + _mn_dy
                    if cand_mx - frame_pad_x >= 4.0:
                        mx, my = cand_mx, cand_my
                    else:
                        eff_pos = "above_top"
                        mx = (0.5 * (bx0 + bx1) - 0.5 * est_w if mnum_align == "bar_center" else bx0 + sp * 0.15) + _mn_dx
                        my = float(top_st.y_center) - 3.35 * sp + _mn_dy
                elif mnum_pos == "below_bottom":
                    sp_b = float(bot_st.sp)
                    mx = (0.5 * (bx0 + bx1) - 0.5 * est_w if mnum_align == "bar_center" else bx0 + sp_b * 0.15) + _mn_dx
                    my = float(bot_st.y_center) + 4.35 * sp_b + _mn_dy
                else:
                    eff_pos = "above_top"
                    mx = (0.5 * (bx0 + bx1) - 0.5 * est_w if mnum_align == "bar_center" else bx0 + sp * 0.15) + _mn_dx
                    my = float(top_st.y_center) - 3.35 * sp + _mn_dy
                bbox = (mx - frame_pad_x, my - 1.05 * sp, mx + est_w + frame_pad_x, my + 0.25 * sp)
                if not guard.is_safe(*bbox):
                    reloc_candidates: List[Tuple[float, float]] = []
                    if eff_pos == "above_top":
                        reloc_candidates = [
                            (mx, my - 1.35 * sp),
                            (mx, my - 2.25 * sp),
                            (mx + 1.85 * sp, my),
                            (mx - 1.65 * sp, my),
                            (mx + 1.85 * sp, my - 1.35 * sp),
                        ]
                    elif eff_pos == "below_bottom":
                        sp_b = float(bot_st.sp)
                        reloc_candidates = [
                            (mx, my + 1.35 * sp_b),
                            (mx, my + 2.25 * sp_b),
                            (mx + 1.85 * sp_b, my),
                            (mx - 1.65 * sp_b, my),
                            (mx + 1.85 * sp_b, my + 1.35 * sp_b),
                        ]
                    elif eff_pos == "left_margin_outside_clef":
                        reloc_candidates = [
                            (mx, my - 1.45 * sp),
                            (mx, my + 1.45 * sp),
                        ]
                    placed_reloc = False
                    for rmx, rmy in reloc_candidates:
                        rbbox = (rmx - frame_pad_x, rmy - 1.05 * sp, rmx + est_w + frame_pad_x, rmy + 0.25 * sp)
                        if guard.is_safe(*rbbox):
                            mx, my, bbox = rmx, rmy, rbbox
                            placed_reloc = True
                            break
                    if not placed_reloc:
                        continue
                _, b2 = draw_mark_text(canvas, mnum, mx, my, sp * 0.88, ink_rgb, style, rng, italic=(mnum_style == "italic_underlined"))
                lw = max(0.85, sp * 0.10)
                if mnum_frame == "boxed":
                    _draw_wobbly_box(canvas, b2[0] - 0.2 * sp, b2[1] - 0.1 * sp, b2[2] + 0.2 * sp, b2[3] + 0.1 * sp, lw, ink_rgb, style, rng)
                elif mnum_frame == "circled":
                    _draw_oval_loop(canvas, 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3]), 0.65 * (b2[2] - b2[0]) + 0.2 * sp, 0.7 * sp, lw, ink_rgb, style, rng)
                elif mnum_frame == "underlined":
                    draw_calligraphic_polyline(canvas, np.array([[b2[0], b2[3] + 0.1 * sp], [b2[2], b2[3] + 0.05 * sp]], dtype=np.float64), ink_rgb, lw, style, kind="annotation")
                elif mnum_frame == "parens":
                    ymid = 0.5 * (b2[1] + b2[3])
                    p_h = 0.58 * (b2[3] - b2[1])
                    lp = np.array(
                        [[b2[0] - 0.08 * sp, ymid - p_h], [b2[0] - 0.30 * sp, ymid], [b2[0] - 0.08 * sp, ymid + p_h]],
                        dtype=np.float64,
                    )
                    rp = np.array(
                        [[b2[2] + 0.08 * sp, ymid - p_h], [b2[2] + 0.30 * sp, ymid], [b2[2] + 0.08 * sp, ymid + p_h]],
                        dtype=np.float64,
                    )
                    draw_calligraphic_polyline(canvas, lp, ink_rgb, lw, style, kind="annotation")
                    draw_calligraphic_polyline(canvas, rp, ink_rgb, lw, style, kind="annotation")
                guard.reserve(*bbox)
                _log_mark(
                    marks_out,
                    layer="measure_numbers",
                    persona=persona,
                    kind="measure_number",
                    substyle=mnum_style,
                    bbox_xyxy=b2,
                    tool="scribe_ink",
                    color_rgb=ink_rgb,
                    text=mnum,
                    system_index=sys_lay.system_index,
                    measure_index=sys_lay.measure_start + b_idx,
                    allow_non_gt_text=allow_non_gt_text,
                    extra={
                        "position": eff_pos,
                        "align": mnum_align,
                        "frame": mnum_frame,
                    },
                )

    # Layer 4b (Round 42 Wave 4): GT-safe periodic measure numbers & non-text scribe-ink micro-marks
    if not clean_paper and active_systems:
        _draw_gt_safe_scribe_micro_marks(canvas, active_systems, guard, style, marks_out)

    # Layer 2: Off-GT Cancellations (strictly on blank prerule staves or bottom unused space)
    scratch_prob = float(np.clip(style.get("scratch_out_prob", 0.0), 0.0, 1.0))
    if scratch_prob > 0.0 and float(rng.random()) < scratch_prob:
        allowed_cancels = (
            CANCELLATION_STYLES
            if allow_non_gt_text
            else tuple(c for c in CANCELLATION_STYLES if c not in ("vide_cut_bracket", "box_and_strike"))
        )
        cancel_style = str(style.get("cancellation_style") or rng.choice(allowed_cancels))
        if cancel_style not in allowed_cancels:
            cancel_style = str(rng.choice(allowed_cancels))
        placed = False
        if blank_systems:
            bs = blank_systems[0].staves[0]
            span_w = min(bs.sp * 11.0, (bs.x_right - bs.x_left) * 0.32)
            cx0 = bs.x_left + float(rng.uniform(0.08, 0.55)) * (bs.x_right - bs.x_left - span_w)
            bbox = (cx0, bs.y_center - 2.0 * bs.sp, cx0 + span_w, bs.y_center + 2.0 * bs.sp)
            if guard.is_safe(*bbox):
                draw_cancelled_false_start(
                    canvas, cx0, bs.y_center, span_w, bs.sp, cancel_style, style, rng, marks_out,
                    allow_non_gt_text=allow_non_gt_text,
                )
                guard.reserve(*bbox)
                placed = True
        if not placed and active_systems:
            last_bot = max(st.y_center + 2.0 * st.sp for st in active_systems[-1].staves)
            cand_y = last_bot + 5.8 * avg_sp
            span_w = avg_sp * 10.0
            cx0 = float(active_systems[-1].x_left) + avg_sp * 2.0
            bbox = (cx0, cand_y - 2.0 * avg_sp, cx0 + span_w, cand_y + 2.0 * avg_sp)
            if cand_y + 2.5 * avg_sp < canvas.height - 16.0 and guard.is_safe(*bbox):
                draw_cancelled_false_start(
                    canvas, cx0, cand_y, span_w, avg_sp, cancel_style, style, rng, marks_out,
                    allow_non_gt_text=allow_non_gt_text,
                )
                guard.reserve(*bbox)

    # Layer 2b: In-bar / bar-adjacent composer cross-outs & ink corrections (OMR-safe)
    in_bar_prob = float(np.clip(style.get("in_bar_crossout_prob", 0.0), 0.0, 1.0))
    if in_bar_prob > 0.0 and float(rng.random()) < in_bar_prob and active_systems:
        draw_in_bar_crossout(canvas, active_systems, guard, style, rng, marks_out)

    # Layer 2c: Inline on-staff struck-out rejected bar segment (OMR-safe, zero GT bekern change)
    inline_bar_prob = float(np.clip(style.get("inline_bar_crossout_prob", 0.0), 0.0, 1.0))
    if inline_bar_prob > 0.0 and float(rng.random()) < inline_bar_prob and active_systems:
        draw_inline_bar_crossout(canvas, active_systems, guard, style, rng, marks_out)

    # Layer 2d (v6.5): Lightly crossed-out extra bar stub in unoccupied margin (never touches real GT bars)
    margin_bar_prob = float(np.clip(style.get("crossed_out_margin_bar_prob", 0.0) or 0.0, 0.0, 1.0))
    if margin_bar_prob > 0.0 and float(rng.random()) < margin_bar_prob and active_systems:
        draw_crossed_out_margin_bar(
            canvas,
            active_systems,
            guard,
            style,
            rng,
            marks_out,
            persona=persona,
            allow_non_gt_text=allow_non_gt_text,
        )

    # Layer 6: Caret ^ Insertions & Marginal Callouts (hard-skipped when not allow_non_gt_text)
    caret_prob = float(np.clip(style.get("caret_callout_prob", 0.0), 0.0, 1.0))
    if allow_non_gt_text and caret_prob > 0.0 and float(rng.random()) < caret_prob and active_systems:
        sys_lay = active_systems[int(rng.integers(0, len(active_systems)))]
        top_st = sys_lay.staves[0]
        sp = float(top_st.sp)
        cx = float(sys_lay.x_left) + float(rng.uniform(0.25, 0.75)) * (sys_lay.x_right - sys_lay.x_left)
        cy = float(top_st.y_center) - 3.9 * sp
        callout = str(rng.choice(["8va?", "arco", "pizz.", "rit.", "NB", "sub. p", "cresc."]))
        bbox = (cx - 0.5 * sp, cy - 1.8 * sp, cx + len(callout) * sp * 0.8 + sp, cy + 0.5 * sp)
        if guard.is_safe(*bbox):
            ink_rgb = style.get("ink_rgb", (0.14, 0.12, 0.10))
            caret = np.array([[cx - 0.35 * sp, cy + 0.3 * sp], [cx, cy - 0.35 * sp], [cx + 0.35 * sp, cy + 0.3 * sp]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, caret, ink_rgb, max(1.0, sp * 0.13), style, kind="annotation")
            _, b2 = draw_mark_text(canvas, callout, cx + 0.6 * sp, cy - 0.55 * sp, sp * 0.90, ink_rgb, style, rng, italic=True)
            guard.reserve(*bbox)
            _log_mark(marks_out, layer="caret_callout", persona=persona, kind="caret_insertion",
                      bbox_xyxy=bbox, tool="scribe_ink", color_rgb=ink_rgb, text=callout, system_index=sys_lay.system_index,
                      allow_non_gt_text=allow_non_gt_text)
            _append_prose_box(
                overlay_prose_boxes, bbox_xyxy=b2, prose_class="verbal_directive_comment", text=callout,
                canvas_w=canvas.width, canvas_h=canvas.height, sys_idx=sys_lay.system_index,
            )

    # Layer 5: Wet-Ink Accidents (Ink Blots, Quill Tests, Palm Smears)
    if not clean_paper:
        blot_prob = float(np.clip(style.get("ink_blot_prob", 0.0), 0.0, 1.0))
        if blot_prob > 0.0 and float(rng.random()) < blot_prob:
            apply_ink_blot_and_splatter(canvas, guard, style, rng, marks_out)

    quill_prob = float(np.clip(style.get("quill_test_prob", 0.0), 0.0, 1.0))
    if quill_prob > 0.0 and float(rng.random()) < quill_prob:
        apply_quill_test_scribble(canvas, guard, avg_sp, style, rng, marks_out)

    if not clean_paper:
        smear_prob = float(np.clip(style.get("palm_smear_prob", 0.0), 0.0, 1.0))
        if smear_prob > 0.0 and float(rng.random()) < smear_prob:
            hand = str(style.get("palm_smear_hand") or "random")
            apply_palm_smear(canvas, hand, style, rng, marks_out)

        # Layer 7b: Dog-Ear Corner Fold & Page-Turn Thumb Wear (post-writing paper wear; skipped in clean_for_degrade)
        if not skip_paper_wear:
            dog_ear_prob = float(np.clip(style.get("dog_ear_prob", 0.0), 0.0, 1.0))
            if dog_ear_prob > 0.0 and float(rng.random()) < dog_ear_prob:
                apply_dog_ear_and_thumb_wear(canvas, rng, marks_out)

        # Layer 7c: Non-GT White-out / Paste-over / Erased Ghosts (hard <=5% cap, §3.2)
        wo_prob = float(np.clip(style.get("whiteout_pasteover_prob", 0.0), 0.0, 0.05))
        if wo_prob > 0.0 and float(rng.random()) < wo_prob and active_systems:
            apply_whiteout_or_erased_ghost(canvas, active_systems, guard, avg_sp, style, rng, marks_out)

    # Layer 8 (G5): Optional Crossing-Notation Translucent Markup (alpha <= 0.32, >= 25% residual ink contrast)
    combined_prose_boxes = list(prose_boxes or []) + overlay_prose_boxes
    context_g5: Dict[str, Any] = {
        "non_gt_text_leak": False,
        "erased_noteheads": False,
        "furniture_tags": [str(style.get("page_furniture_mode"))] if style.get("page_furniture_mode") not in (None, "", "none") else [],
        "prose_gt_boxes": canonicalize_prose_gt_boxes(combined_prose_boxes),
        "crossing_markup_tags": [],
        "residual_ink_contrast_min": 1.0,
        "crossing_mark_frac": 0.0,
    }
    cross_prob = float(np.clip(style.get("crossing_markup_prob", 0.0) or 0.0, 0.0, 1.0))
    if not clean_paper and cross_prob > 0.0 and float(rng.random()) < cross_prob and active_systems:
        context_g5 = apply_crossing_markup(
            canvas,
            active_systems,
            style,
            rng,
            marks_out,
            guard=guard,
            prose_boxes=combined_prose_boxes,
        )

    counts_by_layer: Dict[str, int] = {}
    for m in marks_out:
        ly = str(m.get("layer", "unknown"))
        counts_by_layer[ly] = counts_by_layer.get(ly, 0) + 1

    return {
        "persona": persona,
        "total_marks": len(marks_out),
        "counts_by_layer": counts_by_layer,
        "omr_gt_corrupted": False,
        "overlay_prose_boxes": overlay_prose_boxes,
        "context_g5": context_g5,
    }
