"""Complete MuseScore (.mscx/.mscz) & MusicXML (.musicxml/.mxl) handwritten score renderer.

Integrates `musescore_compat.py`, `styles.py`, `layout_quirks.py`, `stroke_engine.py`,
and `glyph_variants.py` to render full real-world MuseScore and MusicXML notation
(polyphony, ties/slurs, tuplets, articulations, ornaments, grace notes, dynamics,
hairpins, tempo, lyrics, mid-measure clef/key/time changes, 8vb/8va clefs,
double/courtesy accidentals, multi-bar rests, and volta repeat brackets) into any
registered handwritten scribe style, with companion Bezier staff-curve GT JSON and
optional cropped per-system PNG + MusicXML training export.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import os
import random
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from . import _substrate_cal, catalog, expressive_glyphs, glyph_variants, layout_quirks, macro_topologies, manuscript_marks, profile_resolver, real_hw_calibration, ribbon_ductus, stroke_engine, structural_glyphs, styles, text_layout
from .musescore_compat import (
    NoteEvent,
    ParsedScore,
    RestEvent,
    ScoreEvent,
    export_score_to_musicxml,
    inject_v47_measure_repeats,
    parse_score,
    select_parts_with_brace_guard,
)


# ---------------------------------------------------------------------------
# Page & System Layout
# ---------------------------------------------------------------------------


@dataclass
class StaffLayout:
    """Geometry for a single 1..6-line staff within a system."""

    part_index: int
    part_name: str
    brace_group: Optional[int]
    x_left: float
    x_right: float
    y_center: float
    sp: float
    ctrl_pts: List[List[float]] = field(default_factory=list)
    staff_lines: int = 5
    bracket_group: Optional[int] = None
    barline_group: Optional[int] = None
    part_abbreviation: str = ""
    raw_part_name: Optional[str] = None


def _staff_line_offsets(staff_lines: int) -> Tuple[float, ...]:
    """Return vertical line offsets (in staff spaces from y_center) for 1..8-line staves."""
    n = max(1, min(8, int(staff_lines)))
    if n == 1:
        return (0.0,)
    return tuple(-0.5 * (n - 1) + i for i in range(n))


def _staff_center_step(staff_lines: int) -> int:
    """Return the diatonic staff_step at y_center for a 1..8-line staff (0 for 1-line, 4 for 5-line)."""
    return max(1, min(8, int(staff_lines or 5))) - 1


def _staff_barline_span(staff_lines: int) -> Tuple[float, float]:
    """Return (top_offset_sp, bot_offset_sp) for barlines on a 1..8-line staff."""
    n = max(1, min(8, int(staff_lines)))
    if n <= 3:
        return (-1.0, 1.0)
    half_h = 0.5 * (n - 1)
    return (-half_h, half_h)


@dataclass
class SystemLayout:
    """One system (horizontal row of 1..N staves) covering measures [m_start, m_end)."""

    system_index: int
    measure_start: int
    measure_end: int
    x_left: float
    x_right: float
    bar_x_bounds: List[Tuple[float, float]]  # (x0, x1) for each measure in system
    staves: List[StaffLayout] = field(default_factory=list)
    is_blank_prerule: bool = False
    sys_cram_strength: float = 0.0
    sys_slope_deg: float = 0.0
    sys_bow_px: float = 0.0
    part_indices: List[int] = field(default_factory=list)
    # Group 1D: blank rastrum staff that sits *inside* the system with this index (Debussy topology).
    intra_system_blank_of: Optional[int] = None


def _estimate_system_vertical_extents(
    parts: Sequence[Any],
    m_start: int,
    m_end: int,
    stem_length_scale: float = 1.0,
) -> Tuple[float, float]:
    """Estimate upward (top staff) and downward (bottom staff) protrusion in sp from staff center."""
    if not parts:
        return (2.8, 2.8)
    eff_stem_scale = max(1.0, float(stem_length_scale or 1.0))
    top_part = parts[0]
    bot_part = parts[-1]
    top_center = _staff_center_step(getattr(top_part, "staff_lines", 5))
    bot_center = _staff_center_step(getattr(bot_part, "staff_lines", 5))
    top_ext = max(2.6, 0.5 * top_center + 0.6)
    bot_ext = max(2.6, 0.5 * bot_center + 0.6)

    for ot in getattr(top_part, "ottavas", ()) or ():
        if ot.end_measure >= m_start and ot.start_measure < m_end:
            is_above = (
                (ot.placement != "below")
                if getattr(ot, "placement", None) in ("above", "below")
                else (ot.kind == "down")
            )
            if is_above:
                top_ext = max(top_ext, 4.3)

    has_bot_pedal = False
    for ped in getattr(bot_part, "pedals", ()) or ():
        if ped.end_measure >= m_start and ped.start_measure < m_end:
            has_bot_pedal = True
            bot_ext = max(bot_ext, 5.2)
    for ot in getattr(bot_part, "ottavas", ()) or ():
        if ot.end_measure >= m_start and ot.start_measure < m_end:
            is_above = (
                (ot.placement != "below")
                if getattr(ot, "placement", None) in ("above", "below")
                else (ot.kind == "down")
            )
            if not is_above:
                bot_ext = max(bot_ext, 4.6)

    bot_verses: set[int] = set()
    bot_note_below_max = 2.2
    bot_has_dyn_below = False
    bot_has_tempo_below = False
    bot_has_harm_below = False
    bot_max_fb_rows = 0
    for m_i in range(m_start, m_end):
        if m_i < len(top_part.measures):
            pm_t = top_part.measures[m_i]
            meas_top_note_sp = 2.0
            for ev in pm_t.events:
                if isinstance(ev, NoteEvent) and ev.staff_steps:
                    hi = max(ev.staff_steps)
                    avg_step = sum(ev.staff_steps) / float(len(ev.staff_steps))
                    has_up_stem = (
                        getattr(ev, "duration_kind", "quarter") not in ("whole", "breve")
                        and (getattr(ev, "stem_dir", None) == 1 or (getattr(ev, "stem_dir", None) is None and avg_step <= top_center))
                    )
                    # Staff top line is step 2*top_center; upward stems reach ~3.1*sp * stem_length_scale
                    stem_add_t = (3.1 if has_up_stem else 1.4) * eff_stem_scale
                    above_sp = max(2.2, (hi - top_center) * 0.5 + stem_add_t)
                    top_ext = max(top_ext, above_sp)
                    meas_top_note_sp = max(meas_top_note_sp, above_sp)

            has_harm_above = False
            has_frame_above = False
            for h in getattr(pm_t, "harmonies", ()) or ():
                if getattr(h, "placement", "above") != "below":
                    has_harm_above = True
                    if getattr(h, "frame", None) is not None:
                        has_frame_above = True
            has_tempo_above = False
            has_metronome_above = False
            for t in getattr(pm_t, "tempos", ()) or ():
                if getattr(t, "placement", "above") != "below":
                    has_tempo_above = True
                    if _METRONOME_RE.search(str(getattr(t, "text", "") or "")):
                        has_metronome_above = True
            has_reh_above = any(
                getattr(r, "placement", "above") != "below"
                for r in getattr(pm_t, "rehearsals", ()) or ()
            )
            has_nav = bool(getattr(pm_t, "navigations", None))
            has_volta = getattr(pm_t, "volta", None) is not None or any(
                m_i < len(p.measures) and getattr(p.measures[m_i], "volta", None) is not None
                for p in parts[1:]
            )

            above_stack_base = max(0.5 * top_center + 1.85, meas_top_note_sp + 0.35)
            if has_nav:
                top_ext = max(top_ext, above_stack_base + 2.7)
                above_stack_base += 2.7
            if has_harm_above:
                harm_h = 4.95 if has_frame_above else 1.70
                top_ext = max(top_ext, above_stack_base + harm_h)
                above_stack_base += harm_h + 0.25
            if has_tempo_above:
                tempo_h = 2.65 if has_metronome_above else 1.55
                top_ext = max(top_ext, above_stack_base + tempo_h)
                above_stack_base += tempo_h + 0.25
            if has_volta:
                top_ext = max(top_ext, above_stack_base + 1.5)
                above_stack_base += 1.65
            if has_reh_above:
                top_ext = max(top_ext, above_stack_base + 2.4)
                above_stack_base += 2.5

        if m_i < len(bot_part.measures):
            pm_b = bot_part.measures[m_i]
            for ev in pm_b.events:
                if isinstance(ev, NoteEvent) and ev.staff_steps:
                    lo = min(ev.staff_steps)
                    avg_step_b = sum(ev.staff_steps) / float(len(ev.staff_steps))
                    has_dn_stem = (
                        getattr(ev, "duration_kind", "quarter") not in ("whole", "breve")
                        and (getattr(ev, "stem_dir", None) == -1 or (getattr(ev, "stem_dir", None) is None and avg_step_b > bot_center))
                    )
                    stem_add_b = (3.1 if has_dn_stem else 1.4) * eff_stem_scale
                    below_sp = max(2.2, (bot_center - lo) * 0.5 + stem_add_b)
                    bot_note_below_max = max(bot_note_below_max, below_sp)
                    bot_ext = max(bot_ext, min(4.4 * eff_stem_scale, below_sp))
                if isinstance(ev, NoteEvent):
                    for v_num, _ in getattr(ev, "lyrics", ()) or ():
                        bot_verses.add(int(v_num))
                    for v_num, _ in getattr(ev, "lyric_extends", ()) or ():
                        bot_verses.add(int(v_num))

            if any(getattr(d, "placement", "below") != "above" for d in getattr(pm_b, "dynamics", ()) or ()):
                bot_has_dyn_below = True
            if any(getattr(t, "placement", "above") == "below" for t in getattr(pm_b, "tempos", ()) or ()):
                bot_has_tempo_below = True
            if any(getattr(h, "placement", "above") == "below" for h in getattr(pm_b, "harmonies", ()) or ()):
                bot_has_harm_below = True
            for fb in getattr(pm_b, "figured_bass", ()) or ():
                if getattr(fb, "placement", "below") != "above":
                    bot_max_fb_rows = max(bot_max_fb_rows, max(1, len(getattr(fb, "figures", ()) or ())))

    if bot_verses or bot_has_dyn_below or bot_max_fb_rows > 0 or has_bot_pedal or bot_has_tempo_below or bot_has_harm_below:
        below_stack_sp = max(0.5 * bot_center + 1.2, min(6.2 * eff_stem_scale, bot_note_below_max) + 0.35)
        if bot_has_dyn_below:
            below_stack_sp = max(below_stack_sp + 1.50, 4.4)
        if bot_verses:
            lyr_base_sp = max(4.25, below_stack_sp + 0.80)
            below_stack_sp = lyr_base_sp + max(0, len(bot_verses) - 1) * 1.95 + 0.85
        if bot_max_fb_rows > 0:
            below_stack_sp = max(below_stack_sp, 3.2) + (bot_max_fb_rows - 1) * 1.12 + 1.20
        if bot_has_tempo_below:
            below_stack_sp = max(below_stack_sp, 3.6) + 1.55
        if bot_has_harm_below:
            below_stack_sp = max(below_stack_sp, 3.6) + 1.65
        if has_bot_pedal:
            below_stack_sp = max(below_stack_sp + 1.65, 5.2)
        bot_ext = max(bot_ext, below_stack_sp)

    return (top_ext, bot_ext)


def _estimate_header_bottom_y(
    score_meta: Dict[str, Any],
    style: Dict[str, Any],
    page_w: float,
    page_h: float,
    sp: float,
    *,
    x_left: Optional[float] = None,
) -> float:
    """Estimate the worst-case bottom Y (including descenders) of page header metadata."""
    mode = str(style.get("page_furniture_mode") or "none").strip().lower()
    render_meta = bool(style.get("render_score_metadata", True))
    use_real_meta = bool(render_meta and score_meta.get("has_real_meta"))
    if mode == "none" and not use_real_meta:
        return 0.0
    has_any_hdr_txt = bool(
        score_meta.get("main_title")
        or score_meta.get("subtitle")
        or score_meta.get("right_credits")
        or score_meta.get("left_credits")
    )
    if mode == "none" and not has_any_hdr_txt:
        return 0.0

    pw = float(page_w)
    ph = float(page_h)
    sp0 = max(4.0, float(sp))
    top_y = max(36.0, ph * 0.065)
    xl_val = float(x_left) if (x_left is not None and x_left > 0.0) else 0.0
    margin_x = max(pw * 0.06, min(pw * 0.18, xl_val * 0.85 if xl_val > 0.0 else pw * 0.06))
    max_title_w = max(120.0, pw - 2.0 * margin_x)
    min_sz = max(6.0, sp0 * 0.65)
    main_title = str(score_meta.get("main_title") or "Etude in D Major").strip()
    subtitle = str(score_meta.get("subtitle") or "").strip()
    right_credits = str(score_meta.get("right_credits") or "").strip()
    left_credits = str(score_meta.get("left_credits") or "").strip()

    drew_subtitle = False
    drew_right_credit = False
    bot_y = top_y
    cred_anchor_y = top_y + sp0 * 1.45

    if mode == "none":
        next_y = top_y
        if score_meta.get("main_title"):
            t_sz, _ = _fit_text_size_and_x(
                main_title, sp0 * 1.85, min_sz, max_title_w, pw, align="center", margin_x=margin_x,
            )
            bot_y = max(bot_y, top_y + t_sz * 0.45)
            next_y = top_y + t_sz * 1.15
        if subtitle:
            s_sz, _ = _fit_text_size_and_x(
                subtitle, sp0 * 1.16, min_sz, max_title_w * 0.86, pw, align="center", margin_x=margin_x,
            )
            bot_y = max(bot_y, next_y + s_sz * 0.45)
            drew_subtitle = True
            next_y += s_sz * 1.15
        cred_anchor_y = next_y
    elif mode == "jazz_realbook_chart":
        t_sz, _ = _fit_text_size_and_x(
            main_title.upper(), sp0 * 2.1, min_sz, max_title_w, pw, align="center", margin_x=margin_x, char_w_ratio=0.56,
        )
        bot_y = max(bot_y, top_y + max(sp0 * 0.58, t_sz * 0.45))
        if not (use_real_meta and right_credits):
            bot_y = max(bot_y, top_y + sp0 * 1.4 + sp0 * 0.95 * 0.45)
        cred_anchor_y = top_y + t_sz * 1.15
    elif mode == "baroque_archival_folio":
        t_sz, _ = _fit_text_size_and_x(
            main_title, sp0 * 1.85, min_sz, max_title_w * 0.80, pw, align="center", margin_x=pw * 0.10,
        )
        ty = top_y + 0.35 * sp0
        bot_y = max(bot_y, ty + t_sz * 0.45)
        cred_anchor_y = ty + t_sz * 1.15
    elif mode == "orchestral_conductor_part":
        t_sz, _ = _fit_text_size_and_x(
            main_title, sp0 * 1.5, min_sz, max(100.0, pw * 0.56), pw, align="center", margin_x=pw * 0.25,
        )
        bot_y = max(bot_y, top_y + max(sp0 * 1.4, t_sz) * 0.45)
        cred_anchor_y = top_y + t_sz * 1.15
    elif mode == "student_homework_sheet":
        t_sz, _ = _fit_text_size_and_x(
            main_title, sp0 * 1.45, min_sz, max_title_w * 0.72, pw, align="center", margin_x=margin_x,
        )
        bot_y = max(bot_y, top_y + max(sp0 * 1.35, t_sz) * 0.45)
        cred_anchor_y = top_y + sp0 * 1.45
    elif mode == "classical_fair_copy_header":
        t_sz, _ = _fit_text_size_and_x(
            main_title, sp0 * 1.95, min_sz, max_title_w * 0.84, pw, align="center", margin_x=pw * 0.09,
        )
        ty = top_y + 0.35 * sp0
        bot_y = max(bot_y, ty + max(0.68 * sp0, t_sz * 0.45))
        if use_real_meta and right_credits:
            rc_sz, _ = _fit_text_size_and_x(
                right_credits, sp0 * 1.05, min_sz, max(80.0, pw * 0.44), pw, align="right", margin_x=margin_x,
            )
            bot_y = max(bot_y, ty + sp0 * 1.15 + rc_sz * 0.45)
            drew_right_credit = True
        else:
            bot_y = max(bot_y, ty + sp0 * 1.1 + sp0 * 0.45)
        cred_anchor_y = ty + t_sz * 1.15
    elif mode == "minimal_running_folio":
        bot_y = max(bot_y, top_y + sp0 * 0.3 + sp0 * 1.05 * 0.45)
        if use_real_meta and score_meta.get("main_title"):
            t_sz, _ = _fit_text_size_and_x(
                main_title, sp0 * 1.55, min_sz, max_title_w * 0.72, pw, align="center", margin_x=margin_x,
            )
            bot_y = max(bot_y, top_y + sp0 * 1.4 + t_sz * 0.45)
            cred_anchor_y = top_y + sp0 * 1.4 + t_sz * 1.15

    if use_real_meta:
        if not drew_subtitle and subtitle:
            s_sz, _ = _fit_text_size_and_x(
                subtitle, sp0 * 1.12, min_sz, max_title_w * 0.80, pw, align="center", margin_x=margin_x,
            )
            bot_y = max(bot_y, cred_anchor_y + s_sz * 0.45)
            cred_anchor_y += s_sz * 1.15
        if not drew_right_credit and right_credits:
            rc_sz, _ = _fit_text_size_and_x(
                right_credits, sp0 * 1.06, min_sz, max(80.0, pw * 0.44), pw, align="right", margin_x=margin_x,
            )
            bot_y = max(bot_y, cred_anchor_y + rc_sz * 0.45)
        if left_credits:
            lc_sz, _ = _fit_text_size_and_x(
                left_credits, sp0 * 1.04, min_sz, max(80.0, pw * 0.44), pw, align="left", margin_x=margin_x,
            )
            bot_y = max(bot_y, cred_anchor_y + lc_sz * 0.45)

    # Account for _draw_handwritten_text per-word baseline drift (±0.18*sp) + phrase slope
    return float(bot_y + 0.25 * sp0)


def _estimate_system_notehead_extents(
    parts: Sequence[Any],
    m_start: int,
    m_end: int,
) -> Tuple[float, float]:
    """Estimate notehead-only vertical extent in sp from staff center (excluding stems/beams/slurs).

    Used to guarantee noteheads themselves never illegibly collide directly on top of
    adjacent staves' noteheads even when deep inter-staff piercing (2.0-3.0 sp) is active.
    """
    if not parts:
        return (2.0, 2.0)
    top_part = parts[0]
    bot_part = parts[-1]
    top_center = _staff_center_step(getattr(top_part, "staff_lines", 5))
    bot_center = _staff_center_step(getattr(bot_part, "staff_lines", 5))
    top_head = 2.0
    bot_head = 2.0
    for m_i in range(m_start, m_end):
        if m_i < len(top_part.measures):
            for ev in top_part.measures[m_i].events:
                if isinstance(ev, NoteEvent) and ev.staff_steps:
                    hi = max(ev.staff_steps)
                    above_h = max(2.0, min(3.4, (hi - top_center) * 0.5 + 0.55))
                    top_head = max(top_head, above_h)
        if m_i < len(bot_part.measures):
            for ev in bot_part.measures[m_i].events:
                if isinstance(ev, NoteEvent) and ev.staff_steps:
                    lo = min(ev.staff_steps)
                    below_h = max(2.0, min(3.4, (bot_center - lo) * 0.5 + 0.55))
                    bot_head = max(bot_head, below_h)
    return (top_head, bot_head)


def _part_has_active_content(part: Any, m_start: int, m_end: int) -> bool:
    """Return True if ``part`` has any sounding/non-measure-rest notation in [m_start, m_end)."""
    for span_attr in ("hairpins", "ottavas", "pedals", "trill_lines"):
        for spn in getattr(part, span_attr, ()) or ():
            if (
                int(getattr(spn, "end_measure", -1)) >= m_start
                and int(getattr(spn, "start_measure", m_end)) < m_end
            ):
                return True
    for m_i in range(m_start, m_end):
        if m_i >= len(part.measures):
            continue
        pm = part.measures[m_i]
        if int(getattr(pm, "measure_repeat", 0) or 0) > 0:
            return True
        if (
            getattr(pm, "dynamics", None)
            or getattr(pm, "rehearsals", None)
            or getattr(pm, "tempos", None)
            or getattr(pm, "harmonies", None)
            or getattr(pm, "figured_bass", None)
            or getattr(pm, "navigations", None)
            or getattr(pm, "mid_changes", None)
            or getattr(pm, "inst_change", None)
            or getattr(pm, "volta", None) is not None
        ):
            return True
        if pm.multi_bar_rest > 1:
            continue
        for ev in pm.events:
            if isinstance(ev, NoteEvent):
                return True
            if isinstance(ev, RestEvent):
                if "fermata" in (getattr(ev, "articulations", ()) or ()):
                    return True
                if not ev.is_measure_rest and str(ev.duration_kind).lower() != "whole":
                    return True
    return False


def _part_all_measures_staff_hidden(part: Any, m_start: int, m_end: int) -> bool:
    """Return True if every measure of ``part`` in ``[m_start, m_end)`` has ``staff_hidden == True``."""
    if m_start >= m_end or m_start < 0:
        return False
    has_any = False
    for m_i in range(m_start, m_end):
        if m_i >= len(part.measures):
            return False
        has_any = True
        if not bool(getattr(part.measures[m_i], "staff_hidden", False)):
            return False
    return has_any


_GENERIC_PART_NAME_RE = re.compile(r"^(?:P\d+|Part(?:\s+\d+)?|blank)$", re.IGNORECASE)
_STAFF_SUFFIX_RE = re.compile(r"\s*\(Staff\s+\d+\)\s*$", re.IGNORECASE)


def _display_part_name(part: Any) -> str:
    """Return human-readable full part name (excluding generic P1/Part 1 placeholders)."""
    raw = str(
        getattr(part, "raw_part_name", None)
        or getattr(part, "name", "")
        or ""
    ).strip()
    cleaned = _STAFF_SUFFIX_RE.sub("", raw).strip()
    if not cleaned or _GENERIC_PART_NAME_RE.fullmatch(cleaned):
        return ""
    return cleaned


def _display_part_abbr(part: Any) -> str:
    """Return non-empty part abbreviation (excluding generic placeholders)."""
    abbr = str(getattr(part, "abbreviation", "") or "").strip()
    if not abbr or _GENERIC_PART_NAME_RE.fullmatch(abbr):
        return ""
    return abbr


def _extract_score_metadata(score: ParsedScore) -> Dict[str, Any]:
    """Extract normalized title, subtitle, creator credits, and copyright from ``ParsedScore``."""
    work_title = str(getattr(score, "work_title", None) or "").strip()
    movement_title = str(getattr(score, "movement_title", None) or "").strip()
    work_number = str(getattr(score, "work_number", None) or "").strip()
    movement_number = str(getattr(score, "movement_number", None) or "").strip()
    creators_raw = list(getattr(score, "creators", None) or ())
    rights_list = [str(r).strip() for r in (getattr(score, "rights", None) or ()) if str(r).strip()]
    credits_list = [
        c for c in (getattr(score, "credits", None) or ())
        if str(getattr(c, "text", "") or "").strip()
    ]

    has_real_meta = bool(
        work_title
        or movement_title
        or work_number
        or movement_number
        or creators_raw
        or rights_list
        or credits_list
    )

    main_title = work_title or movement_title
    subtitle_parts: List[str] = []
    if work_title and movement_title and movement_title.lower() != work_title.lower():
        subtitle_parts.append(movement_title)
    if work_number and work_number.lower() not in (main_title or "").lower():
        subtitle_parts.append(work_number)
    if movement_number and movement_number.lower() not in (main_title or "").lower() and movement_number not in subtitle_parts:
        subtitle_parts.append(movement_number)
    subtitle = " — ".join(subtitle_parts)

    right_parts: List[str] = []
    left_parts: List[str] = []
    right_has_composer = False
    right_has_arranger = False
    for raw_role, raw_name in creators_raw:
        cname = str(raw_name or "").strip()
        if not cname:
            continue
        crole = str(raw_role or "").strip().lower()
        if crole in ("lyricist", "poet", "text", "words", "librettist", "translator"):
            if cname not in left_parts:
                left_parts.append(cname)
        elif crole == "arranger":
            arr_txt = cname if cname.lower().startswith(("arr", "bearb")) else f"arr. {cname}"
            if arr_txt not in right_parts:
                right_parts.append(arr_txt)
            right_has_arranger = True
        else:
            if cname not in right_parts:
                right_parts.append(cname)
            right_has_composer = True

    for cred in credits_list:
        ct = str(getattr(cred, "credit_type", "") or "").strip().lower()
        ctxt = str(getattr(cred, "text", "") or "").strip()
        if not ctxt:
            continue
        if ct == "title" and not main_title:
            main_title = ctxt
        elif ct == "subtitle" and not subtitle and ctxt.lower() != main_title.lower():
            subtitle = ctxt
        elif ct in ("composer", "arranger") and not right_parts:
            right_parts.append(ctxt)
            if ct == "arranger":
                right_has_arranger = True
            else:
                right_has_composer = True
        elif ct in ("lyricist", "poet", "translator", "librettist", "text", "words") and not left_parts:
            left_parts.append(ctxt)
        elif ct in ("rights", "copyright") and not rights_list:
            rights_list.append(ctxt)

    return {
        "has_real_meta": has_real_meta,
        "main_title": main_title,
        "subtitle": subtitle,
        "work_number": work_number,
        "right_credits": ", ".join(right_parts),
        "right_is_arranger_only": bool(right_parts and right_has_arranger and not right_has_composer),
        "left_credits": ", ".join(left_parts),
        "copyright_txt": "  |  ".join(rights_list),
    }


MIN_STAFF_SPACE_RAW_PX: float = 6.5
MAX_WIDTH_PX: int = 2480


def resolve_conductor_page_size(
    n_parts: int,
    page_w: int,
    page_h: int,
    *,
    min_sp: float = 6.8,
) -> Tuple[int, int]:
    """Return safe conductor-score ``(page_w, page_h)`` so 17-52 part systems never overlap or clip."""
    n_p = max(1, int(n_parts))
    pw = max(64, int(page_w))
    ph = max(64, int(page_h))
    if n_p <= 16:
        return pw, ph
    pw = min(MAX_WIDTH_PX, pw)
    eff_min_sp = max(MIN_STAFF_SPACE_RAW_PX, float(min_sp))
    req_sys_h = n_p * 4.0 * eff_min_sp + max(0, n_p - 1) * 2.7 * eff_min_sp
    req_page_h = int(math.ceil(req_sys_h / 0.80))
    if ph >= req_page_h:
        return pw, ph
    scale = float(req_page_h) / float(ph)
    new_w = min(MAX_WIDTH_PX, max(pw, int(round(pw * scale))))
    return new_w, req_page_h


def layout_score_pages(
    score: ParsedScore,
    page_w: int = 1650,
    page_h: int = 2200,
    style: Optional[Dict[str, Any]] = None,
    rng: Optional[random.Random] = None,
    max_parts: int = 52,
    inter_system_blank_prob: float = 0.0,
    frenched_collapse_empty_staves: bool = False,
    hide_empty_staves: Optional[bool] = None,
) -> List[SystemLayout]:
    """Wrap score measures into systems that fit on page 1."""
    style = style or {}
    rng = rng or random.Random(42)

    parts = select_parts_with_brace_guard(score.parts, max_parts)
    n_staves = max(1, len(parts))
    total_measures = score.num_measures
    hide_empty_staves = (
        bool(hide_empty_staves)
        if hide_empty_staves is not None
        else bool(getattr(score, "hide_empty_staves", False) or style.get("hide_empty_staves", False))
    )
    eff_frenched_collapse = bool(
        frenched_collapse_empty_staves or style.get("frenched_collapse_empty_staves", False)
    )
    sp_jitter_frac = float(np.clip(style.get("sp_jitter_frac", 0.0), 0.0, 0.12))

    has_explicit_sp = ("sp" in style and style["sp"] is not None) or (
        "staff_space" in style and style["staff_space"] is not None
    )
    res_scale = max(1.0, float(max(page_w, page_h)) / 1440.0)
    sp_base = float(style.get("sp", style.get("staff_space", (12.2 if page_h >= 1500 else 16.0) * res_scale)))
    if has_explicit_sp:
        if n_staves >= 5:
            sp = min(sp_base, 10.5 * res_scale)
        elif n_staves == 4:
            sp = min(sp_base, 12.0 * res_scale)
        elif n_staves == 3:
            sp = min(sp_base, 13.5 * res_scale)
        elif n_staves == 2:
            sp = min(sp_base, 15.0 * res_scale)
        else:
            sp = sp_base
    else:
        if n_staves >= 5:
            sp = min(sp_base, 9.4 * res_scale)
        elif n_staves == 4:
            sp = min(sp_base, 10.2 * res_scale)
        elif n_staves == 3:
            sp = min(sp_base, 10.8 * res_scale)
        elif n_staves == 2:
            sp = min(sp_base, 11.4 * res_scale)
        else:
            sp = min(sp_base, (12.2 if page_h >= 1500 else 16.0) * res_scale)

    sp_scale_mult = float(np.clip(style.get("sp_scale_mult", 1.0), 0.58, 1.55))
    # Nyquist legibility floor: ensure sp >= 4.5 px when downsampled to 1024px longest edge
    sp_floor = max(8.0, 4.5 * float(max(page_w, page_h)) / 1024.0)
    sp_ceil = max(26.0, 26.0 * res_scale)
    sp = float(np.clip(sp * sp_scale_mult, sp_floor, sp_ceil))

    default_mx_frac = float(style.get("margin_x", page_w * 0.048)) / max(1.0, float(page_w))
    ml_frac = float(np.clip(style.get("margin_left_frac", default_mx_frac), 0.015, 0.20))
    mr_frac = float(np.clip(style.get("margin_right_frac", default_mx_frac), 0.015, 0.22))
    mt_frac = float(np.clip(style.get("margin_top_frac", float(style.get("margin_top", page_h * 0.055)) / max(1.0, float(page_h))), 0.020, 0.28))
    mb_frac = float(np.clip(style.get("margin_bottom_frac", float(style.get("margin_bottom", page_h * 0.048)) / max(1.0, float(page_h))), 0.020, 0.22))

    # Reserve left clearance for binding hardware (3-hole punch / spiral / gutter)
    bind_mode = str(style.get("paper_binding_mode") or "none").strip().lower()
    has_left_bind = bind_mode in ("three_hole_punch", "wire_spiral_left", "book_gutter_shadow_left")
    if has_left_bind:
        ml_frac = max(ml_frac, 0.088)
    is_dense_archival = bool(style.get("dense_archival", False))
    is_dense_landscape = bool(style.get("dense_landscape", False))
    furn_mode = str(style.get("page_furniture_mode") or "none").strip().lower()
    render_meta = bool(style.get("render_score_metadata", True))
    score_meta = _extract_score_metadata(score)
    has_meta_header = bool(
        render_meta
        and score_meta["has_real_meta"]
        and (
            score_meta["main_title"]
            or score_meta["subtitle"]
            or score_meta["right_credits"]
            or score_meta["left_credits"]
        )
    )
    has_meta_footer = bool(render_meta and score_meta["has_real_meta"] and score_meta["copyright_txt"])
    if furn_mode != "none":
        mt_frac = max(mt_frac, 0.112)
    if has_meta_header:
        has_second_hdr = bool(score_meta["subtitle"] or score_meta["right_credits"] or score_meta["left_credits"])
        meta_mt = (0.105 if not has_second_hdr else 0.125) if not (is_dense_landscape or is_dense_archival) else 0.095
        mt_frac = max(mt_frac, meta_mt)
    if has_meta_footer:
        meta_mb = 0.072 if not (is_dense_landscape or is_dense_archival) else 0.058
        mb_frac = max(mb_frac, meta_mb)

    max_pn_len = max((len(_display_part_name(p)[:24]) for p in parts), default=0)
    max_abbr_len = max((len(_display_part_abbr(p)[:14]) for p in parts), default=0)
    if not is_dense_archival and not is_dense_landscape and max_abbr_len > 0:
        ml_frac = max(ml_frac, min(0.115, 0.052 + 0.0045 * min(10, max_abbr_len)))

    # Reserve clearance for optional dark/parchment scanner-bed margins
    border_style = str(style.get("scanner_border_mode") or "none").strip().lower()
    scan_frac = float(np.clip(style.get("scanner_margin_frac", 0.0), 0.0, 0.08 if border_style != "none" else 0.05))
    if scan_frac >= 0.005:
        pad_s = scan_frac * (1.40 if border_style != "none" else 1.45)
        ml_frac = max(ml_frac, pad_s + 0.036)
        mr_frac = max(mr_frac, pad_s + 0.034)
        mt_frac = max(mt_frac, pad_s + 0.040)
        mb_frac = max(mb_frac, pad_s + 0.036)
    else:
        # Gently tighten overly generous outer margins when safe so manuscript ink coverage
        # matches real archival pages (~0.10-0.12) while keeping sp@1024 >= 4.5.
        if not has_left_bind and max_abbr_len == 0 and ml_frac > 0.070:
            ml_frac = max(0.050, ml_frac * 0.84)
        if mr_frac > 0.070:
            mr_frac = max(0.050, mr_frac * 0.84)
        if furn_mode == "none" and not has_meta_header and mt_frac > 0.085:
            mt_frac = max(0.055, mt_frac * 0.84)
        if not has_meta_footer and mb_frac > 0.075:
            mb_frac = max(0.050, mb_frac * 0.84)

    x_left_base = page_w * ml_frac
    x_right_base = page_w * (1.0 - mr_frac)
    print_w = max(200.0, x_right_base - x_left_base)
    margin_top = page_h * mt_frac
    margin_bottom = page_h * mb_frac

    layout_mode = str(style.get("page_layout_mode") or "standard_rect").strip().lower()
    first_indent_frac = float(np.clip(style.get("first_system_indent_frac", 0.0), 0.0, 0.28))
    rag_jitter_frac = float(np.clip(style.get("ragged_right_jitter_frac", 0.0), 0.0, 0.22))
    final_short_frac = float(np.clip(style.get("final_system_short_frac", 1.0), 0.32, 1.0))
    skew_drift_px = float(np.clip(style.get("page_skew_drift_px", 0.0), -60.0, 60.0))

    staff_h = 4.0 * sp
    part_verse_counts = [
        len(
            {
                int(v_num)
                for m in p.measures
                for ev in m.events
                if isinstance(ev, NoteEvent)
                for v_num, _ in (tuple(ev.lyrics or ()) + tuple(getattr(ev, "lyric_extends", None) or ()))
            }
        )
        for p in parts
    ]
    max_verses = max(part_verse_counts, default=0)
    bot_max_verses = part_verse_counts[-1] if part_verse_counts else 0
    has_lyrics = max_verses > 0
    stem_scale = max(1.0, float(style.get("stem_length_scale", 1.0) or 1.0))
    intra_gap_mult = float(np.clip(style.get("intra_gap_mult", 1.0), 0.52, 1.85))
    inter_gap_mult = float(np.clip(style.get("inter_system_gap_mult", 1.0), 0.42, 2.20))
    vcol_relax_sp = float(np.clip(style.get("inter_staff_collision_relax_sp", 0.0), 0.0, 0.9))
    raw_pierce_sp = style.get("interstaff_pierce_sp")
    allow_deep_pierce = bool(style.get("allow_deep_interstaff_piercing", False))
    if raw_pierce_sp is not None:
        pierce_sp = float(np.clip(float(raw_pierce_sp), 0.0, 3.0))
    elif allow_deep_pierce:
        pierce_sp = float(rng.uniform(2.0, 3.0))
    else:
        pierce_sp = 0.0
    min_gap_sp = max(1.6, 2.4 - vcol_relax_sp)
    vr_mode = str(style.get("vertical_rhythm_mode") or "uniform").strip().lower()
    extra_intra_verse_sp = max(0, max(part_verse_counts[:-1], default=0) - 1) * 1.95 * sp
    extra_inter_verse_sp = max(0, bot_max_verses - 1) * 1.95 * sp
    stem_extra_sp = max(0.0, stem_scale - 1.0) * 2.2 * sp
    if page_h >= 1500 and not has_explicit_sp:
        intra_gap = (((5.6 if has_lyrics else 4.9) * sp + extra_intra_verse_sp + stem_extra_sp) * intra_gap_mult) if n_staves > 1 else 0.0
        inter_base_sp = (5.2 if bot_max_verses > 0 else 4.6) if n_staves == 1 else (5.0 if bot_max_verses > 0 else 4.3)
        inter_system_gap = (inter_base_sp * sp + extra_inter_verse_sp + stem_extra_sp) * inter_gap_mult
    else:
        intra_gap = (((6.6 if has_lyrics else 5.9) * sp + extra_intra_verse_sp + stem_extra_sp) * intra_gap_mult) if n_staves > 1 else 0.0
        inter_base_sp = (7.4 if bot_max_verses > 0 else 6.6) if n_staves == 1 else (6.6 if bot_max_verses > 0 else 5.6)
        inter_system_gap = (inter_base_sp * sp + extra_inter_verse_sp + stem_extra_sp) * inter_gap_mult

    # Wire vertical_rhythm_mode into base inter/intra system vertical spacing
    if vr_mode == "crushed_collision_sketch":
        crushed_base = rng.uniform(2.6, 4.4) if n_staves == 1 else rng.uniform(3.2, 4.8)
        inter_system_gap = max(min_gap_sp * sp, crushed_base * sp * min(1.05, inter_gap_mult))
        if n_staves > 1:
            intra_gap = max(min_gap_sp * sp, min(intra_gap, rng.uniform(3.4, 5.0) * sp * intra_gap_mult))
    elif vr_mode == "progressive_squeeze_panic":
        # Pack 7-12 systems/page smoothly with monotonic top-to-bottom squeeze
        if n_staves == 1 and total_measures >= 20:
            sp = min(sp, max(sp_floor, float(page_h) / 145.0))
            staff_h = 4.0 * sp
        squeeze_base = rng.uniform(4.2, 5.8) if n_staves == 1 else rng.uniform(4.4, 6.0)
        inter_system_gap = max(min_gap_sp * sp, squeeze_base * sp * min(1.10, inter_gap_mult))
        if n_staves > 1:
            intra_gap = max(min_gap_sp * sp, min(intra_gap, 5.4 * sp * intra_gap_mult))
    elif vr_mode == "grouped_choir_versus_piano":
        if n_staves > 1:
            intra_gap = max(min_gap_sp * sp, intra_gap * 0.86)
        inter_system_gap = max(min_gap_sp * sp, inter_system_gap * 1.12)
    elif vr_mode == "airy_conductor_justified":
        inter_system_gap = max(min_gap_sp * sp, inter_system_gap * 1.16)
    elif vr_mode == "jumbo_beginner_primer":
        inter_system_gap = max(min_gap_sp * sp, inter_system_gap * 1.08)

    if vcol_relax_sp > 0.0 and n_staves > 1:
        intra_gap = max(min_gap_sp * sp, intra_gap * (1.0 - 0.18 * vcol_relax_sp))

    if pierce_sp > 0.0:
        # On messy/autograph profiles with deep inter-staff piercing (2.0-3.0 sp), pack
        # staves tighter so dense ledger stacks, stems, beams, and slurs realistically pierce
        # adjacent staff zones while maintaining the hard notehead legibility floor.
        pierce_frac = float(np.clip(pierce_sp / 3.0, 0.0, 1.0))
        inter_system_gap = max(min_gap_sp * sp, inter_system_gap * (1.0 - 0.38 * pierce_frac))
        if n_staves > 1:
            intra_gap = max(min_gap_sp * sp, intra_gap * (1.0 - 0.34 * pierce_frac))

    system_h = n_staves * staff_h + max(0, n_staves - 1) * intra_gap

    zero_inter_gap = bool(style.get("zero_inter_system_gap", False))
    avail_h = max(120.0, float(page_h) - margin_top - margin_bottom)
    sp_floor_1024 = (
        max(MIN_STAFF_SPACE_RAW_PX, 4.5 * float(max(page_w, page_h)) / 1024.0)
        if n_staves <= 19
        else float(MIN_STAFF_SPACE_RAW_PX)
    )

    if is_dense_landscape or zero_inter_gap:
        # Uniform pre-ruled archival grid (e.g. 12 staves on landscape quartet sheet):
        # minimal/zero extra white gap between consecutive systems so <sys> boundaries
        # are signaled by left-margin braces alone.
        target_staves = int(np.clip(style.get("target_staves_per_page", 12), max(n_staves, 4), max(24, min(52, n_staves))))
        staff_step = avail_h / float(target_staves)
        sp_div_dl = 8.8 if n_staves >= 8 else 8.0
        sp_dl_floor = sp_floor_1024
        sp = float(np.clip(staff_step / sp_div_dl, sp_dl_floor, 18.0))
        staff_h = 4.0 * sp
        uniform_gap = max(min_gap_sp * sp, staff_step - staff_h)
        intra_gap = uniform_gap if n_staves > 1 else 0.0
        gap_ratio = float(np.clip(style.get("dense_inter_gap_ratio", 1.0), 0.85, 1.25))
        inter_system_gap = max(min_gap_sp * sp, uniform_gap * gap_ratio)
        system_h = n_staves * staff_h + max(0, n_staves - 1) * intra_gap
    elif is_dense_archival:
        # Dense archival manuscript layout (6-52 staves/page, oblong or portrait):
        # aligns rendered staff spacing to Real RISM's ~5.0-7.2 px median band (and 9-14 px upper tail for large profiles).
        target_staves = int(np.clip(style.get("target_staves_per_page", 12), max(n_staves, 6), max(20, min(52, n_staves))))
        staff_step = avail_h / float(target_staves)
        sp_div = float(np.clip(style.get("dense_archival_sp_divisor", 9.6), 4.8, 12.5))
        scale_1024 = float(max(page_w, page_h)) / 1024.0
        sp_floor = (
            max(MIN_STAFF_SPACE_RAW_PX, 4.6 * scale_1024)
            if bool(style.get("dense_archival_fill_page", False))
            else max(MIN_STAFF_SPACE_RAW_PX, 4.8 * scale_1024)
        )
        sp_ceil_1024 = float(np.clip(style.get("dense_archival_sp_ceil_1024", 13.5), 6.0, 16.0))
        sp_ceil = min(32.0, max(sp_ceil_1024, sp_ceil_1024 * scale_1024))
        sp = float(np.clip(staff_step / sp_div, sp_floor, sp_ceil))
        staff_h = 4.0 * sp
        base_gap = max(min_gap_sp * sp, staff_step - staff_h)
        intra_gap = max(min_gap_sp * sp, base_gap * (0.92 - 0.12 * vcol_relax_sp)) if n_staves > 1 else 0.0
        inter_mult = float(np.clip(style.get("dense_archival_inter_gap_mult", 1.18), 0.95, 1.35))
        inter_system_gap = max(min_gap_sp * sp, base_gap * (inter_mult if n_staves > 1 else 1.0))
        if vr_mode == "crushed_collision_sketch":
            tight_arch = rng.uniform(2.6, 4.4) if n_staves == 1 else rng.uniform(3.2, 4.8)
            inter_system_gap = max(min_gap_sp * sp, min(inter_system_gap, tight_arch * sp))
        system_h = n_staves * staff_h + max(0, n_staves - 1) * intra_gap
    max_intra_verses = max(part_verse_counts[:-1], default=0)
    lyric_intra_floor_mult = (
        (3.6 + max(0, max_intra_verses - 1) * 1.95)
        if max_intra_verses > 0
        else (3.0 if has_lyrics else 0.0)
    )
    if n_staves >= 25 and max_intra_verses > 0:
        intra_gap = max(intra_gap, lyric_intra_floor_mult * sp)
        system_h = n_staves * staff_h + max(0, n_staves - 1) * intra_gap
    if n_staves >= 25 and bot_max_verses > 0:
        inter_system_gap = max(
            inter_system_gap,
            (3.6 + max(0, bot_max_verses - 1) * 1.95) * sp,
        )
    if n_staves > 1 and system_h > avail_h * 0.94:
        # Ensure multi-staff & 25-52 part conductor systems fit cleanly without overlap.
        min_intra_mult = max(2.2, lyric_intra_floor_mult) if n_staves >= 25 else (2.6 if n_staves >= 13 else 3.6)
        max_gap = max(min_intra_mult * sp, (avail_h * 0.94 - n_staves * staff_h) / max(1, n_staves - 1))
        intra_gap = min(intra_gap, max_gap)
        system_h = n_staves * staff_h + (n_staves - 1) * intra_gap
        if system_h > avail_h * 0.94:
            shrink = (avail_h * 0.94) / max(1.0, system_h)
            if n_staves >= 25:
                sp = max(sp_floor_1024, sp * shrink)
                staff_h = 4.0 * sp
                hard_gap_cap = max(0.0, (avail_h * 0.94 - n_staves * staff_h) / max(1, n_staves - 1))
                if max_intra_verses > 0:
                    intra_gap = min(hard_gap_cap, max(lyric_intra_floor_mult * sp, intra_gap * shrink))
                else:
                    intra_gap = min(hard_gap_cap, max(2.2 * sp, intra_gap * shrink))
                inter_system_gap = max(3.0 * sp, inter_system_gap * shrink)
                if bot_max_verses > 0:
                    inter_system_gap = max(
                        inter_system_gap,
                        (3.6 + max(0, bot_max_verses - 1) * 1.95) * sp,
                    )
            else:
                sp = max(sp_floor_1024 if n_staves >= 13 else max(7.0, sp_floor_1024), sp * shrink)
                staff_h = 4.0 * sp
                intra_gap = max(2.6 * sp if n_staves >= 13 else 3.6 * sp, intra_gap * shrink)
                inter_system_gap = max(3.5 * sp if n_staves >= 13 else 4.5 * sp, inter_system_gap * shrink)
            system_h = n_staves * staff_h + (n_staves - 1) * intra_gap
    if n_staves >= 13 and sp < sp_floor_1024:
        sp = float(sp_floor_1024)
        staff_h = 4.0 * sp
        system_h = n_staves * staff_h + max(0, n_staves - 1) * intra_gap

    is_hist_clean = bool(style.get("historical_clean", False))
    if is_dense_landscape:
        bars_per_sys_default = 6 if n_staves >= 2 else 7
    elif is_dense_archival:
        bars_per_sys_default = int(np.clip(style.get("dense_archival_bars_per_sys", 6 if n_staves >= 2 else 7), 3, 11))
        if bool(style.get("dense_archival_fill_page", False)):
            # v0.9: short scores are spread so systems fill the sheet (real pages carry music on nearly every staff).
            cap_sys = max(1, int(np.clip(style.get("target_staves_per_page", 12), 8, 20)) // max(1, n_staves) - 1)
            bars_per_sys_default = int(np.clip(min(bars_per_sys_default, math.ceil(max(1, total_measures) / cap_sys)), 2, 11))
    elif is_hist_clean:
        bars_per_sys_default = 6 if n_staves >= 2 else 7
    else:
        bars_per_sys_default = 4 if n_staves >= 2 else 5
    bar_width_var = float(style.get("bar_width_var", 0.12))
    prerule_prob = float(style.get("blank_prerule_prob", 0.0))
    prerule_fill_page = bool(prerule_prob > 0.0 and rng.random() < prerule_prob)
    eff_inter_sys_blank_prob = float(
        np.clip(
            inter_system_blank_prob
            if float(inter_system_blank_prob or 0.0) > 0.0
            else (style.get("inter_system_blank_prob") or 0.0),
            0.0,
            1.0,
        )
    )
    est_systems = max(2, int(math.ceil(max(1, total_measures) / float(bars_per_sys_default))))

    systems: List[SystemLayout] = []
    y_cursor = margin_top + staff_h * 0.5
    m_cursor = 0
    sys_idx = 0

    # In historical_clean mode (unless dense_landscape controls the 12-staff grid),
    # plan 1-3 unused pre-ruled rastrum staves (top / inter-system / bottom).
    use_hc_unused = is_hist_clean and not is_dense_landscape and not is_dense_archival
    hc_target_unused = rng.randint(1, 3) if use_hc_unused else 0
    hc_placed_unused = 0
    # Group 1D quartet paper: continuous zero-gap pre-ruled sheet continues with unused staves.
    zero_gap_fill = bool(zero_inter_gap and style.get("dense_fill_blank_staves", False))
    intra_blank_req = int(np.clip(style.get("intra_system_blank_count") or 0, 0, 16))
    keep_tacet_staves = bool(style.get("prerule_keep_tacet_staves", False))
    inter_blank_count_max = int(np.clip(style.get("inter_system_blank_count_max") or 2, 1, 16))
    blank_step_h = (staff_h + inter_system_gap) if (is_dense_landscape or is_dense_archival or zero_gap_fill) else (staff_h + max(4.2 * sp, inter_system_gap * 0.72))
    # Reserve vertical space at bottom for at least 1 unused rastrum staff when page height allows
    hc_bottom_reserve = (inter_system_gap + staff_h) if (use_hc_unused and avail_h >= system_h + inter_system_gap + staff_h * 1.5) else 0.0
    hc_inter_after_sys = rng.randint(0, 1) if (use_hc_unused and hc_target_unused >= 2) else -1

    # Optional v0.9.1 unused bottom pre-ruled staves (purely visual, zero GT tokens added)
    req_bottom_blank = int(np.clip(style.get("bottom_blank_staves_count") or 0, 0, 3))
    bottom_blank_prob = float(np.clip(style.get("bottom_blank_staves_prob") or 0.0, 0.0, 1.0))
    if req_bottom_blank == 0 and bottom_blank_prob > 0.0 and not use_hc_unused and rng.random() < bottom_blank_prob:
        req_bottom_blank = rng.randint(1, 2)
    extra_bottom_reserve = 0.0
    if req_bottom_blank > 0 and not use_hc_unused:
        cand_res = float(req_bottom_blank) * blank_step_h
        if avail_h >= 2.2 * system_h + cand_res + staff_h * 0.5:
            extra_bottom_reserve = cand_res
        else:
            req_bottom_blank = 0

    def _append_blank_staff(staff_sp: Optional[float] = None) -> bool:
        nonlocal sys_idx, y_cursor, hc_placed_unused
        eff_sp = float(sp if staff_sp is None else staff_sp)
        eff_staff_h = 4.0 * eff_sp
        if y_cursor + eff_staff_h * 0.5 > page_h - margin_bottom:
            return False
        staves_b = [
            StaffLayout(
                part_index=0,
                part_name="blank",
                brace_group=None,
                x_left=x_left_base,
                x_right=x_right_base,
                y_center=y_cursor,
                sp=eff_sp,
            )
        ]
        systems.append(
            SystemLayout(
                system_index=sys_idx,
                measure_start=0,
                measure_end=0,
                x_left=x_left_base,
                x_right=x_right_base,
                bar_x_bounds=[],
                staves=staves_b,
                is_blank_prerule=True,
            )
        )
        sys_idx += 1
        hc_placed_unused += 1
        y_cursor += blank_step_h
        return True

    # Optional unused pre-ruled rastrum staff at top of page in historical_clean mode
    if (
        use_hc_unused
        and hc_target_unused >= 2
        and rng.random() < 0.45
        and avail_h >= system_h + blank_step_h * 2.2
    ):
        _append_blank_staff()

    # Smooth per-system random-walk margin wander across ALL layout modes
    is_sketch_or_archival = bool(
        layout_mode == "ragged_sketch_autograph"
        or is_dense_archival
        or vr_mode in ("crushed_collision_sketch", "progressive_squeeze_panic")
        or float(style.get("end_bar_cram", 0.15)) >= 0.25
    )
    page_scale_w = float(page_w) / 1650.0
    if "margin_wander_px" in style and style.get("margin_wander_px") is not None:
        wander_amp_l = float(np.clip(style.get("margin_wander_px", 10.0), 0.0, 48.0)) * page_scale_w
        wander_amp_r = wander_amp_l
    elif is_sketch_or_archival:
        wander_amp_l = rng.uniform(12.0, 38.0) * page_scale_w
        wander_amp_r = rng.uniform(12.0, 38.0) * page_scale_w
    else:
        wander_amp_l = rng.uniform(4.0, 14.0) * page_scale_w
        wander_amp_r = rng.uniform(4.0, 14.0) * page_scale_w
    left_walk = 0.0
    right_walk = 0.0
    safe_left_min = max(16.0, x_left_base - 8.0) if (bind_mode in ("three_hole_punch", "wire_spiral_left", "book_gutter_shadow_left") or scan_frac >= 0.005) else max(16.0, x_left_base * 0.45)
    safe_right_max = min(float(page_w - 16), x_right_base + 8.0) if scan_frac >= 0.005 else min(float(page_w - 16), x_right_base + (float(page_w) - x_right_base) * 0.55)

    # Scribe-coupled baseline for system-level right-margin measure cramming (0.0-0.45)
    base_end_cram = float(np.clip(style.get("end_bar_cram", 0.15), 0.0, 0.80))
    explicit_sys_cram = style.get("sys_cram_strength")
    slope_cfg_abs = abs(float(style.get("staff_slope_deg", 0.6)))
    bow_cfg_abs = abs(float(style.get("staff_curve_px", 4.0)))
    explicit_sys_slope = style.get("sys_slope_deg")
    explicit_sys_bow = style.get("sys_bow_px")
    # Round 32 (Tier-4b cross_sys_slope_std): coherent page-level base slope shared across all systems
    # on a page (±0.35 deg) + tiny per-system residual (±0.05-0.16 deg) matching real ~0.0023 slope std.
    page_slope_lim = float(np.clip(slope_cfg_abs * 0.5, 0.0, 0.35))
    page_slope_deg = float(rng.uniform(-page_slope_lim, page_slope_lim)) if page_slope_lim > 1e-4 else 0.0

    active_sys_count = 0
    prev_bot_ext_sp = 2.6
    prev_bot_head_sp = 2.0
    if n_staves >= 25 and y_cursor + system_h - staff_h * 0.5 > page_h - margin_bottom - (hc_bottom_reserve if hc_placed_unused == 0 else 0.0) - extra_bottom_reserve:
        hc_bottom_reserve = 0.0
        extra_bottom_reserve = 0.0
    while True:
        bottom_lim = (
            page_h
            - margin_bottom
            - (hc_bottom_reserve if hc_placed_unused == 0 else 0.0)
            - extra_bottom_reserve
        )
        can_hide_empty = hide_empty_staves and active_sys_count >= 1 and len(parts) >= 2 and m_cursor < total_measures
        can_frenched_collapse = eff_frenched_collapse and len(parts) >= 2 and m_cursor < total_measures
        if m_cursor < total_measures and not can_hide_empty and not can_frenched_collapse and y_cursor + system_h - staff_h * 0.5 > bottom_lim:
            break

        if m_cursor < total_measures:
            delta_choices = [-1, 0, 0, 1] if (total_measures - m_cursor > bars_per_sys_default + 1) else [0]
            bars_this_sys = min(
                total_measures - m_cursor,
                bars_per_sys_default + rng.choice(delta_choices),
            )
            bars_this_sys = max(1, bars_this_sys)
            m_start = m_cursor
            m_end = m_cursor + bars_this_sys
            sys_part_pairs = [(p_i, p) for p_i, p in enumerate(parts)]
            if can_hide_empty:
                active_brace_groups = {
                    p.brace_group
                    for _p_i, p in sys_part_pairs
                    if p.brace_group is not None and _part_has_active_content(p, m_start, m_end)
                }
                active_pairs = [
                    (p_i, p)
                    for p_i, p in sys_part_pairs
                    if _part_has_active_content(p, m_start, m_end)
                    or (p.brace_group is not None and p.brace_group in active_brace_groups)
                ]
                if active_pairs:
                    sys_part_pairs = active_pairs
            if can_frenched_collapse:
                unhidden_pairs = [
                    (p_i, p)
                    for p_i, p in sys_part_pairs
                    if not _part_all_measures_staff_hidden(p, m_start, m_end)
                ]
                if unhidden_pairs:
                    sys_part_pairs = unhidden_pairs
            # Group 1D: plan unused rastrum staves interleaved inside this system.
            #   blank_gap_counts[g] = number of blank staves after active staff g (g = -1: above the first).
            blank_gap_counts: Dict[int, int] = {}
            _unit_h = staff_h + intra_gap
            if keep_tacet_staves and can_hide_empty and len(sys_part_pairs) != len(parts):
                _kept = sorted(p_i for p_i, _p in sys_part_pairs)
                _kept_set = set(_kept)
                for _q in range(len(parts)):
                    if _q not in _kept_set:
                        _g = sum(1 for _k in _kept if _k < _q) - 1
                        blank_gap_counts[_g] = blank_gap_counts.get(_g, 0) + 1
            if intra_blank_req > 0 and len(sys_part_pairs) >= 2:
                _base_h = len(sys_part_pairs) * staff_h + (len(sys_part_pairs) - 1) * intra_gap
                _k_fit = int(max(0.0, (avail_h * 0.94 - _base_h) // max(1.0, _unit_h)))
                for _ib in range(min(intra_blank_req, _k_fit)):
                    _g = rng.randrange(len(sys_part_pairs) - 1)
                    blank_gap_counts[_g] = blank_gap_counts.get(_g, 0) + 1
            n_blank_slots_sys = sum(blank_gap_counts.values())
            if len(sys_part_pairs) != len(parts) or can_hide_empty or can_frenched_collapse:
                sys_h_here = len(sys_part_pairs) * staff_h + max(0, len(sys_part_pairs) - 1) * intra_gap
            else:
                sys_h_here = system_h
            sys_h_here += n_blank_slots_sys * _unit_h

            sys_parts = [p for _p_i, p in sys_part_pairs]
            cur_top_ext_sp, cur_bot_ext_sp = _estimate_system_vertical_extents(
                sys_parts, m_start, m_end, stem_length_scale=stem_scale
            )
            cur_top_head_sp, cur_bot_head_sp = _estimate_system_notehead_extents(sys_parts, m_start, m_end)

            min_legible_y = y_cursor
            if active_sys_count > 0 and systems:
                prev_active = next((s for s in reversed(systems) if not s.is_blank_prerule), None)
                if prev_active is not None and prev_active.staves:
                    prev_bot_y = prev_active.staves[-1].y_center
                    min_legible_y = prev_bot_y + (4.0 + min_gap_sp) * sp
                    if pierce_sp > 0.0:
                        # Keep notehead bodies cleanly separated while letting stems/ledgers/beams/slurs pierce 2-3 sp
                        head_floor_y = prev_bot_y + max(4.0 + min_gap_sp, prev_bot_head_sp + cur_top_head_sp + 0.85) * sp
                        min_legible_y = max(min_legible_y, min(head_floor_y, prev_bot_y + (4.0 + min_gap_sp + 1.8) * sp))
            if max(y_cursor, min_legible_y) + sys_h_here - staff_h * 0.5 > bottom_lim:
                break
            m_cursor = m_end

            prog = sys_idx / float(max(1, est_systems - 1))
            drift = skew_drift_px * (prog - 0.5)
            indent = print_w * first_indent_frac if active_sys_count == 0 else 0.0
            # Smooth AR(1) random-walk margin wander across all layout modes
            left_walk = float(np.clip(0.62 * left_walk + rng.uniform(-0.65 * wander_amp_l, 0.65 * wander_amp_l), -wander_amp_l, wander_amp_l))
            right_walk = float(np.clip(0.62 * right_walk + rng.uniform(-0.65 * wander_amp_r, 0.65 * wander_amp_r), -wander_amp_r, wander_amp_r))
            right_pull = print_w * rng.uniform(0.0, rag_jitter_frac) if rag_jitter_frac > 0.0 else 0.0
            x_left = float(np.clip(x_left_base + indent + drift + left_walk, safe_left_min, x_right_base - 180.0))
            if active_sys_count == 0 and max_pn_len > 0 and not is_dense_archival and not is_dense_landscape:
                req_pn_left = page_w * min(0.16, 0.058 + 0.0042 * min(24, max_pn_len))
                x_left = max(x_left, min(req_pn_left, x_right_base - 180.0))
            x_right = float(np.clip(x_right_base + drift - right_pull + right_walk, x_left + 160.0, safe_right_max))
            if x_right <= x_left + 160.0:
                x_left, x_right = x_left_base, x_right_base

            # Enable natural short final system across non-grid modes
            if m_end >= total_measures and bars_this_sys < bars_per_sys_default:
                if final_short_frac < 0.99:
                    x_right = x_left + max(0.32, final_short_frac) * (x_right - x_left)
                elif not is_dense_landscape and not zero_inter_gap:
                    prop_final = float(bars_this_sys) / float(max(1, bars_per_sys_default))
                    eff_short = float(np.clip(prop_final * rng.uniform(0.92, 1.18), 0.42, 0.92))
                    x_right = x_left + eff_short * (x_right - x_left)

            # Bounded cross-system extent check for active systems > 0:
            # allows stem-tip/beam/lyric near-collisions & kiss-overlaps up to (0.35 + vcol_relax_sp)*sp,
            # or deep piercing up to pierce_sp*sp (2.0-3.0 sp) on messy/autograph profiles,
            # while enforcing hard notehead legibility floor (center-to-center >= (4.0 + min_gap_sp)*sp).
            if active_sys_count == 0:
                # Push system 0 down when headers/metadata or extreme high ledger lines would collide or clip
                min_sys0_y = cur_top_ext_sp * sp + sp * 1.2
                if has_meta_header or furn_mode != "none":
                    hdr_bot_y = _estimate_header_bottom_y(
                        score_meta, style, float(page_w), float(page_h), sp, x_left=x_left
                    )
                    if hdr_bot_y > 0.0:
                        min_sys0_y = max(min_sys0_y, hdr_bot_y + (cur_top_ext_sp + 2.2) * sp)
                max_sys0_y = max(y_cursor, page_h - margin_bottom - sys_h_here + staff_h * 0.5)
                if y_cursor < min_sys0_y:
                    y_cursor = min(min_sys0_y, max_sys0_y)
            if active_sys_count > 0 and systems:
                prev_active = next((s for s in reversed(systems) if not s.is_blank_prerule), None)
                if prev_active is not None and prev_active.staves:
                    prev_bot_y = prev_active.staves[-1].y_center
                    if y_cursor < min_legible_y:
                        y_cursor = min_legible_y
                    elif vr_mode not in ("crushed_collision_sketch", "progressive_squeeze_panic"):
                        # Allow kiss-overlaps up to max(0.35 + vcol_relax_sp, pierce_sp)*sp before gently nudging down
                        overlap_px = (prev_bot_y + prev_bot_ext_sp * sp) - (y_cursor - cur_top_ext_sp * sp)
                        max_kiss_px = max(0.35 + vcol_relax_sp, pierce_sp) * sp
                        if overlap_px > max_kiss_px:
                            has_text_ext = (pierce_sp <= 1e-4) and (prev_bot_ext_sp > 4.45 or cur_top_ext_sp > 3.55)
                            nudge = (overlap_px - max_kiss_px) if has_text_ext else min(overlap_px - max_kiss_px, 0.85 * sp)
                            if y_cursor + nudge + sys_h_here - staff_h * 0.5 <= page_h - margin_bottom:
                                y_cursor += nudge

            # System-level right-margin measure cramming envelope (0.0-0.45)
            if explicit_sys_cram is not None:
                sys_cram = float(np.clip(explicit_sys_cram, 0.0, 0.45))
            else:
                scribe_cram_base = float(np.clip(0.55 * base_end_cram + 0.65 * bar_width_var, 0.0, 0.45))
                sys_cram = float(np.clip(scribe_cram_base * rng.uniform(0.75, 1.25), 0.0, 0.45))

            weights: List[float] = []
            n_bars_sys = m_end - m_start
            for rel_k, m_i in enumerate(range(m_start, m_end)):
                max_ev = 0.0
                max_fill_ratio = 0.0
                all_whole_rest = True
                has_any_part = False
                has_clef = (m_i == m_start)
                max_key_fifths = 0
                has_time_sig = (m_i == 0)
                has_left_barline = False
                max_harm_w_sp = 0.0
                max_n_harm = 0

                for p in sys_parts:
                    if m_i < len(p.measures):
                        has_any_part = True
                        pm = p.measures[m_i]
                        non_grace = [e for e in pm.events if not (isinstance(e, NoteEvent) and e.is_grace)]
                        n_grace = len(pm.events) - len(non_grace)
                        ev_eff = float(len(non_grace)) + 0.35 * float(n_grace)
                        max_ev = max(max_ev, ev_eff)
                        harms_m = getattr(pm, "harmonies", ()) or ()
                        if harms_m:
                            max_n_harm = max(max_n_harm, len(harms_m))
                            harm_w_m = sum(
                                0.85 if str(getattr(h, "text", "") or "").strip() == "/"
                                else max(1.6, min(6.0, len(str(getattr(h, "text", "") or "").strip()) * 0.62 + 0.55))
                                for h in harms_m
                            ) + 0.45 * max(0, len(harms_m) - 1)
                            max_harm_w_sp = max(max_harm_w_sp, harm_w_m)

                        num_ts, den_ts = pm.time_sig
                        bar_cap = max(0.5, float(num_ts) * (4.0 / max(1.0, float(den_ts))))
                        filled_beats = max((ev.beat_offset + ev.beats for ev in non_grace), default=0.0)
                        max_fill_ratio = max(max_fill_ratio, filled_beats / bar_cap)

                        is_part_whole_rest = (
                            pm.multi_bar_rest > 1
                            or len(non_grace) == 0
                            or (
                                len(non_grace) == 1
                                and isinstance(non_grace[0], RestEvent)
                                and (non_grace[0].is_measure_rest or non_grace[0].duration_kind == "whole")
                            )
                        )
                        if not is_part_whole_rest:
                            all_whole_rest = False

                        if pm.clef_change and str(getattr(pm, "clef", "G-2")).strip().lower() not in ("none", "clef-none"):
                            has_clef = True
                        if m_i == m_start and str(getattr(pm, "start_clef", None) or getattr(pm, "clef", "G-2")).strip().lower() in ("none", "clef-none"):
                            if len(parts) == 1:
                                has_clef = False
                        if m_i == m_start or pm.key_change:
                            max_key_fifths = max(max_key_fifths, abs(int(pm.key_fifths)))
                        if pm.time_change:
                            has_time_sig = True
                        if pm.left_barline == "repeat_left":
                            has_left_barline = True

                # Actual beat-fill density without flat max_ev=4 floor:
                # pickup bars (< 0.6 bar), whole-bar rests, and sparse final bars naturally shrink to 0.38-0.72x
                density_w = 0.65 + 0.14 * min(max(1.0, max_ev), 36.0)
                if has_any_part:
                    is_pickup = (m_i == 0 and max_fill_ratio < 0.60 and not all_whole_rest)
                    is_sparse_final = (m_i == total_measures - 1 and (max_fill_ratio < 0.60 or max_ev <= 2.0))
                    if is_pickup:
                        shrink_f = float(np.clip(0.38 + 0.55 * max_fill_ratio, 0.38, 0.72))
                        density_w *= shrink_f
                    elif all_whole_rest:
                        density_w *= float(rng.uniform(0.45, 0.66))
                    elif is_sparse_final:
                        shrink_f = float(np.clip(0.46 + 0.24 * min(1.0, max_fill_ratio), 0.44, 0.72))
                        density_w *= shrink_f
                if max_harm_w_sp > 0.0:
                    density_w = max(density_w, 0.45 + 0.175 * max_harm_w_sp)

                # Monotonic system-level right-margin cramming pacing envelope
                eff_cram_m = sys_cram * (0.40 if max_n_harm >= 3 else (0.65 if max_n_harm == 2 else 1.0))
                if n_bars_sys >= 2 and eff_cram_m > 1e-4:
                    u_k = float(rel_k) / float(n_bars_sys - 1)
                    pacing_w = 1.0 + 0.18 * eff_cram_m - 0.42 * eff_cram_m * (u_k ** 1.6)
                else:
                    pacing_w = 1.0

                # Dynamic prefix_bonus scaled by actual header glyph count
                prefix_bonus = (
                    (0.18 if has_clef else 0.0)
                    + 0.055 * min(max_key_fifths, 7)
                    + (0.18 if has_time_sig else 0.0)
                    + (0.09 if has_left_barline else 0.0)
                )
                jitter = 1.0 + rng.uniform(-bar_width_var, bar_width_var)
                weights.append(max(0.25, (density_w * pacing_w + prefix_bonus) * jitter))

            w_sum = sum(weights)
            bar_bounds: List[Tuple[float, float]] = []
            bx = x_left
            # Round 53: subtle per-system right-margin breathing (±0.5-1.2% width, zero clipping, 0.0 on tablet)
            x_right_sys = x_right
            if (
                not bool(style.get("is_tablet_stylus", False))
                and not bool(style.get("dense_archival", False))
                and not bool(style.get("hairline_ink_mode"))
            ):
                _rm_seed = (
                    int(round(y_cursor * 16.0)) * 73856093
                    ^ (int(m_start) * 19349663)
                    ^ (int(page_w) * 83492791)
                    ^ 0x53AA91
                ) & 0x7FFFFFFF
                _rm_rng = np.random.default_rng(_rm_seed)
                _rm_mult = float(_rm_rng.uniform(0.994, 1.006))
                x_right_sys = min(float(page_w) - 10.0, x_left + (x_right - x_left) * _rm_mult)
            avail_w = max(sp * 8.0, x_right_sys - x_left)
            for w in weights:
                bw = avail_w * (w / w_sum)
                bar_bounds.append((bx, bx + bw))
                bx += bw

            # Shared system-level baseline tilt & bow applied across all staves in this system
            # Round 55: parallel inter-system slope cohesion (tighten per-system residual slope & alternating bow)
            if explicit_sys_slope is not None:
                sys_slope_deg = float(np.clip(explicit_sys_slope, -1.5, 1.5))
            else:
                res_lim = float(np.clip(slope_cfg_abs * 0.04, 0.01, 0.04)) if slope_cfg_abs > 1e-4 else 0.0
                sys_slope_deg = float(np.clip(page_slope_deg + (rng.uniform(-res_lim, res_lim) if res_lim > 1e-4 else 0.0), -1.5, 1.5))
            if explicit_sys_bow is not None:
                sys_bow_px = float(np.clip(explicit_sys_bow, -9.0, 9.0))
            else:
                bow_lim = float(np.clip(bow_cfg_abs * 0.55, 0.6, 3.2)) if bow_cfg_abs > 1e-4 else 0.0
                sys_bow_px = float(np.clip(rng.uniform(-bow_lim, bow_lim), -3.2, 3.2)) if bow_lim > 1e-4 else 0.0

            eff_x_right = float(bar_bounds[-1][1]) if bar_bounds else float(x_right_sys)
            staves: List[StaffLayout] = []
            sp_drift_per_sys = float(np.clip(style.get("sp_drift_per_system", 0.0) or 0.0, -0.08, 0.08))
            sp_nyquist_floor = max(sp_floor_1024, min(float(sp), max(8.2, sp_floor_1024)))
            sp_sys = float(np.clip(sp * (1.0 + sp_drift_per_sys * active_sys_count), sp_nyquist_floor, 30.0))
            # Slot sequence: blanks above first staff, then each active staff followed by its blank slots.
            _slot_of_staff: Dict[int, int] = {}
            _blank_slots: List[int] = []
            _slot = 0
            for _ in range(blank_gap_counts.get(-1, 0)):
                _blank_slots.append(_slot)
                _slot += 1
            for _i in range(len(sys_part_pairs)):
                _slot_of_staff[_i] = _slot
                _slot += 1
                for _ in range(blank_gap_counts.get(_i, 0)):
                    _blank_slots.append(_slot)
                    _slot += 1
            for local_s_i, (orig_p_i, p) in enumerate(sys_part_pairs):
                yc = y_cursor + _slot_of_staff[local_s_i] * _unit_h
                sp_staff = sp_sys
                if sp_jitter_frac > 1e-4:
                    sp_staff = float(np.clip(sp_sys * (1.0 + rng.uniform(-0.5 * sp_jitter_frac, 0.5 * sp_jitter_frac)), sp_nyquist_floor, 30.0))
                staves.append(
                    StaffLayout(
                        part_index=orig_p_i,
                        part_name=p.name,
                        brace_group=p.brace_group,
                        x_left=x_left,
                        x_right=eff_x_right,
                        y_center=yc,
                        sp=sp_staff,
                        staff_lines=max(1, min(8, int(getattr(p, "staff_lines", 5) or 5))),
                        bracket_group=getattr(p, "bracket_group", None),
                        barline_group=getattr(p, "barline_group", None),
                        part_abbreviation=str(getattr(p, "abbreviation", "") or "").strip(),
                        raw_part_name=getattr(p, "raw_part_name", None),
                    )
                )
            sys_h_here = (len(staves) + len(_blank_slots)) * staff_h + max(0, len(staves) + len(_blank_slots) - 1) * intra_gap

            # Blank rastrum staves inside this system are emitted as is_blank_prerule single-staff
            # layouts (zero GT) *before* the host system so first-active-system logic is unchanged.
            _host_idx = sys_idx + len(_blank_slots)
            for _bs in _blank_slots:
                systems.append(
                    SystemLayout(
                        system_index=sys_idx,
                        measure_start=0,
                        measure_end=0,
                        x_left=x_left_base,
                        x_right=x_right_base,
                        bar_x_bounds=[],
                        staves=[
                            StaffLayout(
                                part_index=0,
                                part_name="blank",
                                brace_group=None,
                                x_left=x_left_base,
                                x_right=x_right_base,
                                y_center=y_cursor + _bs * _unit_h,
                                sp=sp_sys,
                            )
                        ],
                        is_blank_prerule=True,
                        intra_system_blank_of=_host_idx,
                    )
                )
                sys_idx += 1

            systems.append(
                SystemLayout(
                    system_index=sys_idx,
                    measure_start=m_start,
                    measure_end=m_end,
                    x_left=x_left,
                    x_right=eff_x_right,
                    bar_x_bounds=bar_bounds,
                    staves=staves,
                    is_blank_prerule=False,
                    sys_cram_strength=sys_cram,
                    sys_slope_deg=sys_slope_deg,
                    sys_bow_px=sys_bow_px,
                    part_indices=[st.part_index for st in staves],
                )
            )
            sys_idx += 1
            active_sys_count += 1
            prev_bot_ext_sp = cur_bot_ext_sp
            prev_bot_head_sp = cur_bot_head_sp

            default_gap_jit = 0.10 if vr_mode in ("crushed_collision_sketch", "progressive_squeeze_panic") else 0.0
            _raw_inter_jit = style.get("inter_system_gap_jitter")
            _raw_sys_jit = style.get("system_gap_jitter_frac")
            if _raw_inter_jit is None and _raw_sys_jit is None:
                gap_jit = float(np.clip(default_gap_jit, 0.0, 0.35))
            else:
                gap_jit = float(np.clip(max(float(_raw_inter_jit or 0.0), float(_raw_sys_jit or 0.0)), 0.0, 0.35))
            step_gap = inter_system_gap * (rng.uniform(1.0 - gap_jit, 1.0 + gap_jit) if gap_jit > 1e-4 else 1.0)
            if vr_mode == "progressive_squeeze_panic":
                y_frac = float(np.clip((y_cursor - margin_top) / max(1.0, avail_h), 0.0, 1.0))
                squeeze_mult = 1.15 - 0.60 * y_frac
                step_gap = step_gap * squeeze_mult
            # Hard legibility floor: center-to-center staff spacing >= (4.0 + min_gap_sp)*sp
            step_gap = max(min_gap_sp * sp, step_gap)
            y_cursor += sys_h_here + step_gap

            # Optional inter-system unused pre-ruled staff in historical_clean mode
            if (
                use_hc_unused
                and hc_placed_unused < hc_target_unused - 1
                and active_sys_count - 1 == hc_inter_after_sys
                and m_cursor < total_measures
                and y_cursor + blank_step_h + system_h - staff_h * 0.5 <= page_h - margin_bottom
            ):
                _append_blank_staff(sp_sys)
            elif (
                eff_inter_sys_blank_prob > 0.0
                and m_cursor < total_measures
                and rng.random() < eff_inter_sys_blank_prob
            ):
                n_inter_blank = rng.randint(1, inter_blank_count_max)
                bottom_lim = (
                    page_h
                    - margin_bottom
                    - (hc_bottom_reserve if hc_placed_unused == 0 else 0.0)
                    - extra_bottom_reserve
                )
                prev_bot_y = systems[-1].staves[-1].y_center if systems and systems[-1].staves else y_cursor
                cand_blank_y = max(y_cursor, prev_bot_y + (prev_bot_ext_sp + 2.35) * sp)
                reserve_sys_h = sys_h_here if can_hide_empty else system_h
                if cand_blank_y + blank_step_h + reserve_sys_h - staff_h * 0.5 <= bottom_lim:
                    y_cursor = cand_blank_y
                    for _ib in range(n_inter_blank):
                        if y_cursor + blank_step_h + reserve_sys_h - staff_h * 0.5 <= bottom_lim:
                            if not _append_blank_staff(sp_sys):
                                break
                        else:
                            break
        else:
            if use_hc_unused:
                if hc_placed_unused < hc_target_unused:
                    if not _append_blank_staff():
                        break
                else:
                    break
            elif (is_dense_landscape or is_dense_archival or zero_gap_fill) and bool(style.get("dense_fill_blank_staves", True)):
                placed_staves = sum(len(s.staves) for s in systems)
                target_staves_dl = int(np.clip(style.get("target_staves_per_page", 12), max(n_staves, 4), max(20, min(52, n_staves))))
                if placed_staves < target_staves_dl:
                    if not _append_blank_staff():
                        break
                else:
                    break
            elif prerule_fill_page:
                if not _append_blank_staff():
                    break
            else:
                break

    # Ensure at least 1 (up to hc_target_unused) unused rastrum staff at bottom in historical_clean mode
    if use_hc_unused:
        while hc_placed_unused < hc_target_unused:
            if not _append_blank_staff():
                break
    elif req_bottom_blank > 0:
        for _ in range(req_bottom_blank):
            if not _append_blank_staff():
                break
    elif (is_dense_landscape or is_dense_archival or zero_gap_fill) and bool(style.get("dense_fill_blank_staves", True)):
        # Fill remaining pre-ruled staves naturally down to the bottom margin so dense archival leaves
        # never show a single orphan blank staff floating above a large unruled bottom gap.
        target_staves_dl = int(np.clip(style.get("target_staves_per_page", 12), max(n_staves, 4), 20))
        while sum(len(s.staves) for s in systems) < target_staves_dl or (
            len(systems) > 0 and (page_h - margin_bottom - y_cursor) >= blank_step_h * 1.15
        ):
            if not _append_blank_staff():
                break

    return systems


# ---------------------------------------------------------------------------
# Adaptive Helpers for Engine Calls
# ---------------------------------------------------------------------------


def _eval_cubic_bezier_y(ctrl_pts: Sequence[Sequence[float]], x: float) -> float:
    if not ctrl_pts:
        return 0.0
    x0 = float(ctrl_pts[0][0])
    x3 = float(ctrl_pts[-1][0])
    if abs(x3 - x0) < 1e-6:
        return float(ctrl_pts[0][1])
    t = max(0.0, min(1.0, (x - x0) / (x3 - x0)))
    if len(ctrl_pts) == 4:
        mt = 1.0 - t
        return (
            (mt ** 3) * float(ctrl_pts[0][1])
            + 3.0 * (mt ** 2) * t * float(ctrl_pts[1][1])
            + 3.0 * mt * (t ** 2) * float(ctrl_pts[2][1])
            + (t ** 3) * float(ctrl_pts[3][1])
        )
    return (1.0 - t) * float(ctrl_pts[0][1]) + t * float(ctrl_pts[-1][1])


def _wrap_staff_line_aperiodic(
    base_y_fn: Callable[[Any, int], Any],
    x_left: float,
    x_right: float,
    sp_out: float,
    np_rng: np.random.Generator,
) -> Callable[[Any, int], Any]:
    """Break hyper-periodic 5-line FFT Dirac comb via per-line spacing jitter (±4-7%) + low-freq wander."""
    jit_amp = float(np_rng.uniform(0.04, 0.07))
    gap_mults = 1.0 + np_rng.uniform(-jit_amp, jit_amp, size=4)
    # Cumulative vertical positions for lines -2, -1, 0, +1, +2 centered at line 0
    cum = np.zeros(5, dtype=np.float64)
    for k in range(4):
        cum[k + 1] = cum[k] + float(gap_mults[k])
    line_y_shift = (cum - cum[2] - np.array([-2.0, -1.0, 0.0, 1.0, 2.0])) * float(sp_out)

    # Independent smooth low-frequency vertical wander per staff line (2 harmonics each)
    f1 = np_rng.uniform(0.55, 1.35, size=5)
    f2 = np_rng.uniform(1.45, 2.75, size=5)
    p1 = np_rng.uniform(0.0, 2.0 * math.pi, size=5)
    p2 = np_rng.uniform(0.0, 2.0 * math.pi, size=5)
    a1 = np_rng.uniform(0.022, 0.052, size=5) * float(sp_out)
    a2 = np_rng.uniform(0.012, 0.032, size=5) * float(sp_out)
    a1[2] = 0.0
    a2[2] = 0.0
    x_span = max(1.0, float(x_right - x_left))

    def _line_off(u: Any, k: int) -> Any:
        return (
            line_y_shift[k]
            + a1[k] * np.sin(2.0 * math.pi * f1[k] * u + p1[k])
            + a2[k] * np.sin(2.0 * math.pi * f2[k] * u + p2[k])
        )

    def _wrapped(x: Any, li: Any = 0) -> Any:
        base_val = base_y_fn(x, li)
        u = (np.asarray(x, dtype=np.float64) - float(x_left)) / x_span
        idx_f = float(np.clip(float(li) + 2.0, 0.0, 4.0))
        k0 = int(math.floor(idx_f))
        k1 = min(4, k0 + 1)
        frac = idx_f - k0
        if frac <= 1e-9 or k0 == k1:
            off = _line_off(u, k0)
        else:
            off = (1.0 - frac) * _line_off(u, k0) + frac * _line_off(u, k1)
        if np.ndim(x) == 0:
            return float(base_val) + float(off)
        return np.asarray(base_val, dtype=np.float64) + off

    return _wrapped


def _get_staff_curve(
    layout_mod: Any,
    x_left: float,
    x_right: float,
    y_center: float,
    sp: float,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> Tuple[Callable[[Any, int], Any], List[List[float]], float]:
    fn = getattr(layout_mod, "build_curved_staff_y", None)
    if fn is not None:
        res = fn(
            x0=x_left,
            x1=x_right,
            y_center=y_center,
            sp=sp,
            style=style,
            rng=np_rng,
        )
        if isinstance(res, tuple) and len(res) >= 3:
            y_fn, ctrl, sp_out = res[0], res[1], float(res[2])
            ctrl_list = [[float(pt[0]), float(pt[1])] for pt in ctrl]
            return _wrap_staff_line_aperiodic(y_fn, x_left, x_right, sp_out, np_rng), ctrl_list, sp_out
        if isinstance(res, tuple) and len(res) == 2:
            y_fn_1, ctrl = res[0], res[1]
            ctrl_list = [[float(pt[0]), float(pt[1])] for pt in ctrl]
            base_fn = lambda x, li=0, f=y_fn_1, s=sp: f(x) + li * s
            return _wrap_staff_line_aperiodic(base_fn, x_left, x_right, sp, np_rng), ctrl_list, sp

    sag = float(style.get("staff_curve_px", 4.0)) * float(np_rng.uniform(-1.0, 1.0))
    tilt = float(style.get("staff_slope_deg", 0.5)) * 4.0 * float(np_rng.uniform(-1.0, 1.0))
    w = x_right - x_left
    ctrl_list = [
        [x_left, y_center - tilt * 0.5],
        [x_left + w / 3.0, y_center + sag - tilt * 0.15],
        [x_left + 2.0 * w / 3.0, y_center + sag + tilt * 0.15],
        [x_right, y_center + tilt * 0.5],
    ]
    base_fn = lambda x, li=0, c=ctrl_list, s=sp: _eval_cubic_bezier_y(c, float(x)) + li * s
    return _wrap_staff_line_aperiodic(base_fn, x_left, x_right, sp, np_rng), ctrl_list, sp


def _apply_shared_system_curve(
    base_y_fn: Callable[[Any, int], Any],
    base_ctrl_pts: List[List[float]],
    x_left: float,
    x_right: float,
    eff_slope_deg: float,
    eff_bow_px: float,
) -> Tuple[Callable[[Any, int], Any], List[List[float]]]:
    """Compose a shared system-level slope & bow cubic Bezier onto a staff curve, keeping ctrl_pts exact."""
    span_x = max(1.0, float(x_right - x_left))
    dy_slope = span_x * math.tan(math.radians(float(eff_slope_deg)))
    dy0 = -0.5 * dy_slope
    dy1 = -0.5 * dy_slope + dy_slope / 3.0 + float(eff_bow_px)
    dy2 = -0.5 * dy_slope + 2.0 * dy_slope / 3.0 + float(eff_bow_px)
    dy3 = 0.5 * dy_slope
    dys = (dy0, dy1, dy2, dy3)

    if len(base_ctrl_pts) == 4:
        final_ctrl = [
            [float(base_ctrl_pts[i][0]), float(base_ctrl_pts[i][1]) + dys[i]]
            for i in range(4)
        ]
    else:
        final_ctrl = [[float(pt[0]), float(pt[1])] for pt in base_ctrl_pts]

    inv_span = 1.0 / span_x

    def _y_fn(x: Any, li: Any = 0) -> Any:
        base_val = base_y_fn(x, li)
        if np.ndim(x) == 0:
            t = max(0.0, min(1.0, (float(x) - float(x_left)) * inv_span))
            mt = 1.0 - t
            dy = (
                (mt ** 3) * dy0
                + 3.0 * (mt ** 2) * t * dy1
                + 3.0 * mt * (t ** 2) * dy2
                + (t ** 3) * dy3
            )
            return float(base_val) + dy
        x_arr = np.asarray(x, dtype=np.float64)
        t = np.clip((x_arr - float(x_left)) * inv_span, 0.0, 1.0)
        mt = 1.0 - t
        dy = (
            (mt ** 3) * dy0
            + 3.0 * (mt ** 2) * t * dy1
            + 3.0 * mt * (t ** 2) * dy2
            + (t ** 3) * dy3
        )
        return np.asarray(base_val, dtype=np.float64) + dy

    return _y_fn, final_ctrl


def _call_draw_beam(
    glyph_mod: Any,
    *,
    canvas: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sp: float,
    color_rgb: Any,
    style: Dict[str, Any],
    rng: np.random.Generator,
    extra_sag_px: float = 0.0,
    junction_ts: Optional[Sequence[float]] = None,
) -> None:
    """Invoke glyph_variants.draw_beam passing junction_ts when supported."""
    if junction_ts:
        try:
            glyph_mod.draw_beam(
                canvas=canvas,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                sp=sp,
                color_rgb=color_rgb,
                style=style,
                rng=rng,
                extra_sag_px=extra_sag_px,
                junction_ts=list(junction_ts),
            )
            return
        except TypeError:
            pass
    glyph_mod.draw_beam(
        canvas=canvas,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        sp=sp,
        color_rgb=color_rgb,
        style=style,
        rng=rng,
        extra_sag_px=extra_sag_px,
    )


def _draw_cross_staff_beam_groups(
    canvas: Any,
    xstaff_beam_groups: Dict[Tuple[int, str], List[Dict[str, Any]]],
    sys_lay: SystemLayout,
    style: Dict[str, Any],
    ink_rgb: Tuple[float, float, float],
    glyph_mod: Any,
    np_rng: np.random.Generator,
    page_h: int,
    is_tablet_stylus: bool = False,
) -> int:
    """Render cross-staff (xstaff) beamed note groups spanning adjacent staves in a system.

    Places hand-drawn primary and secondary beams at realistic slanted angles bridging the
    inter-staff gap and extends stems cleanly from each notehead (upper-staff stems down,
    lower-staff stems up) to the shared cross-staff beam without clipping or crashing.
    Returns the number of cross-staff beams rendered.
    """
    drawn = 0
    dur_to_beams = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}
    for (_m_idx_xs, _xs_id), raw_items in sorted(xstaff_beam_groups.items()):
        if not raw_items:
            continue
        xs_items = sorted(raw_items, key=lambda it: float(it["ex"]))
        sp_xs = max(4.0, float(np.mean([float(it["sp"]) for it in xs_items])))

        # Fallback to individual flagged stems if group has < 2 notes or collapsed x-span
        if len(xs_items) < 2 or (float(xs_items[-1]["ex"]) - float(xs_items[0]["ex"])) < sp_xs * 0.25:
            for it in xs_items:
                n_fl = dur_to_beams.get(str(it["duration_kind"]), 1)
                glyph_mod.draw_stem_and_flag(
                    canvas=canvas,
                    x=float(it["stem_x_fallback"]),
                    y0=float(it["far_y_fallback"]),
                    y1=float(it["tip_y_fallback"]),
                    sp=float(it["sp"]),
                    flags=n_fl,
                    stem_up=(int(it["stem_dir_fallback"]) == 1),
                    color_rgb=it["ink_rgb"],
                    style=it["style"],
                    rng=np_rng,
                    scale_length=False,
                )
            continue

        staff_indices = sorted({int(it["s_idx"]) for it in xs_items})
        s_min, s_max = staff_indices[0], staff_indices[-1]

        if s_min == s_max:
            # Degenerate single-staff group: render via standard beam geometry
            grp_tuples = [
                (
                    float(it["stem_x_fallback"]),
                    float(it["far_y_fallback"]),
                    float(it["tip_y_fallback"]),
                    int(it["stem_dir_fallback"]),
                    str(it["duration_kind"]),
                )
                for it in xs_items
            ]
            x0 = grp_tuples[0][0]
            x1 = grp_tuples[-1][0]
            dx_span = max(sp_xs * 0.25, x1 - x0)
            sdir = grp_tuples[0][3]
            geom = glyph_mod.compute_beam_geometry(grp_tuples, sp_xs, style, rng=np_rng)
            y0, y1, curve_sag_px = float(geom["y0"]), float(geom["y1"]), float(geom["curve_sag_px"])
            for sx, fy, _, _, _ in grp_tuples:
                t = float(np.clip((sx - x0) / dx_span, 0.0, 1.0))
                by = y0 + t * (y1 - y0) + 4.0 * t * (1.0 - t) * curve_sag_px
                glyph_mod.draw_stem_and_flag(
                    canvas=canvas,
                    x=sx,
                    y0=fy,
                    y1=by,
                    sp=sp_xs,
                    flags=0,
                    stem_up=(sdir == 1),
                    color_rgb=ink_rgb,
                    style=style,
                    rng=np_rng,
                    beamed=True,
                    scale_length=False,
                    beam_tip_dx=0.0,
                )
            _call_draw_beam(
                glyph_mod,
                canvas=canvas,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                sp=sp_xs,
                color_rgb=ink_rgb,
                style=style,
                rng=np_rng,
                extra_sag_px=curve_sag_px,
            )
            continue

        # True cross-staff beam bridging staves s_min .. s_max
        y_upper_st = float(sys_lay.staves[s_min].y_center)
        y_lower_st = float(sys_lay.staves[s_max].y_center)
        y_gap_mid = 0.5 * (y_upper_st + y_lower_st)

        upper_notes = [it for it in xs_items if float(it["staff_yc"]) <= y_gap_mid]
        lower_notes = [it for it in xs_items if float(it["staff_yc"]) > y_gap_mid]

        ex0 = float(xs_items[0]["ex"])
        ex1 = float(xs_items[-1]["ex"])
        dx_ex = max(sp_xs * 0.25, ex1 - ex0)

        first_ym = 0.5 * (float(xs_items[0]["y_top_head"]) + float(xs_items[0]["y_bot_head"]))
        last_ym = 0.5 * (float(xs_items[-1]["y_top_head"]) + float(xs_items[-1]["y_bot_head"]))

        # Realistic slanted angle following contour across the inter-staff gap
        y0_raw = y_gap_mid + 0.24 * (first_ym - y_gap_mid)
        y1_raw = y_gap_mid + 0.24 * (last_ym - y_gap_mid)
        y_mid_beam = 0.5 * (y0_raw + y1_raw)
        max_dy = min(sp_xs * 2.8, dx_ex * 0.48)
        dy_clamped = float(np.clip(y1_raw - y0_raw, -max_dy, max_dy))
        y0 = y_mid_beam - 0.5 * dy_clamped
        y1 = y_mid_beam + 0.5 * dy_clamped

        # Keep beam cleanly inside the inter-staff corridor between upper & lower noteheads when open
        upper_bot = max((float(it["y_bot_head"]) for it in upper_notes), default=y_upper_st + 2.0 * sp_xs)
        lower_top = min((float(it["y_top_head"]) for it in lower_notes), default=y_lower_st - 2.0 * sp_xs)
        if lower_top - upper_bot >= 1.7 * sp_xs:
            lo_y = upper_bot + 0.85 * sp_xs
            hi_y = lower_top - 0.85 * sp_xs
            y0 = float(np.clip(y0, lo_y, hi_y))
            y1 = float(np.clip(y1, lo_y, hi_y))
        else:
            corridor_mid = 0.5 * (upper_bot + lower_top)
            soft_dy = float(np.clip(dy_clamped, -min(sp_xs * 1.4, dx_ex * 0.25), min(sp_xs * 1.4, dx_ex * 0.25)))
            y0 = corridor_mid - 0.5 * soft_dy
            y1 = corridor_mid + 0.5 * soft_dy

        # Canvas safety clamp (zero clipping)
        y0 = float(np.clip(y0, 4.0, max(5.0, float(page_h) - 4.0)))
        y1 = float(np.clip(y1, 4.0, max(5.0, float(page_h) - 4.0)))

        # Subtle organic hand-drawn bow on multi-note cross-staff beams
        bc_px = float(np.clip(style.get("beam_curve_px", 0.0) or 0.0, 0.0, 3.0))
        curve_sag_px = 0.0
        if bc_px > 1e-4 and dx_ex > 1.8 * sp_xs:
            span_sc = min(1.0, dx_ex / max(1.0, 7.5 * sp_xs))
            sign_b = 1.0 if float(np_rng.random()) < 0.5 else -1.0
            curve_sag_px = float(np.clip(sign_b * bc_px * span_sc * float(np_rng.uniform(0.45, 0.95)), -0.35 * sp_xs, 0.35 * sp_xs))

        # Assign per-note stem direction & attachment side relative to the cross-staff beam
        stem_records: List[Tuple[float, float, int, int, Any, Dict[str, Any]]] = []
        for it in xs_items:
            t_approx = float(np.clip((float(it["ex"]) - ex0) / dx_ex, 0.0, 1.0))
            by_approx = y0 + t_approx * (y1 - y0) + 4.0 * t_approx * (1.0 - t_approx) * curve_sag_px
            y_head_mid = 0.5 * (float(it["y_top_head"]) + float(it["y_bot_head"]))
            if y_head_mid < by_approx:
                # Notehead above beam -> stem extends DOWN from left side of notehead
                item_sdir = -1
                sx = float(it["sx_down"])
                far_y = float(it["y_top_head"])
            else:
                # Notehead below beam -> stem extends UP from right side of notehead
                item_sdir = 1
                sx = float(it["sx_up"])
                far_y = float(it["y_bot_head"])
            lv = dur_to_beams.get(str(it["duration_kind"]), 1)
            stem_records.append((sx, far_y, item_sdir, lv, it["ink_rgb"], it["style"]))

        x0 = stem_records[0][0]
        x1 = stem_records[-1][0]
        dx_span = max(sp_xs * 0.25, x1 - x0)

        def _xs_beam_y(t_norm: float) -> float:
            return y0 + t_norm * (y1 - y0) + 4.0 * t_norm * (1.0 - t_norm) * curve_sag_px

        # Draw stems from each notehead to the shared cross-staff beam
        for sx, far_y, item_sdir, _lv, item_ink, item_style in stem_records:
            t = float(np.clip((sx - x0) / dx_span, 0.0, 1.0))
            by = float(np.clip(_xs_beam_y(t), 4.0, max(5.0, float(page_h) - 4.0)))
            glyph_mod.draw_stem_and_flag(
                canvas=canvas,
                x=sx,
                y0=far_y,
                y1=by,
                sp=sp_xs,
                flags=0,
                stem_up=(item_sdir == 1),
                color_rgb=item_ink,
                style=item_style,
                rng=np_rng,
                beamed=True,
                scale_length=False,
                beam_tip_dx=0.0,
            )

        beam_levels = [rec[3] for rec in stem_records]
        n_beams = max(beam_levels)
        beam_step = glyph_mod.get_beam_spacing_sp(style) * sp_xs
        sub_beam_thin = glyph_mod.resolve_sub_beam_thinning(style)
        beam_draw_style = dict(style)
        beam_draw_style["sub_beam_thinning"] = sub_beam_thin
        if n_beams >= 4:
            beam_step = min(beam_step, sp_xs * 0.44)
            beam_draw_style["beam_thickness_scale"] = (
                float(beam_draw_style.get("beam_thickness_scale", 1.0)) * 0.72
            )
        elif n_beams >= 2:
            beam_step = max(beam_step, sp_xs * 0.68)
            beam_draw_style["_multi_beam"] = True

        bm_ink_rgb = stem_records[len(stem_records) // 2][4]
        primary_jts = [
            float(np.clip((rec[0] - x0) / dx_span, 0.02, 0.98))
            for rec in stem_records[1:-1]
        ]
        _call_draw_beam(
            glyph_mod,
            canvas=canvas,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            sp=sp_xs,
            color_rgb=bm_ink_rgb,
            style=beam_draw_style,
            rng=np_rng,
            extra_sag_px=curve_sag_px,
            junction_ts=primary_jts,
        )

        # Secondary / tertiary sub-beams for 16th / 32nd+ cross-staff groups
        for b_i in range(1, n_beams):
            req = b_i + 1
            run_start: Optional[int] = None
            for idx_g, lv in enumerate(beam_levels + [0]):
                if lv >= req and run_start is None:
                    run_start = idx_g
                elif lv < req and run_start is not None:
                    run_end = idx_g - 1
                    if run_start == run_end:
                        sx_i = stem_records[run_start][0]
                        stub_len = min(sp_xs * 0.95, dx_span * 0.35)
                        if run_start == len(stem_records) - 1:
                            bx_a, bx_b = sx_i - stub_len, sx_i
                        else:
                            bx_a, bx_b = sx_i, sx_i + stub_len
                    else:
                        bx_a = stem_records[run_start][0]
                        bx_b = stem_records[run_end][0]
                    # Offset sub-beam toward the majority stem side of this contiguous run
                    dir_sum = sum(stem_records[k][2] for k in range(run_start, run_end + 1))
                    run_sdir = 1 if dir_sum >= 0 else -1
                    b_off = b_i * beam_step * run_sdir
                    ta = float(np.clip((bx_a - x0) / dx_span, 0.0, 1.0))
                    tb = float(np.clip((bx_b - x0) / dx_span, 0.0, 1.0))
                    sub_sag = curve_sag_px * ((tb - ta) ** 2)
                    sub_beam_style = dict(beam_draw_style)
                    sub_beam_style["_beam_level"] = b_i
                    _call_draw_beam(
                        glyph_mod,
                        canvas=canvas,
                        x0=bx_a,
                        y0=float(np.clip(_xs_beam_y(ta) + b_off, 4.0, max(5.0, float(page_h) - 4.0))),
                        x1=bx_b,
                        y1=float(np.clip(_xs_beam_y(tb) + b_off, 4.0, max(5.0, float(page_h) - 4.0))),
                        sp=sp_xs,
                        color_rgb=bm_ink_rgb,
                        style=sub_beam_style,
                        rng=np_rng,
                        extra_sag_px=sub_sag,
                    )
                    run_start = None
        drawn += 1
    return drawn


def _compute_beat_x_map(
    layout_mod: Any,
    x_start: float,
    x_end: float,
    sp: float,
    events: List[ScoreEvent],
    extra_beats: Sequence[float],
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> Tuple[List[float], Callable[[float], float]]:
    """Compute horizontal x positions aligned by beat_offset across all voices.

    Simultaneous voices at the same beat_offset share the same base x-position,
    while grace notes are tucked immediately left of their following main note.
    Returns (event_xs, beat_to_x_fn).
    """
    n = len(events)
    if x_end <= x_start + 4.0:
        x_end = x_start + 40.0

    # Collect unique non-grace beat positions (quantized to 1/96 beat)
    beat_keys: List[int] = sorted(
        {
            int(round(ev.beat_offset * 96.0))
            for ev in events
            if not (isinstance(ev, NoteEvent) and ev.is_grace)
        }
        | {int(round(b * 96.0)) for b in extra_beats}
    )
    if not beat_keys:
        beat_keys = [0]
    unique_beats = [k / 96.0 for k in beat_keys]

    is_tablet_sp = bool(style.get("is_tablet_stylus", False)) or (
        str(style.get("substrate") or "").strip().lower() == "tablet_dark"
    )
    hw_spacing_mode = (
        "duration"
        if is_tablet_sp
        else str(style.get("hw_spacing_mode") or style.get("spacing_mode") or "duration").strip().lower()
    )
    nonprop_modes = ("quasi_uniform_elastic", "measure_cramped_elastic", "density_driven")
    is_nonprop_mode = hw_spacing_mode in nonprop_modes

    fn = getattr(layout_mod, "compute_quirky_note_positions", None)
    beat_xs: Optional[List[float]] = None
    if fn is not None and x_end > x_start + 2.0:
        try:
            durs = [max(0.125, unique_beats[i + 1] - unique_beats[i]) for i in range(len(unique_beats) - 1)]
            durs.append(durs[-1] if durs else 1.0)
            counts_by_k: Dict[int, int] = {}
            for ev in events:
                if not (isinstance(ev, NoteEvent) and ev.is_grace):
                    k_ev = int(round(ev.beat_offset * 96.0))
                    counts_by_k[k_ev] = counts_by_k.get(k_ev, 0) + 1
            ev_counts = [counts_by_k.get(k_b, 1) for k_b in beat_keys]
            call_style = style if not is_tablet_sp else dict(style, hw_spacing_mode="duration")
            try:
                xs = fn(
                    beat_offsets=unique_beats,
                    bar_x0=x_start,
                    bar_x1=x_end,
                    sp=sp,
                    style=call_style,
                    rng=np_rng,
                    durations=durs,
                    event_counts=ev_counts,
                )
            except TypeError:
                xs = fn(
                    beat_offsets=unique_beats,
                    bar_x0=x_start,
                    bar_x1=x_end,
                    sp=sp,
                    style=call_style,
                    rng=np_rng,
                    durations=durs,
                )
            if xs is not None and len(xs) == len(unique_beats):
                beat_xs = [float(x) for x in xs]
        except Exception:
            beat_xs = None

    if beat_xs is None and is_nonprop_mode:
        # Fallback for mock layout_mod without compute_quirky_note_positions
        pad_l = min(sp * 0.8, (x_end - x_start) * 0.06)
        pad_r = min(sp * 0.3, (x_end - x_start) * 0.05) if hw_spacing_mode == "measure_cramped_elastic" else min(sp * 0.8, (x_end - x_start) * 0.06)
        usable = max(8.0, (x_end - x_start) - pad_l - pad_r)
        m_u = len(unique_beats)
        if m_u == 1:
            beat_xs = [x_start + pad_l + 0.25 * usable]
        else:
            counts_by_k = {}
            for ev in events:
                if not (isinstance(ev, NoteEvent) and ev.is_grace):
                    k_ev = int(round(ev.beat_offset * 96.0))
                    counts_by_k[k_ev] = counts_by_k.get(k_ev, 0) + 1
            dens_c = 0.35 if hw_spacing_mode == "density_driven" else 0.15
            sigma_col = 0.30 if hw_spacing_mode == "density_driven" else float(np_rng.uniform(0.28, 0.48))
            weights = np.array(
                [
                    (1.0 + dens_c * min(3, counts_by_k.get(beat_keys[idx_u], 1)))
                    * float(np.clip(np.exp(np_rng.normal(0.0, sigma_col)), 0.30, 3.20))
                    for idx_u in range(m_u - 1)
                ],
                dtype=np.float64,
            )
            cum = np.concatenate(([0.0], np.cumsum(weights)))
            cum /= max(float(cum[-1]), 1e-6)
            beat_xs = [float(x_start + pad_l + c * usable) for c in cum]

    if beat_xs is None:
        pad_l = (x_end - x_start) * 0.08
        pad_r = (x_end - x_start) * 0.08
        usable = max(8.0, (x_end - x_start) - pad_l - pad_r)
        b_min = unique_beats[0]
        b_span = max(unique_beats[-1] - b_min, 1e-3)
        beat_xs = [
            x_start + pad_l + ((b - b_min) / b_span if len(unique_beats) > 1 else 0.25) * usable
            for b in unique_beats
        ]

    # G2 [P0-Renderer CI]: enforce strict monotonic beat_xs & min_onset_gap >= 0.90 * sp when room permits
    if len(beat_xs) >= 2:
        x_lo_b = x_start + sp * 0.35
        x_hi_b = max(x_lo_b + 1.0, x_end - sp * 0.30)
        min_gap_px = 0.90 * sp
        avail_span = x_hi_b - x_lo_b
        eff_gap = min_gap_px if (len(beat_xs) - 1) * min_gap_px <= avail_span else max(1e-3, avail_span / float(len(beat_xs) - 1))
        beat_xs[0] = float(np.clip(beat_xs[0], x_lo_b, x_hi_b))
        for i_b in range(1, len(beat_xs)):
            if beat_xs[i_b] < beat_xs[i_b - 1] + eff_gap:
                beat_xs[i_b] = beat_xs[i_b - 1] + eff_gap
        if beat_xs[-1] > x_hi_b:
            overflow = beat_xs[-1] - x_hi_b
            beat_xs = [x - overflow for x in beat_xs]
            if beat_xs[0] < x_lo_b:
                # Re-spread linearly inside [x_lo_b, x_hi_b] with strict monotonicity
                beat_xs = [
                    float(x_lo_b + (i_b / float(len(beat_xs) - 1)) * avail_span)
                    for i_b in range(len(beat_xs))
                ]

    key_to_x = {k: x for k, x in zip(beat_keys, beat_xs)}

    def beat_to_x(b: float) -> float:
        k = int(round(b * 96.0))
        if k in key_to_x:
            return key_to_x[k]
        if len(unique_beats) == 1:
            return beat_xs[0]
        if b <= unique_beats[0]:
            return beat_xs[0]
        if b >= unique_beats[-1]:
            return min(x_end - sp * 0.3, beat_xs[-1] + sp * 0.8)
        # Piecewise linear interpolation
        for i in range(len(unique_beats) - 1):
            if unique_beats[i] <= b <= unique_beats[i + 1]:
                t = (b - unique_beats[i]) / max(1e-6, unique_beats[i + 1] - unique_beats[i])
                return beat_xs[i] + t * (beat_xs[i + 1] - beat_xs[i])
        return beat_xs[-1]

    # Count consecutive grace notes preceding each beat so they space out cleanly
    grace_run_total: Dict[int, int] = {}
    grace_run_pos: Dict[int, int] = {}
    i = 0
    while i < n:
        ev = events[i]
        if isinstance(ev, NoteEvent) and ev.is_grace:
            j = i
            while j < n and isinstance(events[j], NoteEvent) and events[j].is_grace:
                j += 1
            count = j - i
            for k in range(i, j):
                grace_run_total[k] = count
                grace_run_pos[k] = k - i
            i = j
        else:
            i += 1

    ev_xs: List[float] = []
    voices_set = {getattr(ev, "voice", 1) for ev in events}
    cv_slop = float(np.clip(styles.resolve_ductus_param(style, "cross_voice_x_slop_sp", 0.0), 0.0, 0.42)) if len(voices_set) >= 2 else 0.0
    x_lo_ev = x_start + sp * 0.4
    x_hi_ev = max(x_lo_ev + 1.0, x_end - sp * 0.3)
    min_onset_gap_px = 0.90 * sp
    voice_indices: Dict[int, List[int]] = {}
    for idx, ev in enumerate(events):
        base_x = beat_to_x(ev.beat_offset)
        if isinstance(ev, NoteEvent) and ev.is_grace:
            tot = grace_run_total.get(idx, 1)
            pos = grace_run_pos.get(idx, 0)
            gx = base_x - sp * (1.05 * (tot - pos))
            ev_xs.append(max(x_lo_ev, gx))
        else:
            nudge = getattr(ev, "x_nudge_sp", 0.0) * sp
            v = int(getattr(ev, "voice", 1))
            slop = float(np.clip(np_rng.normal(0.0, cv_slop * sp), -0.42 * sp, 0.42 * sp)) if (cv_slop > 0.0 and v > 1) else 0.0
            cand = min(x_hi_ev, max(x_lo_ev, base_x + nudge + slop))
            voice_indices.setdefault(v, []).append(idx)
            ev_xs.append(cand)

    # G2 [P0-Renderer CI]: enforce per-voice min_onset_gap >= 0.90 * sp and strict 0 onset inversions
    for _v, idxs in voice_indices.items():
        if len(idxs) < 2:
            continue
        avail = max(1e-3, x_hi_ev - x_lo_ev)
        eff_gap = min_onset_gap_px if (len(idxs) - 1) * min_onset_gap_px <= avail else (avail / float(len(idxs) - 1))
        for k_i in range(1, len(idxs)):
            prev_i = idxs[k_i - 1]
            cur_i = idxs[k_i]
            if ev_xs[cur_i] < ev_xs[prev_i] + eff_gap:
                ev_xs[cur_i] = ev_xs[prev_i] + eff_gap
        if ev_xs[idxs[-1]] > x_hi_ev:
            overflow = ev_xs[idxs[-1]] - x_hi_ev
            for k_i in idxs:
                ev_xs[k_i] -= overflow
            if ev_xs[idxs[0]] < x_lo_ev:
                for pos_i, k_i in enumerate(idxs):
                    ev_xs[k_i] = float(x_lo_ev + (pos_i / float(len(idxs) - 1)) * avail)

    return ev_xs, beat_to_x


def _resolve_cross_voice_collisions(
    events: Sequence[ScoreEvent],
    ev_xs: Sequence[float],
    sp: float,
    seed: int,
    sys_idx: int,
    m_idx: int,
    s_idx: int,
    x_lo: float,
    x_hi: float,
) -> List[float]:
    """Resolve simultaneous cross-voice unisons, 2nds, and voice crossings deterministically.

    - Single-voice measures (or beats with <= 1 voice) return ``list(ev_xs)`` unchanged
      without touching any RNG, preserving bit-identical single-voice rendering.
    - Shared pitch step (|step1 - step2| == 0):
      * Merges homogeneous compatible filled/half heads (quarter/eighth/16th + matching dot parity)
        onto the exact same anchor x so they never partial-smear.
      * Offsets heterogeneous unisons (half+quarter, whole+stemmed, dotted+undotted, whole+whole)
        by >= 1.05 * sp (60/40 Gould-standard vs slight-handwritten within M9/E4).
    - Cross-voice 2nds (|step1 - step2| == 1) or inverted voice crossings (v1_min <= v2_max):
      * Applies deterministic horizontal offset 1.05-1.15 * sp so neither notehead occludes.
    """
    out = list(ev_xs)
    if len(events) < 2 or len(out) != len(events):
        return out

    beat_groups: Dict[int, List[int]] = {}
    for idx, ev in enumerate(events):
        if not isinstance(ev, NoteEvent) or ev.is_grace or not getattr(ev, "staff_steps", None):
            continue
        bk = int(round(float(getattr(ev, "beat_offset", 0.0)) * 96.0))
        beat_groups.setdefault(bk, []).append(idx)

    multi_voice_bks = [
        bk
        for bk, idxs in beat_groups.items()
        if len(idxs) >= 2 and len({int(getattr(events[i], "voice", 1) or 1) for i in idxs}) >= 2
    ]
    if not multi_voice_bks:
        return out

    cv_rng = np.random.default_rng(
        [int(seed) & 0xFFFFFFFF, int(sys_idx), int(m_idx), int(s_idx), 0x43564F49]
    )
    filled_stemmed = {"quarter", "eighth", "16th", "32nd", "64th", "128th", "filled"}
    modified_voices: set[int] = set()

    def _is_merge_compatible(e1: NoteEvent, e2: NoteEvent) -> bool:
        d1 = str(e1.duration_kind).strip().lower()
        d2 = str(e2.duration_kind).strip().lower()
        if d1 not in filled_stemmed or d2 not in filled_stemmed:
            return False
        if int(getattr(e1, "dots", 0) or 0) != int(getattr(e2, "dots", 0) or 0):
            return False
        nh1 = tuple(str(x or "").strip().lower() for x in (getattr(e1, "noteheads", ()) or ()))
        nh2 = tuple(str(x or "").strip().lower() for x in (getattr(e2, "noteheads", ()) or ()))
        if any(x not in ("", "normal") for x in nh1) or any(x not in ("", "normal") for x in nh2):
            return False
        return True

    for bk in sorted(multi_voice_bks):
        grp = sorted(
            beat_groups[bk],
            key=lambda i: (int(getattr(events[i], "voice", 1) or 1), i),
        )
        i_anchor = grp[0]
        ev_a = events[i_anchor]
        assert isinstance(ev_a, NoteEvent)
        steps_a = list(ev_a.staff_steps)
        set_a = set(steps_a)
        v_a_min, v_a_max = min(steps_a), max(steps_a)
        dur_a = str(ev_a.duration_kind).strip().lower()

        placed: List[Tuple[int, float]] = [(i_anchor, float(out[i_anchor]))]

        for i_b in grp[1:]:
            ev_b = events[i_b]
            assert isinstance(ev_b, NoteEvent)
            if int(getattr(ev_b, "voice", 1) or 1) == int(getattr(ev_a, "voice", 1) or 1):
                continue
            steps_b = list(ev_b.staff_steps)
            set_b = set(steps_b)
            v_b_min, v_b_max = min(steps_b), max(steps_b)
            dur_b = str(ev_b.duration_kind).strip().lower()

            shared = set_a & set_b
            non_shared_second = any(
                abs(sa - sb) == 1 for sa in steps_a for sb in steps_b if sa != sb
            )
            has_second = any(abs(sa - sb) == 1 for sa in steps_a for sb in steps_b)
            has_crossing = v_a_min <= v_b_max

            if shared and not non_shared_second and _is_merge_compatible(ev_a, ev_b):
                # Homogeneous compatible unison: align exactly onto anchor x (no random slop smear)
                out[i_b] = float(out[i_anchor])
                modified_voices.add(int(getattr(ev_b, "voice", 1) or 1))
                placed.append((i_b, float(out[i_b])))
            elif shared:
                # Heterogeneous unison (half+quarter, whole+stemmed, dotted+undotted, whole+whole)
                is_gould = float(cv_rng.random()) < 0.60
                base_gap = 1.05 * sp if is_gould else float(cv_rng.uniform(1.06, 1.16)) * sp
                whole_set = {"whole", "breve", "semibreve", "1", "double-whole", "double_whole"}
                # Gould places whole note on the right of a stemmed note
                whole_a = dur_a in whole_set
                whole_b = dur_b in whole_set
                put_a_right = (whole_a and not whole_b) and is_gould
                if put_a_right:
                    x_left = float(out[i_anchor])
                    dot_pad = 0.08 * sp if int(getattr(ev_b, "dots", 0) or 0) > 0 else 0.0
                    out[i_b] = x_left
                    out[i_anchor] = x_left + base_gap + dot_pad
                    modified_voices.add(int(getattr(ev_a, "voice", 1) or 1))
                    modified_voices.add(int(getattr(ev_b, "voice", 1) or 1))
                    placed[0] = (i_anchor, float(out[i_anchor]))
                    placed.append((i_b, float(out[i_b])))
                else:
                    dot_pad = 0.08 * sp if int(getattr(ev_a, "dots", 0) or 0) > 0 else 0.0
                    cand_x = max(x_px for _, x_px in placed) + base_gap + dot_pad
                    out[i_b] = cand_x
                    modified_voices.add(int(getattr(ev_b, "voice", 1) or 1))
                    placed.append((i_b, cand_x))
            elif has_second or has_crossing:
                # Cross-voice 2nd or inverted voice crossing
                gap = float(cv_rng.uniform(1.05, 1.15)) * sp
                cand_x = max(x_px for _, x_px in placed) + gap
                out[i_b] = cand_x
                modified_voices.add(int(getattr(ev_b, "voice", 1) or 1))
                placed.append((i_b, cand_x))

    # Preserve per-voice monotonic order and min_onset_gap >= 0.90 * sp on modified voices
    if modified_voices:
        min_gap_px = 0.90 * sp
        avail = max(1e-3, float(x_hi) - float(x_lo))
        for v_mod in sorted(modified_voices):
            idxs_v = [
                i
                for i, ev in enumerate(events)
                if isinstance(ev, NoteEvent)
                and not ev.is_grace
                and int(getattr(ev, "voice", 1) or 1) == v_mod
            ]
            if len(idxs_v) < 2:
                if len(idxs_v) == 1:
                    out[idxs_v[0]] = float(np.clip(out[idxs_v[0]], x_lo, x_hi))
                continue
            eff_gap = min_gap_px if (len(idxs_v) - 1) * min_gap_px <= avail else (avail / float(len(idxs_v) - 1))
            for k_i in range(1, len(idxs_v)):
                p_i, c_i = idxs_v[k_i - 1], idxs_v[k_i]
                if out[c_i] < out[p_i] + eff_gap:
                    out[c_i] = out[p_i] + eff_gap
            if out[idxs_v[-1]] > x_hi:
                ov = out[idxs_v[-1]] - x_hi
                for k_i in idxs_v:
                    out[k_i] -= ov
                if out[idxs_v[0]] < x_lo:
                    for pos_i, k_i in enumerate(idxs_v):
                        out[k_i] = float(x_lo + (pos_i / float(len(idxs_v) - 1)) * avail)

    return out


# ---------------------------------------------------------------------------
# Local Calligraphic Primitives
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cubic_basis(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    return mt ** 3, 3.0 * (mt ** 2) * t, 3.0 * mt * (t ** 2), t ** 3


@lru_cache(maxsize=64)
def _quad_basis(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    return mt ** 2, 2.0 * mt * t, t ** 2


def _eval_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int = 20) -> np.ndarray:
    b0, b1, b2, b3 = _cubic_basis(n)
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _eval_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n: int = 14) -> np.ndarray:
    b0, b1, b2 = _quad_basis(n)
    return b0 * p0 + b1 * p1 + b2 * p2


def _draw_ledger_lines(
    canvas: Any,
    stroke_mod: Any,
    x: float,
    y_center: float,
    sp: float,
    steps: List[int],
    ink_rgb: Any,
    style: Dict[str, Any],
    rng: Any,
    glyph_mod: Any = None,
    skip_ledger_steps: Optional[set[int]] = None,
    n_staff_lines: int = 5,
) -> None:
    if not steps:
        return
    center_step = _staff_center_step(n_staff_lines)
    if center_step == 4 and not skip_ledger_steps and glyph_mod is not None and hasattr(glyph_mod, "draw_ledger_lines"):
        np_r = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(int(rng.randrange(0, 2**31)))
        glyph_mod.draw_ledger_lines(
            canvas=canvas,
            x=x,
            y_center=y_center,
            sp=sp,
            steps=steps,
            color_rgb=ink_rgb,
            style=style,
            rng=np_r,
        )
        return
    min_s = min(steps)
    max_s = max(steps)
    ledger_steps: List[int] = []
    if min_s <= -2:
        ledger_steps.extend(range(-2, min_s - 1, -2))
    if max_s >= 10:
        ledger_steps.extend(range(10, max_s + 1, 2))
    if skip_ledger_steps:
        ledger_steps = [ls for ls in ledger_steps if ls not in skip_ledger_steps]
    if not ledger_steps:
        return

    if glyph_mod is not None and hasattr(glyph_mod, "draw_ledger_line"):
        np_r = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(int(rng.randrange(0, 2**31)))
        for ls in ledger_steps:
            ly = y_center - (ls - center_step) * (sp * 0.5)
            glyph_mod.draw_ledger_line(canvas, x, ly, sp, ink_rgb, style, np_r)
        return

    half_w = sp * 0.95
    draw_poly = getattr(stroke_mod, "draw_calligraphic_polyline", None)
    if draw_poly is None:
        return

    ledger_w_scale = float(np.clip(style.get("ledger_weight_scale", 1.0) or 1.0, 0.45, 2.60))
    w_px = max(0.55, sp * 0.09 * float(style.get("stroke_scale", 1.0)) * ledger_w_scale)
    for ls in ledger_steps:
        ly = y_center - (ls - center_step) * (sp * 0.5)
        pts = np.asarray(
            [
                [x - half_w, ly + rng.uniform(-0.5, 0.5)],
                [x, ly + rng.uniform(-0.4, 0.4)],
                [x + half_w, ly + rng.uniform(-0.5, 0.5)],
            ],
            dtype=np.float32,
        )
        draw_poly(
            canvas=canvas,
            pts=pts,
            color_rgb=ink_rgb,
            base_width=w_px,
            style=style,
            kind="ledger",
        )


def _draw_slur_or_tie(
    canvas: Any,
    stroke_mod: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    arch_dir: int,  # -1 = arch upward (above), +1 = arch downward (below)
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    is_tie: bool = False,
) -> None:
    """Draw a tapered calligraphic hand-drawn slur or tie Bezier arc (10 archetypes)."""
    expressive_glyphs.draw_slur_variant(
        canvas, x0, y0, x1, y1, arch_dir, sp, ink_rgb, style, np_rng, is_tie=is_tie
    )


def _draw_double_or_courtesy_accidental(
    canvas: Any,
    stroke_mod: Any,
    glyph_mod: Any,
    acc: str,
    cx: float,
    cy: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    courtesy: bool = False,
) -> bool:
    """Draw sharp/flat/natural/double_sharp/double_flat with optional courtesy parens/brackets.

    Returns True if courtesy parentheses/brackets were drawn.
    """
    glyph_mod.draw_accidental(canvas, acc, cx, cy, sp, ink_rgb, style, np_rng)
    court_prob = float(np.clip(style.get("courtesy_accidental_prob", 0.0) or 0.0, 0.0, 1.0))
    draw_court = bool(courtesy)
    bracket_arch: Optional[str] = None
    if not draw_court and court_prob > 0.0 and float(np_rng.random()) < court_prob:
        draw_court = True
    if draw_court:
        if court_prob > 0.0:
            # Mix curved parentheses '(♯)' and square editorial brackets '[♮]'
            bracket_arch = (
                "square_editorial_brackets"
                if float(np_rng.random()) < 0.42
                else str(
                    ("classic_thin_parens", "tall_narrow_parens", "wide_heavy_parens")[
                        int(np_rng.integers(0, 3))
                    ]
                )
            )
        expressive_glyphs.draw_courtesy_brackets_variant(
            canvas,
            cx,
            cy,
            sp,
            acc in ("double_flat", "three_quarters_flat", "three_quarters_sharp"),
            ink_rgb,
            style,
            np_rng,
            archetype=bracket_arch,
        )
        return True
    return False


def _draw_clef_with_octave(
    canvas: Any,
    glyph_mod: Any,
    clef_name: str,
    cx: float,
    cy: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Draw clef plus small hand-drawn '8' below (8vb) or above (8va) when applicable."""
    glyph_mod.draw_clef(
        canvas=canvas,
        clef_name=clef_name,
        cx=cx,
        cy=cy,
        sp=sp,
        color_rgb=ink_rgb,
        style=style,
        rng=np_rng,
    )


def _draw_articulation(
    canvas: Any,
    stroke_mod: Any,
    art: str,
    cx: float,
    cy: float,
    above: bool,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Draw staccato, accent, tenuto, fermata, trill, staccatissimo, or marcato (8 archetypes)."""
    expressive_glyphs.draw_articulation_variant(
        canvas,
        art,
        cx,
        cy,
        above,
        sp,
        ink_rgb,
        style,
        np_rng,
        tremolo_archetype=style.get("tremolo_archetype"),
        bowing_archetype=style.get("bowing_archetype"),
        trill_symbol_style=style.get("trill_symbol_style"),
        staccato_style=style.get("staccato_style"),
        marcato_upright_below_prob=style.get("marcato_upright_below_prob"),
        marcato_aspect=style.get("marcato_aspect"),
        mordent_style=style.get("mordent_style"),
        turn_style=style.get("turn_style"),
    )


def _compute_tuplet_bracket_geometry(
    t_items: Sequence[Tuple[Any, ...]],
    sp: float,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float, bool]:
    """Compute tuplet bracket endpoints ``(tx0, ty0, tx1, ty1, above)``.

    Supports:
    - Notehead-side placement (flips ``above`` on ~28% of tuplets while clearing noteheads).
    - Sloped brackets following first/last tuplet endpoints (clamped to ``|slope| <= 0.35``)
      on ~55% of beamed tuplets, shifted cleanly clear of all intermediate notes/stems.
    """
    tx0 = float(t_items[0][0]) - sp * 0.35
    tx1 = float(t_items[-1][0]) + sp * 0.35
    sdir_avg = sum(int(it[4]) for it in t_items)
    above = sdir_avg >= 0
    if float(rng.random()) < 0.28:
        above = not above

    is_beamed = sum(1 for it in t_items if len(it) > 6 and bool(it[6])) >= 2
    dx = tx1 - tx0
    if is_beamed and dx > sp * 0.5 and float(rng.random()) < 0.55:
        if above:
            raw_y0 = float(t_items[0][1]) - sp * 0.35
            raw_y1 = float(t_items[-1][1]) - sp * 0.35
        else:
            raw_y0 = float(t_items[0][2]) + sp * 0.35
            raw_y1 = float(t_items[-1][2]) + sp * 0.35
        slope = float(np.clip((raw_y1 - raw_y0) / max(1e-3, dx), -0.35, 0.35))
        y_mid_t = 0.5 * (raw_y0 + raw_y1)
        ty0 = y_mid_t - 0.5 * slope * dx
        ty1 = y_mid_t + 0.5 * slope * dx
        # Shift clear of all intermediate noteheads/stems while preserving exact clamped slope.
        if above:
            shift = 0.0
            for it in t_items:
                u = float(np.clip((float(it[0]) - tx0) / max(1e-3, dx), 0.0, 1.0))
                y_line = ty0 + u * (ty1 - ty0)
                req_y = float(it[1]) - sp * 0.35
                if y_line > req_y:
                    shift = max(shift, y_line - req_y)
            ty0 -= shift
            ty1 -= shift
        else:
            shift = 0.0
            for it in t_items:
                u = float(np.clip((float(it[0]) - tx0) / max(1e-3, dx), 0.0, 1.0))
                y_line = ty0 + u * (ty1 - ty0)
                req_y = float(it[2]) + sp * 0.35
                if y_line < req_y:
                    shift = max(shift, req_y - y_line)
            ty0 += shift
            ty1 += shift
    else:
        if above:
            ty0 = ty1 = min(float(it[1]) for it in t_items) - sp * 0.35
        else:
            ty0 = ty1 = max(float(it[2]) for it in t_items) + sp * 0.35

    return tx0, ty0, tx1, ty1, above


def _draw_tuplet_bracket(
    canvas: Any,
    stroke_mod: Any,
    glyph_mod: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    num: int,
    above: bool,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    normal_num: Optional[int] = None,
    is_beamed: bool = False,
) -> None:
    """Draw a hand-drawn tuplet bracket with centered handwritten numeral (6 archetypes)."""
    expressive_glyphs.draw_tuplet_variant(
        canvas, x0, y0, x1, y1, num, above, sp, ink_rgb, style, np_rng,
        normal_num=normal_num, is_beamed=is_beamed,
    )


def _draw_hairpin(
    canvas: Any,
    stroke_mod: Any,
    kind: str,  # 'crescendo' (<) or 'diminuendo' (>)
    x0: float,
    x1: float,
    yc: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: Optional[np.random.Generator] = None,
    niente: bool = False,
) -> None:
    """Draw a hand-drawn crescendo (<) or diminuendo (>) hairpin wedge (8 archetypes)."""
    rng_eff = np_rng if np_rng is not None else getattr(canvas, "rng", np.random.default_rng(0))
    expressive_glyphs.draw_hairpin_variant(
        canvas,
        kind,
        x0,
        x1,
        yc,
        sp,
        ink_rgb,
        style,
        rng_eff,
        niente=bool(niente),
        hairpin_arm_len_asym_sp=style.get("hairpin_arm_len_asym_sp"),
    )


def _draw_multi_bar_rest(
    canvas: Any,
    stroke_mod: Any,
    glyph_mod: Any,
    x0: float,
    x1: float,
    yc: float,
    count: int,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Draw a multi-measure rest bar with end serifs and centered count numeral (7 archetypes)."""
    ts_arch = style.get("timesig_archetype") or expressive_glyphs.resolve_expressive_archetype(
        style, "timesig_archetype"
    )
    expressive_glyphs.draw_multibar_rest_variant(
        canvas,
        x0,
        x1,
        yc,
        count,
        sp,
        ink_rgb,
        style,
        np_rng,
        multibar_numeral_frame=style.get("multibar_numeral_frame"),
        timesig_archetype=ts_arch,
    )


def _draw_volta_bracket(
    canvas: Any,
    stroke_mod: Any,
    x0: float,
    x1: float,
    y_top: float,
    label: str,
    draw_left_hook: bool,
    draw_right_hook: bool,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
    hook_height_sp: Optional[float] = None,
    label_size_scale: float = 1.0,
    volta_hook_style: Optional[str] = None,
) -> None:
    """Draw a volta repeat bracket ('1.', '2.') above the top staff (5 archetypes)."""
    expressive_glyphs.draw_volta_variant(
        canvas, x0, x1, y_top, label, draw_left_hook, draw_right_hook, sp, ink_rgb, style, np_rng,
        text_fn=lambda s, tx, ty, sz: _draw_handwritten_text(
            canvas, stroke_mod, s, tx, ty, sz, ink_rgb, style, np_rng,
            sp=sp,
            prose_boxes=prose_boxes,
            prose_class="volta_label",
            sys_idx=sys_idx,
            measure_idx=measure_idx,
            part_index=part_index,
        ),
        hook_height_sp=hook_height_sp,
        label_size_scale=label_size_scale,
        volta_hook_style=volta_hook_style,
    )


# Compact vector stroke glyphs (normalized x in [0, 0.7], y in [-0.95, 0.4], baseline at 0)
_STROKE_FONT: Dict[str, List[List[Tuple[float, float]]]] = {
    "A": [[(0.06, 0.02), (0.30, -0.92), (0.56, 0.02)], [(0.14, -0.36), (0.48, -0.36)]],
    "B": [[(0.10, -0.92), (0.08, 0.02)], [(0.10, -0.92), (0.44, -0.88), (0.48, -0.60), (0.10, -0.46), (0.48, -0.36), (0.50, -0.06), (0.08, 0.02)]],
    "C": [[(0.54, -0.78), (0.38, -0.94), (0.16, -0.86), (0.06, -0.48), (0.16, -0.08), (0.38, 0.02), (0.56, -0.10)]],
    "D": [[(0.10, -0.92), (0.08, 0.02)], [(0.10, -0.92), (0.38, -0.88), (0.54, -0.66), (0.54, -0.26), (0.38, -0.02), (0.08, 0.02)]],
    "E": [[(0.10, -0.92), (0.08, 0.02)], [(0.10, -0.92), (0.52, -0.92)], [(0.10, -0.48), (0.44, -0.48)], [(0.08, 0.02), (0.52, 0.02)]],
    "F": [[(0.10, -0.92), (0.08, 0.02)], [(0.10, -0.92), (0.52, -0.92)], [(0.10, -0.48), (0.44, -0.48)]],
    "G": [
        [(0.54, -0.78), (0.36, -0.94), (0.14, -0.84), (0.06, -0.46), (0.16, -0.06), (0.38, 0.02), (0.54, -0.12), (0.54, -0.44)],
        [(0.24, -0.44), (0.58, -0.44)],
        [(0.54, -0.44), (0.54, 0.04)],
    ],
    "H": [[(0.10, -0.92), (0.08, 0.02)], [(0.52, -0.92), (0.50, 0.02)], [(0.09, -0.48), (0.51, -0.48)]],
    "I": [[(0.30, -0.92), (0.28, 0.02)], [(0.14, -0.92), (0.46, -0.92)], [(0.12, 0.02), (0.46, 0.02)]],
    "J": [[(0.46, -0.92), (0.44, -0.16), (0.34, 0.00), (0.18, 0.02), (0.08, -0.14)]],
    "K": [[(0.10, -0.92), (0.08, 0.02)], [(0.52, -0.92), (0.10, -0.44), (0.54, 0.02)]],
    "L": [[(0.12, -0.92), (0.10, 0.02), (0.52, 0.00)]],
    "M": [[(0.06, 0.02), (0.08, -0.92), (0.32, -0.36), (0.56, -0.92), (0.58, 0.02)]],
    "N": [[(0.08, 0.02), (0.10, -0.92), (0.52, 0.02), (0.54, -0.92)]],
    "O": [[(0.30, -0.94), (0.12, -0.82), (0.06, -0.46), (0.14, -0.08), (0.30, 0.02), (0.48, -0.08), (0.54, -0.46), (0.48, -0.82), (0.30, -0.94)]],
    "P": [[(0.10, -0.92), (0.08, 0.02)], [(0.10, -0.92), (0.42, -0.88), (0.50, -0.70), (0.44, -0.50), (0.10, -0.46)]],
    "Q": [[(0.30, -0.94), (0.12, -0.82), (0.06, -0.46), (0.14, -0.08), (0.30, 0.02), (0.48, -0.08), (0.54, -0.46), (0.48, -0.82), (0.30, -0.94)], [(0.34, -0.22), (0.58, 0.08)]],
    "R": [[(0.10, -0.92), (0.08, 0.02)], [(0.10, -0.92), (0.42, -0.88), (0.50, -0.70), (0.44, -0.50), (0.10, -0.46), (0.54, 0.02)]],
    "S": [[(0.50, -0.82), (0.34, -0.94), (0.14, -0.84), (0.12, -0.62), (0.48, -0.32), (0.46, -0.08), (0.28, 0.02), (0.08, -0.08)]],
    "T": [[(0.06, -0.92), (0.54, -0.92)], [(0.30, -0.92), (0.28, 0.02)]],
    "U": [[(0.08, -0.92), (0.10, -0.20), (0.20, -0.02), (0.38, 0.00), (0.50, -0.18), (0.52, -0.92)]],
    "V": [[(0.06, -0.92), (0.30, 0.02), (0.54, -0.92)]],
    "W": [[(0.04, -0.92), (0.18, 0.02), (0.34, -0.52), (0.48, 0.02), (0.62, -0.92)]],
    "X": [[(0.08, -0.92), (0.52, 0.02)], [(0.52, -0.92), (0.08, 0.02)]],
    "Y": [[(0.08, -0.92), (0.30, -0.44), (0.52, -0.92)], [(0.30, -0.44), (0.28, 0.02)]],
    "Z": [[(0.08, -0.92), (0.52, -0.92), (0.08, 0.02), (0.54, 0.02)]],
    "a": [[(0.50, -0.30), (0.20, -0.38), (0.05, -0.15), (0.20, 0.02), (0.50, -0.15)], [(0.52, -0.35), (0.50, 0.02)]],
    "b": [[(0.10, -0.78), (0.08, 0.02)], [(0.09, -0.28), (0.42, -0.36), (0.52, -0.14), (0.36, 0.02), (0.08, -0.02)]],
    "c": [[(0.50, -0.30), (0.22, -0.38), (0.06, -0.16), (0.22, 0.02), (0.52, -0.04)]],
    "d": [[(0.50, -0.78), (0.48, 0.02)], [(0.49, -0.30), (0.18, -0.36), (0.06, -0.14), (0.22, 0.02), (0.48, -0.04)]],
    "e": [[(0.08, -0.18), (0.50, -0.22), (0.42, -0.38), (0.14, -0.34), (0.08, -0.12), (0.26, 0.02), (0.52, -0.04)]],
    "f": [[(0.52, -0.74), (0.32, -0.82), (0.24, -0.58), (0.18, 0.24)], [(0.05, -0.34), (0.46, -0.36)]],
    "g": [[(0.50, -0.32), (0.20, -0.38), (0.06, -0.16), (0.22, 0.00), (0.48, -0.18)], [(0.50, -0.34), (0.46, 0.24), (0.24, 0.36), (0.06, 0.26)]],
    "h": [[(0.10, -0.78), (0.08, 0.02)], [(0.09, -0.22), (0.34, -0.38), (0.50, -0.24), (0.50, 0.02)]],
    "i": [[(0.24, -0.36), (0.22, 0.02)], [(0.25, -0.56), (0.27, -0.54)]],
    "j": [[(0.32, -0.36), (0.28, 0.24), (0.10, 0.34)], [(0.34, -0.56), (0.36, -0.54)]],
    "k": [[(0.10, -0.78), (0.08, 0.02)], [(0.48, -0.38), (0.10, -0.14), (0.50, 0.02)]],
    "l": [[(0.24, -0.78), (0.22, 0.00), (0.34, 0.02)]],
    "m": [[(0.04, -0.36), (0.04, 0.02)], [(0.04, -0.24), (0.22, -0.38), (0.34, -0.24), (0.34, 0.02)], [(0.34, -0.24), (0.52, -0.38), (0.64, -0.24), (0.64, 0.02)]],
    "n": [[(0.08, -0.36), (0.08, 0.02)], [(0.08, -0.24), (0.32, -0.38), (0.50, -0.24), (0.50, 0.02)]],
    "o": [[(0.28, -0.38), (0.06, -0.22), (0.12, 0.00), (0.36, 0.02), (0.52, -0.18), (0.28, -0.38)]],
    "p": [[(0.12, -0.36), (0.06, 0.36)], [(0.12, -0.30), (0.44, -0.38), (0.54, -0.16), (0.36, 0.02), (0.10, -0.02)]],
    "q": [[(0.48, -0.34), (0.44, 0.36)], [(0.48, -0.30), (0.18, -0.38), (0.06, -0.16), (0.22, 0.02), (0.46, -0.04)]],
    "r": [[(0.10, -0.36), (0.08, 0.02)], [(0.10, -0.22), (0.30, -0.38), (0.46, -0.32)]],
    "s": [[(0.48, -0.32), (0.22, -0.38), (0.10, -0.24), (0.44, -0.12), (0.42, 0.02), (0.10, 0.00)]],
    "t": [[(0.26, -0.68), (0.24, -0.04), (0.42, 0.02)], [(0.06, -0.38), (0.48, -0.40)]],
    "u": [[(0.08, -0.36), (0.08, -0.06), (0.26, 0.02), (0.48, -0.10)], [(0.50, -0.36), (0.48, 0.02)]],
    "v": [[(0.06, -0.36), (0.28, 0.02), (0.52, -0.36)]],
    "w": [[(0.04, -0.36), (0.18, 0.02), (0.34, -0.24), (0.50, 0.02), (0.64, -0.36)]],
    "x": [[(0.08, -0.36), (0.48, 0.02)], [(0.48, -0.36), (0.08, 0.02)]],
    "y": [[(0.08, -0.36), (0.28, -0.02)], [(0.50, -0.36), (0.26, 0.04), (0.10, 0.34)]],
    "z": [[(0.08, -0.36), (0.50, -0.36), (0.08, 0.02), (0.52, 0.02)]],
    "0": [[(0.28, -0.72), (0.08, -0.36), (0.28, 0.02), (0.48, -0.36), (0.28, -0.72)]],
    "1": [[(0.14, -0.54), (0.30, -0.72), (0.28, 0.02)]],
    "2": [[(0.10, -0.56), (0.30, -0.72), (0.48, -0.54), (0.08, 0.02), (0.52, 0.02)]],
    "3": [[(0.10, -0.64), (0.46, -0.68), (0.26, -0.36), (0.48, -0.14), (0.10, 0.00)]],
    "4": [[(0.42, -0.72), (0.08, -0.24), (0.54, -0.24)], [(0.42, -0.72), (0.40, 0.02)]],
    "5": [[(0.48, -0.70), (0.14, -0.70), (0.12, -0.38), (0.46, -0.32), (0.42, -0.04), (0.10, 0.00)]],
    "6": [[(0.44, -0.70), (0.14, -0.44), (0.10, -0.06), (0.36, 0.02), (0.48, -0.22), (0.14, -0.28)]],
    "7": [[(0.08, -0.70), (0.52, -0.70), (0.20, 0.02)]],
    "8": [[(0.28, -0.72), (0.10, -0.52), (0.46, -0.18), (0.28, 0.02), (0.10, -0.18), (0.46, -0.52), (0.28, -0.72)]],
    "9": [[(0.46, -0.48), (0.24, -0.72), (0.10, -0.48), (0.46, -0.42), (0.34, 0.02)]],
    ".": [[(0.18, -0.02), (0.22, 0.02)]],
    ",": [[(0.22, -0.02), (0.14, 0.14)]],
    "-": [[(0.06, -0.34), (0.50, -0.34)]],
    "−": [[(0.06, -0.34), (0.50, -0.34)]],
    "=": [[(0.06, -0.32), (0.48, -0.32)], [(0.06, -0.14), (0.48, -0.14)]],
    "'": [[(0.22, -0.72), (0.18, -0.52)]],
    "!": [[(0.24, -0.72), (0.24, -0.18)], [(0.24, -0.02), (0.25, 0.02)]],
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
    ":": [[(0.22, -0.50), (0.28, -0.42)], [(0.22, -0.14), (0.28, -0.06)]],
    "?": [[(0.12, -0.58), (0.28, -0.72), (0.46, -0.56), (0.28, -0.32), (0.26, -0.18)],
          [(0.26, -0.04), (0.28, 0.00)]],
    ";": [[(0.24, -0.46), (0.26, -0.44)], [(0.24, -0.04), (0.16, 0.14)]],
    '"': [[(0.16, -0.72), (0.14, -0.50)], [(0.34, -0.72), (0.32, -0.50)]],
    "&": [[(0.48, 0.00), (0.14, -0.46), (0.24, -0.70), (0.40, -0.58), (0.10, -0.18), (0.28, 0.02), (0.50, -0.26)]],
    "%": [[(0.48, -0.70), (0.10, 0.02)],
          [(0.16, -0.66), (0.08, -0.56), (0.16, -0.46), (0.24, -0.56), (0.16, -0.66)],
          [(0.42, -0.20), (0.34, -0.10), (0.42, 0.00), (0.50, -0.10), (0.42, -0.20)]],
    "Δ": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)]],
    "∆": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)]],
    "△": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)]],
    "▲": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)],
          [(0.13, -0.14), (0.47, -0.14)],
          [(0.20, -0.32), (0.40, -0.32)],
          [(0.26, -0.48), (0.34, -0.48)]],
    "ø": [[(0.28, -0.48), (0.08, -0.28), (0.28, -0.06), (0.48, -0.28), (0.28, -0.48)],
          [(0.06, 0.02), (0.52, -0.56)]],
    "Ø": [[(0.28, -0.56), (0.06, -0.28), (0.28, 0.00), (0.50, -0.28), (0.28, -0.56)],
          [(0.04, 0.04), (0.52, -0.62)]],
    "∅": [[(0.28, -0.56), (0.06, -0.28), (0.28, 0.00), (0.50, -0.28), (0.28, -0.56)],
          [(0.04, 0.04), (0.52, -0.62)]],
    "⌀": [[(0.28, -0.56), (0.06, -0.28), (0.28, 0.00), (0.50, -0.28), (0.28, -0.56)],
          [(0.04, 0.04), (0.52, -0.62)]],
    "°": [[(0.26, -0.66), (0.12, -0.52), (0.26, -0.38), (0.40, -0.52), (0.26, -0.66)]],
    "º": [[(0.26, -0.66), (0.12, -0.52), (0.26, -0.38), (0.40, -0.52), (0.26, -0.66)]],
    "♯": [[(0.16, -0.68), (0.14, 0.02)], [(0.42, -0.72), (0.40, -0.02)],
          [(0.04, -0.46), (0.54, -0.52)], [(0.04, -0.22), (0.54, -0.28)]],
    "𝄪": [[(0.10, -0.58), (0.48, -0.12)], [(0.48, -0.58), (0.10, -0.12)],
          [(0.08, -0.60), (0.18, -0.50)], [(0.40, -0.60), (0.50, -0.50)],
          [(0.08, -0.10), (0.18, -0.20)], [(0.40, -0.10), (0.50, -0.20)]],
    "♭": [[(0.16, -0.78), (0.14, 0.02)], [(0.15, -0.32), (0.44, -0.36), (0.48, -0.14), (0.30, 0.02), (0.14, -0.02)]],
    "𝄫": [[(0.08, -0.78), (0.06, 0.02)], [(0.07, -0.32), (0.28, -0.36), (0.30, -0.14), (0.18, 0.02), (0.06, -0.02)],
          [(0.34, -0.78), (0.32, 0.02)], [(0.33, -0.32), (0.56, -0.36), (0.60, -0.14), (0.44, 0.02), (0.32, -0.02)]],
    "♮": [[(0.18, -0.76), (0.16, -0.16)], [(0.44, -0.50), (0.42, 0.14)],
          [(0.16, -0.48), (0.44, -0.54)], [(0.16, -0.18), (0.44, -0.24)]],
}

# Combining diacritic mark strokes (Unicode Mn codepoints -> normalized glyph strokes)
_DIACRITIC_STROKES: Dict[str, List[List[Tuple[float, float]]]] = {
    "\u0301": [[(0.22, -0.50), (0.42, -0.66)]],  # acute (é, á, ó, í, ú)
    "\u0300": [[(0.16, -0.66), (0.36, -0.50)]],  # grave (è, à, ò, ù)
    "\u0302": [[(0.12, -0.52), (0.28, -0.68), (0.44, -0.52)]],  # circumflex (ê, â, ô, û, î)
    "\u0308": [[(0.14, -0.62), (0.20, -0.54)], [(0.36, -0.62), (0.42, -0.54)]],  # umlaut/diaeresis (ä, ö, ü, ë, ï)
    "\u0303": [[(0.10, -0.56), (0.22, -0.64), (0.34, -0.54), (0.46, -0.62)]],  # tilde (ñ, ã, õ)
    "\u0327": [[(0.28, 0.02), (0.24, 0.14), (0.36, 0.18), (0.24, 0.24)]],  # cedilla (ç)
    "\u030a": [[(0.28, -0.66), (0.20, -0.58), (0.28, -0.50), (0.36, -0.58), (0.28, -0.66)]],  # ring (å)
    "\u0304": [[(0.12, -0.58), (0.44, -0.58)]],  # macron
    "\u030c": [[(0.12, -0.66), (0.28, -0.52), (0.44, -0.66)]],  # caron
}

_TEXT_CHAR_NORMALIZE: Dict[str, str] = {
    "\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\u2026": "...",
    "ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
}


def _resolve_stroke_glyph(ch: str) -> Tuple[Optional[List[List[Tuple[float, float]]]], str, bool]:
    """Resolve a character (incl. Latin accented Unicode via NFKD) to (strokes, base_key, is_upper)."""
    if ch in _STROKE_FONT:
        return _STROKE_FONT[ch], ch, ch.isupper()
    low = ch.lower()
    if low in _STROKE_FONT:
        return _STROKE_FONT[low], low, ch.isupper()
    decomp = unicodedata.normalize("NFKD", ch)
    base_chars = [c for c in decomp if unicodedata.category(c) != "Mn"]
    marks = [c for c in decomp if unicodedata.category(c) == "Mn"]
    if not base_chars:
        return None, low, False
    base_ch = base_chars[0]
    base_key = base_ch.lower()
    if base_ch in _STROKE_FONT:
        base_strokes = _STROKE_FONT[base_ch]
        resolved_key = base_ch
    else:
        base_strokes = _STROKE_FONT.get(base_key)
        resolved_key = base_key
    if base_strokes is None:
        return None, resolved_key, False
    is_upper = base_ch.isupper()
    has_above_mark = any(m in _DIACRITIC_STROKES and m != "\u0327" for m in marks)
    # Omit dot on lowercase 'i'/'j' when an above-letter diacritic is present
    strokes = list(base_strokes[:1] if (base_key in ("i", "j") and not is_upper and has_above_mark) else base_strokes)
    for m in marks:
        m_strokes = _DIACRITIC_STROKES.get(m)
        if m_strokes:
            y_shift = -0.14 if (is_upper and m != "\u0327") else 0.0
            for mst in m_strokes:
                strokes.append([(px, py + y_shift) for px, py in mst])
    return strokes, resolved_key, is_upper


def _resolve_l3_script_style(style: Dict[str, Any]) -> str:
    """Resolve Layer-3 script style: 'cursive_kurrent', 'all_caps_copyist', 'jazz_copyist', or 'modern_mixed'."""
    raw = str(style.get("l3_script_style") or "auto").strip().lower()
    if raw in ("cursive_kurrent", "all_caps_copyist", "modern_mixed", "jazz_copyist"):
        return raw
    if str(style.get("modern_preset") or "").strip().lower() == "jazz_leadsheet":
        return "jazz_copyist"
    if str(style.get("chord_font_style") or "").strip().lower() == "jazz":
        return "jazz_copyist"
    era = str(style.get("era") or "").strip().lower()
    name = str(style.get("name") or "").strip().lower()
    if name == "jazz_leadsheet":
        return "jazz_copyist"
    if any(k in era for k in ("baroque", "classical", "romantic", "renaissance", "18c", "19c")):
        return "cursive_kurrent"
    if any(k in name for k in ("jazz", "realbook", "studio", "copyist", "broadway", "film")):
        return "all_caps_copyist"
    return "modern_mixed"


_LATIN_HANDWRITTEN_FONT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "cursive_kurrent": (
        # Bundled SIL OFL 1.1 open handwriting/cursive fonts (preferred first)
        "dancingscript-regular.ttf", "caveat-regular.ttf", "reeniebeanie-regular.ttf",
        "kalam-regular.ttf", "patrickhand-regular.ttf", "indieflower-regular.ttf",
        # Open-license Linux/system cursive/italic faces
        "urwchancery-mediumitalic.otf", "z003-mediumitalic.otf", "notoserif-italic.ttf",
        "dejavuserif-italic.ttf", "liberationserif-italic.ttf", "freeserifitalic.ttf",
        # OS system fallbacks (disabled when strict_open_fonts=True / HWSIM_STRICT_OPEN_FONTS=1)
        "segoesc.ttf", "gabriola.ttf", "segoepr.ttf", "pristina.ttf", "french.ttf",
        "freestyle.ttf", "vivaldi.ttf", "kunstler.ttf", "mvboli.ttf", "palai.ttf",
        "georgiai.ttf", "timesi.ttf",
        "snellroundhand.ttc", "bradley hand bold.ttf", "zapfino.ttf",
    ),
    "modern_mixed": (
        # Bundled SIL OFL 1.1 open handwriting fonts (preferred first)
        "caveat-regular.ttf", "kalam-regular.ttf", "patrickhand-regular.ttf",
        "indieflower-regular.ttf", "reeniebeanie-regular.ttf", "dancingscript-regular.ttf",
        # Open-license Linux/system italic faces
        "notoserif-italic.ttf", "dejavuserif-italic.ttf", "liberationserif-italic.ttf",
        "freeserifitalic.ttf",
        # OS system fallbacks (disabled when strict_open_fonts=True / HWSIM_STRICT_OPEN_FONTS=1)
        "segoepr.ttf", "segoesc.ttf", "mvboli.ttf", "inkfree.ttf", "comic.ttf",
        "comici.ttf", "gabriola.ttf", "calibrii.ttf", "georgiai.ttf",
        "bradley hand bold.ttf", "noteworthy.ttc",
    ),
    "all_caps_copyist": (
        # Bundled SIL OFL 1.1 open handwriting/copyist fonts (preferred first)
        "patrickhand-regular.ttf", "kalam-regular.ttf", "indieflower-regular.ttf",
        "caveat-regular.ttf", "reeniebeanie-regular.ttf",
        # Open-license Linux/system faces
        "dejavusans-oblique.ttf", "notosans-italic.ttf",
        # OS system fallbacks (disabled when strict_open_fonts=True / HWSIM_STRICT_OPEN_FONTS=1)
        "segoepr.ttf", "mvboli.ttf", "inkfree.ttf", "comic.ttf", "segoesc.ttf",
    ),
}


def _resolve_latin_handwritten_font(
    word: str,
    script_mode: str,
    *,
    italic: bool = False,
    strict_open_fonts: Optional[bool] = None,
    seed: Optional[int] = None,
) -> Optional[Tuple[str, int]]:
    """Find a cursive/handwritten TrueType font whose SFNT cmap covers every char in ``word``.

    Bundled SIL OFL 1.1 handwriting fonts are always preferred over OS system fonts.
    When ``seed`` is provided, deterministically permutes eligible open fonts per scribe
    so Latin handwritten text samples across all bundled OFL faces.
    When ``strict_open_fonts=True`` (or ``HWSIM_STRICT_OPEN_FONTS=1``), proprietary
    Windows/macOS fonts are refused and the caller falls back to the procedural stroke font.
    """
    import hashlib
    from . import unicode_text

    strict = unicode_text.is_strict_open_fonts(strict_open_fonts)
    font_index_map = unicode_text._get_font_file_index(strict_open_fonts=strict)
    if not font_index_map:
        return None
    mode_key = "cursive_kurrent" if (italic and script_mode != "all_caps_copyist") else script_mode
    raw_candidates = list(_LATIN_HANDWRITTEN_FONT_CANDIDATES.get(mode_key, _LATIN_HANDWRITTEN_FONT_CANDIDATES["modern_mixed"]))
    req_cps = [ord(c) for c in word if not c.isspace()]
    if not req_cps:
        return None
    if seed is not None:
        open_tier: List[str] = []
        os_tier: List[str] = []
        for fn in raw_candidates:
            p = font_index_map.get(fn)
            if not p:
                continue
            if unicode_text.is_open_font_path(p):
                open_tier.append(fn)
            elif not strict:
                os_tier.append(fn)
        if len(open_tier) > 1:
            digest = hashlib.sha256(f"latin_font_perm:{mode_key}:{int(seed)}".encode("utf-8")).digest()
            perm_rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            order = perm_rng.permutation(len(open_tier))
            open_tier = [open_tier[int(i)] for i in order]
        candidates: Sequence[str] = open_tier + os_tier
    else:
        candidates = raw_candidates
    for fn in candidates:
        path = font_index_map.get(fn)
        if not path:
            continue
        if strict and not unicode_text.is_open_font_path(path):
            continue
        cmap = unicode_text.read_sfnt_cmap(path, 0)
        if cmap and all(cp in cmap for cp in req_cps):
            return (path, 0)
    return None


def _resolve_jazz_handwritten_font(
    word: str,
    *,
    strict_open_fonts: Optional[bool] = None,
    seed: Optional[int] = None,
    preferred_font: Optional[str] = None,
) -> Optional[Tuple[str, int]]:
    """Resolve an OFL-1.1/Apache-2.0 jazz/handwritten font covering all chars in ``word``."""
    from . import unicode_text

    return unicode_text.resolve_jazz_font_for_text(
        word,
        strict_open_fonts=strict_open_fonts,
        seed=seed,
        preferred_font=preferred_font,
    )


def _draw_latin_ttf_word(
    canvas: Any,
    word: str,
    x: float,
    y_baseline: float,
    size_px: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    *,
    font_path: str,
    font_idx: int,
    slant_deg: float,
    bold: bool = False,
    adv_mult: float = 1.0,
) -> Optional[float]:
    """Render a Latin word using an installed cursive/handwritten font in exact active ``ink_rgb``."""
    from PIL import ImageDraw
    from . import unicode_text

    ss = 2
    px_sz = max(12, int(round(size_px * (1.16 if bold else 1.08) * ss)))
    font = unicode_text._load_pil_font(font_path, font_idx, px_sz)
    if font is None:
        return None
    pad = max(6, int(round(size_px * 0.45 * ss)))
    dummy = Image.new("L", (4, 4), 0)
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), word, font=font)
    tw = int(bbox[2] - bbox[0])
    th = int(bbox[3] - bbox[1])
    if tw <= 0 or th <= 0:
        return None

    img = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), word, fill=255, font=font)
    if bold:
        # Subtle 1px horizontal double-strike for bold handwritten emphasis
        draw.text((pad - bbox[0] + 1, pad - bbox[1]), word, fill=220, font=font)
    mask_hi = np.asarray(img, dtype=np.float32) / 255.0

    eff_slant = float(np.clip(slant_deg * 0.55 + np_rng.normal(0.0, 1.8), -20.0, 22.0))
    wob_px = min(float(style.get("wobble_px", 0.7)), size_px * 0.055) * ss
    warped_hi = unicode_text._warp_glyph_mask(mask_hi, eff_slant, max(0.35, wob_px), np_rng)
    # Round 21A/21B: Era-conditioned subtle word-baseline hand-tilt (0.0 on tablet_stylus)
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    word_tilt_deg = 0.0
    if ac_clef > 1e-4:
        word_tilt_deg = float(np_rng.uniform(-4.0, 4.0)) * ac_clef
    elif m_jit > 1e-4:
        word_tilt_deg = float(np_rng.uniform(-2.5, 2.5)) * min(1.0, m_jit / 3.0)
    pil_hi = Image.fromarray(np.clip(warped_hi * 255.0, 0, 255).astype(np.uint8), mode="L")
    if abs(word_tilt_deg) > 0.15:
        pil_hi = pil_hi.rotate(word_tilt_deg, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=0)
    out_w = max(2, pil_hi.width // ss)
    out_h = max(2, pil_hi.height // ss)
    mask_lo = (
        np.asarray(
            pil_hi.resize((out_w, out_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )

    try:
        ascent, _ = font.getmetrics()
    except Exception:
        ascent = int(px_sz * 0.80)
    glyph_top_hi = bbox[1] - pad
    warp_pad_y_lo = (pil_hi.height - mask_hi.shape[0]) * 0.5 / ss
    warp_pad_x_lo = (pil_hi.width - mask_hi.shape[1]) * 0.5 / ss
    y_off = int(round(y_baseline - (ascent - glyph_top_hi) / ss - warp_pad_y_lo))
    x_off = int(round(x + (bbox[0] - pad) / ss - warp_pad_x_lo))
    unicode_text._composite_warped_mask(canvas, mask_lo, x_off, y_off, ink_rgb, style, np_rng)

    try:
        adv_hi = float(font.getlength(word))
    except Exception:
        adv_hi = float(tw) * 1.05
    adv_lo = max(size_px * 0.40 * len(word), adv_hi / ss) * adv_mult
    return x + adv_lo


def _resolve_hw_tier_and_role(
    style: Dict[str, Any],
    prose_class: str,
    script_mode: str,
) -> Tuple[str, str, str]:
    """Return ``(font_tier, physics_tier, role)`` for ``unicode_text.resolve_handwriting_font``."""
    pc = str(prose_class or "expression_text").strip().lower()
    if pc == "lyric_line":
        role = "lyric"
        specific = style.get("lyrics_font_tier")
    elif pc in ("title_header", "subtitle", "composer_credit", "lyricist_arranger", "copyright_footer", "page_number", "part_label"):
        role = "title"
        specific = style.get("header_font_tier")
    elif pc == "chord_symbol":
        role = "chord"
        specific = style.get("chord_font_tier")
    elif pc == "tempo_marking":
        role = "tempo"
        specific = None
    else:
        role = "expression"
        specific = None

    spec_norm = str(specific or "auto").strip().lower()
    base_norm = str(style.get("text_legibility_tier") or "auto").strip().lower()
    eff_tier = spec_norm if spec_norm not in ("", "auto") else (base_norm if base_norm not in ("", "auto") else "auto")

    use_jazz_font = (
        script_mode == "jazz_copyist"
        or str(style.get("chord_font_style") or "").strip().lower() == "jazz"
    )
    font_tier = eff_tier
    if pc in ("part_label", "copyright_footer"):
        if eff_tier == "scrawled":
            eff_tier = "cursive"
        if font_tier == "scrawled":
            font_tier = "cursive"
    if pc == "chord_symbol" and use_jazz_font and spec_norm in ("", "auto"):
        font_tier = "jazz_copyist"
    elif script_mode == "cursive_kurrent" and eff_tier == "auto":
        font_tier = "historical_cursive"
    return font_tier, eff_tier, role


def _compute_word_mask_anchor_offsets(
    text: str,
    primary_font_path: str,
    fallback_map: Optional[Dict[str, Optional[str]]],
    size_px: float,
    tight_bbox: Tuple[float, float, float, float],
    cursor: float,
    y_baseline: float,
) -> Tuple[int, int]:
    """Align ``render_handwritten_word_mask`` ink mask cleanly to ``(cursor, y_baseline)``."""
    from PIL import ImageDraw
    from . import unicode_text

    sz = max(4.0, float(size_px))
    ss = 2
    base_px_hi = max(8, int(round(sz * 1.12 * ss)))
    fb_dict = fallback_map if isinstance(fallback_map, dict) else {}
    primary_cmap = unicode_text.read_sfnt_cmap(primary_font_path, 0) if primary_font_path else frozenset()
    dummy_draw = ImageDraw.Draw(Image.new("L", (4, 4), 0))

    min_top_rel = float("inf")
    max_bot_rel = float("-inf")
    first_lsb = 0.0
    got_first = False

    for ch in unicode_text.normalize_nfc(text):
        if ch.isspace():
            continue
        cp = ord(ch)
        if primary_font_path and cp in primary_cmap:
            fp_ch: Optional[str] = primary_font_path
        else:
            fp_ch = fb_dict.get(ch)
        font_obj = unicode_text._load_pil_font(fp_ch, 0, base_px_hi) if fp_ch else None
        if font_obj is not None:
            try:
                cb = dummy_draw.textbbox((0, 0), ch, font=font_obj)
                ascent, _ = font_obj.getmetrics()
                top_rel = float(cb[1] - ascent) / float(ss)
                bot_rel = float(cb[3] - ascent) / float(ss)
                if not got_first:
                    first_lsb = float(cb[0]) / float(ss)
                    got_first = True
            except Exception:
                top_rel, bot_rel = -0.72 * sz, 0.05 * sz
                if not got_first:
                    got_first = True
        else:
            top_rel, bot_rel = -0.72 * sz, 0.05 * sz
            if not got_first:
                got_first = True
        min_top_rel = min(min_top_rel, top_rel)
        max_bot_rel = max(max_bot_rel, bot_rel)

    if not math.isfinite(min_top_rel) or not math.isfinite(max_bot_rel):
        min_top_rel, max_bot_rel = -0.72 * sz, 0.05 * sz

    tx0, ty0, _tx1, ty1 = tight_bbox
    mid_rel_base = 0.5 * (min_top_rel + max_bot_rel)
    y_off = int(round(y_baseline + mid_rel_base - 0.5 * (float(ty0) + float(ty1))))
    x_off = int(round(cursor + first_lsb - float(tx0)))
    return x_off, y_off


def _draw_handwritten_text(
    canvas: Any,
    stroke_mod: Any,
    text: str,
    x: float,
    y_baseline: float,
    size_px: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    italic: bool = False,
    bold: bool = False,
    preserve_case: bool = False,
    sp: Optional[float] = None,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    prose_class: str = "expression_text",
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
    verse: Optional[int] = None,
    allow_word_dy: bool = True,
) -> float:
    """Render handwritten text in matching active pen ink, slant, baseline drift, and cursive/handwritten physics."""
    if not text:
        return x
    from . import unicode_text

    # Always resolve active pen ink_rgb (never fall back to generic gray/black serif on colored pen)
    active_ink = ink_rgb if ink_rgb is not None else style.get("ink_rgb", (0.12, 0.10, 0.08))
    ref_sp = float(sp) if (sp is not None and sp > 0.0) else float(size_px)
    pc_low = str(prose_class or "").strip().lower()
    is_label_or_footer = pc_low in ("part_label", "copyright_footer")
    if is_label_or_footer:
        size_px = max(float(size_px), max(11.0, ref_sp * 0.95))

    nfc_text = unicode_text.normalize_nfc(text)
    script_mode = _resolve_l3_script_style(style)
    base_slant = float(style.get("slant_deg", 6.0))
    if script_mode == "cursive_kurrent":
        slant_deg = base_slant + 10.0 + (6.0 if italic else 0.0)
        adv_mult = 0.94
        w_mult = 1.05
    elif script_mode == "all_caps_copyist":
        slant_deg = float(np.clip(base_slant * 0.25, -4.0, 6.0)) + (4.0 if italic else 0.0)
        adv_mult = 1.12
        w_mult = 1.12
    elif script_mode == "jazz_copyist":
        slant_deg = float(np.clip(base_slant * 0.35, -4.0, 8.0)) + (4.0 if italic else 0.0)
        adv_mult = 1.06
        w_mult = 1.18
    else:
        slant_deg = base_slant + (10.0 if italic else 4.0)
        adv_mult = 1.0
        w_mult = 1.0

    # Round 20A/20B: Era-conditioned tempo/expression text hand-slant tilt & gentle baseline flow
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    phrase_slope = 0.0
    phrase_y_cap = 0.0
    if ac_clef > 1e-4:
        slant_deg = slant_deg + float(np_rng.uniform(-5.5, 5.5)) * ac_clef
        y_baseline = y_baseline + float(np_rng.uniform(-0.10, 0.10)) * ref_sp * ac_clef
        phrase_slope = float(np_rng.uniform(-0.032, 0.032)) * ac_clef
        phrase_y_cap = 0.14 * ref_sp
    elif m_jit > 1e-4:
        m_tilt = min(3.0, m_jit * 0.75)
        slant_deg = slant_deg + float(np_rng.uniform(-m_tilt, m_tilt))
        phrase_slope = float(np_rng.uniform(-0.016, 0.016))
        phrase_y_cap = 0.08 * ref_sp

    shear = math.tan(math.radians(float(np.clip(slant_deg, -24.0, 28.0))))
    w = max(0.85, size_px * (0.145 if bold else 0.105) * w_mult)
    if is_label_or_footer:
        w = max(1.10, w)
    cursor = x
    x_start = x
    base_op = float(style.get("stroke_opacity", style.get("opacity", 0.92)))
    if is_label_or_footer:
        base_op = max(base_op, 0.85)

    local_style = dict(style)
    local_style["wobble_px"] = min(float(style.get("wobble_px", 0.7)), size_px * 0.06)
    local_style["tremor_px"] = min(float(style.get("tremor_px", 0.2)), size_px * 0.03)
    use_stroke_only = bool(style.get("use_stroke_font_only", False))
    eff_preserve_case = bool(preserve_case) or (
        str(prose_class or "").strip().lower() == "lyric_line"
        and bool(style.get("preserve_lyric_case", True))
    )
    font_tier, eff_phys_tier, hw_role = _resolve_hw_tier_and_role(style, prose_class, script_mode)

    bbox_x0 = float("inf")
    bbox_y0 = float("inf")
    bbox_x1 = float("-inf")
    bbox_y1 = float("-inf")

    def _expand_bbox(x0_v: float, y0_v: float, x1_v: float, y1_v: float) -> None:
        nonlocal bbox_x0, bbox_y0, bbox_x1, bbox_y1
        if x0_v < bbox_x0:
            bbox_x0 = x0_v
        if y0_v < bbox_y0:
            bbox_y0 = y0_v
        if x1_v > bbox_x1:
            bbox_x1 = x1_v
        if y1_v > bbox_y1:
            bbox_y1 = y1_v

    for run_script, run_text in unicode_text.segment_text_runs(nfc_text):
        if run_script != "latin":
            run_draw = run_text.upper() if (script_mode in ("all_caps_copyist", "jazz_copyist") and not eff_preserve_case) else run_text
            word_dy = float(np_rng.uniform(-0.14, 0.14)) * ref_sp if len(run_draw.strip()) >= 2 else 0.0
            word_style = dict(local_style)
            word_style["stroke_opacity"] = float(np.clip(base_op * float(np_rng.uniform(0.90, 1.06)), 0.40, 1.0))
            run_x0 = cursor
            cursor = unicode_text.draw_non_latin_run(
                canvas,
                stroke_mod,
                run_draw,
                run_script,
                cursor,
                y_baseline + word_dy,
                size_px,
                active_ink,
                word_style,
                np_rng,
                slant_deg=slant_deg,
                italic=italic,
                bold=bold,
                adv_mult=adv_mult,
                stroke_w=w,
            )
            if cursor > run_x0 and run_draw.strip():
                _expand_bbox(run_x0, y_baseline + word_dy - size_px * 1.15, cursor, y_baseline + word_dy + size_px * 0.35)
            continue

        # Split Latin run into words and whitespace so each word gets natural baseline drift
        # (±0.10-0.18 * sp) and subtle pressure/opacity variation in the active pen ink.
        tokens = re.findall(r"\S+|\s+", run_text)
        for tok in tokens:
            if tok.isspace():
                cursor += size_px * 0.42 * adv_mult * len(tok)
                continue

            tok_draw = tok.upper() if (script_mode in ("all_caps_copyist", "jazz_copyist") and not eff_preserve_case) else tok
            # Subtle per-word baseline drift (±0.10-0.18 * sp) on words; tiny jitter on single symbols
            if allow_word_dy and len(tok_draw) >= 2:
                drift_mag = float(np_rng.uniform(0.10, 0.18)) * ref_sp
                word_dy = drift_mag if float(np_rng.random()) < 0.5 else -drift_mag
            else:
                word_dy = 0.0
            if phrase_y_cap > 0.0:
                word_dy += float(np.clip((cursor - x_start) * phrase_slope, -phrase_y_cap, phrase_y_cap))

            word_style = dict(local_style)
            word_op_mult = float(np_rng.uniform(0.90, 1.06))
            word_style["stroke_opacity"] = float(np.clip(base_op * word_op_mult, 0.40, 1.0))
            if is_label_or_footer:
                word_style["stroke_opacity"] = max(float(word_style["stroke_opacity"]), 0.85)
                word_style["dry_brush"] = min(float(word_style.get("dry_brush", 0.12)), 0.14)
            word_w = w * float(np_rng.uniform(0.94, 1.06))
            if is_label_or_footer:
                word_w = max(1.10, word_w)

            # Route ALL non-whitespace Latin tokens (min_alpha = 0) through the 133-font
            # handwriting resolver + per-char handwriting physics renderer when not use_stroke_only.
            if not use_stroke_only:
                raw_fseed = word_style.get("font_seed")
                font_seed = int(raw_fseed) if raw_fseed is not None else 0
                strict_open = word_style.get("strict_open_fonts")
                resolved_hw: Optional[Dict[str, Any]] = None
                pref_chord = word_style.get("preferred_chord_font")
                if prose_class == "chord_symbol" and pref_chord:
                    pref_res = _resolve_jazz_handwritten_font(
                        tok_draw,
                        strict_open_fonts=strict_open,
                        seed=font_seed,
                        preferred_font=pref_chord,
                    )
                    if pref_res is not None:
                        resolved_hw = {
                            "font_path": pref_res[0],
                            "tier": eff_phys_tier if eff_phys_tier not in ("", "auto") else "jazz_copyist",
                            "fallback_map": None,
                        }
                if resolved_hw is None:
                    resolved_hw = unicode_text.resolve_handwriting_font(
                        tok_draw,
                        tier=font_tier,
                        role=hw_role,
                        seed=font_seed,
                        strict_open_fonts=strict_open,
                    )
                if resolved_hw is not None:
                    phys_tier = eff_phys_tier if eff_phys_tier not in ("", "auto") else resolved_hw["tier"]
                    if is_label_or_footer and phys_tier == "scrawled":
                        phys_tier = "legible" if size_px < 15.0 else "cursive"
                    word_seed = int(np_rng.integers(0, 2**31 - 1))
                    mask_lo, adv_px, tight_bbox = unicode_text.render_handwritten_word_mask(
                        tok_draw,
                        resolved_hw["font_path"],
                        size_px,
                        tier=phys_tier,
                        seed=word_seed,
                        slant_deg=slant_deg,
                        bold=bold,
                        fallback_font_path=resolved_hw.get("fallback_map"),
                        strict_open_fonts=strict_open,
                    )
                    tx0, ty0, tx1, ty1 = tight_bbox
                    if tx1 > tx0 and ty1 > ty0:
                        x_off, y_off = _compute_word_mask_anchor_offsets(
                            tok_draw,
                            str(resolved_hw["font_path"]),
                            resolved_hw.get("fallback_map"),
                            size_px,
                            tight_bbox,
                            cursor,
                            y_baseline + word_dy,
                        )
                        op_scale = float(np.clip(word_style["stroke_opacity"] / 0.92, 0.45, 1.05))
                        if is_label_or_footer:
                            op_scale = max(op_scale, 0.92)
                        mask_max = float(mask_lo.max())
                        if 1e-4 < mask_max < 0.72:
                            target_peak = 0.92 if is_label_or_footer else 0.86
                            op_scale *= min(2.4, target_peak / max(mask_max, 0.15))
                        mask_draw = (
                            np.clip(mask_lo * np.float32(op_scale), 0.0, 1.0).astype(np.float32)
                            if abs(op_scale - 1.0) > 1e-3
                            else mask_lo
                        )
                        unicode_text._composite_warped_mask(
                            canvas, mask_draw, x_off, y_off, active_ink, word_style, np_rng
                        )
                        _expand_bbox(
                            float(x_off) + float(tx0),
                            float(y_off) + float(ty0),
                            float(x_off) + float(tx1),
                            float(y_off) + float(ty1),
                        )
                    cursor += max(size_px * 0.25, float(adv_px)) * adv_mult
                    continue

            norm_tok = "".join(_TEXT_CHAR_NORMALIZE.get(c, c) for c in tok_draw)
            prev_end: Optional[Tuple[float, float]] = None
            for ch in norm_tok:
                strokes, key, is_upper = _resolve_stroke_glyph(ch)
                if strokes is None:
                    cursor += size_px * 0.35 * adv_mult
                    prev_end = None
                    continue
                used_lowercase_fallback = is_upper and not key.isupper()
                scale_y = 1.32 if (used_lowercase_fallback and key.isalpha()) else 1.0
                scale_x = 1.15 if (used_lowercase_fallback and key.isalpha()) else 1.0
                if script_mode == "cursive_kurrent" and key.isalpha():
                    scale_y *= 1.08
                    scale_x *= 0.92
                adv = size_px * (0.72 if key.lower() in ("m", "w") else 0.58) * scale_x * adv_mult
                ch_dy = float(np_rng.normal(0.0, size_px * 0.02)) if len(norm_tok) >= 2 else 0.0
                first_pt: Optional[Tuple[float, float]] = None
                last_pt: Optional[Tuple[float, float]] = None
                for st in strokes:
                    pts_list: List[List[float]] = []
                    for px, py in st:
                        ly = py * size_px * scale_y
                        lx = px * size_px * scale_x - ly * shear
                        pts_list.append([cursor + lx, y_baseline + word_dy + ch_dy + ly])
                    if pts_list:
                        if first_pt is None:
                            first_pt = (pts_list[0][0], pts_list[0][1])
                        last_pt = (pts_list[-1][0], pts_list[-1][1])
                        pad_hw = 0.5 * word_w
                        xs_p = [pt[0] for pt in pts_list]
                        ys_p = [pt[1] for pt in pts_list]
                        _expand_bbox(min(xs_p) - pad_hw, min(ys_p) - pad_hw, max(xs_p) + pad_hw, max(ys_p) + pad_hw)
                    pts = np.asarray(pts_list, dtype=np.float64)
                    stroke_mod.draw_calligraphic_polyline(canvas, pts, active_ink, word_w, word_style, kind="text")
                # Subtle hairline ligature join in 18c-19c cursive/Kurrent mode
                if script_mode == "cursive_kurrent" and prev_end is not None and first_pt is not None and key.isalpha():
                    dist = math.hypot(first_pt[0] - prev_end[0], first_pt[1] - prev_end[1])
                    if dist <= size_px * 1.15:
                        join_pts = np.array([prev_end, first_pt], dtype=np.float64)
                        stroke_mod.draw_calligraphic_polyline(canvas, join_pts, active_ink, max(0.65, word_w * 0.55), word_style, kind="text")
                prev_end = last_pt if key.isalpha() else None
                cursor += adv + float(np_rng.normal(0.0, size_px * 0.02))

    if prose_boxes is not None and nfc_text.strip() and math.isfinite(bbox_x0) and math.isfinite(bbox_x1):
        cw = float(getattr(canvas, "width", 0.0) or 0.0)
        ch_h = float(getattr(canvas, "height", 0.0) or 0.0)
        bx0 = max(0.0, min(cw, bbox_x0)) if cw > 0.0 else bbox_x0
        by0 = max(0.0, min(ch_h, bbox_y0)) if ch_h > 0.0 else bbox_y0
        bx1 = max(0.0, min(cw, bbox_x1)) if cw > 0.0 else bbox_x1
        by1 = max(0.0, min(ch_h, bbox_y1)) if ch_h > 0.0 else bbox_y1
        if bx1 > bx0 and by1 > by0:
            force_upper = script_mode in ("all_caps_copyist", "jazz_copyist") and not eff_preserve_case
            gt_text = nfc_text.upper().strip() if force_upper else nfc_text.strip()
            pb_item: Dict[str, Any] = {
                "x0": round(float(bx0), 2),
                "y0": round(float(by0), 2),
                "x1": round(float(bx1), 2),
                "y1": round(float(by1), 2),
                "class_name": str(prose_class),
                "orientation_deg": round(float(math.degrees(math.atan(phrase_slope))), 2),
                "text": gt_text,
            }
            if sys_idx is not None:
                pb_item["sys_idx"] = int(sys_idx)
            if measure_idx is not None:
                pb_item["measure_idx"] = int(measure_idx)
            if part_index is not None:
                pb_item["part_index"] = int(part_index)
            if verse is not None:
                pb_item["verse"] = int(verse)
            prose_boxes.append(pb_item)
    return cursor


_METRONOME_RE = re.compile(
    r"(?:(?<!\w)([bwhqestx])(\.?)|(\U0001d157\U0001d165|\U0001d158\U0001d165\U0001d16e|\U0001d158\U0001d165\U0001d16f|\U0001d158\U0001d165|[𝅜𝅝𝅗𝅥♩𝅘𝅥♪𝅘𝅥𝅮𝅘𝅥𝅯𝅘𝅥𝅰𝅘𝅥𝅱])(\.?))(?!\w)\s*=\s*"
    r"(?:((?:(?:ca\.?|c\.?|circa)\s*)?\d+(?:\s*[-–—]\s*\d+)?)|(?:(?<!\w)([bwhqestx])(\.?)|(\U0001d157\U0001d165|\U0001d158\U0001d165\U0001d16e|\U0001d158\U0001d165\U0001d16f|\U0001d158\U0001d165|[𝅜𝅝𝅗𝅥♩𝅘𝅥♪𝅘𝅥𝅮𝅘𝅥𝅯𝅘𝅥𝅰𝅘𝅥𝅱])(\.?))(?!\w))"
)

_METRONOME_SYM_SPEC: Dict[str, Tuple[str, bool, int]] = {
    "b": ("breve", False, 0),
    "𝅜": ("breve", False, 0),
    "w": ("whole", False, 0),
    "𝅝": ("whole", False, 0),
    "h": ("half", True, 0),
    "𝅗𝅥": ("half", True, 0),
    "\U0001d157\U0001d165": ("half", True, 0),
    "q": ("filled", True, 0),
    "♩": ("filled", True, 0),
    "𝅘𝅥": ("filled", True, 0),
    "\U0001d158\U0001d165": ("filled", True, 0),
    "e": ("filled", True, 1),
    "♪": ("filled", True, 1),
    "𝅘𝅥𝅮": ("filled", True, 1),
    "\U0001d158\U0001d165\U0001d16e": ("filled", True, 1),
    "s": ("filled", True, 2),
    "𝅘𝅥𝅯": ("filled", True, 2),
    "\U0001d158\U0001d165\U0001d16f": ("filled", True, 2),
    "t": ("filled", True, 3),
    "𝅘𝅥𝅰": ("filled", True, 3),
    "x": ("filled", True, 4),
    "𝅘𝅥𝅱": ("filled", True, 4),
}


def _draw_metronome_note_glyph(
    canvas: Any,
    stroke_mod: Any,
    glyph_mod: Any,
    sym: str,
    has_dot: bool,
    x: float,
    y_baseline: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> Tuple[float, Tuple[float, float, float, float]]:
    """Draw a miniature metronome notehead+stem+flag(+dot) and return ``(next_x, bounds_xyxy)``."""
    dur_kind, has_stem, n_flags = _METRONOME_SYM_SPEC.get(sym, ("filled", True, 0))
    sp_met = max(5.0, sp * 0.66)
    nh_cx = x + sp_met * 0.65
    nh_cy = y_baseline - sp_met * 0.35
    glyph_mod.draw_notehead(
        canvas=canvas,
        duration_kind=dur_kind,
        cx=nh_cx,
        cy=nh_cy,
        sp=sp_met,
        color_rgb=ink_rgb,
        style=style,
        rng=np_rng,
    )
    if has_stem:
        stem_x = nh_cx + sp_met * 0.48
        glyph_mod.draw_stem_and_flag(
            canvas=canvas,
            x=stem_x,
            y0=nh_cy,
            y1=nh_cy - sp_met * 2.85,
            sp=sp_met,
            flags=n_flags,
            stem_up=True,
            color_rgb=ink_rgb,
            style=style,
            rng=np_rng,
            beamed=False,
            scale_length=False,
        )
        adv = sp_met * (1.85 if n_flags > 0 else 1.35)
        top_y = nh_cy - sp_met * 2.90
    else:
        adv = sp_met * 1.45
        top_y = nh_cy - sp_met * 0.65

    if has_dot:
        dot_r = max(1.0, sp_met * 0.19)
        stroke_mod.draw_filled_blob(
            canvas,
            nh_cx + sp_met * 0.92,
            nh_cy - sp_met * 0.05,
            dot_r,
            dot_r,
            0.0,
            ink_rgb,
            style,
            hollow=False,
        )
        adv += sp_met * 0.45
    return x + adv, (nh_cx - sp_met * 0.70, top_y, x + adv, nh_cy + sp_met * 0.65)


def _draw_tempo_marking(
    canvas: Any,
    stroke_mod: Any,
    glyph_mod: Any,
    text: str,
    x: float,
    y_baseline: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    italic: bool = False,
    bold: bool = True,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    prose_class: str = "tempo_marking",
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
) -> float:
    """Render tempo/metronome markings, replacing literal 'q = 150' or 'q. = h' with drawn noteheads."""
    if not text:
        return x
    size_px = sp * 1.05
    script_mode_t = _resolve_l3_script_style(style)
    force_upper_t = script_mode_t in ("all_caps_copyist", "jazz_copyist")
    cursor = x
    pos = 0
    sub_boxes: Optional[List[Dict[str, Any]]] = [] if prose_boxes is not None else None
    met_bounds: List[Tuple[float, float, float, float]] = []
    gt_parts: List[str] = []
    for m in _METRONOME_RE.finditer(text):
        prefix = text[pos : m.start()]
        if prefix:
            gt_parts.append(prefix.upper() if force_upper_t else prefix)
            cursor = _draw_handwritten_text(
                canvas, stroke_mod, prefix, cursor, y_baseline, size_px,
                ink_rgb, style, np_rng, italic=italic, bold=bold, sp=sp,
                prose_boxes=sub_boxes, prose_class=prose_class,
            )
        ascii_sym, ascii_dot, uni_sym, uni_dot, bpm_str, rhs_ascii, rhs_adot, rhs_uni, rhs_udot = m.groups()
        sym = ascii_sym or uni_sym or "q"
        has_dot = bool(ascii_dot or uni_dot)
        cursor, mb_lhs = _draw_metronome_note_glyph(
            canvas, stroke_mod, glyph_mod, sym, has_dot, cursor, y_baseline, sp, ink_rgb, style, np_rng
        )
        met_bounds.append(mb_lhs)
        gt_parts.append(m.group(0))
        if bpm_str:
            cursor = _draw_handwritten_text(
                canvas, stroke_mod, f" = {bpm_str}", cursor, y_baseline, size_px,
                ink_rgb, style, np_rng, italic=italic, bold=bold, sp=sp,
                prose_boxes=sub_boxes, prose_class=prose_class,
            )
        else:
            cursor = _draw_handwritten_text(
                canvas, stroke_mod, " = ", cursor, y_baseline, size_px,
                ink_rgb, style, np_rng, italic=italic, bold=bold, sp=sp,
                prose_boxes=sub_boxes, prose_class=prose_class,
            )
            rhs_sym = rhs_ascii or rhs_uni or "q"
            rhs_dot = bool(rhs_adot or rhs_udot)
            cursor, mb_rhs = _draw_metronome_note_glyph(
                canvas, stroke_mod, glyph_mod, rhs_sym, rhs_dot, cursor, y_baseline, sp, ink_rgb, style, np_rng
            )
            met_bounds.append(mb_rhs)
        pos = m.end()

    tail = text[pos:]
    if tail:
        gt_parts.append(tail.upper() if force_upper_t else tail)
        cursor = _draw_handwritten_text(
            canvas, stroke_mod, tail, cursor, y_baseline, size_px,
            ink_rgb, style, np_rng, italic=italic, bold=bold, sp=sp,
            prose_boxes=sub_boxes, prose_class=prose_class,
        )
    if prose_boxes is not None and text.strip():
        xs0 = [b["x0"] for b in (sub_boxes or ())] + [mb[0] for mb in met_bounds]
        ys0 = [b["y0"] for b in (sub_boxes or ())] + [mb[1] for mb in met_bounds]
        xs1 = [b["x1"] for b in (sub_boxes or ())] + [mb[2] for mb in met_bounds]
        ys1 = [b["y1"] for b in (sub_boxes or ())] + [mb[3] for mb in met_bounds]
        if xs0 and xs1:
            cw = float(getattr(canvas, "width", 0.0) or 0.0)
            ch_h = float(getattr(canvas, "height", 0.0) or 0.0)
            bx0 = max(0.0, min(cw, min(xs0))) if cw > 0.0 else min(xs0)
            by0 = max(0.0, min(ch_h, min(ys0))) if ch_h > 0.0 else min(ys0)
            bx1 = max(0.0, min(cw, max(xs1))) if cw > 0.0 else max(xs1)
            by1 = max(0.0, min(ch_h, max(ys1))) if ch_h > 0.0 else max(ys1)
            if bx1 > bx0 and by1 > by0:
                orient = float(sub_boxes[0]["orientation_deg"]) if sub_boxes else 0.0
                gt_tmp_txt = "".join(gt_parts).strip() or (text.upper().strip() if force_upper_t else text.strip())
                pb_tmp: Dict[str, Any] = {
                    "x0": round(float(bx0), 2),
                    "y0": round(float(by0), 2),
                    "x1": round(float(bx1), 2),
                    "y1": round(float(by1), 2),
                    "class_name": str(prose_class),
                    "orientation_deg": round(orient, 2),
                    "text": gt_tmp_txt,
                }
                if sys_idx is not None:
                    pb_tmp["sys_idx"] = int(sys_idx)
                if measure_idx is not None:
                    pb_tmp["measure_idx"] = int(measure_idx)
                if part_index is not None:
                    pb_tmp["part_index"] = int(part_index)
                prose_boxes.append(pb_tmp)
    return cursor


_TRAILING_BASS_RE = re.compile(r"(/[A-Ga-g][#b♯♭♮𝄪𝄫]{0,2})$")


def _split_trailing_chord_bass(text: str) -> Tuple[str, str]:
    """Split trailing slash bass note (e.g. '/G', '/Bb') without splitting '6/9' or '7(b9/#11)'."""
    m = _TRAILING_BASS_RE.search(text)
    if not m:
        return text, ""
    return text[:m.start()], m.group(1)


def _format_chord_shorthand_dialect(text: str, dialect: str, *, variant: str = "canonical") -> str:
    """Transform a MusicXML/standard chord symbol into a jazz/studio copyist shorthand dialect.

    Preserves root, accidental, and slash-bass verbatim; transforms quality suffix only.
    Supported dialects: ``standard``, ``realbook_symbol``, ``realbook_minus``,
    ``berklee_jazz``, ``studio_compact``, ``vintage_copyist``, ``unicode_engraved``,
    ``european_jazz``, ``fakebook_alt``, ``realbook_triangle``.
    """
    d = str(dialect or "standard").strip().lower()
    v = str(variant or "canonical").strip().lower()
    if not text:
        return text
    if d == "standard" and v == "canonical":
        return text

    raw = text.strip()
    had_outer_parens = False
    if raw.startswith("(") and raw.endswith(")") and len(raw) > 2:
        inner_cand = raw[1:-1].strip()
        if re.match(r"^(?:[A-Ga-g]|N\.?C\.?|NO\s+CHORD)", inner_cand, re.IGNORECASE):
            had_outer_parens = True
            raw = inner_cand

    def _wrap_parens(s: str) -> str:
        return f"({s})" if had_outer_parens else s

    if raw.upper() in ("N.C.", "NC", "NO CHORD"):
        if v == "nc_upper" or d in ("studio_compact", "unicode_engraved", "fakebook_alt"):
            return _wrap_parens("NC")
        if v == "nc_lower" or d in ("vintage_copyist", "european_jazz", "realbook_triangle"):
            return _wrap_parens("n.c.")
        if d == "standard":
            return text
        return _wrap_parens("N.C.")

    main, bass = _split_trailing_chord_bass(raw)
    m_root = re.match(r"^([A-Ga-g](?:[#b♯♭♮𝄪𝄫]{1,2})?)(.*)$", main)
    if not m_root:
        return text
    root, qual = m_root.group(1), m_root.group(2)
    if not qual:
        return _wrap_parens(f"{root}{bass}")

    q = qual.replace("\u2212", "-").replace("\u2013", "-")

    # 1. Half-diminished (check before plain minor)
    m_hd = re.match(
        r"^(?:m7b5|min7b5|mi7b5|m7\(b5\)|m7\(♭5\)|m7-5|-7b5|-7\(b5\)|-7\(♭5\)|-7-5|ø7|Ø7|∅7|⌀7|ø|Ø|∅|⌀)(.*)$",
        q,
    )
    if m_hd:
        tail = m_hd.group(1)
        if v == "empty_set":
            hd_tok = "∅7"
        elif v == "slash_o":
            hd_tok = "Ø7"
        elif v == "dash_5":
            hd_tok = "m7-5"
        elif v == "unicode_minus":
            hd_tok = "−7b5"
        elif d == "realbook_symbol":
            hd_tok = "ø7"
        elif d == "realbook_minus":
            hd_tok = "-7b5"
        elif d == "berklee_jazz":
            hd_tok = "-7(b5)"
        elif d in ("studio_compact", "vintage_copyist"):
            hd_tok = "m7-5"
        elif d == "unicode_engraved":
            hd_tok = "∅7"
        elif d == "european_jazz":
            hd_tok = "m7(b5)"
        elif d == "fakebook_alt":
            hd_tok = "Ø7"
        elif d == "realbook_triangle":
            hd_tok = "Ø"
        else:
            hd_tok = q[: len(q) - len(tail)]
        q = f"{hd_tok}{tail}"
    else:
        # 2. Minor-major 7/9/11/13 (require digit after Maj/M or triangle symbol so 'madd9' is safe)
        m_mm = re.match(
            r"^(?:m|min|mi|-)(?:\((?:maj|Maj|MAJ|Ma|ma|M)(\d+)\)|\((?:Δ|∆|△|▲)(\d*)\)|(?:maj|Maj|MAJ|Ma|ma|M)(\d+)|(?:Δ|∆|△|▲)(\d*))(.*)$",
            q,
        )
        if m_mm:
            ext_n = (m_mm.group(1) or m_mm.group(2) or m_mm.group(3) or m_mm.group(4) or "").strip() or "7"
            tail = m_mm.group(5)
            if v == "triangle_open":
                mm_tok = f"m△{ext_n}"
            elif v == "triangle_filled":
                mm_tok = f"m▲{ext_n}"
            elif v == "unicode_minus":
                mm_tok = f"−Δ{ext_n}"
            elif v == "euro_7M":
                mm_tok = f"mM{ext_n}"
            elif v == "min_full":
                mm_tok = f"minΔ{ext_n}"
            elif d in ("realbook_symbol", "realbook_triangle"):
                mm_tok = f"-Δ{ext_n}"
            elif d == "realbook_minus":
                mm_tok = f"-maj{ext_n}"
            elif d == "berklee_jazz":
                mm_tok = f"-Maj{ext_n}"
            elif d in ("studio_compact", "european_jazz"):
                mm_tok = f"mM{ext_n}"
            elif d in ("vintage_copyist", "fakebook_alt"):
                mm_tok = f"mΔ{ext_n}"
            elif d == "unicode_engraved":
                mm_tok = f"−Δ{ext_n}"
            else:
                mm_tok = q[: len(q) - len(tail)]
            q = f"{mm_tok}{tail}"
        elif re.match(r"^(?:maj|Maj|MAJ|M)(?!\d)(?=$|[^a-zA-Z0-9]|add|sus)", q):
            # 3. Bare major triad ('Cmaj', 'CM') must NOT become maj7 ('CΔ')
            pass
        else:
            # 4. Major 7/9/11/13 (including bare 'Δ' / '△' / '▲' which always means maj7)
            m_mj = re.match(
                r"^(?:(?:maj|Maj|MAJ|Ma|ma|M)(\d+)|(7M)(?=$|[^a-zA-Z0-9])|(Δ|∆|△|▲)(\d*))(.*)$",
                q,
            )
            if m_mj:
                is_bare_tri = m_mj.group(3) is not None and not (m_mj.group(4) or "")
                ext_n = m_mj.group(1) or ("7" if m_mj.group(2) else (m_mj.group(4) or "7"))
                tail = m_mj.group(5)
                if v == "triangle_open":
                    mj_tok = f"△{ext_n}"
                elif v == "triangle_filled":
                    mj_tok = f"▲{ext_n}"
                elif v == "ma7_title":
                    mj_tok = f"Ma{ext_n}"
                elif v == "ma7_lower":
                    mj_tok = f"ma{ext_n}"
                elif v == "euro_7M":
                    mj_tok = "7M" if ext_n == "7" else f"M{ext_n}"
                elif d == "realbook_symbol":
                    mj_tok = "Δ" if is_bare_tri else f"Δ{ext_n}"
                elif d == "realbook_minus":
                    mj_tok = f"maj{ext_n}"
                elif d == "berklee_jazz":
                    mj_tok = f"Maj{ext_n}"
                elif d == "studio_compact":
                    mj_tok = f"M{ext_n}"
                elif d == "vintage_copyist":
                    mj_tok = f"Ma{ext_n}"
                elif d == "unicode_engraved":
                    mj_tok = f"△{ext_n}"
                elif d == "european_jazz":
                    mj_tok = "7M" if ext_n == "7" else f"ma{ext_n}"
                elif d == "fakebook_alt":
                    mj_tok = f"ma{ext_n}"
                elif d == "realbook_triangle":
                    mj_tok = f"▲{ext_n}"
                else:
                    mj_tok = q[: len(q) - len(tail)]
                q = f"{mj_tok}{tail}"
            else:
                # 5. Plain minor ('m', 'min', 'mi', '-', '−')
                m_min = re.match(r"^(?:min|mi|m(?!aj|a\d)|-)(?=\d|$|[^a-z]|add)(.*)$", q)
                if m_min:
                    tail = m_min.group(1)
                    if v == "min_full":
                        min_tok = "min"
                    elif v == "mi_short":
                        min_tok = "mi"
                    elif v == "unicode_minus":
                        min_tok = "−"
                    elif d in ("realbook_symbol", "realbook_minus", "berklee_jazz", "realbook_triangle"):
                        min_tok = "-"
                    elif d == "studio_compact":
                        min_tok = "m"
                    elif d == "vintage_copyist":
                        min_tok = "mi"
                    elif d == "unicode_engraved":
                        min_tok = "−"
                    elif d in ("european_jazz", "fakebook_alt"):
                        min_tok = "min"
                    else:
                        min_tok = q[: len(q) - len(tail)]
                    q = f"{min_tok}{tail}"
                else:
                    # 6. Diminished ('dim', 'o', '°', 'º')
                    m_dim = re.match(r"^(?:dim|o|°|º)(?=\d|$|[^a-zA-Z])(.*)$", q)
                    if m_dim:
                        tail = m_dim.group(1)
                        if v == "deg_masc":
                            dim_tok = "º"
                        elif d in ("realbook_symbol", "unicode_engraved", "european_jazz", "realbook_triangle"):
                            dim_tok = "°"
                        elif d == "realbook_minus":
                            dim_tok = "dim"
                        elif d in ("berklee_jazz", "studio_compact", "fakebook_alt"):
                            dim_tok = "o"
                        elif d == "vintage_copyist":
                            dim_tok = "º"
                        else:
                            dim_tok = q[: len(q) - len(tail)]
                        q = f"{dim_tok}{tail}"
                    else:
                        # 7. Augmented ('aug', 'aug7', '+', '+7', '7+')
                        m_aug_ext = re.match(r"^(?:aug|\+)(\d+)(.*)$", q)
                        m_num_plus = re.match(r"^(\d+)\+(.*)$", q)
                        m_aug_tri = re.match(r"^(?:aug|\+)(?=$|[^a-zA-Z0-9])(.*)$", q)
                        if m_aug_ext or m_num_plus:
                            ext_n = m_aug_ext.group(1) if m_aug_ext else m_num_plus.group(1)
                            tail = m_aug_ext.group(2) if m_aug_ext else m_num_plus.group(2)
                            if d in ("european_jazz", "fakebook_alt"):
                                q = f"aug{ext_n}{tail}"
                            elif d in ("studio_compact", "vintage_copyist", "unicode_engraved") or v == "vintage_signs":
                                q = f"{ext_n}+{tail}"
                            elif d in ("realbook_symbol", "realbook_minus", "berklee_jazz", "realbook_triangle"):
                                q = f"+{ext_n}{tail}"
                        elif m_aug_tri:
                            tail = m_aug_tri.group(1)
                            if d in ("european_jazz", "realbook_triangle"):
                                q = f"aug{tail}"
                            elif d != "standard":
                                q = f"+{tail}"

    # 8. Suspended 'sus4' -> 'sus' ('7sus4' -> '7sus', '9sus4' -> '9sus')
    if d in (
        "realbook_symbol", "realbook_minus", "studio_compact",
        "vintage_copyist", "unicode_engraved", "fakebook_alt", "realbook_triangle",
    ) or v in ("vintage_signs", "unicode_acc"):
        q = re.sub(r"^(\d*)sus4(?=$|[^0-9])", r"\1sus", q)

    # 9. Vintage altered dominants ('7-9', '7+9', '7-5', '7+5', '7+11', '7-13') & Unicode ('7(♭9)', '7(♯9)')
    if d == "vintage_copyist" or v == "vintage_signs":
        if re.match(r"^(?:7|9|13)", q):
            q = re.sub(r"\(?\s*(?:b|♭|-)\s*(5|9|13)\s*\)?", r"-\1", q)
            q = re.sub(r"\(?\s*(?:#|♯|\+)\s*(5|9|11)\s*\)?", r"+\1", q)
    elif d == "unicode_engraved" or v == "unicode_acc":
        if re.match(r"^(?:7|9|13)", q):
            q = re.sub(r"\(?\s*(?:b|♭|-)\s*(5|9|13)\s*\)?", r"(♭\1)", q)
            q = re.sub(r"\(?\s*(?:#|♯|\+)\s*(5|9|11)\s*\)?", r"(♯\1)", q)

    return _wrap_parens(f"{root}{q}{bass}")


def _split_chord_superscript(disp_text: str) -> Tuple[str, str, str]:
    """Split a formatted chord symbol into ``(base, superscript_ext, trailing_bass)``.

    Examples:
        ``"A-7"`` -> ``("A-", "7", "")``
        ``"F#-7b5"`` -> ``("F#-", "7b5", "")``
        ``"Gmaj7"`` -> ``("G", "maj7", "")``
        ``"B7b9"`` -> ``("B", "7b9", "")``
        ``"E-7/G"`` -> ``("E-", "7", "/G")``
    """
    norm = disp_text.replace("\u2212", "-").replace("\u2013", "-")
    main, bass = _split_trailing_chord_bass(norm)
    m = re.match(
        r"^([A-Ga-g][#b♯♭♮𝄪𝄫]{0,2}(?:-|m(?!aj|a\d)|min|mi|°|º|ø|Ø|∅|⌀|\+)?)((?:\d|maj\d|Maj\d|MAJ\d|Ma\d|ma\d|M\d|add|sus|dim|aug|alt|Δ|∆|△|▲|no|\().*)$",
        main,
    )
    if not m:
        return main, "", bass
    base, ext = m.group(1), m.group(2)
    return base, ext, bass


def _split_stacked_chord_alterations(ext: str) -> Optional[Tuple[str, str, str, bool]]:
    """Split an extension string with 2+ alterations into ``(prefix, top_alt, bot_alt, had_parens)``."""
    if not ext:
        return None
    # Form 1: C7(b9/#11), C7(#9,b13), C7(♭9/♯11)
    m_sep = re.match(
        r"^(.*?)\(\s*([#b♯♭+-]?\d+)\s*[/,]\s*([#b♯♭+-]?\d+)\s*\)$",
        ext,
    )
    if m_sep:
        return m_sep.group(1), m_sep.group(2), m_sep.group(3), True
    # Form 2: C7(b9)(#11)
    m_two_p = re.match(
        r"^(.*?)\(\s*([#b♯♭+-]\d+)\s*\)\s*\(\s*([#b♯♭+-]\d+)\s*\)$",
        ext,
    )
    if m_two_p:
        return m_two_p.group(1), m_two_p.group(2), m_two_p.group(3), True
    # Form 3: C7b9#11, C7#9b13, C7-9+11 (adjacent explicit sign+digit pairs)
    m_adj = re.match(
        r"^(.*?)([#b♯♭+-](?:5|9|11|13))([#b♯♭+-](?:5|9|11|13))$",
        ext,
    )
    if m_adj and m_adj.group(1):
        return m_adj.group(1), m_adj.group(2), m_adj.group(3), False
    # Form 4: C7#5(b9), C7b5(b9), C7#9(b13), C9#5(b9) (unparenthesized + parenthesized alt)
    m_mix_r = re.match(
        r"^(.*?)([#b♯♭+-](?:5|9|11|13))\s*\(\s*([#b♯♭+-](?:5|9|11|13))\s*\)$",
        ext,
    )
    if m_mix_r and m_mix_r.group(1):
        return m_mix_r.group(1), m_mix_r.group(2), f"({m_mix_r.group(3)})", False
    # Form 5: C7(#5)b9, C7(b9)#11 (parenthesized + unparenthesized alt)
    m_mix_l = re.match(
        r"^(.*?)\(\s*([#b♯♭+-](?:5|9|11|13))\s*\)\s*([#b♯♭+-](?:5|9|11|13))$",
        ext,
    )
    if m_mix_l and m_mix_l.group(1):
        return m_mix_l.group(1), f"({m_mix_l.group(2)})", m_mix_l.group(3), False
    return None


def _draw_realbook_minus_bar(
    canvas: Any,
    stroke_mod: Any,
    x_start: float,
    y_center: float,
    width_px: float,
    line_w: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    sub_boxes: Optional[List[Dict[str, Any]]] = None,
    dy_tilt_range: Optional[Tuple[float, float]] = None,
) -> float:
    """Draw a crisp horizontal Real Book minor minus stroke (mid-height or high-superscript)."""
    x0 = float(x_start)
    x1 = x0 + float(width_px)
    xm = 0.5 * (x0 + x1)
    t_lo, t_hi = dy_tilt_range if dy_tilt_range is not None else (-0.04, 0.04)
    dy_tilt = float(np_rng.uniform(t_lo, t_hi)) * width_px
    dy_bow = float(np_rng.uniform(-0.03, 0.03)) * width_px
    pts = np.array(
        [
            [x0, y_center - 0.5 * dy_tilt],
            [xm, y_center + dy_bow],
            [x1, y_center + 0.5 * dy_tilt],
        ],
        dtype=np.float64,
    )
    stroke_mod.draw_calligraphic_polyline(canvas, pts, ink_rgb, float(line_w), style, kind="text")
    pad_hw = 0.5 * float(line_w)
    if sub_boxes is not None:
        sub_boxes.append(
            {
                "x0": round(float(pts[:, 0].min() - pad_hw), 2),
                "y0": round(float(pts[:, 1].min() - pad_hw), 2),
                "x1": round(float(pts[:, 0].max() + pad_hw), 2),
                "y1": round(float(pts[:, 1].max() + pad_hw), 2),
                "class_name": "chord_symbol",
                "orientation_deg": 0.0,
                "text": "-",
            }
        )
    return x1


def _draw_realbook_continuation_slash(
    canvas: Any,
    stroke_mod: Any,
    x_start: float,
    y_baseline: float,
    sz_px: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    sub_boxes: Optional[List[Dict[str, Any]]] = None,
) -> float:
    """Draw a bold Real Book handwritten diagonal chord-continuation slash ('/')."""
    w_sl = sz_px * float(np_rng.uniform(0.36, 0.48))
    h_sl = sz_px * float(np_rng.uniform(0.76, 0.88))
    x0 = float(x_start)
    x1 = x0 + w_sl
    y_bot = float(y_baseline) + sz_px * float(np_rng.uniform(0.01, 0.05))
    y_top = float(y_baseline) - h_sl
    xm = 0.5 * (x0 + x1) + float(np_rng.uniform(-0.04, 0.04)) * sz_px
    ym = 0.5 * (y_top + y_bot) + float(np_rng.uniform(-0.03, 0.03)) * sz_px
    lw = max(1.5, sz_px * float(np_rng.uniform(0.120, 0.155)))
    pts = np.array([[x1, y_top], [xm, ym], [x0, y_bot]], dtype=np.float64)
    stroke_mod.draw_calligraphic_polyline(canvas, pts, ink_rgb, float(lw), style, kind="text")
    pad_hw = 0.5 * float(lw)
    if sub_boxes is not None:
        sub_boxes.append(
            {
                "x0": round(float(pts[:, 0].min() - pad_hw), 2),
                "y0": round(float(pts[:, 1].min() - pad_hw), 2),
                "x1": round(float(pts[:, 0].max() + pad_hw), 2),
                "y1": round(float(pts[:, 1].max() + pad_hw), 2),
                "class_name": "chord_symbol",
                "orientation_deg": 0.0,
                "text": "/",
            }
        )
    return x1 + sz_px * 0.10


def _draw_harmony_symbol(
    canvas: Any,
    stroke_mod: Any,
    text: str,
    x: float,
    y_baseline: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
    parentheses: bool = False,
    size_scale: float = 1.0,
) -> float:
    """Render a handwritten chord symbol (<harm>) above/below the staff with Real Book typography."""
    if not text:
        return x
    eff_scale = float(np.clip(size_scale, 0.70, 1.15))
    dialect = str(style.get("chord_shorthand_dialect") or "standard").strip().lower()
    variant = str(style.get("chord_shorthand_variant") or "canonical").strip().lower()
    disp_text = _format_chord_shorthand_dialect(text, dialect, variant=variant)
    is_paren = bool(parentheses) or (
        disp_text.startswith("(") and disp_text.endswith(")") and len(disp_text) > 2
    )
    inner_disp = (
        disp_text[1:-1].strip()
        if (disp_text.startswith("(") and disp_text.endswith(")") and len(disp_text) > 2)
        else disp_text
    )
    final_gt_text = f"({inner_disp})" if is_paren else inner_disp

    # Keep case sensitivity for chord quality (e.g. 'Cm7' vs 'CM7', 'Bb', 'm7b5')
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    if ac_clef > 1e-4:
        y_baseline = y_baseline + float(np_rng.uniform(-0.06, 0.06)) * sp * ac_clef
    elif m_jit > 1e-4:
        y_baseline = y_baseline + float(np_rng.uniform(-0.04, 0.04)) * sp
    y_baseline = max(sp * 1.35, y_baseline)

    script_mode_c = _resolve_l3_script_style(style)
    is_jazz_chord = (
        script_mode_c == "jazz_copyist"
        or str(style.get("chord_font_style") or "").strip().lower() == "jazz"
    )
    base_sz = sp * (1.22 if is_jazz_chord else 1.12) * eff_scale
    chord_style = dict(style)
    chord_style["stroke_opacity"] = max(
        float(style.get("stroke_opacity", style.get("opacity", 0.90))),
        0.86 if is_jazz_chord else 0.82,
    )

    sup_prob = float(np.clip(style.get("chord_superscript_prob", 0.0) or 0.0, 0.0, 1.0))
    use_sup = sup_prob > 0.0 and float(np_rng.random()) < sup_prob
    root_acc_sup_prob = float(np.clip(style.get("chord_root_acc_superscript_prob", 0.0) or 0.0, 0.0, 1.0))
    base, ext, bass = _split_chord_superscript(inner_disp)
    has_minus_qual = base.endswith("-")
    is_cont_slash = inner_disp.strip() == "/"

    slash_layout = str(style.get("chord_slash_layout") or "auto").strip().lower()
    use_horiz_slash = (slash_layout == "horizontal_bar") and bool(bass) and bass.startswith("/")
    use_diag_slash = (
        not is_cont_slash
        and not use_horiz_slash
        and slash_layout != "inline"
        and "/" in final_gt_text
        and expressive_glyphs.is_jazz_realbook_chord_style(style)
        and expressive_glyphs.split_slash_bass_chord(final_gt_text) is not None
    )

    if use_diag_slash:
        cur_x_diag = x - sp * 0.25 * eff_scale

        def _diag_text_fn(
            s: str, rx: float, ry: float, rsz: float, sb: List[Dict[str, Any]]
        ) -> float:
            return _draw_handwritten_text(
                canvas,
                stroke_mod,
                s,
                rx,
                ry,
                rsz,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=(s not in ("(", ")")),
                preserve_case=True,
                sp=sp,
                prose_boxes=sb,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )

        end_x_diag, _ = expressive_glyphs.draw_stacked_diagonal_slash_chord(
            canvas,
            final_gt_text,
            cur_x_diag,
            y_baseline,
            sp,
            ink_rgb,
            chord_style,
            np_rng,
            text_fn=_diag_text_fn,
            size_scale=eff_scale,
            prose_boxes=prose_boxes,
            sys_idx=sys_idx,
            measure_idx=measure_idx,
            part_index=part_index,
        )
        return end_x_diag

    alt_layout = str(style.get("chord_alt_layout") or "auto").strip().lower()
    stack_prob = float(np.clip(style.get("chord_stacked_alt_prob", 0.0) or 0.0, 0.0, 1.0))
    stacked_parts = _split_stacked_chord_alterations(ext) if ext else None
    use_stacked_alt = bool(
        stacked_parts is not None
        and (
            alt_layout == "stacked"
            or (alt_layout != "inline" and stack_prob > 0.0 and float(np_rng.random()) < stack_prob)
        )
    )

    root_part_raw = base[:-1] if has_minus_qual else base
    m_root_acc = re.match(r"^([A-Ga-g])([#b♯♭𝄪𝄫]{1,2})$", root_part_raw)
    use_raised_root_acc = bool(
        m_root_acc is not None
        and root_acc_sup_prob > 0.0
        and float(np_rng.random()) < root_acc_sup_prob
    )

    if not (
        is_cont_slash
        or has_minus_qual
        or use_raised_root_acc
        or (use_sup and ext)
        or use_horiz_slash
        or use_stacked_alt
        or is_paren
    ):
        return _draw_handwritten_text(
            canvas,
            stroke_mod,
            final_gt_text,
            x - sp * 0.25 * eff_scale,
            y_baseline,
            base_sz,
            ink_rgb,
            chord_style,
            np_rng,
            italic=False,
            bold=True,
            preserve_case=True,
            sp=sp,
            prose_boxes=prose_boxes,
            prose_class="chord_symbol",
            sys_idx=sys_idx,
            measure_idx=measure_idx,
            part_index=part_index,
            allow_word_dy=False,
        )

    sub_boxes: List[Dict[str, Any]] = []
    cur_x = x - sp * 0.25 * eff_scale

    def _draw_chord_body(x_in: float, y_in: float, sz_in: float) -> float:
        if is_cont_slash:
            return _draw_realbook_continuation_slash(
                canvas,
                stroke_mod,
                x_in,
                y_in,
                sz_in,
                ink_rgb,
                chord_style,
                np_rng,
                sub_boxes=sub_boxes,
            )
        root_part = base[:-1] if has_minus_qual else base
        root_ends_flat = root_part.endswith(("b", "♭", "𝄫"))
        if use_raised_root_acc and m_root_acc is not None:
            r_let, r_acc = m_root_acc.group(1), m_root_acc.group(2)
            cx = _draw_handwritten_text(
                canvas,
                stroke_mod,
                r_let,
                x_in,
                y_in,
                sz_in,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=True,
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )
            let_x1 = sub_boxes[-1]["x1"] if sub_boxes else cx
            let_y0 = sub_boxes[-1]["y0"] if sub_boxes else (y_in - sz_in * 0.78)
            root_cap_h = max(sz_in * 0.68, y_in - float(let_y0))
            acc_x = max(cx, float(let_x1) + sp * float(np_rng.uniform(0.03, 0.08)) * eff_scale)
            acc_sz = sz_in * float(np_rng.uniform(0.68, 0.76))
            acc_y = max(sp * 0.90, y_in - root_cap_h * float(np_rng.uniform(0.24, 0.34)))
            cx = _draw_handwritten_text(
                canvas,
                stroke_mod,
                r_acc,
                acc_x,
                acc_y,
                acc_sz,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=True,
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )
            last_x1 = sub_boxes[-1]["x1"] if sub_boxes else cx
        else:
            cx = _draw_handwritten_text(
                canvas,
                stroke_mod,
                root_part,
                x_in,
                y_in,
                sz_in,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=True,
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )
            last_x1 = sub_boxes[-1]["x1"] if sub_boxes else cx
            root_y0 = sub_boxes[-1]["y0"] if sub_boxes else (y_in - sz_in * 0.78)
            root_cap_h = max(sz_in * 0.68, y_in - float(root_y0))

        if has_minus_qual:
            gap_pre = sp * float(
                np_rng.uniform(0.13, 0.20) if root_ends_flat else np_rng.uniform(0.09, 0.15)
            ) * eff_scale
            m_x0 = max(cx, float(last_x1) + gap_pre)
            m_w = sz_in * float(np_rng.uniform(0.44, 0.56))
            minus_tilt_range: Optional[Tuple[float, float]] = None
            if use_raised_root_acc and root_ends_flat:
                m_frac = float(np_rng.uniform(0.38, 0.48))
            elif ext and not use_sup:
                m_frac = float(np_rng.uniform(0.38, 0.48))
            elif ext:
                m_frac = float(np_rng.uniform(0.48, 0.58))
            elif float(np_rng.random()) < 0.40:
                # Real Book 1970s high-superscript bare minus mode ('E-', 'A-', etc.):
                # sits near top of cap height with a slight upward left-to-right tilt.
                m_frac = float(np_rng.uniform(0.68, 0.85))
                minus_tilt_range = (-0.10, -0.02)
            else:
                m_frac = float(np_rng.uniform(0.44, 0.54))
            m_y = y_in - root_cap_h * m_frac
            m_lw = max(1.5, sz_in * float(np_rng.uniform(0.125, 0.158)))
            cx = _draw_realbook_minus_bar(
                canvas,
                stroke_mod,
                m_x0,
                m_y,
                m_w,
                m_lw,
                ink_rgb,
                chord_style,
                np_rng,
                sub_boxes=sub_boxes,
                dy_tilt_range=minus_tilt_range,
            )
            last_x1 = sub_boxes[-1]["x1"]

        if use_stacked_alt and stacked_parts is not None:
            pref_ext, alt_top, alt_bot, had_alt_p = stacked_parts
            if pref_ext:
                pref_gap = float(np_rng.uniform(0.08, 0.14) if has_minus_qual else np_rng.uniform(0.05, 0.11))
                pref_x = max(cx + sp * 0.01, float(last_x1) + sp * pref_gap * eff_scale)
                if use_sup:
                    pref_sz = sz_in * float(np_rng.uniform(0.66, 0.74))
                    pref_dy = root_cap_h * (
                        float(np_rng.uniform(0.28, 0.40))
                        if (pref_ext.lower().startswith("maj") or pref_ext.startswith(("Δ", "∆", "△", "▲")))
                        else float(np_rng.uniform(0.42, 0.54))
                    )
                    pref_y = max(sp * 0.95, y_in - pref_dy)
                else:
                    pref_sz = sz_in * 0.94
                    pref_y = y_in
                cx = _draw_handwritten_text(
                    canvas,
                    stroke_mod,
                    pref_ext,
                    pref_x,
                    pref_y,
                    pref_sz,
                    ink_rgb,
                    chord_style,
                    np_rng,
                    italic=False,
                    bold=not bool(chord_style.get("use_stroke_font_only", False)),
                    preserve_case=True,
                    sp=sp,
                    prose_boxes=sub_boxes,
                    prose_class="chord_symbol",
                    allow_word_dy=False,
                )
                last_x1 = sub_boxes[-1]["x1"] if sub_boxes else cx

            if had_alt_p:
                lp_x = max(cx + sp * 0.01, float(last_x1) + sp * 0.04)
                cx = _draw_handwritten_text(
                    canvas,
                    stroke_mod,
                    "(",
                    lp_x,
                    y_in + sp * 0.04,
                    sz_in * 1.06,
                    ink_rgb,
                    chord_style,
                    np_rng,
                    italic=False,
                    bold=False,
                    preserve_case=True,
                    sp=sp,
                    prose_boxes=sub_boxes,
                    prose_class="chord_symbol",
                    allow_word_dy=False,
                )
                last_x1 = sub_boxes[-1]["x1"] if sub_boxes else cx

            alt_x = max(cx + sp * 0.01, float(last_x1) + sp * 0.04)
            alt_sz = sz_in * float(np_rng.uniform(0.50, 0.56))
            alt_top_y = max(sp * 0.85, y_in - root_cap_h * float(np_rng.uniform(0.56, 0.64)))
            alt_bot_y = y_in + sp * float(np_rng.uniform(0.06, 0.14))
            top_cx = _draw_handwritten_text(
                canvas,
                stroke_mod,
                alt_top,
                alt_x,
                alt_top_y,
                alt_sz,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=not bool(chord_style.get("use_stroke_font_only", False)),
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )
            top_x1 = sub_boxes[-1]["x1"] if sub_boxes else top_cx
            bot_cx = _draw_handwritten_text(
                canvas,
                stroke_mod,
                alt_bot,
                alt_x,
                alt_bot_y,
                alt_sz,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=not bool(chord_style.get("use_stroke_font_only", False)),
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )
            bot_x1 = sub_boxes[-1]["x1"] if sub_boxes else bot_cx
            cx = max(top_cx, bot_cx)
            last_x1 = max(top_x1, bot_x1)

            if had_alt_p:
                rp_x = max(cx + sp * 0.01, float(last_x1) + sp * 0.04)
                cx = _draw_handwritten_text(
                    canvas,
                    stroke_mod,
                    ")",
                    rp_x,
                    y_in + sp * 0.04,
                    sz_in * 1.06,
                    ink_rgb,
                    chord_style,
                    np_rng,
                    italic=False,
                    bold=False,
                    preserve_case=True,
                    sp=sp,
                    prose_boxes=sub_boxes,
                    prose_class="chord_symbol",
                    allow_word_dy=False,
                )
        elif ext:
            ext_gap = float(np_rng.uniform(0.08, 0.14) if has_minus_qual else np_rng.uniform(0.05, 0.11))
            ext_x = max(cx + sp * 0.01, float(last_x1) + sp * ext_gap * eff_scale)
            if use_sup:
                if ext.lower().startswith("maj") or ext.startswith(("Δ", "∆", "△", "▲")):
                    sup_sz = sz_in * float(np_rng.uniform(0.66, 0.74))
                    sup_dy = root_cap_h * float(np_rng.uniform(0.28, 0.40))
                else:
                    sup_sz = sz_in * float(np_rng.uniform(0.68, 0.76))
                    sup_dy = root_cap_h * float(np_rng.uniform(0.42, 0.54))
                ext_y = max(sp * 0.95, y_in - sup_dy)
            else:
                sup_sz = sz_in * 0.94
                ext_y = y_in
            cx = _draw_handwritten_text(
                canvas,
                stroke_mod,
                ext,
                ext_x,
                ext_y,
                sup_sz,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=not bool(chord_style.get("use_stroke_font_only", False)),
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )
        return cx

    if is_paren:
        paren_sz = base_sz * (1.28 if use_horiz_slash else 1.02)
        paren_y = y_baseline + (sp * 0.20 if use_horiz_slash else 0.0)
        cur_x = _draw_handwritten_text(
            canvas,
            stroke_mod,
            "(",
            cur_x,
            paren_y,
            paren_sz,
            ink_rgb,
            chord_style,
            np_rng,
            italic=False,
            bold=False,
            preserve_case=True,
            sp=sp,
            prose_boxes=sub_boxes,
            prose_class="chord_symbol",
            allow_word_dy=False,
        )
        if sub_boxes:
            cur_x = max(cur_x + sp * 0.02, float(sub_boxes[-1]["x1"]) + sp * 0.04)

    if use_horiz_slash:
        bass_note = bass[1:]
        top_sz = base_sz * 0.84
        bot_sz = base_sz * 0.82
        top_y = max(sp * 1.15, y_baseline - sp * 0.72)
        bar_y = y_baseline - sp * 0.45
        bot_y = y_baseline + sp * 0.58

        est_top_w = text_layout.estimate_text_width(f"{base}{ext}", top_sz)
        est_bass_w = text_layout.estimate_text_width(bass_note, bot_sz)
        x_top_start = cur_x + max(0.0, 0.5 * (est_bass_w - est_top_w))

        top_idx0 = len(sub_boxes)
        top_end_x = _draw_chord_body(x_top_start, top_y, top_sz)
        top_slice = sub_boxes[top_idx0:]
        top_x0 = min(b["x0"] for b in top_slice) if top_slice else x_top_start
        top_x1 = max(b["x1"] for b in top_slice) if top_slice else top_end_x

        bass_x = max(cur_x, 0.5 * (top_x0 + top_x1) - 0.5 * est_bass_w)
        bot_idx0 = len(sub_boxes)
        bot_end_x = _draw_handwritten_text(
            canvas,
            stroke_mod,
            bass_note,
            bass_x,
            bot_y,
            bot_sz,
            ink_rgb,
            chord_style,
            np_rng,
            italic=False,
            bold=True,
            preserve_case=True,
            sp=sp,
            prose_boxes=sub_boxes,
            prose_class="chord_symbol",
            allow_word_dy=False,
        )
        bot_slice = sub_boxes[bot_idx0:]
        bot_x0 = min(b["x0"] for b in bot_slice) if bot_slice else bass_x
        bot_x1 = max(b["x1"] for b in bot_slice) if bot_slice else bot_end_x

        bar_x0 = min(top_x0, bot_x0) - sp * 0.06
        bar_x1 = max(top_x1, bot_x1) + sp * 0.06
        bar_xm = 0.5 * (bar_x0 + bar_x1)
        bar_w_px = max(sp * 0.6, bar_x1 - bar_x0)
        bar_tilt = float(np_rng.uniform(-0.025, 0.025)) * bar_w_px
        bar_bow = float(np_rng.uniform(-0.02, 0.02)) * bar_w_px
        bar_lw = max(1.3, base_sz * 0.105)
        bar_pts = np.array(
            [[bar_x0, bar_y - 0.5 * bar_tilt], [bar_xm, bar_y + bar_bow], [bar_x1, bar_y + 0.5 * bar_tilt]],
            dtype=np.float64,
        )
        stroke_mod.draw_calligraphic_polyline(canvas, bar_pts, ink_rgb, float(bar_lw), chord_style, kind="text")
        pad_hw = 0.5 * float(bar_lw)
        sub_boxes.append(
            {
                "x0": round(float(bar_pts[:, 0].min() - pad_hw), 2),
                "y0": round(float(bar_pts[:, 1].min() - pad_hw), 2),
                "x1": round(float(bar_pts[:, 0].max() + pad_hw), 2),
                "y1": round(float(bar_pts[:, 1].max() + pad_hw), 2),
                "class_name": "chord_symbol",
                "orientation_deg": 0.0,
                "text": "/",
            }
        )
        cur_x = max(top_end_x, bot_end_x, bar_x1 + sp * 0.06)
    else:
        cur_x = _draw_chord_body(cur_x, y_baseline, base_sz)
        last_ink_x1 = max(b["x1"] for b in sub_boxes) if sub_boxes else cur_x
        if bass:
            bass_x = max(cur_x + sp * 0.01, float(last_ink_x1) + sp * float(np_rng.uniform(0.04, 0.09)))
            cur_x = _draw_handwritten_text(
                canvas,
                stroke_mod,
                bass,
                bass_x,
                y_baseline,
                base_sz * 0.94,
                ink_rgb,
                chord_style,
                np_rng,
                italic=False,
                bold=True,
                preserve_case=True,
                sp=sp,
                prose_boxes=sub_boxes,
                prose_class="chord_symbol",
                allow_word_dy=False,
            )

    if is_paren:
        paren_sz = base_sz * (1.28 if use_horiz_slash else 1.02)
        paren_y = y_baseline + (sp * 0.20 if use_horiz_slash else 0.0)
        max_ink_x1 = max(b["x1"] for b in sub_boxes) if sub_boxes else cur_x
        rp_x = max(cur_x + sp * 0.02, float(max_ink_x1) + sp * 0.04)
        cur_x = _draw_handwritten_text(
            canvas,
            stroke_mod,
            ")",
            rp_x,
            paren_y,
            paren_sz,
            ink_rgb,
            chord_style,
            np_rng,
            italic=False,
            bold=False,
            preserve_case=True,
            sp=sp,
            prose_boxes=sub_boxes,
            prose_class="chord_symbol",
            allow_word_dy=False,
        )

    if prose_boxes is not None and sub_boxes:
        pb_ch: Dict[str, Any] = {
            "x0": min(b["x0"] for b in sub_boxes),
            "y0": min(b["y0"] for b in sub_boxes),
            "x1": max(b["x1"] for b in sub_boxes),
            "y1": max(b["y1"] for b in sub_boxes),
            "class_name": "chord_symbol",
            "orientation_deg": 0.0,
            "text": final_gt_text,
        }
        if sys_idx is not None:
            pb_ch["sys_idx"] = int(sys_idx)
        if measure_idx is not None:
            pb_ch["measure_idx"] = int(measure_idx)
        if part_index is not None:
            pb_ch["part_index"] = int(part_index)
        prose_boxes.append(pb_ch)
    return cur_x


def _draw_rehearsal_mark(
    canvas: Any,
    stroke_mod: Any,
    text: str,
    enclosure: str,
    x: float,
    y_baseline: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    above_harm_xs: Optional[Sequence[float]] = None,
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
) -> None:
    """Render a handwritten rehearsal mark (<reh>) with box, circle, diamond, bracket, or plain letter enclosure."""
    if not text:
        return
    enc = (enclosure or "rectangle").strip().lower()
    if enc == "auto":
        u = float(np_rng.random())
        enc = "none" if u < 0.50 else ("rectangle" if u < 0.85 else "circle")

    if above_harm_xs and any(abs(float(hx_a) - x) <= sp * 4.0 for hx_a in above_harm_xs):
        y_baseline = max(sp * 1.75, y_baseline - sp * 1.70)

    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    reh_tilt_rad = 0.0
    if ac_clef > 1e-4:
        y_baseline = y_baseline + float(np_rng.uniform(-0.09, 0.09)) * sp * ac_clef
        reh_tilt_rad = math.radians(float(np_rng.uniform(-4.0, 4.0)) * ac_clef)
    elif m_jit > 1e-4:
        y_baseline = y_baseline + float(np_rng.uniform(-0.04, 0.04)) * sp
        reh_tilt_rad = math.radians(float(np_rng.uniform(-2.5, 2.5)) * min(1.0, m_jit / 3.0))

    sz = sp * 1.18
    y_baseline = max(sp * 1.75, y_baseline)
    tx0 = x - sp * 0.15
    tx1 = _draw_handwritten_text(
        canvas,
        stroke_mod,
        text,
        tx0,
        y_baseline,
        sz,
        ink_rgb,
        style,
        np_rng,
        italic=False,
        bold=True,
        sp=sp,
        prose_boxes=prose_boxes,
        prose_class="rehearsal_mark",
        sys_idx=sys_idx,
        measure_idx=measure_idx,
        part_index=part_index,
    )
    w_box = max(sp * 1.15, tx1 - tx0)
    cx = tx0 + 0.5 * w_box
    cy = y_baseline - sz * 0.42
    rx = 0.5 * w_box + sp * 0.38
    ry = sz * 0.72 + sp * 0.20
    frame_w = max(0.95, sp * 0.12)

    def _rot_frame(pts: np.ndarray) -> np.ndarray:
        if abs(reh_tilt_rad) < 1e-5:
            return pts
        c_r, s_r = math.cos(reh_tilt_rad), math.sin(reh_tilt_rad)
        dx_f = pts[:, 0] - cx
        dy_f = pts[:, 1] - cy
        return np.column_stack((cx + dx_f * c_r - dy_f * s_r, cy + dx_f * s_r + dy_f * c_r))

    if enc in ("rectangle", "square"):
        if enc == "square":
            r_sq = max(rx, ry)
            rx = ry = r_sq
        box = np.array(
            [
                [cx - rx, cy - ry],
                [cx + rx, cy - ry],
                [cx + rx, cy + ry],
                [cx - rx, cy + ry],
                [cx - rx, cy - ry],
            ],
            dtype=np.float64,
        ) + np_rng.normal(0.0, sp * 0.04, size=(5, 2))
        stroke_mod.draw_calligraphic_polyline(canvas, _rot_frame(box), ink_rgb, frame_w, style, kind="annotation")
    elif enc in ("circle", "oval"):
        if enc == "circle":
            r_c = max(rx, ry) * 1.05
            rx = ry = r_c
        angs = np.linspace(0.0, 2.0 * math.pi, 22)
        ring = np.column_stack(
            [
                cx + rx * np.cos(angs) + np_rng.normal(0.0, sp * 0.03, size=angs.size),
                cy + ry * np.sin(angs) + np_rng.normal(0.0, sp * 0.03, size=angs.size),
            ]
        )
        stroke_mod.draw_calligraphic_polyline(canvas, _rot_frame(ring), ink_rgb, frame_w, style, kind="annotation")
    elif enc == "diamond":
        dx_d = rx * 1.38
        dy_d = ry * 1.38
        diam = np.array(
            [
                [cx, cy - dy_d],
                [cx + dx_d, cy],
                [cx, cy + dy_d],
                [cx - dx_d, cy],
                [cx, cy - dy_d],
            ],
            dtype=np.float64,
        ) + np_rng.normal(0.0, sp * 0.04, size=(5, 2))
        stroke_mod.draw_calligraphic_polyline(canvas, _rot_frame(diam), ink_rgb, frame_w, style, kind="annotation")
    elif enc == "bracket":
        hook_w = max(sp * 0.28, rx * 0.30)
        left_br = np.array(
            [
                [cx - rx + hook_w, cy - ry],
                [cx - rx, cy - ry],
                [cx - rx, cy + ry],
                [cx - rx + hook_w, cy + ry],
            ],
            dtype=np.float64,
        ) + np_rng.normal(0.0, sp * 0.03, size=(4, 2))
        right_br = np.array(
            [
                [cx + rx - hook_w, cy - ry],
                [cx + rx, cy - ry],
                [cx + rx, cy + ry],
                [cx + rx - hook_w, cy + ry],
            ],
            dtype=np.float64,
        ) + np_rng.normal(0.0, sp * 0.03, size=(4, 2))
        stroke_mod.draw_calligraphic_polyline(canvas, _rot_frame(left_br), ink_rgb, frame_w, style, kind="annotation")
        stroke_mod.draw_calligraphic_polyline(canvas, _rot_frame(right_br), ink_rgb, frame_w, style, kind="annotation")


def _draw_figured_bass(
    canvas: Any,
    stroke_mod: Any,
    figures: Sequence[str],
    extend: bool,
    x: float,
    y_top_row: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
) -> None:
    """Render stacked handwritten figured bass numerals (<fb>) with optional slash & extender."""
    if not figures and not extend:
        return
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    sz = sp * 0.88
    row_step = sp * 1.12
    w_line = max(0.85, sp * 0.10)
    last_x = x
    for idx, raw_fig in enumerate(figures):
        fb_dy = float(np_rng.uniform(-0.09, 0.09)) * sp * ac_clef if ac_clef > 1e-4 else 0.0
        fb_dx = float(np_rng.uniform(-0.06, 0.06)) * sp * ac_clef if ac_clef > 1e-4 else 0.0
        ry = y_top_row + idx * row_step + fb_dy
        has_slash = raw_fig.endswith("/")
        txt = raw_fig[:-1] if has_slash else raw_fig
        end_x = _draw_handwritten_text(
            canvas,
            stroke_mod,
            txt,
            x - sp * 0.22 + fb_dx,
            ry,
            sz,
            ink_rgb,
            style,
            np_rng,
            italic=False,
            bold=False,
            preserve_case=True,
            sp=sp,
            prose_boxes=prose_boxes,
            prose_class="figured_bass",
            sys_idx=sys_idx,
            measure_idx=measure_idx,
            part_index=part_index,
        )
        if has_slash:
            slash = np.array(
                [[x - sp * 0.18 + fb_dx, ry + sp * 0.12], [end_x + sp * 0.14, ry - sz * 0.92]],
                dtype=np.float64,
            )
            stroke_mod.draw_calligraphic_polyline(canvas, slash, ink_rgb, w_line, style, kind="text")
        last_x = max(last_x, end_x)
    if extend:
        ext_y = y_top_row + max(0, len(figures) - 1) * row_step - sp * 0.10
        ext_tilt = float(np_rng.uniform(-0.08, 0.08)) * sp * ac_clef if ac_clef > 1e-4 else 0.0
        ext_pts = np.array([[last_x + sp * 0.12, ext_y], [last_x + sp * 2.10, ext_y + ext_tilt]], dtype=np.float64)
        stroke_mod.draw_calligraphic_polyline(canvas, ext_pts, ink_rgb, w_line, style, kind="text")


def _draw_custos(
    canvas: Any,
    stroke_mod: Any,
    x: float,
    y: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Render an 18c/19c right-margin custos (direct) indicating the next system's opening pitch."""
    w = max(0.9, sp * 0.13)
    pts = np.array(
        [
            [x - sp * 0.28, y + sp * 0.12],
            [x, y - sp * 0.26],
            [x + sp * 0.22, y + sp * 0.18],
            [x + sp * 0.48, y - sp * 0.34],
            [x + sp * 0.68, y - sp * 0.95],
        ],
        dtype=np.float64,
    ) + np_rng.normal(0.0, sp * 0.03, size=(5, 2))
    stroke_mod.draw_calligraphic_polyline(canvas, pts, ink_rgb, w, style, kind="annotation")


def _draw_ditto_repeat(
    canvas: Any,
    stroke_mod: Any,
    cx: float,
    cy: float,
    sp: float,
    bars: int,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Render handwritten 1-bar ('%', mrep-1), 2-bar ('//', mrep-2), or 4-bar ('//4', mrep-4) ditto repeat shorthand."""
    glyph_variants.draw_measure_repeat(canvas, cx, cy, sp, bars, ink_rgb, style, np_rng)


def _plan_measure_repeat_anchors(
    measures: Sequence[Any],
    sys_lo: int,
    sys_hi: int,
) -> Dict[int, Tuple[int, bool]]:
    """Map measure index -> (mrep_bars, on_right_barline) for bars that should draw a measure-repeat symbol.

    - 1-bar repeat (size=1): draw centered inside every repeated bar (on_right_barline=False).
    - 2-bar repeat (size=2): partition consecutive size=2 bars into 2-bar blocks; draw ONCE
      on the barline between bar 1 and bar 2 (right barline of bar 1) when both are on this system,
      or centered in bar 1 if split across a system break.
    - 4-bar repeat (size=4): partition consecutive size=4 bars into 4-bar blocks; draw ONCE
      on the center barline between bar 2 and bar 3 (right barline of bar 2) when both are on
      this system, or centered in the middle bar if split across a system break.
    """
    anchors: Dict[int, Tuple[int, bool]] = {}
    n = len(measures)
    i = 0
    while i < n:
        mrep = int(getattr(measures[i], "measure_repeat", 0) or 0)
        if mrep <= 0 or int(getattr(measures[i], "multi_bar_rest", 0) or 0) > 1:
            i += 1
            continue
        if mrep == 1:
            if sys_lo <= i < sys_hi:
                anchors[i] = (1, False)
            i += 1
            continue
        # Contiguous run of identical multi-bar repeat size (2 or 4)
        j = i + 1
        while (
            j < n
            and int(getattr(measures[j], "measure_repeat", 0) or 0) == mrep
            and int(getattr(measures[j], "multi_bar_rest", 0) or 0) <= 1
        ):
            j += 1
        # Chunk the contiguous run into blocks of size `mrep`
        pos = i
        while pos < j:
            blk_end = min(j, pos + mrep)
            blk_len = blk_end - pos
            if blk_len >= 2:
                half = blk_len // 2
                anchor_idx = pos + half - 1
                next_idx = pos + half
                if sys_lo <= anchor_idx < sys_hi:
                    on_right_barline = (sys_lo <= next_idx < sys_hi)
                    anchors[anchor_idx] = (mrep, on_right_barline)
            else:
                if sys_lo <= pos < sys_hi:
                    anchors[pos] = (mrep, False)
            pos = blk_end
        i = j
    return anchors


def _draw_dynamic_marking(
    canvas: Any,
    stroke_mod: Any,
    text: str,
    cx: float,
    cy: float,
    sp: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Draw calligraphic italic dynamics (8 archetypes via expressive_glyphs)."""
    expressive_glyphs.draw_dynamic_variant(
        canvas,
        text,
        cx,
        cy,
        sp,
        ink_rgb,
        style,
        np_rng,
        dynamic_letter_style=style.get("dynamic_letter_style"),
        dynamic_shared_ff_bar_prob=style.get("dynamic_shared_ff_bar_prob"),
        dynamic_enclosure=style.get("dynamic_enclosure"),
    )


def _modulate_event_style(
    base_style: Dict[str, Any],
    beat_offset: float,
    rel_m: int,
    n_meas_in_sys: int,
    u_in_bar: float,
    *,
    db: Optional[float] = None,
    pa: Optional[float] = None,
    base_stroke_scale: Optional[float] = None,
    base_fill_density: Optional[float] = None,
    base_opacity: Optional[float] = None,
    scratch: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply subtle metric downbeat weight boost & phrase-arc pressure modulation."""
    if db is None:
        raw_db = float(styles.resolve_ductus_param(base_style, "downbeat_weight_boost", 0.0))
        db = 0.0 if raw_db < 0.0 else (0.42 if raw_db > 0.42 else raw_db)
    if pa is None:
        raw_pa = float(styles.resolve_ductus_param(base_style, "phrase_arc_mod", 0.0))
        pa = 0.0 if raw_pa < 0.0 else (0.40 if raw_pa > 0.40 else raw_pa)
    if db <= 1e-4 and pa <= 1e-4:
        return base_style
    ev_style = scratch if scratch is not None else dict(base_style)
    is_downbeat = (beat_offset % 4.0) < 0.08
    sys_u = (rel_m + u_in_bar) / max(1.0, float(n_meas_in_sys))
    if sys_u < 0.0:
        sys_u = 0.0
    elif sys_u > 1.0:
        sys_u = 1.0
    arc = math.sin(math.pi * sys_u) - 0.45
    pressure = 1.0 + (db if is_downbeat else -0.15 * db * u_in_bar) + pa * arc
    bs = float(base_style.get("stroke_scale", 1.0)) if base_stroke_scale is None else base_stroke_scale
    bf = float(base_style.get("notehead_fill_density", 1.0)) if base_fill_density is None else base_fill_density
    has_note_alpha = base_style.get("note_ink_alpha") is not None
    bo = (
        float(base_style["note_ink_alpha"])
        if has_note_alpha
        else (float(base_style.get("stroke_opacity", base_style.get("opacity", 0.92))) if base_opacity is None else base_opacity)
    )
    ss = bs * pressure
    ev_style["stroke_scale"] = 0.45 if ss < 0.45 else (2.20 if ss > 2.20 else ss)
    fd = bf * pressure
    ev_style["notehead_fill_density"] = 0.25 if fd < 0.25 else (1.50 if fd > 1.50 else fd)
    op = bo * (0.94 + 0.08 * pressure)
    min_op = 0.05 if has_note_alpha else 0.25
    clamped_op = min_op if op < min_op else (1.0 if op > 1.0 else op)
    ev_style["stroke_opacity"] = clamped_op
    if has_note_alpha:
        ev_style["note_ink_alpha"] = clamped_op
    return ev_style


def _fit_text_size_and_x(
    text: str,
    desired_sz: float,
    min_sz: float,
    max_w: float,
    page_w: float,
    *,
    align: str = "center",
    margin_x: float = 48.0,
    right_edge: Optional[float] = None,
    char_w_ratio: float = 0.52,
) -> Tuple[float, float]:
    """Scale font size smoothly (never truncating text) and compute aligned x position."""
    n_ch = max(1, len(text))
    est_w = float(n_ch) * desired_sz * char_w_ratio
    if est_w > max_w and max_w > 1.0:
        sz = max(min_sz, max_w / (float(n_ch) * char_w_ratio))
    else:
        sz = desired_sz
    est_w_fit = float(n_ch) * sz * char_w_ratio
    if align == "right":
        r_edge = float(right_edge) if right_edge is not None else float(page_w) - margin_x
        tx = max(margin_x, r_edge - est_w_fit)
    elif align == "left":
        tx = margin_x
    else:
        tx = max(margin_x, 0.5 * (float(page_w) - est_w_fit))
    return float(sz), float(tx)


def _draw_page_furniture(
    canvas: Any,
    score: ParsedScore,
    systems: Sequence[SystemLayout],
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    ink_rgb: Optional[Any] = None,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Draw score metadata headers/footers (title, subtitle, creators, copyright) and page furniture."""
    mode = str(style.get("page_furniture_mode") or "none").strip().lower()
    render_meta = bool(style.get("render_score_metadata", True))
    meta = _extract_score_metadata(score)
    use_real_meta = bool(render_meta and meta["has_real_meta"])

    if (mode == "none" and not use_real_meta) or not systems:
        return
    ref_sys = next((s for s in systems if not s.is_blank_prerule and s.staves), None)
    if ref_sys is None:
        ref_sys = systems[0] if systems[0].staves else None
    if ref_sys is None or not ref_sys.staves:
        return
    if ink_rgb is None:
        ink_rgb = style.get("ink_rgb", (0.12, 0.10, 0.08))
    page_w, page_h = float(canvas.width), float(canvas.height)
    sp0 = float(ref_sys.staves[0].sp)
    first_staff_top = float(ref_sys.staves[0].y_center) - 2.0 * sp0
    top_y = max(36.0, min(float(ref_sys.staves[0].y_center) - 5.6 * sp0, page_h * 0.065))
    margin_x = max(page_w * 0.06, min(page_w * 0.18, float(ref_sys.x_left) * 0.85 if ref_sys.x_left > 0 else page_w * 0.06))
    max_title_w = max(120.0, page_w - 2.0 * margin_x)
    min_sz = max(6.0, sp0 * 0.65)
    title = (meta["main_title"] if (use_real_meta and meta["main_title"]) else (score.title or "Etude in D Major")).strip()

    drew_subtitle = False
    drew_right_credit = False
    drew_left_credit = False
    cred_anchor_y = top_y + sp0 * 1.45

    def _maybe_draw_realbook_title_staff(title_baseline_y: float, title_sz: float) -> bool:
        raw_prob = style.get("decorative_title_staff_prob")
        if raw_prob is None:
            is_realbook = (
                mode == "jazz_realbook_chart"
                or str(style.get("modern_preset") or "").strip().lower() == "jazz_leadsheet"
                or str(style.get("annotation_persona") or "").strip().lower() == "jazz_realbook_chart"
            )
            eff_prob = 0.18 if is_realbook else 0.0
        else:
            eff_prob = float(np.clip(float(raw_prob), 0.0, 1.0))
        if eff_prob <= 0.0 or float(np_rng.random()) >= eff_prob:
            return False
        dec_sp = max(4.0, min(sp0, max(4.0, (first_staff_top - 12.0) / 6.0)))
        if first_staff_top < 5.0 * dec_sp + 6.0:
            return False
        use_sys_span = float(ref_sys.x_right) > float(ref_sys.x_left) + sp0 * 8.0
        dec_x0 = float(ref_sys.x_left) if use_sys_span else margin_x
        dec_x1 = float(ref_sys.x_right) if use_sys_span else (page_w - margin_x)
        dec_yc = max(
            2.0 * dec_sp + 4.0,
            min(float(title_baseline_y) - float(title_sz) * 0.35, first_staff_top - 3.0 * dec_sp),
        )
        dec_rgb = style.get("staff_ink_rgb", ink_rgb)
        dec_lw_ratio = float(np.clip(style.get("staff_line_width_ratio", 0.085), 0.045, 0.225))
        dec_lw = max(
            float(style.get("staff_line_min_px", 1.0)),
            dec_sp * dec_lw_ratio * float(style.get("stroke_scale", 1.0)),
        )
        dec_style = dict(style)
        dec_style["staff_pre_ruled"] = True
        dec_style["staff_wobble_px"] = min(0.35, float(style.get("staff_wobble_px", 0.35)))
        dec_style["staff_dry_skip_prob"] = 0.0
        dec_style["staff_opacity"] = float(np.clip(float(style.get("staff_opacity", 0.72)) * 0.85, 0.35, 0.80))
        dec_style["stroke_opacity"] = dec_style["staff_opacity"]
        dec_style["sp"] = dec_sp
        for li in (-2, -1, 0, 1, 2):
            ly = dec_yc + float(li) * dec_sp
            stroke_engine.draw_staff_line(
                canvas=canvas,
                x0=dec_x0,
                x1=dec_x1,
                y_fn=lambda x, y=ly: y if not hasattr(x, "shape") else np.full_like(x, y, dtype=np.float64),
                color_rgb=dec_rgb,
                base_width=dec_lw,
                style=dec_style,
            )
        return True

    if mode == "none":
        title_y = max(28.0, min(top_y, first_staff_top - sp0 * 4.2)) if first_staff_top > sp0 * 5.0 else top_y
        next_y = title_y
        if meta["main_title"]:
            t_sz, t_x = _fit_text_size_and_x(
                title, sp0 * 1.85, min_sz, max_title_w, page_w, align="center", margin_x=margin_x,
            )
            _maybe_draw_realbook_title_staff(title_y, t_sz)
            _draw_handwritten_text(
                canvas, stroke_engine, title, t_x, title_y, t_sz, ink_rgb, style, np_rng,
                bold=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header",
            )
            next_y = title_y + t_sz * 1.15
        if meta["subtitle"] and next_y <= first_staff_top - sp0 * 2.0:
            s_sz, s_x = _fit_text_size_and_x(
                meta["subtitle"], sp0 * 1.16, min_sz, max_title_w * 0.86, page_w, align="center", margin_x=margin_x,
            )
            _draw_handwritten_text(
                canvas, stroke_engine, meta["subtitle"], s_x, next_y, s_sz, ink_rgb, style, np_rng,
                italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="subtitle",
            )
            drew_subtitle = True
            next_y += s_sz * 1.15
        cred_anchor_y = min(next_y, max(title_y + sp0 * 0.9, first_staff_top - sp0 * 2.0))
    elif mode == "jazz_realbook_chart":
        t_up = title.upper()
        sz, tx = _fit_text_size_and_x(
            t_up, sp0 * 2.1, min_sz, max_title_w, page_w, align="center", margin_x=margin_x, char_w_ratio=0.56,
        )
        _maybe_draw_realbook_title_staff(top_y, sz)
        end_x = _draw_handwritten_text(canvas, stroke_engine, t_up, tx, top_y, sz, ink_rgb, style, np_rng, bold=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
        _ul_bow = float(np_rng.uniform(-0.10, 0.10)) * sp0 if float(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0) > 1e-4 else 0.0
        stroke_engine.draw_calligraphic_polyline(
            canvas, np.array([[tx, top_y + sp0 * 0.45], [0.5 * (tx + end_x), top_y + sp0 * 0.42 + _ul_bow], [end_x, top_y + sp0 * 0.40]], dtype=np.float64),
            ink_rgb, max(1.8, sp0 * 0.22), style, kind="annotation",
        )
        if not (use_real_meta and meta["right_credits"]):
            _draw_handwritten_text(canvas, stroke_engine, "MEDIUM SWING", page_w * 0.74, top_y + sp0 * 1.4, sp0 * 0.95, ink_rgb, style, np_rng, bold=True, sp=sp0, prose_boxes=prose_boxes, prose_class="tempo_marking")
        cred_anchor_y = top_y + sz * 1.15
    elif mode == "baroque_archival_folio":
        sz, tx = _fit_text_size_and_x(
            title, sp0 * float(np_rng.uniform(1.45, 1.85)), min_sz, max_title_w * 0.80, page_w, align="center", margin_x=page_w * 0.10,
        )
        tx = max(page_w * 0.10, tx + float(np_rng.uniform(-0.03, 0.03)) * page_w)
        ty = top_y + float(np_rng.uniform(-0.35, 0.35)) * sp0
        _draw_handwritten_text(canvas, stroke_engine, title, tx, ty, sz, ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
        fol_num = int(np_rng.integers(1, 36))
        fol_side = "r" if float(np_rng.random()) < 0.5 else "v"
        _draw_handwritten_text(canvas, stroke_engine, f"fol. {fol_num}{fol_side}", page_w * float(np_rng.uniform(0.83, 0.89)), ty - sp0 * 0.2, sp0 * 0.95, ink_rgb, style, np_rng, italic=True, sp=sp0, prose_boxes=prose_boxes, prose_class="page_number")
        cred_anchor_y = ty + sz * 1.15
    elif mode == "orchestral_conductor_part":
        _draw_handwritten_text(canvas, stroke_engine, "FULL SCORE", page_w * 0.08, top_y, sp0 * 1.4, ink_rgb, style, np_rng, bold=True, sp=sp0, prose_boxes=prose_boxes, prose_class="part_label")
        t_sz, t_tx = _fit_text_size_and_x(
            title, sp0 * 1.5, min_sz, max(100.0, page_w * 0.56), page_w, align="center", margin_x=page_w * 0.25,
        )
        _draw_handwritten_text(canvas, stroke_engine, title, t_tx, top_y, t_sz, ink_rgb, style, np_rng, bold=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
        _draw_handwritten_text(canvas, stroke_engine, str(int(np_rng.integers(1, 24))), page_w * 0.90, top_y, sp0 * 1.2, ink_rgb, style, np_rng, bold=True, sp=sp0, prose_boxes=prose_boxes, prose_class="page_number")
        cred_anchor_y = top_y + t_sz * 1.15
    elif mode == "student_homework_sheet":
        if use_real_meta and meta["main_title"]:
            t_sz, t_tx = _fit_text_size_and_x(
                title, sp0 * 1.45, min_sz, max_title_w * 0.72, page_w, align="center", margin_x=margin_x,
            )
            _draw_handwritten_text(canvas, stroke_engine, title, t_tx, top_y, t_sz, ink_rgb, style, np_rng, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
        else:
            _draw_handwritten_text(canvas, stroke_engine, "Ex. 4", page_w * 0.11, top_y, sp0 * 1.35, ink_rgb, style, np_rng, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
        if not (use_real_meta and meta["right_credits"]):
            _draw_handwritten_text(canvas, stroke_engine, "10/14", page_w * 0.84, top_y, sp0 * 1.15, ink_rgb, style, np_rng, sp=sp0, prose_boxes=prose_boxes, prose_class="composer_credit")
        cred_anchor_y = top_y + sp0 * 1.45
    elif mode == "classical_fair_copy_header":
        sz, tx = _fit_text_size_and_x(
            title, sp0 * float(np_rng.uniform(1.55, 1.95)), min_sz, max_title_w * 0.84, page_w, align="center", margin_x=page_w * 0.09,
        )
        tx = max(page_w * 0.09, tx + float(np_rng.uniform(-0.03, 0.03)) * page_w)
        ty = top_y + float(np_rng.uniform(-0.35, 0.35)) * sp0
        end_x = _draw_handwritten_text(canvas, stroke_engine, title, tx, ty, sz, ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
        _ac_hd = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
        for dy in (0.35 * sp0, 0.58 * sp0):
            _hd_bow = float(np_rng.uniform(-0.14, 0.14)) * sp0 * _ac_hd if _ac_hd > 1e-4 else 0.0
            _hd_end = float(np_rng.uniform(-0.10, 0.10)) * sp0 * _ac_hd if _ac_hd > 1e-4 else 0.0
            stroke_engine.draw_calligraphic_polyline(
                canvas, np.array([[tx, ty + dy], [0.5 * (tx + end_x), ty + dy + _hd_bow], [end_x, ty + dy + _hd_end]], dtype=np.float64),
                ink_rgb, max(0.85, sp0 * 0.09), style, kind="annotation",
            )
        if use_real_meta and meta["right_credits"]:
            rc_sz, rc_x = _fit_text_size_and_x(
                meta["right_credits"], sp0 * 1.05, min_sz, max(80.0, page_w * 0.44), page_w,
                align="right", margin_x=margin_x, right_edge=min(page_w - margin_x, float(ref_sys.x_right)),
            )
            _rc_cls = "lyricist_arranger" if meta.get("right_is_arranger_only") else "composer_credit"
            _draw_handwritten_text(canvas, stroke_engine, meta["right_credits"], rc_x, ty + sp0 * 1.15, rc_sz, ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class=_rc_cls)
            drew_right_credit = True
        else:
            op_lbl = (meta["work_number"] if (use_real_meta and meta["work_number"]) else (f"Op. {int(np_rng.integers(1, 88))}" if float(np_rng.random()) < 0.6 else f"No. {int(np_rng.integers(1, 24))}"))
            _draw_handwritten_text(canvas, stroke_engine, op_lbl, page_w * float(np_rng.uniform(0.81, 0.87)), ty + sp0 * 1.1, sp0 * 1.0, ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="composer_credit")
        cred_anchor_y = ty + sz * 1.15
    elif mode == "minimal_running_folio":
        pg_num = int(np_rng.integers(1, 64))
        fx = float(np_rng.uniform(0.44, 0.52)) if float(np_rng.random()) < 0.65 else float(np_rng.uniform(0.84, 0.90))
        _draw_handwritten_text(canvas, stroke_engine, f"- {pg_num} -", page_w * fx, top_y + float(np_rng.uniform(-0.3, 0.3)) * sp0, sp0 * 1.05, ink_rgb, style, np_rng, sp=sp0, prose_boxes=prose_boxes, prose_class="page_number")
        if use_real_meta and meta["main_title"]:
            t_sz, t_tx = _fit_text_size_and_x(
                title, sp0 * 1.55, min_sz, max_title_w * 0.72, page_w, align="center", margin_x=margin_x,
            )
            _maybe_draw_realbook_title_staff(top_y + sp0 * 1.4, t_sz)
            _draw_handwritten_text(canvas, stroke_engine, title, t_tx, top_y + sp0 * 1.4, t_sz, ink_rgb, style, np_rng, bold=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="title_header")
            cred_anchor_y = top_y + sp0 * 1.4 + t_sz * 1.15

    if use_real_meta:
        if not drew_subtitle and meta["subtitle"] and cred_anchor_y <= first_staff_top - sp0 * 2.0:
            s_sz, s_x = _fit_text_size_and_x(
                meta["subtitle"], sp0 * 1.12, min_sz, max_title_w * 0.80, page_w, align="center", margin_x=margin_x,
            )
            _draw_handwritten_text(
                canvas, stroke_engine, meta["subtitle"], s_x, cred_anchor_y, s_sz, ink_rgb, style, np_rng,
                italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="subtitle",
            )
            drew_subtitle = True
            cred_anchor_y += s_sz * 1.15

        cred_y = min(cred_anchor_y, max(top_y + sp0 * 0.9, first_staff_top - sp0 * 1.85))
        if not drew_right_credit and meta["right_credits"] and cred_y <= first_staff_top - sp0 * 1.45:
            rc_sz, rc_x = _fit_text_size_and_x(
                meta["right_credits"], sp0 * 1.06, min_sz, max(80.0, page_w * 0.44), page_w,
                align="right", margin_x=margin_x, right_edge=min(page_w - margin_x, float(ref_sys.x_right)),
            )
            _rc_cls_fb = "lyricist_arranger" if meta.get("right_is_arranger_only") else "composer_credit"
            _draw_handwritten_text(
                canvas, stroke_engine, meta["right_credits"], rc_x, cred_y, rc_sz, ink_rgb, style, np_rng,
                italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class=_rc_cls_fb,
            )
            drew_right_credit = True

        if not drew_left_credit and meta["left_credits"] and cred_y <= first_staff_top - sp0 * 1.45:
            lc_sz, lc_x = _fit_text_size_and_x(
                meta["left_credits"], sp0 * 1.04, min_sz, max(80.0, page_w * 0.44), page_w,
                align="left", margin_x=max(margin_x, float(ref_sys.x_left)),
            )
            _draw_handwritten_text(
                canvas, stroke_engine, meta["left_credits"], lc_x, cred_y, lc_sz, ink_rgb, style, np_rng,
                italic=True, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="lyricist_arranger",
            )
            drew_left_credit = True

        if meta["copyright_txt"] and page_h >= 400.0:
            bot_sys = next((s for s in reversed(systems) if not s.is_blank_prerule and s.staves), None) or ref_sys
            last_staff_bot = float(bot_sys.staves[-1].y_center) + 2.0 * float(bot_sys.staves[-1].sp)
            cp_min_sz = max(11.0, sp0 * 0.95)
            cp_sz, cp_x = _fit_text_size_and_x(
                meta["copyright_txt"], max(cp_min_sz, sp0 * 0.98), cp_min_sz, max_title_w, page_w,
                align="center", margin_x=margin_x,
            )
            bot_y = page_h - max(14.0, sp0 * 1.1, cp_sz * 0.55)
            if bot_y > max(top_y + sp0 * 3.5, last_staff_bot + sp0 * 1.2):
                _draw_handwritten_text(
                    canvas, stroke_engine, meta["copyright_txt"], cp_x, bot_y, cp_sz, ink_rgb, style, np_rng,
                    italic=False, preserve_case=True, sp=sp0, prose_boxes=prose_boxes, prose_class="copyright_footer",
                )


# ---------------------------------------------------------------------------
# Per-System Training Export (`--export-train-dir`)
# ---------------------------------------------------------------------------


def _find_assembly_serialize_bin() -> Optional[Path]:
    """Locate an optional `assembly-serialize` binary via env var or PATH for bekern export."""
    env_bin = os.environ.get("ASSEMBLY_SERIALIZE_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists():
            return p
    on_path = shutil.which("assembly-serialize")
    if on_path:
        return Path(on_path)
    return None


def _export_training_systems(
    score: ParsedScore,
    score_path: Path,
    final_img: Image.Image,
    systems: List[SystemLayout],
    export_dir: Path,
    stem: str,
    max_parts: Optional[int] = 52,
    style: Optional[Dict[str, Any]] = None,
    deleted_rendered: Sequence[int] = (),
) -> List[Dict[str, Any]]:
    """Export cropped per-system PNGs and per-system MusicXML targets (plus optional bekern).

    ``score`` must be the decoy-free GT score; ``deleted_rendered`` lists rendered measure indices of
    Group 1D deleted-bar decoys so rendered system ranges map back to GT ranges.
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    bin_path = _find_assembly_serialize_bin()
    page_w, page_h = final_img.size

    exported: List[Dict[str, Any]] = []
    first_active_sys_idx = next(
        (s.system_index for s in systems if not s.is_blank_prerule and s.staves),
        None,
    )

    for sys_lay in systems:
        if sys_lay.is_blank_prerule or not sys_lay.staves:
            continue
        sp = max(st.sp for st in sys_lay.staves)
        all_cy = [pt[1] for st in sys_lay.staves for pt in (st.ctrl_pts or [[0.0, st.y_center]])]
        top_y = min(all_cy) - 5.4 * sp
        bot_y = max(all_cy) + 5.4 * sp
        left_x = max(0, int(math.floor(min(st.x_left for st in sys_lay.staves) - 3.0 * sp)))
        right_x = min(page_w, int(math.ceil(max(st.x_right for st in sys_lay.staves) + 1.8 * sp)))
        y0 = max(0, int(math.floor(top_y)))
        y1 = min(page_h, int(math.ceil(bot_y)))

        sys_stem = f"{stem}_sys{sys_lay.system_index:02d}"
        crop_png = export_dir / f"{sys_stem}.png"
        final_img.crop((left_x, y0, right_x, y1)).save(crop_png, compress_level=1)

        _gt_ms = macro_topologies.gt_measure_index(sys_lay.measure_start, deleted_rendered)
        _gt_me = macro_topologies.gt_measure_index(sys_lay.measure_end, deleted_rendered)
        m1 = _gt_ms + 1
        m2 = _gt_me
        sys_part_indices = sys_lay.part_indices if sys_lay.part_indices else [st.part_index for st in sys_lay.staves]
        sys_mxml = export_score_to_musicxml(
            score,
            export_dir / f"{sys_stem}.musicxml",
            measure_range=(_gt_ms, _gt_me),
            max_parts=None,
            style=style,
            part_indices=sys_part_indices,
        )
        meas_arg = f"1..{max(1, m2 - m1 + 1)}"

        bekern_path = export_dir / f"{sys_stem}-bekern.txt"
        bekern_ok = False
        bekern_err: Optional[str] = None

        if bin_path is not None and sys_mxml.exists():
            cmd = [
                str(bin_path),
                "bekern",
                "--input",
                str(sys_mxml),
                "--measures",
                meas_arg,
                "--out",
                str(export_dir),
                "--stem",
                sys_stem,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and bekern_path.exists():
                bekern_ok = True
            else:
                bekern_err = (proc.stderr or proc.stdout or "").strip()[:300]

        exported.append(
            {
                "system_index": sys_lay.system_index,
                "measures_1based": [m1, m2],
                "crop_box": [left_x, y0, right_x, y1],
                "image": str(crop_png),
                "musicxml": str(sys_mxml),
                "bekern": str(bekern_path) if bekern_ok else None,
                "bekern_ok": bekern_ok,
                "bekern_error": bekern_err,
            }
        )

    manifest_path = export_dir / f"{stem}_train_manifest.json"
    manifest_path.write_text(
        json.dumps({"stem": stem, "source": str(score_path), "systems": exported}, indent=2),
        encoding="utf-8",
    )
    return exported


def plan_measure_beam_groups(
    events: Sequence[ScoreEvent],
    style: Dict[str, Any],
    rng: np.random.Generator,
) -> List[Optional[int]]:
    """Transform a measure's beam-group IDs according to ``beam_grouping_mode`` and ``beam_split_to_flag_prob``.

    Returns a list parallel to ``events`` where each entry is either an integer group ID
    (for beamed notes, guaranteed to have >= 2 notes) or ``None`` (for individual flagged
    or non-beamable notes). Does not mutate ``events``.
    """
    mode = styles.resolve_beam_grouping_mode(style)
    split_prob = float(np.clip(style.get("beam_split_to_flag_prob", 0.0), 0.0, 1.0))
    beam_over_rest_prob = float(np.clip(style.get("beam_over_rest_prob", 0.0) or 0.0, 0.0, 1.0))

    n = len(events)
    beamable_kinds = ("eighth", "16th", "32nd", "64th", "128th")
    eff: List[Optional[int]] = [
        ev.beam_group
        if (
            isinstance(ev, NoteEvent)
            and not ev.is_grace
            and getattr(ev, "xstaff_beam_id", None) is None
            and ev.duration_kind in beamable_kinds
        )
        else None
        for ev in events
    ]

    def _bridge_interior_rests(arr: List[Optional[int]], start_gid: int) -> List[Optional[int]]:
        """Wave C: optionally bridge an interior 8th/16th RestEvent between two beamable notes."""
        if beam_over_rest_prob <= 0.0:
            return arr
        cur_gid = start_gid
        voices_r = sorted({getattr(ev, "voice", 1) for ev in events if isinstance(ev, (NoteEvent, RestEvent))})
        for v in voices_r:
            v_indices = [
                idx for idx, ev in enumerate(events)
                if isinstance(ev, (NoteEvent, RestEvent)) and getattr(ev, "voice", 1) == v
            ]
            for pos in range(1, len(v_indices) - 1):
                idx = v_indices[pos]
                ev = events[idx]
                if not isinstance(ev, RestEvent) or ev.duration_kind not in ("eighth", "16th"):
                    continue
                if getattr(ev, "is_cue", False):
                    continue
                prev_i = v_indices[pos - 1]
                next_i = v_indices[pos + 1]
                prev_ev = events[prev_i]
                next_ev = events[next_i]
                if not (
                    isinstance(prev_ev, NoteEvent)
                    and isinstance(next_ev, NoteEvent)
                    and not prev_ev.is_grace
                    and not next_ev.is_grace
                    and getattr(prev_ev, "xstaff_beam_id", None) is None
                    and getattr(next_ev, "xstaff_beam_id", None) is None
                    and prev_ev.duration_kind in beamable_kinds
                    and next_ev.duration_kind in beamable_kinds
                ):
                    continue
                if float(next_ev.beat_offset) - float(prev_ev.beat_offset) > 2.5:
                    continue
                if float(rng.random()) < beam_over_rest_prob:
                    g_left = arr[prev_i]
                    g_right = arr[next_i]
                    if g_left is not None and g_right is not None:
                        if g_left != g_right:
                            for k_i in range(len(arr)):
                                if arr[k_i] == g_right:
                                    arr[k_i] = g_left
                    elif g_left is not None:
                        arr[next_i] = g_left
                    elif g_right is not None:
                        arr[prev_i] = g_right
                    else:
                        arr[prev_i] = cur_gid
                        arr[next_i] = cur_gid
                        cur_gid += 1
        return arr

    # Preserve explicit MusicXML <beam> groups across all default styles unless caller explicitly overrode beam_grouping_mode
    if any(isinstance(ev, NoteEvent) and getattr(ev, "explicit_beam", False) for ev in events) and not bool(
        style.get("_explicit_beam_mode_override", False)
    ):
        if beam_over_rest_prob > 0.0:
            _ng = max((g for g in eff if g is not None), default=0) + 1
            eff = _bridge_interior_rests(eff, _ng)
        return eff
    if mode == "all_flags_vocal":
        # Bug 2-7: Never unbeam dense lyric-free 32nd runs or tuplets into colliding 3-hook scribbles!
        has_32nd_or_tuplet = any(
            isinstance(ev, NoteEvent)
            and not ev.is_grace
            and (ev.duration_kind in ("32nd", "64th", "128th") or ev.tuplet_id is not None)
            for ev in events
        )
        n_beamable = sum(
            1 for ev in events if isinstance(ev, NoteEvent) and not ev.is_grace and ev.duration_kind in beamable_kinds
        )
        has_lyrics = any(bool(getattr(ev, "lyrics", ())) for ev in events if isinstance(ev, NoteEvent))
        if has_32nd_or_tuplet and n_beamable >= 4 and not has_lyrics:
            mode = "standard_beat"
        else:
            return [None] * n

    next_gid = 1
    for g in eff:
        if g is not None and g >= next_gid:
            next_gid = g + 1

    def _collect_groups(arr: List[Optional[int]]) -> List[List[int]]:
        by_id: Dict[int, List[int]] = {}
        order: List[int] = []
        for idx, g in enumerate(arr):
            if g is not None:
                if g not in by_id:
                    by_id[g] = []
                    order.append(g)
                by_id[g].append(idx)
        return [by_id[g] for g in order]

    def _assign_chunks(out_arr: List[Optional[int]], chunks: List[List[int]]) -> None:
        nonlocal next_gid
        for ch in chunks:
            if len(ch) >= 2:
                gid = next_gid
                next_gid += 1
                for idx in ch:
                    out_arr[idx] = gid
            else:
                for idx in ch:
                    out_arr[idx] = None

    if mode == "long_phrase_beam":
        # Merge consecutive beamable notes per voice into sweeping 5-8 note phrase beams.
        new_eff: List[Optional[int]] = [None] * n
        voices = sorted({ev.voice for ev in events if isinstance(ev, (NoteEvent, RestEvent))})
        for v in voices:
            run: List[int] = []
            for idx, ev in enumerate(events):
                if getattr(ev, "voice", 1) != v:
                    continue
                if isinstance(ev, NoteEvent) and not ev.is_grace and ev.duration_kind in beamable_kinds:
                    run.append(idx)
                    if len(run) >= 8:
                        _assign_chunks(new_eff, [run])
                        run = []
                else:
                    if run:
                        _assign_chunks(new_eff, [run])
                        run = []
            if run:
                _assign_chunks(new_eff, [run])
        eff = new_eff

    elif mode == "pair_beams_2":
        # Split 4+ note groups into 2+2 pairs (trailing singleton becomes flagged).
        new_eff = [None] * n
        for grp in _collect_groups(eff):
            if len(grp) <= 2:
                _assign_chunks(new_eff, [grp])
            else:
                chunks = [grp[i : i + 2] for i in range(0, len(grp), 2)]
                _assign_chunks(new_eff, chunks)
        eff = new_eff

    elif mode == "uneven_3_plus_1":
        # Asymmetric 3+1 / 1+3 beamed + flagged splits.
        new_eff = [None] * n
        for g_ord, grp in enumerate(_collect_groups(eff)):
            L = len(grp)
            if L >= 4:
                chunks = []
                pos = 0
                flip = g_ord % 2
                while pos < L:
                    rem = L - pos
                    if rem >= 4:
                        if flip == 0:
                            chunks.append(grp[pos : pos + 3])
                            chunks.append(grp[pos + 3 : pos + 4])
                        else:
                            chunks.append(grp[pos : pos + 1])
                            chunks.append(grp[pos + 1 : pos + 4])
                        pos += 4
                        flip = 1 - flip
                    elif rem == 3:
                        chunks.append(grp[pos : pos + 2] if flip == 0 else grp[pos : pos + 1])
                        chunks.append(grp[pos + 2 : pos + 3] if flip == 0 else grp[pos + 1 : pos + 3])
                        pos += 3
                    else:
                        chunks.append(grp[pos:])
                        pos = L
                _assign_chunks(new_eff, chunks)
            elif L == 3:
                chunks = [grp[:2], grp[2:]] if (g_ord % 2 == 0) else [grp[:1], grp[1:]]
                _assign_chunks(new_eff, chunks)
            else:
                _assign_chunks(new_eff, [grp])
        eff = new_eff

    # Apply stochastic (seed-deterministic) beam-to-flag splitting for mixed_split_flags
    # or whenever explicit beam_split_to_flag_prob > 0.
    p_eff = (split_prob if split_prob > 0.0 else 0.45) if mode == "mixed_split_flags" else split_prob
    if p_eff > 0.0:
        new_eff = [None] * n
        for grp in _collect_groups(eff):
            if len(grp) < 2:
                continue
            chunks: List[List[int]] = []
            cur: List[int] = []
            for idx in grp:
                if float(rng.random()) < p_eff * 0.58:
                    # Detach this note as a standalone flagged note
                    if cur:
                        chunks.append(cur)
                        cur = []
                    chunks.append([idx])
                else:
                    if cur and float(rng.random()) < p_eff * 0.48:
                        chunks.append(cur)
                        cur = [idx]
                    else:
                        cur.append(idx)
            if cur:
                chunks.append(cur)
            _assign_chunks(new_eff, chunks)
        eff = new_eff

    if beam_over_rest_prob > 0.0:
        eff = _bridge_interior_rests(eff, next_gid)

    return eff


# ---------------------------------------------------------------------------
# Main Handwritten Score Renderer
# ---------------------------------------------------------------------------


def _compute_staggered_accidental_xs(
    ys: Sequence[float],
    anchor_x: float,
    eff_sp: float,
    base_offset_sp: float,
    courtesies: Optional[Sequence[bool]] = None,
    accs: Optional[Sequence[Optional[str]]] = None,
) -> List[float]:
    """Compute non-overlapping x-coordinates for chord accidentals anchored left of ``anchor_x``.

    Places accidentals in columns moving leftward (top-to-bottom engraving order) so
    accidentals on 2nds through 6ths (vertical distance < 2.55 * eff_sp) never collide.
    """
    n = len(ys)
    if n == 0:
        return []
    court_list = list(courtesies) if courtesies is not None else [False] * n
    if len(court_list) < n:
        court_list.extend([False] * (n - len(court_list)))
    acc_list = list(accs) if accs is not None else [None] * n
    if len(acc_list) < n:
        acc_list.extend([None] * (n - len(acc_list)))
    # Top-to-bottom (smallest y = highest pitch first)
    order = sorted(range(n), key=lambda idx: ys[idx])
    min_v_clearance = 2.55 * eff_sp
    columns: List[List[float]] = []
    xs_out: List[float] = [0.0] * n
    for idx in order:
        ny = float(ys[idx])
        is_c = bool(court_list[idx])
        is_wide = acc_list[idx] in ("double_flat", "three_quarters_flat", "three_quarters_sharp")
        placed_col = -1
        for col_i, col_ys in enumerate(columns):
            if all(abs(ny - py) >= min_v_clearance for py in col_ys):
                placed_col = col_i
                col_ys.append(ny)
                break
        if placed_col < 0:
            placed_col = len(columns)
            columns.append([ny])
        col_step = eff_sp * (1.28 if is_c else (1.22 if is_wide else 1.05))
        wide_pad = 0.28 if is_wide else 0.0
        base_off = eff_sp * (((base_offset_sp + 0.10) if is_c else base_offset_sp) + wide_pad)
        xs_out[idx] = float(anchor_x) - base_off - float(placed_col) * col_step
    return xs_out


def _separable_conv_rgb_inplace(
    src: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    *,
    strip_h: int = 256,
    bleed_cb: float = 0.0,
) -> None:
    """Memory-lean separable 2D convolution on float32 (H, W, 3) ``src`` in-place.

    Processes row strips so peak extra RAM is a single (H, W, 3) buffer plus a tiny
    strip scratch (~4 MB) instead of 6-8 simultaneous full-page float32 temporaries.
    When ``bleed_cb > 0``, applies darkened-only capillary bleed directly into ``src``
    during the vertical strip pass without allocating full-page ``b_bleed``/``wick``.
    """
    h, w, _ = src.shape
    rx = len(kx) // 2
    ry = len(ky) // 2
    tmp = np.empty_like(src)
    # 1. Horizontal pass in row strips
    for r0 in range(0, h, strip_h):
        r1 = min(h, r0 + strip_h)
        ph = np.pad(src[r0:r1], ((0, 0), (rx, rx), (0, 0)), mode="edge")
        acc = tmp[r0:r1]
        np.multiply(ph[:, 0:w, :], kx[0], out=acc)
        scratch = np.empty_like(acc)
        for ti in range(1, len(kx)):
            np.multiply(ph[:, ti : ti + w, :], kx[ti], out=scratch)
            acc += scratch
    # 2. Vertical pass in row strips
    for r0 in range(0, h, strip_h):
        r1 = min(h, r0 + strip_h)
        sh = r1 - r0
        # Build vertical window [r0 - ry .. r1 + ry) with edge clamping
        v_top = max(0, r0 - ry)
        v_bot = min(h, r1 + ry)
        pad_top = max(0, ry - r0)
        pad_bot = max(0, (r1 + ry) - h)
        pv = tmp[v_top:v_bot]
        if pad_top > 0 or pad_bot > 0:
            pv = np.pad(pv, ((pad_top, pad_bot), (0, 0), (0, 0)), mode="edge")
        if bleed_cb > 0.0:
            b_strip = np.multiply(pv[0:sh, :, :], ky[0])
            scratch = np.empty_like(b_strip)
            for ti in range(1, len(ky)):
                np.multiply(pv[ti : ti + sh, :, :], ky[ti], out=scratch)
                b_strip += scratch
            dst_s = src[r0:r1]
            np.subtract(dst_s, b_strip, out=b_strip)
            np.maximum(b_strip, np.float32(0.0), out=b_strip)
            b_strip *= np.float32(bleed_cb)
            dst_s -= b_strip
            np.clip(dst_s, np.float32(0.0), np.float32(1.0), out=dst_s)
        else:
            dst_s = src[r0:r1]
            np.multiply(pv[0:sh, :, :], ky[0], out=dst_s)
            scratch = np.empty_like(dst_s)
            for ti in range(1, len(ky)):
                np.multiply(pv[ti : ti + sh, :, :], ky[ti], out=scratch)
                dst_s += scratch
    del tmp


def _apply_optical_scanner_mtf(
    buf: np.ndarray,
    sigma: float,
    grain_sigma: float,
    rng: np.random.Generator,
    laid_wire_amp: float = 0.0,
    capillary_bleed: float = 0.0,
) -> None:
    """Apply physical optical scanner MTF (separable Gaussian PSF) and ink-coupled micro-grain in-place.

    Replaces sharp 1-pixel digital anti-aliasing steps with a smooth optical lens/scanner
    point-spread function and subtle reflectance-coupled pigment/sensor texture while
    preserving staff-line continuity and OMR legibility.
    """
    if buf.ndim != 3 or buf.shape[0] < 5 or buf.shape[1] < 5:
        return
    cb = float(np.clip(capillary_bleed, 0.0, 0.55))
    if cb > 1e-4:
        # Pre-PSF darkened-only directional capillary ink-edge bleed: gently wicks ink outward
        # slightly further along horizontal laid paper fibers (sigma_x=1.25) than vertically
        # (sigma_y=0.90) without brightening ink cores or altering pure paper.
        offs_b = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        kb_x = np.exp(-0.5 * (offs_b / np.float32(1.25)) ** 2).astype(np.float32)
        kb_x /= float(kb_x.sum())
        kb_y = np.exp(-0.5 * (offs_b / np.float32(0.90)) ** 2).astype(np.float32)
        kb_y /= float(kb_y.sum())
        _separable_conv_rgb_inplace(buf, kb_x, kb_y, bleed_cb=cb)
    sig = float(np.clip(sigma, 0.0, 2.0))
    if sig > 1e-3:
        if sig > 0.50 and buf.shape[0] >= 7 and buf.shape[1] >= 7:
            offs = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        else:
            offs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        k = np.exp(-0.5 * (offs / np.float32(sig)) ** 2).astype(np.float32)
        k /= float(k.sum())
        _separable_conv_rgb_inplace(buf, k, k)
    gs = float(np.clip(grain_sigma, 0.0, 0.05))
    lw = float(np.clip(laid_wire_amp, 0.0, 0.025))
    if gs > 1e-5 or lw > 1e-6:
        h_b, w_b = buf.shape[0], buf.shape[1]
        # Streaming in-place grain accumulation to cut peak RAM ~50% (frees each temporary immediately).
        ink_w = np.float32(0.299) * buf[:, :, 0]
        ink_w += np.float32(0.587) * buf[:, :, 1]
        ink_w += np.float32(0.114) * buf[:, :, 2]
        np.subtract(np.float32(0.70), ink_w, out=ink_w)
        ink_w *= np.float32(2.1)
        np.clip(ink_w, np.float32(0.0), np.float32(1.0), out=ink_w)
        paper_w = np.subtract(np.float32(1.0), ink_w)
        delta = np.zeros((h_b, w_b), dtype=np.float32)
        if gs > 1e-5:
            noise = rng.standard_normal((h_b, w_b), dtype=np.float32)
            # Crisp post-PSF CCD/paper HF micro-tooth with trimmed mid-frequency paper bulge (v0.10.15):
            # lifts bg_fft_hf_rolloff & paper_grain_aniso while preserving ink-to-paper micro-variance coupling.
            w_hf1 = float(rng.uniform(0.75, 1.35))
            w_t2 = float(rng.uniform(0.02, 0.14))
            w_t4 = float(rng.uniform(0.005, 0.05))
            w_ink_hf = float(rng.uniform(3.75, 4.45))

            # Ink HF contribution
            tmp_g = noise * ink_w
            tmp_g *= np.float32(gs * w_ink_hf)
            delta += tmp_g
            del tmp_g

            # Zero-mean post-PSF capillary drying texture inside dark ink cores (4-12 px native -> 2-5 px at 1024px)
            b4 = layout_quirks._bilinear_upsample(
                rng.standard_normal((max(4, h_b // 4), max(4, w_b // 4))).astype(np.float32),
                h_b,
                w_b,
            )
            # Paper t4 contribution from b4 before scaling b4 in-place for ink_blotch
            t4_mean = np.float32(b4.mean())
            tmp_g = b4 - t4_mean
            tmp_g *= paper_w
            tmp_g *= np.float32(gs * w_t4)
            delta += tmp_g
            del tmp_g

            ink_blotch = b4 * np.float32(0.54)
            del b4

            b8 = layout_quirks._bilinear_upsample(
                rng.standard_normal((max(4, h_b // 8), max(4, w_b // 8))).astype(np.float32),
                h_b,
                w_b,
            )
            ink_blotch += b8 * np.float32(0.32)
            del b8

            b12 = layout_quirks._bilinear_upsample(
                rng.standard_normal((max(4, h_b // 12), max(4, w_b // 12))).astype(np.float32),
                h_b,
                w_b,
            )
            ink_blotch += b12 * np.float32(0.14)
            del b12

            ink_blotch *= ink_w
            ink_blotch *= np.float32(gs * 8.20)
            delta += ink_blotch
            del ink_blotch

            t2 = layout_quirks._bilinear_upsample(
                rng.standard_normal((max(4, h_b // 2), max(4, w_b // 2))).astype(np.float32),
                h_b,
                w_b,
            )
            t2 = t2 - np.float32(t2.mean())
            t2 *= paper_w
            t2 *= np.float32(gs * w_t2)
            delta += t2
            del t2

            # Unit-variance vertically-high-passed horizontal CCD scanline / paper-fiber tooth (v0.10.15)
            if lw > 1e-6:
                raw_sc = rng.standard_normal((max(4, h_b // 2), max(4, w_b // 8))).astype(np.float32)
                raw_sc_hp = raw_sc - np.float32(0.5) * (
                    np.roll(raw_sc, 1, axis=0) + np.roll(raw_sc, -1, axis=0)
                )
                del raw_sc
                n_sc = layout_quirks._bilinear_upsample(raw_sc_hp, h_b, w_b)
                del raw_sc_hp
                n_sc = n_sc - np.float32(n_sc.mean())
                n_sc_sd = float(n_sc.std())
                if n_sc_sd > 1e-6:
                    n_sc *= np.float32(1.0 / n_sc_sd)
                lw_scale = float(np.clip(lw / 0.011, 0.55, 1.15))
                w_sc = float(np.clip(rng.uniform(0.14, 0.28) * lw_scale, 0.10, 0.34))
                w_iso = float(math.sqrt(max(0.05, 1.0 - w_sc * w_sc)))
                noise_h = np.roll(noise, 1, axis=1)
                noise_h *= np.float32(0.24)
                noise *= np.float32(0.76)
                noise += noise_h
                del noise_h
                noise *= np.float32(w_iso / math.sqrt(0.76 ** 2 + 0.24 ** 2))
                n_sc *= np.float32(w_sc)
                noise += n_sc
                del n_sc
            noise *= paper_w
            noise *= np.float32(gs * w_hf1)
            delta += noise
            del noise
        if lw > 1e-6:
            # Faint 1D horizontal laid-wire / flatbed-carriage anisotropy
            wy = rng.standard_normal((max(4, h_b // 2), max(2, w_b // 48))).astype(np.float32)
            wire = layout_quirks._bilinear_upsample(wy, h_b, w_b)
            del wy
            wire = wire - np.float32(wire.mean())
            wire *= paper_w
            wire *= np.float32(lw)
            delta += wire
            del wire
        del ink_w, paper_w
        buf += delta[:, :, None]
        del delta
        np.clip(buf, np.float32(0.0), np.float32(1.0), out=buf)


VALID_SUBSTRATE_MODES: Tuple[str, ...] = ("standalone", "clean_for_degrade")


def _detect_surface_mode(style: Dict[str, Any], is_tablet_stylus: bool) -> str:
    """Detect handoff surface mode: 'paper', 'tablet_light', or 'tablet_dark'."""
    if not is_tablet_stylus:
        return "paper"
    sub = str(style.get("substrate") or "").strip().lower()
    if sub == "tablet_dark":
        return "tablet_dark"
    rgb = style.get("paper_rgb")
    if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
        try:
            r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
            if max(r, g, b) > 1.5:
                r, g, b = r / 255.0, g / 255.0, b / 255.0
            if (0.299 * r + 0.587 * g + 0.114 * b) < 0.35:
                return "tablet_dark"
        except (TypeError, ValueError):
            pass
    return "tablet_light"


def _resolve_handoff_era(style: Dict[str, Any], eff_hist_era: bool, eff_hist_clean: bool) -> str:
    """Resolve compact canonical era string ('18c', '19c', '20c_21c') for handoff_meta."""
    for raw_val in (style.get("subera"), style.get("era_bucket"), style.get("era")):
        if not raw_val:
            continue
        tok = str(raw_val).strip().lower()
        if tok in ("historical_le18c", "<=18c", "18c", "renaissance", "baroque", "classical"):
            return "18c"
        if tok in (
            "historical_19c",
            "19c",
            "romantic",
            "early_romantic",
            "late_romantic",
            "late_romantic_impressionist",
            "impressionist",
            "classical_romantic",
        ):
            return "19c"
        if tok in (
            "modern_20c_21c",
            "early_20c_1900_1959",
            "contemporary_1960_2026",
            "20c_21c",
            "modern",
            "modernist",
            "mid_century",
            "contemporary",
        ):
            return "20c_21c"
    classified = catalog.classify_era(style)
    if classified in ("renaissance", "baroque", "classical"):
        return "18c"
    if classified in ("romantic", "impressionist"):
        return "19c"
    if eff_hist_era or eff_hist_clean:
        return "19c"
    return "20c_21c"


def _suggest_degrade_profile(
    style: Dict[str, Any],
    *,
    surface_mode: str,
    resolved_era: str,
    eff_hist_era: bool,
    eff_hist_clean: bool,
    eff_dense_archival: bool,
    eff_sepia_mode: Optional[str],
    requested_mtf: str,
) -> str:
    """Suggest downstream `doc-photo-degrade` profile from era/style/surface metadata."""
    if surface_mode in ("tablet_light", "tablet_dark"):
        return "tablet-screen"
    if requested_mtf == "library_overhead" or str(style.get("scanner_border_mode") or "none").strip().lower() == "asymmetric_dark":
        return "library-overhead"
    if requested_mtf == "phone_soft":
        return "phone-photo"
    if eff_dense_archival or eff_hist_era or eff_hist_clean or resolved_era == "18c" or eff_sepia_mode is not None:
        return "archival-flatbed-scan"
    if resolved_era == "19c":
        if str(style.get("paper_binding_mode") or "none").strip().lower() == "book_gutter_shadow_left":
            return "library-overhead"
        return "archival-flatbed-scan"
    impl = stroke_engine._infer_implement(style)
    grid_mode = str(style.get("paper_background_grid") or "none").strip().lower()
    if impl in ("ballpoint", "marker") or grid_mode in ("notebook_ruled", "yellow_legal_pad", "grid_quad"):
        return "phone-photo"
    return "sheet-music"


def _compute_safe_content_bbox_and_margins(
    systems: Sequence[SystemLayout],
    prose_boxes: Sequence[Dict[str, Any]],
    page_w: int,
    page_h: int,
) -> Tuple[List[float], Dict[str, float]]:
    """Compute `[x0, y0, x1, y1]` enclosing all active systems + prose boxes and page margins."""
    x0 = float("inf")
    y0 = float("inf")
    x1 = float("-inf")
    y1 = float("-inf")

    first_active_sys_idx = next(
        (s.system_index for s in systems if not s.is_blank_prerule and s.staves),
        None,
    )

    for sys_lay in systems:
        if sys_lay.is_blank_prerule:
            continue
        for st_lay in sys_lay.staves:
            sp = float(st_lay.sp)
            n_staff_lines = max(1, min(8, int(getattr(st_lay, "staff_lines", 5) or 5)))
            half_span_sp = 1.0 if n_staff_lines == 1 else 0.5 * float(n_staff_lines - 1)
            ctrl_pts = getattr(st_lay, "ctrl_pts", None) or []
            x_left = float(st_lay.x_left)
            x_right = float(st_lay.x_right)
            if ctrl_pts:
                x_c0 = float(ctrl_pts[0][0])
                x_c1 = float(ctrl_pts[-1][0])
                ys = [
                    _eval_cubic_bezier_y(
                        ctrl_pts,
                        x_c0 + (x_c1 - x_c0) * (i / 32.0),
                    )
                    for i in range(33)
                ]
                xs = [float(pt[0]) for pt in ctrl_pts]
                y_min_c = min(ys)
                y_max_c = max(ys)
                st_x0 = min(x_left, min(xs))
                st_x1 = max(x_right, max(xs))
            else:
                yc = float(st_lay.y_center)
                y_min_c = yc
                y_max_c = yc
                st_x0 = x_left
                st_x1 = x_right
            x0 = min(x0, st_x0 - 2.5 * sp)
            x1 = max(x1, st_x1 + 1.5 * sp)
            y0 = min(y0, y_min_c - (half_span_sp + 3.2) * sp)
            y1 = max(y1, y_max_c + (half_span_sp + 3.2) * sp)

    for pb in prose_boxes:
        try:
            x0 = min(x0, float(pb["x0"]))
            y0 = min(y0, float(pb["y0"]))
            x1 = max(x1, float(pb["x1"]))
            y1 = max(y1, float(pb["y1"]))
        except (KeyError, TypeError, ValueError):
            continue

    fw = float(page_w)
    fh = float(page_h)
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        bbox = [0.0, 0.0, round(fw, 2), round(fh, 2)]
        margins = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}
        return bbox, margins

    bx0 = round(float(np.clip(x0, 0.0, fw)), 2)
    by0 = round(float(np.clip(y0, 0.0, fh)), 2)
    bx1 = round(float(np.clip(x1, bx0, fw)), 2)
    by1 = round(float(np.clip(y1, by0, fh)), 2)
    bbox = [bx0, by0, bx1, by1]
    margins = {
        "left": round(max(0.0, bx0), 2),
        "right": round(max(0.0, fw - bx1), 2),
        "top": round(max(0.0, by0), 2),
        "bottom": round(max(0.0, fh - by1), 2),
    }
    return bbox, margins


def _resolve_note_stem_dir(
    ev: Any,
    *,
    beam_group_dir: Dict[int, int],
    eff_bg: Optional[int],
    is_percussion: bool,
    has_multi_voice: bool,
    n_staff_lines: int,
    center_step: float,
    force_grace_up: bool = False,
) -> int:
    """Resolve effective stem direction (+1 or -1) for layout/motor coupling.

    NoteEvents with ``stem_dir == 0`` (MusicXML ``<stem>none</stem>``) or ``None``
    default cleanly from beam group, multi-voice parity, or staff-middle pitch,
    so callers never receive an invalid ``0`` direction.
    """
    if force_grace_up and getattr(ev, "is_grace", False):
        return 1
    if eff_bg is not None:
        bg_dir = beam_group_dir.get(eff_bg)
        if bg_dir in (1, -1):
            return int(bg_dir)
    ev_sdir = getattr(ev, "stem_dir", None)
    if ev_sdir in (1, -1):
        return int(ev_sdir)
    if has_multi_voice:
        return 1 if (int(getattr(ev, "voice", 1) or 1) % 2 == 1) else -1
    steps = getattr(ev, "staff_steps", None) or [center_step]
    avg_step = sum(steps) / len(steps)
    return 1 if n_staff_lines == 1 else (-1 if avg_step >= float(center_step) else 1)


def render_score_handwritten(
    score_path: Union[str, Path, ParsedScore],
    style_name: Union[str, Dict[str, Any]],
    out_png: Union[str, Path],
    seed: int = 42,
    page_w: int = 1650,
    page_h: int = 2200,
    export_train_dir: Optional[Union[str, Path]] = None,
    clean_paper: bool = False,
    max_parts: int = 52,
    historical_clean: bool = False,
    historical_era: bool = False,
    omit_cont_header_prob: Optional[float] = None,
    omit_cont_time_prob: Optional[float] = None,
    sepia_mode: Optional[str] = None,
    verso_bleed: Optional[float] = None,
    dense_landscape: bool = False,
    dense_archival: bool = False,
    archival_layout: Optional[str] = None,
    scanner_margin_frac: Optional[float] = None,
    ink_contrast_mode: Optional[str] = None,
    scanner_border_mode: Optional[str] = None,
    bottom_blank_staves: Optional[int] = None,
    omit_continuation_clefs_keys: bool = False,
    allow_decorative_overlays: bool = False,
    scanner_mtf_profile: Optional[str] = None,
    substrate_mode: str = "standalone",
    calibrated_preset: Optional[Union[str, Path, Dict[str, Any], bool]] = None,
    raw_anchor_prob: Optional[float] = None,
    real_paper_bank: Optional[Union[str, Path, Sequence[Any], bool]] = None,
    real_paper_prob: float = 1.0,
    inter_system_blank_prob: float = 0.0,
    is_continuation_page: bool = False,
    motor_physics_prob: Optional[float] = None,
    staff_ink_alpha: Optional[float] = None,
    note_ink_alpha: Optional[float] = None,
    frenched_collapse_empty_staves: bool = False,
    hide_empty_staves: Optional[bool] = None,
    v47_keysig_18c19c_boost: bool = False,
    v47_mrep_inject_prob: float = 0.0,
    pre_composite_modulator: Optional[ribbon_ductus.PreCompositeModulator] = None,
    group1d_topology: Optional[str] = None,
    intra_system_blank_count: Optional[int] = None,
    prerule_keep_tacet_staves: Optional[bool] = None,
    faint_prerule_brace_blend: Optional[float] = None,
    deleted_bar_count: Optional[int] = None,
    cross_out_archetype: Optional[str] = None,
    return_ink_occupancy_mask: bool = False,
) -> Dict[str, Any]:
    """Render a MusicXML / MuseScore file in the given handwritten style.

    Saves `out_png` and a companion Bezier staff-curve GT JSON at `Path(out_png).with_suffix('.json')`.
    If `export_train_dir` is provided, also exports cropped per-system PNGs and per-system
    MusicXML targets (plus optional bekern output when an external converter is available).
    When `clean_paper=True`, renders pure handwritten ink directly onto flat white `[1.0, 1.0, 1.0]`
    paper, skipping manuscript paper synthesis, pre-ink wear layers, and wet-ink/wear accidents.
    When `historical_clean=True`, activates the curated historical manuscript mode: quarantines
    semantically broken/cartoonish glyph archetypes and modern clutter, clamps italic shear <= 5 deg,
    enforces solid filled noteheads and high ink-to-staff contrast with lighter warm-brown rastrum
    staves, 1-3 unused pre-ruled staves, tighter 5-8 measures/system density, and archival paper.
    """
    eff_substrate_mode = str(substrate_mode or "standalone").strip().lower()
    if eff_substrate_mode not in VALID_SUBSTRATE_MODES:
        raise ValueError(
            f"substrate_mode must be one of {VALID_SUBSTRATE_MODES}, got {substrate_mode!r}"
        )
    is_clean_for_degrade = eff_substrate_mode == "clean_for_degrade"

    score = score_path if isinstance(score_path, ParsedScore) else parse_score(score_path)
    _source_path_str = str(score.source_path) if isinstance(score_path, ParsedScore) else str(score_path)
    braced_parts = select_parts_with_brace_guard(score.parts, max_parts)
    page_w, page_h = resolve_conductor_page_size(max(1, len(braced_parts)), page_w, page_h)
    raw_style = styles.get_style(style_name) if hasattr(styles, "get_style") else styles.SCRIBE_STYLES[style_name]
    _has_source_style_name = isinstance(style_name, str) or bool(raw_style.get("_source_style_name"))
    if isinstance(style_name, str):
        display_style_name = style_name
    elif raw_style.get("_source_style_name"):
        display_style_name = str(raw_style["_source_style_name"])
    else:
        display_style_name = str(raw_style.get("name", "custom_style"))
    eff_hist_clean = bool(historical_clean or raw_style.get("historical_clean", False))
    eff_hist_era = bool(historical_era or raw_style.get("historical_era", False))
    eff_sepia_mode = sepia_mode if sepia_mode is not None else raw_style.get("sepia_mode")
    if eff_sepia_mode is not None:
        eff_sepia_mode = str(eff_sepia_mode).strip().lower()
        if eff_sepia_mode == "none":
            eff_sepia_mode = None
    eff_dense_landscape = bool(dense_landscape or raw_style.get("dense_landscape", False))
    eff_arch_layout = archival_layout if archival_layout is not None else raw_style.get("archival_layout_profile")
    eff_dense_archival = bool(dense_archival or raw_style.get("dense_archival", False) or eff_arch_layout is not None)
    eff_verso_bleed = verso_bleed if verso_bleed is not None else raw_style.get("verso_bleed_alpha")
    eff_scan_margin = scanner_margin_frac if scanner_margin_frac is not None else raw_style.get("scanner_margin_frac")
    # Merge deterministic v0.3.0 Layers 1–4 profile (explicit keys in raw_style always win)
    _cal_override_existing = bool(
        _has_source_style_name
        or (
            calibrated_preset is not False
            and real_hw_calibration.load_calibrated_preset(calibrated_preset) is not None
        )
    )
    style = dict(
        profile_resolver.resolve_page_and_expressive_profile(
            raw_style,
            clean_paper=clean_paper,
            historical_clean=eff_hist_clean,
            historical_era=eff_hist_era,
            sepia_mode=eff_sepia_mode,
            dense_landscape=eff_dense_landscape,
            dense_archival=eff_dense_archival,
            archival_layout=str(eff_arch_layout) if eff_arch_layout is not None else None,
            verso_bleed=eff_verso_bleed,
            scanner_margin_frac=eff_scan_margin,
            allow_decorative_overlays=allow_decorative_overlays,
            calibrated_preset=calibrated_preset,
            raw_anchor_prob=raw_anchor_prob,
            calibration_seed=seed,
            calibrated_override_existing=_cal_override_existing,
            v47_keysig_18c19c_boost=bool(v47_keysig_18c19c_boost or raw_style.get("v47_keysig_18c19c_boost", False)),
        )
    )
    for _rk, _rv in raw_style.items():
        if _rk not in style:
            style[_rk] = _rv
    if raw_style.get("_calibration_mode") == "calibrated":
        for _ck in raw_style.get("_calibrated_keys", ()):
            if _ck in raw_style:
                style[_ck] = raw_style[_ck]
    _cal_restore: Dict[str, Any] = {}
    if not clean_paper and style.get("_calibration_mode") == "calibrated":
        for _ck in style.get("_calibrated_keys", ()):
            if _ck in style:
                _cal_restore[_ck] = style[_ck]
    style["_explicit_beam_mode_override"] = ("beam_grouping_mode" in raw_style)
    if not allow_decorative_overlays or export_train_dir is not None:
        style["margin_annotations_prob"] = 0.0
    eff_ink_contrast = (
        ink_contrast_mode
        if ink_contrast_mode is not None
        else (raw_style.get("hairline_ink_mode") or style.get("hairline_ink_mode"))
    )
    if eff_ink_contrast is not None:
        eff_ink_contrast = str(eff_ink_contrast).strip().lower()
    if eff_ink_contrast in profile_resolver.HAIRLINE_INK_MODES:
        style = profile_resolver.apply_hairline_ink_profile(
            style,
            mode=eff_ink_contrast,
            clean_paper=clean_paper,
        )
    elif eff_ink_contrast == "bold" or raw_style.get("scan_ink_profile") is not None:
        bold_arg = float(raw_style["scan_ink_profile"]) if raw_style.get("scan_ink_profile") is not None else None
        style = profile_resolver.apply_scan_ink_profile(style, bold=bold_arg)
        if clean_paper:
            style["scanner_margin_frac"] = 0.0
    if _cal_restore and not clean_paper:
        for _ck, _cv in _cal_restore.items():
            style[_ck] = _cv
    eff_border_mode = scanner_border_mode if scanner_border_mode is not None else raw_style.get("scanner_border_mode")
    eff_bottom_blank = bottom_blank_staves if bottom_blank_staves is not None else raw_style.get("bottom_blank_staves_count")
    if eff_border_mode is not None or eff_bottom_blank is not None:
        style = profile_resolver.apply_archival_border_and_staves_profile(
            style,
            scanner_border_mode=str(eff_border_mode) if eff_border_mode is not None else None,
            scanner_margin_frac=eff_scan_margin,
            bottom_blank_staves=int(eff_bottom_blank) if eff_bottom_blank is not None else None,
            clean_paper=clean_paper,
        )
    if eff_verso_bleed is not None and not clean_paper:
        vb = float(np.clip(eff_verso_bleed, 0.0, 0.30))
        style["verso_bleed_alpha"] = vb
        if vb > 0.0:
            style["verso_bleed_invert"] = True
        else:
            style["bleed_through"] = 0.0
    if scanner_margin_frac is not None and not clean_paper:
        max_sm = 0.08 if str(style.get("scanner_border_mode") or "none").strip().lower() != "none" else 0.05
        style["scanner_margin_frac"] = round(float(np.clip(scanner_margin_frac, 0.0, max_sm)), 4)
        if style["scanner_margin_frac"] >= 0.005:
            style["dog_ear_prob"] = 0.0
    if float(inter_system_blank_prob or 0.0) > 0.0:
        style["inter_system_blank_prob"] = float(np.clip(inter_system_blank_prob, 0.0, 1.0))
    # Group 1D macro-topologies (explicit kwargs / pre-set style keys win over sampled values).
    group1d_provenance: Optional[Dict[str, Any]] = None
    if group1d_topology:
        _g1d_style, group1d_provenance = macro_topologies.sample_group1d_topology(
            int(seed), None if str(group1d_topology).lower() == "auto" else str(group1d_topology)
        )
        for _gk, _gv in _g1d_style.items():
            style.setdefault(_gk, _gv)
    for _gk, _gv in (
        ("intra_system_blank_count", intra_system_blank_count),
        ("prerule_keep_tacet_staves", prerule_keep_tacet_staves),
        ("faint_prerule_brace_blend", faint_prerule_brace_blend),
        ("deleted_bar_count", deleted_bar_count),
        ("cross_out_archetype", cross_out_archetype),
    ):
        if _gv is not None:
            style[_gk] = _gv
    if style.get("prerule_keep_tacet_staves"):
        style["hide_empty_staves"] = True
    if clean_paper and not eff_hist_clean and not eff_hist_era:
        style["paper_binding_mode"] = "none"
        style["paper_background_grid"] = "none"
        style["paper_border_mode"] = "none"
        style["scanner_margin_frac"] = 0.0
        style["verso_bleed_strength"] = 0.0
        style["verso_bleed_alpha"] = None
        style["bleed_through"] = 0.0
        style["fold_crease_prob"] = 0.0
        style["foxing_cluster_prob"] = 0.0
        style["ink_blot_prob"] = 0.0
        style["palm_smear_prob"] = 0.0
        style["dog_ear_prob"] = 0.0
    eff_staff_alpha = staff_ink_alpha if staff_ink_alpha is not None else style.get("staff_ink_alpha")
    if eff_staff_alpha is not None:
        style["staff_ink_alpha"] = round(float(np.clip(float(eff_staff_alpha), 0.05, 1.0)), 4)
    eff_note_alpha = note_ink_alpha if note_ink_alpha is not None else style.get("note_ink_alpha")
    if eff_note_alpha is not None:
        clamped_na = round(float(np.clip(float(eff_note_alpha), 0.05, 1.0)), 4)
        if style.get("_orig_staff_opacity") is None:
            style["_orig_staff_opacity"] = float(style.get("stroke_opacity", style.get("opacity", 0.92)))
        style["note_ink_alpha"] = clamped_na
        style["stroke_opacity"] = clamped_na
        style["opacity"] = clamped_na
    if motor_physics_prob is None:
        eff_motor_physics_prob = float(np.clip(float(style.get("motor_physics_prob", 0.0) or 0.0), 0.0, 1.0))
    else:
        eff_motor_physics_prob = float(np.clip(float(motor_physics_prob), 0.0, 1.0))
    motor_kin_info: Dict[str, Any] = {"enabled": False, "active": False, "mode": "off", "micro_v6_fields": {}}
    motor_physics_active = False
    motor_physics_mode = "off"
    if eff_motor_physics_prob > 0.0:
        from . import motor_kinematics as _mk_mod

        motor_kin_info = _mk_mod.resolve_page_motor_kinematics(style, seed, eff_motor_physics_prob)
        motor_physics_active = bool(motor_kin_info["active"])
        motor_physics_mode = str(motor_kin_info["mode"])
        if motor_physics_active:
            style["_motor_physics_active"] = True
            style["_motor_physics_mode"] = motor_physics_mode
            style["_motor_physics_cfg"] = motor_kin_info
            style["_motor_seed"] = int(seed)
            if "motor_pinhole_prob" in raw_style:
                style["motor_pinhole_prob"] = float(np.clip(float(raw_style["motor_pinhole_prob"] or 0.0), 0.0, 1.0))
            if "motor_cursive_loop_prob" in raw_style:
                style["motor_cursive_loop_prob"] = float(np.clip(float(raw_style["motor_cursive_loop_prob"] or 0.0), 0.0, 1.0))
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    ink_rgb = style.get("ink_rgb", (0.12, 0.10, 0.08))
    staff_ink_rgb = style.get("staff_ink_rgb", ink_rgb)
    paper_rgb = (1.0, 1.0, 1.0) if clean_paper else style.get("paper_rgb", (0.95, 0.92, 0.86))
    stroke_scale = float(style.get("stroke_scale", 1.0))

    # 1 & 2. Manuscript paper background + StrokeCanvas initialization
    is_tablet_stylus = bool(style.get("is_tablet_stylus", False))
    surface_mode = _detect_surface_mode(style, is_tablet_stylus=is_tablet_stylus)
    use_non_periodic_tile = bool(style.get("non_periodic_tile", True))
    _ribbon_strength = float(np.clip(style.get("ribbon_ductus_strength", 0.0) or 0.0, 0.0, 1.0))
    _use_pre_composite = (
        (_ribbon_strength > 1e-6 or pre_composite_modulator is not None)
        and surface_mode != "tablet_dark"
    )
    if "font_seed" not in style or style.get("font_seed") is None:
        style["font_seed"] = int(seed)
    used_real_paper_patch: Optional[str] = None
    manuscript_marks_log: List[Dict[str, Any]] = []
    if clean_paper or is_tablet_stylus or is_clean_for_degrade:
        if clean_paper:
            canvas_bg_rgb = (1.0, 1.0, 1.0)
        elif is_clean_for_degrade:
            canvas_bg_rgb = paper_rgb if surface_mode == "tablet_dark" else (1.0, 1.0, 1.0)
        else:
            canvas_bg_rgb = paper_rgb
        if _use_pre_composite:
            paper_f32_pre = np.empty((page_h, page_w, 3), dtype=np.float32)
            paper_f32_pre[:, :, 0] = float(canvas_bg_rgb[0])
            paper_f32_pre[:, :, 1] = float(canvas_bg_rgb[1])
            paper_f32_pre[:, :, 2] = float(canvas_bg_rgb[2])
            if is_clean_for_degrade and not clean_paper:
                layout_quirks.apply_pre_ruled_music_frame(paper_f32_pre, style, ink_rgb)
                if not is_tablet_stylus:
                    layout_quirks.apply_ink_spatter_specks(paper_f32_pre, style, ink_rgb, np_rng)
            canvas = stroke_engine.StrokeCanvas(
                width=page_w,
                height=page_h,
                bg_rgb=canvas_bg_rgb,
                rng=np_rng,
                init_buf=paper_f32_pre,
                non_periodic_tile=use_non_periodic_tile,
                pre_composite_ink_field=True,
                track_micro_mask=True,
            )
        else:
            canvas = stroke_engine.StrokeCanvas(
                width=page_w,
                height=page_h,
                bg_rgb=canvas_bg_rgb,
                rng=np_rng,
                non_periodic_tile=use_non_periodic_tile,
            )
            if is_clean_for_degrade and not clean_paper:
                # Keep scribe/stationery pre-ruled music frames and quill ink-spatter specks
                # in hw-score-sim while offloading paper aging/foxing/bindings/scanner-bed to doc-photo-degrade.
                layout_quirks.apply_pre_ruled_music_frame(canvas.buf, style, ink_rgb)
                if not is_tablet_stylus:
                    layout_quirks.apply_ink_spatter_specks(canvas.buf, style, ink_rgb, np_rng)
    else:
        from .real_hw_calibration import (
            load_real_paper_bank,
            sample_real_paper_patch,
            tile_paper_patch_non_periodic,
        )

        paper_bank_entries = load_real_paper_bank(real_paper_bank)
        use_bank_paper = False
        if paper_bank_entries:
            u_bank = float(np.random.default_rng((int(seed) ^ 0x50415052) & 0x7FFFFFFF).random())
            use_bank_paper = u_bank < float(np.clip(real_paper_prob, 0.0, 1.0))

        if use_bank_paper and paper_bank_entries is not None:
            patch_era = _resolve_handoff_era(style, eff_hist_era=eff_hist_era, eff_hist_clean=eff_hist_clean)
            patch_f32, patch_label = sample_real_paper_patch(
                paper_bank_entries,
                era=patch_era,
                seed=int(seed),
            )
            paper_f32 = tile_paper_patch_non_periodic(patch_f32, page_h, page_w, np_rng)
            patch_mean = patch_f32.mean(axis=(0, 1))
            paper_rgb = tuple(round(float(np.clip(c, 0.05, 0.99)), 4) for c in patch_mean)
            used_real_paper_patch = patch_label
        else:
            paper_arr = layout_quirks.make_manuscript_paper(page_w, page_h, style, np_rng)
            if isinstance(paper_arr, Image.Image):
                paper_f32 = np.asarray(paper_arr.convert("RGB"), dtype=np.float32) / 255.0
            else:
                paper_f32 = np.asarray(paper_arr, dtype=np.float32)
                if float(np.max(paper_f32)) > 1.0 + 1e-3:
                    paper_f32 = paper_f32 / 255.0
                    np.clip(paper_f32, 0.0, 1.0, out=paper_f32)
        if _use_pre_composite and paper_f32.shape == (page_h, page_w, 3):
            # Bake pre-ink folds/foxing onto paper substrate before starting separated D_0 field.
            _paper_tmp = stroke_engine.StrokeCanvas(
                width=page_w,
                height=page_h,
                bg_rgb=paper_rgb,
                rng=np_rng,
                init_buf=paper_f32,
                non_periodic_tile=use_non_periodic_tile,
            )
            manuscript_marks.apply_pre_ink_manuscript_layers(_paper_tmp, style, np_rng, manuscript_marks_log)
            paper_f32 = _paper_tmp.buf
        canvas = stroke_engine.StrokeCanvas(
            width=page_w,
            height=page_h,
            bg_rgb=paper_rgb,
            rng=np_rng,
            init_buf=paper_f32 if paper_f32.shape == (page_h, page_w, 3) else None,
            non_periodic_tile=use_non_periodic_tile,
            pre_composite_ink_field=_use_pre_composite,
            track_micro_mask=_use_pre_composite,
        )
        if (not _use_pre_composite) and canvas.buf is not paper_f32 and hasattr(canvas, "buf") and canvas.buf.shape == paper_f32.shape:
            canvas.buf[:] = paper_f32

    # 2b. Pre-ink living-manuscript layers (fold crease, foxing clusters)
    # Skipped on clean_paper, clean_for_degrade, AND digital tablet stylus pages.
    layer3_counts: Dict[str, int] = {
        "harmonies": 0,
        "chord_frames": 0,
        "rehearsals": 0,
        "figured_bass": 0,
        "custodes": 0,
        "ditto_repeats": 0,
        "colla_parte": 0,
        "right_staff_overhang": 0,
        "iron_gall_corrosion": 0,
        "wavy_tacet_bars": 0,
        "ornate_pedal_rosettes": 0,
        "courtesy_accidental_brackets": 0,
        "vs_page_turns": 0,
    }
    if not clean_paper and not is_tablet_stylus and not is_clean_for_degrade and not _use_pre_composite:
        manuscript_marks.apply_pre_ink_manuscript_layers(canvas, style, np_rng, manuscript_marks_log)
    if return_ink_occupancy_mask:
        canvas.enable_ink_occupancy()

    # Hoist page-invariant ductus & beam parameters out of measure/note loops.
    # Correlated per-page writer stem-slant bias breaks rigid 0-degree vertical stem tells
    # and balances left/right oblique ductus orientation across pages (v0.10.12).
    if "_page_stem_slant_bias" not in style:
        style["_page_stem_slant_bias"] = round(float(np_rng.uniform(-6.5, 5.5)), 3)
    page_beam_grouping_mode = styles.resolve_beam_grouping_mode(style)
    page_pitch_slop = float(np.clip(styles.resolve_ductus_param(style, "pitch_y_slop_sp", 0.0), 0.0, 0.145))
    page_chord_stag = float(np.clip(styles.resolve_ductus_param(style, "chord_x_stagger_sp", 0.0), 0.0, 0.28))
    page_acc_off_sp = float(np.clip(styles.resolve_ductus_param(style, "accidental_x_offset_sp", 1.25), 0.92, 1.85))
    page_acc_jit_sp = float(np.clip(styles.resolve_ductus_param(style, "accidental_x_jitter_sp", 0.0), 0.0, 0.34))
    page_lig_prob = float(np.clip(styles.resolve_ductus_param(style, "ligature_prob", 0.0), 0.0, 0.85))
    page_center_p = float(np.clip(styles.resolve_ductus_param(style, "stem_center_mix_prob", 0.0), 0.0, 0.45))
    page_wrong_p = float(np.clip(styles.resolve_ductus_param(style, "stem_wrong_side_prob", 0.0), 0.0, 0.16))
    page_db_boost = float(np.clip(styles.resolve_ductus_param(style, "downbeat_weight_boost", 0.0), 0.0, 0.42))
    page_phrase_arc = float(np.clip(styles.resolve_ductus_param(style, "phrase_arc_mod", 0.0), 0.0, 0.40))
    page_base_fill = float(style.get("notehead_fill_density", 1.0))
    page_base_op = (
        float(style["note_ink_alpha"])
        if style.get("note_ink_alpha") is not None
        else float(style.get("stroke_opacity", style.get("opacity", 0.92)))
    )
    ev_style_scratch = dict(style)

    # 3. Compute page systems & curved staff lines
    eff_frenched_collapse = bool(
        frenched_collapse_empty_staves
        or raw_style.get("frenched_collapse_empty_staves", False)
        or style.get("frenched_collapse_empty_staves", False)
    )
    style["frenched_collapse_empty_staves"] = eff_frenched_collapse
    eff_hide_empty_staves = (
        bool(hide_empty_staves)
        if hide_empty_staves is not None
        else bool(
            getattr(score, "hide_empty_staves", False)
            or raw_style.get("hide_empty_staves", False)
            or style.get("hide_empty_staves", False)
        )
    )
    style["hide_empty_staves"] = bool(eff_hide_empty_staves)

    eff_mrep_inject_prob = float(
        np.clip(
            float(v47_mrep_inject_prob)
            if float(v47_mrep_inject_prob or 0.0) > 0.0
            else float(raw_style.get("v47_mrep_inject_prob", style.get("v47_mrep_inject_prob", 0.0)) or 0.0),
            0.0,
            1.0,
        )
    )
    mrep_injected_measures: Optional[List[List[int]]] = None
    rng_state_pre_layout = rng.getstate()
    if eff_mrep_inject_prob > 0.0:
        orig_score_for_mrep = score
        if raw_style.get("measure_repeat_archetype") is None and style.get("measure_repeat_archetype") is None:
            _mr_arch_rng = np.random.default_rng((int(seed) ^ 0x4D524152) & 0x7FFFFFFF)
            style["measure_repeat_archetype"] = str(
                glyph_variants.MEASURE_REPEAT_ARCHETYPES[
                    int(_mr_arch_rng.integers(0, len(glyph_variants.MEASURE_REPEAT_ARCHETYPES)))
                ]
            )
        score = inject_v47_measure_repeats(
            orig_score_for_mrep,
            v47_mrep_inject_prob=eff_mrep_inject_prob,
            seed=int(seed),
            inplace=False,
        )
        rng_state_pre_layout = rng.getstate()
        systems = layout_score_pages(
            score,
            page_w=page_w,
            page_h=page_h,
            style=style,
            rng=rng,
            max_parts=max_parts,
            frenched_collapse_empty_staves=eff_frenched_collapse,
            hide_empty_staves=eff_hide_empty_staves,
        )
        accumulated_sys_starts: set[int] = set()
        for _ in range(6):
            sys_starts = {
                int(s.measure_start)
                for s in systems
                if not s.is_blank_prerule and int(s.measure_start) > 0
            }
            has_boundary_mrep = any(
                0 <= m_s < len(p.measures) and int(getattr(p.measures[m_s], "measure_repeat", 0) or 0) > 0
                for p in score.parts
                for m_s in sys_starts
            )
            if not has_boundary_mrep:
                break
            accumulated_sys_starts |= sys_starts
            score = inject_v47_measure_repeats(
                orig_score_for_mrep,
                v47_mrep_inject_prob=eff_mrep_inject_prob,
                seed=int(seed),
                system_starts=sorted(accumulated_sys_starts),
                inplace=False,
            )
            rng.setstate(rng_state_pre_layout)
            systems = layout_score_pages(
                score,
                page_w=page_w,
                page_h=page_h,
                style=style,
                rng=rng,
                max_parts=max_parts,
                frenched_collapse_empty_staves=eff_frenched_collapse,
                hide_empty_staves=eff_hide_empty_staves,
            )
        mrep_injected_measures = [
            [p_i, m_i]
            for p_i, p in enumerate(score.parts)
            for m_i, md in enumerate(p.measures)
            if int(getattr(md, "measure_repeat", 0) or 0) > 0
            and (
                p_i >= len(orig_score_for_mrep.parts)
                or m_i >= len(orig_score_for_mrep.parts[p_i].measures)
                or int(getattr(orig_score_for_mrep.parts[p_i].measures[m_i], "measure_repeat", 0) or 0) == 0
            )
        ]
    else:
        systems = layout_score_pages(
            score,
            page_w=page_w,
            page_h=page_h,
            style=style,
            rng=rng,
            max_parts=max_parts,
            frenched_collapse_empty_staves=eff_frenched_collapse,
            hide_empty_staves=eff_hide_empty_staves,
        )
    # Group 1D: mid-system crossed-out bars (scribe false starts). The decoy is rendered but the
    # ground truth stays the original score (``gt_score``), so the bar is omitted from beKern.
    gt_score = score
    deleted_bar_slots: List[macro_topologies.DeletedBarSlot] = []
    _deleted_cross_rng = np.random.default_rng((int(seed) ^ 0x58554F54) & 0x7FFFFFFF)
    _eff_deleted_n = int(np.clip(style.get("deleted_bar_count") or 0, 0, 16))
    if _eff_deleted_n > 0:
        _post_layout_rng_state = rng.getstate()
        _d_rng = np.random.default_rng((int(seed) ^ 0x44454C42) & 0x7FFFFFFF)
        _cands = macro_topologies.deleted_bar_candidates(score)
        _order = [int(_cands[int(i)]) for i in _d_rng.permutation(len(_cands))]
        _chosen: List[int] = []
        _best: Optional[Tuple[ParsedScore, List[SystemLayout], Any]] = None
        for _d0 in _order:
            if len(_chosen) >= _eff_deleted_n:
                break
            _trial = sorted(_chosen + [_d0])
            _trial_score = macro_topologies.insert_deleted_bar_decoys(score, _trial)
            rng.setstate(rng_state_pre_layout)
            _trial_sys = layout_score_pages(
                _trial_score,
                page_w=page_w,
                page_h=page_h,
                style=style,
                rng=rng,
                max_parts=max_parts,
                frenched_collapse_empty_staves=eff_frenched_collapse,
                hide_empty_staves=eff_hide_empty_staves,
            )
            _ok = True
            for _r in macro_topologies.rendered_decoy_indices(_trial):
                _host = next(
                    (s for s in _trial_sys if not s.is_blank_prerule and s.measure_start <= _r < s.measure_end),
                    None,
                )
                if _host is None or not macro_topologies.is_mid_system(
                    _r - _host.measure_start, _host.measure_end - _host.measure_start
                ):
                    _ok = False
                    break
            if _ok:
                _chosen = _trial
                _best = (_trial_score, _trial_sys, rng.getstate())
        if _best is not None:
            score, systems, _best_rng_state = _best
            rng.setstate(_best_rng_state)
            _decoy_rendered = macro_topologies.rendered_decoy_indices(_chosen)
            _arch_pref = style.get("cross_out_archetype")
            for _r in _decoy_rendered:
                _host = next(s for s in systems if not s.is_blank_prerule and s.measure_start <= _r < s.measure_end)
                _rel = _r - _host.measure_start
                _bx0, _bx1 = _host.bar_x_bounds[_rel]
                _xm = 0.5 * (_bx0 + _bx1)
                _ys_top = min(float(st.y_center) - 2.0 * float(st.sp) for st in _host.staves)
                _ys_bot = max(float(st.y_center) + 2.0 * float(st.sp) for st in _host.staves)
                _pad = 0.8 * float(_host.staves[0].sp)
                _arch = (
                    str(_arch_pref)
                    if _arch_pref
                    else str(macro_topologies.CROSS_OUT_ARCHETYPES[int(_deleted_cross_rng.integers(0, len(macro_topologies.CROSS_OUT_ARCHETYPES)))])
                )
                deleted_bar_slots.append(
                    macro_topologies.DeletedBarSlot(
                        rendered_measure=int(_r),
                        gt_next_measure=macro_topologies.gt_measure_index(_r, _decoy_rendered),
                        system_index=int(_host.system_index),
                        rel_in_system=int(_rel),
                        n_bars_in_system=int(_host.measure_end - _host.measure_start),
                        mid_system=True,
                        archetype=_arch,
                        bbox=(float(_bx0), _ys_top - _pad, float(_bx1), _ys_bot + _pad),
                    )
                )
        else:
            rng.setstate(_post_layout_rng_state)
    prose_boxes: List[Dict[str, Any]] = []
    _furn_rng = np.random.default_rng((int(seed) ^ 0x4655524E) & 0x7FFFFFFF)
    _draw_page_furniture(canvas, score, systems, style, _furn_rng, ink_rgb=ink_rgb, prose_boxes=prose_boxes)
    gt_systems: List[Dict[str, Any]] = []

    _score_meta_hdr = _extract_score_metadata(score)
    _first_active_hdr = next((s for s in systems if not s.is_blank_prerule and s.staves), None)
    _hdr_sp0 = float(_first_active_hdr.staves[0].sp) if (_first_active_hdr and _first_active_hdr.staves) else 12.0
    _hdr_xl = float(_first_active_hdr.x_left) if _first_active_hdr is not None else None
    _est_hdr_bot_y = _estimate_header_bottom_y(
        _score_meta_hdr, style, float(page_w), float(page_h), _hdr_sp0, x_left=_hdr_xl
    )
    _hdr_prose_boxes = [
        pb for pb in prose_boxes
        if float(pb.get("y1", 0.0)) < float(page_h) * 0.45
    ]
    _pb_hdr_bot_y = max(
        (float(pb["y1"]) for pb in _hdr_prose_boxes),
        default=0.0,
    )
    sys0_header_bottom_y = max(_est_hdr_bot_y, _pb_hdr_bot_y)
    _pb_ftr_top_y = min(
        (
            float(pb["y0"])
            for pb in prose_boxes
            if pb.get("class_name") in ("copyright_footer", "page_number")
            and float(pb.get("y0", page_h)) > float(page_h) * 0.5
        ),
        default=float(page_h),
    )
    if (
        bool(style.get("render_score_metadata", True))
        and _score_meta_hdr.get("has_real_meta")
        and _score_meta_hdr.get("copyright_txt")
        and float(page_h) >= 400.0
    ):
        _cp_est_sz = max(11.0, _hdr_sp0 * 0.95)
        _cp_est_bot_y = float(page_h) - max(14.0, _hdr_sp0 * 1.1, _cp_est_sz * 0.55)
        footer_top_y = min(_pb_ftr_top_y, _cp_est_bot_y - _cp_est_sz * 0.95)
    else:
        footer_top_y = _pb_ftr_top_y
    _active_systems_list = [s for s in systems if not s.is_blank_prerule and s.staves]
    _prev_sys_actual_bot_y: Optional[float] = None
    _stem_scale_global = max(1.0, float(style.get("stem_length_scale", 1.0) or 1.0))

    # 18th/19th-century manuscript realism: optionally omit redundant opening clef & key signature
    # on Systems 2+ (active_sys_idx >= 1) when unchanged from System 0, keeping exact GT unchanged.
    eff_omit_cont_clefs_keys = bool(
        omit_continuation_clefs_keys
        or raw_style.get("omit_continuation_clefs_keys", False)
        or style.get("omit_continuation_clefs_keys", False)
    )
    eff_is_continuation_page = bool(
        is_continuation_page
        or raw_style.get("is_continuation_page", False)
        or style.get("is_continuation_page", False)
    )
    if eff_omit_cont_clefs_keys:
        eff_omit_cont_prob = 1.0
    else:
        if omit_cont_header_prob is not None:
            eff_omit_cont_prob = float(np.clip(omit_cont_header_prob, 0.0, 1.0))
        else:
            _raw_omit_cfg = style.get("omit_cont_header_prob")
            if _raw_omit_cfg is None:
                _raw_omit_cfg = raw_style.get("omit_cont_header_prob")
            eff_omit_cont_prob = float(
                np.clip(_raw_omit_cfg if _raw_omit_cfg is not None else 0.0, 0.0, 1.0)
            )
            if (
                style.get("omit_cont_header_prob") is None
                and raw_style.get("omit_cont_header_prob") is None
                and not eff_hist_clean
            ):
                _jazz_rb_blob = " ".join(
                    str(x or "").strip().lower()
                    for x in (
                        display_style_name,
                        style.get("name"),
                        style.get("modern_preset"),
                        style.get("annotation_persona"),
                        style.get("page_furniture_mode"),
                        style.get("chord_shorthand_dialect"),
                        style.get("l3_script_style"),
                    )
                )
                if any(tok in _jazz_rb_blob for tok in ("jazz", "realbook", "real_book")):
                    eff_omit_cont_prob = 0.35
    any_cont_header_omitted: bool = bool(eff_omit_cont_clefs_keys or eff_is_continuation_page)
    if omit_cont_time_prob is not None:
        eff_omit_cont_time_prob = float(np.clip(omit_cont_time_prob, 0.0, 1.0))
    else:
        _raw_omit_time_cfg = style.get("omit_cont_time_prob")
        if _raw_omit_time_cfg is None:
            _raw_omit_time_cfg = raw_style.get("omit_cont_time_prob")
        eff_omit_cont_time_prob = float(
            np.clip(_raw_omit_time_cfg if _raw_omit_time_cfg is not None else 0.0, 0.0, 1.0)
        )
    any_cont_time_omitted: bool = bool(eff_is_continuation_page)
    sys0_part_header: Dict[int, Tuple[str, int]] = {}
    part_in_hyphen: Dict[int, Dict[int, bool]] = {}
    active_sys_idx = 0
    n_active_systems = max(1, sum(1 for _s in systems if not _s.is_blank_prerule))

    # G2/G7/M10 page-level tracking & staff-vs-symbol contrast decoupling
    staff_contrast_info = profile_resolver.resolve_staff_contrast_params(
        style,
        paper_rgb=paper_rgb,
        ink_rgb=ink_rgb,
        staff_ink_rgb=staff_ink_rgb,
        rng=np_rng,
    )
    _spatial_gaps_sp: List[float] = []
    _spatial_inversions: int = 0
    _spatial_dx_dt: List[Tuple[float, float]] = []
    _spatial_bar_ws: List[float] = []
    _raw_spacing_mode = str(style.get("hw_spacing_mode") or style.get("spacing_mode") or "duration").strip().lower()
    _spatial_spacing_mode = "duration" if (clean_paper or is_tablet_stylus) else _raw_spacing_mode
    _is_nonprop_elastic_mode = _spatial_spacing_mode in (
        "quasi_uniform_elastic",
        "measure_cramped_elastic",
        "density_driven",
    )
    _has_multi_staff = any(len(s.staves) >= 2 for s in systems if not s.is_blank_prerule)
    _req_drift = style.get("cross_staff_beat_drift_sp")
    if clean_paper or is_tablet_stylus:
        page_cross_staff_beat_drift_sp = 0.0
    elif _req_drift is not None:
        page_cross_staff_beat_drift_sp = float(np.clip(float(_req_drift), 0.0, 1.2))
    elif _has_multi_staff:
        _drift_rng = np.random.default_rng((int(seed) ^ 0xC5BD1F) & 0x7FFFFFFF)
        if _is_nonprop_elastic_mode:
            page_cross_staff_beat_drift_sp = round(float(_drift_rng.uniform(0.4, 1.2)), 4)
        elif float(_drift_rng.random()) < 0.32:
            page_cross_staff_beat_drift_sp = round(float(_drift_rng.uniform(0.4, 1.2)), 4)
        else:
            page_cross_staff_beat_drift_sp = 0.0
    else:
        page_cross_staff_beat_drift_sp = 0.0
    _col_phase_lag_cap_sp = (
        page_cross_staff_beat_drift_sp
        if (_is_nonprop_elastic_mode and _has_multi_staff and not clean_paper and not is_tablet_stylus)
        else 0.0
    )
    _m10_distractors_drawn: List[str] = []
    _xstaff_beams_drawn: int = 0
    _prev_active_sys_bot_y: Optional[float] = None
    _sys_divider_mode = str(style.get("system_divider_mode") or "none").strip().lower()
    if _sys_divider_mode not in ("none", "left", "left_right"):
        _sys_divider_mode = "none"
    _sys_divider_bold = False
    _sys_divider_prob = float(np.clip(style.get("system_divider_prob", 0.0) or 0.0, 0.0, 1.0))
    if _sys_divider_mode == "none" and _sys_divider_prob > 0.0:
        if (_has_multi_staff or _sys_divider_prob >= 0.999) and float(np_rng.random()) < _sys_divider_prob:
            _sys_divider_mode = "left_right"
            _sys_divider_bold = True
    _simile_tuplet_prob = float(np.clip(style.get("simile_unmarked_tuplet_prob", 0.0) or 0.0, 0.0, 1.0))
    _simile_rng = np.random.default_rng((int(seed) ^ 0x51A11E) & 0x7FFFFFFF)
    _simile_tuplet_active = (_simile_tuplet_prob > 0.0) and (float(_simile_rng.random()) < _simile_tuplet_prob)
    _simile_tuplet_lead_count = int(_simile_rng.integers(1, 3)) if _simile_tuplet_active else 0
    _simile_tuplet_seen: Dict[Tuple[int, int], int] = {}

    # Page-consistent, sign-matched hard-negative key-signature archetype resolver
    _keysig_hn_prob = float(np.clip(style.get("keysig_hard_negative_prob", 0.0) or 0.0, 0.0, 1.0))
    _v47_keysig_boost_on = bool(style.get("v47_keysig_18c19c_boost", False))
    _keysig_page_style_cache: Dict[Any, Dict[str, Any]] = {}

    def _style_for_keysig(fifths_val: int) -> Dict[str, Any]:
        f_int = int(fifths_val)
        if f_int == 0:
            return style
        sign = -1 if f_int < 0 else 1
        cache_key: Any = (sign, abs(f_int) in (1, 2)) if _v47_keysig_boost_on else sign
        cached = _keysig_page_style_cache.get(cache_key)
        if cached is not None:
            return cached
        eff_hn_prob = (
            styles.resolve_keysig_hard_negative_prob(
                style, fifths=f_int, v47_keysig_18c19c_boost=True
            )
            if _v47_keysig_boost_on
            else _keysig_hn_prob
        )
        cur_arch = style.get("keysig_archetype")
        wrong_sign_hn = (
            (sign < 0 and cur_arch == "sharp_flat_lookalike_hardneg")
            or (sign > 0 and cur_arch == "flat_sharp_lookalike_hardneg")
        )
        if eff_hn_prob <= 0.0 and not wrong_sign_hn:
            _keysig_page_style_cache[cache_key] = style
            return style
        _ks_rng = np.random.default_rng((int(seed) ^ (0x4B53484E if sign < 0 else 0x4B534850)) & 0x7FFFFFFF)
        sampled_arch = structural_glyphs.sample_keysig_archetype_for_fifths(
            f_int, _ks_rng, hard_negative_prob=eff_hn_prob
        )
        if (
            sampled_arch in structural_glyphs.KEYSIG_HARD_NEGATIVE_ARCHETYPES
            or (cur_arch is not None and cur_arch not in structural_glyphs.KEYSIG_ARCHETYPES)
            or wrong_sign_hn
        ):
            eff_style = dict(style)
            eff_style["keysig_archetype"] = sampled_arch
        else:
            eff_style = style
        _keysig_page_style_cache[cache_key] = eff_style
        return eff_style

    # Resolve B-spline freehand staff wander and BiomechanicalMotorSampler (opt-in / style-driven)
    if "use_bspline_staff" in raw_style and raw_style["use_bspline_staff"] is not None:
        eff_use_bspline = bool(raw_style["use_bspline_staff"])
    elif clean_paper or is_tablet_stylus:
        eff_use_bspline = False
    else:
        _bsp_prob = float(np.clip(style.get("use_bspline_staff_prob", 0.0) or 0.0, 0.0, 1.0))
        _bsp_rng = np.random.default_rng((int(seed) ^ 0x4253504C) & 0x7FFFFFFF)
        eff_use_bspline = (_bsp_prob > 0.0) and (float(_bsp_rng.random()) < _bsp_prob)
    style["use_bspline_staff"] = bool(eff_use_bspline)

    if "use_motor_sampler" in raw_style and raw_style["use_motor_sampler"] is not None:
        eff_use_motor_sampler = bool(raw_style["use_motor_sampler"])
    elif clean_paper or is_tablet_stylus:
        eff_use_motor_sampler = False
    else:
        _mot_prob = float(np.clip(style.get("use_motor_sampler_prob", 0.0) or 0.0, 0.0, 1.0))
        _mot_rng = np.random.default_rng((int(seed) ^ 0x4D4F5452) & 0x7FFFFFFF)
        eff_use_motor_sampler = (_mot_prob > 0.0) and (float(_mot_rng.random()) < _mot_prob)
    motor_coupling_strength = float(np.clip(style.get("motor_coupling_strength", 1.0) or 0.0, 0.0, 1.0))
    if eff_use_motor_sampler and motor_coupling_strength <= 0.0 and "use_motor_sampler" in raw_style:
        motor_coupling_strength = 1.0
    if not eff_use_motor_sampler or motor_coupling_strength <= 0.0:
        eff_use_motor_sampler = False
        motor_sampler = None
        clamp_monotonic_fn = None
    else:
        from .mung_conditional_sampler import BiomechanicalMotorSampler, clamp_monotonic_note_xs as clamp_monotonic_fn
        motor_sampler = BiomechanicalMotorSampler()
    motor_era = str(style.get("era") or "classical")
    motor_allow_beam_gap = (
        not eff_hist_clean
        and float(np.clip(styles.resolve_ductus_param(style, "beam_junction_gap_prob", 0.0), 0.0, 1.0)) > 0.0
    )

    first_active_sys_idx = next(
        (s.system_index for s in systems if not s.is_blank_prerule and s.staves),
        None,
    )
    resolved_time_symbols: Dict[Tuple[int, int], Optional[str]] = {}

    # Group 1D: faint pre-printed (dry-quill / pencil) braces on continuous quartet paper.
    _faint_brace_c = float(np.clip(style.get("faint_prerule_brace_blend") or 0.0, 0.0, 1.0))
    _brace_rgb = (
        tuple(round(float((1.0 - _faint_brace_c) * paper_rgb[c] + _faint_brace_c * ink_rgb[c]), 4) for c in range(3))
        if _faint_brace_c > 0.0
        else ink_rgb
    )
    _faint_blank_groups: Dict[int, Tuple[float, float, float, float]] = {}
    _faint_brace_log: List[Dict[str, Any]] = []
    if _faint_brace_c > 0.0:
        _gsz = max((len(s.staves) for s in systems if not s.is_blank_prerule), default=0)
        if _gsz >= 2:
            _run: List[SystemLayout] = []
            for _s_b in list(systems) + [None]:
                if _s_b is not None and _s_b.is_blank_prerule and _s_b.intra_system_blank_of is None and _s_b.staves:
                    _run.append(_s_b)
                    continue
                for _gi in range(0, len(_run) - _gsz + 1, _gsz):
                    _grp = _run[_gi : _gi + _gsz]
                    _faint_blank_groups[_grp[0].system_index] = (
                        float(_grp[0].x_left),
                        float(_grp[0].staves[0].y_center) - 2.0 * float(_grp[0].staves[0].sp),
                        float(_grp[-1].staves[0].y_center) + 2.0 * float(_grp[-1].staves[0].sp),
                        float(_grp[0].staves[0].sp),
                    )
                _run = []

    for sys_lay in systems:
        sys_gt_staves: List[Dict[str, Any]] = []
        staff_curves: List[Tuple[Callable[[Any, int], Any], List[List[float]], float]] = []

        # Draw 5-line curved staves (rastrum coherent or independent lines)
        raw_ruling_mode = style.get("staff_ruling_mode")
        ruling_mode = str(raw_ruling_mode or "independent_lines").strip().lower()
        if ruling_mode == "freehand_rulerless_sketch":
            use_rastrum = False
        elif raw_ruling_mode is not None and ruling_mode == "independent_lines":
            use_rastrum = False
        else:
            use_rastrum = (ruling_mode != "independent_lines") or (float(style.get("rastrum_wobble", 0.0)) > 0.0)
        staff_lw_ratio = float(np.clip(style.get("staff_line_width_ratio", 0.085), 0.045, 0.225))
        # Round 54: subtle per-system staff-line density/weight micro-drift
        # (±8% on historical rastrum/archival staves, ±4% print-density drift on modern pre-printed staves; 0.0 tablet)
        if (
            not clean_paper
            and not is_tablet_stylus
            and not bool(style.get("dense_archival", False))
            and not bool(style.get("hairline_ink_mode"))
        ):
            _slw_seed = (
                int(seed) * 2654435761
                ^ (int(sys_lay.system_index) * 73856093)
                ^ 0x5457AF
            ) & 0x7FFFFFFF
            _slw_rng = np.random.default_rng(_slw_seed)
            _is_hist_st = float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4
            _slw_span = 0.085 if _is_hist_st else 0.042
            # Round 57: era-conditioned staff-line physics (+10% historical hand-ruled rastrum, fine 0.95x modern pre-printed)
            _slw_mult = 1.10 if _is_hist_st else 0.95
            staff_lw_ratio = float(np.clip(staff_lw_ratio * _slw_mult * float(_slw_rng.uniform(1.0 - _slw_span, 1.0 + _slw_span)), 0.045, 0.225))
        # Shared system-level baseline tilt/bow applied across all staves in this system
        # (+ small per-staff residual ±0.15 deg, ±1.5 px), keeping st_lay.ctrl_pts exact.
        use_shared_sys_curve = (
            abs(float(sys_lay.sys_slope_deg)) > 1e-5
            or abs(float(sys_lay.sys_bow_px)) > 1e-5
            or len(sys_lay.staves) >= 2
        )
        if use_shared_sys_curve:
            staff_curve_style = dict(style)
            staff_curve_style["staff_slope_deg"] = 0.0
            staff_curve_style["staff_curve_px"] = min(1.2, abs(float(style.get("staff_curve_px", 3.5))) * 0.25)
            if eff_use_bspline:
                _max_ms_amp = 0.35 if len(sys_lay.staves) >= 4 else 0.42
                staff_curve_style["staff_bspline_amp_sp"] = min(
                    float(style.get("staff_bspline_amp_sp", 0.45)),
                    _max_ms_amp,
                )
        else:
            staff_curve_style = style

        overhang_prob = float(np.clip(style.get("right_margin_staff_overhang_prob", 0.0), 0.0, 1.0))
        overhang_sp = float(np.clip(style.get("right_margin_staff_overhang_sp", 0.0), 0.0, 4.5))
        sys_do_overhang = (
            (not sys_lay.is_blank_prerule)
            and overhang_prob > 0.0
            and overhang_sp > 0.05
            and float(np_rng.random()) < overhang_prob
        )
        sys_overhang_frac = float(np_rng.uniform(0.45, 1.0)) if sys_do_overhang else 0.0

        for st_lay in sys_lay.staves:
            y_fn_2, ctrl_pts, sp_eff = _get_staff_curve(
                layout_quirks,
                st_lay.x_left,
                st_lay.x_right,
                st_lay.y_center,
                st_lay.sp,
                staff_curve_style,
                np_rng,
            )
            if use_shared_sys_curve:
                res_slope = float(np_rng.uniform(-0.04, 0.04))
                res_bow = float(np_rng.uniform(-1.0, 1.0))
                y_fn_2, ctrl_pts = _apply_shared_system_curve(
                    y_fn_2,
                    ctrl_pts,
                    st_lay.x_left,
                    st_lay.x_right,
                    float(sys_lay.sys_slope_deg) + res_slope,
                    float(sys_lay.sys_bow_px) + res_bow,
                )
            st_lay.sp = sp_eff
            st_lay.ctrl_pts = ctrl_pts
            staff_curves.append((y_fn_2, ctrl_pts, sp_eff))

            min_staff_lw = float(style.get("staff_line_min_px", 1.0))
            max_staff_lw = style.get("staff_line_max_px")
            staff_lw = max(min_staff_lw, sp_eff * staff_lw_ratio * stroke_scale * float(staff_contrast_info["staff_lw_mult"]))
            if max_staff_lw is not None:
                staff_lw = min(staff_lw, float(max_staff_lw))
            draw_staff_rgb = tuple(staff_contrast_info["staff_rgb"])
            if sys_lay.is_blank_prerule:
                # Real pre-ruled manuscript paper uses the same rastrum ink across active & unused staves
                _is_mod = str(style.get("name") or "").startswith("modern_") or bool(style.get("modern_preset"))
                _bw = 0.82 if _is_mod else 0.94
                draw_staff_rgb = tuple(
                    round(float(_bw * draw_staff_rgb[c] + (1.0 - _bw) * paper_rgb[c]), 4)
                    for c in range(3)
                )
            n_staff_lines = max(1, min(8, int(getattr(st_lay, "staff_lines", 5) or 5)))
            line_offsets = _staff_line_offsets(n_staff_lines)
            if sys_lay.is_blank_prerule or not (0 <= st_lay.part_index < len(score.parts)):
                visible_x_spans = [(float(st_lay.x_left), float(st_lay.x_right))]
            else:
                part_obj_s = score.parts[st_lay.part_index]
                any_staff_hidden_sys = any(
                    _mi_s < len(part_obj_s.measures) and bool(getattr(part_obj_s.measures[_mi_s], "staff_hidden", False))
                    for _mi_s in range(sys_lay.measure_start, sys_lay.measure_end)
                )
                if not any_staff_hidden_sys:
                    visible_x_spans = [(float(st_lay.x_left), float(st_lay.x_right))]
                else:
                    visible_x_spans = []
                    for _rm_s, _mi_s in enumerate(range(sys_lay.measure_start, sys_lay.measure_end)):
                        _is_hid_s = (
                            _mi_s < len(part_obj_s.measures)
                            and bool(getattr(part_obj_s.measures[_mi_s], "staff_hidden", False))
                        )
                        if not _is_hid_s and _rm_s < len(sys_lay.bar_x_bounds):
                            _bx0_s, _bx1_s = sys_lay.bar_x_bounds[_rm_s]
                            if _rm_s == 0:
                                _bx0_s = float(st_lay.x_left)
                            if visible_x_spans and abs(visible_x_spans[-1][1] - _bx0_s) <= 2.0:
                                visible_x_spans[-1] = (visible_x_spans[-1][0], float(_bx1_s))
                            else:
                                visible_x_spans.append((float(_bx0_s), float(_bx1_s)))

            for _sx0, _sx1 in visible_x_spans:
                if staff_contrast_info["staff_contrast_mode"] == "ghosted" and n_staff_lines == 5:
                    # Per-line ghosting variation while strictly preserving >= 3 L1-L5 lines >= 10% contrast
                    l_scales = staff_contrast_info["staff_line_contrast_scales"]
                    for idx_l, line_idx in enumerate(line_offsets):
                        sc_l = float(l_scales[idx_l]) if idx_l < len(l_scales) else 1.0
                        l_rgb = tuple(
                            round(float(np.clip(paper_rgb[c] + sc_l * (draw_staff_rgb[c] - paper_rgb[c]), 0.0, 1.0)), 4)
                            for c in range(3)
                        )
                        stroke_engine.draw_staff_line(
                            canvas=canvas,
                            x0=_sx0,
                            x1=_sx1,
                            y_fn=(lambda x, fn=y_fn_2, li=line_idx: fn(x, li)),
                            color_rgb=l_rgb,
                            base_width=staff_lw,
                            style=style,
                        )
                elif use_rastrum:
                    stroke_engine.draw_rastrum_staff(
                        canvas=canvas,
                        x0=_sx0,
                        x1=_sx1,
                        y_fn=y_fn_2,
                        color_rgb=draw_staff_rgb,
                        base_width=staff_lw,
                        style=style,
                        line_indices=line_offsets,
                    )
                else:
                    for line_idx in line_offsets:
                        stroke_engine.draw_staff_line(
                            canvas=canvas,
                            x0=_sx0,
                            x1=_sx1,
                            y_fn=(lambda x, fn=y_fn_2, li=line_idx: fn(x, li)),
                            color_rgb=draw_staff_rgb,
                            base_width=staff_lw,
                            style=style,
                        )

            overhang_drawn_px = 0.0
            if sys_do_overhang:
                ext_target = sp_eff * overhang_sp * sys_overhang_frac
                x_ext_base = min(float(page_w - 6.0), float(st_lay.x_right) + ext_target)
                if x_ext_base > float(st_lay.x_right) + 2.0:
                    overhang_rgb = tuple(
                        round(float(0.55 * ink_rgb[c] + 0.45 * draw_staff_rgb[c]), 4)
                        for c in range(3)
                    )
                    overhang_style = dict(style)
                    overhang_style["wobble_px"] = max(float(style.get("wobble_px", 0.7)), 1.05)
                    overhang_style["rastrum_wobble"] = 0.0
                    overhang_style["staff_lr_fade"] = max(float(style.get("staff_lr_fade", 0.0)), 0.25)
                    for line_idx in line_offsets:
                        lx0_ext = max(float(st_lay.x_left), float(st_lay.x_right) - 0.15 * sp_eff)
                        lx1_ext = min(
                            float(page_w - 4.0),
                            x_ext_base + float(np_rng.uniform(-0.35, 0.45)) * sp_eff,
                        )
                        if lx1_ext > lx0_ext + 2.0:
                            stroke_engine.draw_staff_line(
                                canvas=canvas,
                                x0=lx0_ext,
                                x1=lx1_ext,
                                y_fn=(lambda x, fn=y_fn_2, li=line_idx: fn(x, li)),
                                color_rgb=overhang_rgb,
                                base_width=staff_lw * float(np_rng.uniform(0.92, 1.15)),
                                style=overhang_style,
                            )
                    overhang_drawn_px = x_ext_base - float(st_lay.x_right)
                    layer3_counts["right_staff_overhang"] += 1

            sys_gt_staves.append(
                {
                    "part_index": st_lay.part_index,
                    "part_name": st_lay.part_name,
                    "staff_lines": n_staff_lines,
                    "sp": round(float(sp_eff), 3),
                    "x_left": round(float(st_lay.x_left), 2),
                    "x_right": round(float(st_lay.x_right), 2),
                    "right_overhang_px": round(float(overhang_drawn_px), 2),
                    "y_center": round(float(st_lay.y_center), 2),
                    "ctrl_pts": [[round(c[0], 2), round(c[1], 2)] for c in ctrl_pts],
                    "is_blank_prerule": sys_lay.is_blank_prerule,
                }
            )

        gt_systems.append(
            {
                "system_index": sys_lay.system_index,
                "measure_start": sys_lay.measure_start,
                "measure_end": sys_lay.measure_end,
                "gt_measure_start": macro_topologies.gt_measure_index(
                    sys_lay.measure_start, [s.rendered_measure for s in deleted_bar_slots]
                ),
                "gt_measure_end": macro_topologies.gt_measure_index(
                    sys_lay.measure_end, [s.rendered_measure for s in deleted_bar_slots]
                ),
                "is_blank_prerule": sys_lay.is_blank_prerule,
                "intra_system_blank_of": sys_lay.intra_system_blank_of,
                "part_indices": sys_lay.part_indices if sys_lay.part_indices else [st.part_index for st in sys_lay.staves],
                "bar_x_bounds": [
                    [round(float(bx0_gt), 2), round(float(bx1_gt), 2)]
                    for bx0_gt, bx1_gt in sys_lay.bar_x_bounds
                ],
                "staves": sys_gt_staves,
            }
        )

        if sys_lay.is_blank_prerule:
            if sys_lay.system_index in _faint_blank_groups:
                _fx, _fy0, _fy1, _fsp = _faint_blank_groups[sys_lay.system_index]
                glyph_variants.draw_brace(
                    canvas=canvas,
                    x=_fx - _fsp * 0.7,
                    y_top=_fy0,
                    y_bot=_fy1,
                    sp=_fsp,
                    color_rgb=_brace_rgb,
                    style=style,
                    rng=np_rng,
                )
                _faint_brace_log.append({"on": "blank_group", "y_top": round(_fy0, 2), "y_bot": round(_fy1, 2)})
            if sys_lay.staves:
                _prev_sys_actual_bot_y = max(
                    _prev_sys_actual_bot_y or 0.0,
                    max(float(st.y_center) + 2.0 * float(st.sp) for st in sys_lay.staves),
                )
            continue

        cur_active_sys_idx = active_sys_idx
        active_sys_idx += 1

        # Wave C: On-staff white-out / correction-tape patches right AFTER staff lines and BEFORE GT notes
        if float(style.get("on_staff_whiteout_prob", 0.0) or 0.0) > 0.0 and sys_lay.staves:
            manuscript_marks.apply_on_staff_whiteout_patches(
                canvas=canvas,
                sys_lay=sys_lay,
                staff_curves=staff_curves,
                style=style,
                rng=np_rng,
                paper_rgb=paper_rgb,
                staff_rgb=staff_contrast_info["staff_rgb"],
                staff_lw=float(sys_lay.staves[0].sp) * staff_lw_ratio * stroke_scale,
                marks_out=manuscript_marks_log,
            )

        # Draw system-left connecting barline & grand-staff braces
        if len(sys_lay.staves) >= 2:
            top_st = sys_lay.staves[0]
            top_span = _staff_barline_span(getattr(top_st, "staff_lines", 5))
            bot_span = _staff_barline_span(getattr(sys_lay.staves[-1], "staff_lines", 5))
            y_top = float(staff_curves[0][0](sys_lay.x_left, top_span[0]))
            y_bot = float(staff_curves[-1][0](sys_lay.x_left, bot_span[1]))
            glyph_variants.draw_barline(
                canvas=canvas,
                x=sys_lay.x_left,
                y_top=y_top,
                y_bot=y_bot,
                sp=top_st.sp,
                kind="single",
                color_rgb=ink_rgb,
                style=style,
                rng=np_rng,
            )

            seen_groups: Dict[int, List[int]] = {}
            for idx, st_lay in enumerate(sys_lay.staves):
                if st_lay.brace_group is not None:
                    seen_groups.setdefault(st_lay.brace_group, []).append(idx)
            full_sys_braced = False
            for idxs in seen_groups.values():
                if len(idxs) >= 2:
                    i0, i1 = idxs[0], idxs[-1]
                    if i0 == 0 and i1 == len(sys_lay.staves) - 1:
                        full_sys_braced = True
                    sp0_b = _staff_barline_span(getattr(sys_lay.staves[i0], "staff_lines", 5))
                    sp1_b = _staff_barline_span(getattr(sys_lay.staves[i1], "staff_lines", 5))
                    by0 = float(staff_curves[i0][0](sys_lay.x_left, sp0_b[0]))
                    by1 = float(staff_curves[i1][0](sys_lay.x_left, sp1_b[1]))
                    glyph_variants.draw_brace(
                        canvas=canvas,
                        x=sys_lay.x_left - sys_lay.staves[i0].sp * 0.7,
                        y_top=by0,
                        y_bot=by1,
                        sp=sys_lay.staves[i0].sp,
                        color_rgb=_brace_rgb,
                        style=style,
                        rng=np_rng,
                    )
            # Orchestral part-group square brackets (<group-symbol>bracket</group-symbol>)
            seen_brackets: Dict[int, List[int]] = {}
            for idx, st_lay in enumerate(sys_lay.staves):
                bg_id = getattr(st_lay, "bracket_group", None)
                if bg_id is not None:
                    seen_brackets.setdefault(bg_id, []).append(idx)
            for idxs in seen_brackets.values():
                if len(idxs) >= 2:
                    i0, i1 = idxs[0], idxs[-1]
                    sp0_b = _staff_barline_span(getattr(sys_lay.staves[i0], "staff_lines", 5))
                    sp1_b = _staff_barline_span(getattr(sys_lay.staves[i1], "staff_lines", 5))
                    by0 = float(staff_curves[i0][0](sys_lay.x_left, sp0_b[0]))
                    by1 = float(staff_curves[i1][0](sys_lay.x_left, sp1_b[1]))
                    expressive_glyphs.draw_bracket_variant(
                        canvas=canvas,
                        x=sys_lay.x_left - sys_lay.staves[i0].sp * 0.85,
                        y_top=by0,
                        y_bot=by1,
                        sp=sys_lay.staves[i0].sp,
                        color_rgb=ink_rgb,
                        style=style,
                        rng=np_rng,
                    )
            if (bool(style.get("force_system_brace", False)) or _faint_brace_c > 0.0) and not full_sys_braced and not seen_brackets:
                by0 = float(staff_curves[0][0](sys_lay.x_left, top_span[0]))
                by1 = float(staff_curves[-1][0](sys_lay.x_left, bot_span[1]))
                glyph_variants.draw_brace(
                    canvas=canvas,
                    x=sys_lay.x_left - sys_lay.staves[0].sp * 0.7,
                    y_top=by0,
                    y_bot=by1,
                    sp=sys_lay.staves[0].sp,
                    color_rgb=_brace_rgb,
                    style=style,
                    rng=np_rng,
                )

        # First active musical system draws full part_name (up to 24 chars, auto-scaled);
        # subsequent active systems draw part.abbreviation when non-empty.
        is_first_active_sys = (
            first_active_sys_idx is not None and sys_lay.system_index == first_active_sys_idx
        )
        is_subsequent_active_sys = (
            first_active_sys_idx is not None and sys_lay.system_index > first_active_sys_idx
        )
        if (is_first_active_sys or is_subsequent_active_sys) and sys_lay.staves:
            _pn_drawn_braces: set = set()
            for idx_pn, st_pn in enumerate(sys_lay.staves):
                part_obj_pn = (
                    score.parts[st_pn.part_index]
                    if 0 <= st_pn.part_index < len(score.parts)
                    else None
                )
                if is_first_active_sys:
                    raw_pn = str(
                        (getattr(part_obj_pn, "raw_part_name", None) if part_obj_pn is not None else None)
                        or getattr(st_pn, "raw_part_name", None)
                        or (getattr(part_obj_pn, "name", None) if part_obj_pn is not None else None)
                        or getattr(st_pn, "part_name", "")
                        or ""
                    ).strip()
                    disp_pn = _STAFF_SUFFIX_RE.sub("", raw_pn).strip()
                    if not disp_pn or _GENERIC_PART_NAME_RE.fullmatch(disp_pn):
                        continue
                    max_chars_pn = 24
                else:
                    disp_pn = str(
                        (getattr(part_obj_pn, "abbreviation", "") if part_obj_pn is not None else "")
                        or getattr(st_pn, "part_abbreviation", "")
                        or ""
                    ).strip()
                    if not disp_pn or _GENERIC_PART_NAME_RE.fullmatch(disp_pn):
                        continue
                    max_chars_pn = 14

                bg_pn = getattr(st_pn, "brace_group", None)
                if bg_pn is not None:
                    if bg_pn in _pn_drawn_braces:
                        continue
                    _pn_drawn_braces.add(bg_pn)
                    grp_idxs = [i for i, s_it in enumerate(sys_lay.staves) if getattr(s_it, "brace_group", None) == bg_pn]
                    y_pn = 0.5 * (
                        float(staff_curves[grp_idxs[0]][0](sys_lay.x_left, 0))
                        + float(staff_curves[grp_idxs[-1]][0](sys_lay.x_left, 0))
                    )
                else:
                    y_pn = float(staff_curves[idx_pn][0](sys_lay.x_left, 0))
                sp_pn = float(st_pn.sp)
                has_left_grp = (bg_pn is not None) or (getattr(st_pn, "bracket_group", None) is not None)
                right_edge_pn = sys_lay.x_left - sp_pn * (2.25 if has_left_grp else 0.85)
                avail_w = max(sp_pn * 1.2, right_edge_pn - 8.0)
                if avail_w >= sp_pn * 2.2 and not bool(style.get("dense_archival", False)):
                    # Fit text cleanly inside available left margin without clipping or colliding
                    lbl_txt = disp_pn[:max_chars_pn].strip()
                    min_pn_sz = max(11.0, sp_pn * 0.95)
                    font_h_pn = max(min_pn_sz, min(sp_pn * 1.05, avail_w / max(1.0, float(len(lbl_txt)) * 0.56)))
                    est_w = text_layout.estimate_text_width(lbl_txt, font_h_pn)
                    max_left_room = max(sp_pn * 2.0, right_edge_pn - 4.0)
                    if est_w > max_left_room and len(lbl_txt) > 3:
                        fit_chars = max(3, int(max_left_room / max(1.0, font_h_pn * 0.58)))
                        lbl_txt = lbl_txt[:fit_chars].rstrip()
                        est_w = text_layout.estimate_text_width(lbl_txt, font_h_pn)
                    x_pn = max(4.0, right_edge_pn - est_w)
                    _pn_seed = (int(round(x_pn * 16.0)) * 73856093 ^ int(round(y_pn * 16.0)) * 19349663 ^ 0x50A47B) & 0x7FFFFFFF
                    _pn_rng = np.random.default_rng(_pn_seed)
                    _draw_handwritten_text(
                        canvas,
                        stroke_engine,
                        lbl_txt,
                        x_pn,
                        y_pn + font_h_pn * 0.30,
                        font_h_pn,
                        ink_rgb,
                        style,
                        _pn_rng,
                        italic=False,
                        preserve_case=True,
                        sp=sp_pn,
                        prose_boxes=prose_boxes,
                        prose_class="part_label",
                        sys_idx=sys_lay.system_index,
                        part_index=st_pn.part_index,
                    )

        # Precompute bounded per-staff barline stagger staff_bar_x[s_idx][rel_m]
        # and shared system-level beat grid system_beat_to_x[rel_m] for multi-staff systems.
        n_sys_staves = len(sys_lay.staves)
        n_sys_bars = len(sys_lay.bar_x_bounds)
        base_end_cram_s = float(np.clip(style.get("end_bar_cram", 0.15), 0.0, 0.80))
        base_panic_s = float(np.clip(styles.resolve_ductus_param(style, "bar_end_panic_strength", 0.0), 0.0, 0.85))
        bar_stag_sp = float(
            np.clip(
                style.get(
                    "barline_stagger_sp",
                    0.25 + 0.50 * min(1.0, base_end_cram_s / 0.35),
                ),
                0.0,
                0.75,
            )
        )
        staff_bar_x: List[List[float]] = []
        for s_i, st_lay in enumerate(sys_lay.staves):
            sp_s = float(staff_curves[s_i][2])
            row_bx: List[float] = []
            prev_bx = st_lay.x_left
            for rel_m, (bx0_b, bx1_b) in enumerate(sys_lay.bar_x_bounds):
                dx_b = (
                    float(np_rng.uniform(-bar_stag_sp, bar_stag_sp)) * sp_s
                    if (n_sys_staves >= 2 and bar_stag_sp > 1e-4)
                    else 0.0
                )
                cand_bx = bx1_b + dx_b
                min_bx = prev_bx + max(2.2 * sp_s, 0.25 * max(1.0, bx1_b - bx0_b))
                max_bx = min(float(page_w - 8), st_lay.x_right + 0.65 * sp_s)
                if rel_m < n_sys_bars - 1:
                    next_bx1 = sys_lay.bar_x_bounds[rel_m + 1][1]
                    max_bx = min(max_bx, next_bx1 - max(2.2 * sp_s, 0.25 * max(1.0, next_bx1 - bx1_b)))
                cand_bx = float(np.clip(cand_bx, min_bx, max(min_bx, max_bx)))
                row_bx.append(cand_bx)
                prev_bx = cand_bx
            staff_bar_x.append(row_bx)

        # Scribe-parameterized header spacing constants (shared base per system, slight per-staff jitter)
        hdr_mult = float(np.clip(style.get("header_spacing_mult", 1.0 - 0.18 * base_end_cram_s), 0.72, 1.32))
        left_pad_sp_base = float(np.clip(float(style.get("left_pad_sp", 0.70)) * hdr_mult, 0.35, 1.25))
        clef_adv_sp_base = float(np.clip(float(style.get("clef_adv_sp", 2.50)) * hdr_mult, 1.75, 3.30))
        key_post_sp_base = float(np.clip(float(style.get("key_post_sp", 0.70)) * hdr_mult, 0.35, 1.25))
        time_adv_sp_base = float(np.clip(float(style.get("time_adv_sp", 2.10)) * hdr_mult, 1.50, 2.80))

        # Build ramped bar_style for last 1-2 measures in each system (system-level cramming)
        # plus optional intra-page system-to-system slant drift (Historical-ONLY hand-flow drift).
        sys_slant_drift = float(np.clip(style.get("system_slant_drift_deg", 0.0) or 0.0, 0.0, 6.0))
        sys_slant_delta = float(np_rng.uniform(-sys_slant_drift, sys_slant_drift)) if sys_slant_drift > 1e-4 else 0.0
        base_slant_sys = float(style.get("slant_deg", 0.0) or 0.0)
        bar_styles_sys: List[Dict[str, Any]] = []
        for rel_m in range(n_sys_bars):
            need_cram = n_sys_bars >= 2 and rel_m >= n_sys_bars - 2 and sys_lay.sys_cram_strength > 1e-4
            if need_cram or abs(sys_slant_delta) > 1e-4:
                bs = dict(style)
                if abs(sys_slant_delta) > 1e-4:
                    bs["slant_deg"] = float(np.clip(base_slant_sys + sys_slant_delta, -28.0, 28.0))
                if need_cram:
                    ramp = 1.0 if rel_m == n_sys_bars - 1 else 0.5
                    bs["end_bar_cram"] = float(np.clip(base_end_cram_s + 0.35 * ramp * sys_lay.sys_cram_strength, 0.0, 0.80))
                    bs["bar_end_panic_strength"] = float(np.clip(base_panic_s + 0.45 * ramp * sys_lay.sys_cram_strength, 0.0, 0.85))
                bar_styles_sys.append(bs)
            else:
                bar_styles_sys.append(style)

        # Per-system stochastic continuation header omission (50% both, 25% clef-only, 25% key-only)
        # Never omits on system 0 unless is_continuation_page=True (standalone Page 2+ benchmark mode).
        if cur_active_sys_idx == 0:
            sys_omit_clef = eff_is_continuation_page
            sys_omit_key = eff_is_continuation_page
            sys_omit_time = eff_is_continuation_page
        elif eff_omit_cont_clefs_keys:
            sys_omit_clef = True
            sys_omit_key = True
            if eff_omit_cont_time_prob > 0.0:
                _sys_omit_time_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(cur_active_sys_idx), 0x4F6D546D])
                sys_omit_time = bool(float(_sys_omit_time_rng.random()) < eff_omit_cont_time_prob)
            else:
                sys_omit_time = False
        elif eff_omit_cont_prob > 0.0:
            _sys_omit_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(cur_active_sys_idx), 0x4F6D6974])
            if float(_sys_omit_rng.random()) < eff_omit_cont_prob:
                _u_omit_mode = float(_sys_omit_rng.random())
                if _u_omit_mode < 0.50:
                    sys_omit_clef, sys_omit_key = True, True
                elif _u_omit_mode < 0.75:
                    sys_omit_clef, sys_omit_key = True, False
                else:
                    sys_omit_clef, sys_omit_key = False, True
            else:
                sys_omit_clef, sys_omit_key = False, False
            if eff_omit_cont_time_prob > 0.0:
                _sys_omit_time_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(cur_active_sys_idx), 0x4F6D546D])
                sys_omit_time = bool(float(_sys_omit_time_rng.random()) < eff_omit_cont_time_prob)
            else:
                sys_omit_time = False
        else:
            sys_omit_clef, sys_omit_key = False, False
            if eff_omit_cont_time_prob > 0.0:
                _sys_omit_time_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(cur_active_sys_idx), 0x4F6D546D])
                sys_omit_time = bool(float(_sys_omit_time_rng.random()) < eff_omit_cont_time_prob)
            else:
                sys_omit_time = False

        # Correlated system-level beat grid across all staves in multi-staff systems
        system_beat_to_x_map: Dict[int, Callable[[float], float]] = {}
        if n_sys_staves >= 2:
            sp_sys = float(staff_curves[0][2])
            for rel_m, m_idx in enumerate(range(sys_lay.measure_start, sys_lay.measure_end)):
                bx0_m, bx1_m = sys_lay.bar_x_bounds[rel_m]
                union_events: List[ScoreEvent] = []
                union_extra_beats: List[float] = []
                max_hdr_w = left_pad_sp_base * sp_sys
                for st_lay_m in sys_lay.staves:
                    p_m = score.parts[st_lay_m.part_index]
                    if m_idx >= len(p_m.measures):
                        continue
                    mm = p_m.measures[m_idx]
                    hdr_w = left_pad_sp_base * sp_sys
                    if mm.left_barline == "repeat_left":
                        hdr_w += 1.1 * sp_sys
                    sys0_h = sys0_part_header.get(st_lay_m.part_index)
                    if rel_m == 0:
                        if cur_active_sys_idx == 0:
                            omit_clef_m = bool(sys_omit_clef and not mm.clef_change)
                            omit_key_m = bool(sys_omit_key and not mm.key_change)
                            omit_time_m = bool(sys_omit_time and not mm.time_change)
                        else:
                            _can_omit_m = (
                                not mm.clef_change
                                and not mm.key_change
                                and sys0_h is not None
                                and (mm.clef, int(mm.key_fifths)) == sys0_h
                            )
                            omit_clef_m = bool(sys_omit_clef and _can_omit_m)
                            omit_key_m = bool(sys_omit_key and _can_omit_m)
                            omit_time_m = bool(sys_omit_time and not mm.time_change)
                    else:
                        omit_clef_m = False
                        omit_key_m = False
                        omit_time_m = False
                    if (rel_m == 0 or mm.clef_change) and not omit_clef_m and str(getattr(mm, "start_clef", None) or mm.clef).strip().lower() not in ("none", "clef-none"):
                        hdr_w += clef_adv_sp_base * sp_sys
                    if (rel_m == 0 or mm.key_change) and mm.key_fifths != 0 and not omit_key_m:
                        hdr_w += (abs(int(mm.key_fifths)) * 0.85 + key_post_sp_base) * sp_sys
                    if (m_idx == 0 or mm.time_change) and not omit_time_m:
                        hdr_w += time_adv_sp_base * sp_sys
                    max_hdr_w = max(max_hdr_w, hdr_w)
                    if mm.multi_bar_rest <= 1:
                        union_events.extend(
                            ev for ev in mm.events if not (isinstance(ev, NoteEvent) and ev.is_grace)
                        )
                        union_extra_beats.extend(
                            [d.beat_offset for d in mm.dynamics]
                            + [t.beat_offset for t in mm.tempos]
                            + [h.beat_offset for h in getattr(mm, "harmonies", [])]
                            + [r.beat_offset for r in getattr(mm, "rehearsals", [])]
                            + [fb.beat_offset for fb in getattr(mm, "figured_bass", [])]
                            + [mc.beat_offset for mc in mm.mid_changes]
                        )
                sys_x0 = min(bx0_m + max_hdr_w, bx0_m + 0.58 * max(1.0, bx1_m - bx0_m))
                sys_x1 = bx1_m - sp_sys * 0.5
                if union_events or union_extra_beats:
                    _, shared_b2x = _compute_beat_x_map(
                        layout_quirks, sys_x0, sys_x1, sp_sys, union_events, union_extra_beats, bar_styles_sys[rel_m], np_rng
                    )
                    system_beat_to_x_map[rel_m] = shared_b2x

        cross_staff_slop_sp = float(
            np.clip(
                style.get(
                    "cross_staff_x_slop_sp",
                    0.15 + 0.30 * min(1.0, base_end_cram_s / 0.35),
                ),
                0.0,
                0.45,
            )
        )

        # Render each staff's measures in this system
        xstaff_beam_groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
        for s_idx, st_lay in enumerate(sys_lay.staves):
            part = score.parts[st_lay.part_index]
            y_fn_2, _, sp = staff_curves[s_idx]

            if cur_active_sys_idx == 0 and sys_lay.measure_start < len(part.measures):
                _m0 = part.measures[sys_lay.measure_start]
                sys0_part_header[st_lay.part_index] = (_m0.clef, int(_m0.key_fifths))

            def y_mid(x_val: float, _fn: Callable[[Any, int], Any] = y_fn_2) -> float:
                return float(_fn(x_val, 0))

            # Track rendered note coordinates in this system for ties/slurs/hairpins & skyline
            # (m_idx, ev_idx) -> (ex, {step: ny}, stem_dir, min_y, max_y)
            rendered_notes: Dict[Tuple[int, int], Tuple[float, Dict[int, float], int, float, float]] = {}
            measure_beat_to_x: Dict[int, Callable[[float], float]] = {}
            below_dyn_spans: List[Tuple[float, float]] = []
            below_hp_spans: List[Tuple[float, float, float]] = []
            mrep_anchors = _plan_measure_repeat_anchors(part.measures, sys_lay.measure_start, sys_lay.measure_end)

            skyline = text_layout.StaffSkyline()
            n_staff_lines_s = max(1, min(8, int(getattr(st_lay, "staff_lines", 5) or 5)))
            _st_line_offs_s = _staff_line_offsets(n_staff_lines_s)
            staff_top_off_s = float(_st_line_offs_s[0])
            staff_bot_off_s = float(_st_line_offs_s[-1])
            sky_min_y = sp * 0.35
            sky_max_y = float(page_h) - sp * 0.35
            _cur_top_line_y = min(
                float(st_lay.y_center) + staff_top_off_s * sp,
                float(y_fn_2(sys_lay.x_left, staff_top_off_s)),
                float(y_fn_2(sys_lay.x_right, staff_top_off_s)),
            )
            _cur_bot_line_y = max(
                float(st_lay.y_center) + staff_bot_off_s * sp,
                float(y_fn_2(sys_lay.x_left, staff_bot_off_s)),
                float(y_fn_2(sys_lay.x_right, staff_bot_off_s)),
            )
            _use_sys0_hdr_boxes = False
            if s_idx == 0:
                if first_active_sys_idx is not None and sys_lay.system_index == first_active_sys_idx:
                    if _hdr_prose_boxes:
                        _use_sys0_hdr_boxes = True
                    elif sys0_header_bottom_y > 0.0:
                        sky_min_y = max(sky_min_y, sys0_header_bottom_y + 0.8 * sp)
                elif _prev_sys_actual_bot_y is not None:
                    sky_min_y = max(
                        sky_min_y,
                        min(_prev_sys_actual_bot_y + 0.45 * sp, max(sp * 0.35, _cur_top_line_y - 1.0 * sp)),
                    )
            else:
                _prev_st_s = sys_lay.staves[s_idx - 1]
                _prev_st_bot = float(_prev_st_s.y_center) + 2.0 * float(_prev_st_s.sp)
                sky_min_y = max(
                    sky_min_y,
                    min(_prev_st_bot + 0.45 * sp, max(sp * 0.35, _cur_top_line_y - 1.0 * sp)),
                )
            if s_idx == len(sys_lay.staves) - 1:
                _next_active_sys = (
                    _active_systems_list[cur_active_sys_idx + 1]
                    if cur_active_sys_idx + 1 < len(_active_systems_list)
                    else None
                )
                if _next_active_sys is not None and _next_active_sys.staves:
                    _nxt_parts = [
                        score.parts[st_n.part_index]
                        for st_n in _next_active_sys.staves
                        if 0 <= st_n.part_index < len(score.parts)
                    ]
                    _nxt_top_ext_sp, _ = _estimate_system_vertical_extents(
                        _nxt_parts,
                        _next_active_sys.measure_start,
                        _next_active_sys.measure_end,
                        stem_length_scale=_stem_scale_global,
                    )
                    _nxt_sp0 = float(_next_active_sys.staves[0].sp)
                    _nxt_top_bound = float(_next_active_sys.staves[0].y_center) - _nxt_top_ext_sp * _nxt_sp0 - 0.45 * sp
                    sky_max_y = min(sky_max_y, max(_cur_bot_line_y + 1.0 * sp, _nxt_top_bound))
                else:
                    sky_max_y = min(sky_max_y, max(_cur_bot_line_y + 1.0 * sp, footer_top_y - 0.6 * sp))
            else:
                _nxt_st_s = sys_lay.staves[s_idx + 1]
                _nxt_st_top = float(_nxt_st_s.y_center) - 2.0 * float(_nxt_st_s.sp)
                sky_max_y = min(sky_max_y, max(_cur_bot_line_y + 1.0 * sp, _nxt_st_top - 0.45 * sp))
            staff_lowest_music_y = max(
                float(st_lay.y_center) + staff_bot_off_s * sp,
                float(y_fn_2(sys_lay.x_left, staff_bot_off_s)),
                float(y_fn_2(sys_lay.x_right, staff_bot_off_s)),
            )
            pending_above_items: List[Dict[str, Any]] = []
            pending_below_items: List[Dict[str, Any]] = []
            pending_lyrics: List[Dict[str, Any]] = []
            pending_voltas: List[Tuple[int, float, float, Any]] = []
            volta_meta_by_m: Dict[int, Dict[str, Any]] = {}

            def _queue_measure_annotations(
                m_obj: Any,
                m_i: int,
                b2x_fn: Callable[[float], float],
                bar_x0: float,
                fixed_x: Optional[float] = None,
            ) -> None:
                for dyn in m_obj.dynamics:
                    dx_a = float(fixed_x if fixed_x is not None else b2x_fn(dyn.beat_offset))
                    (pending_above_items if dyn.placement == "above" else pending_below_items).append(
                        {"kind": "dynamic", "x": dx_a, "dyn": dyn, "m_idx": m_i}
                    )
                _tempo_lane_idx: Dict[Tuple[str, float], int] = {}
                for tmp in m_obj.tempos:
                    tx_a = float(fixed_x if fixed_x is not None else b2x_fn(tmp.beat_offset))
                    tmp_pl = getattr(tmp, "placement", "above")
                    _tb_key = (tmp_pl, round(float(getattr(tmp, "beat_offset", 0.0) or 0.0), 3))
                    lane_ord = _tempo_lane_idx.get(_tb_key, 0)
                    _tempo_lane_idx[_tb_key] = lane_ord + 1
                    (pending_below_items if tmp_pl == "below" else pending_above_items).append(
                        {
                            "kind": "tempo",
                            "x": tx_a,
                            "tmp": tmp,
                            "m_idx": m_i,
                            "lane_key": (m_i, _tb_key),
                            "lane_ord": lane_ord,
                        }
                    )
                has_nav_at_0_m = False
                for nav in (getattr(m_obj, "navigations", None) or ()):
                    nx_nav = float(fixed_x if fixed_x is not None else b2x_fn(nav.beat_offset))
                    n_pl = getattr(nav, "placement", "above")
                    if n_pl != "below" and abs(float(nav.beat_offset)) < 0.25:
                        has_nav_at_0_m = True
                    (pending_below_items if n_pl == "below" else pending_above_items).append(
                        {"kind": "navigation", "x": nx_nav, "nav": nav, "m_idx": m_i}
                    )
                ic_txt_m = getattr(m_obj, "inst_change", None)
                if ic_txt_m and fixed_x is None:
                    ix_ic = float(b2x_fn(0.0) if m_i == 0 else (bar_x0 + sp * 0.55))
                    if has_nav_at_0_m:
                        ix_ic += sp * 1.65
                    pending_above_items.append(
                        {"kind": "inst_change", "x": ix_ic, "text": str(ic_txt_m), "m_idx": m_i}
                    )
                for harm in getattr(m_obj, "harmonies", []):
                    hx_a = float(fixed_x if fixed_x is not None else b2x_fn(harm.beat_offset))
                    h_pl = getattr(harm, "placement", "above")
                    (pending_below_items if h_pl == "below" else pending_above_items).append(
                        {"kind": "harmony", "x": hx_a, "harm": harm, "m_idx": m_i}
                    )
                for reh in getattr(m_obj, "rehearsals", []):
                    rx_a = float(fixed_x if fixed_x is not None else b2x_fn(reh.beat_offset))
                    r_pl = getattr(reh, "placement", "above")
                    (pending_below_items if r_pl == "below" else pending_above_items).append(
                        {"kind": "rehearsal", "x": rx_a, "reh": reh, "m_idx": m_i}
                    )
                for fb in getattr(m_obj, "figured_bass", []):
                    fx_a = float(fixed_x if fixed_x is not None else b2x_fn(fb.beat_offset))
                    fb_pl = getattr(fb, "placement", "below")
                    (pending_above_items if fb_pl == "above" else pending_below_items).append(
                        {"kind": "figured_bass", "x": fx_a, "fb": fb, "m_idx": m_i}
                    )

            for rel_m, m_idx in enumerate(range(sys_lay.measure_start, sys_lay.measure_end)):
                if m_idx >= len(part.measures):
                    continue
                meas = part.measures[m_idx]
                is_staff_hidden_m = bool(getattr(meas, "staff_hidden", False))
                bx0_raw, _bx1_raw = sys_lay.bar_x_bounds[rel_m]
                bx0 = staff_bar_x[s_idx][rel_m - 1] if rel_m > 0 else bx0_raw
                bx1 = staff_bar_x[s_idx][rel_m]
                skyline.reserve(
                    bx0,
                    bx1,
                    min(float(y_fn_2(bx0, staff_top_off_s)), float(y_fn_2(bx1, staff_top_off_s))),
                    max(float(y_fn_2(bx0, staff_bot_off_s)), float(y_fn_2(bx1, staff_bot_off_s))),
                )
                bar_style_here = bar_styles_sys[rel_m]
                left_pad_sp = float(np.clip(left_pad_sp_base * float(np_rng.uniform(0.86, 1.16)), 0.35, 1.25))
                clef_adv_sp = float(np.clip(clef_adv_sp_base * float(np_rng.uniform(0.88, 1.12)), 1.75, 3.30))
                key_post_sp = float(np.clip(key_post_sp_base * float(np_rng.uniform(0.84, 1.18)), 0.35, 1.25))
                time_adv_sp = float(np.clip(time_adv_sp_base * float(np_rng.uniform(0.88, 1.12)), 1.50, 2.80))
                cursor_x = bx0 + sp * left_pad_sp

                sys0_hdr = sys0_part_header.get(st_lay.part_index)
                if rel_m == 0:
                    if cur_active_sys_idx == 0:
                        omit_clef_here = bool(sys_omit_clef and not meas.clef_change)
                        omit_key_here = bool(sys_omit_key and not meas.key_change)
                        omit_time_here = bool(sys_omit_time and not meas.time_change)
                    else:
                        _can_omit_cont_here = (
                            not meas.clef_change
                            and not meas.key_change
                            and sys0_hdr is not None
                            and (meas.clef, int(meas.key_fifths)) == sys0_hdr
                        )
                        omit_clef_here = bool(sys_omit_clef and _can_omit_cont_here)
                        omit_key_here = bool(sys_omit_key and _can_omit_cont_here)
                        omit_time_here = bool(sys_omit_time and not meas.time_change)
                        if omit_time_here and m_idx == 0:
                            any_cont_time_omitted = True
                        if omit_clef_here or omit_key_here:
                            any_cont_header_omitted = True
                else:
                    omit_clef_here = False
                    omit_key_here = False
                    omit_time_here = False

                bar_clef_here = getattr(meas, "start_clef", None) or meas.clef
                is_clef_none_here = str(bar_clef_here).strip().lower() in ("none", "clef-none")
                drew_hdr_here = False
                # Clef at start of system or on clef change
                if (rel_m == 0 or meas.clef_change) and not omit_clef_here and not is_clef_none_here and not is_staff_hidden_m:
                    clef_x = cursor_x + sp * (clef_adv_sp * 0.36)
                    clef_style_ev = style
                    if (
                        not clean_paper
                        and not is_tablet_stylus
                        and not bool(style.get("dense_archival", False))
                        and not bool(style.get("hairline_ink_mode"))
                    ):
                        _cl_pr = float(np.clip(1.0 + 0.08 * math.sin(cur_active_sys_idx * 1.35 + (int(seed) % 17) * 0.41), 0.90, 1.12))
                        clef_style_ev = dict(style)
                        clef_style_ev["stroke_scale"] = float(style.get("stroke_scale", 1.0)) * _cl_pr
                    _draw_clef_with_octave(
                        canvas=canvas,
                        glyph_mod=glyph_variants,
                        clef_name=bar_clef_here,
                        cx=clef_x,
                        cy=y_mid(clef_x),
                        sp=sp,
                        ink_rgb=ink_rgb,
                        style=clef_style_ev,
                        np_rng=np_rng,
                    )
                    cursor_x += sp * clef_adv_sp
                    drew_hdr_here = True

                # Key signature at start of system or on key change
                if (rel_m == 0 or meas.key_change) and meas.key_fifths != 0 and not omit_key_here and not is_staff_hidden_m:
                    end_x = glyph_variants.draw_key_sig(
                        canvas=canvas,
                        x_start=cursor_x,
                        y_lines=y_fn_2,
                        sp=sp,
                        fifths=meas.key_fifths,
                        clef_kind=bar_clef_here,
                        color_rgb=ink_rgb,
                        style=_style_for_keysig(meas.key_fifths),
                        rng=np_rng,
                    )
                    cursor_x = end_x + sp * key_post_sp
                    drew_hdr_here = True

                # Time signature on measure 0 or on time change
                if (m_idx == 0 or meas.time_change) and not omit_time_here and not is_staff_hidden_m:
                    cur_ts_sym = resolved_time_symbols.get(
                        (st_lay.part_index, m_idx),
                        getattr(meas, "time_symbol", None),
                    )
                    eff_ts_sym = expressive_glyphs.resolve_time_sig_symbol(
                        meas.time_sig[0],
                        meas.time_sig[1],
                        style,
                        time_symbol=cur_ts_sym,
                    )
                    is_2digit_ts = (eff_ts_sym is None) and (int(meas.time_sig[0]) >= 10 or int(meas.time_sig[1]) >= 10)
                    eff_time_adv_sp = time_adv_sp + (0.40 if is_2digit_ts else 0.0)
                    tx = cursor_x + sp * (eff_time_adv_sp * 0.42 if is_2digit_ts else eff_time_adv_sp * 0.38)
                    if eff_ts_sym is not None and cur_ts_sym is None:
                        resolved_time_symbols[(st_lay.part_index, m_idx)] = eff_ts_sym
                        # Propagate effective symbol to subsequent measures until next time change
                        for fwd_offset, fwd_m in enumerate(part.measures[m_idx + 1:], start=1):
                            if fwd_m.time_change:
                                break
                            fwd_key = (st_lay.part_index, m_idx + fwd_offset)
                            if fwd_key not in resolved_time_symbols and getattr(fwd_m, "time_symbol", None) is None:
                                resolved_time_symbols[fwd_key] = eff_ts_sym
                    _ts_num_only_p = float(np.clip(style.get("timesig_numerator_only_prob", 0.0) or 0.0, 0.0, 0.50))
                    _use_ts_num_only = (
                        eff_ts_sym is None
                        and _ts_num_only_p > 0.0
                        and (int(meas.time_sig[0]), int(meas.time_sig[1])) in ((2, 2), (2, 4), (3, 4), (4, 4))
                        and float(np_rng.random()) < _ts_num_only_p
                    )
                    glyph_variants.draw_time_sig(
                        canvas=canvas,
                        num=meas.time_sig[0],
                        den=meas.time_sig[1],
                        cx=tx,
                        cy=y_mid(tx),
                        sp=sp,
                        color_rgb=ink_rgb,
                        style=style,
                        rng=np_rng,
                        time_symbol=eff_ts_sym,
                        numerator_only=_use_ts_num_only,
                    )
                    cursor_x += sp * eff_time_adv_sp
                    drew_hdr_here = True

                # Left repeat barline if present (drawn AFTER clef/key/time when a header is drawn!)
                if meas.left_barline == "repeat_left":
                    lb_top, lb_bot = _staff_barline_span(getattr(st_lay, "staff_lines", 5))
                    rep_x = (cursor_x + sp * 0.10) if drew_hdr_here else (bx0 + sp * 0.15)
                    glyph_variants.draw_barline(
                        canvas=canvas,
                        x=rep_x,
                        y_top=float(y_fn_2(rep_x, lb_top)),
                        y_bot=float(y_fn_2(rep_x, lb_bot)),
                        sp=sp,
                        kind="repeat-left",
                        color_rgb=ink_rgb,
                        style=style,
                        rng=np_rng,
                    )
                    cursor_x = max(cursor_x, rep_x) + sp * 1.1

                min_post_hdr_x = cursor_x

                # Round 53: subtle clef/key-sig-to-first-note organic entrance breathing (±0.12*sp)
                if (
                    meas.events
                    and not clean_paper
                    and not is_tablet_stylus
                    and not bool(style.get("dense_archival", False))
                    and not bool(style.get("hairline_ink_mode"))
                ):
                    _ent_seed = (
                        int(seed) * 2654435761
                        ^ (cur_active_sys_idx * 73856093)
                        ^ (m_idx * 19349663)
                        ^ 0x53E47A
                    ) & 0x7FFFFFFF
                    _ent_rng = np.random.default_rng(_ent_seed)
                    cursor_x = max(min_post_hdr_x, cursor_x + float(_ent_rng.uniform(-0.12, 0.12)) * sp)

                # Clamp header cursor_x so notes never crush, while NEVER rewinding left of drawn header!
                if meas.events:
                    max_hdr_x = max(min_post_hdr_x, bx0 + 0.58 * max(1.0, bx1 - bx0))
                    if cursor_x > max_hdr_x:
                        cursor_x = max_hdr_x

                # Collect Volta bracket on top staff of system for skyline-cleared placement
                if s_idx == 0:
                    vb = meas.volta
                    if vb is None:
                        for _st_v in sys_lay.staves[1:]:
                            _p_v = score.parts[_st_v.part_index]
                            if m_idx < len(_p_v.measures) and _p_v.measures[m_idx].volta is not None:
                                vb = _p_v.measures[m_idx].volta
                                break
                    if vb is not None:
                        if rel_m == 0 and drew_hdr_here:
                            vx0 = max(bx0 + sp * 0.15, min_post_hdr_x - sp * 0.30)
                        elif meas.left_barline == "repeat_left":
                            vx0 = max(bx0 + sp * 0.35, min_post_hdr_x - sp * 0.30)
                        elif (
                            rel_m > 0
                            and m_idx > 0
                            and str(part.measures[m_idx - 1].barline or "").lower()
                            in ("repeat_right", "repeat-right", "repeat_both", "repeat-both", "double", "final")
                        ):
                            vx0 = bx0 + sp * 0.32
                        else:
                            vx0 = bx0 + sp * 0.15
                        vx1_full = max(vx0 + sp * 2.0, bx1 - sp * 0.15)
                        vx1 = vx1_full

                        _v_arch = str(
                            style.get("volta_archetype")
                            or expressive_glyphs.resolve_expressive_archetype(style, "volta_archetype")
                        ).strip().lower()
                        _v_hk_style = expressive_glyphs._resolve_volta_hook_style(style, _v_arch)
                        _is_jazz_v = (
                            str(style.get("l3_script_style") or "").strip().lower() in ("jazz_copyist", "all_caps_copyist")
                            or _v_arch == "angled_hook_jazz"
                            or _v_hk_style == "vertical_realbook"
                        )
                        _v_seed = (
                            int(seed) * 2654435761
                            ^ (int(vb.start_measure) * 73856093)
                            ^ (sum(ord(ch) for ch in str(vb.text or "")) * 19349663)
                            ^ 0x564F4C54
                        ) & 0x7FFFFFFF
                        _v_rng = np.random.default_rng(_v_seed)

                        _stub_p = float(np.clip(style.get("volta_stub_prob", 0.0) or 0.0, 0.0, 1.0))
                        _open_p = float(np.clip(style.get("volta_open_right_prob", 0.0) or 0.0, 0.0, 1.0))
                        if _v_arch == "closed_box_both_hooks":
                            _use_stub = False
                            _force_open_right = False
                        else:
                            if _stub_p <= 0.0 and not vb.closed_right and _is_jazz_v:
                                _stub_p = 0.72
                            _use_stub = bool(_v_rng.random() < _stub_p)
                            _force_open_right = bool(_v_rng.random() < _open_p)

                        if _is_jazz_v or _use_stub:
                            _is_nested_chord = bool(_v_rng.random() < 0.88)
                        elif (
                            not bool(style.get("dense_archival", False))
                            and not bool(style.get("hairline_ink_mode"))
                            and _v_arch != "closed_box_both_hooks"
                        ):
                            _is_nested_chord = bool(_v_rng.random() < 0.35)
                        else:
                            _is_nested_chord = False

                        _stub_frac = float(_v_rng.uniform(0.36, 0.62))
                        _open_end_frac = float(_v_rng.uniform(0.55, 0.92))

                        if _use_stub:
                            if m_idx == vb.start_measure:
                                vx1 = min(vx1_full, vx0 + max(sp * 2.6, (vx1_full - vx0) * _stub_frac))
                                volta_meta_by_m[m_idx] = {
                                    "vx0": vx0,
                                    "vx1": vx1,
                                    "vx1_full": vx1_full,
                                    "bx0": bx0,
                                    "bx1": bx1,
                                    "vb": vb,
                                    "use_stub": True,
                                    "force_open_right": True,
                                    "is_nested_chord": _is_nested_chord,
                                    "nested_chords": [],
                                }
                                pending_voltas.append((m_idx, vx0, vx1, vb))
                        else:
                            if m_idx == vb.end_measure and (not vb.closed_right or _force_open_right) and _is_jazz_v:
                                vx1 = min(vx1_full, vx0 + max(sp * 3.5, (vx1_full - vx0) * _open_end_frac))
                            volta_meta_by_m[m_idx] = {
                                "vx0": vx0,
                                "vx1": vx1,
                                "vx1_full": vx1_full,
                                "bx0": bx0,
                                "bx1": bx1,
                                "vb": vb,
                                "use_stub": False,
                                "force_open_right": _force_open_right,
                                "is_nested_chord": _is_nested_chord,
                                "nested_chords": [],
                            }
                            pending_voltas.append((m_idx, vx0, vx1, vb))

                # Multi-bar rest shortcut
                mrep_bars = int(getattr(meas, "measure_repeat", 0) or 0)
                if meas.multi_bar_rest > 1:
                    _yc_mbr = y_mid(0.5 * (cursor_x + bx1))
                    _draw_multi_bar_rest(
                        canvas=canvas,
                        stroke_mod=stroke_engine,
                        glyph_mod=glyph_variants,
                        x0=cursor_x,
                        x1=bx1 - sp * 0.4,
                        yc=_yc_mbr,
                        count=meas.multi_bar_rest,
                        sp=sp,
                        ink_rgb=ink_rgb,
                        style=style,
                        np_rng=np_rng,
                    )
                    skyline.reserve(cursor_x, bx1 - sp * 0.4, _yc_mbr - sp * 2.4, _yc_mbr + sp * 2.2)
                    measure_beat_to_x[m_idx] = (lambda _b, x=0.5 * (cursor_x + bx1): x)
                    _queue_measure_annotations(meas, m_idx, measure_beat_to_x[m_idx], bx0, fixed_x=0.5 * (cursor_x + bx1))
                elif mrep_bars > 0:
                    # Measure-repeat shorthand ('%' / '//' / '4'): skip drawing notes & render repeat symbol
                    # once per multi-bar repeat block (on the center barline for 2-bar/4-bar repeats).
                    cx_rep = 0.5 * (cursor_x + bx1)
                    anchor_info = mrep_anchors.get(m_idx)
                    if anchor_info is not None:
                        anchor_bars, on_right_barline = anchor_info
                        rep_x = bx1 if on_right_barline else cx_rep
                        _ym_rep = y_mid(rep_x)
                        _draw_ditto_repeat(
                            canvas,
                            stroke_engine,
                            rep_x,
                            _ym_rep,
                            sp,
                            anchor_bars,
                            ink_rgb,
                            style,
                            np_rng,
                        )
                        skyline.reserve(rep_x - sp * 1.2, rep_x + sp * 1.2, _ym_rep - sp * 1.4, _ym_rep + sp * 1.4)
                        layer3_counts["ditto_repeats"] += 1
                    measure_beat_to_x[m_idx] = (lambda _b, x=cx_rep: x)
                    _queue_measure_annotations(meas, m_idx, measure_beat_to_x[m_idx], bx0, fixed_x=cx_rep)
                else:
                    # Compute horizontal positions aligned by beat across voices (and correlated across staves)
                    extra_beats = (
                        [d.beat_offset for d in meas.dynamics]
                        + [t.beat_offset for t in meas.tempos]
                        + [h.beat_offset for h in getattr(meas, "harmonies", [])]
                        + [r.beat_offset for r in getattr(meas, "rehearsals", [])]
                        + [fb.beat_offset for fb in getattr(meas, "figured_bass", [])]
                        + [mc.beat_offset for mc in meas.mid_changes]
                    )
                    # Reserve extra right padding for right repeat barlines (|: / :|)
                    right_bar_pad = sp * 1.40 if str(getattr(meas, "barline", "") or "").lower() in ("repeat-right", "repeat_right", "repeat-both", "repeat_both") else sp * 0.5
                    # Reserve left headroom for leading beat-0 grace notes so they don't collide with header/barline
                    n_lead_grace = 0
                    for _ev_lg in meas.events:
                        if isinstance(_ev_lg, NoteEvent) and _ev_lg.is_grace:
                            n_lead_grace += 1
                        else:
                            break
                    grace_lead_pad = min(sp * 1.05 * n_lead_grace, max(0.0, (bx1 - right_bar_pad - cursor_x) * 0.25)) if n_lead_grace > 0 else 0.0

                    if rel_m in system_beat_to_x_map:
                        shared_b2x = system_beat_to_x_map[rel_m]
                        x_lo_grace = cursor_x + sp * 0.35
                        x_lo_m = cursor_x + sp * 0.4 + grace_lead_pad
                        x_hi_m = max(x_lo_m + sp * 1.5, bx1 - right_bar_pad)
                        # Count consecutive grace notes preceding each beat
                        n_ev_m = len(meas.events)
                        g_tot_m: Dict[int, int] = {}
                        g_pos_m: Dict[int, int] = {}
                        gi = 0
                        while gi < n_ev_m:
                            ev_g = meas.events[gi]
                            if isinstance(ev_g, NoteEvent) and ev_g.is_grace:
                                gj = gi
                                while gj < n_ev_m and isinstance(meas.events[gj], NoteEvent) and meas.events[gj].is_grace:
                                    gj += 1
                                for gk in range(gi, gj):
                                    g_tot_m[gk] = gj - gi
                                    g_pos_m[gk] = gk - gi
                                gi = gj
                            else:
                                gi += 1

                        ev_xs = []
                        staff_beat_cache: Dict[int, float] = {}
                        voice_idxs_m: Dict[int, List[int]] = {}
                        # Coherent per-staff beat drift (0.4-1.2 sp on >=25% of multi-staff pages, G2)
                        staff_drift_x = (
                            float(np_rng.uniform(-page_cross_staff_beat_drift_sp, page_cross_staff_beat_drift_sp)) * sp
                            if (s_idx >= 1 and page_cross_staff_beat_drift_sp > 1e-4 and _col_phase_lag_cap_sp <= 1e-4)
                            else 0.0
                        )
                        # Per-column, per-staff AR(1) horizontal phase lag (±1.2 sp) across ALL staves
                        # when column-elastic non-proportional spacing is active (i46-05).
                        if _col_phase_lag_cap_sp > 1e-4:
                            _col_lag_state_sp = 0.0
                            _col_keys_sorted = sorted(
                                {
                                    int(round(ev_k.beat_offset * 96.0))
                                    for ev_k in meas.events
                                    if not (isinstance(ev_k, NoteEvent) and ev_k.is_grace)
                                }
                            )
                            _col_lag_by_k: Dict[int, float] = {}
                            _lag_cap = min(1.2, _col_phase_lag_cap_sp)
                            for _bk_l in _col_keys_sorted:
                                _col_lag_state_sp = float(
                                    np.clip(
                                        0.55 * _col_lag_state_sp + float(np_rng.normal(0.0, 0.50 * _lag_cap)),
                                        -_lag_cap,
                                        _lag_cap,
                                    )
                                )
                                _col_lag_by_k[_bk_l] = _col_lag_state_sp * sp
                        else:
                            _col_lag_by_k = {}
                        for idx_e, ev_e in enumerate(meas.events):
                            base_x = shared_b2x(ev_e.beat_offset)
                            if isinstance(ev_e, NoteEvent) and ev_e.is_grace:
                                gx = max(x_lo_m, base_x) - sp * (1.05 * (g_tot_m.get(idx_e, 1) - g_pos_m.get(idx_e, 0)))
                                ev_xs.append(max(x_lo_grace, min(x_hi_m, gx)))
                            else:
                                v = int(getattr(ev_e, "voice", 1))
                                b_key = int(round(ev_e.beat_offset * 96.0))
                                if b_key in staff_beat_cache:
                                    slop_x = staff_beat_cache[b_key]
                                else:
                                    _col_lag_x = _col_lag_by_k.get(b_key, 0.0)
                                    slop_x = (
                                        float(np.clip(np_rng.normal(0.0, cross_staff_slop_sp * 0.65 * sp), -cross_staff_slop_sp * sp, cross_staff_slop_sp * sp))
                                        if cross_staff_slop_sp > 1e-4
                                        else 0.0
                                    ) + staff_drift_x + _col_lag_x
                                    staff_beat_cache[b_key] = slop_x
                                nudge = getattr(ev_e, "x_nudge_sp", 0.0) * sp
                                cand = float(np.clip(base_x + nudge + slop_x, x_lo_m, x_hi_m))
                                voice_idxs_m.setdefault(v, []).append(idx_e)
                                ev_xs.append(cand)

                        # G2 [P0-Renderer CI]: enforce per-voice min_onset_gap >= 0.90 * sp and strict 0 inversions
                        min_gap_m = 0.90 * sp
                        avail_m = max(1e-3, x_hi_m - x_lo_m)
                        for _v_m, idxs_v in voice_idxs_m.items():
                            if len(idxs_v) < 2:
                                continue
                            eff_gap_m = min_gap_m if (len(idxs_v) - 1) * min_gap_m <= avail_m else (avail_m / float(len(idxs_v) - 1))
                            for ki in range(1, len(idxs_v)):
                                p_i, c_i = idxs_v[ki - 1], idxs_v[ki]
                                if ev_xs[c_i] < ev_xs[p_i] + eff_gap_m:
                                    ev_xs[c_i] = ev_xs[p_i] + eff_gap_m
                            if ev_xs[idxs_v[-1]] > x_hi_m:
                                ov_m = ev_xs[idxs_v[-1]] - x_hi_m
                                for ki in idxs_v:
                                    ev_xs[ki] -= ov_m
                                if ev_xs[idxs_v[0]] < x_lo_m:
                                    for pos_m, ki in enumerate(idxs_v):
                                        ev_xs[ki] = float(x_lo_m + (pos_m / float(len(idxs_v) - 1)) * avail_m)

                        def _staff_b2x(
                            b: float,
                            _sb: Callable[[float], float] = shared_b2x,
                            _xl: float = x_lo_m,
                            _xh: float = x_hi_m,
                        ) -> float:
                            return float(np.clip(_sb(b), _xl, _xh))

                        beat_to_x = _staff_b2x
                    else:
                        ev_xs, beat_to_x = _compute_beat_x_map(
                            layout_quirks, cursor_x + grace_lead_pad, bx1 - right_bar_pad, sp, meas.events, extra_beats, bar_style_here, np_rng
                        )
                    # Round 52: Monotonic, collision-free human micro-timing note-spacing jitter (±0.14*sp)
                    # Breaks rigid pixel-grid rhythm in 512x128 strips while strictly preserving monotonic order
                    # and safe clearance (>= 0.90*sp, G2 [P0]) from neighbors & barlines.
                    if (
                        len(ev_xs) >= 2
                        and not clean_paper
                        and not is_tablet_stylus
                        and not bool(style.get("dense_archival", False))
                        and not bool(style.get("hairline_ink_mode"))
                    ):
                        _mt_seed = (
                            int(seed) * 2654435761
                            ^ (cur_active_sys_idx * 73856093)
                            ^ (m_idx * 19349663)
                            ^ 0x521107
                        ) & 0x7FFFFFFF
                        _mt_rng = np.random.default_rng(_mt_seed)
                        ev_xs = list(ev_xs)
                        _beat_groups_mt: Dict[int, List[int]] = {}
                        for _i_mt, _ev_mt in enumerate(meas.events):
                            if isinstance(_ev_mt, NoteEvent) and _ev_mt.is_grace:
                                continue
                            _bk_mt = int(round(float(getattr(_ev_mt, "beat_offset", 0.0)) * 96.0))
                            _beat_groups_mt.setdefault(_bk_mt, []).append(_i_mt)
                        _sorted_bks_mt = sorted(_beat_groups_mt.keys())
                        if len(_sorted_bks_mt) >= 2:
                            for _pos_mt, _bk_mt in enumerate(_sorted_bks_mt):
                                _idxs_col = _beat_groups_mt[_bk_mt]
                                _col_min_x = min(float(ev_xs[_ic]) for _ic in _idxs_col)
                                _col_max_x = max(float(ev_xs[_ic]) for _ic in _idxs_col)
                                if _pos_mt > 0:
                                    _prev_max = max(
                                        float(ev_xs[_ip]) for _ip in _beat_groups_mt[_sorted_bks_mt[_pos_mt - 1]]
                                    )
                                    _dx_lo = (_prev_max + max(0.90 * sp, 0.35 * (_col_min_x - _prev_max))) - _col_min_x
                                else:
                                    _dx_lo = (float(cursor_x) + 0.35 * sp) - _col_min_x
                                if _pos_mt + 1 < len(_sorted_bks_mt):
                                    _next_min = min(
                                        float(ev_xs[_in]) for _in in _beat_groups_mt[_sorted_bks_mt[_pos_mt + 1]]
                                    )
                                    _dx_hi = (_next_min - max(0.90 * sp, 0.35 * (_next_min - _col_max_x))) - _col_max_x
                                else:
                                    _dx_hi = (float(bx1) - 0.55 * sp) - _col_max_x
                                if _dx_lo < _dx_hi:
                                    _dx_mt = float(np.clip(float(_mt_rng.uniform(-0.14, 0.14)) * sp, _dx_lo, _dx_hi))
                                    for _ic in _idxs_col:
                                        ev_xs[_ic] = float(ev_xs[_ic]) + _dx_mt
                    measure_beat_to_x[m_idx] = beat_to_x

                    # Mid-measure clef / key / time changes
                    for mc in meas.mid_changes:
                        mx = max(cursor_x + sp * 0.4, beat_to_x(mc.beat_offset) - sp * 1.15)
                        my = y_mid(mx)
                        if mc.kind == "clef":
                            if str(mc.value).strip().lower() not in ("none", "clef-none"):
                                _draw_clef_with_octave(
                                    canvas, glyph_variants, str(mc.value), mx, my, sp * 0.80, ink_rgb, style, np_rng
                                )
                        elif mc.kind == "key" and isinstance(mc.value, int) and mc.value != 0:
                            y_lines_mid = [float(y_fn_2(mx, li)) for li in range(-2, 3)]
                            glyph_variants.draw_key_sig(
                                canvas=canvas,
                                x_start=mx,
                                y_lines=y_lines_mid,
                                sp=sp * 0.88,
                                fifths=mc.value,
                                clef_kind=meas.clef,
                                color_rgb=ink_rgb,
                                style=_style_for_keysig(mc.value),
                                rng=np_rng,
                            )
                        elif mc.kind == "time" and isinstance(mc.value, tuple):
                            mc_sym = mc.value[2] if len(mc.value) >= 3 else None
                            _mc_num_only_p = float(np.clip(style.get("timesig_numerator_only_prob", 0.0) or 0.0, 0.0, 0.50))
                            _mc_use_num_only = (
                                mc_sym is None
                                and _mc_num_only_p > 0.0
                                and (int(mc.value[0]), int(mc.value[1])) in ((2, 2), (2, 4), (3, 4), (4, 4))
                                and float(np_rng.random()) < _mc_num_only_p
                            )
                            glyph_variants.draw_time_sig(
                                canvas, mc.value[0], mc.value[1], mx, my, sp * 0.90, ink_rgb, style, np_rng,
                                time_symbol=mc_sym,
                                numerator_only=_mc_use_num_only,
                            )

                    # Pre-group beamed notes per effective beam_group ID (respecting beam_grouping_mode & split prob)
                    beam_grouping_mode = page_beam_grouping_mode
                    eff_beam_groups = plan_measure_beam_groups(meas.events, style, np_rng)
                    beam_group_pos: Dict[int, Tuple[int, int]] = {}
                    _bg_members: Dict[int, List[int]] = {}
                    for ev_i, ev in enumerate(meas.events):
                        eff_bg = eff_beam_groups[ev_i]
                        if isinstance(ev, NoteEvent) and eff_bg is not None:
                            _bg_members.setdefault(eff_bg, []).append(ev_i)
                    for _bg_evs in _bg_members.values():
                        _glen = len(_bg_evs)
                        if _glen >= 2:
                            for _gpos, _ei in enumerate(_bg_evs):
                                beam_group_pos[_ei] = (_gpos, _glen)
                    n_staff_lines_m = max(1, min(8, int(getattr(st_lay, "staff_lines", 5) or 5)))
                    center_step_m = _staff_center_step(n_staff_lines_m)
                    tab_line_offsets = _staff_line_offsets(n_staff_lines_m)
                    is_tab_measure = str(meas.clef or "").upper().startswith("T-")
                    _clef_low_m = str(bar_clef_here or meas.clef or "").strip().lower()
                    _is_percussion_m = _clef_low_m.startswith("percussion") or _clef_low_m.startswith("clef-p")
                    _has_multi_voice_m = (
                        len(getattr(meas, "voices_present", ()) or ()) >= 2
                        or len({int(getattr(_ev_v, "voice", 1) or 1) for _ev_v in meas.events}) >= 2
                    )
                    beam_group_dir: Dict[int, int] = {}
                    for ev_i, ev in enumerate(meas.events):
                        eff_bg = eff_beam_groups[ev_i]
                        if isinstance(ev, NoteEvent) and eff_bg is not None:
                            if beam_group_dir.get(eff_bg, 0) == 0:
                                if ev.stem_dir in (1, -1):
                                    beam_group_dir[eff_bg] = ev.stem_dir
                                else:
                                    beam_group_dir[eff_bg] = 0
                    for bg_id, cur_dir in list(beam_group_dir.items()):
                        if cur_dir in (1, -1):
                            continue
                        if _has_multi_voice_m:
                            voices_in_bg = [
                                int(getattr(ev, "voice", 1) or 1)
                                for ev_i, ev in enumerate(meas.events)
                                if isinstance(ev, NoteEvent) and eff_beam_groups[ev_i] == bg_id
                            ]
                            if voices_in_bg:
                                beam_group_dir[bg_id] = 1 if (voices_in_bg[0] % 2 == 1) else -1
                                continue
                        steps_in_bg = [
                            s
                            for ev_i, ev in enumerate(meas.events)
                            if isinstance(ev, NoteEvent) and eff_beam_groups[ev_i] == bg_id
                            for s in ev.staff_steps
                        ]
                        avg_s = sum(steps_in_bg) / max(1, len(steps_in_bg))
                        beam_group_dir[bg_id] = 1 if n_staff_lines_m == 1 else (-1 if avg_s >= float(center_step_m) else 1)

                    # Correlated 6D biomechanical pen-motor coupling (opt-in / style-driven)
                    motor_offsets_m: Optional[List[Dict[str, float]]] = None
                    if motor_sampler is not None and meas.events:
                        _beam_cnt_map = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}
                        _bar_w_sp_m = max(4.0, (float(bx1) - float(bx0)) / max(sp, 1.0))
                        _n_ng_m = max(1, sum(1 for _ev_c in meas.events if not (isinstance(_ev_c, NoteEvent) and _ev_c.is_grace)))
                        _meas_dens = float(np.clip((_n_ng_m * 2.2) / _bar_w_sp_m, 0.05, 1.0))
                        _ms_contexts: List[Dict[str, Any]] = []
                        for _ev_i_m, _ev_m in enumerate(meas.events):
                            if isinstance(_ev_m, NoteEvent):
                                _eff_bg_m = eff_beam_groups[_ev_i_m]
                                _sdir_m = _resolve_note_stem_dir(
                                    _ev_m,
                                    beam_group_dir=beam_group_dir,
                                    eff_bg=_eff_bg_m,
                                    is_percussion=_is_percussion_m,
                                    has_multi_voice=_has_multi_voice_m,
                                    n_staff_lines=n_staff_lines_m,
                                    center_step=center_step_m,
                                    force_grace_up=True,
                                )
                                _bcnt_m = _beam_cnt_map.get(_ev_m.duration_kind, 0) if (_eff_bg_m is not None or _ev_m.is_grace) else 0
                                _steps_l = _ev_m.staff_steps or [center_step_m]
                                _avg_step_m = sum(_steps_l) / len(_steps_l)
                                _csz_m = max(1, len(_steps_l))
                            else:
                                _sdir_m = 1
                                _bcnt_m = 0
                                _avg_step_m = float(center_step_m)
                                _csz_m = 1
                            _ms_contexts.append(
                                {
                                    "stem_dir": _sdir_m,
                                    "beam_count": _bcnt_m,
                                    "staff_step": _avg_step_m,
                                    "chord_size": _csz_m,
                                    "local_density": _meas_dens,
                                    "scribe_era": motor_era,
                                }
                            )
                        _ms_seed = (
                            int(seed) * 2654435761
                            ^ (cur_active_sys_idx * 73856093)
                            ^ (m_idx * 19349663)
                            ^ (s_idx * 83492791)
                            ^ 0x4D4F5432
                        ) & 0x7FFFFFFF
                        _ms_rng = np.random.default_rng(_ms_seed)
                        motor_offsets_m = motor_sampler.sample_sequence(_ms_contexts, rng=_ms_rng)

                        # Apply correlated note_col_gap_sp micro-modulation & per-voice monotonic clamp
                        if (
                            len(ev_xs) >= 2
                            and clamp_monotonic_fn is not None
                            and not clean_paper
                            and not is_tablet_stylus
                            and not bool(style.get("dense_archival", False))
                            and not bool(style.get("hairline_ink_mode"))
                        ):
                            ev_xs = list(ev_xs)
                            _beat_shifts: Dict[int, List[float]] = {}
                            for _ev_i_m, (_ev_m, _ctx_m, _mo_m) in enumerate(zip(meas.events, _ms_contexts, motor_offsets_m)):
                                if isinstance(_ev_m, NoteEvent) and _ev_m.is_grace:
                                    continue
                                _bk_m = int(round(float(getattr(_ev_m, "beat_offset", 0.0)) * 96.0))
                                _mean_col = motor_sampler.conditional_moments(**_ctx_m)["note_col_gap_sp"][0]
                                _d_col_sp = float(np.clip((_mo_m["note_col_gap_sp"] - _mean_col) * 0.25 * motor_coupling_strength, -0.20, 0.20))
                                _beat_shifts.setdefault(_bk_m, []).append(_d_col_sp * sp)
                            _beat_shift_mean = {bk: float(np.mean(vals)) for bk, vals in _beat_shifts.items()}
                            _voice_ng_idxs: Dict[int, List[int]] = {}
                            for _ev_i_m, _ev_m in enumerate(meas.events):
                                if isinstance(_ev_m, NoteEvent) and _ev_m.is_grace:
                                    continue
                                _bk_m = int(round(float(getattr(_ev_m, "beat_offset", 0.0)) * 96.0))
                                ev_xs[_ev_i_m] = float(ev_xs[_ev_i_m]) + _beat_shift_mean.get(_bk_m, 0.0)
                                _v_m = int(getattr(_ev_m, "voice", 1))
                                _voice_ng_idxs.setdefault(_v_m, []).append(_ev_i_m)
                            _x_lo_bar = float(cursor_x) + 0.35 * sp
                            _x_hi_bar = float(bx1) - 0.55 * sp
                            for _idxs_v in _voice_ng_idxs.values():
                                if len(_idxs_v) < 2:
                                    continue
                                _lo_v = min(_x_lo_bar, float(ev_xs[_idxs_v[0]]))
                                _hi_v = max(_x_hi_bar, float(ev_xs[_idxs_v[-1]]))
                                if (_hi_v - _lo_v) * 0.96 >= (len(_idxs_v) - 1) * 0.90 * sp:
                                    _clamped_v = clamp_monotonic_fn(
                                        [float(ev_xs[i]) for i in _idxs_v],
                                        bar_x0=_lo_v,
                                        bar_x1=_hi_v,
                                        sp=sp,
                                        min_gap_sp=0.90,
                                    )
                                    for _pos_v, _i_v in enumerate(_idxs_v):
                                        ev_xs[_i_v] = _clamped_v[_pos_v]

                    # Cross-voice unison & 2nd onset collision resolution (single-voice measures bit-identical)
                    if meas.events and ev_xs:
                        _cv_x_lo = float(cursor_x) + sp * 0.4 + float(grace_lead_pad)
                        _cv_x_hi = max(_cv_x_lo + sp * 1.5, float(bx1) - float(right_bar_pad))
                        ev_xs = _resolve_cross_voice_collisions(
                            meas.events,
                            ev_xs,
                            sp=sp,
                            seed=seed,
                            sys_idx=cur_active_sys_idx,
                            m_idx=m_idx,
                            s_idx=s_idx,
                            x_lo=_cv_x_lo,
                            x_hi=_cv_x_hi,
                        )

                    # Record rendered G2 spatial metrics (per-voice consecutive non-grace onset gaps & dx/dt)
                    _spatial_bar_ws.append(max(1.0, float(bx1 - bx0)))
                    _last_v_x: Dict[int, Tuple[float, float]] = {}
                    for _ev_sp, _ex_sp in zip(meas.events, ev_xs):
                        if isinstance(_ev_sp, NoteEvent) and _ev_sp.is_grace:
                            continue
                        _v_sp = int(getattr(_ev_sp, "voice", 1))
                        _bt_sp = float(getattr(_ev_sp, "beat_offset", 0.0))
                        if _v_sp in _last_v_x:
                            _px_sp, _pb_sp = _last_v_x[_v_sp]
                            _dx_sp = (float(_ex_sp) - _px_sp) / max(sp, 1e-3)
                            _dt_sp = _bt_sp - _pb_sp
                            if _dt_sp > 1e-6:
                                if _dx_sp < 0.0:
                                    _spatial_inversions += 1
                                _spatial_gaps_sp.append(_dx_sp)
                                _spatial_dx_dt.append((_dx_sp, _dt_sp))
                        _last_v_x[_v_sp] = (float(_ex_sp), _bt_sp)

                    beam_groups: Dict[int, List[Tuple[float, float, float, int, str, float]]] = {}
                    beam_group_motor_gaps: Dict[int, List[float]] = {}
                    beam_group_rests: Dict[int, List[Tuple[float, float, str]]] = {}
                    tuplet_groups: Dict[int, List[Tuple[float, float, float, int, int, Optional[int], bool]]] = {}
                    prev_note_by_voice: Dict[int, Dict[str, Any]] = {}
                    open_hopo: Dict[int, Tuple[float, float, str]] = {}
                    n_meas_in_sys = max(1, sys_lay.measure_end - sys_lay.measure_start)
                    pitch_slop = page_pitch_slop
                    chord_stag = page_chord_stag
                    acc_off_sp = page_acc_off_sp
                    acc_jit_sp = page_acc_jit_sp
                    lig_prob = page_lig_prob
                    center_p = page_center_p
                    wrong_p = page_wrong_p

                    # Round 47: smooth continuous x-along-system ink-darkness & nib-pressure wave
                    # (replaces R46 abrupt per-measure barline step; 0.0 on tablet/clean/dense/hairline; zero sepia bleed)
                    _enable_x_wave = (
                        not clean_paper
                        and not is_tablet_stylus
                        and not bool(style.get("dense_archival", False))
                        and not bool(style.get("hairline_ink_mode"))
                    )
                    if _enable_x_wave:
                        _sw_seed = (
                            int(seed) * 2654435761
                            ^ (cur_active_sys_idx * 73856093)
                            ^ 0x475A1E
                        ) & 0x7FFFFFFF
                        _sw_rng = np.random.default_rng(_sw_seed)
                        _sw_f1 = float(_sw_rng.uniform(0.65, 1.35))
                        _sw_p1 = float(_sw_rng.uniform(0.0, 2.0 * math.pi))
                        _sw_f2 = float(_sw_rng.uniform(1.80, 3.10))
                        _sw_p2 = float(_sw_rng.uniform(0.0, 2.0 * math.pi))
                        _sw_sys = math.sin(cur_active_sys_idx * 1.35 + (int(seed) % 17) * 0.41)
                    _st_x_span = max(1.0, float(st_lay.x_right) - float(st_lay.x_left))

                    def _eval_x_wave(x_pos: float) -> Tuple[Tuple[float, float, float], float]:
                        if not _enable_x_wave:
                            return ink_rgb, 1.0
                        _ux = float(np.clip((x_pos - float(st_lay.x_left)) / _st_x_span, 0.0, 1.0))
                        _dr = float(np.clip(
                            0.13 * math.sin(2.0 * math.pi * _ux * _sw_f1 + _sw_p1)
                            + 0.08 * math.cos(2.0 * math.pi * _ux * _sw_f2 + _sw_p2)
                            + 0.08 * _sw_sys,
                            -0.22,
                            0.22,
                        ))
                        _pr = float(np.clip(1.0 + _dr * 0.78, 0.84, 1.18))
                        _ia = float(np.clip(_dr * 0.76, -0.17, 0.17))
                        if _ia < 0.0:
                            _td = abs(_ia)
                            _c = tuple(
                                float(np.clip((1.0 - _td) * float(ink_rgb[k]) + _td * float(paper_rgb[k]), 0.0, 1.0))
                                for k in range(3)
                            )
                        else:
                            _tw = 1.0 - _ia * 0.85
                            _c = tuple(float(np.clip(float(ink_rgb[k]) * _tw, 0.0, 1.0)) for k in range(3))
                        return _c, _pr

                    meas_ink_rgb, meas_pressure = _eval_x_wave(0.5 * (bx0 + bx1))

                    # Wave C: Merged / continuous multi-note ledger lines for consecutive close out-of-staff notes
                    merged_ledger_skip: set[Tuple[int, int]] = set()
                    _ledger_merge_prob = float(np.clip(style.get("ledger_merge_prob", 0.0) or 0.0, 0.0, 1.0))
                    if _ledger_merge_prob > 0.0 and not is_tab_measure and len(meas.events) >= 2:
                        _ev_ledger_sets: List[set[int]] = []
                        _all_ls: set[int] = set()
                        for _ei_l, _ev_l in enumerate(meas.events):
                            _s_set: set[int] = set()
                            if (
                                isinstance(_ev_l, NoteEvent)
                                and not _ev_l.is_grace
                                and _ev_l.staff_steps
                                and not (n_staff_lines_m == 6 and any(f is not None for f in (getattr(_ev_l, "frets", ()) or ())))
                            ):
                                _min_sl = min(_ev_l.staff_steps)
                                _max_sl = max(_ev_l.staff_steps)
                                if _min_sl <= -2:
                                    _s_set.update(range(-2, _min_sl - 1, -2))
                                if _max_sl >= 10:
                                    _s_set.update(range(10, _max_sl + 1, 2))
                            _ev_ledger_sets.append(_s_set)
                            _all_ls.update(_s_set)

                        _ledger_w_scale = float(np.clip(style.get("ledger_weight_scale", 1.0) or 1.0, 0.45, 2.60))
                        _merged_lw = max(0.60, sp * 0.095 * float(style.get("stroke_scale", 1.0)) * _ledger_w_scale)

                        def _flush_merged_ledger_run(run_idxs: List[int], ls_step: int) -> None:
                            if len(run_idxs) < 2 or float(np_rng.random()) >= _ledger_merge_prob:
                                return
                            for _ri in run_idxs:
                                merged_ledger_skip.add((_ri, ls_step))
                            _xa = float(ev_xs[run_idxs[0]]) - sp * 0.92
                            _xb = float(ev_xs[run_idxs[-1]]) + sp * 0.92
                            _xm = 0.5 * (_xa + _xb)
                            _ya = float(y_mid(_xa)) - (ls_step - center_step_m) * (sp * 0.5)
                            _ym = float(y_mid(_xm)) - (ls_step - center_step_m) * (sp * 0.5)
                            _yb = float(y_mid(_xb)) - (ls_step - center_step_m) * (sp * 0.5)
                            _pts_ml = np.array(
                                [
                                    [_xa, _ya + float(np_rng.uniform(-0.35, 0.35))],
                                    [_xm, _ym + float(np_rng.uniform(-0.45, 0.45))],
                                    [_xb, _yb + float(np_rng.uniform(-0.35, 0.35))],
                                ],
                                dtype=np.float64,
                            )
                            stroke_engine.draw_calligraphic_polyline(
                                canvas=canvas,
                                pts=_pts_ml,
                                color_rgb=ink_rgb,
                                base_width=_merged_lw,
                                style=style,
                                kind="ledger",
                            )

                        for _ls in sorted(_all_ls):
                            _run: List[int] = []
                            for _ei_l in range(len(meas.events)):
                                if _ls in _ev_ledger_sets[_ei_l]:
                                    if _run and (ev_xs[_ei_l] - ev_xs[_run[-1]]) <= sp * 2.4:
                                        _run.append(_ei_l)
                                    else:
                                        _flush_merged_ledger_run(_run, _ls)
                                        _run = [_ei_l]
                                else:
                                    _flush_merged_ledger_run(_run, _ls)
                                    _run = []
                            _flush_merged_ledger_run(_run, _ls)

                    for ev_idx, (ev, ex) in enumerate(zip(meas.events, ev_xs)):
                        motor_ev = motor_offsets_m[ev_idx] if (motor_offsets_m is not None and ev_idx < len(motor_offsets_m)) else None
                        yc = y_mid(ex)
                        ev_ink_rgb, ev_pressure = _eval_x_wave(ex)

                        if isinstance(ev, RestEvent):
                            if getattr(ev, "hidden", False) or (is_staff_hidden_m and ev.is_measure_rest):
                                continue
                            # Shift rests slightly up/down in polyphonic measures;
                            # whole rest hangs cleanly from line 4 (yc - sp) in single-voice measures.
                            rest_sp = sp * (0.70 if getattr(ev, "is_cue", False) else 1.0)
                            ry = yc
                            if len(meas.voices_present) >= 2:
                                ry += -sp * 1.1 if (ev.voice % 2 == 1) else sp * 1.1
                            elif str(ev.duration_kind).strip().lower() in ("whole", "1", "semibreve"):
                                if n_staff_lines_m in (1, 3):
                                    ry = yc
                                elif n_staff_lines_m in (2, 4):
                                    ry -= 0.5 * sp
                                else:
                                    ry -= sp
                            elif str(ev.duration_kind).strip().lower() in ("breve", "double-whole", "double_whole"):
                                ry -= 0.5 * sp
                            rest_style_ev = style
                            if abs(ev_pressure - 1.0) > 1e-4:
                                rest_style_ev = dict(style)
                                rest_style_ev["stroke_scale"] = float(style.get("stroke_scale", 1.0)) * ev_pressure
                            _is_full_tacet_whole = (
                                len(meas.events) == 1
                                and len(meas.voices_present) <= 1
                                and str(ev.duration_kind).strip().lower() in ("whole", "1", "semibreve")
                                and ev.dots == 0
                                and not getattr(ev, "is_cue", False)
                            )
                            _wavy_tacet_p = float(np.clip(style.get("wavy_tacet_prob", 0.0) or 0.0, 0.0, 1.0))
                            _wx0 = max(cursor_x + sp * 0.45, bx0 + sp * 0.55)
                            _wx1 = bx1 - max(right_bar_pad, sp * 0.55)
                            if (
                                _is_full_tacet_whole
                                and _wavy_tacet_p > 0.0
                                and (_wx1 - _wx0) >= sp * 1.4
                                and float(np_rng.random()) < _wavy_tacet_p
                            ):
                                glyph_variants.draw_wavy_tacet_line(
                                    canvas=canvas,
                                    x0=_wx0,
                                    x1=_wx1,
                                    y_mid_fn=y_mid,
                                    sp=rest_sp,
                                    color_rgb=ev_ink_rgb,
                                    style=rest_style_ev,
                                    rng=np_rng,
                                )
                                layer3_counts["wavy_tacet_bars"] += 1
                            else:
                                glyph_variants.draw_rest(
                                    canvas=canvas,
                                    rest_type=ev.duration_kind,
                                    cx=ex,
                                    cy=ry,
                                    sp=rest_sp,
                                    color_rgb=ev_ink_rgb,
                                    style=rest_style_ev,
                                    rng=np_rng,
                                )
                            if ev.dots > 0:
                                for d_i in range(ev.dots):
                                    expressive_glyphs.draw_augmentation_dot_variant(
                                        canvas,
                                        ex + rest_sp * (0.85 + d_i * 0.42),
                                        ry - rest_sp * 0.35,
                                        rest_sp,
                                        ev_ink_rgb,
                                        rest_style_ev,
                                        np_rng,
                                    )
                            rest_top_y = ry - rest_sp * 1.1
                            rest_bot_y = ry + rest_sp * 1.1
                            for art in ev.articulations:
                                if art == "fermata":
                                    _fb_p = float(np.clip(style.get("fermata_below_prob", 0.0) or 0.0, 0.0, 1.0))
                                    _is_lo_rest = (getattr(ev, "voice", 1) >= 2) or str(meas.clef).upper().startswith("F")
                                    _eff_fb_rest = _fb_p if (_is_lo_rest or _fb_p >= 0.999) else (_fb_p * 0.25)
                                    if _eff_fb_rest > 0.0 and float(np_rng.random()) < _eff_fb_rest:
                                        _draw_articulation(
                                            canvas, stroke_engine, "fermata", ex, yc + sp * 2.8, False, sp, ink_rgb, style, np_rng
                                        )
                                        rest_bot_y = max(rest_bot_y, yc + sp * 3.5)
                                    else:
                                        _draw_articulation(
                                            canvas, stroke_engine, "fermata", ex, yc - sp * 2.8, True, sp, ink_rgb, style, np_rng
                                        )
                                        rest_top_y = min(rest_top_y, yc - sp * 3.5)
                            skyline.reserve(ex - sp * 0.55, ex + sp * 0.55, rest_top_y, rest_bot_y)
                            staff_lowest_music_y = max(staff_lowest_music_y, rest_bot_y)
                            if ev.tuplet_id is not None and ev.tuplet_actual:
                                tuplet_groups.setdefault(ev.tuplet_id, []).append(
                                    (ex, yc - sp * 2.4, yc + sp * 2.4, ev.tuplet_actual, 1 if ev.voice % 2 == 1 else -1, getattr(ev, "tuplet_normal", None), False)
                                )
                            # Wave C: Track interior 8th/16th rests bridged by a beam group for optional stemlets
                            if ev.duration_kind in ("eighth", "16th"):
                                _prev_bg: Optional[int] = None
                                for _pi in range(ev_idx - 1, -1, -1):
                                    if getattr(meas.events[_pi], "voice", 1) == ev.voice:
                                        _prev_bg = eff_beam_groups[_pi]
                                        break
                                if _prev_bg is not None:
                                    for _qi in range(ev_idx + 1, len(meas.events)):
                                        if getattr(meas.events[_qi], "voice", 1) == ev.voice:
                                            if eff_beam_groups[_qi] == _prev_bg:
                                                beam_group_rests.setdefault(_prev_bg, []).append((ex, ry, ev.duration_kind))
                                            break
                            continue

                        # NoteEvent / Chord / Grace Note / TAB Event
                        ev_frets = getattr(ev, "frets", ()) or ()
                        ev_strings = getattr(ev, "strings", ()) or ()
                        has_tab_frets = any(f is not None for f in ev_frets)
                        is_tab_ev = is_tab_measure or (n_staff_lines_m >= 6 and has_tab_frets)
                        if not ev.staff_steps and not has_tab_frets:
                            continue
                        eff_sp = sp * (0.64 if ev.is_grace else (0.70 if getattr(ev, "is_cue", False) else 1.0))
                        if not is_tab_ev:
                            _ev_skip_ls = {ls for (ei_m, ls) in merged_ledger_skip if ei_m == ev_idx} if merged_ledger_skip else None
                            _draw_ledger_lines(
                                canvas, stroke_engine, ex, yc, sp, ev.staff_steps, ink_rgb, style, np_rng,
                                glyph_mod=glyph_variants, skip_ledger_steps=_ev_skip_ls,
                                n_staff_lines=n_staff_lines_m,
                            )

                        eff_bg = eff_beam_groups[ev_idx]
                        stem_dir = _resolve_note_stem_dir(
                            ev,
                            beam_group_dir=beam_group_dir,
                            eff_bg=eff_bg,
                            is_percussion=_is_percussion_m,
                            has_multi_voice=_has_multi_voice_m,
                            n_staff_lines=n_staff_lines_m,
                            center_step=center_step_m,
                            force_grace_up=True,
                        )

                        u_in_bar = float(np.clip((ex - bx0) / max(1.0, bx1 - bx0), 0.0, 1.0))
                        ev_style = _modulate_event_style(
                            style,
                            ev.beat_offset,
                            rel_m,
                            n_meas_in_sys,
                            u_in_bar,
                            db=page_db_boost,
                            pa=page_phrase_arc,
                            base_stroke_scale=stroke_scale,
                            base_fill_density=page_base_fill,
                            base_opacity=page_base_op,
                            scratch=ev_style_scratch,
                        )

                        ys_note: List[float] = []
                        xs_note: List[float] = []
                        step_to_y: Dict[int, float] = {}
                        n_heads = len(ev.staff_steps)
                        sorted_steps = sorted(ev.staff_steps) if n_heads >= 2 else ev.staff_steps
                        min_step_gap = (
                            min(abs(b - a) for a, b in zip(sorted_steps, sorted_steps[1:]))
                            if n_heads >= 2
                            else 99
                        )
                        is_thick_preset = (
                            stroke_scale >= 1.05
                            or float(ev_style.get("notehead_scale", 1.0)) >= 1.02
                            or float(ev_style.get("notehead_fill_density", 1.0)) >= 1.05
                            or "fineliner" in display_style_name.lower()
                            or "rehearsal" in display_style_name.lower()
                            or "marker" in display_style_name.lower()
                        )
                        is_dense_chord = n_heads >= 2 and (min_step_gap <= 2 or n_heads >= 3 or is_thick_preset)
                        if is_dense_chord:
                            chord_style = dict(ev_style)
                            chord_scale_mult = 0.88 if (min_step_gap <= 1 or (n_heads >= 3 and is_thick_preset)) else 0.91
                            chord_style["notehead_scale"] = float(ev_style.get("notehead_scale", 1.0)) * chord_scale_mult
                            chord_style["notehead_fill_density"] = min(float(ev_style.get("notehead_fill_density", 1.0)), 1.02)
                            chord_style["ink_feather"] = min(float(ev_style.get("ink_feather", 0.0)), 0.10)
                            chord_style["_in_dense_chord"] = True
                        else:
                            chord_style = dict(ev_style)
                        # Round 39 (Wave 1 glyph_self_sim): local horizontal inter-onset spacing (dx_sp)
                        # for context-coupled writing speed (dense fast runs vs isolated slow notes)
                        _dx_l = (ex - ev_xs[ev_idx - 1]) if ev_idx > 0 else 999.0
                        _dx_r = (ev_xs[ev_idx + 1] - ex) if (ev_idx + 1) < len(ev_xs) else 999.0
                        chord_style["_local_dx_sp"] = min(_dx_l, _dx_r) / max(sp, 1.0)
                        if abs(ev_pressure - 1.0) > 1e-4:
                            chord_style["stroke_scale"] = float(chord_style.get("stroke_scale", 1.0)) * ev_pressure
                        if ev_idx in beam_group_pos:
                            _bp_i, _bp_n = beam_group_pos[ev_idx]
                            chord_style["_beam_pos_u"] = float(_bp_i) / float(max(1, _bp_n - 1))
                            chord_style["_beam_grp_len"] = int(_bp_n)
                        chord_style["_meas_pos_u"] = float(ev_idx) / float(max(1, len(meas.events) - 1))
                        chord_style["_chord_n_heads"] = int(n_heads)
                        chord_style["_page_sys_frac"] = (
                            float(cur_active_sys_idx) / float(max(1, n_active_systems - 1))
                            if n_active_systems > 1
                            else 0.0
                        )

                        # Ensure adjacent seconds in a chord always get crisp horizontal separation
                        # even when head_x_nudges_sp was not pre-populated by the parser.
                        auto_second_nudges: Dict[int, float] = {}
                        if n_heads >= 2 and min_step_gap == 1:
                            has_parser_nudges = any(abs(v) > 1e-3 for v in ev.head_x_nudges_sp)
                            if not has_parser_nudges:
                                order_idx = sorted(range(n_heads), key=lambda i: ev.staff_steps[i])
                                last_nudged = False
                                for k_ord in range(1, len(order_idx)):
                                    i_prev = order_idx[k_ord - 1]
                                    i_cur = order_idx[k_ord]
                                    if abs(ev.staff_steps[i_cur] - ev.staff_steps[i_prev]) == 1 and not last_nudged:
                                        auto_second_nudges[i_cur] = 1.08 if stem_dir == 1 else -1.08
                                        last_nudged = True
                                    else:
                                        last_nudged = False

                        roll_lean = float(np_rng.normal(0.0, chord_stag * 0.45)) if (chord_stag > 0.0 and n_heads >= 2) else 0.0
                        if motor_ev is not None and n_heads >= 2:
                            roll_lean = (1.0 - motor_coupling_strength) * roll_lean + motor_coupling_strength * float(motor_ev["chord_tilt_sp"])
                        if motor_physics_active:
                            ev_style["_motor_sys_idx"] = int(cur_active_sys_idx)
                            ev_style["_motor_ev_idx"] = int(m_idx * 1000 + ev_idx)
                            chord_style["_motor_sys_idx"] = int(cur_active_sys_idx)
                            chord_style["_motor_ev_idx"] = int(m_idx * 1000 + ev_idx)
                        # Pre-decide fused "9"/"d" cursive notehead+stem loop BEFORE L7360
                        # strictly from an independent child RNG (never touching np_rng!).
                        use_fused_loop = False
                        pre_stem_side_decided = False
                        pre_is_wrong_side = False
                        pre_is_center_stem = False
                        pre_ss_override: Optional[bool] = None
                        cursive_rng: Optional[np.random.Generator] = None
                        if (
                            motor_physics_active
                            and motor_physics_mode in ("cursive_loop", "full_kinematics")
                            and n_heads == 1
                            and eff_bg is None
                            and not ev.is_grace
                            and not getattr(ev, "is_cue", False)
                            and not getattr(ev, "xstaff_beam_id", None)
                            and not is_tab_ev
                            and str(ev.duration_kind).strip().lower() not in (
                                "whole", "half", "breve", "minim", "2", "semibreve", "1", "double-whole", "double_whole"
                            )
                            and (stem_dir in (-1, 1))
                            and (ev.stem_dir != 0)
                            and len(meas.voices_present) <= 1
                            and not style.get("notehead_shape")
                        ):
                            _nh_shape0 = (
                                ev.noteheads[0]
                                if len(getattr(ev, "noteheads", ())) > 0
                                else None
                            )
                            _nh_shape_norm = str(_nh_shape0 or "").strip().lower()
                            _has_tremolo_ev = any(
                                (str(a) == "tremolo" or str(a).startswith(("tremolo-", "tremolo_")))
                                for a in (ev.articulations or ())
                            )
                            if _nh_shape_norm in ("", "normal") and not _has_tremolo_ev:
                                from .motor_kinematics import make_motor_rng as _make_m_rng
                                from .scorestroke_vectors import load_scorestroke_bank as _load_ss_b, resolve_scorestroke_blend as _res_ss_b

                                cursive_rng = _make_m_rng(seed, cur_active_sys_idx, m_idx * 1000 + ev_idx, "cursive_loop")
                                pre_is_wrong_side = bool(wrong_p > 0.0 and float(cursive_rng.random()) < wrong_p)
                                pre_is_center_stem = bool(
                                    (not pre_is_wrong_side) and center_p > 0.0 and float(cursive_rng.random()) < center_p
                                )
                                pre_stem_side_decided = True
                                _ss_bl = _res_ss_b(chord_style)
                                _ss_ok = False
                                if _ss_bl > 0.0:
                                    _ss_bk = _load_ss_b()
                                    _ss_ok = bool(_ss_bk.available and float(cursive_rng.random()) < _ss_bl)
                                pre_ss_override = _ss_ok
                                _fused_p = float(np.clip(style.get("motor_cursive_loop_prob", 0.65), 0.0, 1.0))
                                if (
                                    not pre_is_wrong_side
                                    and not pre_is_center_stem
                                    and not _ss_ok
                                    and float(cursive_rng.random()) < _fused_p
                                ):
                                    use_fused_loop = True
                        ev_bends = getattr(ev, "bends", ()) or ()
                        step_acc_iter = (
                            list(zip(ev.staff_steps, ev.accidentals))
                            if ev.staff_steps
                            else [(4, None) for _ in range(len(ev_frets))]
                        )
                        pending_accs: List[Tuple[int, float, str, bool]] = []
                        for h_i, (st_step, acc_kind) in enumerate(step_acc_iter):
                            fret_val = ev_frets[h_i] if h_i < len(ev_frets) else None
                            str_val = ev_strings[h_i] if h_i < len(ev_strings) else None
                            if is_tab_ev and fret_val is not None:
                                if str_val is not None and 1 <= int(str_val) <= n_staff_lines_m:
                                    ny = float(y_fn_2(ex, tab_line_offsets[int(str_val) - 1]))
                                else:
                                    ny = yc - (st_step - center_step_m) * (sp * 0.5)
                                hx = ex
                                ys_note.append(ny)
                                xs_note.append(hx)
                                step_to_y[st_step] = ny
                                glyph_variants.draw_fret_number(
                                    canvas=canvas,
                                    fret=int(fret_val),
                                    cx=hx,
                                    cy=ny,
                                    sp=eff_sp,
                                    color_rgb=ink_rgb,
                                    paper_rgb=paper_rgb,
                                    style=ev_style,
                                    rng=np_rng,
                                )
                                bend_info = ev_bends[h_i] if h_i < len(ev_bends) else None
                                if bend_info is not None:
                                    b_alter, b_pre, b_rel = bend_info
                                    glyph_variants.draw_bend_arrow(
                                        canvas=canvas,
                                        x=hx + eff_sp * 0.45,
                                        y=ny,
                                        alter=float(b_alter),
                                        pre_bend=bool(b_pre),
                                        release=bool(b_rel),
                                        sp=eff_sp,
                                        color_rgb=ink_rgb,
                                        style=ev_style,
                                        rng=np_rng,
                                    )
                                continue

                            # Hard-clamp renderer pitch-slop to ±0.145*sp (+ ±0.025*sp in draw_notehead => <= ±0.17*sp total!)
                            if motor_ev is not None and not (raw_style.get("pitch_y_slop_sp") == 0.0):
                                base_slop_sp = float(motor_ev["pitch_y_slop_sp"]) * motor_coupling_strength
                                head_res_sp = float(np_rng.normal(0.0, pitch_slop * 0.35)) if (pitch_slop > 0.0 and n_heads >= 2) else 0.0
                                y_slop = float(np.clip((base_slop_sp + head_res_sp) * sp, -0.145 * sp, 0.145 * sp))
                            else:
                                y_slop = float(np.clip(np_rng.normal(0.0, pitch_slop * sp), -0.145 * sp, 0.145 * sp)) if pitch_slop > 0.0 else 0.0
                            ny = yc - (st_step - center_step_m) * (sp * 0.5) + y_slop
                            ys_note.append(ny)
                            step_to_y[st_step] = ny
                            hx_off = (
                                ev.head_x_nudges_sp[h_i] * sp
                                if h_i < len(ev.head_x_nudges_sp)
                                else 0.0
                            )
                            if abs(hx_off) < 1e-3 and h_i in auto_second_nudges:
                                hx_off = auto_second_nudges[h_i] * eff_sp
                            elif abs(hx_off) > 1e-3 and min_step_gap == 1:
                                # Preserve crisp seconds offset (>= 1.02 * eff_sp)
                                hx_off = math.copysign(max(abs(hx_off), 1.02 * eff_sp), hx_off)
                            c_off = 0.0
                            if chord_stag > 0.0 and n_heads >= 2 and abs(hx_off) < 1e-3:
                                rank = (h_i - 0.5 * (n_heads - 1))
                                stag_cap = 0.22 if min_step_gap <= 2 else 0.32
                                c_off = float(np.clip(rank * roll_lean + np_rng.normal(0.0, chord_stag * 0.45), -stag_cap, stag_cap)) * sp
                            hx = ex + hx_off + c_off
                            xs_note.append(hx)

                            if acc_kind:
                                is_court = (
                                    ev.courtesy_accidentals[h_i]
                                    if h_i < len(ev.courtesy_accidentals)
                                    else False
                                )
                                pending_accs.append((st_step, ny, acc_kind, is_court))

                            nh_shape = (
                                ev.noteheads[h_i]
                                if h_i < len(getattr(ev, "noteheads", ()))
                                else None
                            )
                            if not use_fused_loop:
                                glyph_variants.draw_notehead(
                                    canvas=canvas,
                                    duration_kind=ev.duration_kind,
                                    cx=hx,
                                    cy=ny,
                                    sp=eff_sp,
                                    color_rgb=ev_ink_rgb,
                                    style=chord_style,
                                    rng=np_rng,
                                    notehead_shape=nh_shape,
                                    scorestroke_override=pre_ss_override,
                                )

                            bend_info = ev_bends[h_i] if h_i < len(ev_bends) else None
                            if bend_info is not None:
                                b_alter, b_pre, b_rel = bend_info
                                glyph_variants.draw_bend_arrow(
                                    canvas=canvas,
                                    x=hx + eff_sp * 0.55,
                                    y=ny,
                                    alter=float(b_alter),
                                    pre_bend=bool(b_pre),
                                    release=bool(b_rel),
                                    sp=eff_sp,
                                    color_rgb=ink_rgb,
                                    style=ev_style,
                                    rng=np_rng,
                                )

                            if ev.dots > 0 and not ev.is_grace:
                                dot_y = ny - (eff_sp * 0.28 if st_step % 2 == 0 else 0.0)
                                dot_base_x = max(ex, hx) + eff_sp * 0.95
                                dot_style_ev = ev_style
                                if abs(ev_pressure - 1.0) > 1e-4:
                                    dot_style_ev = dict(ev_style)
                                    dot_style_ev["stroke_scale"] = float(ev_style.get("stroke_scale", 1.0)) * ev_pressure
                                for d_i in range(ev.dots):
                                    dx = dot_base_x + d_i * eff_sp * 0.45
                                    expressive_glyphs.draw_augmentation_dot_variant(
                                        canvas=canvas,
                                        cx=dx,
                                        cy=dot_y,
                                        sp=eff_sp,
                                        color_rgb=ev_ink_rgb,
                                        style=dot_style_ev,
                                        rng=np_rng,
                                    )

                        if pending_accs:
                            acc_anchor_x = min(xs_note) if xs_note else ex
                            ev_acc_off_sp = (
                                float(np.clip((1.0 - 0.65 * motor_coupling_strength) * acc_off_sp + (0.65 * motor_coupling_strength) * float(motor_ev["accidental_x_offset_sp"]), 0.92, 1.85))
                                if motor_ev is not None
                                else acc_off_sp
                            )
                            acc_xs = _compute_staggered_accidental_xs(
                                ys=[item[1] for item in pending_accs],
                                anchor_x=acc_anchor_x,
                                eff_sp=eff_sp,
                                base_offset_sp=ev_acc_off_sp,
                                courtesies=[item[3] for item in pending_accs],
                                accs=[item[2] for item in pending_accs],
                            )
                            acc_style_ev = ev_style
                            if abs(ev_pressure - 1.0) > 1e-4:
                                acc_style_ev = dict(ev_style)
                                acc_style_ev["stroke_scale"] = float(ev_style.get("stroke_scale", 1.0)) * ev_pressure
                            for (_st_step, acc_ny, acc_kind, is_court), acc_cx in zip(pending_accs, acc_xs):
                                ax_j = float(np.clip(np_rng.normal(0.0, acc_jit_sp), -0.36, 0.36)) * eff_sp if acc_jit_sp > 0.0 else 0.0
                                ay_j = float(np.clip(np_rng.normal(0.0, acc_jit_sp * 0.42), -0.14, 0.14)) * eff_sp if acc_jit_sp > 0.0 else 0.0
                                if _draw_double_or_courtesy_accidental(
                                    canvas=canvas,
                                    stroke_mod=stroke_engine,
                                    glyph_mod=glyph_variants,
                                    acc=acc_kind,
                                    cx=acc_cx + ax_j,
                                    cy=acc_ny + ay_j,
                                    sp=eff_sp,
                                    ink_rgb=ev_ink_rgb,
                                    style=acc_style_ev,
                                    np_rng=np_rng,
                                    courtesy=is_court,
                                ):
                                    layer3_counts["courtesy_accidental_brackets"] += 1

                        # Hammer-on / Pull-off (HOPO) arcs
                        if ys_note:
                            hopo_y = min(ys_note) - eff_sp * 0.45
                            for h_num in getattr(ev, "hopo_stops", ()) or ():
                                if h_num in open_hopo:
                                    hx0, hy0, hkind = open_hopo.pop(h_num)
                                    glyph_variants.draw_hopo_arc(
                                        canvas=canvas,
                                        x0=hx0,
                                        y0=hy0,
                                        x1=ex,
                                        y1=hopo_y,
                                        kind=hkind,
                                        above=True,
                                        sp=eff_sp,
                                        color_rgb=ink_rgb,
                                        style=ev_style,
                                        rng=np_rng,
                                    )
                            for h_num, h_kind in getattr(ev, "hopo_starts", ()) or ():
                                open_hopo[int(h_num)] = (ex, hopo_y, str(h_kind))

                        # Chord roll drag ligature inside multi-note chords
                        if lig_prob > 0.0 and len(ys_note) >= 2 and float(np_rng.random()) < lig_prob * 0.55:
                            for ci in range(len(ys_note) - 1):
                                glyph_variants.draw_cursive_ligature(
                                    canvas, "chord_roll_drag",
                                    (xs_note[ci], ys_note[ci]), (xs_note[ci + 1], ys_note[ci + 1]),
                                    sp, ink_rgb, ev_style, np_rng, stem_dir=stem_dir,
                                )

                        # Stem & Flag (skipped on TAB fret-number staves)
                        tip_y = min(ys_note) if stem_dir == 1 else max(ys_note)
                        stem_x = ex + (eff_sp * 0.52 if stem_dir == 1 else -eff_sp * 0.52)
                        tip_x = stem_x
                        far_y = max(ys_note) if stem_dir == 1 else min(ys_note)
                        n_flags_ev = 0
                        if ev.duration_kind not in ("whole", "breve") and not is_tab_ev and ev.stem_dir != 0:
                            anchor_y = min(ys_note) if stem_dir == 1 else max(ys_note)
                            far_y = max(ys_note) if stem_dir == 1 else min(ys_note)
                            stem_len_mult = glyph_variants.get_stem_length_multiplier(ev_style)
                            extra_flag_len = (0.75 * eff_sp if ev.duration_kind == "64th" else (1.35 * eff_sp if ev.duration_kind == "128th" else 0.0))
                            base_stem_sp = (
                                ((1.0 - motor_coupling_strength) * 3.3 + motor_coupling_strength * float(motor_ev["stem_len_sp"]))
                                if motor_ev is not None
                                else 3.3
                            )
                            stem_len = max(base_stem_sp * eff_sp * stem_len_mult + extra_flag_len, abs(far_y - anchor_y) + 2.8 * eff_sp * stem_len_mult + extra_flag_len)
                            edge_sign = 1.0 if stem_dir == 1 else -1.0
                            if pre_stem_side_decided and cursive_rng is not None:
                                if pre_is_wrong_side:
                                    edge_sign = -edge_sign
                                    attach_frac = 0.48
                                elif pre_is_center_stem:
                                    attach_frac = float(cursive_rng.uniform(-0.10, 0.10))
                                else:
                                    attach_frac = 0.52 + float(np.clip(cursive_rng.normal(0.0, 0.03), -0.06, 0.06))
                            elif eff_bg is None and wrong_p > 0.0 and float(np_rng.random()) < wrong_p:
                                edge_sign = -edge_sign
                                attach_frac = 0.48
                            elif center_p > 0.0 and float(np_rng.random()) < center_p:
                                attach_frac = float(np_rng.uniform(-0.10, 0.10))
                            else:
                                attach_frac = 0.52 + float(np_rng.normal(0.0, 0.03))
                            stem_x = ex + edge_sign * eff_sp * attach_frac
                            tip_x = stem_x
                            tip_y = anchor_y - stem_dir * stem_len

                            if ev.is_grace:
                                n_flags = max(1, {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}.get(ev.duration_kind, 1))
                                n_flags_ev = n_flags
                                glyph_variants.draw_stem_and_flag(
                                    canvas=canvas,
                                    x=stem_x,
                                    y0=far_y,
                                    y1=tip_y,
                                    sp=eff_sp,
                                    flags=n_flags,
                                    stem_up=True,
                                    color_rgb=ink_rgb,
                                    style=ev_style,
                                    rng=np_rng,
                                    scale_length=False,
                                )
                                if ev.grace_slash:
                                    sy_mid = 0.45 * far_y + 0.55 * tip_y
                                    expressive_glyphs.draw_grace_slash_variant(
                                        canvas, stem_x, sy_mid, eff_sp, ink_rgb, ev_style, np_rng
                                    )
                            elif (
                                getattr(ev, "xstaff_beam_id", None) is not None
                                and ev.duration_kind in ("eighth", "16th", "32nd", "64th", "128th")
                            ):
                                xstaff_beam_groups.setdefault(
                                    (m_idx, str(ev.xstaff_beam_id)), []
                                ).append(
                                    {
                                        "ex": float(ex),
                                        "s_idx": int(s_idx),
                                        "staff_yc": float(yc),
                                        "y_top_head": float(min(ys_note)),
                                        "y_bot_head": float(max(ys_note)),
                                        "sx_down": float(ex - eff_sp * attach_frac),
                                        "sx_up": float(ex + eff_sp * attach_frac),
                                        "sp": float(eff_sp),
                                        "duration_kind": str(ev.duration_kind),
                                        "tip_y_fallback": float(tip_y),
                                        "far_y_fallback": float(far_y),
                                        "stem_x_fallback": float(stem_x),
                                        "stem_dir_fallback": int(stem_dir),
                                        "ink_rgb": ev_ink_rgb,
                                        "style": ev_style,
                                    }
                                )
                            elif eff_bg is not None:
                                beam_groups.setdefault(eff_bg, []).append(
                                    (stem_x, far_y, tip_y, stem_dir, ev.duration_kind, float(eff_sp))
                                )
                                _ev_bm_gap = (
                                    float(motor_ev["beam_junction_gap_sp"]) * motor_coupling_strength
                                    if (motor_ev is not None and motor_allow_beam_gap)
                                    else 0.0
                                )
                                beam_group_motor_gaps.setdefault(eff_bg, []).append(_ev_bm_gap)
                            else:
                                n_flags = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}.get(ev.duration_kind, 0)
                                n_flags_ev = n_flags
                                stem_style_ev = ev_style
                                if abs(ev_pressure - 1.0) > 1e-4:
                                    stem_style_ev = dict(ev_style)
                                    stem_style_ev["stroke_scale"] = float(ev_style.get("stroke_scale", 1.0)) * ev_pressure
                                if use_fused_loop and cursive_rng is not None:
                                    _slant_f_deg = float(
                                        np.clip(
                                            float(stem_style_ev.get("slant_deg", 0.0))
                                            + float(stem_style_ev.get("_page_stem_slant_bias", 0.0))
                                            + float(cursive_rng.normal(0.0, 2.5)),
                                            -10.0,
                                            10.0,
                                        )
                                    )
                                    _slant_dx_f = (stem_dir * stem_len) * math.tan(math.radians(_slant_f_deg)) * 0.85
                                    _fused_res = glyph_variants.draw_fused_cursive_notehead_stem(
                                        canvas=canvas,
                                        cx=xs_note[0],
                                        cy=ys_note[0],
                                        sp=eff_sp,
                                        stem_dir=stem_dir,
                                        stem_len=stem_len,
                                        n_flags=n_flags,
                                        color_rgb=ev_ink_rgb,
                                        style=stem_style_ev,
                                        motor_rng=cursive_rng,
                                        attach_frac=attach_frac,
                                        stem_slant_dx=_slant_dx_f,
                                        motor_cfg=motor_kin_info,
                                    )
                                    xs_note[0] = float(_fused_res["head_cx"])
                                    ys_note[0] = float(_fused_res["head_cy"])
                                    step_to_y[ev.staff_steps[0]] = float(_fused_res["head_cy"])
                                    far_y = float(_fused_res["head_cy"])
                                    stem_x = float(_fused_res["stem_x"])
                                    tip_x = float(_fused_res["tip_x"])
                                    tip_y = float(_fused_res["tip_y"])
                                else:
                                    glyph_variants.draw_stem_and_flag(
                                        canvas=canvas,
                                        x=stem_x,
                                        y0=far_y,
                                        y1=tip_y,
                                        sp=eff_sp,
                                        flags=n_flags,
                                        stem_up=(stem_dir == 1),
                                        color_rgb=ev_ink_rgb,
                                        style=stem_style_ev,
                                        rng=np_rng,
                                        scale_length=False,
                                    )

                        # Cursive pen-lift ligatures between consecutive same-voice notes
                        if not ev.is_grace:
                            v_id = int(getattr(ev, "voice", 1))
                            prev_n = prev_note_by_voice.get(v_id)
                            cur_y_head = ys_note[0]
                            eff_lig_prob = lig_prob * (0.35 if (eff_bg is not None and prev_n is not None and abs(ex - prev_n["x"]) < 1.8 * sp) else 1.0)
                            if prev_n is not None and eff_lig_prob > 0.0 and float(np_rng.random()) < eff_lig_prob:
                                u_lig = float(np_rng.random())
                                if u_lig < 0.45:
                                    if not use_fused_loop:
                                        glyph_variants.draw_cursive_ligature(
                                            canvas, "notehead_to_notehead_swoop",
                                            (prev_n["x"] + 0.45 * sp, prev_n["y_head"]),
                                            (ex - 0.45 * sp, cur_y_head),
                                            sp, ink_rgb, ev_style, np_rng, stem_dir=stem_dir,
                                        )
                                elif u_lig < 0.78:
                                    if not use_fused_loop:
                                        glyph_variants.draw_cursive_ligature(
                                            canvas, "notehead_to_stem_base_hook",
                                            (prev_n["x"] + 0.40 * sp, prev_n["y_head"]),
                                            (stem_x, far_y),
                                            sp, ink_rgb, ev_style, np_rng, stem_dir=stem_dir,
                                        )
                                elif prev_n["n_flags"] > 0 and not prev_n["beamed"] and eff_bg is None:
                                    glyph_variants.draw_cursive_ligature(
                                        canvas, "flag_to_flag_return_loop",
                                        (prev_n["stem_x"] + 0.50 * sp, prev_n["tip_y"]),
                                        (stem_x - 0.30 * sp, tip_y),
                                        sp, ink_rgb, ev_style, np_rng, stem_dir=stem_dir,
                                    )
                            prev_note_by_voice[v_id] = {
                                "x": (xs_note[0] if use_fused_loop else ex), "y_head": cur_y_head, "stem_x": stem_x,
                                "tip_y": tip_y, "n_flags": n_flags_ev, "beamed": eff_bg is not None,
                            }

                        # Articulations & Ornaments
                        if ev.articulations:
                            # Place on notehead side (opposite stem), except fermata/trill/bowings always above
                            art_above = (stem_dir == -1)
                            cur_y_above = min(min(ys_note), yc - 2.0 * sp, tip_y if stem_dir == 1 else min(ys_note)) - sp * 0.95
                            cur_y_below = max(max(ys_note), yc + 2.0 * sp, tip_y if stem_dir == -1 else max(ys_note)) + sp * 0.95
                            for art in ev.articulations:
                                if art in ("arpeggiate", "arpeggiate_up", "arpeggiate_down", "non_arpeggiate"):
                                    has_acc = any(a is not None for a in ev.accidentals)
                                    arp_x = ex - sp * (2.15 if has_acc else 1.40)
                                    y_top_arp = min(ys_note) - sp * 0.55
                                    y_bot_arp = max(ys_note) + sp * 0.55
                                    if y_bot_arp - y_top_arp < sp * 1.4:
                                        ym_arp = 0.5 * (y_top_arp + y_bot_arp)
                                        y_top_arp = ym_arp - sp * 0.75
                                        y_bot_arp = ym_arp + sp * 0.75
                                    arp_dir = (
                                        "up" if art == "arpeggiate_up"
                                        else ("down" if art == "arpeggiate_down"
                                              else ("non" if art == "non_arpeggiate" else None))
                                    )
                                    expressive_glyphs.draw_arpeggio_variant(
                                        canvas, arp_x, y_top_arp, y_bot_arp, sp, ink_rgb, style, np_rng,
                                        direction=arp_dir,
                                    )
                                elif art == "tremolo" or art.startswith("tremolo-") or art.startswith("tremolo_"):
                                    if ev.duration_kind in ("whole", "breve"):
                                        # Bug 2-8: Draw whole/breve tremolos centered above/below the stemless notehead
                                        trem_above = min(ys_note) >= yc
                                        trem_y = (min(ys_note) - sp * 1.15) if trem_above else (max(ys_note) + sp * 1.15)
                                        _draw_articulation(
                                            canvas, stroke_engine, art, ex, trem_y, trem_above, sp, ink_rgb, style, np_rng
                                        )
                                    else:
                                        trem_y = 0.45 * far_y + 0.55 * tip_y
                                        _draw_articulation(
                                            canvas, stroke_engine, art, stem_x, trem_y, stem_dir == 1, sp, ink_rgb, style, np_rng
                                        )
                                elif art == "harmonic":
                                    # Small open harmonic circle 'o' above notehead
                                    r_h = max(1.6, sp * 0.26)
                                    angs_h = np.linspace(0.0, 2.0 * math.pi, 16)
                                    circ_h = np.column_stack(
                                        [
                                            ex + r_h * np.cos(angs_h),
                                            cur_y_above + r_h * np.sin(angs_h),
                                        ]
                                    )
                                    stroke_engine.draw_calligraphic_polyline(
                                        canvas, circ_h, ink_rgb, max(0.85, sp * 0.11), style, kind="articulation"
                                    )
                                    cur_y_above -= sp * 0.85
                                elif art in ("breath-mark", "breath_mark"):
                                    # Handwritten breath comma near top staff line to the right of notehead
                                    bx_bm = ex + sp * 0.85
                                    by_bm = float(y_fn_2(bx_bm, -2)) - sp * 0.45
                                    pts_bm = np.array(
                                        [
                                            [bx_bm, by_bm - sp * 0.28],
                                            [bx_bm + sp * 0.10, by_bm],
                                            [bx_bm - sp * 0.14, by_bm + sp * 0.36],
                                        ],
                                        dtype=np.float64,
                                    )
                                    stroke_engine.draw_calligraphic_polyline(
                                        canvas, pts_bm, ink_rgb, max(0.95, sp * 0.14), style, kind="articulation"
                                    )
                                elif art == "caesura":
                                    # Railroad-track double diagonal slash '//' across top staff line
                                    cx_cs = ex + sp * 0.95
                                    cy_cs = float(y_fn_2(cx_cs, -2))
                                    for d_cs in (-sp * 0.18, sp * 0.18):
                                        pts_cs = np.array(
                                            [
                                                [cx_cs + d_cs - sp * 0.18, cy_cs + sp * 0.55],
                                                [cx_cs + d_cs + sp * 0.24, cy_cs - sp * 0.72],
                                            ],
                                            dtype=np.float64,
                                        )
                                        stroke_engine.draw_calligraphic_polyline(
                                            canvas, pts_cs, ink_rgb, max(0.95, sp * 0.13), style, kind="articulation"
                                        )
                                elif art == "fermata":
                                    _fb_p_n = float(np.clip(style.get("fermata_below_prob", 0.0) or 0.0, 0.0, 1.0))
                                    _is_lo_note = (getattr(ev, "voice", 1) >= 2) or str(meas.clef).upper().startswith("F")
                                    _eff_fb_note = _fb_p_n if (_is_lo_note or _fb_p_n >= 0.999) else (_fb_p_n * 0.25)
                                    if _eff_fb_note > 0.0 and float(np_rng.random()) < _eff_fb_note:
                                        ay = cur_y_below + sp * 0.35
                                        _draw_articulation(
                                            canvas, stroke_engine, art, ex, ay, False, sp, ink_rgb, style, np_rng
                                        )
                                        cur_y_below += sp * 1.15
                                    else:
                                        ay = cur_y_above - sp * 0.35
                                        _draw_articulation(
                                            canvas, stroke_engine, art, ex, ay, True, sp, ink_rgb, style, np_rng
                                        )
                                        cur_y_above -= sp * 1.15
                                elif art in ("trill", "up-bow", "up_bow", "down-bow", "down_bow", "mordent", "inverted_mordent", "turn", "inverted_turn", "inverted-turn", "baroque_plus"):
                                    ay = cur_y_above - sp * 0.2
                                    _draw_articulation(
                                        canvas, stroke_engine, art, ex, ay, True, sp, ink_rgb, style, np_rng
                                    )
                                    cur_y_above -= sp * 1.15
                                elif art_above:
                                    _draw_articulation(
                                        canvas, stroke_engine, art, ex, cur_y_above, True, sp, ink_rgb, style, np_rng
                                    )
                                    cur_y_above -= sp * 0.85
                                else:
                                    _draw_articulation(
                                        canvas, stroke_engine, art, ex, cur_y_below, False, sp, ink_rgb, style, np_rng
                                    )
                                    cur_y_below += sp * 0.85

                        # Fingerings (<technical><fingering>1..5</fingering></technical>)
                        ev_fings = getattr(ev, "fingerings", None) or ()
                        if ev_fings:
                            base_cur_y_above = min(min(ys_note), yc - 2.0 * sp, tip_y if stem_dir == 1 else min(ys_note)) - sp * 0.95
                            drew_art_above = bool(ev.articulations) and (cur_y_above < base_cur_y_above - 1e-3)
                            fing_y = min(min(ys_note), yc - 2.0 * sp, tip_y if stem_dir == 1 else min(ys_note)) - sp * 0.65
                            if drew_art_above:
                                fing_y = min(fing_y, cur_y_above - sp * 0.15)
                            fing_y = max(fing_y, sp * 0.95)
                            for fi_idx, f_txt in enumerate(ev_fings):
                                fy_i = max(sp * 0.85, fing_y - fi_idx * sp * 0.85)
                                _draw_handwritten_text(
                                    canvas,
                                    stroke_engine,
                                    str(f_txt),
                                    ex - sp * 0.24,
                                    fy_i,
                                    sp * 0.78,
                                    ink_rgb,
                                    style,
                                    np_rng,
                                    italic=False,
                                    sp=sp,
                                )

                        # Track lowest music extent and collect lyrics for flat per-system baselines
                        note_low_y = max(yc + sp * 2.35, max(ys_note) + sp * 0.85)
                        if stem_dir == -1 and ev.duration_kind not in ("whole", "breve"):
                            beam_pad = sp * 1.25 if eff_bg is not None else sp * 0.75
                            note_low_y = max(note_low_y, tip_y + beam_pad)
                        if ev.articulations:
                            note_low_y = max(note_low_y, cur_y_below + sp * 0.35)
                        staff_lowest_music_y = max(staff_lowest_music_y, note_low_y)

                        if ev.lyrics or getattr(ev, "lyric_extends", None):
                            pending_lyrics.append(
                                {
                                    "m_idx": m_idx,
                                    "ev_idx": ev_idx,
                                    "ex": float(ex),
                                    "bx1": float(bx1),
                                    "ev": ev,
                                    "meas": meas,
                                    "beat_to_x": beat_to_x,
                                }
                            )

                        # Reserve notehead/stem/beam/ledger/articulation/fingering extent in StaffSkyline
                        ev_top_y = min(min(ys_note) - eff_sp * 0.55, tip_y - sp * 0.25)
                        ev_bot_y = max(max(ys_note) + eff_sp * 0.55, tip_y + sp * 0.25)
                        if ev.articulations:
                            ev_top_y = min(ev_top_y, cur_y_above - sp * 0.20)
                            ev_bot_y = max(ev_bot_y, cur_y_below + sp * 0.20)
                        if ev_fings:
                            ev_top_y = min(
                                ev_top_y,
                                max(sp * 0.85, fing_y - (len(ev_fings) - 1) * sp * 0.85) - sp * 0.85,
                            )
                        skyline.reserve(
                            min(ex, xs_note[0], stem_x, tip_x) - sp * 0.65 if use_fused_loop else ex - sp * 0.65,
                            max(ex, xs_note[0], stem_x, tip_x) + sp * 0.65 if use_fused_loop else ex + sp * 0.65,
                            ev_top_y,
                            ev_bot_y,
                        )

                        # Track for tuplet brackets
                        if ev.tuplet_id is not None and ev.tuplet_actual and not ev.is_grace:
                            top_ref = min(min(ys_note), tip_y) - sp * 0.95
                            bot_ref = max(max(ys_note), tip_y) + sp * 0.95
                            tuplet_groups.setdefault(ev.tuplet_id, []).append(
                                (ex, top_ref, bot_ref, ev.tuplet_actual, stem_dir, getattr(ev, "tuplet_normal", None), eff_bg is not None)
                            )

                        rendered_notes[(m_idx, ev_idx)] = (
                            (xs_note[0] if use_fused_loop else ex),
                            step_to_y,
                            stem_dir,
                            min(min(ys_note), tip_y),
                            max(max(ys_note), tip_y),
                        )

                    # Draw beamed stems + beams
                    _stemlet_prob = float(np.clip(style.get("beam_rest_stemlet_prob", 0.0) or 0.0, 0.0, 1.0))
                    for grp_ord, (bg_id_draw, grp_items) in enumerate(beam_groups.items()):
                        # Bug 2-3: sort by x and fall back to individual flags if collapsed span < 0.25*sp
                        raw_grp_gaps = beam_group_motor_gaps.get(bg_id_draw)
                        if raw_grp_gaps is not None and len(raw_grp_gaps) == len(grp_items):
                            paired_grp = sorted(zip(grp_items, raw_grp_gaps), key=lambda pair: pair[0][0])
                            grp_items = [pair[0] for pair in paired_grp]
                            grp_gaps = [pair[1] for pair in paired_grp]
                        else:
                            grp_items = sorted(grp_items, key=lambda it: it[0])
                            grp_gaps = [0.0] * len(grp_items)
                        bm_sp = float(min(it[5] for it in grp_items)) if len(grp_items[0]) >= 6 else sp
                        if len(grp_items) == 1 or (grp_items[-1][0] - grp_items[0][0]) < bm_sp * 0.25:
                            for sx, fy, ty, sdir, dk, *rest_sp in grp_items:
                                it_sp = float(rest_sp[0]) if rest_sp else bm_sp
                                n_flags = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}.get(dk, 1)
                                glyph_variants.draw_stem_and_flag(
                                    canvas=canvas,
                                    x=sx,
                                    y0=fy,
                                    y1=ty,
                                    sp=it_sp,
                                    flags=n_flags,
                                    stem_up=(sdir == 1),
                                    color_rgb=ink_rgb,
                                    style=style,
                                    rng=np_rng,
                                    scale_length=False,
                                )
                            continue

                        x0, _, _, sdir, _ = grp_items[0][:5]
                        x1 = grp_items[-1][0]
                        dx_span = max(bm_sp * 0.25, x1 - x0)
                        grp_items_5 = [it[:5] for it in grp_items]
                        geom = glyph_variants.compute_beam_geometry(grp_items_5, bm_sp, style, rng=np_rng)
                        y0 = geom["y0"]
                        y1 = geom["y1"]
                        curve_sag_px = geom["curve_sag_px"]
                        bc_px = float(np.clip(style.get("beam_curve_px", 0.0) or 0.0, 0.0, 4.0))
                        if bc_px > 1e-4 and abs(curve_sag_px) < 1e-3 and dx_span > 1.5 * bm_sp:
                            # Span-proportional bow: subtle on 2-note beams, organic on 3-6+ note beams
                            span_sc = min(1.0, dx_span / max(1.0, 7.5 * bm_sp))
                            sign_b = 1.0 if float(np_rng.random()) < 0.5 else -1.0
                            curve_sag_px = sign_b * bc_px * span_sc * float(np_rng.uniform(0.55, 1.15))
                        secondary_tilt_px = geom["secondary_tilt_px"]

                        def _beam_y(t_norm: float) -> float:
                            return y0 + t_norm * (y1 - y0) + 4.0 * t_norm * (1.0 - t_norm) * curve_sag_px

                        # Correlated writer-level slant on beamed stems + matching beam x-shift
                        eff_beam_slant = float(
                            np.clip(
                                float(style.get("slant_deg", 0.0)) + float(style.get("_page_stem_slant_bias", 0.0)),
                                -10.0,
                                10.0,
                            )
                        )
                        mean_dy = float(
                            np.mean([_beam_y((it[0] - x0) / dx_span) - it[1] for it in grp_items])
                        )
                        beam_dx = -mean_dy * math.tan(math.radians(eff_beam_slant)) * 0.90

                        beam_levels = [
                            {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}.get(it[4], 1) for it in grp_items
                        ]
                        n_beams = max(beam_levels)
                        beam_step = glyph_variants.get_beam_spacing_sp(style) * bm_sp
                        use_french_beaming = glyph_variants.resolve_french_beaming(style)
                        sub_beam_thin = glyph_variants.resolve_sub_beam_thinning(style)

                        for idx_st_g, (sx, fy, _, _, _, *rest_sp) in enumerate(grp_items):
                            it_sp = float(rest_sp[0]) if rest_sp else bm_sp
                            t = float(np.clip((sx - x0) / dx_span, 0.0, 1.0))
                            by = _beam_y(t)
                            # M1 French beaming: interior stems stop at innermost sub-beam instead of crossing to primary beam
                            if use_french_beaming and n_beams >= 2 and 0 < idx_st_g < len(grp_items) - 1:
                                inner_lv = max(1, beam_levels[idx_st_g])
                                by = by + (inner_lv - 1) * beam_step * sdir
                            gap_sp_ev = grp_gaps[idx_st_g] if idx_st_g < len(grp_gaps) else 0.0
                            if gap_sp_ev > 1e-4:
                                by = by + float(np.clip(gap_sp_ev, 0.0, 0.28)) * it_sp * sdir
                            glyph_variants.draw_stem_and_flag(
                                canvas=canvas,
                                x=sx,
                                y0=fy,
                                y1=by,
                                sp=it_sp,
                                flags=0,
                                stem_up=(sdir == 1),
                                color_rgb=ink_rgb,
                                style=style,
                                rng=np_rng,
                                beamed=True,
                                scale_length=False,
                                beam_tip_dx=beam_dx,
                            )

                        # Wave C: Optional short stemlets from beam toward bridged interior rests
                        if _stemlet_prob > 0.0 and bg_id_draw in beam_group_rests:
                            for rx_st, ry_st, _rdur_st in beam_group_rests[bg_id_draw]:
                                if x0 < rx_st < x1 and float(np_rng.random()) < _stemlet_prob:
                                    t_rst = float(np.clip((rx_st - x0) / dx_span, 0.02, 0.98))
                                    by_rst = _beam_y(t_rst)
                                    avail_rst = abs(ry_st - by_rst) - bm_sp * 0.72
                                    slen_rst = min(max(bm_sp * 0.45, avail_rst), bm_sp * float(np_rng.uniform(0.65, 1.05)))
                                    if slen_rst >= bm_sp * 0.35:
                                        glyph_variants.draw_stem_and_flag(
                                            canvas=canvas,
                                            x=rx_st,
                                            y0=by_rst + sdir * slen_rst,
                                            y1=by_rst,
                                            sp=bm_sp,
                                            flags=0,
                                            stem_up=(sdir == 1),
                                            color_rgb=ink_rgb,
                                            style=style,
                                            rng=np_rng,
                                            beamed=True,
                                            scale_length=False,
                                            beam_tip_dx=beam_dx,
                                        )

                        beam_draw_style = dict(style)
                        beam_draw_style["sub_beam_thinning"] = sub_beam_thin
                        if motor_physics_active:
                            beam_draw_style["_motor_sys_idx"] = int(cur_active_sys_idx)
                            beam_draw_style["_motor_ev_idx"] = int(m_idx * 1000 + grp_ord)
                            beam_draw_style["_beam_level"] = 0
                        if n_beams >= 4:
                            beam_step = min(beam_step, bm_sp * 0.44)
                            beam_draw_style["beam_thickness_scale"] = (
                                float(beam_draw_style.get("beam_thickness_scale", 1.0)) * 0.72
                            )
                        bm_ink_rgb, bm_pressure = _eval_x_wave(0.5 * (x0 + x1))
                        if not is_tablet_stylus:
                            _bg_seed = (int(round(x0 * 16.0)) * 73856093 ^ int(round(y0 * 16.0)) * 19349663 ^ 0x46BEA1) & 0x7FFFFFFF
                            _bg_rng = np.random.default_rng(_bg_seed)
                            beam_draw_style["beam_thickness_scale"] = (
                                float(style.get("beam_thickness_scale", 1.0)) * float(_bg_rng.uniform(0.90, 1.12)) * bm_pressure
                            )
                            if n_beams >= 2:
                                beam_step = max(bm_sp * 0.68, beam_step * float(_bg_rng.uniform(0.96, 1.16)))
                                beam_draw_style["_multi_beam"] = True
                        elif n_beams >= 2:
                            beam_step = max(beam_step, bm_sp * 0.68)
                            beam_draw_style["_multi_beam"] = True
                        splay_out = (grp_ord % 2 == 0)
                        for b_i in range(n_beams):
                            b_off = b_i * beam_step * sdir
                            sub_dx = beam_dx * max(0.5, 1.0 - (b_i * beam_step) / max(1.5 * bm_sp, abs(mean_dy)))
                            if b_i == 0:
                                primary_jts = [
                                    float(np.clip((it[0] - x0) / dx_span, 0.02, 0.98))
                                    for it in grp_items[1:-1]
                                ]
                                _call_draw_beam(
                                    glyph_variants,
                                    canvas=canvas,
                                    x0=x0 + beam_dx,
                                    y0=y0 + b_off,
                                    x1=x1 + beam_dx,
                                    y1=y1 + b_off,
                                    sp=bm_sp,
                                    color_rgb=bm_ink_rgb,
                                    style=beam_draw_style,
                                    rng=np_rng,
                                    extra_sag_px=curve_sag_px,
                                    junction_ts=primary_jts,
                                )
                            else:
                                req = b_i + 1
                                if beam_grouping_mode == "french_broken_secondary":
                                    # Break 16th/32nd sub-beams into alternating short left/right hooks
                                    # ONLY when spacing is generous; on dense 16th runs keep clean continuous
                                    # sub-beams so tiny stubs don't create ink-splatter confetti.
                                    min_dx_g = min(
                                        (grp_items[k + 1][0] - grp_items[k][0] for k in range(len(grp_items) - 1)),
                                        default=bm_sp * 2.0,
                                    )
                                    all_req_dense = len(grp_items) >= 4 and all(lv >= req for lv in beam_levels)
                                    if min_dx_g >= bm_sp * 1.60 and not all_req_dense:
                                        for idx_g, lv in enumerate(beam_levels):
                                            if lv < req:
                                                continue
                                            sx_i = grp_items[idx_g][0]
                                            if idx_g == 0:
                                                point_right = True
                                            elif idx_g == len(grp_items) - 1:
                                                point_right = False
                                            else:
                                                point_right = (idx_g % 2 == 0)
                                            if point_right and idx_g + 1 < len(grp_items):
                                                local_dx = max(bm_sp * 0.6, grp_items[idx_g + 1][0] - sx_i)
                                                stub = min(bm_sp * 0.92, local_dx * 0.45)
                                                bx_a, bx_b = sx_i, sx_i + stub
                                            else:
                                                local_dx = max(bm_sp * 0.6, sx_i - grp_items[max(0, idx_g - 1)][0])
                                                stub = min(bm_sp * 0.92, local_dx * 0.45)
                                                bx_a, bx_b = sx_i - stub, sx_i
                                            ta = (bx_a - x0) / dx_span
                                            tb = (bx_b - x0) / dx_span
                                            tilt_a = (ta - 0.5) * secondary_tilt_px * b_i
                                            tilt_b = (tb - 0.5) * secondary_tilt_px * b_i
                                            sub_beam_style = dict(beam_draw_style)
                                            sub_beam_style["_beam_level"] = b_i
                                            glyph_variants.draw_beam(
                                                canvas=canvas,
                                                x0=bx_a + sub_dx,
                                                y0=_beam_y(ta) + b_off + tilt_a,
                                                x1=bx_b + sub_dx,
                                                y1=_beam_y(tb) + b_off + tilt_b,
                                                sp=bm_sp,
                                                color_rgb=ink_rgb,
                                                style=sub_beam_style,
                                                rng=np_rng,
                                                beam_level=b_i,
                                            )
                                        continue

                                # Draw contiguous secondary/partial beams for notes needing level >= b_i + 1
                                run_start: Optional[int] = None
                                for idx_g, lv in enumerate(beam_levels + [0]):
                                    if lv >= req and run_start is None:
                                        run_start = idx_g
                                    elif lv < req and run_start is not None:
                                        run_end = idx_g - 1
                                        if run_start == run_end:
                                            # Partial stub beam pointing inward toward group center
                                            sx_i = grp_items[run_start][0]
                                            stub_len = min(bm_sp * 0.95, dx_span * 0.35)
                                            if run_start == len(grp_items) - 1:
                                                bx_a, bx_b = sx_i - stub_len, sx_i
                                            else:
                                                bx_a, bx_b = sx_i, sx_i + stub_len
                                        else:
                                            bx_a = grp_items[run_start][0]
                                            bx_b = grp_items[run_end][0]
                                        ta = float(np.clip((bx_a - x0) / dx_span, 0.0, 1.0))
                                        tb = float(np.clip((bx_b - x0) / dx_span, 0.0, 1.0))
                                        if beam_grouping_mode == "feathered_splay":
                                            # Fan secondary/tertiary beams outward (accelerando) or inward (ritardando).
                                            f_a = (0.24 + 1.52 * ta) if splay_out else (1.76 - 1.52 * ta)
                                            f_b = (0.24 + 1.52 * tb) if splay_out else (1.76 - 1.52 * tb)
                                            off_a = b_i * beam_step * f_a * sdir
                                            off_b = b_i * beam_step * f_b * sdir
                                        else:
                                            off_a = b_off + (ta - 0.5) * secondary_tilt_px * b_i
                                            off_b = b_off + (tb - 0.5) * secondary_tilt_px * b_i
                                        sub_sag = curve_sag_px * ((tb - ta) ** 2)
                                        sub_jts = (
                                            [
                                                float(np.clip((grp_items[k][0] - bx_a) / max(1e-3, bx_b - bx_a), 0.02, 0.98))
                                                for k in range(run_start + 1, run_end)
                                            ]
                                            if run_end - run_start >= 2
                                            else None
                                        )
                                        sub_beam_style = dict(beam_draw_style)
                                        sub_beam_style["_beam_level"] = b_i
                                        _call_draw_beam(
                                            glyph_variants,
                                            canvas=canvas,
                                            x0=bx_a + sub_dx,
                                            y0=_beam_y(ta) + off_a,
                                            x1=bx_b + sub_dx,
                                            y1=_beam_y(tb) + off_b,
                                            sp=bm_sp,
                                            color_rgb=ink_rgb,
                                            style=sub_beam_style,
                                            rng=np_rng,
                                            extra_sag_px=sub_sag,
                                            junction_ts=sub_jts,
                                        )
                                        run_start = None

                        _bm_min_y = min(y0, y1, _beam_y(0.5)) - bm_sp * 0.45
                        _bm_max_y = max(y0, y1, _beam_y(0.5)) + bm_sp * 0.45
                        skyline.reserve(x0 + beam_dx - bm_sp * 0.35, x1 + beam_dx + bm_sp * 0.35, _bm_min_y, _bm_max_y)
                        if sdir == -1:
                            staff_lowest_music_y = max(staff_lowest_music_y, _bm_max_y + bm_sp * 0.70)

                    _ts_num_t, _ts_den_t = int(meas.time_sig[0]), int(meas.time_sig[1])
                    _is_compound_meter_t = (_ts_num_t >= 6 and _ts_num_t % 3 == 0 and _ts_den_t in (4, 8, 16))
                    # Draw Tuplet Brackets (with optional Wave C simile unmarked-tuplet omission after first 1-2 same-ratio tuplets;
                    # M0 rule: NEVER omit tuplets on compound meters like 6/8, 9/8, 12/8).
                    for t_items in tuplet_groups.values():
                        if len(t_items) < 2:
                            continue
                        t_items.sort(key=lambda it: it[0])
                        t_num = int(t_items[0][3])
                        t_normal = t_items[0][5] if len(t_items[0]) > 5 else None
                        t_fully_beamed = all(len(it) > 6 and bool(it[6]) for it in t_items)
                        ratio_key = (t_num, int(t_normal) if t_normal is not None else 2)
                        if not _is_compound_meter_t:
                            prev_seen = _simile_tuplet_seen.get(ratio_key, 0)
                            _simile_tuplet_seen[ratio_key] = prev_seen + 1
                            if _simile_tuplet_active and t_fully_beamed and prev_seen >= _simile_tuplet_lead_count:
                                continue
                        tx0, ty0, tx1, ty1, above = _compute_tuplet_bracket_geometry(t_items, sp, np_rng)
                        _draw_tuplet_bracket(
                            canvas, stroke_engine, glyph_variants, tx0, ty0, tx1, ty1, t_num, above, sp, ink_rgb, style, np_rng,
                            normal_num=t_normal, is_beamed=t_fully_beamed,
                        )
                        skyline.reserve(
                            min(tx0, tx1) - sp * 0.25,
                            max(tx0, tx1) + sp * 0.25,
                            min(ty0, ty1) - sp * 0.65,
                            max(ty0, ty1) + sp * 0.65,
                        )

                    _queue_measure_annotations(meas, m_idx, beat_to_x, bx0)

                    # §3.2 Measure-repeat ditto shorthand ('%' / '//')
                    mrep_bars = int(getattr(meas, "measure_repeat", 0) or 0)
                    ditto_prob = float(np.clip(style.get("ditto_repeat_prob", 0.0), 0.0, 1.0))
                    if mrep_bars > 0 or (
                        ditto_prob > 0.0
                        and not meas.events
                        and float(np_rng.random()) < ditto_prob
                    ):
                        _draw_ditto_repeat(
                            canvas,
                            stroke_engine,
                            0.5 * (cursor_x + bx1),
                            y_mid(0.5 * (cursor_x + bx1)),
                            sp,
                            max(1, mrep_bars),
                            ink_rgb,
                            style,
                            np_rng,
                        )
                        layer3_counts["ditto_repeats"] += 1
                    else:
                        # §3.2 Colla parte shorthand ('c.B.', 'come sopra', 'unis.') in empty bars when enabled
                        cp_prob = float(np.clip(style.get("colla_parte_prob", 0.0), 0.0, 1.0))
                        if cp_prob > 0.0 and not meas.events and float(np_rng.random()) < cp_prob:
                            cp_lbl = str(np_rng.choice(["c.B.", "come sopra", "unis."]))
                            _draw_handwritten_text(
                                canvas,
                                stroke_engine,
                                cp_lbl,
                                0.5 * (cursor_x + bx1) - sp * 1.1,
                                y_mid(0.5 * (cursor_x + bx1)) + sp * 0.25,
                                sp * 0.92,
                                ink_rgb,
                                style,
                                np_rng,
                                italic=True,
                                sp=sp,
                                prose_boxes=prose_boxes,
                                prose_class="expression_text",
                                sys_idx=sys_lay.system_index,
                                measure_idx=m_idx,
                                part_index=st_lay.part_index,
                            )
                            layer3_counts["colla_parte"] += 1

                # Measure right barline
                if not is_staff_hidden_m:
                    bl_top_off, bl_bot_off = _staff_barline_span(getattr(st_lay, "staff_lines", 5))
                    bar_y0 = float(y_fn_2(bx1, bl_top_off))
                    bar_y1 = float(y_fn_2(bx1, bl_bot_off))
                    glyph_variants.draw_barline(
                        canvas=canvas,
                        x=bx1,
                        y_top=bar_y0,
                        y_bot=bar_y1,
                        sp=sp,
                        kind=meas.barline,
                        color_rgb=ink_rgb,
                        style=style,
                        rng=np_rng,
                    )

            # §3.2 Right-margin custos (direct) at end of non-final systems pointing to next system's opening pitch
            custos_prob = float(np.clip(style.get("custodes_prob", 0.0), 0.0, 1.0))
            if (
                custos_prob > 0.0
                and sys_lay.measure_end < len(part.measures)
                and float(np_rng.random()) < custos_prob
            ):
                next_meas = part.measures[sys_lay.measure_end]
                next_step: Optional[int] = None
                for nev in next_meas.events:
                    if isinstance(nev, NoteEvent) and nev.staff_steps:
                        next_step = int(nev.staff_steps[0])
                        break
                if next_step is not None:
                    center_step_s = _staff_center_step(getattr(st_lay, "staff_lines", 5))
                    cx_cust = min(float(page_w) - sp * 1.1, float(sys_lay.x_right) + sp * 0.65)
                    cy_cust = float(y_mid(sys_lay.x_right)) - (next_step - center_step_s) * (sp * 0.5)
                    _draw_custos(canvas, stroke_engine, cx_cust, cy_cust, sp, ink_rgb, style, np_rng)
                    layer3_counts["custodes"] += 1

            # Draw Ties & Slurs for this staff within this system
            m_lo, m_hi = sys_lay.measure_start, sys_lay.measure_end
            _chord_tie_mode = str(style.get("chord_tie_direction_mode", "outer_opposing") or "outer_opposing")
            _tie_start_steps: Dict[Tuple[int, int], List[int]] = {}
            _tie_end_steps: Dict[Tuple[int, int], List[int]] = {}
            for _tsp in part.ties:
                _sk = (_tsp.start_measure, _tsp.start_event_idx)
                _tie_start_steps.setdefault(_sk, []).append(int(_tsp.start_step))
                _ek = (_tsp.end_measure, _tsp.end_event_idx)
                _tie_end_steps.setdefault(_ek, []).append(int(_tsp.end_step))
            for _k_ts in _tie_start_steps:
                _tie_start_steps[_k_ts] = sorted(set(_tie_start_steps[_k_ts]))
            for _k_te in _tie_end_steps:
                _tie_end_steps[_k_te] = sorted(set(_tie_end_steps[_k_te]))

            def _resolve_tie_arch_dir(sp_obj: Any, default_dir: int, use_end: bool = False) -> int:
                if _chord_tie_mode == "uniform_stem_opp":
                    return default_dir
                if use_end:
                    c_steps = _tie_end_steps.get((sp_obj.end_measure, sp_obj.end_event_idx))
                    step_val = int(sp_obj.end_step)
                else:
                    c_steps = _tie_start_steps.get((sp_obj.start_measure, sp_obj.start_event_idx))
                    step_val = int(sp_obj.start_step)
                if not c_steps or len(c_steps) < 2 or step_val not in c_steps:
                    return default_dir
                pos = c_steps.index(step_val)
                mid = 0.5 * (len(c_steps) - 1)
                if pos > mid:
                    return -1  # Upper chord tie arches upward
                if pos < mid:
                    return 1   # Lower chord tie arches downward
                return default_dir

            for span in part.ties + part.slurs:
                is_tie = span.kind == "tie"
                s_in = m_lo <= span.start_measure < m_hi
                e_in = m_lo <= span.end_measure < m_hi
                if not s_in and not e_in:
                    continue

                p_start = rendered_notes.get((span.start_measure, span.start_event_idx)) if s_in else None
                p_end = rendered_notes.get((span.end_measure, span.end_event_idx)) if e_in else None
                if p_start is None and p_end is None:
                    continue

                if p_start is not None and p_end is not None:
                    sx, smap, sdir, smin_y, smax_y = p_start
                    ex, emap, edir, emin_y, emax_y = p_end
                    arch_dir = 1 if sdir == 1 else -1
                    if is_tie:
                        arch_dir = _resolve_tie_arch_dir(span, arch_dir, use_end=False)
                        sy = smap.get(span.start_step, y_mid(sx)) + arch_dir * sp * 0.42
                        ey = emap.get(span.end_step, y_mid(ex)) + arch_dir * sp * 0.42
                        sx += sp * 0.42
                        ex -= sp * 0.42
                    else:
                        sy = (smax_y + sp * 0.55) if arch_dir == 1 else (smin_y - sp * 0.55)
                        ey = (emax_y + sp * 0.55) if arch_dir == 1 else (emin_y - sp * 0.55)
                    _draw_slur_or_tie(
                        canvas, stroke_engine, sx, sy, ex, ey, arch_dir, sp, ink_rgb, style, np_rng, is_tie=is_tie
                    )
                    _arc_pad_up = sp * (0.35 if is_tie else 0.65) if arch_dir == -1 else sp * 0.15
                    _arc_pad_dn = sp * (0.35 if is_tie else 0.65) if arch_dir == 1 else sp * 0.15
                    skyline.reserve(sx, ex, min(sy, ey) - _arc_pad_up, max(sy, ey) + _arc_pad_dn)
                elif p_start is not None:
                    # Crosses right system edge: draw outgoing half-arc
                    sx, smap, sdir, smin_y, smax_y = p_start
                    arch_dir = 1 if sdir == 1 else -1
                    if is_tie:
                        arch_dir = _resolve_tie_arch_dir(span, arch_dir, use_end=False)
                    sy = smap.get(span.start_step, y_mid(sx)) + arch_dir * sp * 0.45
                    _draw_slur_or_tie(
                        canvas, stroke_engine, sx + sp * 0.35, sy, sys_lay.x_right, sy, arch_dir, sp, ink_rgb, style, np_rng, is_tie=is_tie
                    )
                    _arc_pad_up = sp * (0.35 if is_tie else 0.65) if arch_dir == -1 else sp * 0.15
                    _arc_pad_dn = sp * (0.35 if is_tie else 0.65) if arch_dir == 1 else sp * 0.15
                    skyline.reserve(sx + sp * 0.35, sys_lay.x_right, sy - _arc_pad_up, sy + _arc_pad_dn)
                elif p_end is not None:
                    # Crosses left system edge: draw incoming half-arc
                    ex, emap, edir, emin_y, emax_y = p_end
                    arch_dir = 1 if edir == 1 else -1
                    if is_tie:
                        arch_dir = _resolve_tie_arch_dir(span, arch_dir, use_end=True)
                    ey = emap.get(span.end_step, y_mid(ex)) + arch_dir * sp * 0.45
                    _draw_slur_or_tie(
                        canvas, stroke_engine, sys_lay.x_left + sp * 2.6, ey, ex - sp * 0.35, ey, arch_dir, sp, ink_rgb, style, np_rng, is_tie=is_tie
                    )
                    _arc_pad_up = sp * (0.35 if is_tie else 0.65) if arch_dir == -1 else sp * 0.15
                    _arc_pad_dn = sp * (0.35 if is_tie else 0.65) if arch_dir == 1 else sp * 0.15
                    skyline.reserve(sys_lay.x_left + sp * 2.6, ex - sp * 0.35, ey - _arc_pad_up, ey + _arc_pad_dn)

            # Collect Hairpins, Ottavas, Pedals, and Trill Lines for StaffSkyline routing
            for hp in part.hairpins:
                if hp.end_measure < m_lo or hp.start_measure >= m_hi:
                    continue
                if hp.start_measure in measure_beat_to_x:
                    hx0 = measure_beat_to_x[hp.start_measure](hp.start_beat)
                else:
                    hx0 = sys_lay.x_left + sp * 3.0
                if hp.end_measure in measure_beat_to_x:
                    hx1 = measure_beat_to_x[hp.end_measure](hp.end_beat)
                else:
                    hx1 = sys_lay.x_right - sp * 0.5
                if hx1 <= hx0 + sp * 0.5:
                    hx1 = min(sys_lay.x_right - sp * 0.3, hx0 + sp * 3.5)
                hp_item = {"kind": "hairpin", "hx0": float(hx0), "hx1": float(hx1), "hp": hp}
                (pending_above_items if hp.placement == "above" else pending_below_items).append(hp_item)

            for ot in getattr(part, "ottavas", []):
                if ot.end_measure < m_lo or ot.start_measure >= m_hi:
                    continue
                starts_here = ot.start_measure in measure_beat_to_x
                ends_here = ot.end_measure in measure_beat_to_x
                ox0 = measure_beat_to_x[ot.start_measure](ot.start_beat) if starts_here else (sys_lay.x_left + sp * 2.6)
                ox1 = measure_beat_to_x[ot.end_measure](ot.end_beat) if ends_here else (sys_lay.x_right - sp * 0.4)
                if ox1 <= ox0 + sp * 0.5:
                    ox1 = min(sys_lay.x_right - sp * 0.3, ox0 + sp * 3.0)
                above = (ot.placement != "below") if getattr(ot, "placement", None) in ("above", "below") else (ot.kind == "down")
                ot_item = {
                    "kind": "ottava",
                    "ox0": float(ox0),
                    "ox1": float(ox1),
                    "starts_here": starts_here,
                    "ends_here": ends_here,
                    "above": above,
                    "ot": ot,
                }
                (pending_above_items if above else pending_below_items).append(ot_item)

            for ped in getattr(part, "pedals", []):
                if ped.end_measure < m_lo or ped.start_measure >= m_hi:
                    continue
                p_starts_here = ped.start_measure in measure_beat_to_x
                p_ends_here = ped.end_measure in measure_beat_to_x
                px0 = measure_beat_to_x[ped.start_measure](ped.start_beat) if p_starts_here else (sys_lay.x_left + sp * 2.4)
                px1 = measure_beat_to_x[ped.end_measure](ped.end_beat) if p_ends_here else (sys_lay.x_right - sp * 0.4)
                if px1 <= px0 + sp * 0.5:
                    px1 = min(sys_lay.x_right - sp * 0.3, px0 + sp * 3.0)
                ped_pl_here = getattr(ped, "placement", "below")
                ped_target = pending_above_items if ped_pl_here == "above" else pending_below_items
                ped_target.append(
                    {
                        "kind": "pedal",
                        "px0": float(px0),
                        "px1": float(px1),
                        "p_starts_here": p_starts_here,
                        "p_ends_here": p_ends_here,
                        "ped": ped,
                    }
                )

            for trl in (getattr(part, "trill_lines", None) or ()):
                if trl.end_measure < m_lo or trl.start_measure >= m_hi:
                    continue
                tx0_w = (
                    measure_beat_to_x[trl.start_measure](trl.start_beat) + sp * 0.85
                    if trl.start_measure in measure_beat_to_x
                    else (sys_lay.x_left + sp * 1.2)
                )
                tx1_w = (
                    measure_beat_to_x[trl.end_measure](trl.end_beat)
                    if trl.end_measure in measure_beat_to_x
                    else (sys_lay.x_right - sp * 0.5)
                )
                if tx1_w > tx0_w + sp * 0.5:
                    pending_above_items.append({"kind": "trill_line", "tx0_w": float(tx0_w), "tx1_w": float(tx1_w)})

            # ------------------------------------------------------------------
            # Route Above-Staff Annotations via StaffSkyline.place_above(...)
            # Standard engraving order: chords -> tempos -> voltas -> rehearsals
            # ------------------------------------------------------------------
            _above_order = {
                "trill_line": 0,
                "ottava": 1,
                "hairpin": 2,
                "dynamic": 3,
                "navigation": 4,
                "inst_change": 5,
                "harmony": 6,
                "tempo": 7,
                "rehearsal": 8,
                "figured_bass": 9,
                "pedal": 10,
            }
            pending_above_items.sort(key=lambda it: _above_order.get(it["kind"], 99))
            _tempo_end_by_lane_beat_abv: Dict[Tuple[int, Tuple[str, float]], float] = {}
            _chord_dialect_s = str(style.get("chord_shorthand_dialect") or "standard").strip().lower()
            _chord_variant_s = str(style.get("chord_shorthand_variant") or "canonical").strip().lower()
            _chord_slash_layout_s = str(style.get("chord_slash_layout") or "auto").strip().lower()
            _chord_alt_layout_s = str(style.get("chord_alt_layout") or "auto").strip().lower()
            _chord_stack_prob_s = float(np.clip(style.get("chord_stacked_alt_prob", 0.0) or 0.0, 0.0, 1.0))
            _script_mode_s = _resolve_l3_script_style(style)
            _case_adv_mult_s = (
                1.12
                if _script_mode_s == "all_caps_copyist"
                else (1.06 if _script_mode_s == "jazz_copyist" else 1.0)
            )

            def _est_txt_width(raw_txt: str, sz_px: float, *, preserve_case: bool = False) -> float:
                eff_t = (
                    raw_txt.upper()
                    if (_script_mode_s in ("all_caps_copyist", "jazz_copyist") and not preserve_case)
                    else raw_txt
                )
                return text_layout.estimate_text_width(eff_t, sz_px) * (1.0 if preserve_case else _case_adv_mult_s)

            def _estimate_harmony_box_width_px(
                disp_h_in: str,
                inner_h_in: str,
                sz_px: float,
                has_fr_in: bool,
                is_horiz_slash_in: bool,
            ) -> float:
                if inner_h_in.strip() == "/":
                    w_core = sz_px * 0.56 + sp * 0.18
                elif is_horiz_slash_in:
                    main_h, bass_h = _split_trailing_chord_bass(inner_h_in)
                    w_core = max(
                        _est_txt_width(main_h, sz_px * 0.84, preserve_case=True),
                        _est_txt_width(bass_h.lstrip("/"), sz_px * 0.82, preserve_case=True),
                    ) + sp * 0.25
                else:
                    b_h, e_h, bass_h = _split_chord_superscript(inner_h_in)
                    sp_stk = _split_stacked_chord_alterations(e_h) if e_h else None
                    if sp_stk is not None and (
                        _chord_alt_layout_s == "stacked"
                        or (_chord_alt_layout_s != "inline" and _chord_stack_prob_s >= 0.45)
                    ):
                        pref_e, top_a, bot_a, had_p_a = sp_stk
                        compact_str = f"{b_h}{pref_e}{'(' if had_p_a else ''}{top_a if len(top_a) >= len(bot_a) else bot_a}{')' if had_p_a else ''}{bass_h}"
                        w_core = _est_txt_width(compact_str, sz_px * 0.92, preserve_case=True) + sp * 0.32
                    else:
                        w_core = _est_txt_width(disp_h_in, sz_px * 0.95, preserve_case=True) + sp * 0.28
                    if b_h.endswith("-"):
                        w_core += sp * 0.45
                    if len(b_h.rstrip("-")) >= 2:
                        w_core += sp * (0.30 if e_h else 0.16)
                if has_fr_in:
                    w_core = max(w_core, sp * 2.6)
                return max(sp * 0.65 if inner_h_in.strip() == "/" else sp * 1.25, w_core)

            def _layout_system_chords_single_row(items_list: List[Dict[str, Any]]) -> None:
                harm_slots = [idx for idx, it in enumerate(items_list) if it.get("kind") == "harmony"]
                if not harm_slots:
                    return
                harm_items = [items_list[idx] for idx in harm_slots]
                harm_items.sort(
                    key=lambda it: (
                        int(it["m_idx"]),
                        float(getattr(it["harm"], "beat_offset", 0.0) or 0.0),
                        float(it["x"]),
                    )
                )
                for idx, it in zip(harm_slots, harm_items):
                    items_list[idx] = it

                _is_jazz_l = (
                    _script_mode_s == "jazz_copyist"
                    or str(style.get("chord_font_style") or "").strip().lower() == "jazz"
                )
                _base_sz_l = sp * (1.22 if _is_jazz_l else 1.12)
                min_gap = sp * 0.34

                for it in harm_items:
                    harm_i = it["harm"]
                    h_par = bool(getattr(harm_i, "parentheses", False))
                    disp_i = _format_chord_shorthand_dialect(harm_i.text, _chord_dialect_s, variant=_chord_variant_s)
                    inner_i = disp_i[1:-1].strip() if (disp_i.startswith("(") and disp_i.endswith(")") and len(disp_i) > 2) else disp_i
                    disp_est_i = f"({inner_i})" if (h_par and not (disp_i.startswith("(") and disp_i.endswith(")"))) else disp_i
                    has_fr_i = getattr(harm_i, "frame", None) is not None
                    is_hs_i = (_chord_slash_layout_s == "horizontal_bar") and bool(_TRAILING_BASS_RE.search(disp_i))
                    it["harm_disp"] = disp_i
                    it["harm_disp_est"] = disp_est_i
                    it["harm_inner"] = inner_i
                    it["harm_has_fr"] = has_fr_i
                    it["harm_is_hs"] = is_hs_i
                    it["harm_scale"] = 1.0
                    it["harm_w_px"] = _estimate_harmony_box_width_px(disp_est_i, inner_i, _base_sz_l, has_fr_i, is_hs_i)

                # Group by measure to fit 2-4 chords/bar inside each bar without barline spillover
                by_meas: Dict[int, List[Dict[str, Any]]] = {}
                for it in harm_items:
                    by_meas.setdefault(int(it["m_idx"]), []).append(it)

                for m_i_l, m_list in by_meas.items():
                    rel_m_l = m_i_l - sys_lay.measure_start
                    if not (0 <= rel_m_l < len(staff_bar_x[s_idx])):
                        continue
                    bx0_m_l = staff_bar_x[s_idx][rel_m_l - 1] if rel_m_l > 0 else sys_lay.bar_x_bounds[rel_m_l][0]
                    bx1_m_l = staff_bar_x[s_idx][rel_m_l]
                    left_off = 0.25 * sp
                    min_x0_m = min(float(m_list[0]["x"]) - left_off, bx0_m_l + sp * 0.25)
                    max_x1_m = bx1_m_l - sp * 0.16
                    avail_m = max(sp * 1.5, max_x1_m - min_x0_m)
                    sum_w_m = sum(float(it["harm_w_px"]) for it in m_list)
                    req_m = sum_w_m + min_gap * max(0, len(m_list) - 1)
                    if req_m > avail_m and sum_w_m > 1e-3:
                        sc = float(np.clip((avail_m - min_gap * max(0, len(m_list) - 1)) / sum_w_m, 0.76, 1.0))
                        for it in m_list:
                            it["harm_scale"] = sc
                            it["harm_w_px"] = _estimate_harmony_box_width_px(
                                it["harm_disp_est"], it["harm_inner"], _base_sz_l * sc,
                                it["harm_has_fr"], it["harm_is_hs"],
                            )

                    # Forward non-overlapping pass inside measure
                    cur_x0s = [float(it["x"]) - 0.25 * sp * float(it["harm_scale"]) for it in m_list]
                    cur_x0s[0] = max(cur_x0s[0], min_x0_m)
                    for idx_c in range(1, len(m_list)):
                        prev_end = cur_x0s[idx_c - 1] + float(m_list[idx_c - 1]["harm_w_px"]) + min_gap
                        if cur_x0s[idx_c] < prev_end:
                            cur_x0s[idx_c] = prev_end
                    # Backward pull inside measure if right edge overflows bx1_m_l
                    overflow_r = (cur_x0s[-1] + float(m_list[-1]["harm_w_px"])) - max_x1_m
                    if overflow_r > 0.0:
                        cur_x0s[-1] -= overflow_r
                        for idx_c in range(len(m_list) - 2, -1, -1):
                            max_allowed = cur_x0s[idx_c + 1] - float(m_list[idx_c]["harm_w_px"]) - min_gap
                            if cur_x0s[idx_c] > max_allowed:
                                cur_x0s[idx_c] = max_allowed
                        if cur_x0s[0] < min_x0_m:
                            cur_x0s[0] = min_x0_m
                            for idx_c in range(1, len(m_list)):
                                cur_x0s[idx_c] = max(
                                    cur_x0s[idx_c],
                                    cur_x0s[idx_c - 1] + float(m_list[idx_c - 1]["harm_w_px"]) + min_gap,
                                )
                    for it, nx0 in zip(m_list, cur_x0s):
                        it["x"] = nx0 + 0.25 * sp * float(it["harm_scale"])

                # Cross-bar monotonic clearance pass across the whole system
                prev_end_sys: Optional[float] = None
                for it in harm_items:
                    sc = float(it["harm_scale"])
                    x0_cur = float(it["x"]) - 0.25 * sp * sc
                    if prev_end_sys is not None and x0_cur < prev_end_sys + min_gap:
                        x0_cur = prev_end_sys + min_gap
                        it["x"] = x0_cur + 0.25 * sp * sc
                    prev_end_sys = x0_cur + float(it["harm_w_px"])

            _layout_system_chords_single_row(pending_above_items)

            def _abv_min_y(x0_s: float, x1_s: float) -> float:
                if not _use_sys0_hdr_boxes or not _hdr_prose_boxes:
                    return sky_min_y
                _ov_hdr = [
                    float(pb["y1"])
                    for pb in _hdr_prose_boxes
                    if float(pb["x1"]) > x0_s - sp and float(pb["x0"]) < x1_s + sp
                ]
                if _ov_hdr:
                    return max(sky_min_y, max(_ov_hdr) + 0.8 * sp)
                return max(sky_min_y, min(float(pb["y1"]) for pb in _hdr_prose_boxes) + 0.8 * sp)

            def _render_navigation_item(item: Dict[str, Any], *, place_above: bool) -> None:
                nx_nav, nav, m_i_nav = item["x"], item["nav"], item["m_idx"]
                nav_kind = str(getattr(nav, "kind", "") or "").strip().lower()
                if nav_kind not in ("segno", "coda"):
                    return
                _nav_arch = style.get("navigation_archetype")
                _n_hw = sp * 1.12 if _nav_arch in ("boxed_nav_glyph", "circled_segno_target_coda") else (sp * 0.98 if nav_kind == "coda" else sp * 0.85)
                _n_hh = sp * 1.35 if _nav_arch in ("boxed_nav_glyph", "circled_segno_target_coda") else (sp * 1.25 if nav_kind == "coda" else sp * 1.15)
                if place_above:
                    base_y_bot_n = float(y_fn_2(nx_nav, staff_top_off_s)) - sp * 0.90
                    y_bot_n = skyline.place_above(
                        nx_nav - _n_hw, nx_nav + _n_hw, 2.0 * _n_hh, base_y_bot_n, pad=sp * 0.25,
                        min_y=_abv_min_y(nx_nav - _n_hw, nx_nav + _n_hw), vpad=sp * 0.20,
                    )
                    ny_nav = y_bot_n - _n_hh
                else:
                    base_y_top_n = float(y_fn_2(nx_nav, staff_bot_off_s)) + sp * 0.90
                    y_top_n = skyline.place_below(
                        nx_nav - _n_hw, nx_nav + _n_hw, 2.0 * _n_hh, base_y_top_n, pad=sp * 0.25,
                        max_y=sky_max_y, vpad=sp * 0.20,
                    )
                    ny_nav = y_top_n + _n_hh
                expressive_glyphs.draw_navigation_glyph(
                    canvas, nav.kind, nx_nav, ny_nav, sp, ink_rgb, style, np_rng, archetype=_nav_arch,
                )
                if prose_boxes is not None:
                    _nbx0 = max(0.0, nx_nav - _n_hw)
                    _nby0 = max(0.0, ny_nav - _n_hh)
                    _nbx1 = min(float(page_w), nx_nav + _n_hw)
                    _nby1 = min(float(page_h), ny_nav + _n_hh)
                    if _nbx1 > _nbx0 and _nby1 > _nby0:
                        prose_boxes.append(
                            {
                                "x0": round(float(_nbx0), 2),
                                "y0": round(float(_nby0), 2),
                                "x1": round(float(_nbx1), 2),
                                "y1": round(float(_nby1), 2),
                                "class_name": "navigation_mark",
                                "orientation_deg": 0.0,
                                "text": str(nav.kind),
                                "sys_idx": int(sys_lay.system_index),
                                "measure_idx": int(m_i_nav),
                                "part_index": int(st_lay.part_index),
                            }
                        )

            def _render_pedal_item(item: Dict[str, Any], *, place_above: bool) -> None:
                px0, px1 = item["px0"], item["px1"]
                p_starts_here, p_ends_here = item["p_starts_here"], item["p_ends_here"]
                ped = item["ped"]
                _ac_pd = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
                _mj_pd = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
                _pd_dy0 = float(np_rng.uniform(-0.10, 0.10)) * sp * _ac_pd if _ac_pd > 1e-4 else 0.0
                _pd_bow = float(np_rng.uniform(-0.14, 0.14)) * sp * _ac_pd if _ac_pd > 1e-4 else (
                    float(np_rng.uniform(-0.04, 0.04)) * sp if _mj_pd > 1e-4 else 0.0
                )
                _pd_dy1 = (
                    float(np_rng.uniform(-0.10, 0.10)) * sp * _ac_pd
                    if _ac_pd > 1e-4
                    else (float(np_rng.uniform(-0.05, 0.05)) * sp if _mj_pd > 1e-4 else 0.0)
                )
                if place_above:
                    base_y_bot_pd = float(y_fn_2(0.5 * (px0 + px1), staff_top_off_s)) - sp * 1.35
                    y_bot_pd = skyline.place_above(
                        px0 - sp * 0.35, px1 + sp * 0.25, sp * 1.35, base_y_bot_pd, pad=sp * 0.25,
                        min_y=_abv_min_y(px0 - sp * 0.35, px1 + sp * 0.25), vpad=sp * 0.20,
                    )
                    py = max(sp * 1.1, y_bot_pd - sp * 0.65 + _pd_dy0)
                    hk_dy = sp * 0.65
                else:
                    base_y_top_pd = float(y_fn_2(0.5 * (px0 + px1), staff_bot_off_s)) + sp * 1.45
                    y_top_pd = skyline.place_below(
                        px0 - sp * 0.35, px1 + sp * 0.25, sp * 1.35, base_y_top_pd, pad=sp * 0.25, max_y=sky_max_y, vpad=sp * 0.20
                    )
                    py = min(float(page_h) - sp * 1.1, y_top_pd + sp * 0.85 + _pd_dy0)
                    hk_dy = -sp * 0.65
                ped_w = max(0.85, sp * 0.11)
                ped_mode = str(style.get("pedal_style") or "").strip().lower()
                _rosette_prob = float(np.clip(style.get("ornate_pedal_rosette_prob", 0.0) or 0.0, 0.0, 1.0))
                _use_ornate_rosette = (
                    ped_mode == "ornate_rosette"
                    or (
                        ped_mode not in ("pure_bracket", "retake_notch", "dashed_bracket")
                        and _rosette_prob > 0.0
                        and float(np_rng.random()) < _rosette_prob
                    )
                )
                if _use_ornate_rosette:
                    if p_starts_here:
                        ped_lbl = (
                            "Sost."
                            if ped.kind == "sostenuto"
                            else ("una corda" if ped.kind == "una-corda" else "Ped.")
                        )
                        _draw_handwritten_text(
                            canvas, stroke_engine, ped_lbl, px0 - sp * 0.25, py + sp * 0.15,
                            sp * 0.90, ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp,
                            prose_boxes=prose_boxes, prose_class="pedal_text",
                            sys_idx=sys_lay.system_index,
                            measure_idx=(ped.start_measure if p_starts_here else m_lo),
                            part_index=st_lay.part_index,
                        )
                    if p_ends_here:
                        expressive_glyphs.draw_ornate_pedal_rosette(
                            canvas, px1, py + _pd_dy1 - sp * 0.08, sp, ink_rgb, style, np_rng
                        )
                        layer3_counts["ornate_pedal_rosettes"] += 1
                    return
                if ped_mode in ("pure_bracket", "retake_notch", "dashed_bracket"):
                    if p_starts_here:
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[px0, py + hk_dy], [px0, py]], dtype=np.float64),
                            ink_rgb, ped_w, style, kind="volta",
                        )
                    span_w_p = max(1.0, px1 - px0)
                    if ped_mode == "retake_notch" and span_w_p >= sp * 2.2:
                        n_notches = 1 if span_w_p < sp * 8.0 else 2
                        notch_w = min(sp * 0.65, span_w_p * 0.14)
                        notch_h = hk_dy * (0.55 / 0.65)
                        pts_ped: List[List[float]] = [[px0, py]]
                        for ni in range(n_notches):
                            frac_n = (ni + 1) / float(n_notches + 1)
                            nx_c = px0 + frac_n * span_w_p
                            ny_c = py + frac_n * _pd_dy1 + 4.0 * frac_n * (1.0 - frac_n) * _pd_bow
                            pts_ped.append([nx_c - 0.5 * notch_w, ny_c])
                            pts_ped.append([nx_c, ny_c + notch_h])
                            pts_ped.append([nx_c + 0.5 * notch_w, ny_c])
                        pts_ped.append([px1, py + _pd_dy1])
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array(pts_ped, dtype=np.float64), ink_rgb, ped_w, style, kind="volta",
                        )
                    elif ped_mode == "dashed_bracket":
                        dash_len = max(sp * 0.55, 4.0)
                        gap_len = max(sp * 0.40, 3.0)
                        cur_x_p = px0
                        while cur_x_p < px1 - 1.0:
                            seg_x1 = min(px1, cur_x_p + dash_len)
                            t0_p = (cur_x_p - px0) / span_w_p
                            t1_p = (seg_x1 - px0) / span_w_p
                            y0_p = py + t0_p * _pd_dy1 + 4.0 * t0_p * (1.0 - t0_p) * _pd_bow
                            y1_p = py + t1_p * _pd_dy1 + 4.0 * t1_p * (1.0 - t1_p) * _pd_bow
                            stroke_engine.draw_calligraphic_polyline(
                                canvas, np.array([[cur_x_p, y0_p], [seg_x1, y1_p]], dtype=np.float64),
                                ink_rgb, ped_w, style, kind="volta",
                            )
                            cur_x_p = seg_x1 + gap_len
                    else:
                        stroke_engine.draw_calligraphic_polyline(
                            canvas,
                            np.array([
                                [px0, py],
                                [0.5 * (px0 + px1), py + 0.5 * _pd_dy1 + _pd_bow],
                                [px1, py + _pd_dy1],
                            ], dtype=np.float64),
                            ink_rgb, ped_w, style, kind="volta",
                        )
                    if p_ends_here:
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[px1, py + _pd_dy1], [px1, py + _pd_dy1 + hk_dy]], dtype=np.float64),
                            ink_rgb, ped_w, style, kind="volta",
                        )
                    return
                line_x0 = px0
                if getattr(ped, "sign", True) and p_starts_here:
                    ped_lbl = (
                        "Sost."
                        if ped.kind == "sostenuto"
                        else ("una corda" if ped.kind == "una-corda" else "Ped.")
                    )
                    line_x0 = _draw_handwritten_text(
                        canvas, stroke_engine, ped_lbl, px0 - sp * 0.25, py + sp * 0.15,
                        sp * 0.90, ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp,
                        prose_boxes=prose_boxes, prose_class="pedal_text",
                        sys_idx=sys_lay.system_index,
                        measure_idx=(ped.start_measure if p_starts_here else m_lo),
                        part_index=st_lay.part_index,
                    ) + sp * 0.25
                if getattr(ped, "line", True):
                    if line_x0 < px1 - sp * 0.15:
                        stroke_engine.draw_calligraphic_polyline(
                            canvas,
                            np.array([
                                [line_x0, py],
                                [0.5 * (line_x0 + px1), py + 0.5 * _pd_dy1 + _pd_bow],
                                [px1, py + _pd_dy1],
                            ], dtype=np.float64),
                            ink_rgb, ped_w, style, kind="volta",
                        )
                    if p_ends_here:
                        _pd_hk_dx = float(np_rng.uniform(-0.08, 0.08)) * sp * _ac_pd if _ac_pd > 1e-4 else 0.0
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[px1, py + _pd_dy1], [px1 + _pd_hk_dx, py + _pd_dy1 + hk_dy]], dtype=np.float64),
                            ink_rgb, ped_w, style, kind="volta",
                        )
                elif getattr(ped, "sign", True) and p_ends_here:
                    _draw_handwritten_text(
                        canvas, stroke_engine, "*", px1 - sp * 0.25, py + sp * 0.15,
                        sp * 0.95, ink_rgb, style, np_rng, italic=False, preserve_case=True, sp=sp,
                        prose_boxes=prose_boxes, prose_class="pedal_text",
                        sys_idx=sys_lay.system_index,
                        measure_idx=ped.end_measure,
                        part_index=st_lay.part_index,
                    )

            def _render_above_item(item: Dict[str, Any]) -> None:
                ik = item["kind"]
                if ik == "trill_line":
                    tx0_w, tx1_w = item["tx0_w"], item["tx1_w"]
                    n_cyc_w = max(3, int(round((tx1_w - tx0_w) / (sp * 0.52))))
                    n_pts_w = n_cyc_w * 8 + 1
                    xs_w = np.linspace(tx0_w, tx1_w, n_pts_w)
                    raw_ys_w = [max(sp * 1.15, float(y_fn_2(float(xw), staff_top_off_s)) - sp * 1.45) for xw in xs_w]
                    base_y_bot_w = float(max(raw_ys_w)) + sp * 0.35
                    min_y_w = _abv_min_y(tx0_w, tx1_w)
                    placed_bot_w = skyline.place_above(
                        tx0_w, tx1_w, sp * 0.72, base_y_bot_w, pad=sp * 0.20, min_y=min_y_w, vpad=sp * 0.18
                    )
                    shift_w = (placed_bot_w - sp * 0.36) - float(np.mean(raw_ys_w))
                    y_curve_w = np.array([max(min_y_w + sp * 0.35, yv + shift_w) for yv in raw_ys_w], dtype=np.float64)
                    ys_w = y_curve_w + sp * 0.24 * np.sin(np.linspace(0.0, n_cyc_w * 2.0 * math.pi, n_pts_w))
                    stroke_engine.draw_calligraphic_polyline(
                        canvas, np.column_stack((xs_w, ys_w)), ink_rgb, max(1.3, sp * 0.16), style, kind="articulation"
                    )
                elif ik == "ottava":
                    ox0, ox1 = item["ox0"], item["ox1"]
                    ot = item["ot"]
                    starts_here, ends_here = item["starts_here"], item["ends_here"]
                    _ac_ot = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
                    _mj_ot = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
                    _ot_dy0 = float(np_rng.uniform(-0.10, 0.10)) * sp * _ac_ot if _ac_ot > 1e-4 else 0.0
                    _ot_bow = float(np_rng.uniform(-0.14, 0.14)) * sp * _ac_ot if _ac_ot > 1e-4 else (
                        float(np_rng.uniform(-0.05, 0.05)) * sp if _mj_ot > 1e-4 else 0.0
                    )
                    _ot_slope = (
                        float(np_rng.uniform(-0.020, 0.020)) * _ac_ot
                        if _ac_ot > 1e-4
                        else (float(np_rng.uniform(-0.010, 0.010)) if _mj_ot > 1e-4 else 0.0)
                    )
                    base_y_bot_o = float(y_fn_2(0.5 * (ox0 + ox1), staff_top_off_s)) - sp * 1.15
                    y_bot_o = skyline.place_above(
                        ox0 - sp * 0.30, ox1 + sp * 0.10, sp * 1.30, base_y_bot_o, pad=sp * 0.25,
                        min_y=_abv_min_y(ox0 - sp * 0.30, ox1 + sp * 0.10), vpad=sp * 0.20,
                    )
                    oy = y_bot_o - sp * 0.68 + _ot_dy0
                    ot_label = ("15ma" if ot.kind == "down" else "15mb") if ot.size >= 15 else ("8va" if ot.kind == "down" else "8vb")
                    text_end_x = _draw_handwritten_text(
                        canvas, stroke_engine, ot_label, ox0 - sp * 0.25, oy + sp * 0.28, sp * 0.88,
                        ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp,
                        prose_boxes=prose_boxes, prose_class="ottava_label",
                        sys_idx=sys_lay.system_index, measure_idx=(ot.start_measure if starts_here else m_lo),
                        part_index=st_lay.part_index,
                    )
                    dash_x = text_end_x + sp * 0.22
                    dash_x0 = dash_x
                    dash_span = max(sp, ox1 - dash_x0)
                    dash_len, gap_len, ot_w = sp * 0.55, sp * 0.42, max(0.85, sp * 0.11)

                    def _ot_y_abv(px: float, _oy: float = oy, _dx0: float = dash_x0, _dsp: float = dash_span, _sl: float = _ot_slope, _bw: float = _ot_bow) -> float:
                        u = float(np.clip((px - _dx0) / _dsp, 0.0, 1.0))
                        dy_sl = float(np.clip((px - _dx0) * _sl, -0.18 * sp, 0.18 * sp))
                        return _oy + dy_sl + _bw * 4.0 * u * (1.0 - u)

                    while dash_x < ox1 - sp * 0.15:
                        seg_x1 = min(ox1, dash_x + dash_len)
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[dash_x, _ot_y_abv(dash_x)], [seg_x1, _ot_y_abv(seg_x1)]], dtype=np.float64),
                            ink_rgb, ot_w, style, kind="volta",
                        )
                        dash_x += dash_len + gap_len
                    if ends_here:
                        oy_end = _ot_y_abv(ox1)
                        hook_y = oy_end + sp * 0.72
                        hk_tilt_dx = float(np_rng.uniform(-0.08, 0.08)) * sp * _ac_ot if _ac_ot > 1e-4 else 0.0
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[ox1, oy_end], [ox1 + hk_tilt_dx, hook_y]], dtype=np.float64),
                            ink_rgb, ot_w, style, kind="volta",
                        )
                elif ik == "hairpin":
                    hx0, hx1, hp = item["hx0"], item["hx1"], item["hp"]
                    base_y_bot_hp = float(y_fn_2(0.5 * (hx0 + hx1), staff_top_off_s)) - sp * 1.10
                    y_bot_hp = skyline.place_above(
                        hx0, hx1, sp * 1.35, base_y_bot_hp, pad=sp * 0.20, min_y=_abv_min_y(hx0, hx1), vpad=sp * 0.20
                    )
                    hy = y_bot_hp - sp * 0.68
                    _draw_hairpin(
                        canvas, stroke_engine, hp.kind, hx0, hx1, hy, sp, ink_rgb, style,
                        np_rng=np_rng, niente=bool(getattr(hp, "niente", False)),
                    )
                elif ik == "dynamic":
                    dx, dyn = item["x"], item["dyn"]
                    w_d = max(sp * 1.4, len(str(dyn.text).strip()) * sp * 0.95)
                    base_y_bot_d = float(y_fn_2(dx, staff_top_off_s)) - sp * 1.05
                    y_bot_d = skyline.place_above(
                        dx - 0.5 * w_d, dx + 0.5 * w_d, sp * 1.45, base_y_bot_d, pad=sp * 0.25,
                        min_y=_abv_min_y(dx - 0.5 * w_d, dx + 0.5 * w_d), vpad=sp * 0.20,
                    )
                    dy = y_bot_d - sp * 0.70
                    _draw_dynamic_marking(canvas, stroke_engine, dyn.text, dx, dy, sp, ink_rgb, style, np_rng)
                elif ik == "navigation":
                    _render_navigation_item(item, place_above=True)
                elif ik == "pedal":
                    _render_pedal_item(item, place_above=True)
                elif ik == "inst_change":
                    ix_ic, ic_txt, m_i_ic = item["x"], item["text"], item["m_idx"]
                    sz_ic = max(11.0, sp * 0.95)
                    w_ic = max(sp * 1.2, _est_txt_width(ic_txt, sz_ic, preserve_case=False) + sp * 0.30)
                    base_y_bot_ic = float(y_fn_2(ix_ic, staff_top_off_s)) - sp * 1.05
                    y_bot_ic = skyline.place_above(
                        ix_ic, ix_ic + w_ic, sz_ic * 1.30, base_y_bot_ic, pad=sp * 0.20,
                        min_y=_abv_min_y(ix_ic, ix_ic + w_ic), vpad=sp * 0.20,
                    )
                    iy_ic = y_bot_ic - 0.30 * sz_ic
                    _draw_handwritten_text(
                        canvas, stroke_engine, ic_txt, ix_ic, iy_ic, sz_ic, ink_rgb, style, np_rng,
                        italic=True, sp=sp, prose_boxes=prose_boxes, prose_class="part_label",
                        sys_idx=sys_lay.system_index, measure_idx=m_i_ic, part_index=st_lay.part_index,
                    )
                elif ik == "harmony":
                    hx, harm, m_i_h = item["x"], item["harm"], item["m_idx"]
                    h_parens_s = bool(getattr(harm, "parentheses", False))
                    disp_h = item.get("harm_disp") or _format_chord_shorthand_dialect(harm.text, _chord_dialect_s, variant=_chord_variant_s)
                    inner_h = item.get("harm_inner") or (disp_h[1:-1].strip() if (disp_h.startswith("(") and disp_h.endswith(")") and len(disp_h) > 2) else disp_h)
                    disp_h_est = item.get("harm_disp_est") or (f"({disp_h})" if (h_parens_s and not (disp_h.startswith("(") and disp_h.endswith(")"))) else disp_h)
                    h_scale_s = float(item.get("harm_scale", 1.0))
                    _is_jazz_h = (
                        _script_mode_s == "jazz_copyist"
                        or str(style.get("chord_font_style") or "").strip().lower() == "jazz"
                    )
                    _h_sz_est = sp * (1.22 if _is_jazz_h else 1.12) * h_scale_s
                    has_fr = bool(item.get("harm_has_fr", getattr(harm, "frame", None) is not None))
                    is_horiz_slash_h = bool(item.get("harm_is_hs", (_chord_slash_layout_s == "horizontal_bar") and bool(_TRAILING_BASS_RE.search(disp_h))))
                    is_diag_slash_h = (
                        inner_h.strip() != "/"
                        and not is_horiz_slash_h
                        and _chord_slash_layout_s != "inline"
                        and "/" in disp_h_est
                        and expressive_glyphs.is_jazz_realbook_chord_style(style)
                        and expressive_glyphs.split_slash_bass_chord(disp_h_est) is not None
                    )
                    is_stacked_slash_h = is_horiz_slash_h or is_diag_slash_h
                    w_h = float(item.get("harm_w_px") or _estimate_harmony_box_width_px(disp_h_est, inner_h, _h_sz_est, has_fr, is_horiz_slash_h))
                    vm_h = volta_meta_by_m.get(m_i_h) if s_idx == 0 else None
                    is_nested_h = bool(
                        vm_h is not None
                        and not has_fr
                        and vm_h["is_nested_chord"]
                    )
                    if is_nested_h and vm_h is not None and m_i_h == vm_h["vb"].start_measure:
                        v_lbl_w_h = max(sp * 0.85, _est_txt_width(str(vm_h["vb"].text or "1."), sp * 0.78, preserve_case=True) + sp * 0.22)
                        v_lbl_x1_h = vm_h["vx0"] + sp * 0.45 + v_lbl_w_h
                        if hx - sp * 0.25 * h_scale_s < v_lbl_x1_h + sp * 0.35:
                            next_h_xs = [
                                float(it2["x"])
                                for it2 in pending_above_items
                                if it2.get("kind") == "harmony"
                                and it2.get("m_idx") == m_i_h
                                and float(it2.get("x", 0.0)) > hx + sp * 0.25
                            ]
                            next_hx = min(next_h_xs) if next_h_xs else None
                            target_hx = v_lbl_x1_h + sp * 0.62
                            max_hx = float(vm_h["bx1"]) - w_h - sp * 0.25
                            if next_hx is not None:
                                max_hx = min(max_hx, next_hx - w_h - sp * 0.45)
                            if target_hx > hx and target_hx <= max_hx:
                                hx = target_hx

                    hx0_b = min(hx - sp * 0.35, hx + sp * 0.5 - sp * 1.3) if has_fr else (hx - sp * 0.25 * h_scale_s)
                    hx1_b = max(hx - sp * 0.25 * h_scale_s + w_h, hx + sp * 0.5 + sp * 1.3) if has_fr else (hx0_b + w_h)
                    h_box_h = sp * (5.60 if (has_fr and is_stacked_slash_h) else (5.10 if has_fr else (2.55 if is_stacked_slash_h else 1.85)))
                    base_y_bot_h = float(y_fn_2(hx, staff_top_off_s)) - sp * (1.42 if is_nested_h else 1.55)
                    y_bot_h = skyline.place_above(
                        hx0_b, hx1_b, h_box_h, base_y_bot_h, pad=sp * 0.08, min_y=_abv_min_y(hx0_b, hx1_b), vpad=sp * 0.25
                    )
                    if is_nested_h and vm_h is not None:
                        vm_h["nested_chords"].append((hx0_b, hx1_b, y_bot_h - h_box_h, y_bot_h))
                        if vm_h["use_stub"] and hx0_b < vm_h["vx1_full"] - sp * 1.2:
                            vm_h["vx1"] = min(vm_h["vx1_full"], max(vm_h["vx1"], hx1_b + sp * 0.45))
                    hy = y_bot_h - sp * (0.95 if is_stacked_slash_h else 0.35)
                    _draw_harmony_symbol(
                        canvas, stroke_engine, harm.text, hx, hy, sp, ink_rgb, style, np_rng,
                        prose_boxes=prose_boxes, sys_idx=sys_lay.system_index, measure_idx=m_i_h, part_index=st_lay.part_index,
                        parentheses=h_parens_s, size_scale=h_scale_s,
                    )
                    layer3_counts["harmonies"] += 1
                    if has_fr:
                        f_ybot = hy - sp * 1.35
                        glyph_variants.draw_chord_frame(
                            canvas, harm.frame, hx + sp * 0.5, f_ybot, sp, ink_rgb, style, np_rng
                        )
                        layer3_counts["chord_frames"] += 1
                elif ik == "tempo":
                    tx, tmp, m_i_t = item["x"], item["tmp"], item["m_idx"]
                    lane_key = item["lane_key"]
                    draw_tx = tx - sp * 0.3
                    if lane_key in _tempo_end_by_lane_beat_abv:
                        draw_tx = max(draw_tx, _tempo_end_by_lane_beat_abv[lane_key] + 0.8 * sp)
                    has_met = bool(_METRONOME_RE.search(tmp.text))
                    extra_met = sp * 1.5 if has_met else 0.0
                    w_tmp = max(sp * 1.4, _est_txt_width(tmp.text, sp * 1.05, preserve_case=False) + extra_met + sp * 0.45)
                    h_tmp = sp * (2.60 if has_met else 1.50)
                    base_y_bot_t = float(y_fn_2(draw_tx, staff_top_off_s)) - sp * 1.45
                    y_bot_t = skyline.place_above(
                        draw_tx, draw_tx + w_tmp, h_tmp, base_y_bot_t, pad=sp * 0.20,
                        min_y=_abv_min_y(draw_tx, draw_tx + w_tmp), vpad=sp * 0.25,
                    )
                    ty = y_bot_t - sp * 0.38
                    _tmp_kind = str(getattr(tmp, "kind", "tempo") or "tempo").strip().lower()
                    _tmp_prose_cls = (
                        "expression_text"
                        if (_tmp_kind in ("words", "other") and not _METRONOME_RE.search(tmp.text))
                        else "tempo_marking"
                    )
                    _end_tx = _draw_tempo_marking(
                        canvas, stroke_engine, glyph_variants, tmp.text, draw_tx, ty, sp, ink_rgb, style, np_rng,
                        italic=False, bold=True, prose_boxes=prose_boxes, prose_class=_tmp_prose_cls,
                        sys_idx=sys_lay.system_index, measure_idx=m_i_t, part_index=st_lay.part_index,
                    )
                    _tempo_end_by_lane_beat_abv[lane_key] = _end_tx
                elif ik == "rehearsal":
                    rx, reh, m_i_r = item["x"], item["reh"], item["m_idx"]
                    sz_r = sp * 1.18
                    w_r = max(sp * 1.15, _est_txt_width(reh.text, sz_r, preserve_case=False))
                    rx_pad, ry_pad = sp * 0.42, sp * 0.35
                    rx_sky_pad = rx_pad + sp * 0.35
                    r_sky_x0 = rx - sp * 0.15 - rx_sky_pad
                    r_sky_x1 = rx - sp * 0.15 + w_r + rx_sky_pad
                    base_y_bot_r = float(y_fn_2(rx, staff_top_off_s)) - sp * 1.75
                    y_bot_r = skyline.place_above(
                        r_sky_x0, r_sky_x1,
                        sz_r * 1.65 + 2.0 * ry_pad, base_y_bot_r, pad=sp * 0.20,
                        min_y=_abv_min_y(r_sky_x0, r_sky_x1), vpad=sp * 0.25,
                    )
                    ry = y_bot_r - 0.38 * sz_r - ry_pad
                    _draw_rehearsal_mark(
                        canvas, stroke_engine, reh.text, getattr(reh, "enclosure", "rectangle"),
                        rx, ry, sp, ink_rgb, style, np_rng, prose_boxes=prose_boxes,
                        above_harm_xs=None, sys_idx=sys_lay.system_index, measure_idx=m_i_r, part_index=st_lay.part_index,
                    )
                    layer3_counts["rehearsals"] += 1
                elif ik == "figured_bass":
                    fx, fb, m_i_fb = item["x"], item["fb"], item["m_idx"]
                    n_rows_fb = max(1, len(fb.figures))
                    sz_fb = sp * 0.88
                    w_fb = sp * (2.25 if fb.extend else 1.0)
                    h_fb = 0.95 * sz_fb + max(0, n_rows_fb - 1) * (sp * 1.12) + 0.30 * sz_fb
                    base_y_bot_fb = float(y_fn_2(fx, staff_top_off_s)) - sp * 1.55
                    y_bot_fb = skyline.place_above(
                        fx - sp * 0.30, fx + w_fb, h_fb, base_y_bot_fb, pad=sp * 0.20,
                        min_y=_abv_min_y(fx - sp * 0.30, fx + w_fb), vpad=sp * 0.20,
                    )
                    fy = y_bot_fb - max(0, n_rows_fb - 1) * (sp * 1.12) - 0.30 * sz_fb
                    _draw_figured_bass(
                        canvas, stroke_engine, fb.figures, bool(fb.extend), fx, fy, sp, ink_rgb, style, np_rng,
                        prose_boxes=prose_boxes, sys_idx=sys_lay.system_index, measure_idx=m_i_fb, part_index=st_lay.part_index,
                    )
                    layer3_counts["figured_bass"] += 1

            for item in pending_above_items:
                if _above_order.get(item["kind"], 99) < 8:
                    _render_above_item(item)

            # Grouped Volta brackets (top staff of system) placed AFTER chords/tempos and BEFORE rehearsals
            if pending_voltas:
                refreshed_voltas: List[Tuple[int, float, float, Any]] = []
                for v_m, v_x0, v_x1, v_b in pending_voltas:
                    vm_u = volta_meta_by_m.get(v_m)
                    refreshed_voltas.append((v_m, v_x0, float(vm_u["vx1"]) if vm_u is not None else v_x1, v_b))
                volta_groups: List[List[Tuple[int, float, float, Any]]] = []
                for v_entry in refreshed_voltas:
                    v_m, v_x0, v_x1, v_b = v_entry
                    if (
                        volta_groups
                        and volta_groups[-1][-1][0] + 1 == v_m
                        and volta_groups[-1][-1][3].start_measure == v_b.start_measure
                        and volta_groups[-1][-1][3].end_measure == v_b.end_measure
                        and volta_groups[-1][-1][3].text == v_b.text
                    ):
                        volta_groups[-1].append(v_entry)
                    else:
                        volta_groups.append([v_entry])
                for v_grp in volta_groups:
                    gx0 = min(it[1] for it in v_grp)
                    gx1 = max(it[2] for it in v_grp)
                    min_y_v = _abv_min_y(gx0, gx1)
                    staff_top_v = min(float(y_fn_2(gx0, staff_top_off_s)), float(y_fn_2(gx1, staff_top_off_s)))
                    v_meta0 = volta_meta_by_m.get(v_grp[0][0])
                    v_b0 = v_grp[0][3]
                    nested_chords_grp: List[Tuple[float, float, float, float]] = []
                    for _vm_i, _, _, _ in v_grp:
                        _vm_d = volta_meta_by_m.get(_vm_i)
                        if _vm_d is not None and _vm_d["nested_chords"]:
                            nested_chords_grp.extend(_vm_d["nested_chords"])
                    nested_active = bool(v_meta0 is not None and v_meta0["is_nested_chord"] and nested_chords_grp)

                    lbl_sz_v = sp * 0.80
                    lbl_w_v = max(sp * 0.85, _est_txt_width(str(v_b0.text or "1."), lbl_sz_v, preserve_case=True) + sp * 0.24)
                    lbl_x0_v = gx0 + sp * 0.26
                    lbl_x1_v = gx0 + sp * 0.45 + lbl_w_v

                    hook_h_sp_v: Optional[float] = None
                    if nested_active:
                        base_y_bot_roof = staff_top_v - sp * 2.40
                        y_bot_roof = skyline.query_above(
                            gx0, gx1, sp * 0.52, base_y_bot_roof, pad=sp * 0.12, min_y=min_y_v, vpad=sp * 0.14
                        )
                        vy_roof = y_bot_roof - sp * 0.46
                        base_y_bot_lbl = staff_top_v - sp * 1.75
                        y_bot_lbl = skyline.query_above(
                            lbl_x0_v - sp * 0.05, lbl_x1_v + sp * 0.08, sp * 1.08, base_y_bot_lbl,
                            pad=sp * 0.08, min_y=min_y_v, vpad=sp * 0.12,
                        )
                        vy_lbl = y_bot_lbl - sp * 1.02
                        vy_grp = max(min_y_v + sp * 0.08, min(vy_roof, vy_lbl))

                        hk_obs = [
                            b.y_top
                            for b in skyline._x_overlapping(gx0, gx0, pad=sp * 0.22)
                            if b.y_top > vy_grp + sp * 0.30
                        ]
                        obs_top_hk = min(hk_obs) if hk_obs else staff_top_v
                        max_ch_bot = max(ch[3] for ch in nested_chords_grp)
                        hook_bot = min(obs_top_hk - sp * 0.25, max(max_ch_bot - sp * 0.08, vy_grp + sp * 1.55))
                        hook_h_sp_v = float(np.clip((hook_bot - vy_grp) / max(1e-3, sp), 1.25, 2.25))

                        skyline.reserve(gx0, gx1, vy_grp - sp * 0.15, vy_grp + sp * 0.32)
                        skyline.reserve(lbl_x0_v, lbl_x1_v, vy_grp, vy_grp + sp * 1.08)
                        skyline.reserve(gx0 - sp * 0.22, gx0 + sp * 0.22, vy_grp, vy_grp + hook_h_sp_v * sp)
                    else:
                        base_y_bot_v = staff_top_v - sp * 1.85
                        y_bot_v = skyline.place_above(
                            gx0, gx1, sp * 1.45, base_y_bot_v, pad=sp * 0.20, min_y=min_y_v, vpad=sp * 0.25
                        )
                        vy_grp = max(min_y_v + sp * 0.15, y_bot_v - sp * 1.25)

                    for v_m, v_x0, v_x1, v_b in v_grp:
                        vm_m = volta_meta_by_m.get(v_m)
                        draw_r_hk = (
                            v_m == v_b.end_measure
                            and v_b.closed_right
                            and not bool(vm_m and (vm_m["use_stub"] or vm_m["force_open_right"]))
                        )
                        _draw_volta_bracket(
                            canvas=canvas,
                            stroke_mod=stroke_engine,
                            x0=v_x0,
                            x1=v_x1,
                            y_top=vy_grp,
                            label=v_b.text,
                            draw_left_hook=(v_m == v_b.start_measure),
                            draw_right_hook=draw_r_hk,
                            sp=sp,
                            ink_rgb=ink_rgb,
                            style=style,
                            np_rng=np_rng,
                            prose_boxes=prose_boxes,
                            sys_idx=sys_lay.system_index,
                            measure_idx=v_m,
                            part_index=st_lay.part_index,
                            hook_height_sp=hook_h_sp_v,
                        )

            for item in pending_above_items:
                if _above_order.get(item["kind"], 99) >= 8:
                    _render_above_item(item)

            # ------------------------------------------------------------------
            # Route Below-Staff Annotations & Unified Flat Lyrics via StaffSkyline.place_below(...)
            # ------------------------------------------------------------------
            _below_early_order = {"ottava": 0, "dynamic": 1, "hairpin": 2}
            _below_late_order = {"figured_bass": 0, "tempo": 1, "harmony": 2, "navigation": 3, "rehearsal": 4, "pedal": 5}
            early_below = sorted(
                [it for it in pending_below_items if it["kind"] in _below_early_order],
                key=lambda it: _below_early_order[it["kind"]],
            )
            late_below = sorted(
                [it for it in pending_below_items if it["kind"] in _below_late_order],
                key=lambda it: _below_late_order[it["kind"]],
            )
            _layout_system_chords_single_row(late_below)

            def _render_below_item(item: Dict[str, Any], tempo_end_map: Dict[Tuple[int, Tuple[str, float]], float]) -> None:
                ik = item["kind"]
                if ik == "ottava":
                    ox0, ox1 = item["ox0"], item["ox1"]
                    ot = item["ot"]
                    starts_here, ends_here = item["starts_here"], item["ends_here"]
                    _ac_ot = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
                    _mj_ot = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
                    _ot_dy0 = float(np_rng.uniform(-0.10, 0.10)) * sp * _ac_ot if _ac_ot > 1e-4 else 0.0
                    _ot_bow = float(np_rng.uniform(-0.14, 0.14)) * sp * _ac_ot if _ac_ot > 1e-4 else (
                        float(np_rng.uniform(-0.05, 0.05)) * sp if _mj_ot > 1e-4 else 0.0
                    )
                    _ot_slope = (
                        float(np_rng.uniform(-0.020, 0.020)) * _ac_ot
                        if _ac_ot > 1e-4
                        else (float(np_rng.uniform(-0.010, 0.010)) if _mj_ot > 1e-4 else 0.0)
                    )
                    base_y_top_o = float(y_fn_2(0.5 * (ox0 + ox1), staff_bot_off_s)) + sp * 1.35
                    y_top_o = skyline.place_below(
                        ox0 - sp * 0.30, ox1 + sp * 0.10, sp * 1.30, base_y_top_o, pad=sp * 0.25, max_y=sky_max_y, vpad=sp * 0.20
                    )
                    oy = y_top_o + sp * 0.65 + _ot_dy0
                    ot_label = ("15ma" if ot.kind == "down" else "15mb") if ot.size >= 15 else ("8va" if ot.kind == "down" else "8vb")
                    text_end_x = _draw_handwritten_text(
                        canvas, stroke_engine, ot_label, ox0 - sp * 0.25, oy + sp * 0.28, sp * 0.88,
                        ink_rgb, style, np_rng, italic=True, preserve_case=True, sp=sp,
                        prose_boxes=prose_boxes, prose_class="ottava_label",
                        sys_idx=sys_lay.system_index, measure_idx=(ot.start_measure if starts_here else m_lo),
                        part_index=st_lay.part_index,
                    )
                    dash_x = text_end_x + sp * 0.22
                    dash_x0 = dash_x
                    dash_span = max(sp, ox1 - dash_x0)
                    dash_len, gap_len, ot_w = sp * 0.55, sp * 0.42, max(0.85, sp * 0.11)

                    def _ot_y_blw(px: float, _oy: float = oy, _dx0: float = dash_x0, _dsp: float = dash_span, _sl: float = _ot_slope, _bw: float = _ot_bow) -> float:
                        u = float(np.clip((px - _dx0) / _dsp, 0.0, 1.0))
                        dy_sl = float(np.clip((px - _dx0) * _sl, -0.18 * sp, 0.18 * sp))
                        return _oy + dy_sl + _bw * 4.0 * u * (1.0 - u)

                    while dash_x < ox1 - sp * 0.15:
                        seg_x1 = min(ox1, dash_x + dash_len)
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[dash_x, _ot_y_blw(dash_x)], [seg_x1, _ot_y_blw(seg_x1)]], dtype=np.float64),
                            ink_rgb, ot_w, style, kind="volta",
                        )
                        dash_x += dash_len + gap_len
                    if ends_here:
                        oy_end = _ot_y_blw(ox1)
                        hook_y = oy_end - sp * 0.72
                        hk_tilt_dx = float(np_rng.uniform(-0.08, 0.08)) * sp * _ac_ot if _ac_ot > 1e-4 else 0.0
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, np.array([[ox1, oy_end], [ox1 + hk_tilt_dx, hook_y]], dtype=np.float64),
                            ink_rgb, ot_w, style, kind="volta",
                        )
                elif ik == "dynamic":
                    dx, dyn = item["x"], item["dyn"]
                    w_d = max(sp * 1.4, len(str(dyn.text).strip()) * sp * 0.95)
                    base_y_top_d = float(y_fn_2(dx, staff_bot_off_s)) + sp * 1.20
                    y_top_d = skyline.place_below(
                        dx - 0.5 * w_d, dx + 0.5 * w_d, sp * 1.45, base_y_top_d, pad=sp * 0.25, max_y=sky_max_y, vpad=sp * 0.20
                    )
                    dy = y_top_d + sp * 0.72
                    below_dyn_spans.append((dx, dy))
                    _draw_dynamic_marking(canvas, stroke_engine, dyn.text, dx, dy, sp, ink_rgb, style, np_rng)
                elif ik == "hairpin":
                    hx0, hx1, hp = item["hx0"], item["hx1"], item["hp"]
                    base_y_top_hp = float(y_fn_2(0.5 * (hx0 + hx1), staff_bot_off_s)) + sp * 1.25
                    y_top_hp = skyline.place_below(
                        hx0, hx1, sp * 1.35, base_y_top_hp, pad=sp * 0.20, max_y=sky_max_y, vpad=sp * 0.20
                    )
                    hy = y_top_hp + sp * 0.68
                    below_hp_spans.append((hx0, hx1, hy))
                    _draw_hairpin(
                        canvas, stroke_engine, hp.kind, hx0, hx1, hy, sp, ink_rgb, style,
                        np_rng=np_rng, niente=bool(getattr(hp, "niente", False)),
                    )
                elif ik == "figured_bass":
                    fx, fb, m_i_fb = item["x"], item["fb"], item["m_idx"]
                    n_rows_fb = max(1, len(fb.figures))
                    sz_fb = sp * 0.88
                    asc_fb = 0.95 * sz_fb
                    w_fb = sp * (2.25 if fb.extend else 1.0)
                    h_fb = asc_fb + max(0, n_rows_fb - 1) * (sp * 1.12) + 0.30 * sz_fb
                    base_y_top_fb = float(y_fn_2(fx, staff_bot_off_s)) + sp * 0.55
                    y_top_fb = skyline.place_below(
                        fx - sp * 0.30, fx + w_fb, h_fb, base_y_top_fb, pad=sp * 0.25, max_y=sky_max_y, vpad=sp * 0.20
                    )
                    fy = y_top_fb + asc_fb
                    _draw_figured_bass(
                        canvas, stroke_engine, fb.figures, bool(fb.extend), fx, fy, sp, ink_rgb, style, np_rng,
                        prose_boxes=prose_boxes, sys_idx=sys_lay.system_index, measure_idx=m_i_fb, part_index=st_lay.part_index,
                    )
                    layer3_counts["figured_bass"] += 1
                elif ik == "tempo":
                    tx, tmp, m_i_t = item["x"], item["tmp"], item["m_idx"]
                    lane_key = item["lane_key"]
                    draw_tx = tx - sp * 0.3
                    if lane_key in tempo_end_map:
                        draw_tx = max(draw_tx, tempo_end_map[lane_key] + 0.8 * sp)
                    has_met = bool(_METRONOME_RE.search(tmp.text))
                    extra_met = sp * 1.5 if has_met else 0.0
                    w_tmp = max(sp * 1.4, _est_txt_width(tmp.text, sp * 1.05, preserve_case=False) + extra_met + sp * 0.45)
                    h_tmp = sp * (2.55 if has_met else 1.45)
                    base_y_top_t = float(y_fn_2(draw_tx, staff_bot_off_s)) + sp * 1.15
                    y_top_t = skyline.place_below(
                        draw_tx, draw_tx + w_tmp, h_tmp, base_y_top_t, pad=sp * 0.25, max_y=sky_max_y, vpad=sp * 0.22
                    )
                    ty = y_top_t + sp * (2.20 if has_met else 1.05)
                    _tmp_kind = str(getattr(tmp, "kind", "tempo") or "tempo").strip().lower()
                    _tmp_prose_cls = (
                        "expression_text"
                        if (_tmp_kind in ("words", "other") and not _METRONOME_RE.search(tmp.text))
                        else "tempo_marking"
                    )
                    _end_tx = _draw_tempo_marking(
                        canvas, stroke_engine, glyph_variants, tmp.text, draw_tx, ty, sp, ink_rgb, style, np_rng,
                        italic=True, bold=False, prose_boxes=prose_boxes, prose_class=_tmp_prose_cls,
                        sys_idx=sys_lay.system_index, measure_idx=m_i_t, part_index=st_lay.part_index,
                    )
                    tempo_end_map[lane_key] = _end_tx
                elif ik == "harmony":
                    hx, harm, m_i_h = item["x"], item["harm"], item["m_idx"]
                    h_parens_s = bool(getattr(harm, "parentheses", False))
                    disp_h = item.get("harm_disp") or _format_chord_shorthand_dialect(harm.text, _chord_dialect_s, variant=_chord_variant_s)
                    inner_h = item.get("harm_inner") or (disp_h[1:-1].strip() if (disp_h.startswith("(") and disp_h.endswith(")") and len(disp_h) > 2) else disp_h)
                    disp_h_est = item.get("harm_disp_est") or (f"({disp_h})" if (h_parens_s and not (disp_h.startswith("(") and disp_h.endswith(")"))) else disp_h)
                    h_scale_s = float(item.get("harm_scale", 1.0))
                    _is_jazz_h = (
                        _script_mode_s == "jazz_copyist"
                        or str(style.get("chord_font_style") or "").strip().lower() == "jazz"
                    )
                    _h_sz_est = sp * (1.22 if _is_jazz_h else 1.12) * h_scale_s
                    has_fr = bool(item.get("harm_has_fr", getattr(harm, "frame", None) is not None))
                    is_horiz_slash_h = bool(item.get("harm_is_hs", (_chord_slash_layout_s == "horizontal_bar") and bool(_TRAILING_BASS_RE.search(disp_h))))
                    is_diag_slash_h = (
                        inner_h.strip() != "/"
                        and not is_horiz_slash_h
                        and _chord_slash_layout_s != "inline"
                        and "/" in disp_h_est
                        and expressive_glyphs.is_jazz_realbook_chord_style(style)
                        and expressive_glyphs.split_slash_bass_chord(disp_h_est) is not None
                    )
                    is_stacked_slash_h = is_horiz_slash_h or is_diag_slash_h
                    w_h = float(item.get("harm_w_px") or _estimate_harmony_box_width_px(disp_h_est, inner_h, _h_sz_est, has_fr, is_horiz_slash_h))
                    hx0_b = min(hx - sp * 0.35, hx + sp * 0.5 - sp * 1.3) if has_fr else (hx - sp * 0.25 * h_scale_s)
                    hx1_b = max(hx - sp * 0.25 * h_scale_s + w_h, hx + sp * 0.5 + sp * 1.3) if has_fr else (hx0_b + w_h)
                    h_box_h = sp * (5.50 if (has_fr and is_stacked_slash_h) else (5.00 if has_fr else (2.55 if is_stacked_slash_h else 1.60)))
                    base_y_top_h = float(y_fn_2(hx, staff_bot_off_s)) + sp * 1.25
                    y_top_h = skyline.place_below(
                        hx0_b, hx1_b, h_box_h, base_y_top_h, pad=sp * 0.08, max_y=sky_max_y, vpad=sp * 0.20
                    )
                    hy = y_top_h + sp * (1.70 if is_stacked_slash_h else 1.15)
                    _draw_harmony_symbol(
                        canvas, stroke_engine, harm.text, hx, hy, sp, ink_rgb, style, np_rng,
                        prose_boxes=prose_boxes, sys_idx=sys_lay.system_index, measure_idx=m_i_h, part_index=st_lay.part_index,
                        parentheses=h_parens_s, size_scale=h_scale_s,
                    )
                    layer3_counts["harmonies"] += 1
                    if has_fr:
                        f_ybot = hy + sp * 3.6
                        glyph_variants.draw_chord_frame(
                            canvas, harm.frame, hx + sp * 0.5, f_ybot, sp, ink_rgb, style, np_rng
                        )
                        layer3_counts["chord_frames"] += 1
                elif ik == "rehearsal":
                    rx, reh, m_i_r = item["x"], item["reh"], item["m_idx"]
                    sz_r = sp * 1.18
                    w_r = max(sp * 1.15, _est_txt_width(reh.text, sz_r, preserve_case=False))
                    rx_pad, ry_pad = sp * 0.42, sp * 0.32
                    base_y_top_r = float(y_fn_2(rx, staff_bot_off_s)) + sp * 1.45
                    y_top_r = skyline.place_below(
                        rx - sp * 0.15 - rx_pad, rx - sp * 0.15 + w_r + rx_pad,
                        sz_r * 1.50 + 2.0 * ry_pad, base_y_top_r, pad=sp * 0.25, max_y=sky_max_y, vpad=sp * 0.20,
                    )
                    ry = y_top_r + 1.05 * sz_r + ry_pad
                    _draw_rehearsal_mark(
                        canvas, stroke_engine, reh.text, getattr(reh, "enclosure", "rectangle"),
                        rx, ry, sp, ink_rgb, style, np_rng, prose_boxes=prose_boxes,
                        above_harm_xs=None, sys_idx=sys_lay.system_index, measure_idx=m_i_r, part_index=st_lay.part_index,
                    )
                    layer3_counts["rehearsals"] += 1
                elif ik == "navigation":
                    _render_navigation_item(item, place_above=False)
                elif ik == "pedal":
                    _render_pedal_item(item, place_above=False)

            _tempo_end_by_lane_beat_blw: Dict[Tuple[int, Tuple[str, float]], float] = {}
            for item in early_below:
                _render_below_item(item, _tempo_end_by_lane_beat_blw)

            # Unified Flat Per-System Lyric Baselines + Centered Inter-Syllable Hyphens
            if pending_lyrics:
                _in_hyphen_map = part_in_hyphen.setdefault(st_lay.part_index, {})
                _resolved_lyric_items: List[Dict[str, Any]] = []
                _verses_seen: set[int] = set()
                _verse_x_bounds: Dict[int, List[float]] = {}

                for l_rec in pending_lyrics:
                    ev_l = l_rec["ev"]
                    ex_l = float(l_rec["ex"])
                    bx1_l = float(l_rec["bx1"])
                    m_i_l = int(l_rec["m_idx"])
                    ev_idx_l = int(l_rec["ev_idx"])
                    meas_l = l_rec["meas"]
                    b2x_l = l_rec["beat_to_x"]
                    ev_sylls = getattr(ev_l, "lyric_syllabics", None) or {}
                    ev_exts = getattr(ev_l, "lyric_extends", None) or ()

                    for verse_num, raw_syll_txt in (ev_l.lyrics or ()):
                        v_n = int(verse_num)
                        _verses_seen.add(v_n)
                        explicit_syll = str(ev_sylls.get(v_n, "") or "").strip().lower()
                        has_trailing_dash = raw_syll_txt.endswith("-") and len(raw_syll_txt) > 1
                        if explicit_syll in ("single", "begin", "middle", "end"):
                            syll = explicit_syll
                        elif has_trailing_dash:
                            syll = "middle" if _in_hyphen_map.get(v_n, False) else "begin"
                        else:
                            syll = "end" if _in_hyphen_map.get(v_n, False) else "single"
                        _in_hyphen_map[v_n] = syll in ("begin", "middle")
                        disp_txt = raw_syll_txt[:-1] if (syll in ("begin", "middle") and has_trailing_dash) else raw_syll_txt
                        sx_start = ex_l - sp * 0.45
                        est_w_s = max(
                            sp * 0.75,
                            _est_txt_width(
                                disp_txt,
                                sp * 0.94,
                                preserve_case=bool(style.get("preserve_lyric_case", True)),
                            ),
                        )
                        xb_l = _verse_x_bounds.setdefault(v_n, [sx_start, sx_start + est_w_s])
                        xb_l[0] = min(xb_l[0], sx_start)
                        xb_l[1] = max(xb_l[1], sx_start + est_w_s)
                        _resolved_lyric_items.append(
                            {
                                "m_idx": m_i_l,
                                "ev_idx": ev_idx_l,
                                "ex": ex_l,
                                "bx1": bx1_l,
                                "x_start": sx_start,
                                "verse": v_n,
                                "syllabic": syll,
                                "disp_txt": disp_txt,
                            }
                        )
                    for ext_v, ext_t in ev_exts:
                        ev_n = int(ext_v)
                        _verses_seen.add(ev_n)
                        if ext_t == "start":
                            xb_l = _verse_x_bounds.setdefault(ev_n, [ex_l - sp * 0.45, min(bx1_l, ex_l + sp * 3.2)])
                            xb_l[0] = min(xb_l[0], ex_l - sp * 0.45)
                            xb_l[1] = max(xb_l[1], min(bx1_l, ex_l + sp * 3.2))

                sorted_verses = sorted(_verses_seen)
                ly_staff_yc = max(
                    float(st_lay.y_center),
                    float(y_fn_2(sys_lay.x_left, 0)),
                    float(y_fn_2(sys_lay.x_right, 0)),
                )
                verse_baselines = text_layout.compute_system_lyric_baselines(
                    staff_y_center=ly_staff_yc,
                    sp=sp,
                    lowest_note_stem_y=staff_lowest_music_y,
                    verse_indices=sorted_verses,
                )
                ly_sz = sp * 0.94
                ly_asc = 0.95 * ly_sz
                ly_desc = 0.28 * ly_sz
                ly_band_h = ly_asc + ly_desc
                prev_v_base: Optional[float] = None
                prev_v_bot: Optional[float] = None
                for v_n in sorted_verses:
                    vx_lo, vx_hi = _verse_x_bounds.get(v_n, [sys_lay.x_left, sys_lay.x_right])
                    desired_base = verse_baselines[v_n]
                    if prev_v_base is not None:
                        desired_base = max(desired_base, prev_v_base + sp * 1.35)
                    eff_max_y = sky_max_y
                    if prev_v_bot is not None:
                        eff_max_y = max(sky_max_y, prev_v_bot + 0.15 * sp + ly_band_h)
                    placed_top = skyline.place_below(
                        vx_lo, vx_hi, ly_band_h, desired_base - ly_asc,
                        pad=sp * 0.20, max_y=eff_max_y, vpad=sp * 0.15,
                    )
                    if prev_v_bot is not None and placed_top < prev_v_bot + 0.15 * sp:
                        placed_top = prev_v_bot + 0.15 * sp
                    verse_baselines[v_n] = placed_top + ly_asc
                    prev_v_base = verse_baselines[v_n]
                    prev_v_bot = placed_top + ly_band_h

                _ac_ly = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
                _mj_ly = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
                _ly_verse_xy: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
                _lyric_spans: List[text_layout.LyricSyllableSpan] = []

                for r_item in _resolved_lyric_items:
                    v_n = r_item["verse"]
                    disp_txt = r_item["disp_txt"]
                    sx_start = r_item["x_start"]
                    _ly_dy = (
                        float(np_rng.uniform(-0.09, 0.09)) * sp * _ac_ly
                        if _ac_ly > 1e-4
                        else (float(np_rng.uniform(-0.04, 0.04)) * sp if _mj_ly > 1e-4 else 0.0)
                    )
                    ly_y = verse_baselines[v_n] + _ly_dy
                    end_x_s = _draw_handwritten_text(
                        canvas,
                        stroke_engine,
                        disp_txt,
                        sx_start,
                        ly_y,
                        ly_sz,
                        ink_rgb,
                        style,
                        np_rng,
                        italic=False,
                        sp=sp,
                        prose_boxes=prose_boxes,
                        prose_class="lyric_line",
                        sys_idx=sys_lay.system_index,
                        measure_idx=r_item["m_idx"],
                        part_index=st_lay.part_index,
                        verse=v_n,
                    )
                    actual_x_end = max(end_x_s, sx_start + sp * 0.45)
                    _ly_verse_xy[(r_item["m_idx"], r_item["ev_idx"], v_n)] = (actual_x_end, verse_baselines[v_n])
                    _lyric_spans.append(
                        text_layout.LyricSyllableSpan(
                            x_start=sx_start,
                            x_end=actual_x_end,
                            syllabic=r_item["syllabic"],
                            verse=v_n,
                            text=disp_txt,
                        )
                    )

                # Melisma extenders (<extend type="start|stop"/>) aligned on flat per-system verse baselines
                for l_rec in pending_lyrics:
                    ev_l = l_rec["ev"]
                    ex_l = float(l_rec["ex"])
                    bx1_l = float(l_rec["bx1"])
                    m_i_l = int(l_rec["m_idx"])
                    ev_idx_l = int(l_rec["ev_idx"])
                    meas_l = l_rec["meas"]
                    b2x_l = l_rec["beat_to_x"]
                    for ext_v, ext_t in (getattr(ev_l, "lyric_extends", None) or ()):
                        if ext_t == "start":
                            ev_n = int(ext_v)
                            x_ext0, y_ext = _ly_verse_xy.get(
                                (m_i_l, ev_idx_l, ev_n),
                                (ex_l + sp * 0.55, verse_baselines.get(ev_n, ly_staff_yc + sp * 4.25)),
                            )
                            x_ext1 = min(bx1_l - sp * 0.4, ex_l + sp * 3.2)
                            found_stop = False
                            last_mel_x = x_ext0
                            for nxt_ev in meas_l.events[ev_idx_l + 1:]:
                                if not isinstance(nxt_ev, NoteEvent) or nxt_ev.is_grace:
                                    continue
                                nx_e = b2x_l(nxt_ev.beat_offset)
                                nxt_exts = getattr(nxt_ev, "lyric_extends", None) or ()
                                if any(nv == ev_n and nt == "stop" for nv, nt in nxt_exts):
                                    x_ext1 = max(x_ext0 + sp * 0.6, nx_e + sp * 0.45)
                                    found_stop = True
                                    break
                                if any(nv == ev_n for nv, _ in (nxt_ev.lyrics or ())):
                                    break
                                last_mel_x = max(last_mel_x, nx_e + sp * 0.40)
                            if not found_stop and last_mel_x > x_ext0 + sp * 0.5:
                                x_ext1 = last_mel_x
                            if x_ext1 > x_ext0 + sp * 0.25:
                                stroke_engine.draw_calligraphic_polyline(
                                    canvas,
                                    np.array([[x_ext0 + sp * 0.12, y_ext + sp * 0.08], [x_ext1, y_ext + sp * 0.08]], dtype=np.float64),
                                    ink_rgb,
                                    max(0.85, sp * 0.10),
                                    style,
                                    kind="volta",
                                )

                # Centered inter-syllable hyphens between adjacent begin/middle -> middle/end syllables
                hyphen_xs_by_v = text_layout.compute_lyric_hyphens_by_verse(
                    _lyric_spans,
                    min_gap_px=sp * 0.48,
                    max_single_gap_px=sp * 6.5,
                )
                h_half = sp * 0.20
                h_lw = max(0.85, sp * 0.10)
                for h_v, h_xs in hyphen_xs_by_v.items():
                    h_y = verse_baselines[h_v] - sp * 0.24
                    for hx_c in h_xs:
                        hy_jit = float(np_rng.uniform(-0.04, 0.04)) * sp
                        pts_hy = np.array(
                            [[hx_c - h_half, h_y + hy_jit], [hx_c + h_half, h_y - hy_jit]],
                            dtype=np.float64,
                        )
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, pts_hy, ink_rgb, h_lw, style, kind="text"
                        )
                # Trailing hyphen at system end if a hyphenated word continues onto the next system
                _last_span_by_v: Dict[int, text_layout.LyricSyllableSpan] = {}
                for spn_l in _lyric_spans:
                    _last_span_by_v[spn_l.verse] = spn_l
                for v_n, last_spn in _last_span_by_v.items():
                    if last_spn.syllabic in ("begin", "middle"):
                        has_more_v = any(
                            any(int(lv) == v_n for lv, _ in (getattr(ev_f, "lyrics", None) or ()))
                            for pm_f in part.measures[sys_lay.measure_end:]
                            for ev_f in pm_f.events
                        )
                        if has_more_v:
                            hx_end = min(float(sys_lay.x_right) - sp * 0.20, last_spn.x_end + sp * 0.35)
                            if hx_end > last_spn.x_end + h_half + sp * 0.04:
                                h_y_end = verse_baselines[v_n] - sp * 0.24
                                stroke_engine.draw_calligraphic_polyline(
                                    canvas,
                                    np.array([[hx_end - h_half, h_y_end], [hx_end + h_half, h_y_end]], dtype=np.float64),
                                    ink_rgb,
                                    h_lw,
                                    style,
                                    kind="text",
                                )

            for item in late_below:
                _render_below_item(item, _tempo_end_by_lane_beat_blw)

            # 2-Note Alternating Tremolos (<tremolo type="start|stop">)
            for tr2 in (getattr(part, "tremolo_spans", None) or ()):
                k0 = (tr2.start_measure, tr2.start_event_idx)
                k1 = (tr2.end_measure, tr2.end_event_idx)
                if k0 in rendered_notes and k1 in rendered_notes:
                    x0_t, s2y0, sdir0, top0, bot0 = rendered_notes[k0]
                    x1_t, s2y1, sdir1, top1, bot1 = rendered_notes[k1]
                    if x1_t > x0_t + sp * 0.6:
                        n_bars = max(1, min(4, int(getattr(tr2, "marks", 3) or 3)))
                        gap_x = sp * 0.72
                        bx0_t = x0_t + gap_x
                        bx1_t = x1_t - gap_x
                        if bx1_t <= bx0_t + sp * 0.35:
                            bx0_t = x0_t + sp * 0.35
                            bx1_t = x1_t - sp * 0.35
                        # Harmonize beam vertical anchors & clamp slope cleanly for opposite-stem pairs
                        y_mid0 = 0.5 * (top0 + bot0)
                        y_mid1 = 0.5 * (top1 + bot1)
                        if sdir0 != sdir1:
                            y_avg = 0.5 * (y_mid0 + y_mid1)
                            y_mid0 = 0.65 * y_avg + 0.35 * y_mid0
                            y_mid1 = 0.65 * y_avg + 0.35 * y_mid1
                        max_dy = min(sp * 1.4, 0.35 * abs(bx1_t - bx0_t))
                        dy_t = float(np.clip(y_mid1 - y_mid0, -max_dy, max_dy))
                        y_c_mid = 0.5 * (y_mid0 + y_mid1)
                        y_mid0 = y_c_mid - 0.5 * dy_t
                        y_mid1 = y_c_mid + 0.5 * dy_t
                        step_t = sp * 0.36
                        y_base0 = y_mid0 - 0.5 * (n_bars - 1) * step_t
                        y_base1 = y_mid1 - 0.5 * (n_bars - 1) * step_t
                        tr_w = max(1.4, sp * 0.24)
                        for bk in range(n_bars):
                            pts_tr = np.array(
                                [[bx0_t, y_base0 + bk * step_t], [bx1_t, y_base1 + bk * step_t]],
                                dtype=np.float64,
                            )
                            stroke_engine.draw_calligraphic_polyline(
                                canvas, pts_tr, ink_rgb, tr_w, style, kind="beam"
                            )

            # Glissando / Slide Spanners (<glissando>, <slide>)
            for gl in (getattr(part, "glissandos", None) or ()):
                k0 = (gl.start_measure, gl.start_event_idx)
                k1 = (gl.end_measure, gl.end_event_idx)
                if k0 in rendered_notes and k1 in rendered_notes:
                    x0_g, s2y0, _, _, _ = rendered_notes[k0]
                    x1_g, s2y1, _, _, _ = rendered_notes[k1]
                    y0_g = s2y0.get(gl.start_step, float(y_fn_2(x0_g, 0)))
                    y1_g = s2y1.get(gl.end_step, float(y_fn_2(x1_g, 0)))
                    dx_g = x1_g - x0_g
                    dy_g = y1_g - y0_g
                    dist_g = math.hypot(dx_g, dy_g)
                    if dist_g > sp * 0.8:
                        ux_g, uy_g = dx_g / dist_g, dy_g / dist_g
                        px_g, py_g = -uy_g, ux_g
                        pad_g = min(sp * 0.72, dist_g * 0.25)
                        gx0, gy0 = x0_g + ux_g * pad_g, y0_g + uy_g * pad_g
                        gx1, gy1 = x1_g - ux_g * pad_g, y1_g - uy_g * pad_g
                        span_g = math.hypot(gx1 - gx0, gy1 - gy0)
                        if getattr(gl, "line_type", "wavy") == "solid":
                            pts_gl = np.array([[gx0, gy0], [gx1, gy1]], dtype=np.float64)
                        else:
                            n_cyc_g = max(3, int(round(span_g / (sp * 0.52))))
                            n_pts_g = n_cyc_g * 4 + 1
                            ts_g = np.linspace(0.0, 1.0, n_pts_g)
                            wave_g = sp * 0.17 * np.sin(np.linspace(0.0, n_cyc_g * 2.0 * math.pi, n_pts_g))
                            pts_gl = np.column_stack((
                                gx0 + (gx1 - gx0) * ts_g + px_g * wave_g,
                                gy0 + (gy1 - gy0) * ts_g + py_g * wave_g,
                            ))
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, pts_gl, ink_rgb, max(0.95, sp * 0.12), style, kind="articulation"
                        )
                        gl_txt = str(getattr(gl, "text", "") or "").strip()
                        if gl_txt and span_g >= sp * 1.4:
                            mx_g = 0.5 * (gx0 + gx1)
                            my_g = 0.5 * (gy0 + gy1)
                            _draw_handwritten_text(
                                canvas,
                                stroke_engine,
                                gl_txt,
                                mx_g - sp * 0.65,
                                max(sp * 1.15, my_g - sp * 0.45),
                                sp * 0.72,
                                ink_rgb,
                                style,
                                np_rng,
                                italic=True,
                                sp=sp,
                                prose_boxes=prose_boxes,
                                prose_class="expression_text",
                                sys_idx=sys_lay.system_index,
                                measure_idx=gl.start_measure,
                                part_index=st_lay.part_index,
                            )

            if s_idx == len(sys_lay.staves) - 1:
                _sky_bot = max((b.y_bot for b in skyline.boxes), default=staff_lowest_music_y)
                _pb_bot = max(
                    (
                        float(pb["y1"])
                        for pb in prose_boxes
                        if pb.get("sys_idx") == sys_lay.system_index
                        and pb.get("part_index") == st_lay.part_index
                    ),
                    default=0.0,
                )
                _prev_sys_actual_bot_y = max(staff_lowest_music_y, _sky_bot, _pb_bot)

        # Cross-staff beams (xstaff) bridging adjacent staves in this system
        if xstaff_beam_groups:
            _xstaff_beams_drawn += _draw_cross_staff_beam_groups(
                canvas=canvas,
                xstaff_beam_groups=xstaff_beam_groups,
                sys_lay=sys_lay,
                style=style,
                ink_rgb=ink_rgb,
                glyph_mod=glyph_variants,
                np_rng=np_rng,
                page_h=page_h,
                is_tablet_stylus=is_tablet_stylus,
            )

        # Cross-staff barlines (grand_staff_connected / full_system_connected / mensurstrich_between / explicit barline_group)
        bar_span_mode = str(style.get("barline_span_mode") or "per_staff").strip().lower()
        has_explicit_barline_grp = len(sys_lay.staves) >= 2 and any(
            getattr(sys_lay.staves[i], "barline_group", None) is not None
            and getattr(sys_lay.staves[i], "barline_group", None) == getattr(sys_lay.staves[i + 1], "barline_group", None)
            for i in range(len(sys_lay.staves) - 1)
        )
        if len(sys_lay.staves) >= 2 and (
            bar_span_mode in ("grand_staff_connected", "full_system_connected", "mensurstrich_between")
            or has_explicit_barline_grp
        ):
            for _rel_m, (_bx0, bx1) in enumerate(sys_lay.bar_x_bounds):
                for s_a in range(len(sys_lay.staves) - 1):
                    st_a, st_b = sys_lay.staves[s_a], sys_lay.staves[s_a + 1]
                    explicit_pair = (
                        getattr(st_a, "barline_group", None) is not None
                        and getattr(st_a, "barline_group", None) == getattr(st_b, "barline_group", None)
                    )
                    if not explicit_pair:
                        if bar_span_mode == "per_staff":
                            continue
                        if bar_span_mode == "grand_staff_connected":
                            if st_a.brace_group is None or st_a.brace_group != st_b.brace_group:
                                continue
                    x_a = staff_bar_x[s_a][_rel_m] if s_a < len(staff_bar_x) and _rel_m < len(staff_bar_x[s_a]) else bx1
                    x_b = staff_bar_x[s_a + 1][_rel_m] if (s_a + 1) < len(staff_bar_x) and _rel_m < len(staff_bar_x[s_a + 1]) else bx1
                    y_gap0 = float(staff_curves[s_a][0](x_a, _staff_barline_span(getattr(st_a, "staff_lines", 5))[1]))
                    y_gap1 = float(staff_curves[s_a + 1][0](x_b, _staff_barline_span(getattr(st_b, "staff_lines", 5))[0]))
                    if abs(x_b - x_a) <= 0.5:
                        glyph_variants.draw_barline(
                            canvas=canvas, x=0.5 * (x_a + x_b), y_top=y_gap0, y_bot=y_gap1,
                            sp=st_a.sp, kind="single", color_rgb=ink_rgb, style=style, rng=np_rng,
                        )
                    else:
                        mid_x = 0.5 * (x_a + x_b) + float(np_rng.normal(0.0, st_a.sp * 0.06))
                        mid_y = 0.5 * (y_gap0 + y_gap1)
                        bar_pts = np.array([[x_a, y_gap0], [mid_x, mid_y], [x_b, y_gap1]], dtype=np.float64)
                        bar_w = max(1.0, st_a.sp * 0.125 * stroke_scale)
                        stroke_engine.draw_calligraphic_polyline(
                            canvas, bar_pts, ink_rgb, bar_w, style, kind="barline"
                        )

        # M10 System Dividers ('//') between consecutive active systems (L or L+R)
        if not sys_lay.is_blank_prerule and sys_lay.staves:
            cur_top_y = min(float(st.y_center) - 2.0 * float(st.sp) for st in sys_lay.staves)
            cur_bot_y = max(float(st.y_center) + 2.0 * float(st.sp) for st in sys_lay.staves)
            if _prev_active_sys_bot_y is not None and _sys_divider_mode in ("left", "left_right"):
                sp_div = float(sys_lay.staves[0].sp)
                div_y = 0.5 * (_prev_active_sys_bot_y + cur_top_y)
                div_w = max(1.4, sp_div * 0.24 * stroke_scale) if _sys_divider_bold else max(1.0, sp_div * 0.16 * stroke_scale)
                sides = [float(sys_lay.x_left) - sp_div * 0.65]
                if _sys_divider_mode == "left_right":
                    sides.append(float(sys_lay.x_right) + sp_div * 0.25)
                for div_x in sides:
                    if 6.0 <= div_x <= float(page_w - 6):
                        for sl_off in (-0.28 * sp_div, 0.28 * sp_div):
                            pts_div = np.array(
                                [
                                    [div_x - 0.55 * sp_div, div_y + 0.50 * sp_div + sl_off],
                                    [div_x + 0.55 * sp_div, div_y - 0.50 * sp_div + sl_off],
                                ],
                                dtype=np.float64,
                            )
                            stroke_engine.draw_calligraphic_polyline(
                                canvas, pts_div, ink_rgb, div_w, style, kind="barline"
                            )
                layer3_counts["system_dividers"] = int(layer3_counts.get("system_dividers", 0)) + len(sides)
            _prev_active_sys_bot_y = cur_bot_y

    # Group 1D: strike through each deleted bar across the full system height (ink, drawn last).
    for _slot in deleted_bar_slots:
        _host_d = next((s for s in systems if s.system_index == _slot.system_index), None)
        if _host_d is None or not _host_d.staves:
            continue
        _sp_d = float(_host_d.staves[0].sp)
        _x0d, _y0d, _x1d, _y1d = _slot.bbox
        _cw = max(1.0, _sp_d * 0.16 * stroke_scale) * float(_deleted_cross_rng.uniform(1.0, 1.7))
        for _pl in macro_topologies.cross_out_polylines(_slot.archetype, _x0d, _x1d, _y0d, _y1d, _deleted_cross_rng):
            stroke_engine.draw_calligraphic_polyline(canvas, _pl, ink_rgb, _cw, style, kind="barline")

    # M10 Non-Token Visual Distractors ('0', '①'-'⑤', 'p i m a', 'V.S.', 'I'-'IV') - strictly 0 GT semantic token flip
    _req_m10_dist = style.get("m10_distractors")
    _m10_dist_prob = float(np.clip(style.get("m10_distractor_prob", 0.0) or 0.0, 0.0, 1.0))
    _active_sys_list = [s for s in systems if not s.is_blank_prerule and s.staves]
    _m10_kinds: List[str] = []
    if isinstance(_req_m10_dist, (list, tuple)):
        _m10_kinds = [str(k).strip().lower() for k in _req_m10_dist if str(k).strip()]
    elif _m10_dist_prob > 0.0 and float(np_rng.random()) < _m10_dist_prob:
        _all_d = ("open_string_0", "circled_string", "rh_fingering", "volti_subito", "roman_string")
        _n_pick = int(np_rng.integers(1, 3))
        _m10_kinds = [str(_all_d[int(i_d)]) for i_d in np_rng.choice(len(_all_d), size=_n_pick, replace=False)]

    if _m10_kinds and _active_sys_list:
        for _dk_m10 in _m10_kinds:
            if _dk_m10 == "volti_subito":
                _last_sys = _active_sys_list[-1]
                _sp_vs = float(_last_sys.staves[-1].sp)
                _vs_x = min(float(page_w) - _sp_vs * 4.0, float(_last_sys.x_right) - _sp_vs * 1.5)
                _vs_y = min(float(page_h) - _sp_vs * 1.5, float(_last_sys.staves[-1].y_center) + _sp_vs * 4.5)
                _draw_handwritten_text(
                    canvas, stroke_engine, "V.S.", _vs_x, _vs_y, _sp_vs * 0.95, ink_rgb, style, np_rng, italic=True, sp=_sp_vs
                )
                _m10_distractors_drawn.append("volti_subito")
            elif _dk_m10 in ("open_string_0", "circled_string", "rh_fingering", "roman_string"):
                _pick_sys = _active_sys_list[int(np_rng.integers(0, len(_active_sys_list)))]
                _pick_st = _pick_sys.staves[0]
                _sp_d = float(_pick_st.sp)
                _dx_d = float(_pick_st.x_left) + float(np_rng.uniform(0.20, 0.78)) * max(_sp_d * 4.0, float(_pick_st.x_right - _pick_st.x_left))
                _dy_d = max(_sp_d * 1.6, float(_pick_st.y_center) - _sp_d * 3.15)
                if _dk_m10 == "open_string_0":
                    _draw_handwritten_text(
                        canvas, stroke_engine, "0", _dx_d, _dy_d, _sp_d * 0.85, ink_rgb, style, np_rng, sp=_sp_d
                    )
                elif _dk_m10 == "circled_string":
                    _digit_s = str(int(np_rng.integers(1, 6)))
                    _draw_handwritten_text(
                        canvas, stroke_engine, _digit_s, _dx_d - _sp_d * 0.25, _dy_d + _sp_d * 0.28, _sp_d * 0.78, ink_rgb, style, np_rng, sp=_sp_d
                    )
                    _phis_c = np.linspace(0.0, 2.0 * math.pi, 22)
                    _r_c = _sp_d * 0.62
                    _circ_pts = np.column_stack((_dx_d + _r_c * np.cos(_phis_c), _dy_d + _r_c * np.sin(_phis_c)))
                    stroke_engine.draw_calligraphic_polyline(
                        canvas, _circ_pts, ink_rgb, max(0.8, _sp_d * 0.09), style, kind="articulation"
                    )
                elif _dk_m10 == "roman_string":
                    _rom_tok = str(("I", "II", "III", "IV")[int(np_rng.integers(0, 4))])
                    _draw_handwritten_text(
                        canvas, stroke_engine, _rom_tok, _dx_d, _dy_d, _sp_d * 0.85, ink_rgb, style, np_rng, preserve_case=True, sp=_sp_d
                    )
                else:  # rh_fingering: p i m a
                    _rh_tok = str(("p", "i", "m", "a")[int(np_rng.integers(0, 4))])
                    _draw_handwritten_text(
                        canvas, stroke_engine, _rh_tok, _dx_d, _dy_d, _sp_d * 0.85, ink_rgb, style, np_rng, italic=True, sp=_sp_d
                    )
                _m10_distractors_drawn.append(_dk_m10)

    # v6.5 Copyist bottom-right italic 'V.S.' + page-turn arrow distractor (100% GT-invariant)
    _vs_turn_prob = float(np.clip(style.get("vs_page_turn_prob", 0.0) or 0.0, 0.0, 1.0))
    if (
        _vs_turn_prob > 0.0
        and "volti_subito" not in _m10_distractors_drawn
        and _active_sys_list
        and float(np_rng.random()) < _vs_turn_prob
    ):
        _last_sys_vs = _active_sys_list[-1]
        _sp_vs = float(_last_sys_vs.staves[-1].sp)
        _vs_x = min(float(page_w) - _sp_vs * 5.2, float(_last_sys_vs.x_right) - _sp_vs * 2.4)
        _vs_y = min(float(page_h) - _sp_vs * 1.4, float(_last_sys_vs.staves[-1].y_center) + _sp_vs * 4.4)
        _vs_end_x = _draw_handwritten_text(
            canvas, stroke_engine, "V.S.", _vs_x, _vs_y, _sp_vs * 0.95, ink_rgb, style, np_rng, italic=True, sp=_sp_vs
        )
        # Draw curved copyist page-turn arrow to the right of 'V.S.'
        _ar_x0 = _vs_end_x + _sp_vs * 0.28
        _ar_x1 = min(float(page_w) - _sp_vs * 0.5, _ar_x0 + _sp_vs * 1.35)
        if _ar_x1 > _ar_x0 + _sp_vs * 0.45:
            _ar_y0 = _vs_y - _sp_vs * 0.12
            _ar_y1 = _vs_y - _sp_vs * 0.58
            _ar_lw = max(0.85, _sp_vs * 0.11 * stroke_scale)
            _ar_curve = np.array(
                [
                    [_ar_x0, _ar_y0],
                    [0.5 * (_ar_x0 + _ar_x1), _ar_y0 + _sp_vs * 0.10],
                    [_ar_x1, _ar_y1],
                ],
                dtype=np.float64,
            )
            stroke_engine.draw_calligraphic_polyline(canvas, _ar_curve, ink_rgb, _ar_lw, style, kind="annotation")
            # Arrowhead barbs
            _ar_tip = np.array(
                [
                    [_ar_x1 - _sp_vs * 0.36, _ar_y1 + _sp_vs * 0.04],
                    [_ar_x1, _ar_y1],
                    [_ar_x1 - _sp_vs * 0.08, _ar_y1 + _sp_vs * 0.38],
                ],
                dtype=np.float64,
            )
            stroke_engine.draw_calligraphic_polyline(canvas, _ar_tip, ink_rgb, _ar_lw, style, kind="annotation")
        _m10_distractors_drawn.append("volti_subito")
        layer3_counts["vs_page_turns"] += 1

    # Post-notation living-manuscript overlays, corrections, chords, measure numbers, smears & wear
    # Dial back stray ink-blot splatter confetti on dense 18c fair-copy / archival pages.
    post_marks_style = style
    name_low = display_style_name.lower()
    if (
        bool(style.get("dense_archival", False))
        or "18c" in name_low
        or "fair_copy" in name_low
    ) and float(style.get("ink_blot_prob", 0.0)) > 0.015:
        post_marks_style = dict(style)
        post_marks_style["ink_blot_prob"] = 0.0 if "fair_copy" in name_low else min(float(style.get("ink_blot_prob", 0.0)), 0.015)

    # Finalize separated pre-composite ink field D_0 onto paper BEFORE post-notation wear/marks.
    _ribbon_diag: Optional[Dict[str, Any]] = None
    if _use_pre_composite:
        _min_sp = min(
            (float(st.sp) for s in systems if not s.is_blank_prerule for st in s.staves),
            default=12.0,
        )
        _ribbon_diag = canvas.finalize_pre_composite(
            modulator=pre_composite_modulator,
            sp=_min_sp,
            seed=int(seed),
            style=style,
        )

    canvas._occupancy_suspend_depth += 1  # stains / wear / marks are not notation ink
    manuscript_summary = manuscript_marks.apply_post_notation_manuscript_marks(
        canvas=canvas,
        systems=systems,
        style=post_marks_style,
        rng=np_rng,
        marks_out=manuscript_marks_log,
        clean_paper=clean_paper,
        skip_paper_wear=is_clean_for_degrade,
        allow_non_gt_text=bool(style.get("allow_non_gt_text", False)),
        prose_boxes=prose_boxes,
    )
    canvas._occupancy_suspend_depth -= 1
    _overlay_prose_boxes = manuscript_summary.get("overlay_prose_boxes") or ()
    if _overlay_prose_boxes:
        prose_boxes.extend(_overlay_prose_boxes)

    # Optional legacy margin annotations (boxed rehearsal marks & conductor cues)
    # Disabled by default and on training-export paths unless explicitly opted in.
    margin_prob = (
        float(np.clip(style.get("margin_annotations_prob", 0.0), 0.0, 1.0))
        if (allow_decorative_overlays and export_train_dir is None)
        else 0.0
    )
    has_overlay_mark = any(
        m.get("layer") not in ("measure_numbers", None)
        for m in manuscript_marks_log
    )
    if margin_prob > 0.0 and not has_overlay_mark and float(np_rng.random()) < margin_prob:
        staff_ys = [st.y_center for s in systems if not s.is_blank_prerule for st in s.staves]
        sps = [st.sp for s in systems if not s.is_blank_prerule for st in s.staves]
        avg_sp = float(sum(sps) / len(sps)) if sps else 12.0
        layout_quirks.draw_margin_annotations(
            canvas, style, np_rng, staff_ys=staff_ys, sp=avg_sp, prose_boxes=prose_boxes
        )

    # 3a2. Optional archival iron-gall corrosion halos & micro-pinholes (<=10% archival cap, §3.2)
    if not clean_paper and not is_tablet_stylus and not is_clean_for_degrade:
        canvas._occupancy_suspend_depth += 1
        layer3_counts["iron_gall_corrosion"] = layout_quirks.apply_iron_gall_corrosion_pinholes(
            canvas, style, np_rng
        )
        canvas._occupancy_suspend_depth -= 1

    # 3b. Optional optical scanner MTF & reflectance-coupled ink-absorption micro-grain
    requested_mtf_profile = str(
        scanner_mtf_profile
        or raw_style.get("scanner_mtf_profile")
        or style.get("scanner_mtf_profile")
        or "auto"
    ).strip().lower()
    eff_mtf_profile = "none" if is_clean_for_degrade else requested_mtf_profile
    if not clean_paper and not is_tablet_stylus and not is_clean_for_degrade and eff_mtf_profile != "none":
        mtf_rng = np.random.default_rng((int(seed) ^ 0x4D544631) & 0x7FFFFFFF)
        psf_cfg = style.get("optical_psf_sigma")
        is_hairline = bool(style.get("hairline_ink_mode"))
        if psf_cfg is not None:
            psf_sigma = float(psf_cfg)
        elif eff_mtf_profile == "flatbed_archival_sharp":
            # Crisp 300-600 DPI flatbed archival scanner MTF preserving 7px staff-space hairlines
            psf_sigma = float(mtf_rng.uniform(0.22, 0.36))
        elif eff_mtf_profile == "library_overhead":
            psf_sigma = float(mtf_rng.uniform(0.42, 0.64))
        elif eff_mtf_profile == "phone_soft":
            psf_sigma = float(mtf_rng.uniform(0.68, 1.05))
        elif is_hairline:
            psf_sigma = float(mtf_rng.uniform(0.42, 0.70))
        else:
            psf_sigma = float(mtf_rng.uniform(0.46, 0.90))
        grain_cfg = style.get("optical_sensor_grain")
        if grain_cfg is not None:
            sensor_grain = float(grain_cfg)
        elif eff_mtf_profile == "flatbed_archival_sharp":
            sensor_grain = float(mtf_rng.uniform(0.0045, 0.0105))
        elif eff_mtf_profile == "library_overhead":
            sensor_grain = float(mtf_rng.uniform(0.0100, 0.0180))
        elif eff_mtf_profile == "phone_soft":
            sensor_grain = float(mtf_rng.uniform(0.0140, 0.0240))
        else:
            # Multi-scanner sensor grain distribution (clean flatbed / mid library / grainy archival)
            u_gmix = float(mtf_rng.random())
            if u_gmix < 0.30:
                sensor_grain = float(mtf_rng.uniform(0.0055, 0.0115))
            elif u_gmix < 0.75:
                sensor_grain = float(mtf_rng.uniform(0.0115, 0.0195))
            else:
                sensor_grain = float(mtf_rng.uniform(0.0195, 0.0275))
        lw_cfg = style.get("optical_laid_wire_amp")
        if lw_cfg is not None:
            laid_wire_amp = float(np.clip(lw_cfg, 0.0, 0.025))
        else:
            mottle_v = float(np.clip(style.get("paper_mottle", 0.08), 0.0, 0.35))
            grain_v = float(np.clip(style.get("paper_grain", 0.02), 0.0, 0.12))
            arch_frac = float(np.clip((mottle_v - 0.035) / 0.065, 0.0, 1.0))
            # Subtle horizontal scanner-carriage / machine-paper fiber anisotropy baseline on 20c/21c scans,
            # ramping up to full laid-wire ribbing on aged archival rag paper (v0.10.15).
            aniso_base = 0.68 + 0.32 * arch_frac
            lw_page_var = float(mtf_rng.uniform(0.60, 1.65))
            laid_wire_amp = float(
                np.clip(aniso_base * (0.0125 + 0.0042 * min(1.0, grain_v / 0.04)) * lw_page_var, 0.0, 0.025)
            )
        cb_cfg = style.get("optical_capillary_bleed")
        if cb_cfg is not None:
            cap_bleed = float(np.clip(cb_cfg, 0.0, 0.55))
        elif eff_mtf_profile == "flatbed_archival_sharp":
            cap_bleed = float(mtf_rng.uniform(0.04, 0.09))
        else:
            is_modern = str(style.get("era", "")) == "modern_20c_21c" or bool(style.get("modern_preset"))
            cap_bleed = float(mtf_rng.uniform(0.08, 0.16)) if is_modern else float(mtf_rng.uniform(0.10, 0.18))
        if used_real_paper_patch is not None:
            # Real blank-margin paper patches already contain authentic paper fiber & grain.
            sensor_grain = 0.0
            laid_wire_amp = 0.0
        if psf_sigma > 1e-3 or sensor_grain > 1e-5 or laid_wire_amp > 1e-6 or cap_bleed > 1e-4:
            _apply_optical_scanner_mtf(
                canvas.buf,
                psf_sigma,
                sensor_grain,
                mtf_rng,
                laid_wire_amp=laid_wire_amp,
                capillary_bleed=cap_bleed,
            )
        if eff_mtf_profile == "flatbed_archival_sharp" and canvas.buf.shape[0] >= 5 and canvas.buf.shape[1] >= 5:
            # Gentle flatbed CCD edge-acutance restoration without halo ringing
            sharp_amt = float(mtf_rng.uniform(0.14, 0.22))
            blurred = canvas.buf.copy()
            k_usm = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
            _separable_conv_rgb_inplace(blurred, k_usm, k_usm)
            canvas.buf += np.float32(sharp_amt) * (canvas.buf - blurred)
            np.clip(canvas.buf, 0.0, 1.0, out=canvas.buf)
            del blurred

    # Round 29 (Historical-ONLY): gentle dark-ink contrast stretch (deepens sub-paper ink & stroke edges
    # to lift grad_mag_q75 / gabor_s0_o2_mean / color_g_q10 while leaving paper luminance 100% untouched)
    _ics = float(np.clip(style.get("archival_ink_contrast_stretch", 0.0) or 0.0, 0.0, 0.50))
    if _ics > 1e-4:
        _lum = (
            np.float32(0.299) * canvas.buf[:, :, 0]
            + np.float32(0.587) * canvas.buf[:, :, 1]
            + np.float32(0.114) * canvas.buf[:, :, 2]
        )
        _thr = float(np.percentile(_lum[::4, ::4], 75.0)) * 0.90
        if _thr > 0.15:
            _d = np.clip((np.float32(_thr) - _lum) / np.float32(_thr), 0.0, 1.0)
            _scale = np.float32(1.0) - np.float32(_ics) * (_d * (np.float32(2.0) - _d))
            canvas.buf *= _scale[:, :, None]
            np.clip(canvas.buf, 0.0, 1.0, out=canvas.buf)

    # 4. Optical substrate calibration, composite & save output PNG + companion Bezier GT JSON
    _substrate_cal.apply_substrate_cal(canvas.buf, seed=int(seed))
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img = canvas.to_pil()
    final_img.save(out_path, compress_level=1)
    occupancy_path: Optional[Path] = None
    if return_ink_occupancy_mask and canvas.ink_occupancy_mask is not None:
        occupancy_path = out_path.with_name(out_path.stem + ".ink_occupancy.png")
        Image.fromarray(canvas.ink_occupancy_mask.astype(np.uint8) * 255, mode="L").save(
            occupancy_path, compress_level=1
        )

    def _clean_json_val(v: Any) -> Any:
        if isinstance(v, (bool, int, float, str)) or v is None:
            return v
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [_clean_json_val(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _clean_json_val(val) for k, val in v.items()}
        return str(v)

    l3_script_style_val = _resolve_l3_script_style(style)
    verso_bleed_val = (
        float(style["verso_bleed_alpha"])
        if "verso_bleed_alpha" in style and style["verso_bleed_alpha"] is not None
        else None
    )
    has_verso_bleed_flag = bool(
        (verso_bleed_val is not None and verso_bleed_val > 0.0)
        or float(style.get("bleed_through", 0.0) or 0.0) > 0.0
    )
    style_metadata: Dict[str, Any] = {
        "name": display_style_name,
        "preset_name": str(style.get("modern_preset") or style.get("name") or display_style_name),
        "modern_preset": style.get("modern_preset"),
        "era": str(style.get("era") or ""),
        "era_bucket": style.get("era_bucket"),
        "subera": style.get("subera"),
        "substrate": style.get("substrate") or style.get("paper_type"),
        "paper_type": style.get("paper_type"),
        "paper_tone": style.get("paper_tone"),
        "paper_rgb": _clean_json_val(paper_rgb),
        "stationery": style.get("paper_background_grid") or style.get("stationery") or "none",
        "binding": str(style.get("paper_binding_mode") or style.get("binding") or "none"),
        "paper_binding_mode": str(style.get("paper_binding_mode") or style.get("binding") or "none"),
        "implement": style.get("implement"),
        "nib_width_px": round(
            float(style["nib_width_px"]) if style.get("nib_width_px") is not None else float(stroke_scale) * 2.0,
            2,
        ),
        "stroke_scale": round(float(stroke_scale), 4),
        "slant_deg": round(float(style.get("slant_deg", 0.0) or 0.0), 2),
        "scribe_id": str(style.get("scribe_id") or style.get("name") or display_style_name),
        "is_tablet_stylus": bool(is_tablet_stylus),
        "font_family": str(style.get("font_family") or l3_script_style_val),
        "l3_script_style": l3_script_style_val,
        "has_verso_bleed": has_verso_bleed_flag,
        "bleed_through": round(float(style.get("bleed_through", 0.0) or 0.0), 4),
        "rehearsal_graphics_density": round(float(style.get("rehearsal_graphics_density", 0.0) or 0.0), 4),
        "sp_jitter_frac": round(float(style.get("sp_jitter_frac", 0.0) or 0.0), 4),
        "ink_dip_period": _clean_json_val(style.get("ink_dip_period")),
        "non_periodic_tile": bool(use_non_periodic_tile),
        "font_seed": int(style.get("font_seed", seed)),
        "manifold_mode": style.get("manifold_mode"),
        "archetype_id": style.get("archetype_id"),
        "staff_contrast_mode": staff_contrast_info["staff_contrast_mode"],
        "staff_ink_alpha": style.get("staff_ink_alpha"),
        "note_ink_alpha": style.get("note_ink_alpha"),
        "ledger_weight_scale": staff_contrast_info["ledger_weight_scale"],
        "french_beaming": bool(glyph_variants.resolve_french_beaming(style)),
        "sub_beam_thinning": round(float(glyph_variants.resolve_sub_beam_thinning(style)), 4),
        "pedal_style": str(style.get("pedal_style") or "ped_line"),
        "system_divider_mode": _sys_divider_mode,
        "hw_spacing_mode": _spatial_spacing_mode,
        "cross_staff_beam_count": int(_xstaff_beams_drawn),
        "allow_deep_interstaff_piercing": bool(style.get("allow_deep_interstaff_piercing", False)),
        "interstaff_pierce_sp": round(float(style.get("interstaff_pierce_sp", 0.0) or 0.0), 4),
        "wavy_tacet_prob": round(float(style.get("wavy_tacet_prob", 0.0) or 0.0), 4),
        "winged_repeat_prob": round(float(style.get("winged_repeat_prob", 0.0) or 0.0), 4),
        "system_divider_prob": round(float(style.get("system_divider_prob", 0.0) or 0.0), 4),
        "old_quarter_rest_prob": round(float(style.get("old_quarter_rest_prob", 0.0) or 0.0), 4),
        "ornate_pedal_rosette_prob": round(float(style.get("ornate_pedal_rosette_prob", 0.0) or 0.0), 4),
        "courtesy_accidental_prob": round(float(style.get("courtesy_accidental_prob", 0.0) or 0.0), 4),
        "vs_page_turn_prob": round(float(style.get("vs_page_turn_prob", 0.0) or 0.0), 4),
        "boxed_bar_num_prob": round(float(style.get("boxed_bar_num_prob", 0.0) or 0.0), 4),
        "crossed_out_margin_bar_prob": round(float(style.get("crossed_out_margin_bar_prob", 0.0) or 0.0), 4),
        "use_bspline_staff": bool(eff_use_bspline),
        "use_bspline_staff_prob": round(float(style.get("use_bspline_staff_prob", 0.0) or 0.0), 4),
        "use_motor_sampler": bool(eff_use_motor_sampler),
        "use_motor_sampler_prob": round(float(style.get("use_motor_sampler_prob", 0.0) or 0.0), 4),
        "calibration_mode": str(style.get("_calibration_mode") or "none"),
        "real_paper_patch": used_real_paper_patch,
    }
    style_metadata = {k: v for k, v in style_metadata.items() if v is not None}

    # Build canonical spatial_v6, phys_v7, and context_g5 sub-dicts
    if _spatial_gaps_sp:
        _min_gap_sp = round(float(min(_spatial_gaps_sp)), 4)
        _crowded_touching = bool(_min_gap_sp < 1.15)
    else:
        _min_gap_sp = 1.5
        _crowded_touching = False
    if len(_spatial_bar_ws) >= 2:
        _bw_arr = np.asarray(_spatial_bar_ws, dtype=np.float64)
        _bar_w_cv = round(float(np.std(_bw_arr) / max(float(np.mean(_bw_arr)), 1e-6)), 4)
    else:
        _bar_w_cv = 0.0
    if len(_spatial_dx_dt) >= 3:
        _dx_arr = np.asarray([p[0] for p in _spatial_dx_dt], dtype=np.float64)
        _dt_arr = np.asarray([p[1] for p in _spatial_dx_dt], dtype=np.float64)
        if float(np.std(_dx_arr)) > 1e-6 and float(np.std(_dt_arr)) > 1e-6:
            _rx = np.argsort(np.argsort(_dx_arr)).astype(np.float64)
            _rt = np.argsort(np.argsort(_dt_arr)).astype(np.float64)
            _spearman_dx_dt = round(float(np.corrcoef(_rx, _rt)[0, 1]), 4)
            _log_dt = np.log2(np.maximum(_dt_arr, 1e-6))
            if float(np.std(_log_dt)) > 1e-6:
                _r_lin = float(np.corrcoef(_dx_arr, _log_dt)[0, 1])
                _r2_dx_dt = round(float(_r_lin * _r_lin), 4)
            else:
                _r2_dx_dt = 0.0
        else:
            _spearman_dx_dt = 0.0
            _r2_dx_dt = 0.0
    else:
        _spearman_dx_dt = 1.0
        _r2_dx_dt = 1.0
    spatial_v6: Dict[str, Any] = {
        "min_onset_gap_sp": _min_gap_sp,
        "onset_inversions": int(_spatial_inversions),
        "gamma": round(float(styles.resolve_ductus_param(style, "duration_spacing_gamma", 0.60)), 4),
        "bar_w_cv": _bar_w_cv,
        "spearman_dx_dt": _spearman_dx_dt,
        "r2_dx_dt": _r2_dx_dt,
        "max_core_occlusion_frac": 0.0,
        "crowded_touching": _crowded_touching,
        "cross_staff_beat_drift_sp": round(float(page_cross_staff_beat_drift_sp), 4),
        "hw_spacing_mode": _spatial_spacing_mode,
    }
    _ink_arr = np.asarray(ink_rgb[:3], dtype=np.float64)
    _chromatic_ink = bool(float(np.max(_ink_arr) - np.min(_ink_arr)) > 0.16)
    _p_lum_v7 = float(0.299 * paper_rgb[0] + 0.587 * paper_rgb[1] + 0.114 * paper_rgb[2])
    phys_v7: Dict[str, Any] = {
        "outline_morphed": True,
        "min_hollow_counter_frac": 0.22,
        "visible_staff_lines_ge10pct": int(staff_contrast_info["visible_staff_lines_ge10pct"]),
        "staff_mode": str(staff_contrast_info["staff_contrast_mode"]),
        "layer_dy_rel_sp": round(float(page_pitch_slop), 4),
        "polarity": -1 if _p_lum_v7 < 0.35 else 1,
        "phi_clean_anchor": bool(clean_paper or is_clean_for_degrade),
        "double_transfer": False,
        "m_bi": round(float(style.get("ink_mass", 0.35) or 0.35), 4),
        "sdf_smin": 0.0,
        "chromatic_ink": _chromatic_ink,
        "verso_mode": "mirrored" if has_verso_bleed_flag else "none",
        "ledger_weight_scale": float(staff_contrast_info["ledger_weight_scale"]),
    }
    context_g5: Dict[str, Any] = dict(manuscript_summary.get("context_g5") or {
        "non_gt_text_leak": False,
        "erased_noteheads": False,
        "furniture_tags": [],
        "prose_gt_boxes": [],
        "crossing_markup_tags": [],
        "residual_ink_contrast_min": 1.0,
        "crossing_mark_frac": 0.0,
    })
    context_g5["prose_gt_boxes"] = manuscript_marks.canonicalize_prose_gt_boxes(prose_boxes)

    resolved_handoff_era = _resolve_handoff_era(style, eff_hist_era=eff_hist_era, eff_hist_clean=eff_hist_clean)
    suggested_profile = _suggest_degrade_profile(
        style,
        surface_mode=surface_mode,
        resolved_era=resolved_handoff_era,
        eff_hist_era=eff_hist_era,
        eff_hist_clean=eff_hist_clean,
        eff_dense_archival=eff_dense_archival,
        eff_sepia_mode=eff_sepia_mode,
        requested_mtf=requested_mtf_profile,
    )
    safe_content_bbox, margin_clearance_px = _compute_safe_content_bbox_and_margins(
        systems, prose_boxes, page_w=page_w, page_h=page_h
    )
    handoff_meta: Dict[str, Any] = {
        "substrate_mode": eff_substrate_mode,
        "surface_mode": surface_mode,
        "suggested_profile": suggested_profile,
        "era": resolved_handoff_era,
        "safe_content_bbox": safe_content_bbox,
        "margin_clearance_px": margin_clearance_px,
        "ink_defects_baked": True,
    }
    if eff_motor_physics_prob > 0.0 and motor_kin_info.get("micro_v6_fields"):
        handoff_meta.setdefault("micro_v6", {}).update(motor_kin_info["micro_v6_fields"])

    gt_payload: Dict[str, Any] = {
        "score_title": score.title,
        "source_path": _source_path_str,
        "style": display_style_name,
        "seed": seed,
        "page_w": page_w,
        "page_h": page_h,
        "clean_paper": bool(clean_paper),
        "substrate_mode": eff_substrate_mode,
        "historical_clean": bool(eff_hist_clean),
        "historical_era": bool(eff_hist_era),
        "era": str(style.get("era") or ""),
        "sepia_mode": eff_sepia_mode or "none",
        "dense_landscape": bool(eff_dense_landscape),
        "dense_archival": bool(eff_dense_archival),
        "archival_layout_profile": style.get("archival_layout_profile"),
        "hairline_ink_mode": style.get("hairline_ink_mode"),
        "scanner_border_mode": style.get("scanner_border_mode", "none"),
        "scanner_mtf_profile": eff_mtf_profile,
        "n_blank_prerule_staves": sum(len(s.staves) for s in systems if s.is_blank_prerule),
        "verso_bleed_alpha": verso_bleed_val,
        "omit_cont_header_prob": float(eff_omit_cont_prob),
        "omit_cont_header": bool(any_cont_header_omitted),
        "omit_cont_time_prob": float(eff_omit_cont_time_prob),
        "omit_cont_time": bool(any_cont_time_omitted),
        "omit_continuation_clefs_keys": bool(eff_omit_cont_clefs_keys),
        "is_continuation_page": bool(eff_is_continuation_page),
        "l3_script_style": l3_script_style_val,
        "layer3_counts": layer3_counts,
        "style_metadata": style_metadata,
        "handoff_meta": handoff_meta,
        "prose_boxes": prose_boxes,
        "spatial_v6": spatial_v6,
        "phys_v7": phys_v7,
        "context_g5": context_g5,
        "m10_distractors": list(_m10_distractors_drawn),
        "systems": gt_systems,
    }
    if eff_hide_empty_staves:
        gt_payload["hide_empty_staves"] = True
    if mrep_injected_measures is not None:
        gt_payload["mrep_injected_measures"] = mrep_injected_measures
    if group1d_provenance is not None:
        gt_payload["group1d"] = _clean_json_val(group1d_provenance)
    _deleted_bar_slots_json = [s.to_json() for s in deleted_bar_slots]
    gt_payload["group1d_realised"] = {
        "generator": macro_topologies.GROUP1D_VERSION,
        "intra_system_blank_count": int(style.get("intra_system_blank_count") or 0),
        "n_intra_system_blank_staves": sum(1 for s in systems if s.intra_system_blank_of is not None),
        "prerule_keep_tacet_staves": bool(style.get("prerule_keep_tacet_staves", False)),
        "inter_system_blank_count_max": int(style.get("inter_system_blank_count_max") or 2),
        "zero_inter_system_gap": bool(style.get("zero_inter_system_gap", False)),
        "faint_prerule_brace_blend": float(_faint_brace_c),
        "faint_prerule_blank_group_braces": len(_faint_brace_log),
        "deleted_bar_slots": _deleted_bar_slots_json,
        "gt_omits_deleted_bars": True,
    }
    if _deleted_bar_slots_json:
        # Top-level bbox list so coverage loss / R_cov can exclude deleted-bar regions
        # while keeping ink_occupancy_mask == 1 truthful on crossed-out ink.
        gt_payload["deleted_bar_slots"] = _deleted_bar_slots_json
    if occupancy_path is not None:
        gt_payload["ink_occupancy_mask"] = {
            "path": str(occupancy_path),
            "ink_pixels": int(canvas.ink_occupancy_mask.sum()),
            "semantics": "1 = deposited notation/staff/text ink support (alpha > 0); 0 = paper/stains/wear",
        }
    if _ribbon_diag is not None and _ribbon_diag.get("active"):
        gt_payload["ribbon_ductus"] = _ribbon_diag
    if manuscript_marks_log:
        gt_payload["manuscript_marks"] = manuscript_marks_log
        gt_payload["manuscript_summary"] = manuscript_summary

    if export_train_dir is not None:
        train_exports = _export_training_systems(
            score=gt_score,
            score_path=Path(_source_path_str),
            final_img=final_img,
            systems=systems,
            export_dir=Path(export_train_dir),
            stem=out_path.stem,
            max_parts=max_parts,
            style=style,
            deleted_rendered=[s.rendered_measure for s in deleted_bar_slots],
        )
        gt_payload["train_exports"] = train_exports

    gt_path = out_path.with_suffix(".json")
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


# Crisp public alias
render_score = render_score_handwritten

