"""Pure-Python text layout, skyline collision avoidance, and lyric/metadata geometry.

Provides three building blocks for engraved/handwritten score page layout:

1. ``StaffSkyline``: interval-based 2D box tracker supporting non-overlapping
   ``place_above`` and ``place_below`` placement with horizontal padding.
2. ``PageMetadataPlacement`` and ``compute_header_footer_layout``: page-level
   title, subtitle, composer/arranger, lyricist, copyright footer, and page
   number placement with guaranteed collision-free margins
   ``(required_top_px, required_bottom_px)``.
3. ``compute_system_lyric_baselines`` and ``compute_centered_hyphen_x``:
   flat per-system verse baselines and centered inter-syllable hyphen X
   coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. StaffSkyline — 2D Interval Collision Avoidance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkylineBox:
    """Axis-aligned occupied bounding box in page pixel coordinates."""

    x0: float
    x1: float
    y_top: float
    y_bot: float


class StaffSkyline:
    """Tracks occupied 2D regions around a staff (or page margin) for collision avoidance.

    Coordinates follow standard image space where ``y`` increases downward.
    """

    def __init__(self) -> None:
        self._boxes: List[SkylineBox] = []

    @property
    def boxes(self) -> Tuple[SkylineBox, ...]:
        """Return an immutable snapshot of all reserved boxes."""
        return tuple(self._boxes)

    def clear(self) -> None:
        """Remove all reserved boxes."""
        self._boxes.clear()

    def reserve(self, x0: float, x1: float, y_top: float, y_bot: float) -> SkylineBox:
        """Mark the normalized box ``[x0, x1] x [y_top, y_bot]`` as occupied."""
        nx0, nx1 = (float(x0), float(x1)) if x0 <= x1 else (float(x1), float(x0))
        ny0, ny1 = (float(y_top), float(y_bot)) if y_top <= y_bot else (float(y_bot), float(y_top))
        box = SkylineBox(x0=nx0, x1=nx1, y_top=ny0, y_bot=ny1)
        self._boxes.append(box)
        return box

    def overlaps(
        self,
        x0: float,
        x1: float,
        y_top: float,
        y_bot: float,
        pad: float = 0.0,
        vpad: float = 0.0,
    ) -> bool:
        """Return True if ``[x0 - pad, x1 + pad] x [y_top - vpad, y_bot + vpad]`` overlaps any box."""
        nx0, nx1 = (float(x0), float(x1)) if x0 <= x1 else (float(x1), float(x0))
        ny0, ny1 = (float(y_top), float(y_bot)) if y_top <= y_bot else (float(y_bot), float(y_top))
        hx0 = nx0 - float(pad)
        hx1 = nx1 + float(pad)
        vy0 = ny0 - float(vpad)
        vy1 = ny1 + float(vpad)
        for b in self._boxes:
            if b.x1 > hx0 and b.x0 < hx1 and b.y_bot > vy0 and b.y_top < vy1:
                return True
        return False

    def _x_overlapping(self, x0: float, x1: float, pad: float) -> List[SkylineBox]:
        nx0, nx1 = (float(x0), float(x1)) if x0 <= x1 else (float(x1), float(x0))
        hx0 = nx0 - float(pad)
        hx1 = nx1 + float(pad)
        return [b for b in self._boxes if b.x1 > hx0 and b.x0 < hx1]

    def query_above(
        self,
        x0: float,
        x1: float,
        height: float,
        base_y_bottom: float,
        pad: float = 2.0,
        min_y: float = 0.0,
        vpad: float = 0.0,
    ) -> float:
        """Compute the lowest non-overlapping ``y_bottom <= base_y_bottom`` without reserving."""
        h = max(0.0, float(height))
        base_bot = float(base_y_bottom)
        floor_y = float(min_y)
        vp = max(0.0, float(vpad))
        overlapping = self._x_overlapping(x0, x1, pad)

        y_bot = max(base_bot, floor_y + h)
        while overlapping:
            y_top = y_bot - h
            colliders = [
                b for b in overlapping if y_top < b.y_bot + vp and y_bot > b.y_top - vp
            ]
            if not colliders:
                break
            next_y_bot = min(y_bot, max(b.y_top - vp for b in colliders))
            if next_y_bot >= y_bot - 1e-9:
                break
            y_bot = next_y_bot
            if y_bot - h < floor_y:
                y_bot = floor_y + h
                break

        if y_bot - h < floor_y:
            y_bot = floor_y + h
        return y_bot

    def place_above(
        self,
        x0: float,
        x1: float,
        height: float,
        base_y_bottom: float,
        pad: float = 2.0,
        min_y: float = 0.0,
        vpad: float = 0.0,
    ) -> float:
        """Place a box of ``height`` above/at ``base_y_bottom`` and reserve it.

        Returns the lowest (largest Y) non-overlapping ``y_bottom <= base_y_bottom``
        whose vertical span ``[y_bottom - height, y_bottom]`` does not collide with
        any reserved box overlapping ``[x0 - pad, x1 + pad]``, clamped so
        ``y_bottom - height >= min_y``.
        """
        h = max(0.0, float(height))
        y_bot = self.query_above(x0, x1, h, base_y_bottom, pad=pad, min_y=min_y, vpad=vpad)
        self.reserve(x0, x1, y_bot - h, y_bot)
        return y_bot

    def place_below(
        self,
        x0: float,
        x1: float,
        height: float,
        base_y_top: float,
        pad: float = 2.0,
        max_y: float = 1e9,
        vpad: float = 0.0,
    ) -> float:
        """Place a box of ``height`` below/at ``base_y_top`` and reserve it.

        Returns the highest (smallest Y) non-overlapping ``y_top >= base_y_top``
        whose vertical span ``[y_top, y_top + height]`` does not collide with
        any reserved box overlapping ``[x0 - pad, x1 + pad]``, clamped so
        ``y_top + height <= max_y``.
        """
        h = max(0.0, float(height))
        base_top = float(base_y_top)
        ceil_y = float(max_y)
        vp = max(0.0, float(vpad))
        overlapping = self._x_overlapping(x0, x1, pad)

        y_top = min(base_top, ceil_y - h)
        while overlapping:
            y_bot = y_top + h
            colliders = [
                b for b in overlapping if y_top < b.y_bot + vp and y_bot > b.y_top - vp
            ]
            if not colliders:
                break
            next_y_top = max(y_top, min(b.y_bot + vp for b in colliders))
            if next_y_top <= y_top + 1e-9:
                break
            y_top = next_y_top
            if y_top + h > ceil_y:
                y_top = ceil_y - h
                break

        if y_top + h > ceil_y:
            y_top = ceil_y - h

        self.reserve(x0, x1, y_top, y_top + h)
        return y_top


# ---------------------------------------------------------------------------
# 2. PageMetadataPlacement & compute_header_footer_layout
# ---------------------------------------------------------------------------

_ASCENT_RATIO = 0.85
_DESCENT_RATIO = 0.25
_TOTAL_HEIGHT_RATIO = _ASCENT_RATIO + _DESCENT_RATIO  # 1.10

_COMPOSER_ROLES = frozenset({"composer", "arranger", "music", ""})
_LYRICIST_ROLES = frozenset(
    {"lyricist", "poet", "words", "text", "librettist", "translator"}
)


def estimate_text_width(text: str, size_px: float) -> float:
    """Estimate rendered text width in pixels from character count and casing."""
    if not text or size_px <= 0.0:
        return 0.0
    letters = [ch for ch in text if ch.isalpha()]
    upper_frac = (
        sum(1 for ch in letters if ch.isupper()) / float(len(letters))
        if letters
        else 0.0
    )
    char_ratio = 0.60 if upper_frac > 0.60 else 0.54
    return max(size_px * 0.45, len(text) * size_px * char_ratio)


def _fit_size_to_width(
    text: str,
    target_size_px: float,
    max_width_px: float,
    min_size_px: float,
) -> float:
    est_w = estimate_text_width(text, target_size_px)
    if est_w <= max_width_px or est_w <= 1e-6 or max_width_px <= 0.0:
        return target_size_px
    scaled = target_size_px * (max_width_px / est_w)
    return max(min_size_px, scaled)


def _horizontal_span(x_anchor: float, width: float, align: str) -> Tuple[float, float]:
    if align == "center":
        return (x_anchor - 0.5 * width, x_anchor + 0.5 * width)
    if align == "right":
        return (x_anchor - width, x_anchor)
    return (x_anchor, x_anchor + width)


def _clamp_horizontal_span(
    x_anchor: float,
    width: float,
    align: str,
    min_x: float,
    max_x: float,
) -> Tuple[float, float, float]:
    """Shift ``(x_anchor, x0, x1)`` together so ``bbox`` stays synced on margin clamp."""
    x0, x1 = _horizontal_span(x_anchor, width, align)
    if x0 < min_x:
        shift = min_x - x0
        x0 += shift
        x1 += shift
        x_anchor += shift
    if x1 > max_x:
        shift = x1 - max_x
        x0 -= shift
        x1 -= shift
        x_anchor -= shift
    return (x_anchor, x0, x1)


@dataclass(frozen=True)
class PageMetadataPlacement:
    """Positioned metadata/header/footer text element on a score page."""

    text: str
    prose_class: str
    x: float
    y: float
    size_px: float
    align: str
    role: str

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """Estimated ``(x0, y_top, x1, y_bot)`` bounding box in page pixels."""
        w = estimate_text_width(self.text, self.size_px)
        x0, x1 = _horizontal_span(self.x, w, self.align)
        y_top = self.y - _ASCENT_RATIO * self.size_px
        y_bot = self.y + _DESCENT_RATIO * self.size_px
        return (x0, y_top, x1, y_bot)


def _extract_credits_for_page(score: Any, page_index: int) -> List[Any]:
    credits = getattr(score, "credits", None) or ()
    target_page = page_index + 1
    out: List[Any] = []
    for cr in credits:
        cr_page = getattr(cr, "page", None)
        if cr_page is not None and int(cr_page) != target_page:
            continue
        txt = (getattr(cr, "text", None) or "").strip()
        if txt:
            out.append(cr)
    return out


def compute_header_footer_layout(
    score: Any,
    page_w: float,
    page_h: float,
    sp: float,
    page_index: int = 0,
    total_pages: int = 1,
    *,
    margin_x: Optional[float] = None,
    margin_top: Optional[float] = None,
    margin_bottom: Optional[float] = None,
) -> Tuple[List[PageMetadataPlacement], float, float]:
    """Compute collision-free header/footer placements and required page margins.

    Returns ``(placements, required_top_px, required_bottom_px)`` so callers
    such as ``layout_score_pages`` can reserve exact top and bottom margins and
    never collide System 0 or the bottom system with headers or footers.
    """
    pw = max(120.0, float(page_w))
    ph = max(120.0, float(page_h))
    sp_f = max(4.0, float(sp))
    mx = float(margin_x) if margin_x is not None else max(20.0, pw * 0.06)
    print_w = max(40.0, pw - 2.0 * mx)

    base_top = float(margin_top) if margin_top is not None else max(24.0, ph * 0.045)
    base_bot = float(margin_bottom) if margin_bottom is not None else max(24.0, ph * 0.045)

    header_start_y = max(12.0, min(base_top * 0.65, ph * 0.032))
    footer_end_y = ph - max(12.0, min(base_bot * 0.55, ph * 0.025))

    header_sky = StaffSkyline()
    footer_sky = StaffSkyline()
    placements: List[PageMetadataPlacement] = []

    page_credits = _extract_credits_for_page(score, page_index)
    seen_texts: set[str] = set()

    def _mark_seen(txt: str) -> str:
        norm = " ".join(txt.split()).casefold()
        seen_texts.add(norm)
        return norm

    def _is_seen(txt: str) -> bool:
        return " ".join(txt.split()).casefold() in seen_texts

    def _place_header(
        text: str,
        prose_class: str,
        x_anchor: float,
        align: str,
        target_size: float,
        min_y_top: float,
        role: str,
        max_w: Optional[float] = None,
    ) -> None:
        sz = _fit_size_to_width(
            text,
            target_size,
            max_w if max_w is not None else print_w,
            min_size_px=max(6.0, sp_f * 0.72),
        )
        w = estimate_text_width(text, sz)
        x_anchor, x0, x1 = _clamp_horizontal_span(x_anchor, w, align, mx, pw - mx)
        h = _TOTAL_HEIGHT_RATIO * sz
        y_top = header_sky.place_below(
            x0,
            x1,
            h,
            min_y_top,
            pad=sp_f * 0.60,
            max_y=ph * 0.45,
            vpad=sp_f * 0.35,
        )
        placements.append(
            PageMetadataPlacement(
                text=text,
                prose_class=prose_class,
                x=x_anchor,
                y=y_top + _ASCENT_RATIO * sz,
                size_px=sz,
                align=align,
                role=role,
            )
        )
        _mark_seen(text)

    def _place_footer(
        text: str,
        prose_class: str,
        x_anchor: float,
        align: str,
        target_size: float,
        max_y_bot: float,
        role: str,
        max_w: Optional[float] = None,
    ) -> None:
        sz = _fit_size_to_width(
            text,
            target_size,
            max_w if max_w is not None else print_w,
            min_size_px=max(6.0, sp_f * 0.65),
        )
        w = estimate_text_width(text, sz)
        x_anchor, x0, x1 = _clamp_horizontal_span(x_anchor, w, align, mx, pw - mx)
        h = _TOTAL_HEIGHT_RATIO * sz
        y_bot = footer_sky.place_above(
            x0,
            x1,
            h,
            max_y_bot,
            pad=sp_f * 0.60,
            min_y=ph * 0.55,
            vpad=sp_f * 0.35,
        )
        placements.append(
            PageMetadataPlacement(
                text=text,
                prose_class=prose_class,
                x=x_anchor,
                y=y_bot - _DESCENT_RATIO * sz,
                size_px=sz,
                align=align,
                role=role,
            )
        )
        _mark_seen(text)

    # ------------------------------------------------------------------
    # Page 0 Header Block: Title, Subtitle, Composer/Arranger, Lyricist
    # ------------------------------------------------------------------
    if page_index == 0:
        work_title = (getattr(score, "work_title", None) or "").strip()
        fallback_title = (getattr(score, "title", None) or "").strip()
        credit_title = next(
            (
                (getattr(c, "text", None) or "").strip()
                for c in page_credits
                if (getattr(c, "credit_type", None) or "").strip().lower() == "title"
            ),
            "",
        )
        title_text = work_title or credit_title or fallback_title
        if title_text:
            _place_header(
                title_text,
                "title_header",
                pw * 0.5,
                "center",
                sp_f * 2.1,
                header_start_y,
                "title",
                max_w=print_w,
            )

        # Optional centered subtitle (movement_title / work_number / credit subtitle)
        movement_title = (getattr(score, "movement_title", None) or "").strip()
        work_number = (getattr(score, "work_number", None) or "").strip()
        sub_parts: List[str] = []
        for candidate in (work_number, movement_title):
            if candidate and not _is_seen(candidate) and candidate not in sub_parts:
                sub_parts.append(candidate)
        if not sub_parts:
            credit_sub = next(
                (
                    (getattr(c, "text", None) or "").strip()
                    for c in page_credits
                    if (getattr(c, "credit_type", None) or "").strip().lower() == "subtitle"
                ),
                "",
            )
            if credit_sub and not _is_seen(credit_sub):
                sub_parts.append(credit_sub)
        if sub_parts:
            subtitle_text = " — ".join(sub_parts)
            sub_start_y = (
                max(b.y_bot for b in header_sky.boxes) + sp_f * 0.45
                if header_sky.boxes
                else header_start_y
            )
            _place_header(
                subtitle_text,
                "subtitle",
                pw * 0.5,
                "center",
                sp_f * 1.35,
                sub_start_y,
                "subtitle",
                max_w=print_w * 0.90,
            )

        # Creators row(s) strictly below title/subtitle
        credits_row_y = (
            max(b.y_bot for b in header_sky.boxes) + sp_f * 0.65
            if header_sky.boxes
            else header_start_y
        )

        raw_creators = list(getattr(score, "creators", None) or ())
        composers: List[Tuple[str, str]] = []
        lyricists: List[Tuple[str, str]] = []
        for raw_role, raw_name in raw_creators:
            name = (raw_name or "").strip()
            if not name:
                continue
            role_norm = (raw_role or "").strip().lower()
            if role_norm in _LYRICIST_ROLES:
                lyricists.append(("lyricist", name))
            elif role_norm == "arranger":
                composers.append(("arranger", name))
            elif role_norm in _COMPOSER_ROLES:
                composers.append(("composer", name))
            else:
                composers.append(("composer", name))

        # Backfill from ScoreCredit if creators list had none for that side
        if not composers:
            for cr in page_credits:
                ct = (getattr(cr, "credit_type", None) or "").strip().lower()
                if ct in ("composer", "arranger"):
                    txt = (getattr(cr, "text", None) or "").strip()
                    if txt and not _is_seen(txt):
                        composers.append((ct, txt))
        if not lyricists:
            for cr in page_credits:
                ct = (getattr(cr, "credit_type", None) or "").strip().lower()
                if ct in ("lyricist", "poet"):
                    txt = (getattr(cr, "text", None) or "").strip()
                    if txt and not _is_seen(txt):
                        lyricists.append(("lyricist", txt))

        for role_lbl, name in composers:
            if _is_seen(name):
                continue
            _place_header(
                name,
                "composer_credit",
                pw - mx,
                "right",
                sp_f * 1.15,
                credits_row_y,
                role_lbl,
                max_w=print_w * 0.68,
            )

        for role_lbl, name in lyricists:
            if _is_seen(name):
                continue
            _place_header(
                name,
                "lyricist_arranger",
                mx,
                "left",
                sp_f * 1.15,
                credits_row_y,
                role_lbl,
                max_w=print_w * 0.68,
            )

    # ------------------------------------------------------------------
    # Bottom Copyright Footer (`rights`) & Page Number
    # ------------------------------------------------------------------
    raw_rights = [
        (r or "").strip() for r in (getattr(score, "rights", None) or ()) if (r or "").strip()
    ]
    if not raw_rights:
        for cr in page_credits:
            ct = (getattr(cr, "credit_type", None) or "").strip().lower()
            if ct in ("rights", "copyright"):
                txt = (getattr(cr, "text", None) or "").strip()
                if txt:
                    raw_rights.append(txt)

    if page_index == 0 and raw_rights:
        # Stack bottom-up if multiple rights lines exist
        for r_txt in reversed(raw_rights):
            if _is_seen(r_txt):
                continue
            _place_footer(
                r_txt,
                "copyright_footer",
                pw * 0.5,
                "center",
                sp_f * 0.90,
                footer_end_y,
                "copyright",
                max_w=print_w * 0.85,
            )

    if total_pages > 1 or page_index > 0:
        pg_label = str(page_index + 1)
        if page_index == 0:
            # Page 0: bottom-right corner so top-right stays clean for composer
            _place_footer(
                pg_label,
                "page_number",
                pw - mx,
                "right",
                sp_f * 1.05,
                footer_end_y,
                "page_number",
                max_w=print_w * 0.20,
            )
        else:
            # Continuation pages: outer top corner (even 1-based page left, odd right)
            one_based = page_index + 1
            is_left_corner = (one_based % 2) == 0
            _place_header(
                pg_label,
                "page_number",
                mx if is_left_corner else (pw - mx),
                "left" if is_left_corner else "right",
                sp_f * 1.05,
                header_start_y,
                "page_number",
                max_w=print_w * 0.20,
            )

    # ------------------------------------------------------------------
    # Required Top & Bottom Margins (guaranteed non-collision w/ systems)
    # ------------------------------------------------------------------
    top_clearance = max(2.0 * sp_f, 18.0)
    bot_clearance = max(2.0 * sp_f, 18.0)

    if header_sky.boxes:
        max_hdr_bot = max(b.y_bot for b in header_sky.boxes)
        required_top_px = max(base_top, max_hdr_bot + top_clearance)
    else:
        required_top_px = base_top

    if footer_sky.boxes:
        min_ftr_top = min(b.y_top for b in footer_sky.boxes)
        required_bottom_px = max(base_bot, (ph - min_ftr_top) + bot_clearance)
    else:
        required_bottom_px = base_bot

    return (placements, float(required_top_px), float(required_bottom_px))


# ---------------------------------------------------------------------------
# 3. Lyric Baselines & Centered Hyphen X Coordinates
# ---------------------------------------------------------------------------


def compute_system_lyric_baselines(
    staff_y_center: float,
    sp: float,
    lowest_note_stem_y: float,
    num_verses: int = 1,
    *,
    verse_indices: Optional[Iterable[int]] = None,
    min_staff_offset_sp: float = 4.25,
    note_clearance_sp: float = 1.15,
    verse_step_sp: float = 1.35,
) -> Dict[int, float]:
    """Compute unified, flat per-system lyric baselines ``{verse_idx: y_baseline}``.

    Ensures all syllables of a given verse across the entire system share a
    single horizontal baseline cleared below ``lowest_note_stem_y``.
    """
    sp_f = max(1.0, float(sp))
    if verse_indices is not None:
        sorted_verses = sorted({int(v) for v in verse_indices})
    else:
        n_v = int(num_verses)
        if n_v <= 0:
            return {}
        sorted_verses = list(range(1, n_v + 1))

    if not sorted_verses:
        return {}

    base_y = max(
        float(staff_y_center) + float(min_staff_offset_sp) * sp_f,
        float(lowest_note_stem_y) + float(note_clearance_sp) * sp_f,
    )
    step = float(verse_step_sp) * sp_f
    return {
        v_idx: base_y + row_idx * step
        for row_idx, v_idx in enumerate(sorted_verses)
    }


@dataclass(frozen=True)
class LyricSyllableSpan:
    """Horizontal span and MusicXML syllabic tag for a rendered lyric syllable."""

    x_start: float
    x_end: float
    syllabic: str  # 'single' | 'begin' | 'middle' | 'end'
    verse: int = 1
    text: str = ""


def _coerce_syllable_span(item: Any) -> LyricSyllableSpan:
    if isinstance(item, LyricSyllableSpan):
        return item
    if isinstance(item, dict):
        return LyricSyllableSpan(
            x_start=float(item.get("x_start", item.get("x0", 0.0))),
            x_end=float(item.get("x_end", item.get("x1", 0.0))),
            syllabic=str(item.get("syllabic", "single")).strip().lower(),
            verse=int(item.get("verse", 1)),
            text=str(item.get("text", "")),
        )
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            return LyricSyllableSpan(
                x_start=float(item[0]),
                x_end=float(item[1]),
                syllabic=str(item[2]).strip().lower(),
                verse=1,
            )
        if len(item) >= 4:
            # Support either (verse, x_start, x_end, syllabic) or (x_start, x_end, syllabic, verse)
            if isinstance(item[2], str):
                return LyricSyllableSpan(
                    x_start=float(item[0]),
                    x_end=float(item[1]),
                    syllabic=item[2].strip().lower(),
                    verse=int(item[3]),
                )
            return LyricSyllableSpan(
                x_start=float(item[1]),
                x_end=float(item[2]),
                syllabic=str(item[3]).strip().lower(),
                verse=int(item[0]),
            )
    return LyricSyllableSpan(
        x_start=float(getattr(item, "x_start", getattr(item, "x0", 0.0))),
        x_end=float(getattr(item, "x_end", getattr(item, "x1", 0.0))),
        syllabic=str(getattr(item, "syllabic", "single")).strip().lower(),
        verse=int(getattr(item, "verse", 1)),
        text=str(getattr(item, "text", "")),
    )


def compute_lyric_hyphens_by_verse(
    syllables: Sequence[Any],
    *,
    min_gap_px: float = 0.0,
    max_single_gap_px: Optional[float] = None,
) -> Dict[int, List[float]]:
    """Compute centered hyphen X positions grouped by verse index.

    For each verse, places centered hyphens between adjacent ``begin``/``middle``
    and subsequent ``middle``/``end`` syllables whose horizontal gap exceeds
    ``min_gap_px``. When ``max_single_gap_px`` is set and a gap exceeds it,
    multiple evenly spaced hyphens are emitted across the span.
    """
    by_verse: Dict[int, List[LyricSyllableSpan]] = {}
    for raw in syllables:
        spn = _coerce_syllable_span(raw)
        by_verse.setdefault(spn.verse, []).append(spn)

    result: Dict[int, List[float]] = {}
    for verse_idx in sorted(by_verse):
        seq = sorted(by_verse[verse_idx], key=lambda s: (s.x_start, s.x_end))
        xs: List[float] = []
        for idx in range(len(seq) - 1):
            curr = seq[idx]
            nxt = seq[idx + 1]
            if curr.syllabic not in ("begin", "middle"):
                continue
            if nxt.syllabic not in ("middle", "end"):
                continue
            gap = nxt.x_start - curr.x_end
            if gap <= min_gap_px:
                continue
            if max_single_gap_px is not None and max_single_gap_px > 0.0 and gap > max_single_gap_px:
                count = max(2, int(gap // max_single_gap_px) + 1)
                for j in range(1, count + 1):
                    xs.append(curr.x_end + gap * (float(j) / float(count + 1)))
            else:
                xs.append(0.5 * (curr.x_end + nxt.x_start))
        if xs:
            result[verse_idx] = xs
    return result


def compute_centered_hyphen_x(
    syllables: Sequence[Any],
    *,
    min_gap_px: float = 0.0,
    max_single_gap_px: Optional[float] = None,
) -> List[float]:
    """Return a flat list of centered hyphen X positions between syllables.

    Pairs ``begin``/``middle`` syllables with subsequent ``middle``/``end``
    syllables within the same verse.
    """
    grouped = compute_lyric_hyphens_by_verse(
        syllables,
        min_gap_px=min_gap_px,
        max_single_gap_px=max_single_gap_px,
    )
    out: List[float] = []
    for verse_idx in sorted(grouped):
        out.extend(grouped[verse_idx])
    return out
