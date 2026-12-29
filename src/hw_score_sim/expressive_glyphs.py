"""86 handwritten secondary & expressive glyph archetypes across 13 registries.

Covers slurs/ties (10), time signatures (10, activating C / cut-time), dynamics (8),
hairpins (8), articulations & ornaments (8, incl. Keil wedges, tr~~~, baroque +,
mordents, tent/horseshoe/flat fermatas), augmentation dots (6), tuplets (6),
grace slashes (5), arpeggio squiggles (5), courtesy brackets (5), braces (5),
voltas (5), and multi-bar rests (5).

Pure NumPy + StrokeCanvas primitives with fresh per-instance motor jitter.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .stroke_engine import (
    RGBLike,
    StrokeCanvas,
    draw_calligraphic_polyline,
    draw_filled_blob,
)

# ---------------------------------------------------------------------------
# 13 Expressive Archetype Registries (86 Archetypes Total)
# ---------------------------------------------------------------------------

SLUR_ARCHETYPES: Tuple[str, ...] = (
    "classic_tapered_arc",       # Balanced cubic + subtle inner belly thickening
    "high_romantic_dome",        # Tall 1.55x Chopin/Liszt arch, gossamer tapered ends
    "flat_hurried_bridge",       # Low, nearly flat straight-topped Beethoven sketch bridge
    "asymmetric_swoop_left",     # Apex pulled left (22%), long trailing right tail
    "asymmetric_swoop_right",    # Late-rising apex (78%), brisk right drop
    "hooked_serif_ends",         # Tiny inward vertical terminal hooks at both ends
    "angular_bracket_tie",       # 20th-c. Stravinsky trapezoidal 3-segment tie/slur
    "heavy_broad_nib_crescent",  # Thick calligraphic crescent with 2.2x belly double-pass
    "dashed_editorial_slur",     # 4-7 broken dash segments (editorial/modernist phrasing)
    "overshoot_whip_slur",       # Wild romantic/jazz ends whipping past noteheads
)

# Wave C: Independent tie archetypes (never inherit dashed_editorial_slur or overshoot_whip_slur)
TIE_ARCHETYPES: Tuple[str, ...] = (
    "classic_tapered_arc",       # Balanced low tie arc
    "ultra_flat_tie",            # Ultra-low 0.35-0.55*sp modern/copyist tie
    "shallow_arc_tie",           # Gentle shallow arc tie
    "flat_hurried_bridge",       # Low straight-topped hurried tie bridge
)

CHORD_TIE_DIRECTION_MODES: Tuple[str, ...] = (
    "outer_opposing",            # Upper chord ties arch up (-1), lower chord ties arch down (+1)
    "uniform_stem_opp",          # All chord ties arch uniformly opposite stem direction
)

TUPLET_BEAMED_BRACKET_POLICIES: Tuple[str, ...] = (
    "always",                    # Always draw tuplet bracket per tuplet_archetype
    "omit_beamed_only",          # Omit bracket on fully-beamed tuplets; keep on unbeamed/rest-mixed
    "never",                     # Omit tuplet bracket on all tuplets (bare numeral only)
)

TIMESIG_ARCHETYPES: Tuple[str, ...] = (
    "classic_engraved",          # Balanced numerals centered on lines 2 & 4
    "common_cut_c_symbol",       # Activates 4/4 -> 'C', 2/2 -> 'C|' alla breve
    "giant_oversized_broadcast", # Stravinsky/Hollywood conductor 1.55x giant numerals
    "baroque_quill_florid",      # Swashed 18th-c. quill numerals + ornate C / C|
    "jazz_realbook_chisel",      # Bold slanted felt-tip numerals, open 4, crossed 7
    "spindly_tall_compressed",   # Narrow 0.62x width, tall 1.25x height Romantic numerals
    "slashed_fraction_bar",      # Horizontal/diagonal fraction bar between num & den
    "staggered_diagonal_meter",  # Hurried diagonal offset (num left-up, den right-down)
    "hairline_minimal_pencil",   # Ultra-thin 0.55x graphite sketch numerals
    "heavy_box_framed_meter",    # Bold double-stroke numerals with rehearsal corner ticks
    "inline_diagonal_fraction",  # Side-by-side '3/4' with diagonal slash across staff center
)

DYNAMIC_ARCHETYPES: Tuple[str, ...] = (
    "classic_italic_engraved",   # Balanced cursive italic, medium nib contrast
    "romantic_flourish_swash",   # Tall sweeping S-curve 'f' with upper/lower spirals
    "beethoven_slashed_bold",    # Heavy violent thick stroke, stabbing 'f' crossbar, pooling
    "jazz_block_marker",         # Upright/backslant thick felt-tip block letters
    "hairline_delicate_salon",   # Whisper-thin 0.25mm needle cursive, compact 'pp'/'mp'
    "hurried_scribble_ligature", # Continuous cursive baseline-joined ligature ('mf','sfz')
    "baroque_spelled_dot",       # 18th-c. serifed 'p.' / 'f.' with trailing period dot
    "underlined_conductor_emph", # Bold dynamic with brisk slanted underline flourish
)

HAIRPIN_ARCHETYPES: Tuple[str, ...] = (
    "classic_straight_wedge",    # Clean straight tapered two-arm wedge
    "bowed_curved_arms",         # Organic outward/inward curved Romantic arcs
    "wide_flared_dramatic",      # Wide 1.15*sp aperture, heavy stroke toward open end
    "narrow_needle_slit",        # Razor-thin 0.26*sp aperture, whisper hairline
    "open_vertex_gap",           # Hurried arms leaving 0.30*sp gap at apex
    "crossed_overshoot_x",       # Fast Beethoven/studio strokes crossing past apex ('x')
    "niente_circle_vertex",      # Small hand-drawn 'o' (al/dal niente) at closed apex
    "asymmetric_tilted_wedge",   # One horizontal arm + one steeply angled arm
)

ARTICULATION_ARCHETYPES: Tuple[str, ...] = (
    "classic_engraved",          # Round dot, crisp '>', neat tenuto, semicircular fermata, 'tr'
    "keil_baroque_wedge",        # 18th-c. Mozart/Bach vertical Keil wedge staccato, baroque '+' trill
    "romantic_expressive_trill", # Full 'tr~~~' wavy extension, wide swooping fermata, curved '>'
    "tent_angular_modern",       # Triangular tent fermata ('^'+dot), razor geometric '>'/'^'
    "horseshoe_deep_fermata",    # Deep U-shaped horseshoe fermata, heavy ink-blot staccato
    "flat_squared_fermata",      # Flat-topped squared-arch fermata, short-dash staccato
    "hurried_slash_flick",       # Diagonal pen-flick staccato, quick V-hook accent, '~' trill
    "heavy_jazz_marker",         # Oversized felt-tip rooftop '^', bold wide '>', fat tenuto, 'tr~~~'
)

DOT_ARCHETYPES: Tuple[str, ...] = (
    "classic_round_dot",         # Clean circular ink dot
    "tiny_pinprick",             # Microscopic 0.08*sp needle prick
    "heavy_ink_blot",            # Oversized 0.24*sp wet-ink pooled blob
    "diagonal_pen_flick",        # Hurried 45-deg comma/tick stroke (Bach/Beethoven MSS)
    "horizontal_micro_dash",     # Short flat broad-nib horizontal dash
    "diamond_broad_nib",         # 45-deg lozenge/diamond nib impression
)

TUPLET_ARCHETYPES: Tuple[str, ...] = (
    "classic_square_hook",       # Split straight arms + 90-deg end hooks + numeral
    "slur_arc_tuplet",           # Curved Romantic slur-arc + nested numeral
    "numeral_only_bare",         # Bare handwritten numeral (no bracket)
    "ratio_colon_bracket",       # Modernist explicit ratio ('3:2', '5:4') in split bracket
    "slanted_diagonal_hooks",    # 45-deg inward diagonal end ticks (hurried copyist)
    "continuous_over_bar",       # Unbroken straight bar with numeral perched above/below
    "split_curved_arc",          # Two curved arms broken around centered numeral (Romantic/Jazz/student)
    "headless_bar",              # Split horizontal/sloped arms without vertical end hooks
)

GRACE_SLASH_ARCHETYPES: Tuple[str, ...] = (
    "classic_diagonal_cut",      # Clean 40-deg slash across stem/flag
    "steep_whip_slash",          # Steep 62-deg curved whip cut
    "horizontal_crossbar",       # Nearly flat crossbar cutting stem
    "curved_hook_cut",           # C-curved calligraphic swoosh through flag
    "double_thick_jazz_cut",     # Heavy marker slash with slight double-pass
)

ARPEGGIO_ARCHETYPES: Tuple[str, ...] = (
    "classic_sinusoid_wave",     # Smooth vertical sinusoidal squiggle
    "sharp_zigzag_sawtooth",     # Crisp angular Z-zigzag
    "up_arrow_arpeggio",         # Wavy roll topped with upward arrowhead
    "down_arrow_arpeggio",       # Wavy roll with downward arrowhead at bottom
    "bracket_non_arp_roll",      # Vertical bracket with angled/hooked wings
    "curved_roll_arc",           # Smooth single C-shaped calligraphic roll arc
)

COURTESY_ARCHETYPES: Tuple[str, ...] = (
    "classic_round_parens",      # Curved '(' ')'
    "square_editorial_brackets", # Crisp '[' ']' editorial brackets
    "tall_narrow_parens",        # Spindly tall thin arcs
    "hurried_c_ticks",           # Short stubby flanking ticks
    "wide_heavy_parens",         # Bold wide-set parentheses
)

BRACE_ARCHETYPES: Tuple[str, ...] = (
    "classic_curly_brace",       # Mirrored S-curves meeting at center cusp
    "ornate_double_swash",       # Baroque/Romantic heavy center belly + curled finials
    "straight_square_bracket",   # Orchestral vertical spine + angled wing tips
    "hurried_single_c_arc",      # Fast sketch single C-arc connecting staves
    "angular_chevron_brace",     # Modernist/jazz crisp 2-segment '<' chevron
)

VOLTA_ARCHETYPES: Tuple[str, ...] = (
    "classic_open_right",        # Horizontal roof + left hook + '1.'
    "closed_box_both_hooks",     # Both left & right hooks drawn
    "angled_hook_jazz",          # 45-deg diagonal entry/exit hooks, bold numeral
    "slanted_roof_hurried",      # Rising/falling hand-drawn roof, loose hook
    "double_roof_editorial",     # Double-stroked thick top bar
)

VOLTA_HOOK_STYLES: Tuple[str, ...] = (
    "auto",
    "vertical_realbook",
    "angled",
    "classic",
)

VOLTA_HOOK_SHAPES: Tuple[str, ...] = (
    "straight",
    "flared",
    "chamfered",
)

VOLTA_LABEL_FORMATS: Tuple[str, ...] = (
    "auto",
    "dot",
    "bare",
    "ordinal",
    "range_dot",
    "range_bare",
    "comma_dot",
    "comma_bare",
)

MULTIBAR_ARCHETYPES: Tuple[str, ...] = (
    "classic_h_bar",                # Thick horizontal bar + vertical end serifs
    "slanted_diagonal_bar",         # Old-style diagonal thick bar between serifs
    "church_ladder_bars",           # Baroque/19th-c. stacked double-bar rest
    "thick_marker_block",           # Heavy felt-tip solid slab + overshoot serifs
    "thin_split_line_numeral",      # Thin line broken around centered numeral inside staff
    "kirchenpause_additive_blocks", # Traditional additive 4+2+1 bar Kirchenpause blocks
    "serifless_diagonal_beam",      # Bold slanted diagonal beam without vertical end serifs
)

NAVIGATION_ARCHETYPES: Tuple[str, ...] = (
    "classic_serif",             # Traditional serifed S-segno / classic oval coda
    "jazz_chisel_bold",          # Bold chisel-marker slanted segno & heavy coda
    "boxed_nav_glyph",           # Hand-drawn rehearsal box framing segno / coda
    "circled_segno_target_coda", # Circled segno / double-ring bullseye target coda
    "hurried_sketch",            # Brisk loose sketch S + slash-ticks / open-gap coda
)

TREMOLO_ARCHETYPES: Tuple[str, ...] = (
    "classic_stem_slash",        # Standard slanted stem slashes
    "z_buzz_unmeasured",         # Unmeasured buzz-roll Z across stem
    "steep_45",                  # Steep ~45-deg diagonal slashes
    "flat_bar",                  # Nearly horizontal flat bars
    "floating_side",             # Slashes offset to right side of stem
    "curved_quill",              # Calligraphic bowed quill slashes
    "heavy_wedge",               # Thick tapered wedge strokes
)

BOWING_ARCHETYPES: Tuple[str, ...] = (
    "engraved_thick_top",        # Classic thick-top down-bow & crisp V up-bow
    "filled_block_downbow",      # Solid heavy top block down-bow & bold V up-bow
    "thin_arch",                 # Rounded thin staple arch down-bow & delicate V up-bow
    "splayed_legs",              # Outward-splayed legs down-bow & wide splayed V up-bow
    "tall_narrow_v",             # Tall narrow staple down-bow & tall needle V up-bow
    "asymmetric_swoop_v",        # Asymmetric uneven down-bow & swooping right-arm V up-bow
)

EXPRESSIVE_REGISTRIES: Dict[str, Tuple[str, ...]] = {
    "slur_archetype": SLUR_ARCHETYPES,
    "timesig_archetype": TIMESIG_ARCHETYPES,
    "dynamic_archetype": DYNAMIC_ARCHETYPES,
    "hairpin_archetype": HAIRPIN_ARCHETYPES,
    "articulation_archetype": ARTICULATION_ARCHETYPES,
    "dot_archetype": DOT_ARCHETYPES,
    "tuplet_archetype": TUPLET_ARCHETYPES,
    "grace_slash_archetype": GRACE_SLASH_ARCHETYPES,
    "arpeggio_archetype": ARPEGGIO_ARCHETYPES,
    "courtesy_archetype": COURTESY_ARCHETYPES,
    "brace_archetype": BRACE_ARCHETYPES,
    "volta_archetype": VOLTA_ARCHETYPES,
    "multibar_archetype": MULTIBAR_ARCHETYPES,
}


# ---------------------------------------------------------------------------
# Deterministic Resolution (Backward-Compatible for all 234 Existing Styles)
# ---------------------------------------------------------------------------

def _stable_pick(seed_key: str, choices: Tuple[str, ...]) -> str:
    h = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return choices[int.from_bytes(h[:4], "big") % len(choices)]


_EXPRESSIVE_ERA_OVERRIDES: Dict[str, Dict[str, str]] = {
    "slur_archetype": {
        "chopin": "high_romantic_dome", "liszt": "high_romantic_dome",
        "beethoven": "flat_hurried_bridge", "stravinsky": "angular_bracket_tie",
        "modern": "angular_bracket_tie", "baroque": "hooked_serif_ends",
        "bach": "heavy_broad_nib_crescent", "jazz": "overshoot_whip_slur",
        "ellington": "overshoot_whip_slur",
    },
    "timesig_archetype": {
        "baroque": "baroque_quill_florid", "bach": "common_cut_c_symbol",
        "palestrina": "baroque_quill_florid", "renaissance": "baroque_quill_florid",
        "classical": "common_cut_c_symbol", "jazz": "jazz_realbook_chisel",
        "ellington": "jazz_realbook_chisel", "realbook": "jazz_realbook_chisel",
        "film": "giant_oversized_broadcast", "williams": "giant_oversized_broadcast",
        "studio": "giant_oversized_broadcast", "chopin": "spindly_tall_compressed",
        "ravel": "hairline_minimal_pencil", "student": "slashed_fraction_bar",
        "pencil": "hairline_minimal_pencil", "mahler": "heavy_box_framed_meter",
    },
    "dynamic_archetype": {
        "romantic": "romantic_flourish_swash", "chopin": "romantic_flourish_swash",
        "beethoven": "beethoven_slashed_bold", "mahler": "underlined_conductor_emph",
        "jazz": "jazz_block_marker", "ellington": "jazz_block_marker",
        "realbook": "jazz_block_marker", "baroque": "baroque_spelled_dot",
        "ravel": "hairline_delicate_salon", "salon": "hairline_delicate_salon",
        "conductor": "underlined_conductor_emph", "vivaldi": "hurried_scribble_ligature",
    },
    "hairpin_archetype": {
        "chopin": "bowed_curved_arms", "romantic": "bowed_curved_arms",
        "beethoven": "crossed_overshoot_x", "debussy": "narrow_needle_slit",
        "ravel": "narrow_needle_slit", "modern": "niente_circle_vertex",
        "prokofiev": "asymmetric_tilted_wedge", "jazz": "wide_flared_dramatic",
        "ellington": "wide_flared_dramatic",
    },
    "articulation_archetype": {
        "baroque": "keil_baroque_wedge", "mozart": "keil_baroque_wedge",
        "bach": "keil_baroque_wedge", "vivaldi": "keil_baroque_wedge",
        "romantic": "romantic_expressive_trill", "modern": "tent_angular_modern",
        "stravinsky": "tent_angular_modern", "prokofiev": "tent_angular_modern",
        "jazz": "heavy_jazz_marker", "realbook": "heavy_jazz_marker",
        "ellington": "heavy_jazz_marker",
    },
    "dot_archetype": {
        "bach": "diagonal_pen_flick", "vivaldi": "diagonal_pen_flick",
        "beethoven": "heavy_ink_blot", "mahler": "heavy_ink_blot",
        "baroque": "diamond_broad_nib", "palestrina": "diamond_broad_nib",
        "ravel": "tiny_pinprick", "hairline": "tiny_pinprick",
        "jazz": "horizontal_micro_dash", "ellington": "horizontal_micro_dash",
    },
    "tuplet_archetype": {
        "romantic": "slur_arc_tuplet", "chopin": "slur_arc_tuplet",
        "modern": "ratio_colon_bracket", "baroque": "numeral_only_bare",
        "jazz": "slanted_diagonal_hooks", "ellington": "slanted_diagonal_hooks",
    },
    "grace_slash_archetype": {
        "romantic": "steep_whip_slash", "baroque": "curved_hook_cut",
        "jazz": "double_thick_jazz_cut", "hurried": "horizontal_crossbar",
    },
    "arpeggio_archetype": {
        "modern": "sharp_zigzag_sawtooth", "romantic": "up_arrow_arpeggio",
        "baroque": "classic_sinusoid_wave",
    },
    "courtesy_archetype": {
        "modern": "square_editorial_brackets", "baroque": "square_editorial_brackets",
        "chopin": "tall_narrow_parens", "jazz": "wide_heavy_parens",
    },
    "brace_archetype": {
        "baroque": "ornate_double_swash", "palestrina": "ornate_double_swash",
        "modern": "straight_square_bracket", "mahler": "straight_square_bracket",
        "jazz": "angular_chevron_brace", "ellington": "angular_chevron_brace",
        "sketch": "hurried_single_c_arc", "vivaldi": "hurried_single_c_arc",
    },
    "volta_archetype": {
        "jazz": "angled_hook_jazz", "realbook": "angled_hook_jazz",
        "modern": "closed_box_both_hooks", "sketch": "slanted_roof_hurried",
    },
    "multibar_archetype": {
        "baroque": "church_ladder_bars", "romantic": "slanted_diagonal_bar",
        "jazz": "thick_marker_block", "modern": "thin_split_line_numeral",
    },
}


def resolve_expressive_archetype(style: Optional[dict], key: str) -> str:
    """Resolve a single expressive archetype key without hashing all 13 registries."""
    st = style or {}
    reg = EXPRESSIVE_REGISTRIES[key]
    val = st.get(key)
    if isinstance(val, str) and val in reg:
        return val
    # Physics overrides when no explicit key was supplied
    if key == "dot_archetype" and key not in st and float(st.get("stroke_scale", 1.0)) <= 0.65:
        return "tiny_pinprick"
    if key == "hairpin_archetype" and key not in st and float(st.get("wobble_px", 0.5)) >= 1.4:
        return "open_vertex_gap"
    name = str(st.get("name", "")).strip().lower()
    era = str(st.get("era", "")).strip().lower()
    for tok, arch in _EXPRESSIVE_ERA_OVERRIDES[key].items():
        if tok in name or tok in era:
            return arch
    if not name:
        return reg[0]
    return _stable_pick(f"{name}:{key}", reg)


def resolve_expressive_archetypes(style: Optional[dict]) -> Dict[str, str]:
    """Resolve all 13 expressive archetypes deterministically from style metadata.

    Explicit valid keys in ``style`` always win. Missing keys map via era/scribe
    cues + deterministic name hash so all 234 existing styles immediately gain
    diverse, era-coherent expressive glyphs with zero breaking changes.
    """
    return {k: resolve_expressive_archetype(style, k) for k in EXPRESSIVE_REGISTRIES}


# ---------------------------------------------------------------------------
# Shared Geometry Helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _cubic_basis(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    return mt**3, 3.0 * (mt**2) * t, 3.0 * mt * (t**2), t**3


@lru_cache(maxsize=64)
def _quad_basis(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    return mt**2, 2.0 * mt * t, t**2


def _eval_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int = 20) -> np.ndarray:
    b0, b1, b2, b3 = _cubic_basis(n)
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _eval_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n: int = 12) -> np.ndarray:
    b0, b1, b2 = _quad_basis(n)
    return b0 * p0 + b1 * p1 + b2 * p2


def _eval_catmull_rom(ctrl: np.ndarray, samples_per_seg: int = 7) -> np.ndarray:
    pts = np.asarray(ctrl, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    p_ext = np.vstack((2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]))
    out: List[np.ndarray] = []
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = p_ext[i], p_ext[i + 1], p_ext[i + 2], p_ext[i + 3]
        out.append(0.5 * ((2.0 * p1) + (-p0 + p2) * t
                          + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                          + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3))
    out.append(pts[-1:])
    return np.vstack(out)


def _xform(
    pts_norm: np.ndarray, cx: float, cy: float, sp: float,
    rng: np.random.Generator, style: dict,
    sx: float = 1.0, sy: float = 1.0, extra_slant: float = 0.0, jitter: float = 0.045,
) -> np.ndarray:
    pts = np.asarray(pts_norm, dtype=np.float64).copy()
    if jitter > 0.0:
        pts += rng.normal(0.0, jitter, size=pts.shape)
    slant = float(style.get("slant_deg", 0.0)) + extra_slant + float(rng.normal(0.0, 2.5))
    shear = math.tan(math.radians(float(np.clip(slant, -28.0, 28.0))))
    x = pts[:, 0] * sx - pts[:, 1] * shear
    y = pts[:, 1] * sy
    return np.column_stack((cx + x * sp, cy + y * sp))


def _st(style: dict, **overrides: Any) -> dict:
    s = dict(style)
    s.update(overrides)
    return s


# ---------------------------------------------------------------------------
# 1. Slurs & Ties (10 Archetypes)
# ---------------------------------------------------------------------------

def resolve_tie_archetype(style: dict) -> str:
    """Resolve an independent tie archetype (never dashed_editorial_slur or overshoot_whip_slur)."""
    explicit = style.get("tie_archetype")
    if isinstance(explicit, str) and explicit in TIE_ARCHETYPES:
        return explicit
    name = str(style.get("name", "default")).lower()
    era = str(style.get("era", "")).lower()
    tag = f"{name} {era}"
    if any(k in tag for k in ("beethoven", "sketch", "hurried")):
        return "flat_hurried_bridge"
    if any(k in tag for k in ("jazz", "bigband", "studio", "copyist", "realbook", "modern")):
        return "ultra_flat_tie"
    if any(k in tag for k in ("romantic", "chopin", "liszt", "debussy", "ravel")):
        return "shallow_arc_tie"
    return _stable_pick(f"{name}|tie_archetype", TIE_ARCHETYPES)


def draw_slur_variant(
    canvas: StrokeCanvas,
    x0: float, y0: float, x1: float, y1: float,
    arch_dir: int,
    sp: float, color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    is_tie: bool = False, archetype: Optional[str] = None,
) -> None:
    if is_tie:
        arch = archetype or resolve_tie_archetype(style)
        if arch in ("dashed_editorial_slur", "overshoot_whip_slur"):
            arch = "classic_tapered_arc"
    else:
        arch = archetype or resolve_expressive_archetype(style, "slur_archetype")
    dx, dy = x1 - x0, y1 - y0
    span = max(sp * 0.8, math.hypot(dx, dy))
    h_base = (min(sp * 1.15, max(sp * 0.55, span * 0.16)) if is_tie
              else min(sp * 2.4, max(sp * 0.95, span * 0.18)))
    h = h_base * float(rng.uniform(0.90, 1.12))
    base_w = max(0.9, sp * (0.14 if is_tie else 0.16))
    lst = _st(style, taper_start=0.25, taper_end=0.25)
    # Round 37/38 (Tier-4a/4b): medium-conditioned per-slur/tie weight & taper (crisp ±8% on modern pens)
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _sl_seed = (int(round(x0 * 16.0)) * 73856093 ^ int(round(y0 * 16.0)) * 19349663 ^ 0x37510A) & 0x7FFFFFFF
        _sl_rng = np.random.default_rng(_sl_seed)
        if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4:
            base_w = max(0.80, base_w * float(_sl_rng.uniform(0.86, 1.16)))
            h = h * float(_sl_rng.uniform(0.88, 1.14))
            lst = _st(
                style,
                taper_start=float(_sl_rng.uniform(0.18, 0.34)),
                taper_end=float(_sl_rng.uniform(0.18, 0.34)),
            )
        else:
            base_w = max(0.80, base_w * float(_sl_rng.uniform(0.92, 1.09)))
            h = h * float(_sl_rng.uniform(0.91, 1.10))
            lst = _st(
                style,
                taper_start=float(_sl_rng.uniform(0.16, 0.24)),
                taper_end=float(_sl_rng.uniform(0.16, 0.24)),
            )

    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    ep_y_jit_0 = float(rng.uniform(-0.10, 0.10)) * sp * ac_clef if ac_clef > 1e-4 else 0.0
    ep_y_jit_3 = float(rng.uniform(-0.10, 0.10)) * sp * ac_clef if ac_clef > 1e-4 else 0.0

    p0 = np.array([x0 + float(rng.normal(0.0, 0.02 * sp)), y0 + float(rng.normal(0.0, 0.02 * sp)) + ep_y_jit_0], dtype=np.float64)
    p3 = np.array([x1 + float(rng.normal(0.0, 0.02 * sp)), y1 + float(rng.normal(0.0, 0.02 * sp)) + ep_y_jit_3], dtype=np.float64)
    # Round 53: subtle collision-free slur/tie endpoint micro-placement jitter (±0.10*sp) on non-tablet styles
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _slep_seed = (int(round(x0 * 16.0)) * 73856093 ^ int(round(y1 * 16.0)) * 19349663 ^ 0x5351E9) & 0x7FFFFFFF
        _slep_rng = np.random.default_rng(_slep_seed)
        p0[0] += float(_slep_rng.uniform(-0.10, 0.10)) * sp
        p0[1] += float(_slep_rng.uniform(-0.09, 0.09)) * sp
        p3[0] += float(_slep_rng.uniform(-0.10, 0.10)) * sp
        p3[1] += float(_slep_rng.uniform(-0.09, 0.09)) * sp
    n_pts = max(14, min(48, int(span / 5.5)))

    if arch == "angular_bracket_tie":
        bh = arch_dir * h * 0.72
        pts = np.array([
            p0,
            [x0 + dx * 0.16, y0 + dy * 0.16 + bh],
            [x0 + dx * 0.84, y0 + dy * 0.84 + bh],
            p3,
        ], dtype=np.float64)
        draw_calligraphic_polyline(canvas, pts, color_rgb, base_w * 0.95, style, kind="slur")
        return

    if arch == "overshoot_whip_slur":
        p0 = p0 + np.array([-sp * 0.35, -arch_dir * sp * 0.15])
        p3 = p3 + np.array([sp * 0.45, -arch_dir * sp * 0.18])
        h *= 1.15
    elif arch == "high_romantic_dome":
        h *= 1.55
        lst = _st(lst, taper_start=0.38, taper_end=0.38)
    elif arch == "flat_hurried_bridge":
        h *= 0.48
        lst = _st(lst, taper_start=0.10, taper_end=0.10)
    elif arch == "ultra_flat_tie":
        h = sp * float(rng.uniform(0.35, 0.55))
        lst = _st(lst, taper_start=0.14, taper_end=0.14)
    elif arch == "shallow_arc_tie":
        h = min(sp * 0.78, max(sp * 0.46, span * 0.12)) * float(rng.uniform(0.92, 1.08))
        lst = _st(lst, taper_start=0.18, taper_end=0.18)

    # Round 19A/19B: Era-conditioned calligraphic off-center slur/tie apex
    # Historical (ac_clef > 0): t_peak in [0.38, 0.62]; Modern non-tablet (m_jit > 0): [0.43, 0.57]; Tablet: exact 0.50.
    t_peak = 0.50
    t1, t2 = 0.28, 0.72
    h1, h2 = h, h
    if arch == "asymmetric_swoop_left":
        t1, t2 = 0.14, 0.48
        t_peak = 0.34
    elif arch == "asymmetric_swoop_right":
        t1, t2 = 0.52, 0.86
        t_peak = 0.66
    else:
        if ac_clef > 1e-4:
            t_peak = float(rng.uniform(0.38, 0.62))
        elif m_jit > 1e-4:
            t_peak = float(rng.uniform(0.43, 0.57))
        elif (
            not bool(style.get("is_tablet_stylus", False))
            and not bool(style.get("dense_archival", False))
            and not bool(style.get("hairline_ink_mode"))
        ):
            # Round 50: natural asymmetric slur/tie apex on ALL non-tablet styles (never robotic t=0.50!)
            _sl50_seed = (int(round(x0 * 16.0)) * 73856093 ^ int(round(x1 * 16.0)) * 19349663 ^ 0x50510A) & 0x7FFFFFFF
            _sl50_rng = np.random.default_rng(_sl50_seed)
            t_peak = float(_sl50_rng.uniform(0.38, 0.62))
        if abs(t_peak - 0.50) > 1e-5:
            delta_tp = t_peak - 0.50
            t1 = float(np.clip(0.28 + 0.85 * delta_tp, 0.14, 0.44))
            t2 = float(np.clip(0.72 + 0.85 * delta_tp, 0.56, 0.86))
            h1 = h * (1.0 - 0.55 * delta_tp)
            h2 = h * (1.0 + 0.55 * delta_tp)

    p1 = np.array([x0 + dx * t1, y0 + dy * t1 + arch_dir * h1], dtype=np.float64)
    p2 = np.array([x0 + dx * t2, y0 + dy * t2 + arch_dir * h2], dtype=np.float64)
    curve = _eval_cubic(p0, p1, p2, p3, n=n_pts)

    _slur_motor_active = (
        bool(style.get("_motor_physics_active", False))
        and str(style.get("_motor_physics_mode", "off")) in ("stem_beam", "full_kinematics")
    )
    _slur_motor_wp: Optional[Callable[[np.ndarray], np.ndarray]] = None
    if _slur_motor_active:
        from .motor_kinematics import make_motor_rng, synthesize_slur_stroke

        _m_seed = int(style.get("_motor_seed", 0))
        _m_sys = int(style.get("_motor_sys_idx", 0))
        _m_ev = int(style.get("_motor_ev_idx", 0))
        _m_key = f"slur_{int(round(x0 * 8.0))}_{int(round(y0 * 8.0))}_{int(round(x1 * 8.0))}"
        _m_rng = make_motor_rng(_m_seed, _m_sys, _m_ev, _m_key)
        curve, _slur_motor_wp = synthesize_slur_stroke(curve, style.get("_motor_physics_cfg"), _m_rng)

    if arch == "dashed_editorial_slur":
        n_dash = max(3, min(8, int(span / (sp * 1.1))))
        seg = max(2, len(curve) // (2 * n_dash))
        for i in range(0, len(curve) - 1, seg * 2):
            chunk = curve[i : min(len(curve), i + seg + 1)]
            if len(chunk) >= 2:
                draw_calligraphic_polyline(
                    canvas,
                    chunk,
                    color_rgb,
                    base_w * 0.85,
                    style,
                    kind="slur",
                    width_profile=_slur_motor_wp,
                    motor_synthesized=_slur_motor_active,
                )
        return

    w_mult = 1.45 if arch == "heavy_broad_nib_crescent" else (0.78 if arch == "high_romantic_dome" else 1.0)
    slur_wp: Optional[Callable[[np.ndarray], np.ndarray]] = None
    _tp_shift = 0.50 - t_peak
    _is_tab_sl = bool(style.get("is_tablet_stylus", False))
    _is_engraved_sl = bool(style.get("is_engraved", False))
    _is_neat_dome = (
        arch == "high_romantic_dome"
        and not is_tie
        and float(style.get("end_bar_cram", 0.15)) <= 0.12
        and float(style.get("wobble_px", 0.7)) <= 0.55
    )
    if arch == "heavy_broad_nib_crescent" and span > sp * 1.3:
        slur_wp = lambda t_arr, sh=_tp_shift: 0.55 + 1.45 * np.sin(math.pi * np.clip(t_arr + sh * 4.0 * t_arr * (1.0 - t_arr), 0.0, 1.0))
    elif (_is_tab_sl or _is_engraved_sl or _is_neat_dome) and arch in ("classic_tapered_arc", "high_romantic_dome") and span > sp * 1.3:
        slur_wp = lambda t_arr, sh=_tp_shift: 0.65 + 0.85 * np.sin(math.pi * np.clip(t_arr + sh * 4.0 * t_arr * (1.0 - t_arr), 0.0, 1.0))
    elif (
        span > sp * 1.3
        and not _is_tab_sl
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        # Inverse-velocity / wrist-sweep profile: fast mid-span runs thinner/drier while entry/exit hooks stay heavier.
        _wp_seed = (int(round(x0 * 16.0)) * 73856093 ^ int(round(x1 * 16.0)) * 19349663 ^ 0x51A7B3) & 0x7FFFFFFF
        _wrist_asym = float(np.random.default_rng(_wp_seed).uniform(-0.12, 0.12))
        lst = _st(
            lst,
            taper_start=min(float(lst.get("taper_start", 0.12)), 0.12),
            taper_end=min(float(lst.get("taper_end", 0.12)), 0.12),
        )
        slur_wp = lambda t_arr, sh=_tp_shift, wa=_wrist_asym: np.clip(
            1.20 - 0.50 * np.sin(math.pi * np.clip(t_arr + sh * 4.0 * t_arr * (1.0 - t_arr), 0.0, 1.0)) + wa * (0.5 - t_arr),
            0.58,
            1.38,
        )
    if _slur_motor_active and _slur_motor_wp is not None:
        if slur_wp is not None:
            _base_slur_wp = slur_wp
            slur_wp = lambda t_arr, bw_fn=_base_slur_wp, mw_fn=_slur_motor_wp: np.clip(
                np.asarray(bw_fn(t_arr), dtype=np.float64) * np.asarray(mw_fn(t_arr), dtype=np.float64),
                0.45,
                2.0,
            )
        else:
            slur_wp = _slur_motor_wp
    draw_calligraphic_polyline(
        canvas,
        curve,
        color_rgb,
        base_w * w_mult,
        lst,
        kind="slur",
        width_profile=slur_wp,
        motor_synthesized=_slur_motor_active,
    )

    if arch == "hooked_serif_ends":
        hk = sp * 0.28
        for ep, sgn in ((p0, 1.0), (p3, -1.0)):
            hook = np.array([ep, ep + np.array([sgn * hk * 0.45, -arch_dir * hk])], dtype=np.float64)
            draw_calligraphic_polyline(canvas, hook, color_rgb, base_w * 0.82, style, kind="slur")


# ---------------------------------------------------------------------------
# 2. Time Signatures (10 Archetypes — Activates C / Cut-Time!)
# ---------------------------------------------------------------------------

_DIGIT_STROKES: Dict[str, List[Tuple[bool, List[Tuple[float, float]]]]] = {
    "0": [(True, [(0.0, -0.85), (-0.48, -0.35), (-0.44, 0.45), (0.0, 0.86), (0.48, 0.35), (0.44, -0.45), (0.0, -0.85)])],
    "1": [(False, [(-0.22, -0.58), (0.05, -0.88), (0.02, 0.88)])],
    "2": [(True, [(-0.42, -0.52), (-0.06, -0.88), (0.42, -0.64), (0.34, -0.08), (-0.46, 0.84), (0.48, 0.82)])],
    "3": [(True, [(-0.38, -0.68), (0.10, -0.90), (0.42, -0.45), (-0.05, -0.02), (0.46, 0.42), (0.12, 0.90), (-0.44, 0.68)])],
    "4": [(False, [(0.22, -0.88), (-0.46, 0.22), (0.48, 0.20)]), (False, [(0.22, -0.86), (0.18, 0.88)])],
    "5": [(False, [(0.42, -0.84), (-0.34, -0.82), (-0.38, -0.10)]), (True, [(-0.38, -0.10), (0.26, -0.16), (0.46, 0.40), (0.06, 0.88), (-0.42, 0.68)])],
    "6": [(True, [(0.32, -0.86), (-0.28, -0.45), (-0.46, 0.35), (-0.02, 0.88), (0.44, 0.46), (0.16, -0.06), (-0.38, 0.24)])],
    "7": [(False, [(-0.44, -0.82), (0.44, -0.86), (-0.14, 0.88)])],
    "8": [(True, [(0.02, -0.86), (-0.40, -0.48), (0.02, -0.04), (0.44, 0.44), (0.0, 0.88), (-0.44, 0.46), (-0.02, -0.02), (0.40, -0.48), (0.02, -0.86)])],
    "9": [(True, [(0.34, -0.22), (0.02, -0.88), (-0.44, -0.46), (-0.02, 0.04), (0.38, -0.28), (0.22, 0.48), (-0.22, 0.88)])],
}


def _draw_ts_digit(
    canvas: StrokeCanvas, digit: str, cx: float, cy: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    sx: float, sy: float, w_mult: float, extra_slant: float, arch: str,
) -> None:
    w = max(0.9, sp * float(style.get("timesig_stroke_ratio", 0.21)) * w_mult)
    if digit in ("C", "CUT"):
        c_ctrl = np.array([[0.50, -0.68], [0.02, -0.96], [-0.54, -0.42], [-0.54, 0.42], [0.04, 0.96], [0.52, 0.66]])
        pts = _xform(c_ctrl, cx, cy, sp, rng, style, sx=sx, sy=sy, extra_slant=extra_slant)
        draw_calligraphic_polyline(canvas, _eval_catmull_rom(pts, 7), color_rgb, w * 1.18, style, kind="timesig")
        if arch == "baroque_quill_florid":
            draw_filled_blob(canvas, pts[0, 0], pts[0, 1], max(1.3, w * 0.75), max(1.3, w * 0.75), 0.0, color_rgb, style)
        if digit == "CUT":
            slash = _xform(np.array([[0.05, -1.38], [-0.05, 1.38]]), cx, cy, sp, rng, style, sx=sx, sy=sy, extra_slant=extra_slant)
            draw_calligraphic_polyline(canvas, slash, color_rgb, w * 0.92, style, kind="timesig")
        return

    strokes = _DIGIT_STROKES.get(digit, [])
    if digit == "4" and arch in ("jazz_realbook_chisel", "hairline_minimal_pencil"):
        strokes = [(False, [(-0.34, -0.84), (-0.40, 0.18), (0.46, 0.16)]), (False, [(0.26, -0.86), (0.20, 0.88)])]
    for smooth, raw in strokes:
        pts = _xform(np.asarray(raw, dtype=np.float64), cx, cy, sp, rng, style, sx=sx, sy=sy, extra_slant=extra_slant)
        path = _eval_catmull_rom(pts, 7) if (smooth and len(pts) >= 3) else pts
        draw_calligraphic_polyline(canvas, path, color_rgb, w, style, kind="timesig")
        if arch == "heavy_box_framed_meter":
            draw_calligraphic_polyline(canvas, path + [0.10 * sp, 0.04 * sp], color_rgb, w * 0.75, style, kind="timesig")
    if digit == "7" and arch in ("jazz_realbook_chisel", "baroque_quill_florid"):
        bar = _xform(np.array([[-0.26, 0.02], [0.36, -0.02]]), cx, cy, sp, rng, style, sx=sx, sy=sy, extra_slant=extra_slant)
        draw_calligraphic_polyline(canvas, bar, color_rgb, w * 0.82, style, kind="timesig")


def resolve_time_sig_symbol(
    num: Union[int, str],
    den: Union[int, str],
    style: dict,
    time_symbol: Optional[str] = None,
    archetype: Optional[str] = None,
) -> Optional[str]:
    """Resolve effective time signature symbol ('common', 'cut', or None) consistently across render & XML."""
    arch = archetype or resolve_expressive_archetype(style, "timesig_archetype")
    num_s, den_s = str(num).strip().upper(), str(den).strip().upper()
    sym = (str(time_symbol).strip().lower() if time_symbol else "")
    if sym == "cut" or num_s in ("CUT", "C|", "ALLA_BREVE") or den_s in ("CUT", "0"):
        return "cut"
    if sym == "common" or num_s in ("C", "COMMON"):
        return "common"
    if sym == "" and arch in ("common_cut_c_symbol", "baroque_quill_florid"):
        if num_s == "4" and den_s == "4":
            return "common"
        if num_s == "2" and den_s == "2":
            return "cut"
    return None


def draw_time_sig_variant(
    canvas: StrokeCanvas, num: Union[int, str], den: Union[int, str],
    cx: float, cy: float, sp: float, color_rgb: RGBLike,
    style: dict, rng: np.random.Generator, archetype: Optional[str] = None,
    time_symbol: Optional[str] = None,
    numerator_only: bool = False,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "timesig_archetype")
    num_s, den_s = str(num).strip().upper(), str(den).strip().upper()

    eff_sym = resolve_time_sig_symbol(num_s, den_s, style, time_symbol=time_symbol, archetype=arch)
    use_c = eff_sym == "common"
    use_cut = eff_sym == "cut"

    cfg = {
        "classic_engraved":          (1.00, 1.00, 1.00, 0.0,  1.00),
        "common_cut_c_symbol":       (1.05, 1.05, 1.05, 3.0,  1.00),
        "giant_oversized_broadcast": (1.42, 1.55, 1.45, 0.0,  1.45),
        "baroque_quill_florid":      (1.05, 1.08, 1.12, 8.0,  1.02),
        "jazz_realbook_chisel":      (1.12, 1.05, 1.48, 12.0, 1.02),
        "spindly_tall_compressed":   (0.62, 1.26, 0.72, 6.0,  1.06),
        "slashed_fraction_bar":      (0.92, 0.88, 0.95, 4.0,  1.15),
        "staggered_diagonal_meter":  (0.95, 0.95, 1.02, 10.0, 1.02),
        "hairline_minimal_pencil":   (0.90, 0.94, 0.56, 3.0,  0.98),
        "heavy_box_framed_meter":    (1.08, 1.06, 1.32, 0.0,  1.04),
        "inline_diagonal_fraction":  (0.86, 0.86, 0.98, 6.0,  0.34),
    }[arch]
    sx, sy, wm, slant, y_off_sp = cfg
    # Round 17A (Historical-ONLY): per-instance quill tilt & scale micro-jitter on time signatures
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    if ac_clef > 1e-4:
        slant = float(slant) + float(rng.uniform(-5.5, 5.5)) * ac_clef
        sx = float(sx) * (1.0 + float(rng.uniform(-0.06, 0.06)) * ac_clef)
        sy = float(sy) * (1.0 + float(rng.uniform(-0.06, 0.06)) * ac_clef)

    # Round 50: subtle per-instance time-signature slant, scale & vertical placement jitter on ALL non-tablet styles
    _ts_dy = 0.0
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _ts_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x50715E) & 0x7FFFFFFF
        _ts_rng = np.random.default_rng(_ts_seed)
        slant = float(slant) + float(_ts_rng.uniform(-6.5, 6.5))
        sx = float(sx) * float(_ts_rng.uniform(0.92, 1.09))
        sy = float(sy) * float(_ts_rng.uniform(0.92, 1.09))
        _ts_dy = float(_ts_rng.uniform(-0.08, 0.08)) * sp

    if use_c or use_cut:
        _draw_ts_digit(canvas, "CUT" if use_cut else "C", cx, cy + _ts_dy, sp * 1.15, color_rgb, style, rng, sx, sy, wm, slant, arch)
        return

    def _draw_num(s: str, x_c: float, y_c: float, sp_scale: float = 1.0) -> None:
        digs = [c for c in s if c.isdigit()]
        if not digs:
            return
        eff_sp = sp * sp_scale
        step = eff_sp * 1.04 * sx
        x0 = x_c - 0.5 * step * (len(digs) - 1)
        for i, ch in enumerate(digs):
            _draw_ts_digit(canvas, ch, x0 + i * step, y_c, eff_sp * (1.0 if len(digs) == 1 else 0.90),
                           color_rgb, style, rng, sx, sy, wm, slant, arch)

    if numerator_only:
        _draw_num(num_s, cx, cy + _ts_dy, sp_scale=1.42)
        return

    if arch == "inline_diagonal_fraction":
        _draw_num(num_s, cx - sp * 0.72, cy - y_off_sp * sp + _ts_dy, sp_scale=0.80)
        slash = np.array([
            [cx - sp * 0.34, cy + sp * 0.88 + _ts_dy],
            [cx + sp * 0.34, cy - sp * 0.88 + _ts_dy],
        ], dtype=np.float64)
        draw_calligraphic_polyline(canvas, slash, color_rgb, max(1.0, sp * 0.14 * wm), style, kind="timesig")
        _draw_num(den_s, cx + sp * 0.72, cy + y_off_sp * sp + _ts_dy, sp_scale=0.80)
        return

    x_shift = sp * 0.32 if arch == "staggered_diagonal_meter" else 0.0
    _draw_num(num_s, cx - x_shift, cy - y_off_sp * sp + _ts_dy)
    _draw_num(den_s, cx + x_shift, cy + y_off_sp * sp + _ts_dy)

    if arch == "slashed_fraction_bar":
        bar = np.array([[cx - sp * 0.78, cy + sp * 0.08], [cx + sp * 0.78, cy - sp * 0.08]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, bar, color_rgb, max(1.0, sp * 0.14), style, kind="timesig")
    elif arch == "heavy_box_framed_meter":
        bw, bh = sp * 0.95, sp * 2.15
        for sx_c, sy_c in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            c = np.array([
                [cx + sx_c * bw, cy + sy_c * (bh - 0.45 * sp)],
                [cx + sx_c * bw, cy + sy_c * bh],
                [cx + sx_c * (bw - 0.45 * sp), cy + sy_c * bh],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, c, color_rgb, max(0.9, sp * 0.11), style, kind="timesig")


# ---------------------------------------------------------------------------
# 3. Dynamics (8 Archetypes)
# ---------------------------------------------------------------------------

def draw_dynamic_variant(
    canvas: StrokeCanvas, text: str, cx: float, cy: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
    dynamic_letter_style: Optional[str] = None,
    dynamic_shared_ff_bar_prob: Optional[float] = None,
    dynamic_enclosure: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "dynamic_archetype")
    letter_style = str(
        dynamic_letter_style if dynamic_letter_style is not None
        else style.get("dynamic_letter_style", "cursive")
    ).strip().lower()
    if letter_style not in ("cursive", "upright_block", "open_loop_p"):
        letter_style = "cursive"
    shared_ff_prob = float(
        dynamic_shared_ff_bar_prob if dynamic_shared_ff_bar_prob is not None
        else style.get("dynamic_shared_ff_bar_prob", 0.0)
    )
    enclosure = str(
        dynamic_enclosure if dynamic_enclosure is not None
        else style.get("dynamic_enclosure", "none")
    ).strip().lower()
    if enclosure not in ("none", "box", "circle", "parens"):
        enclosure = "none"

    chars = [c.lower() for c in str(text).strip() if not c.isspace()]
    if not chars:
        return

    cfg = {
        "classic_italic_engraved":   (1.00, 1.00, 1.00, 14.0, 0.88),
        "romantic_flourish_swash":   (1.12, 1.24, 1.05, 20.0, 0.96),
        "beethoven_slashed_bold":    (1.18, 1.15, 1.65, 16.0, 0.92),
        "jazz_block_marker":         (1.08, 1.04, 1.55, -2.0, 0.95),
        "hairline_delicate_salon":   (0.84, 0.86, 0.52, 18.0, 0.78),
        "hurried_scribble_ligature": (0.96, 0.94, 0.95, 22.0, 0.74),
        "baroque_spelled_dot":       (1.02, 1.02, 1.08, 10.0, 0.90),
        "underlined_conductor_emph": (1.14, 1.10, 1.38, 12.0, 0.94),
    }[arch]
    sx, sy, wm, slant, step_sp = cfg
    if letter_style == "upright_block":
        slant = float(np.clip(slant * 0.12, -3.0, 3.0))
    # Round 20A/20B: Era-conditioned dynamic baseline undulation & hand-slant tilt micro-jitter
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    dyn_base_dy = 0.0
    dyn_slope_y = 0.0
    if ac_clef > 1e-4:
        slant = float(slant) + float(rng.uniform(-5.5, 5.5)) * ac_clef
        dyn_base_dy = float(rng.uniform(-0.10, 0.10)) * sp * ac_clef
        dyn_slope_y = float(rng.uniform(-0.08, 0.08)) * sp * ac_clef
    elif m_jit > 1e-4:
        m_tilt = min(3.0, m_jit * 0.75)
        slant = float(slant) + float(rng.uniform(-m_tilt, m_tilt))
        dyn_slope_y = float(rng.uniform(-0.04, 0.04)) * sp

    w = max(0.85, sp * float(style.get("dynamic_stroke_ratio", 0.19)) * wm)
    # Round 41 (Wave 3 glyph_self_sim): position-seeded per-instance dynamic proportion/slant/weight diversity
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _dn_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x41D91A) & 0x7FFFFFFF
        _dn_rng = np.random.default_rng(_dn_seed)
        sx = float(sx) * float(_dn_rng.uniform(0.88, 1.13))
        sy = float(sy) * float(_dn_rng.uniform(0.88, 1.13))
        step_sp = float(step_sp) * float(_dn_rng.uniform(0.89, 1.12))
        if ac_clef > 1e-4:
            slant = float(slant) + float(_dn_rng.uniform(-5.0, 5.0))
            w = max(0.80, w * float(_dn_rng.uniform(0.86, 1.15)))
        else:
            slant = float(slant) + float(_dn_rng.uniform(-3.5, 3.5))
            w = max(0.80, w * float(_dn_rng.uniform(0.91, 1.09)))
    from .scorestroke_vectors import load_scorestroke_bank, resolve_scorestroke_blend

    if resolve_scorestroke_blend(style) > 0.0:
        ss_bank = load_scorestroke_bank()
        if ss_bank.available:
            kin = ss_bank.sample_kinematic_jitter("dynamic", rng)
            sx = float(sx) * kin["scale_x"]
            sy = float(sy) * kin["scale_y"]
            slant = float(slant) + kin["slant_delta_deg"] * 0.60
            w = max(0.80, w * kin["stroke_width_mult"])
    lst = _st(style, ink_pooling=0.55) if arch == "beethoven_slashed_bold" else style
    step = sp * step_sp
    x0 = cx - 0.5 * step * (len(chars) - 1)
    n_ch = max(1, len(chars) - 1)

    # Identify consecutive 'f' runs for shared sweeping crossbar
    ff_runs: List[Tuple[int, int]] = []
    shared_ff_indices: set = set()
    if shared_ff_prob > 0.0:
        idx = 0
        while idx < len(chars):
            if chars[idx] == "f":
                j = idx
                while j + 1 < len(chars) and chars[j + 1] == "f":
                    j += 1
                if j > idx and float(rng.random()) < shared_ff_prob:
                    ff_runs.append((idx, j))
                    for k_idx in range(idx, j + 1):
                        shared_ff_indices.add(k_idx)
                idx = j + 1
            else:
                idx += 1

    char_positions: List[Tuple[float, float]] = []
    for i, ch in enumerate(chars):
        u_pos = (i / n_ch - 0.5) if len(chars) > 1 else 0.0
        lx = x0 + i * step + float(rng.normal(0.0, 0.03 * sp))
        ly = cy + dyn_base_dy + u_pos * dyn_slope_y + float(rng.normal(0.0, 0.03 * sp))
        char_positions.append((lx, ly))

        def _s(ctrl: List[Tuple[float, float]], smooth: bool = True, wmul: float = 1.0) -> None:
            pts = _xform(np.asarray(ctrl, dtype=np.float64), lx, ly, sp, rng, lst, sx=sx, sy=sy, extra_slant=slant)
            path = _eval_catmull_rom(pts, 7) if (smooth and len(pts) >= 3) else pts
            draw_calligraphic_polyline(canvas, path, color_rgb, w * wmul, lst, kind="dynamic")

        if ch == "p":
            if letter_style == "upright_block":
                _s([(-0.30, -0.52), (-0.30, 1.02)], smooth=False, wmul=1.18)
                _s([(-0.30, -0.48), (0.28, -0.48), (0.42, -0.10), (0.26, 0.28), (-0.30, 0.28)], smooth=False, wmul=1.08)
            elif letter_style == "open_loop_p":
                _s([(-0.20, -0.58), (-0.36, 1.08)], smooth=False, wmul=1.10)
                _s([(-0.14, -0.42), (0.34, -0.56), (0.52, -0.04), (0.20, 0.42), (-0.06, 0.34)])
            else:
                _s([(-0.22, -0.55), (-0.36, 1.08)], smooth=False, wmul=1.12)
                _s([(-0.22, -0.28), (0.24, -0.56), (0.48, -0.08), (0.16, 0.38), (-0.28, 0.24)])
        elif ch == "f":
            if letter_style == "upright_block":
                _s([(0.44, -0.96), (-0.12, -0.96), (-0.14, 0.88)], smooth=False, wmul=1.20)
            elif arch == "romantic_flourish_swash":
                _s([(0.68, -0.92), (0.42, -1.32), (0.04, -1.10), (-0.06, -0.15), (-0.26, 1.12), (-0.64, 1.24), (-0.72, 0.96)], wmul=1.15)
            else:
                _s([(0.48, -1.06), (0.12, -1.16), (-0.04, -0.20), (-0.22, 0.94), (-0.54, 1.08)], wmul=1.18)
            if i not in shared_ff_indices:
                bar_x = 0.58 if arch == "beethoven_slashed_bold" else 0.36
                _s([(-bar_x, -0.18), (bar_x, -0.26)], smooth=False, wmul=1.15 if arch == "beethoven_slashed_bold" else 0.90)
        elif ch == "m":
            if letter_style == "upright_block":
                _s([(-0.56, 0.36), (-0.52, -0.38), (0.0, 0.16), (0.52, -0.38), (0.56, 0.36)], smooth=False, wmul=1.02)
            else:
                _s([(-0.62, 0.34), (-0.48, -0.34), (-0.22, -0.30), (-0.20, 0.34),
                    (-0.08, -0.34), (0.18, -0.30), (0.20, 0.34), (0.34, -0.34), (0.58, -0.26), (0.64, 0.36)], wmul=0.92)
        elif ch == "s":
            _s([(0.34, -0.44), (-0.14, -0.52), (-0.26, -0.10), (0.28, 0.10), (0.16, 0.48), (-0.34, 0.42)])
        elif ch == "z":
            _s([(-0.34, -0.42), (0.36, -0.44), (-0.36, 0.42), (0.38, 0.40)], smooth=False)
        elif ch == "r":
            _s([(-0.26, 0.38), (-0.20, -0.38), (0.10, -0.42), (0.34, -0.18)])
        elif ch == "n":
            _s([(-0.34, 0.36), (-0.28, -0.34)], smooth=False, wmul=0.95)
            _s([(-0.28, -0.14), (0.04, -0.38), (0.30, -0.18), (0.32, 0.36)], wmul=0.95)
        else:
            from .renderer import _STROKE_FONT
            fallback_strokes = _STROKE_FONT.get(ch)
            if fallback_strokes:
                for st_pts in fallback_strokes:
                    mapped = [((px - 0.28) * 1.45, (py + 0.18) * 1.85) for px, py in st_pts]
                    _s(mapped, smooth=(len(mapped) >= 3), wmul=0.88)
            else:
                _s([(-0.24, 0.0), (0.24, 0.0)], smooth=False, wmul=0.85)
        if arch == "hurried_scribble_ligature" and i < len(chars) - 1:
            lig = np.array([[lx + step * 0.25, ly + 0.32 * sp], [lx + step * 0.78, ly + 0.18 * sp]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, lig, color_rgb, w * 0.55, lst, kind="dynamic")

    for r_start, r_end in ff_runs:
        lx0, ly0 = char_positions[r_start]
        lx1, ly1 = char_positions[r_end]
        p_l = np.array([lx0 - 0.46 * sp * sx, ly0 - 0.14 * sp * sy], dtype=np.float64)
        p_r = np.array([lx1 + 0.54 * sp * sx, ly1 - 0.30 * sp * sy], dtype=np.float64)
        p_m = 0.5 * (p_l + p_r) + np.array([0.0, -0.08 * sp * sy], dtype=np.float64)
        shared_bar = _eval_quad(p_l, p_m, p_r, n=12)
        draw_calligraphic_polyline(
            canvas, shared_bar, color_rgb,
            w * (1.20 if arch == "beethoven_slashed_bold" else 0.96), lst, kind="dynamic",
        )

    if arch == "baroque_spelled_dot":
        draw_filled_blob(canvas, x0 + len(chars) * step - 0.15 * sp, cy + 0.35 * sp, max(1.2, sp * 0.14), max(1.2, sp * 0.14), 0.0, color_rgb, lst)
    elif arch == "underlined_conductor_emph":
        hw = 0.5 * len(chars) * step + 0.35 * sp
        ul = np.array([[cx - hw, cy + 0.85 * sp], [cx + hw, cy + 0.72 * sp]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, ul, color_rgb, w * 0.85, lst, kind="dynamic")

    if enclosure != "none":
        enc_hw = max(sp * 0.95, 0.5 * len(chars) * step + 0.52 * sp)
        enc_hh = sp * 1.28 * max(0.95, sy)
        enc_w = max(0.85, w * 0.78)
        if enclosure == "box":
            box_pts = np.array([
                [cx - enc_hw, cy + dyn_base_dy - enc_hh],
                [cx + enc_hw, cy + dyn_base_dy - enc_hh],
                [cx + enc_hw, cy + dyn_base_dy + enc_hh],
                [cx - enc_hw, cy + dyn_base_dy + enc_hh],
                [cx - enc_hw, cy + dyn_base_dy - enc_hh],
            ], dtype=np.float64) + rng.normal(0.0, 0.03 * sp, size=(5, 2))
            draw_calligraphic_polyline(canvas, box_pts, color_rgb, enc_w, lst, kind="dynamic")
        elif enclosure == "circle":
            th = np.linspace(0.0, 2.0 * math.pi, 25)
            ring = np.column_stack((
                cx + enc_hw * 1.12 * np.cos(th),
                cy + dyn_base_dy + enc_hh * 1.08 * np.sin(th),
            )) + rng.normal(0.0, 0.02 * sp, size=(25, 2))
            draw_calligraphic_polyline(canvas, ring, color_rgb, enc_w, lst, kind="dynamic")
        elif enclosure == "parens":
            pw = sp * 0.28
            for side in (-1.0, 1.0):
                bx = cx + side * enc_hw
                p_arc = _eval_quad(
                    np.array([bx - side * pw, cy + dyn_base_dy - enc_hh], dtype=np.float64),
                    np.array([bx + side * pw * 0.70, cy + dyn_base_dy], dtype=np.float64),
                    np.array([bx - side * pw, cy + dyn_base_dy + enc_hh], dtype=np.float64),
                    n=12,
                )
                draw_calligraphic_polyline(canvas, p_arc, color_rgb, enc_w, lst, kind="dynamic")


# ---------------------------------------------------------------------------
# 4. Hairpins (8 Archetypes)
# ---------------------------------------------------------------------------

def draw_hairpin_variant(
    canvas: StrokeCanvas, kind: str, x0: float, x1: float, yc: float,
    sp: float, color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
    niente: bool = False,
    hairpin_arm_len_asym_sp: Optional[float] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "hairpin_archetype")
    if x1 <= x0 + sp * 0.4:
        x1 = x0 + sp * 2.5
    is_cresc = str(kind).strip().lower() in ("cresc", "crescendo", "<", "open_right")
    vx, ox = (x0, x1) if is_cresc else (x1, x0)
    sgn_dir = 1.0 if is_cresc else -1.0

    half_h = sp * {
        "wide_flared_dramatic": 0.88,
        "narrow_needle_slit": 0.26,
        "bowed_curved_arms": 0.58,
    }.get(arch, 0.50) * float(rng.uniform(0.92, 1.08))
    base_w = max(0.8, sp * float(style.get("hairpin_stroke_ratio", 0.13)) * (
        1.40 if arch == "wide_flared_dramatic" else 0.65 if arch == "narrow_needle_slit" else 1.0
    ))
    arm_len_asym = float(
        hairpin_arm_len_asym_sp if hairpin_arm_len_asym_sp is not None
        else style.get("hairpin_arm_len_asym_sp", 0.0)
    )
    # Round 41 (Wave 3 glyph_self_sim): position-seeded per-hairpin opening, arm bow & weight diversity
    _hp_rng = None
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _hp_seed = (int(round(vx * 16.0)) * 73856093 ^ int(round(yc * 16.0)) * 19349663 ^ 0x41AA1B) & 0x7FFFFFFF
        _hp_rng = np.random.default_rng(_hp_seed)
        half_h = half_h * float(_hp_rng.uniform(0.86, 1.16))
        if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4:
            base_w = max(0.75, base_w * float(_hp_rng.uniform(0.86, 1.15)))
        else:
            base_w = max(0.75, base_w * float(_hp_rng.uniform(0.91, 1.09)))

    gap_x = sgn_dir * sp * 0.30 if arch == "open_vertex_gap" else (-sgn_dir * sp * 0.28 if arch == "crossed_overshoot_x" else 0.0)
    for arm_sign in (-1.0, 1.0):
        vy = yc + (arm_sign * sp * 0.12 if arch == "open_vertex_gap" else -arm_sign * sp * 0.14 if arch == "crossed_overshoot_x" else 0.0)
        _arm_asym = float(_hp_rng.uniform(-0.10, 0.10)) * sp if _hp_rng is not None else 0.0
        oy = yc + _arm_asym + (0.0 if (arch == "asymmetric_tilted_wedge" and arm_sign > 0) else arm_sign * half_h * (1.55 if arch == "asymmetric_tilted_wedge" else 1.0))
        ox_arm = ox + arm_sign * arm_len_asym * sp * sgn_dir
        p0 = np.array([vx + gap_x, vy + float(rng.normal(0.0, 0.03 * sp))], dtype=np.float64)
        p2 = np.array([ox_arm, oy + float(rng.normal(0.0, 0.03 * sp))], dtype=np.float64)
        if arch == "bowed_curved_arms":
            mid = 0.5 * (p0 + p2) + np.array([0.0, arm_sign * sp * 0.26])
            pts = _eval_quad(p0, mid, p2, n=16)
        elif _hp_rng is not None:
            _bow_hp = float(_hp_rng.uniform(-0.08, 0.08)) * sp
            mid = 0.5 * (p0 + p2) + np.array([0.0, _bow_hp])
            pts = _eval_quad(p0, mid, p2, n=12)
        else:
            pts = np.vstack((p0, p2))
        draw_calligraphic_polyline(canvas, pts, color_rgb, base_w, style, kind="hairpin")

    if niente:
        draw_filled_blob(canvas, vx - sgn_dir * sp * 0.28, yc, max(1.4, sp * 0.24), max(1.4, sp * 0.24), 0.0, color_rgb, style, hollow=True)


# ---------------------------------------------------------------------------
# 5. Articulations & Ornaments (8 Archetypes — Keil, tr~~~, +, mordents, fermatas)
# ---------------------------------------------------------------------------

def _quill_dot_params(
    r: float, style: dict, rng: np.random.Generator
) -> Tuple[float, float, float]:
    """Round 18A/18B era-conditioned dot geometry (quill teardrop vs modern oval vs crisp circle)."""
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    if ac_clef > 1e-4:
        aspect = 1.0 + ac_clef * float(rng.uniform(0.15, 0.55))
        s_a = math.sqrt(aspect)
        nib_deg = float(style.get("nib_angle_deg", -38.0))
        ang = nib_deg + float(rng.uniform(-12.0, 12.0))
        return r * s_a, r / s_a, ang
    if m_jit > 1e-4:
        aspect = float(rng.uniform(1.06, 1.24))
        s_a = math.sqrt(aspect)
        return r * s_a, r / s_a, float(rng.uniform(-35.0, 35.0))
    return r, r, 0.0


def _rot_about(pts: np.ndarray, cx: float, cy: float, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-6:
        return pts
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    return np.column_stack((cx + dx * c - dy * s, cy + dx * s + dy * c))


def draw_articulation_variant(
    canvas: StrokeCanvas, art: str, cx: float, cy: float, above: bool,
    sp: float, color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
    tremolo_archetype: Optional[str] = None,
    bowing_archetype: Optional[str] = None,
    trill_symbol_style: Optional[str] = None,
    staccato_style: Optional[str] = None,
    marcato_upright_below_prob: Optional[float] = None,
    marcato_aspect: Optional[str] = None,
    mordent_style: Optional[str] = None,
    turn_style: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "articulation_archetype")
    trem_arch = str(
        tremolo_archetype if tremolo_archetype is not None
        else style.get("tremolo_archetype", "classic_stem_slash")
    ).strip().lower()
    if trem_arch not in TREMOLO_ARCHETYPES:
        trem_arch = "classic_stem_slash"
    bow_arch = str(
        bowing_archetype if bowing_archetype is not None
        else style.get("bowing_archetype", "engraved_thick_top")
    ).strip().lower()
    if bow_arch not in BOWING_ARCHETYPES:
        bow_arch = "engraved_thick_top"
    eff_trill_style = (
        trill_symbol_style if trill_symbol_style is not None
        else style.get("trill_symbol_style")
    )
    if eff_trill_style is not None:
        eff_trill_style = str(eff_trill_style).strip().lower()
    eff_stacc_style = (
        staccato_style if staccato_style is not None
        else style.get("staccato_style")
    )
    if eff_stacc_style is not None:
        eff_stacc_style = str(eff_stacc_style).strip().lower()
    eff_marc_upright_p = float(
        marcato_upright_below_prob if marcato_upright_below_prob is not None
        else style.get("marcato_upright_below_prob", 0.0)
    )
    eff_marc_aspect = str(
        marcato_aspect if marcato_aspect is not None
        else style.get("marcato_aspect", "standard")
    ).strip().lower()
    if eff_marc_aspect not in ("squat", "standard", "tall_steeple"):
        eff_marc_aspect = "standard"
    eff_mordent_style = str(
        mordent_style if mordent_style is not None
        else style.get("mordent_style", "classic")
    ).strip().lower()
    eff_turn_style = str(
        turn_style if turn_style is not None
        else style.get("turn_style", "classic")
    ).strip().lower()

    s = -1.0 if above else 1.0
    w = max(0.95, sp * 0.14 * (1.40 if arch == "heavy_jazz_marker" else 1.0))
    _ar_rng = None
    _ar_sx = 1.0
    _ar_sy = 1.0
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _ar_seed = (int(round(cx * 16.0)) * 73856093 ^ int(round(cy * 16.0)) * 19349663 ^ 0x37A471) & 0x7FFFFFFF
        _ar_rng = np.random.default_rng(_ar_seed)
        _ar_sx = float(_ar_rng.uniform(0.85, 1.17))
        _ar_sy = float(_ar_rng.uniform(0.85, 1.17))
        if float(style.get("archival_clef_calligraphy", 0.0) or 0.0) > 1e-4:
            w = max(0.80, w * float(_ar_rng.uniform(0.85, 1.17)))
        else:
            w = max(0.80, w * float(_ar_rng.uniform(0.91, 1.10)))
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    cx = cx + float(rng.normal(0.0, 0.02 * sp))
    cy = cy + float(rng.normal(0.0, 0.02 * sp)) + (
        float(rng.uniform(-0.08, 0.08)) * sp * ac_clef if ac_clef > 1e-4 else 0.0
    )
    if ac_clef > 1e-4:
        art_tilt = math.radians(float(rng.uniform(-6.0, 6.0)) * ac_clef)
    elif m_jit > 1e-4:
        art_tilt = math.radians(float(rng.uniform(-m_jit, m_jit)))
    else:
        art_tilt = 0.0
    if _ar_rng is not None:
        art_tilt += math.radians(float(_ar_rng.uniform(-5.5, 5.5)) if ac_clef > 1e-4 else float(_ar_rng.uniform(-3.5, 3.5)))
        # Round 53: subtle collision-free articulation vertical clearance jitter (±0.10*sp)
        cy = cy + float(_ar_rng.uniform(-0.10, 0.10)) * sp

    if art == "staccato":
        if eff_stacc_style == "vertical_tick" or arch == "vertical_tick":
            pts = np.array([
                [cx, cy - sp * 0.24 * _ar_sy],
                [cx, cy + sp * 0.24 * _ar_sy],
            ], dtype=np.float64)
            draw_calligraphic_polyline(
                canvas,
                _rot_about(pts, cx, cy, art_tilt),
                color_rgb, w * 1.18, style, kind="articulation",
            )
        elif arch == "keil_baroque_wedge":
            pts = np.array([
                [cx, cy - s * sp * 0.45 * _ar_sy],
                [cx - sp * 0.14 * _ar_sx, cy + s * sp * 0.18 * _ar_sy],
                [cx + sp * 0.14 * _ar_sx, cy + s * sp * 0.18 * _ar_sy],
                [cx, cy - s * sp * 0.45 * _ar_sy],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
            with canvas.micro_component_scope():
                draw_filled_blob(canvas, cx, cy + s * sp * 0.04 * _ar_sy, max(1.1, sp * 0.13 * _ar_sx), max(1.4, sp * 0.20 * _ar_sy), math.degrees(art_tilt), color_rgb, style)
        elif arch == "hurried_slash_flick" or (_ar_rng is not None and float(_ar_rng.random()) < 0.22):
            pts = np.array([[cx - sp * 0.14 * _ar_sx, cy + sp * 0.16 * _ar_sy], [cx + sp * 0.18 * _ar_sx, cy - sp * 0.18 * _ar_sy]], dtype=np.float64)
            with canvas.micro_component_scope():
                draw_calligraphic_polyline(
                    canvas,
                    _rot_about(pts, cx, cy, art_tilt),
                    color_rgb, w * 1.1, style, kind="articulation",
                )
        elif arch == "flat_squared_fermata":
            pts = np.array([[cx - sp * 0.18 * _ar_sx, cy], [cx + sp * 0.18 * _ar_sx, cy]], dtype=np.float64)
            with canvas.micro_component_scope():
                draw_calligraphic_polyline(
                    canvas,
                    _rot_about(pts, cx, cy, art_tilt),
                    color_rgb, w * 1.35, style, kind="articulation",
                )
        else:
            r = max(1.4, sp * (0.24 if arch == "horseshoe_deep_fermata" else 0.17)) * (0.5 * (_ar_sx + _ar_sy))
            rx, ry, ang = _quill_dot_params(r, style, rng)
            with canvas.micro_component_scope():
                draw_filled_blob(canvas, cx, cy, rx, ry, ang, color_rgb, style)
    elif art == "staccatissimo":
        # Solid filled narrow teardrop/wedge pointing toward the notehead (never an open-chevron marcato '^')
        hh = sp * 0.46 * _ar_sy
        hw_w = sp * 0.14 * _ar_sx
        pts = np.array([
            [cx - hw_w, cy + s * hh],
            [cx, cy - s * hh * 0.65],
            [cx + hw_w, cy + s * hh],
            [cx - hw_w, cy + s * hh],
        ], dtype=np.float64)
        with canvas.micro_component_scope():
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.10, style, kind="articulation")
            draw_filled_blob(canvas, cx, cy + s * hh * 0.42, max(1.2, hw_w * 0.95), max(1.8, hh * 0.50), math.degrees(art_tilt), color_rgb, style)
            draw_calligraphic_polyline(
                canvas,
                _rot_about(np.array([[cx, cy + s * hh * 0.78], [cx, cy - s * hh * 0.55]], dtype=np.float64), cx, cy, art_tilt),
                color_rgb, w * 1.35, style, kind="articulation",
            )
    elif art == "tenuto":
        hw = sp * (0.64 if arch == "heavy_jazz_marker" else 0.46 if arch == "flat_squared_fermata" else 0.54) * _ar_sx
        _ten_bow = float(_ar_rng.uniform(-0.07, 0.07)) * sp if _ar_rng is not None else 0.0
        _y_end = cy + float(rng.normal(0.0, 0.04 * sp))
        pts = _eval_quad(np.array([cx - hw, cy]), np.array([cx, 0.5 * (cy + _y_end) + _ten_bow]), np.array([cx + hw, _y_end]), n=8)
        draw_calligraphic_polyline(
            canvas,
            _rot_about(pts, cx, cy, art_tilt),
            color_rgb, w * 1.35, style, kind="articulation",
        )
    elif art in ("detached-legato", "detached_legato"):
        hw = sp * (0.60 if arch == "heavy_jazz_marker" else 0.50)
        y_bar = cy + s * sp * 0.24
        y_dot = cy - s * sp * 0.24
        pts = np.array([[cx - hw, y_bar], [cx + hw, y_bar + float(rng.normal(0.0, 0.03 * sp))]], dtype=np.float64)
        draw_calligraphic_polyline(
            canvas,
            _rot_about(pts, cx, y_bar, art_tilt),
            color_rgb, w * 1.30, style, kind="articulation",
        )
        r = max(1.35, sp * 0.17)
        rx, ry, ang = _quill_dot_params(r, style, rng)
        with canvas.micro_component_scope():
            draw_filled_blob(canvas, cx, y_dot, rx, ry, ang, color_rgb, style)
    elif art in ("up-bow", "up_bow"):
        if bow_arch == "tall_narrow_v":
            hw, hh = sp * 0.22 * _ar_sx, sp * 0.68 * _ar_sy
            pts = np.array([[cx - hw, cy - hh], [cx, cy + hh], [cx + hw, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
        elif bow_arch == "splayed_legs":
            hw, hh = sp * 0.50 * _ar_sx, sp * 0.44 * _ar_sy
            pts = np.array([[cx - hw, cy - hh], [cx, cy + hh], [cx + hw, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
        elif bow_arch == "asymmetric_swoop_v":
            hw, hh = sp * 0.36 * _ar_sx, sp * 0.52 * _ar_sy
            left_arm = np.array([[cx - hw * 0.85, cy - hh * 0.82], [cx, cy + hh]], dtype=np.float64)
            right_arm = _eval_quad(
                np.array([cx, cy + hh], dtype=np.float64),
                np.array([cx + hw * 0.65, cy - hh * 0.15], dtype=np.float64),
                np.array([cx + hw * 1.35, cy - hh * 1.24], dtype=np.float64),
                n=10,
            )
            draw_calligraphic_polyline(canvas, _rot_about(left_arm, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(right_arm, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
        elif bow_arch == "filled_block_downbow":
            hw, hh = sp * 0.38 * _ar_sx, sp * 0.52 * _ar_sy
            pts = np.array([[cx - hw, cy - hh], [cx, cy + hh], [cx + hw, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.55, style, kind="articulation")
        elif bow_arch == "thin_arch":
            hw, hh = sp * 0.32 * _ar_sx, sp * 0.50 * _ar_sy
            pts = _eval_quad(
                np.array([cx - hw, cy - hh], dtype=np.float64),
                np.array([cx, cy + hh * 1.35], dtype=np.float64),
                np.array([cx + hw, cy - hh], dtype=np.float64),
                n=12,
            )
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 0.85, style, kind="articulation")
        else:
            hw, hh = sp * 0.34, sp * 0.52
            pts = np.array([[cx - hw, cy - hh], [cx, cy + hh], [cx + hw, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
    elif art in ("down-bow", "down_bow"):
        if bow_arch == "filled_block_downbow":
            hw, hh = sp * 0.44 * _ar_sx, sp * 0.46 * _ar_sy
            l_leg = np.array([[cx - hw, cy + hh], [cx - hw, cy - hh]], dtype=np.float64)
            r_leg = np.array([[cx + hw, cy + hh], [cx + hw, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(l_leg, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(r_leg, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
            for frac in (-0.16, 0.0, 0.16):
                tb = np.array([[cx - hw, cy - hh + frac * sp], [cx + hw, cy - hh + frac * sp]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, _rot_about(tb, cx, cy, art_tilt), color_rgb, w * 1.85, style, kind="articulation")
        elif bow_arch == "thin_arch":
            hw, hh = sp * 0.40 * _ar_sx, sp * 0.44 * _ar_sy
            l_leg = np.array([[cx - hw, cy + hh], [cx - hw, cy - hh * 0.55]], dtype=np.float64)
            r_leg = np.array([[cx + hw, cy + hh], [cx + hw, cy - hh * 0.55]], dtype=np.float64)
            top_arc = _eval_quad(
                np.array([cx - hw, cy - hh * 0.55], dtype=np.float64),
                np.array([cx, cy - hh * 1.35], dtype=np.float64),
                np.array([cx + hw, cy - hh * 0.55], dtype=np.float64),
                n=12,
            )
            draw_calligraphic_polyline(canvas, _rot_about(l_leg, cx, cy, art_tilt), color_rgb, w * 0.90, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(r_leg, cx, cy, art_tilt), color_rgb, w * 0.90, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(top_arc, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
        elif bow_arch == "splayed_legs":
            hw, hh = sp * 0.40 * _ar_sx, sp * 0.46 * _ar_sy
            l_leg = np.array([[cx - hw * 1.32, cy + hh], [cx - hw * 0.85, cy - hh]], dtype=np.float64)
            r_leg = np.array([[cx + hw * 1.32, cy + hh], [cx + hw * 0.85, cy - hh]], dtype=np.float64)
            top_bar = np.array([[cx - hw * 0.88, cy - hh], [cx + hw * 0.88, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(l_leg, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(r_leg, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(top_bar, cx, cy, art_tilt), color_rgb, w * 2.05, style, kind="articulation")
        elif bow_arch == "tall_narrow_v":
            hw, hh = sp * 0.26 * _ar_sx, sp * 0.62 * _ar_sy
            l_leg = np.array([[cx - hw, cy + hh], [cx - hw, cy - hh]], dtype=np.float64)
            r_leg = np.array([[cx + hw, cy + hh], [cx + hw, cy - hh]], dtype=np.float64)
            top_bar = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(l_leg, cx, cy, art_tilt), color_rgb, w * 1.00, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(r_leg, cx, cy, art_tilt), color_rgb, w * 1.00, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(top_bar, cx, cy, art_tilt), color_rgb, w * 1.95, style, kind="articulation")
        elif bow_arch == "asymmetric_swoop_v":
            hw, hh = sp * 0.44 * _ar_sx, sp * 0.44 * _ar_sy
            l_leg = np.array([[cx - hw * 0.92, cy + hh * 0.85], [cx - hw, cy - hh * 0.88]], dtype=np.float64)
            r_leg = np.array([[cx + hw * 1.08, cy + hh * 1.12], [cx + hw * 1.04, cy - hh * 1.08]], dtype=np.float64)
            top_bar = _eval_quad(
                np.array([cx - hw * 1.06, cy - hh * 0.88], dtype=np.float64),
                np.array([cx, cy - hh * 1.18], dtype=np.float64),
                np.array([cx + hw * 1.12, cy - hh * 1.08], dtype=np.float64),
                n=10,
            )
            draw_calligraphic_polyline(canvas, _rot_about(l_leg, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(r_leg, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(top_bar, cx, cy, art_tilt), color_rgb, w * 2.05, style, kind="articulation")
        else:
            hw, hh = sp * 0.42, sp * 0.44
            draw_calligraphic_polyline(
                canvas, _rot_about(np.array([[cx - hw, cy + hh], [cx - hw, cy - hh]], dtype=np.float64), cx, cy, art_tilt),
                color_rgb, w * 1.05, style, kind="articulation",
            )
            draw_calligraphic_polyline(
                canvas, _rot_about(np.array([[cx + hw, cy + hh], [cx + hw, cy - hh]], dtype=np.float64), cx, cy, art_tilt),
                color_rgb, w * 1.05, style, kind="articulation",
            )
            draw_calligraphic_polyline(
                canvas, _rot_about(np.array([[cx - hw, cy - hh], [cx + hw, cy - hh]], dtype=np.float64), cx, cy, art_tilt),
                color_rgb, w * 2.15, style, kind="articulation",
            )
    elif art == "accent":
        hw = sp * (0.72 if arch in ("romantic_expressive_trill", "heavy_jazz_marker") else 0.56) * _ar_sx
        hh = sp * (0.42 if arch == "heavy_jazz_marker" else 0.34) * _ar_sy
        _ac_top = float(_ar_rng.uniform(0.86, 1.15)) if _ar_rng is not None else 1.0
        _ac_bot = float(_ar_rng.uniform(0.86, 1.15)) if _ar_rng is not None else 1.0
        if arch == "romantic_expressive_trill":
            top = _eval_quad(np.array([cx - hw * _ac_top, cy - hh * _ac_top]), np.array([cx, cy - hh * 0.35]), np.array([cx + hw, cy]), 10)
            bot = _eval_quad(np.array([cx - hw * _ac_bot, cy + hh * _ac_bot]), np.array([cx, cy + hh * 0.35]), np.array([cx + hw, cy]), 10)
            draw_calligraphic_polyline(canvas, _rot_about(top, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(bot, cx, cy, art_tilt), color_rgb, w * 1.15, style, kind="articulation")
        else:
            pts = np.array([[cx - hw * _ac_top, cy - hh * _ac_top], [cx + hw, cy], [cx - hw * _ac_bot, cy + hh * _ac_bot]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.20, style, kind="articulation")
    elif art == "marcato":
        hw, hh = sp * (0.44 if arch == "heavy_jazz_marker" else 0.36) * _ar_sx, sp * 0.55 * _ar_sy
        if eff_marc_aspect == "squat":
            hw *= 1.28
            hh *= 0.68
        elif eff_marc_aspect == "tall_steeple":
            hw *= 0.72
            hh *= 1.42
        m_s = s
        if (not above) and eff_marc_upright_p > 0.0 and float(rng.random()) < eff_marc_upright_p:
            m_s = -1.0
        _mc_l = float(_ar_rng.uniform(0.88, 1.14)) if _ar_rng is not None else 1.0
        _mc_r = float(_ar_rng.uniform(0.88, 1.14)) if _ar_rng is not None else 1.0
        pts = np.array([[cx - hw * _mc_l, cy - m_s * hh * 0.5], [cx, cy + m_s * hh * 0.62], [cx + hw * _mc_r, cy - m_s * hh * 0.5]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, _rot_about(pts, cx, cy, art_tilt), color_rgb, w * 1.25, style, kind="articulation")
    elif art in ("soft-accent", "soft_accent"):
        # Soft accent (<>): small horizontal diamond / opposing chevrons
        hw = sp * 0.58 * _ar_sx
        hh = sp * 0.30 * _ar_sy
        left_ch = np.array([[cx - sp * 0.08, cy - hh], [cx - hw, cy], [cx - sp * 0.08, cy + hh]], dtype=np.float64)
        right_ch = np.array([[cx + sp * 0.08, cy - hh], [cx + hw, cy], [cx + sp * 0.08, cy + hh]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, _rot_about(left_ch, cx, cy, art_tilt), color_rgb, w * 1.08, style, kind="articulation")
        draw_calligraphic_polyline(canvas, _rot_about(right_ch, cx, cy, art_tilt), color_rgb, w * 1.08, style, kind="articulation")
    elif art == "fermata":
        hw, hh = sp * 0.96 * _ar_sx, sp * 0.80 * _ar_sy
        asym = float(rng.uniform(-0.12, 0.12)) * ac_clef if ac_clef > 1e-4 else 0.0
        hw_l = hw * (1.0 - asym)
        hw_r = hw * (1.0 + asym)
        hh_l = hh * (1.0 + 0.8 * asym)
        hh_r = hh * (1.0 - 0.8 * asym)
        if arch == "tent_angular_modern":
            arch_pts = np.array([[cx - hw_l, cy], [cx + asym * hw * 0.35, cy + s * hh * 1.18], [cx + hw_r, cy]], dtype=np.float64)
        elif arch == "flat_squared_fermata":
            arch_pts = np.array([
                [cx - hw_l, cy],
                [cx - hw_l * 0.82, cy + s * hh_l * 0.92],
                [cx + hw_r * 0.82, cy + s * hh_r * 0.92],
                [cx + hw_r, cy],
            ], dtype=np.float64)
        elif arch == "horseshoe_deep_fermata":
            arch_pts = _eval_cubic(
                np.array([cx - hw_l * 0.78, cy - s * hh_l * 0.20]),
                np.array([cx - hw_l * 1.15, cy + s * hh_l * 1.45]),
                np.array([cx + hw_r * 1.15, cy + s * hh_r * 1.45]),
                np.array([cx + hw_r * 0.78, cy - s * hh_r * 0.20]),
                18,
            )
        else:
            spread = 1.22 if arch == "romantic_expressive_trill" else 1.0
            arch_pts = _eval_cubic(
                np.array([cx - hw_l * spread, cy]),
                np.array([cx - hw_l * 0.65 * spread, cy + s * hh_l * 1.25]),
                np.array([cx + hw_r * 0.65 * spread, cy + s * hh_r * 1.25]),
                np.array([cx + hw_r * spread, cy]),
                16,
            )
        draw_calligraphic_polyline(canvas, _rot_about(arch_pts, cx, cy, art_tilt), color_rgb, w * 1.35, _st(style, taper_start=0.22, taper_end=0.22), kind="fermata")
        r = max(1.5, sp * 0.19)
        rx, ry, ang = _quill_dot_params(r, style, rng)
        with canvas.micro_component_scope():
            draw_filled_blob(canvas, cx + asym * hw * 0.18, cy + s * hh * 0.26, rx, ry, ang, color_rgb, style)
    elif art in ("trill", "baroque_plus", "mordent", "inverted_mordent", "turn", "inverted_turn", "inverted-turn"):
        if art == "baroque_plus" or (art == "trill" and (eff_trill_style == "baroque_plus" or (eff_trill_style is None and arch == "keil_baroque_wedge"))):
            hl = sp * 0.44
            draw_calligraphic_polyline(canvas, _rot_about(np.array([[cx - hl, cy], [cx + hl, cy]], dtype=np.float64), cx, cy, art_tilt), color_rgb, w * 1.1, style, kind="articulation")
            draw_calligraphic_polyline(canvas, _rot_about(np.array([[cx, cy - hl], [cx, cy + hl]], dtype=np.float64), cx, cy, art_tilt), color_rgb, w * 1.1, style, kind="articulation")
        elif art in ("mordent", "inverted_mordent") or (art == "trill" and eff_trill_style is None and arch == "hurried_slash_flick"):
            if eff_mordent_style == "long_trill_mordent":
                xs = np.linspace(cx - sp * 0.92, cx + sp * 0.92, 11)
                ys = cy + np.array([0.0, -0.22, 0.20, -0.22, 0.20, -0.22, 0.20, -0.22, 0.20, -0.22, 0.0]) * sp
            elif eff_mordent_style == "sharp_angular":
                xs = np.linspace(cx - sp * 0.68, cx + sp * 0.68, 7)
                ys = cy + np.array([0.04, -0.32, 0.28, -0.32, 0.28, -0.32, 0.04]) * sp
            else:
                xs = np.linspace(cx - sp * 0.65, cx + sp * 0.65, 7)
                ys = cy + np.array([0.0, -0.24, 0.20, -0.24, 0.20, -0.24, 0.0]) * sp
            wave_pts = _rot_about(np.column_stack((xs, ys)), cx, cy, art_tilt)
            draw_calligraphic_polyline(canvas, wave_pts, color_rgb, w * 1.05, style, kind="articulation")
            if art == "mordent":
                if eff_mordent_style in ("slanted_slash", "sharp_angular"):
                    slash_pts = np.array([[cx - sp * 0.18, cy + sp * 0.44], [cx + sp * 0.18, cy - sp * 0.44]], dtype=np.float64)
                else:
                    slash_pts = np.array([[cx, cy - sp * 0.42], [cx, cy + sp * 0.42]], dtype=np.float64)
                draw_calligraphic_polyline(canvas, _rot_about(slash_pts, cx, cy, art_tilt), color_rgb, w * 0.9, style, kind="articulation")
        elif art in ("turn", "inverted_turn", "inverted-turn"):
            is_inv = art in ("inverted_turn", "inverted-turn")
            y_sgn = -1.0 if is_inv else 1.0
            if eff_turn_style == "vertical_s":
                raw = np.array([[0.34, -0.56], [0.08, -0.70], [-0.36, -0.34], [0.0, 0.0], [0.36, 0.34], [-0.08, 0.70], [-0.34, 0.56]], dtype=np.float64)
                raw[:, 0] *= y_sgn
            elif eff_turn_style == "compact_tight":
                raw = np.array([[-0.38, 0.28], [-0.48, 0.06], [-0.22, -0.28], [0.0, 0.0], [0.22, 0.28], [0.48, -0.06], [0.38, -0.28]], dtype=np.float64)
                raw[:, 1] *= y_sgn
            elif eff_turn_style == "flourish_wide":
                raw = np.array([[-0.76, 0.42], [-0.90, 0.10], [-0.42, -0.44], [0.0, 0.0], [0.42, 0.44], [0.90, -0.10], [0.76, -0.42]], dtype=np.float64)
                raw[:, 1] *= y_sgn
            else:
                raw = np.array([[-0.56, 0.34], [-0.70, 0.08], [-0.34, -0.36], [0.0, 0.0], [0.34, 0.36], [0.70, -0.08], [0.56, -0.34]], dtype=np.float64)
                raw[:, 1] *= y_sgn
            pts = _xform(raw, cx, cy, sp, rng, style)
            curve = _rot_about(_eval_catmull_rom(pts, 7), cx, cy, art_tilt)
            draw_calligraphic_polyline(canvas, curve, color_rgb, w * 1.08, style, kind="articulation")
        else:
            tr_mode = eff_trill_style or "tr"
            if tr_mode == "script_tr":
                # Continuous flowing calligraphic script 'tr' ligature
                lig = _xform(np.array([
                    [-0.58, -0.05], [-0.38, -0.68], [-0.24, -0.58], [-0.42, 0.24],
                    [-0.14, 0.16], [0.02, -0.28], [0.28, -0.26], [0.36, 0.18], [0.54, 0.04],
                ], dtype=np.float64), cx, cy, sp, rng, style, extra_slant=16.0)
                t_bar = _xform(np.array([[-0.66, -0.36], [-0.14, -0.42]], dtype=np.float64), cx, cy, sp, rng, style, extra_slant=16.0)
                draw_calligraphic_polyline(canvas, _rot_about(_eval_catmull_rom(lig, 6), cx, cy, art_tilt), color_rgb, w * 1.02, style, kind="articulation")
                draw_calligraphic_polyline(canvas, _rot_about(t_bar, cx, cy, art_tilt), color_rgb, w * 0.92, style, kind="articulation")
            elif tr_mode in ("t_bare", "t_dot"):
                t_v = _xform(np.array([[-0.08, -0.58], [-0.12, 0.20], [0.14, 0.24]], dtype=np.float64), cx, cy, sp, rng, style, extra_slant=12.0)
                t_h = _xform(np.array([[-0.34, -0.28], [0.16, -0.32]], dtype=np.float64), cx, cy, sp, rng, style, extra_slant=12.0)
                draw_calligraphic_polyline(canvas, _rot_about(t_v, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
                draw_calligraphic_polyline(canvas, _rot_about(t_h, cx, cy, art_tilt), color_rgb, w * 1.05, style, kind="articulation")
                if tr_mode == "t_dot":
                    r_d = max(1.2, sp * 0.13)
                    draw_filled_blob(canvas, cx + sp * 0.34, cy + sp * 0.20, r_d, r_d, 0.0, color_rgb, style)
            else:
                t_v = _xform(np.array([[-0.42, -0.58], [-0.46, 0.18], [-0.22, 0.24]]), cx, cy, sp, rng, style, extra_slant=12.0)
                t_h = _xform(np.array([[-0.64, -0.28], [-0.20, -0.32]]), cx, cy, sp, rng, style, extra_slant=12.0)
                r_p = _xform(np.array([[-0.06, 0.22], [0.02, -0.28], [0.28, -0.28], [0.36, -0.12]]), cx, cy, sp, rng, style, extra_slant=12.0)
                for p in (t_v, t_h, r_p):
                    draw_calligraphic_polyline(canvas, p, color_rgb, w * 1.05, style, kind="articulation")
                if tr_mode == "tr_dot":
                    r_d = max(1.2, sp * 0.13)
                    draw_filled_blob(canvas, cx + sp * 0.56, cy + sp * 0.20, r_d, r_d, 0.0, color_rgb, style)
            if tr_mode in ("tr", "script_tr") and arch in ("romantic_expressive_trill", "heavy_jazz_marker"):
                n_w = 11
                if ac_clef > 1e-4:
                    steps_w = rng.uniform(1.0 - 0.22 * ac_clef, 1.0 + 0.22 * ac_clef, size=n_w - 1)
                    cum_w = np.concatenate(([0.0], np.cumsum(steps_w)))
                    wx = cx + sp * 0.48 + (sp * 1.67) * (cum_w / max(1e-6, cum_w[-1]))
                    amp_w = rng.uniform(1.0 - 0.22 * ac_clef, 1.0 + 0.22 * ac_clef, size=n_w)
                    drift_w = np.linspace(0.0, float(rng.uniform(-0.10, 0.10)) * sp * ac_clef, n_w)
                    wy = cy - sp * 0.05 + drift_w + np.where(np.arange(n_w) % 2 == 0, -0.16, 0.16) * sp * amp_w
                elif m_jit > 1e-4:
                    steps_w = rng.uniform(0.90, 1.10, size=n_w - 1)
                    cum_w = np.concatenate(([0.0], np.cumsum(steps_w)))
                    wx = cx + sp * 0.48 + (sp * 1.67) * (cum_w / max(1e-6, cum_w[-1]))
                    amp_w = rng.uniform(0.90, 1.10, size=n_w)
                    wy = cy - sp * 0.05 + np.where(np.arange(n_w) % 2 == 0, -0.16, 0.16) * sp * amp_w
                else:
                    wx = np.linspace(cx + sp * 0.48, cx + sp * 2.15, n_w)
                    wy = cy - sp * 0.05 + np.where(np.arange(n_w) % 2 == 0, -0.16, 0.16) * sp
                draw_calligraphic_polyline(canvas, np.column_stack((wx, wy)), color_rgb, w * 0.90, style, kind="articulation")
    elif art == "tremolo" or art.startswith("tremolo-") or art.startswith("tremolo_"):
        n_slashes = 3
        if len(art) > 8 and art[8:].isdigit():
            n_slashes = max(1, min(4, int(art[8:])))
        step_y = sp * 0.34
        y_start = cy - 0.5 * (n_slashes - 1) * step_y
        sw = max(1.2, sp * 0.22 * (1.25 if arch == "heavy_jazz_marker" else 1.0))
        if trem_arch == "z_buzz_unmeasured":
            zw, zh = sp * 0.48, sp * 0.52
            z_pts = np.array([
                [cx - zw, cy - zh],
                [cx + zw, cy - zh],
                [cx - zw, cy + zh],
                [cx + zw, cy + zh],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, _rot_about(z_pts, cx, cy, art_tilt), color_rgb, sw * 0.95, style, kind="articulation")
            return
        if trem_arch == "steep_45":
            hw, hh = sp * 0.42, sp * 0.42
            tx_cx = cx
        elif trem_arch == "flat_bar":
            hw, hh = sp * 0.52, sp * 0.04
            tx_cx = cx
        elif trem_arch == "floating_side":
            hw, hh = sp * 0.36, sp * 0.18
            tx_cx = cx + sp * 0.52
        else:
            hw, hh = sp * 0.48, sp * 0.22
            tx_cx = cx
        for k in range(n_slashes):
            yk = y_start + k * step_y + (float(rng.uniform(-0.05, 0.05)) * sp * ac_clef if ac_clef > 1e-4 else 0.0)
            if trem_arch == "curved_quill":
                p0 = np.array([tx_cx - hw, yk + hh], dtype=np.float64)
                p1 = np.array([tx_cx, yk - sp * 0.14], dtype=np.float64)
                p2 = np.array([tx_cx + hw, yk - hh], dtype=np.float64)
                pts = _eval_quad(p0, p1, p2, n=10)
            else:
                pts = np.array([[tx_cx - hw, yk + hh], [tx_cx + hw, yk - hh]], dtype=np.float64)
            if ac_clef > 1e-4:
                tr_ang = math.radians(float(rng.uniform(-6.0, 6.0)) * ac_clef)
                pts = _rot_about(pts, tx_cx, yk, tr_ang)
                sw_k = sw * (1.0 + float(rng.uniform(-0.14, 0.14)) * ac_clef)
            elif m_jit > 1e-4:
                tr_ang = math.radians(float(rng.uniform(-4.5, 4.5)) * min(1.0, m_jit / 3.0))
                pts = _rot_about(pts, tx_cx, yk, tr_ang)
                sw_k = sw
            else:
                sw_k = sw
            if trem_arch == "heavy_wedge":
                draw_calligraphic_polyline(
                    canvas, pts, color_rgb, sw_k * 1.42, style, kind="articulation",
                    width_profile=lambda t_arr: 1.35 - 0.55 * t_arr,
                )
            else:
                draw_calligraphic_polyline(canvas, pts, color_rgb, sw_k, style, kind="articulation")


# ---------------------------------------------------------------------------
# 6. Augmentation Dots (6 Archetypes)
# ---------------------------------------------------------------------------

def draw_augmentation_dot_variant(
    canvas: StrokeCanvas, cx: float, cy: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "dot_archetype")
    cx = cx + float(rng.normal(0.0, 0.025 * sp))
    cy = cy + float(rng.normal(0.0, 0.025 * sp))
    with canvas.micro_component_scope():
        if arch == "tiny_pinprick":
            r = max(1.45, sp * 0.125)
            rx, ry, ang = _quill_dot_params(r, style, rng)
            draw_filled_blob(canvas, cx, cy, rx, ry, ang, color_rgb, style)
        elif arch == "heavy_ink_blot":
            r = max(1.9, sp * 0.24)
            draw_filled_blob(canvas, cx, cy, r * 1.15, r * 0.92, float(rng.uniform(-20, 20)), color_rgb, style)
        elif arch == "diagonal_pen_flick":
            d = sp * 0.18
            pts = np.array([[cx - d, cy + d * 0.85], [cx + d, cy - d * 0.85]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, pts, color_rgb, max(1.1, sp * 0.14), style, kind="dot")
        elif arch == "horizontal_micro_dash":
            d = sp * 0.22
            draw_calligraphic_polyline(canvas, np.array([[cx - d, cy], [cx + d, cy]], dtype=np.float64), color_rgb, max(1.2, sp * 0.16), style, kind="dot")
        elif arch == "diamond_broad_nib":
            r = max(1.5, sp * 0.17)
            draw_filled_blob(canvas, cx, cy, r * 1.25, r * 0.65, -42.0, color_rgb, style)
        else:
            r = max(1.4, sp * 0.145)
            rx, ry, ang = _quill_dot_params(r, style, rng)
            draw_filled_blob(canvas, cx, cy, rx, ry, ang, color_rgb, style)


# ---------------------------------------------------------------------------
# 7. Tuplet Brackets & Numerals (8 Archetypes)
# ---------------------------------------------------------------------------

def draw_tuplet_variant(
    canvas: StrokeCanvas, x0: float, y0: float, x1: float, y1: float,
    num: int, above: bool, sp: float, color_rgb: RGBLike,
    style: dict, rng: np.random.Generator, archetype: Optional[str] = None,
    normal_num: Optional[int] = None,
    is_beamed: bool = False,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "tuplet_archetype")
    policy = str(style.get("tuplet_beamed_bracket_policy", "always") or "always")
    omit_bracket = (policy == "never") or (
        policy == "omit_beamed_only" and bool(is_beamed) and arch != "slur_arc_tuplet"
    )
    digit_arch = resolve_expressive_archetype(style, "timesig_archetype")
    w = max(0.9, sp * 0.11)
    hdir = 1.0 if above else -1.0
    hlen = sp * 0.54
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    if ac_clef > 1e-4:
        y0 = y0 + float(rng.uniform(-0.10, 0.10)) * sp * ac_clef
        y1 = y1 + float(rng.uniform(-0.10, 0.10)) * sp * ac_clef
        arm_bow = float(rng.uniform(-0.14, 0.14)) * sp * ac_clef
    elif m_jit > 1e-4:
        y0 = y0 + float(rng.uniform(-0.04, 0.04)) * sp
        y1 = y1 + float(rng.uniform(-0.04, 0.04)) * sp
        arm_bow = float(rng.uniform(-0.05, 0.05)) * sp
    else:
        arm_bow = 0.0

    # Sample upright (0.0 deg, 35%) vs italic (6..14 deg, 65%) tuplet numerals.
    if float(rng.random()) < 0.35:
        tup_slant = 0.0
    else:
        tup_slant = float(rng.uniform(6.0, 14.0))

    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1) + 0.5 * arm_bow
    default_normal = 2 if num % 2 == 1 else 3
    is_nonstandard_ratio = (normal_num is not None) and (int(normal_num) != default_normal)
    eff_normal = int(normal_num) if normal_num is not None else default_normal
    note_unit_prob = style.get("tuplet_note_unit_prob")
    tuplet_lbl_style = str(style.get("tuplet_label_style") or "").strip().lower()
    if note_unit_prob is not None:
        use_note_unit = float(rng.random()) < float(np.clip(float(note_unit_prob), 0.0, 1.0))
    elif tuplet_lbl_style == "note_unit":
        use_note_unit = True
    elif arch == "ratio_colon_bracket" or is_nonstandard_ratio:
        # ~35% of ratio tuplets (~5% overall) render with a trailing note-unit glyph (e.g. "3:2♪")
        use_note_unit = float(rng.random()) < 0.35
    else:
        use_note_unit = False

    if use_note_unit:
        label = f"{num}:{eff_normal}♪"
    elif arch == "ratio_colon_bracket" or is_nonstandard_ratio:
        label = f"{num}:{eff_normal}"
    else:
        label = str(num)
    span_x = abs(x1 - x0)
    if span_x < sp * 3.2:
        t_sz = float(np.clip((span_x - sp * 1.2) / max(1e-3, sp * 2.0), 0.0, 1.0))
        num_scale = float(np.clip(0.45 + 0.25 * t_sz + float(rng.uniform(-0.02, 0.06)), 0.45, 0.76))
    else:
        num_scale = float(rng.uniform(0.54, 0.82))
    size_ratio = num_scale / 0.62
    gap = sp * (0.45 * len(label) + 0.35) * size_ratio

    if omit_bracket:
        pass
    elif arch == "slur_arc_tuplet":
        draw_slur_variant(canvas, x0, y0, x1, y1, -1 if above else 1, sp, color_rgb, style, rng, is_tie=True, archetype="classic_tapered_arc")
        ym = ym - hdir * sp * 0.82
    elif arch == "continuous_over_bar":
        top_arc = _eval_quad(
            np.array([x0, y0], dtype=np.float64),
            np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1) + arm_bow], dtype=np.float64),
            np.array([x1, y1], dtype=np.float64),
            n=10,
        )
        pts = np.vstack(([[x0, y0 + hdir * hlen]], top_arc, [[x1, y1 + hdir * hlen]]))
        draw_calligraphic_polyline(canvas, pts, color_rgb, w, style, kind="tuplet")
        ym = ym - hdir * sp * 0.72
    elif arch == "split_curved_arc" and abs(x1 - x0) > gap * 1.7:
        tl = max(0.05, (xm - gap - x0) / max(1e-3, x1 - x0))
        tr = min(0.95, (xm + gap - x0) / max(1e-3, x1 - x0))
        yl_g, yr_g = y0 + tl * (y1 - y0), y0 + tr * (y1 - y0)
        arc_rise = sp * float(rng.uniform(0.38, 0.58))
        end_drop = hdir * hlen * 0.85
        left_arc = _eval_quad(
            np.array([x0, y0 + end_drop], dtype=np.float64),
            np.array([0.5 * (x0 + xm - gap), 0.5 * (y0 + yl_g) - hdir * arc_rise + arm_bow], dtype=np.float64),
            np.array([xm - gap, yl_g], dtype=np.float64),
            n=10,
        )
        right_arc = _eval_quad(
            np.array([xm + gap, yr_g], dtype=np.float64),
            np.array([0.5 * (xm + gap + x1), 0.5 * (yr_g + y1) - hdir * arc_rise + arm_bow], dtype=np.float64),
            np.array([x1, y1 + end_drop], dtype=np.float64),
            n=10,
        )
        draw_calligraphic_polyline(canvas, left_arc, color_rgb, w, style, kind="tuplet")
        draw_calligraphic_polyline(canvas, right_arc, color_rgb, w, style, kind="tuplet")
    elif arch == "headless_bar" and abs(x1 - x0) > gap * 2.1:
        tl = max(0.05, (xm - gap - x0) / max(1e-3, x1 - x0))
        tr = min(0.95, (xm + gap - x0) / max(1e-3, x1 - x0))
        yl_g, yr_g = y0 + tl * (y1 - y0), y0 + tr * (y1 - y0)
        left_arm = _eval_quad(
            np.array([x0, y0], dtype=np.float64),
            np.array([0.5 * (x0 + xm - gap), 0.5 * (y0 + yl_g) + arm_bow], dtype=np.float64),
            np.array([xm - gap, yl_g], dtype=np.float64),
            n=7,
        )
        right_arm = _eval_quad(
            np.array([xm + gap, yr_g], dtype=np.float64),
            np.array([0.5 * (xm + gap + x1), 0.5 * (yr_g + y1) + arm_bow], dtype=np.float64),
            np.array([x1, y1], dtype=np.float64),
            n=7,
        )
        draw_calligraphic_polyline(canvas, left_arm, color_rgb, w, style, kind="tuplet")
        draw_calligraphic_polyline(canvas, right_arm, color_rgb, w, style, kind="tuplet")
    elif arch != "numeral_only_bare" and abs(x1 - x0) > gap * 2.1:
        tl = max(0.05, (xm - gap - x0) / max(1e-3, x1 - x0))
        tr = min(0.95, (xm + gap - x0) / max(1e-3, x1 - x0))
        yl_g, yr_g = y0 + tl * (y1 - y0), y0 + tr * (y1 - y0)
        hk_dx = sp * 0.28 if arch == "slanted_diagonal_hooks" else 0.0
        left_arm = _eval_quad(
            np.array([x0, y0], dtype=np.float64),
            np.array([0.5 * (x0 + xm - gap), 0.5 * (y0 + yl_g) + arm_bow], dtype=np.float64),
            np.array([xm - gap, yl_g], dtype=np.float64),
            n=7,
        )
        right_arm = _eval_quad(
            np.array([xm + gap, yr_g], dtype=np.float64),
            np.array([0.5 * (xm + gap + x1), 0.5 * (yr_g + y1) + arm_bow], dtype=np.float64),
            np.array([x1, y1], dtype=np.float64),
            n=7,
        )
        draw_calligraphic_polyline(canvas, np.vstack(([[x0 + hk_dx, y0 + hdir * hlen]], left_arm)), color_rgb, w, style, kind="tuplet")
        draw_calligraphic_polyline(canvas, np.vstack((right_arm, [[x1 - hk_dx, y1 + hdir * hlen]])), color_rgb, w, style, kind="tuplet")

    step = sp * 0.56 * size_ratio
    sx0 = xm - 0.5 * step * (len(label) - 1)
    for i, ch in enumerate(label):
        lx = sx0 + i * step
        if ch == ":":
            rx, ry, ang = _quill_dot_params(max(1.0, sp * 0.09 * size_ratio), style, rng)
            draw_filled_blob(canvas, lx, ym - sp * 0.18 * size_ratio, rx, ry, ang, color_rgb, style)
            draw_filled_blob(canvas, lx, ym + sp * 0.18 * size_ratio, rx, ry, ang, color_rgb, style)
        elif ch == "♪":
            u_sz = sp * num_scale
            nh_rx = max(1.2, u_sz * 0.22)
            nh_ry = max(0.9, u_sz * 0.15)
            nh_cx = lx - u_sz * 0.12
            nh_cy = ym + u_sz * 0.34
            draw_filled_blob(canvas, nh_cx, nh_cy, nh_rx, nh_ry, -26.0, color_rgb, style)
            stem_x = nh_cx + nh_rx * 0.80
            stem_pts = np.array(
                [[stem_x, nh_cy - nh_ry * 0.20], [stem_x, ym - u_sz * 0.52]],
                dtype=np.float64,
            )
            draw_calligraphic_polyline(canvas, stem_pts, color_rgb, max(0.85, w * 0.88), style, kind="tuplet")
            flag_pts = _eval_quad(
                np.array([stem_x, ym - u_sz * 0.52], dtype=np.float64),
                np.array([stem_x + u_sz * 0.34, ym - u_sz * 0.34], dtype=np.float64),
                np.array([stem_x + u_sz * 0.26, ym - u_sz * 0.02], dtype=np.float64),
                n=8,
            )
            draw_calligraphic_polyline(canvas, flag_pts, color_rgb, max(0.90, w * 0.96), style, kind="tuplet")
        elif ch.isdigit():
            _draw_ts_digit(canvas, ch, lx, ym, sp * num_scale, color_rgb, style, rng, 0.92, 0.92, 0.90, tup_slant, digit_arch)


# ---------------------------------------------------------------------------
# 8. Grace Slashes, Arpeggio Squiggles, Courtesy Brackets, Braces, Voltas, Multi-Bar Rests
# ---------------------------------------------------------------------------

def draw_grace_slash_variant(
    canvas: StrokeCanvas, stem_x: float, sy_mid: float, eff_sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "grace_slash_archetype")
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    g_sc = (1.0 + float(rng.uniform(-0.10, 0.10)) * ac_clef) if ac_clef > 1e-4 else 1.0
    eff_s = eff_sp * g_sc
    w = max(1.10, eff_s * (0.24 if arch == "double_thick_jazz_cut" else 0.18))
    j = float(rng.normal(0.0, 0.04 * eff_s))
    if arch == "steep_whip_slash":
        pts = _eval_quad(
            np.array([stem_x - eff_s * 0.55, sy_mid + eff_s * 0.95 + j]),
            np.array([stem_x + eff_s * 0.10, sy_mid]),
            np.array([stem_x + eff_s * 0.65, sy_mid - eff_s * 0.85 - j]),
            10,
        )
    elif arch == "horizontal_crossbar":
        pts = np.array([[stem_x - eff_s * 0.80, sy_mid + eff_s * 0.12 + j], [stem_x + eff_s * 0.85, sy_mid - eff_s * 0.10 - j]], dtype=np.float64)
    elif arch == "curved_hook_cut":
        pts = _eval_quad(
            np.array([stem_x - eff_s * 0.72, sy_mid + eff_s * 0.58 + j]),
            np.array([stem_x - eff_s * 0.08, sy_mid - eff_s * 0.35]),
            np.array([stem_x + eff_s * 0.90, sy_mid - eff_s * 0.45 - j]),
            12,
        )
    else:
        pts = np.array([[stem_x - eff_s * 0.75, sy_mid + eff_s * 0.65 + j], [stem_x + eff_s * 0.85, sy_mid - eff_s * 0.55 - j]], dtype=np.float64)
    if ac_clef > 1e-4:
        pts = _rot_about(pts, stem_x, sy_mid, math.radians(float(rng.uniform(-8.0, 8.0)) * ac_clef))
    elif m_jit > 1e-4:
        pts = _rot_about(pts, stem_x, sy_mid, math.radians(float(rng.uniform(-5.0, 5.0)) * min(1.0, m_jit / 3.0)))
    draw_calligraphic_polyline(canvas, pts, color_rgb, w, style, kind="stem")
    if arch == "double_thick_jazz_cut":
        draw_calligraphic_polyline(canvas, pts + [0.0, eff_s * 0.12], color_rgb, w * 0.75, style, kind="stem")


def draw_arpeggio_variant(
    canvas: StrokeCanvas, x: float, y_top: float, y_bot: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
    direction: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "arpeggio_archetype")
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    h = max(sp * 1.2, abs(y_bot - y_top))
    w = max(0.95, sp * 0.14)
    ym = 0.5 * (y_top + y_bot)
    arp_tilt = (
        math.radians(float(rng.uniform(-4.5, 4.5)) * ac_clef)
        if ac_clef > 1e-4
        else (math.radians(float(rng.uniform(-3.5, 3.5)) * min(1.0, m_jit / 3.0)) if m_jit > 1e-4 else 0.0)
    )
    if direction == "non":
        # Non-arpeggiate square vertical bracket '[' beside chord
        hook = sp * 0.44
        pts = np.array([
            [x + hook, y_top],
            [x, y_top],
            [x, y_bot],
            [x + hook, y_bot],
        ], dtype=np.float64)
        draw_calligraphic_polyline(canvas, _rot_about(pts, x, ym, arp_tilt), color_rgb, w * 1.15, style, kind="articulation")
        return

    if arch == "bracket_non_arp_roll":
        # Vertical bracket with crisp angled/hooked top & bottom wings
        hook = sp * 0.42
        pts = np.array([
            [x + hook, y_top + sp * 0.14],
            [x, y_top],
            [x, y_bot],
            [x + hook, y_bot - sp * 0.14],
        ], dtype=np.float64)
        draw_calligraphic_polyline(canvas, _rot_about(pts, x, ym, arp_tilt), color_rgb, w * 1.15, style, kind="articulation")
    elif arch == "curved_roll_arc":
        # Smooth single C-shaped calligraphic roll arc bowing left
        bow = sp * 0.42 * float(rng.uniform(0.90, 1.12))
        arc_pts = _eval_quad(
            np.array([x + sp * 0.18, y_top], dtype=np.float64),
            np.array([x - bow, ym], dtype=np.float64),
            np.array([x + sp * 0.18, y_bot], dtype=np.float64),
            n=18,
        )
        draw_calligraphic_polyline(
            canvas, _rot_about(arc_pts, x, ym, arp_tilt), color_rgb, w * 1.08,
            _st(style, taper_start=0.20, taper_end=0.20), kind="articulation",
        )
    else:
        n_cycles = max(3, int(round(h / (sp * 0.65))))
        n_pts = n_cycles * 4 + 1
        amp = sp * 0.22 * float(rng.uniform(0.9, 1.12))
        if ac_clef > 1e-4:
            # Round 24A (Historical-ONLY): irregular per-cycle wavelength & amplitude undulation
            dy_steps = rng.uniform(1.0 - 0.20 * ac_clef, 1.0 + 0.20 * ac_clef, size=n_pts - 1)
            cum_y = np.concatenate(([0.0], np.cumsum(dy_steps)))
            ys = y_top + (y_bot - y_top) * (cum_y / max(1e-6, cum_y[-1]))
            amp_mod = rng.uniform(1.0 - 0.22 * ac_clef, 1.0 + 0.22 * ac_clef, size=n_pts)
        elif m_jit > 1e-4:
            dy_steps = rng.uniform(0.90, 1.10, size=n_pts - 1)
            cum_y = np.concatenate(([0.0], np.cumsum(dy_steps)))
            ys = y_top + (y_bot - y_top) * (cum_y / max(1e-6, cum_y[-1]))
            amp_mod = rng.uniform(0.90, 1.10, size=n_pts)
        else:
            ys = np.linspace(y_top, y_bot, n_pts)
            amp_mod = np.ones(n_pts, dtype=np.float64)

        if arch == "sharp_zigzag_sawtooth":
            xs = x + amp * amp_mod * np.where(np.arange(n_pts) % 2 == 0, -1.0, 1.0)
        else:
            xs = x + amp * amp_mod * np.sin(np.linspace(0.0, n_cycles * 2.0 * math.pi, n_pts))
        arp_pts = _rot_about(np.column_stack((xs, ys)), x, ym, arp_tilt)
        draw_calligraphic_polyline(canvas, arp_pts, color_rgb, w, style, kind="articulation")

    if direction == "up":
        aw = sp * 0.34
        arr_u = np.array([[x - aw, y_top + aw * 1.1], [x, y_top - aw * 0.35], [x + aw, y_top + aw * 1.1]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, _rot_about(arr_u, x, ym, arp_tilt), color_rgb, w * 1.15, style, kind="articulation")
    elif direction == "down":
        aw = sp * 0.34
        arr_d = np.array([[x - aw, y_bot - aw * 1.1], [x, y_bot + aw * 0.35], [x + aw, y_bot - aw * 1.1]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, _rot_about(arr_d, x, ym, arp_tilt), color_rgb, w * 1.15, style, kind="articulation")


def draw_courtesy_brackets_variant(
    canvas: StrokeCanvas, cx: float, cy: float, sp: float, is_double_flat: bool,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
) -> None:
    if archetype == "classic_thin_parens":
        arch = "classic_round_parens"
    elif archetype is None and str((style or {}).get("courtesy_archetype", "")).strip() == "classic_thin_parens":
        arch = "classic_round_parens"
    else:
        arch = archetype or resolve_expressive_archetype(style, "courtesy_archetype")
    if arch == "classic_thin_parens":
        arch = "classic_round_parens"
    px_off = sp * (1.18 if is_double_flat else 0.92) * (1.15 if arch == "wide_heavy_parens" else 1.0)
    ph = sp * (1.18 if arch == "tall_narrow_parens" else 0.95 if arch == "hurried_c_ticks" else 1.05)
    pw = sp * (0.16 if arch == "tall_narrow_parens" else 0.26)
    w = max(0.8, sp * float(style.get("acc_stroke_ratio", 0.145)) * (1.18 if arch == "wide_heavy_parens" else 0.78))

    for side in (-1.0, 1.0):
        bx = cx + side * px_off + float(rng.normal(0.0, 0.02 * sp))
        if arch == "square_editorial_brackets":
            pts = np.array([[bx - side * pw, cy - ph], [bx, cy - ph], [bx, cy + ph], [bx - side * pw, cy + ph]], dtype=np.float64)
        else:
            pts = _eval_quad(np.array([bx - side * pw, cy - ph]), np.array([bx + side * pw * 0.65, cy]), np.array([bx - side * pw, cy + ph]), 10)
        draw_calligraphic_polyline(canvas, pts, color_rgb, w, style, kind="accidental")


def draw_ornate_pedal_rosette(
    canvas: StrokeCanvas,
    cx: float,
    cy: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> None:
    """Draw a classic ornate floral rosette '*' piano pedal release mark."""
    rad = sp * float(rng.uniform(0.50, 0.64))
    diag_rad = rad * float(rng.uniform(0.68, 0.82))
    stroke_scale = float(style.get("stroke_scale", 1.0))
    lw_main = max(0.85, sp * 0.105 * stroke_scale)
    lw_diag = max(0.75, sp * 0.085 * stroke_scale)
    rot0 = float(rng.uniform(-0.14, 0.14))

    # 4 cardinal floral spokes (+ subtle petal bulbs at tips)
    for k in range(4):
        ang = rot0 + k * (math.pi * 0.5)
        tx = cx + rad * math.cos(ang) + float(rng.normal(0.0, 0.02 * sp))
        ty = cy + rad * math.sin(ang) + float(rng.normal(0.0, 0.02 * sp))
        pts = np.array([[cx, cy], [tx, ty]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, pts, color_rgb, lw_main, style, kind="articulation")
        # Outer floral petal bulb / dot
        r_pet = max(0.95, sp * float(rng.uniform(0.11, 0.15)))
        draw_filled_blob(
            canvas,
            cx + (rad * 0.92) * math.cos(ang),
            cy + (rad * 0.92) * math.sin(ang),
            r_pet,
            r_pet * 0.85,
            math.degrees(ang),
            color_rgb,
            style,
            hollow=False,
        )

    # 4 diagonal rays (8-point rosette)
    for k in range(4):
        ang = rot0 + math.pi * 0.25 + k * (math.pi * 0.5)
        tx = cx + diag_rad * math.cos(ang) + float(rng.normal(0.0, 0.02 * sp))
        ty = cy + diag_rad * math.sin(ang) + float(rng.normal(0.0, 0.02 * sp))
        pts = np.array([[cx, cy], [tx, ty]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, pts, color_rgb, lw_diag, style, kind="articulation")

    # Small central hub dot
    r_hub = max(1.0, sp * float(rng.uniform(0.13, 0.17)))
    draw_filled_blob(canvas, cx, cy, r_hub, r_hub, 0.0, color_rgb, style, hollow=False)


def draw_brace_variant(
    canvas: StrokeCanvas, x: float, y_top: float, y_bot: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
) -> None:
    arch = archetype
    if arch is None:
        # Backward compatibility with legacy brace_kind == "bracket"
        legacy = str(style.get("brace_kind", "")).strip().lower()
        if legacy in ("bracket", "square_bracket_serif", "heavy_angled_c_bracket"):
            arch = "straight_square_bracket"
        elif legacy in ("hurried_single_swoop",):
            arch = "hurried_single_c_arc"
        elif legacy in ("baroque_double_quill_accolade",):
            arch = "ornate_double_swash"
        else:
            arch = resolve_expressive_archetype(style, "brace_archetype")

    h, ym = max(sp, abs(y_bot - y_top)), 0.5 * (y_top + y_bot)
    w_scale = float(np.clip(style.get("brace_width_scale", 1.0), 0.55, 1.90))
    w = max(1.1, sp * float(style.get("brace_stroke_ratio", 0.22))) * (0.75 + 0.25 * w_scale)

    # Round 50: subtle per-system brace belly asymmetry & bracket serif-hook length/angle variation
    _br_up_m, _br_lo_m = 1.0, 1.0
    _br_wk_t, _br_wk_b = 1.0, 1.0
    _br_wa_t, _br_wa_b = 0.0, 0.0
    if (
        not bool(style.get("is_tablet_stylus", False))
        and not bool(style.get("dense_archival", False))
        and not bool(style.get("hairline_ink_mode"))
    ):
        _br_seed = (int(round(x * 16.0)) * 73856093 ^ int(round(y_top * 16.0)) * 19349663 ^ 0x50B4AC) & 0x7FFFFFFF
        _br_rng = np.random.default_rng(_br_seed)
        _br_up_m = float(_br_rng.uniform(0.89, 1.12))
        _br_lo_m = float(_br_rng.uniform(0.89, 1.12))
        _br_wk_t = float(_br_rng.uniform(0.88, 1.14))
        _br_wk_b = float(_br_rng.uniform(0.88, 1.14))
        _br_wa_t = float(_br_rng.uniform(-0.09, 0.09)) * sp
        _br_wa_b = float(_br_rng.uniform(-0.09, 0.09)) * sp
        ym = ym + float(_br_rng.uniform(-0.04, 0.04)) * h

    if arch == "straight_square_bracket":
        bx, wing = x - sp * 0.25, sp * 0.82 * w_scale
        draw_calligraphic_polyline(canvas, np.array([[bx, y_top - 0.1 * sp], [bx, y_bot + 0.1 * sp]], dtype=np.float64), color_rgb, w * 1.4, style, kind="brace")
        draw_calligraphic_polyline(canvas, np.array([[bx, y_top - 0.1 * sp], [bx + wing * _br_wk_t, y_top - 0.42 * sp + _br_wa_t]], dtype=np.float64), color_rgb, w, style, kind="brace")
        draw_calligraphic_polyline(canvas, np.array([[bx, y_bot + 0.1 * sp], [bx + wing * _br_wk_b, y_bot + 0.42 * sp + _br_wa_b]], dtype=np.float64), color_rgb, w, style, kind="brace")
        return
    if arch == "hurried_single_c_arc":
        pts = _eval_quad(np.array([x, y_top]), np.array([x - sp * 1.15 * w_scale * _br_up_m, ym]), np.array([x, y_bot]), 20)
        draw_calligraphic_polyline(canvas, pts, color_rgb, w, style, kind="brace")
        return
    if arch == "angular_chevron_brace":
        pts = np.array([[x, y_top], [x - sp * 1.05 * w_scale * _br_up_m, ym], [x, y_bot]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, pts, color_rgb, w * 1.15, style, kind="brace")
        return
    bow = sp * (1.25 if arch == "ornate_double_swash" else 0.98) * w_scale
    bow_u = bow * _br_up_m
    bow_l = bow * _br_lo_m
    tip = np.array([x - bow * 1.15 + float(rng.normal(0.0, 0.05 * sp)), ym + float(rng.normal(0.0, 0.05 * sp))], dtype=np.float64)
    up = _eval_cubic(np.array([x, y_top]), np.array([x - bow_u, y_top + 0.14 * h]), np.array([x + bow_u * 0.2, ym - 0.16 * h]), tip, 18)
    lo = _eval_cubic(tip, np.array([x + bow_l * 0.2, ym + 0.16 * h]), np.array([x - bow_l, y_bot - 0.14 * h]), np.array([x, y_bot]), 18)
    draw_calligraphic_polyline(canvas, up, color_rgb, w * 1.15, style, kind="brace")
    draw_calligraphic_polyline(canvas, lo, color_rgb, w * 1.15, style, kind="brace")
    if arch == "ornate_double_swash":
        draw_calligraphic_polyline(canvas, up[4:-4] - [sp * 0.14, 0.0], color_rgb, w * 0.9, style, kind="brace")
        draw_calligraphic_polyline(canvas, lo[4:-4] - [sp * 0.14, 0.0], color_rgb, w * 0.9, style, kind="brace")


def draw_bracket_variant(
    canvas: StrokeCanvas, x: float, y_top: float, y_bot: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
) -> None:
    """Draw an orchestral part-group square bracket with top and bottom curved serif wings."""
    draw_brace_variant(canvas, x, y_top, y_bot, sp, color_rgb, style, rng, archetype="straight_square_bracket")


_NAVIGATION_ERA_OVERRIDES: Dict[str, str] = {
    "jazz": "jazz_chisel_bold",
    "realbook": "jazz_chisel_bold",
    "ellington": "jazz_chisel_bold",
    "conductor": "boxed_nav_glyph",
    "studio": "boxed_nav_glyph",
    "modern": "circled_segno_target_coda",
    "sketch": "hurried_sketch",
    "beethoven": "hurried_sketch",
}


def _resolve_navigation_archetype(style: Optional[dict], archetype: Optional[str] = None) -> str:
    if isinstance(archetype, str) and archetype in NAVIGATION_ARCHETYPES:
        return archetype
    st = style or {}
    val = st.get("navigation_archetype")
    if isinstance(val, str) and val in NAVIGATION_ARCHETYPES:
        return val
    name = str(st.get("name", "")).strip().lower()
    era = str(st.get("era", "")).strip().lower()
    for tok, arch in _NAVIGATION_ERA_OVERRIDES.items():
        if tok in name or tok in era:
            return arch
    if not name:
        return NAVIGATION_ARCHETYPES[0]
    return _stable_pick(f"{name}:navigation_archetype", NAVIGATION_ARCHETYPES)


def draw_navigation_glyph(
    canvas: StrokeCanvas, kind: str, cx: float, cy: float, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
) -> None:
    """Draw a handwritten Segno (S + diagonal slash + 2 dots) or Coda (oval + crosshair)."""
    arch = _resolve_navigation_archetype(style, archetype)
    w_mult = 1.65 if arch == "jazz_chisel_bold" else (0.88 if arch == "hurried_sketch" else 1.0)
    w = max(1.0, sp * 0.14 * w_mult)
    lst = _st(style, nib_angle_deg=35.0, nib_min_ratio=0.45, ink_pooling=0.25) if arch == "jazz_chisel_bold" else style
    k = str(kind).strip().lower()
    extra_sl = 12.0 if arch == "jazz_chisel_bold" else (14.0 if arch == "hurried_sketch" else 6.0)
    sx_n = 0.86 if arch == "hurried_sketch" else (1.08 if arch == "jazz_chisel_bold" else 1.0)
    sy_n = 1.06 if arch == "hurried_sketch" else 1.0
    jit_n = 0.032 if arch == "hurried_sketch" else 0.012

    if k == "segno":
        # Stylized S-curve
        s_ctrl = np.array([
            [0.42, -0.82],
            [0.10, -1.05],
            [-0.42, -0.78],
            [-0.36, -0.22],
            [0.36, 0.22],
            [0.42, 0.78],
            [-0.10, 1.05],
            [-0.42, 0.82],
        ], dtype=np.float64)
        s_pts = _xform(_eval_catmull_rom(s_ctrl, 6), cx, cy, sp, rng, lst, sx=sx_n, sy=sy_n, extra_slant=extra_sl, jitter=jit_n)
        draw_calligraphic_polyline(canvas, s_pts, color_rgb, w * 1.25, lst, kind="articulation")
        if arch == "classic_serif":
            # Subtle terminal serif bulbs on the S ends
            r_sf = max(1.1, sp * 0.13)
            draw_filled_blob(canvas, float(s_pts[0, 0]), float(s_pts[0, 1]), r_sf, r_sf, 0.0, color_rgb, lst)
            draw_filled_blob(canvas, float(s_pts[-1, 0]), float(s_pts[-1, 1]), r_sf, r_sf, 0.0, color_rgb, lst)
        # Diagonal slash from bottom-left to top-right
        sl_span = 0.76 if arch == "hurried_sketch" else 0.64
        sl_y = 1.06 if arch == "hurried_sketch" else 0.88
        sl_pts = _xform(np.array([[-sl_span, sl_y], [sl_span, -sl_y]], dtype=np.float64), cx, cy, sp, rng, lst, jitter=jit_n)
        draw_calligraphic_polyline(canvas, sl_pts, color_rgb, w * 0.95, lst, kind="articulation")
        # Two flanking dots (or quick slash-ticks for hurried_sketch)
        if arch == "hurried_sketch":
            for dx_d, dy_d in ((-0.56, -0.10), (0.56, 0.10)):
                tk = _xform(np.array([[dx_d - 0.14, dy_d + 0.14], [dx_d + 0.14, dy_d - 0.14]], dtype=np.float64), cx, cy, sp, rng, lst, jitter=jit_n)
                draw_calligraphic_polyline(canvas, tk, color_rgb, w * 0.95, lst, kind="articulation")
        else:
            r = max(1.4, sp * (0.21 if arch == "jazz_chisel_bold" else 0.16))
            for dx_d, dy_d in ((-0.58, -0.10), (0.58, 0.10)):
                pt = _xform(np.array([[dx_d, dy_d]], dtype=np.float64), cx, cy, sp, rng, lst, jitter=jit_n)[0]
                draw_filled_blob(canvas, float(pt[0]), float(pt[1]), r, r, 0.0, color_rgb, lst)
        if arch == "circled_segno_target_coda":
            th = np.linspace(0.0, 2.0 * math.pi, 28)
            ring = _xform(np.column_stack((1.08 * np.cos(th), 1.32 * np.sin(th))), cx, cy, sp, rng, lst, jitter=0.015)
            draw_calligraphic_polyline(canvas, ring, color_rgb, w * 0.85, lst, kind="articulation")
    elif k == "coda":
        # Tall oval loop (open-gap for hurried_sketch)
        t_end = 1.84 * math.pi if arch == "hurried_sketch" else 2.0 * math.pi
        th = np.linspace(0.0, t_end, 25)
        oval = np.column_stack((0.52 * np.cos(th), 0.78 * np.sin(th)))
        oval_pts = _xform(oval, cx, cy, sp, rng, lst, sx=sx_n, sy=sy_n, jitter=jit_n)
        draw_calligraphic_polyline(canvas, oval_pts, color_rgb, w * 1.15, lst, kind="articulation")
        if arch == "circled_segno_target_coda":
            # Concentric inner bullseye ring for target coda
            inner_oval = np.column_stack((0.28 * np.cos(th), 0.42 * np.sin(th)))
            inner_pts = _xform(inner_oval, cx, cy, sp, rng, lst, jitter=0.012)
            draw_calligraphic_polyline(canvas, inner_pts, color_rgb, w * 0.90, lst, kind="articulation")
        # Vertical & horizontal crosshairs extending beyond oval
        v_ext = 1.32 if arch == "hurried_sketch" else 1.16
        h_ext = 1.02 if arch == "hurried_sketch" else 0.88
        v_pts = _xform(np.array([[0.0, -v_ext], [0.0, v_ext]], dtype=np.float64), cx, cy, sp, rng, lst, jitter=jit_n)
        h_pts = _xform(np.array([[-h_ext, 0.0], [h_ext, 0.0]], dtype=np.float64), cx, cy, sp, rng, lst, jitter=jit_n)
        draw_calligraphic_polyline(canvas, v_pts, color_rgb, w * 1.05, lst, kind="articulation")
        draw_calligraphic_polyline(canvas, h_pts, color_rgb, w * 1.05, lst, kind="articulation")

    if arch == "boxed_nav_glyph" and k in ("segno", "coda"):
        box = _xform(np.array([
            [-1.02, -1.32],
            [1.02, -1.32],
            [1.02, 1.32],
            [-1.02, 1.32],
            [-1.02, -1.32],
        ], dtype=np.float64), cx, cy, sp, rng, lst, jitter=0.02)
        draw_calligraphic_polyline(canvas, box, color_rgb, max(0.95, w * 0.85), lst, kind="articulation")


def _ordinal_ending_num(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def format_volta_label(
    label: str,
    style: Optional[dict],
    rng: np.random.Generator,
) -> str:
    """Format a volta ending numeral across '1.', '1', '1st', '1-2.', and '1, 2.' styles."""
    raw = str(label or "").strip()
    if not raw:
        return raw
    st = style or {}
    fmt = str(st.get("volta_label_format") or "auto").strip().lower()
    _is_clean_paper_resolved = (
        st.get("paper_binding_mode") == "none"
        and st.get("paper_background_grid") == "none"
        and st.get("paper_border_mode") == "none"
        and st.get("scanner_margin_frac") == 0.0
        and st.get("verso_bleed_strength") == 0.0
        and st.get("bleed_through") == 0.0
        and st.get("fold_crease_prob") == 0.0
        and st.get("foxing_cluster_prob") == 0.0
        and st.get("ink_blot_prob") == 0.0
        and st.get("palm_smear_prob") == 0.0
        and st.get("dog_ear_prob") == 0.0
    )
    if fmt == "auto" and (st.get("use_motor_sampler_prob") == 0.0 or _is_clean_paper_resolved):
        return raw

    m_single = re.match(r"^\s*(\d+)\.?\s*$", raw)
    if m_single:
        n = int(m_single.group(1))
        if fmt == "auto":
            p = float(rng.random())
            fmt_eff = "dot" if p < 0.45 else ("bare" if p < 0.75 else "ordinal")
        else:
            fmt_eff = fmt
        if fmt_eff == "bare":
            return str(n)
        if fmt_eff == "ordinal":
            return _ordinal_ending_num(n)
        if fmt_eff == "dot":
            return f"{n}."
        return raw

    m_multi = re.match(r"^\s*(\d+(?:\s*[-,]\s*\d+)+)\.?\s*$", raw)
    if m_multi:
        nums = [int(tok) for tok in re.findall(r"\d+", m_multi.group(1))]
        if len(nums) >= 2:
            is_contig = nums == list(range(nums[0], nums[-1] + 1))
            if fmt == "auto":
                p = float(rng.random())
                if is_contig:
                    fmt_eff = (
                        "range_dot" if p < 0.35
                        else ("range_bare" if p < 0.50 else ("comma_dot" if p < 0.85 else "comma_bare"))
                    )
                else:
                    fmt_eff = "comma_dot" if p < 0.70 else "comma_bare"
            else:
                fmt_eff = fmt
            if fmt_eff == "range_dot":
                return f"{nums[0]}-{nums[-1]}."
            if fmt_eff == "range_bare":
                return f"{nums[0]}-{nums[-1]}"
            if fmt_eff == "comma_dot":
                return ", ".join(str(v) for v in nums) + "."
            if fmt_eff == "comma_bare":
                return ", ".join(str(v) for v in nums)
    return raw


def _resolve_volta_hook_style(
    style: dict, arch: str, explicit: Optional[str] = None,
) -> str:
    raw = str(explicit if explicit is not None else style.get("volta_hook_style", "auto") or "auto").strip().lower()
    if raw in ("vertical_realbook", "angled", "classic", "flared", "chamfered"):
        return raw
    if arch == "angled_hook_jazz":
        return "angled"
    l3_s = str(style.get("l3_script_style") or "").strip().lower()
    blob = f"{style.get('name', '')} {style.get('era', '')}".lower()
    if l3_s in ("jazz_copyist", "all_caps_copyist") or any(k in blob for k in ("jazz", "realbook", "real_book", "bigband", "broadway")):
        return "vertical_realbook"
    return "classic"


def draw_volta_variant(
    canvas: StrokeCanvas, x0: float, x1: float, y_top: float, label: str,
    draw_left_hook: bool, draw_right_hook: bool, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    text_fn: Callable[..., Any], archetype: Optional[str] = None,
    hook_height_sp: Optional[float] = None,
    label_size_scale: float = 1.0,
    volta_hook_style: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "volta_archetype")
    hk_style = _resolve_volta_hook_style(style, arch, explicit=volta_hook_style)
    raw_hk_style = str(
        volta_hook_style if volta_hook_style is not None else style.get("volta_hook_style", "auto") or "auto"
    ).strip().lower()
    req_shape = str(style.get("volta_hook_shape") or "").strip().lower()
    if hk_style in ("flared", "chamfered"):
        hk_shape = hk_style
    elif req_shape in VOLTA_HOOK_SHAPES:
        hk_shape = req_shape
    elif raw_hk_style == "auto" and not bool(style.get("is_tablet_stylus", False)) and not style.get("use_motor_sampler_prob") == 0.0:
        p_sh = float(rng.random())
        hk_shape = "flared" if p_sh < 0.16 else ("chamfered" if p_sh < 0.32 else "straight")
    else:
        hk_shape = "straight"

    eff_label = format_volta_label(label, style, rng)
    if hk_style == "vertical_realbook":
        w = max(1.3, sp * float(rng.uniform(0.21, 0.27)))
        hh = sp * (float(hook_height_sp) if hook_height_sp is not None else float(rng.uniform(1.50, 1.90)))
    else:
        w = max(1.0, sp * (0.16 if (arch == "angled_hook_jazz" or hk_style in ("angled", "flared")) else 0.12))
        hh = sp * (float(hook_height_sp) if hook_height_sp is not None else 1.15)
    hh = max(sp * 0.85, hh)
    ac_clef = float(np.clip(style.get("archival_clef_calligraphy", 0.0) or 0.0, 0.0, 1.0))
    m_jit = float(np.clip(style.get("glyph_tilt_jitter_deg", 0.0) or 0.0, 0.0, 8.0))
    if arch == "slanted_roof_hurried":
        y_r = y_top + sp * float(rng.uniform(-0.22, 0.22))
    elif hk_style == "vertical_realbook":
        y_r = y_top + sp * float(rng.uniform(-0.09, 0.07))
    else:
        y_r = y_top
    v_bow = 0.0
    hk_jit = 0.0
    lbl_dy = 0.0
    if ac_clef > 1e-4:
        y_top = y_top + float(rng.uniform(-0.08, 0.08)) * sp * ac_clef
        y_r = y_r + float(rng.uniform(-0.12, 0.12)) * sp * ac_clef
        v_bow = float(rng.uniform(-0.15, 0.15)) * sp * ac_clef
        hk_jit = float(rng.uniform(-0.08, 0.08)) * sp * ac_clef
        lbl_dy = float(rng.uniform(-0.08, 0.08)) * sp * ac_clef
    elif m_jit > 1e-4:
        y_r = y_r + float(rng.uniform(-0.06, 0.06)) * sp
        v_bow = float(rng.uniform(-0.05, 0.05)) * sp

    ch_len = 0.0
    if hk_shape == "chamfered":
        ch_len = min(sp * float(rng.uniform(0.36, 0.52)), 0.42 * hh, 0.22 * max(sp, abs(x1 - x0)))
    x_roof0 = x0 + ch_len if (draw_left_hook and hk_shape == "chamfered") else x0
    x_roof1 = x1 - ch_len if (draw_right_hook and hk_shape == "chamfered") else x1
    roof_pts = _eval_quad(
        np.array([x_roof0, y_top], dtype=np.float64),
        np.array([0.5 * (x_roof0 + x_roof1), 0.5 * (y_top + y_r) + v_bow], dtype=np.float64),
        np.array([x_roof1, y_r], dtype=np.float64),
        n=10,
    )
    draw_calligraphic_polyline(canvas, roof_pts, color_rgb, w, style, kind="volta")
    if arch == "double_roof_editorial":
        draw_calligraphic_polyline(canvas, roof_pts - np.array([[0.0, sp * 0.14]]), color_rgb, w * 0.75, style, kind="volta")
    if hk_style == "vertical_realbook":
        dx_hk = sp * float(rng.uniform(-0.07, 0.07))
    elif hk_style == "angled" or (hk_style != "classic" and arch == "angled_hook_jazz"):
        dx_hk = sp * 0.42
    else:
        dx_hk = 0.0
    if draw_left_hook:
        if hk_shape == "flared":
            flare_dx = max(sp * 0.40, abs(dx_hk) + sp * 0.24)
            l_hk = np.array(
                [[x0, y_top], [x0 - 0.14 * sp, y_top + 0.52 * hh], [x0 - flare_dx + hk_jit, y_top + hh]],
                dtype=np.float64,
            )
        elif hk_shape == "chamfered":
            l_hk = np.array(
                [[x0 - dx_hk + hk_jit, y_top + hh], [x0, y_top + ch_len], [x_roof0, y_top]],
                dtype=np.float64,
            )
        else:
            l_hk = np.array([[x0, y_top], [x0 - dx_hk + hk_jit, y_top + hh]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, l_hk, color_rgb, w, style, kind="volta")
        ch_lbl_pad = 0.18 * sp if hk_shape == "chamfered" else 0.0
        if hk_style == "vertical_realbook":
            lbl_x = x0 + sp * float(rng.uniform(0.24, 0.36)) + ch_lbl_pad
            lbl_y = y_top + sp * float(rng.uniform(0.72, 0.82)) + lbl_dy
            lbl_sz = sp * float(rng.uniform(0.72, 0.82)) * float(label_size_scale)
        else:
            lbl_x = x0 + sp * 0.45 + ch_lbl_pad
            lbl_y = y_top + sp * 0.85 + lbl_dy
            lbl_sz = sp * 0.82 * float(label_size_scale)
        text_fn(eff_label, lbl_x, lbl_y, lbl_sz)
    if draw_right_hook:
        if hk_shape == "flared":
            flare_dx = max(sp * 0.40, abs(dx_hk) + sp * 0.24)
            r_hk = np.array(
                [[x1, y_r], [x1 + 0.14 * sp, y_r + 0.52 * hh], [x1 + flare_dx - hk_jit, y_r + hh]],
                dtype=np.float64,
            )
        elif hk_shape == "chamfered":
            r_hk = np.array(
                [[x_roof1, y_r], [x1, y_r + ch_len], [x1 + dx_hk - hk_jit, y_r + hh]],
                dtype=np.float64,
            )
        else:
            r_hk = np.array([[x1, y_r], [x1 + dx_hk - hk_jit, y_r + hh]], dtype=np.float64)
        draw_calligraphic_polyline(canvas, r_hk, color_rgb, w, style, kind="volta")


def draw_multibar_rest_variant(
    canvas: StrokeCanvas, x0: float, x1: float, yc: float, count: int, sp: float,
    color_rgb: RGBLike, style: dict, rng: np.random.Generator,
    archetype: Optional[str] = None,
    multibar_numeral_frame: Optional[str] = None,
    timesig_archetype: Optional[str] = None,
) -> None:
    arch = archetype or resolve_expressive_archetype(style, "multibar_archetype")
    digit_arch = timesig_archetype or resolve_expressive_archetype(style, "timesig_archetype")
    num_frame = str(
        multibar_numeral_frame if multibar_numeral_frame is not None
        else style.get("multibar_numeral_frame", "bare")
    ).strip().lower()
    if num_frame not in ("bare", "circled", "boxed", "underlined"):
        num_frame = "bare"

    pad = max(sp * 0.9, (x1 - x0) * 0.18)
    rx0, rx1 = x0 + pad, max(x0 + pad + sp * 1.5, x1 - pad)
    xm = 0.5 * (rx0 + rx1)
    sw = max(1.0, sp * 0.14)

    if arch == "thin_split_line_numeral":
        gap = sp * 0.75
        draw_calligraphic_polyline(canvas, np.array([[rx0, yc], [xm - gap, yc]], dtype=np.float64), color_rgb, sw * 1.2, style, kind="beam")
        draw_calligraphic_polyline(canvas, np.array([[xm + gap, yc], [rx1, yc]], dtype=np.float64), color_rgb, sw * 1.2, style, kind="beam")
        ym = yc
    elif arch == "serifless_diagonal_beam":
        draw_calligraphic_polyline(
            canvas,
            np.array([[rx0, yc + sp * 0.65], [rx1, yc - sp * 0.65]], dtype=np.float64),
            color_rgb, max(2.4, sp * 0.56), style, kind="beam",
        )
        ym = yc - sp * 2.85
    elif arch == "kirchenpause_additive_blocks":
        # Traditional Kirchenpause additive 4+2+1 bar vertical/horizontal rest blocks
        rem = max(1, int(count))
        blocks: List[int] = []
        for unit in (4, 2, 1):
            while rem >= unit and len(blocks) < 5:
                blocks.append(unit)
                rem -= unit
        if not blocks:
            blocks = [2]
        span = max(sp * 1.5, rx1 - rx0)
        b_step = span / max(1, len(blocks))
        for bi, unit in enumerate(blocks):
            bx = rx0 + (bi + 0.5) * b_step
            if unit == 4:
                # Tall 2-space vertical bar spanning lines 2-4
                draw_calligraphic_polyline(
                    canvas,
                    np.array([[bx, yc - sp * 0.95], [bx, yc + sp * 0.95]], dtype=np.float64),
                    color_rgb, max(2.2, sp * 0.42), style, kind="beam",
                )
            elif unit == 2:
                # 1-space vertical bar between lines 3-4
                draw_calligraphic_polyline(
                    canvas,
                    np.array([[bx, yc - sp * 0.50], [bx, yc + sp * 0.50]], dtype=np.float64),
                    color_rgb, max(2.2, sp * 0.40), style, kind="beam",
                )
            else:
                # 1-bar hanging whole-rest block
                draw_calligraphic_polyline(
                    canvas,
                    np.array([[bx - sp * 0.34, yc - sp * 0.28], [bx + sp * 0.34, yc - sp * 0.28]], dtype=np.float64),
                    color_rgb, max(2.0, sp * 0.38), style, kind="beam",
                )
        ym = yc - sp * 2.85
    else:
        if arch == "slanted_diagonal_bar":
            draw_calligraphic_polyline(canvas, np.array([[rx0, yc + sp * 0.55], [rx1, yc - sp * 0.55]], dtype=np.float64), color_rgb, max(2.2, sp * 0.52), style, kind="beam")
        elif arch == "church_ladder_bars":
            draw_calligraphic_polyline(canvas, np.array([[rx0, yc - sp * 0.45], [rx1, yc - sp * 0.45]], dtype=np.float64), color_rgb, max(2.0, sp * 0.36), style, kind="beam")
            draw_calligraphic_polyline(canvas, np.array([[rx0, yc + sp * 0.45], [rx1, yc + sp * 0.45]], dtype=np.float64), color_rgb, max(2.0, sp * 0.36), style, kind="beam")
        else:
            bw = max(2.4, sp * (0.72 if arch == "thick_marker_block" else 0.52))
            draw_calligraphic_polyline(canvas, np.array([[rx0, yc], [rx1, yc]], dtype=np.float64), color_rgb, bw, style, kind="beam")
        sh = sp * (1.25 if arch == "thick_marker_block" else 0.95)
        for sx in (rx0, rx1):
            draw_calligraphic_polyline(canvas, np.array([[sx, yc - sh], [sx, yc + sh]], dtype=np.float64), color_rgb, sw, style, kind="barline")
        ym = yc - sp * 2.85

    cs = str(count)
    step = sp * 0.72
    sx0 = xm - 0.5 * step * (len(cs) - 1)
    for i, ch in enumerate(cs):
        if ch.isdigit():
            _draw_ts_digit(canvas, ch, sx0 + i * step, ym, sp * 0.82, color_rgb, style, rng, 1.0, 1.0, 1.05, 4.0, digit_arch)

    if num_frame != "bare":
        fw = max(sp * 0.82, 0.5 * len(cs) * step + sp * 0.48)
        fh = sp * 1.05
        if num_frame == "circled":
            th = np.linspace(0.0, 2.0 * math.pi, 25)
            ring = np.column_stack((xm + fw * 1.12 * np.cos(th), ym + fh * 1.08 * np.sin(th)))
            draw_calligraphic_polyline(canvas, ring, color_rgb, sw * 0.95, style, kind="timesig")
        elif num_frame == "boxed":
            box = np.array([
                [xm - fw, ym - fh],
                [xm + fw, ym - fh],
                [xm + fw, ym + fh],
                [xm - fw, ym + fh],
                [xm - fw, ym - fh],
            ], dtype=np.float64)
            draw_calligraphic_polyline(canvas, box, color_rgb, sw * 0.95, style, kind="timesig")
        elif num_frame == "underlined":
            ul = np.array([[xm - fw, ym + fh * 0.95], [xm + fw, ym + fh * 0.90]], dtype=np.float64)
            draw_calligraphic_polyline(canvas, ul, color_rgb, sw * 1.05, style, kind="timesig")


# ---------------------------------------------------------------------------
# 9. Visual-Only Stacked Diagonal Slash-Bass Jazz/RealBook Chords
# ---------------------------------------------------------------------------

_SLASH_BASS_RE = re.compile(r"^(.+?)/([A-Ga-g][#b♯♭𝄪𝄫]?)$")

_CHORD_EXTRA_GLYPHS: Dict[str, List[List[Tuple[float, float]]]] = {
    "#": [[(0.16, -0.68), (0.14, 0.02)], [(0.42, -0.72), (0.40, -0.02)],
          [(0.04, -0.46), (0.54, -0.52)], [(0.04, -0.22), (0.54, -0.28)]],
    "♯": [[(0.16, -0.68), (0.14, 0.02)], [(0.42, -0.72), (0.40, -0.02)],
          [(0.04, -0.46), (0.54, -0.52)], [(0.04, -0.22), (0.54, -0.28)]],
    "♭": [[(0.14, -0.84), (0.12, 0.04)], [(0.12, -0.34), (0.40, -0.44), (0.46, -0.24), (0.12, 0.04)]],
    "/": [[(0.46, -0.74), (0.10, 0.06)]],
    "+": [[(0.28, -0.52), (0.28, -0.10)], [(0.08, -0.31), (0.48, -0.31)]],
    "-": [[(0.08, -0.34), (0.48, -0.34)]],
    "(": [[(0.40, -0.74), (0.16, -0.36), (0.40, 0.06)]],
    ")": [[(0.16, -0.74), (0.40, -0.36), (0.16, 0.06)]],
    "Δ": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)]],
    "∆": [[(0.06, 0.00), (0.30, -0.64), (0.54, 0.00), (0.06, 0.00)]],
    "ø": [[(0.28, -0.48), (0.08, -0.28), (0.28, -0.06), (0.48, -0.28), (0.28, -0.48)],
          [(0.06, 0.02), (0.52, -0.56)]],
    "°": [[(0.26, -0.66), (0.12, -0.52), (0.26, -0.38), (0.40, -0.52), (0.26, -0.66)]],
}


def is_jazz_realbook_chord_style(style: Optional[dict]) -> bool:
    """Return True when ``style`` represents a jazz / Real Book / Big Band lead-sheet persona."""
    if not style:
        return False
    l3_s = str(style.get("l3_script_style") or "").strip().lower()
    if l3_s in ("jazz_copyist", "all_caps_copyist"):
        return True
    if str(style.get("chord_symbol_style") or "").strip().lower() == "jazz_realbook":
        return True
    if str(style.get("chord_font_style") or "").strip().lower() == "jazz":
        return True
    if str(style.get("chord_shorthand_dialect") or "").strip().lower() in (
        "realbook_minus", "realbook_symbol", "berklee_jazz", "studio_compact"
    ):
        return True
    blob = f"{style.get('name', '')} {style.get('era', '')}".lower()
    return any(tok in blob for tok in ("jazz", "realbook", "real_book", "bigband", "leadsheet"))


def split_slash_bass_chord(chord_text: str) -> Optional[Tuple[str, str]]:
    """Split a slash-bass chord such as 'C#-9/F#' or 'F-/Ab' into (upper_chord, bass_note).

    Returns None when ``chord_text`` has no trailing bass note (e.g. 'C6/9' or 'G7(b9/#11)').
    """
    raw = str(chord_text or "").strip()
    if not raw or "/" not in raw:
        return None
    inner = raw[1:-1].strip() if (raw.startswith("(") and raw.endswith(")") and len(raw) > 2) else raw
    m = _SLASH_BASS_RE.match(inner)
    if not m:
        return None
    upper, bass = m.group(1).strip(), m.group(2).strip()
    if not upper or not bass:
        return None
    return upper, bass


def _draw_chord_stroke_run(
    canvas: StrokeCanvas,
    text: str,
    x: float,
    y_baseline: float,
    size_px: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
) -> Tuple[float, Tuple[float, float, float, float]]:
    """Lightweight stroke-font renderer for standalone chord runs."""
    from .renderer import _STROKE_FONT

    slant_deg = float(style.get("slant_deg", 6.0))
    shear = math.tan(math.radians(float(np.clip(slant_deg, -24.0, 24.0))))
    w = max(0.9, size_px * 0.135)
    pad_hw = 0.5 * w
    cursor = float(x)
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")
    for ch in text:
        if ch == " ":
            cursor += size_px * 0.40
            continue
        strokes = _CHORD_EXTRA_GLYPHS.get(ch) or _STROKE_FONT.get(ch.lower())
        if strokes is None:
            cursor += size_px * 0.42
            continue
        is_upper = ch.isupper() and ch.isalpha()
        sx = 1.12 if is_upper else 0.96
        sy = 1.24 if is_upper else 0.98
        for st_pts in strokes:
            pts = np.array(
                [
                    [cursor + px * size_px * sx - (py * size_px * sy) * shear, y_baseline + py * size_px * sy]
                    for px, py in st_pts
                ],
                dtype=np.float64,
            )
            if pts.size > 0:
                min_x = min(min_x, float(pts[:, 0].min()) - pad_hw)
                min_y = min(min_y, float(pts[:, 1].min()) - pad_hw)
                max_x = max(max_x, float(pts[:, 0].max()) + pad_hw)
                max_y = max(max_y, float(pts[:, 1].max()) + pad_hw)
            draw_calligraphic_polyline(canvas, pts, color_rgb, w, style, kind="text")
        adv = size_px * (0.68 if ch.lower() in ("m", "w") else 0.54) * sx
        cursor += adv + float(rng.normal(0.0, size_px * 0.015))
    if not (math.isfinite(min_x) and max_x > min_x and max_y > min_y):
        return cursor, (float(x), y_baseline - size_px * 0.95, max(cursor, x + size_px * 0.4), y_baseline + size_px * 0.15)
    return cursor, (min_x, min_y, max_x, max_y)


def draw_stacked_diagonal_slash_chord(
    canvas: StrokeCanvas,
    chord_text: str,
    x: float,
    y_baseline: float,
    sp: float,
    color_rgb: RGBLike,
    style: dict,
    rng: np.random.Generator,
    text_fn: Optional[Callable[..., Any]] = None,
    size_scale: float = 1.0,
    prose_boxes: Optional[List[Dict[str, Any]]] = None,
    sys_idx: Optional[int] = None,
    measure_idx: Optional[int] = None,
    part_index: Optional[int] = None,
) -> Tuple[float, Optional[Tuple[float, float, float, float]]]:
    """Render a jazz/RealBook stacked diagonal slash-bass chord (e.g. 'C#-9/F#', 'F-/Ab').

    Visual-only layout: upper chord sits raised at top-left, separated by a steep
    diagonal slash '/' from the dropped bass note at bottom-right. Ground-truth text
    in ``prose_boxes`` preserves the exact input ``chord_text``.
    """
    parts = split_slash_bass_chord(chord_text)
    if parts is None:
        return float(x), None
    upper, bass = parts
    raw = str(chord_text).strip()
    is_paren = raw.startswith("(") and raw.endswith(")") and len(raw) > 2

    eff_scale = float(np.clip(size_scale, 0.70, 1.15))
    is_jazz = is_jazz_realbook_chord_style(style)
    base_sz = sp * (1.22 if is_jazz else 1.12) * eff_scale
    top_sz = base_sz * float(rng.uniform(0.80, 0.88))
    bot_sz = base_sz * float(rng.uniform(0.78, 0.86))
    top_y = max(sp * 0.95, float(y_baseline) - sp * float(rng.uniform(0.36, 0.48)))
    bot_y = float(y_baseline) + sp * float(rng.uniform(0.38, 0.50))

    sub_boxes: List[Dict[str, Any]] = []
    cur_x = float(x)
    bbox_union: Optional[Tuple[float, float, float, float]] = None

    def _upd_bbox(bb: Tuple[float, float, float, float]) -> None:
        nonlocal bbox_union
        if bbox_union is None:
            bbox_union = bb
        else:
            bbox_union = (
                min(bbox_union[0], bb[0]),
                min(bbox_union[1], bb[1]),
                max(bbox_union[2], bb[2]),
                max(bbox_union[3], bb[3]),
            )

    def _emit_run(s: str, rx: float, ry: float, rsz: float) -> float:
        if text_fn is not None:
            before_n = len(sub_boxes)
            end_x = text_fn(s, rx, ry, rsz, sub_boxes)
            for b in sub_boxes[before_n:]:
                _upd_bbox((float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"])))
            if end_x is not None:
                return float(end_x)
            return max(rx + rsz * 0.5 * len(s), float(sub_boxes[-1]["x1"]) if len(sub_boxes) > before_n else rx)
        end_x, bb = _draw_chord_stroke_run(canvas, s, rx, ry, rsz, color_rgb, style, rng)
        _upd_bbox(bb)
        return end_x

    if is_paren:
        cur_x = _emit_run("(", cur_x, float(y_baseline) + sp * 0.10, base_sz * 1.15)
        cur_x += sp * 0.04

    top_end_x = _emit_run(upper, cur_x, top_y, top_sz)
    sl_x0 = max(cur_x + sp * 0.25, top_end_x - sp * float(rng.uniform(0.10, 0.22)))
    sl_x1 = sl_x0 + sp * float(rng.uniform(0.55, 0.72))
    sl_y0 = float(y_baseline) + sp * float(rng.uniform(0.30, 0.42))
    sl_y1 = float(y_baseline) - sp * float(rng.uniform(0.62, 0.76))
    sl_xm = 0.5 * (sl_x0 + sl_x1) + float(rng.uniform(-0.04, 0.04)) * sp
    sl_ym = 0.5 * (sl_y0 + sl_y1) + float(rng.uniform(-0.04, 0.04)) * sp
    sl_lw = max(1.3, base_sz * float(rng.uniform(0.105, 0.135)))
    sl_pts = np.array([[sl_x0, sl_y0], [sl_xm, sl_ym], [sl_x1, sl_y1]], dtype=np.float64)
    draw_calligraphic_polyline(canvas, sl_pts, color_rgb, sl_lw, style, kind="text")
    pad_hw = 0.5 * sl_lw
    _upd_bbox((
        float(sl_pts[:, 0].min() - pad_hw),
        float(sl_pts[:, 1].min() - pad_hw),
        float(sl_pts[:, 0].max() + pad_hw),
        float(sl_pts[:, 1].max() + pad_hw),
    ))

    bass_x = sl_x0 + sp * float(rng.uniform(0.24, 0.36))
    bot_end_x = _emit_run(bass, bass_x, bot_y, bot_sz)
    cur_x = max(top_end_x, sl_x1 + sp * 0.06, bot_end_x)

    if is_paren:
        cur_x = _emit_run(")", cur_x + sp * 0.04, float(y_baseline) + sp * 0.10, base_sz * 1.15)

    if prose_boxes is not None and bbox_union is not None:
        pb: Dict[str, Any] = {
            "x0": round(bbox_union[0], 2),
            "y0": round(bbox_union[1], 2),
            "x1": round(bbox_union[2], 2),
            "y1": round(bbox_union[3], 2),
            "class_name": "chord_symbol",
            "orientation_deg": 0.0,
            "text": raw,
        }
        if sys_idx is not None:
            pb["sys_idx"] = int(sys_idx)
        if measure_idx is not None:
            pb["measure_idx"] = int(measure_idx)
        if part_index is not None:
            pb["part_index"] = int(part_index)
        prose_boxes.append(pb)

    return cur_x, bbox_union
